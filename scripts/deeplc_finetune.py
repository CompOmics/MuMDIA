"""Transfer-learn (fine-tune) multitask DeepLC (4.6.1 or newer) on this run's confident seed
PSMs, then predict RT for all target peptidoforms. Unlike predict_and_calibrate
(a post-hoc calibration curve), finetune adapts the model weights to this run's
chromatography.

CRASH FIX (deeplc_mt env): numpy links OpenBLAS built against GNU OpenMP while
torch ships Intel OpenMP (libiomp5md.dll). Two OpenMP runtimes coexist only
because KMP_DUPLICATE_LIB_OK=TRUE suppresses the abort. With torch's default
num_threads (= all cores, e.g. 24) each runtime spawns its own full thread pool
and they oversubscribe the CPU during fine-tuning's sustained backward pass,
which crashes the machine intermittently. We pin the BLAS side to 1 thread and
bound torch to a modest pool so only one pool ever spins. Array building here is
trivial, so single-threaded BLAS costs nothing.

Usage:
  python deeplc_finetune.py <lib_t_precursors_in> <seed_psms> <lib_t_precursors_out>
                            [--threads N] [--epochs E] [--batch B] [--patience P]
                            [--max-ref N]
  python deeplc_finetune.py <lib_t_precursors_in> - <lib_t_precursors_out> --no-finetune
      (engine path for rt_im_train.library_irt = deeplc: predict with the DeepLC base
      model, no seed needed; per-run LOESS calibration then maps the predictions onto
      observed RT)
  python deeplc_finetune.py - <seed_psms|-> - --bands <pairs.tsv> (--multihead N | --no-finetune)
      (engine path for groups.rt_adaptation = once_per_run: several band tables, one line
      `lib_in<TAB>lib_out` each. The calibration is fitted once, the union of the bands'
      unique sequences is predicted once, and every band is written with the rewrite a
      single table gets; see `read_band_pairs`)

Both torch pools (--threads for training, --predict-threads for the whole-library
prediction) are capped at the physical cores available to the process: the distinct
sysfs `core_cpus_list` sets under the affinity mask on Linux, every physical core on Windows.
MUMDIA_DEEPLC_THREAD_CAP=N sets the cap explicitly and 0 disables it. The resolved
numbers are printed and recorded under "torch_threads" in <lib_out>.summary.json.

--shards K splits the whole-library prediction across K child processes of this script
(`--shard-worker <spec.json>`, internal). The calibration or fine-tuned model is fitted
once, here, and handed to every child; each child predicts a contiguous slice of the
unique sequences cut at a multiple of the prediction chunk, so it makes exactly the calls
the single process would have made, and the parent joins the slices in order. K=1 (the
default) is the single process. See `shard_plan` for how K and the threads per child
follow from the thread budget.
"""
import os

# --- thread caps MUST be set before numpy / torch import ---
_THREADS = os.environ.get("DEEPLC_FT_THREADS", "8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # still required so both runtimes load
os.environ["OMP_NUM_THREADS"] = "1"              # GNU OpenMP (OpenBLAS) -> single pool
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import contextlib
import gc
import hashlib
import json
import pickle
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import deeplc                                    # import before numpy (OpenMP load order)
import sys

from _deeplc_common import (  # noqa: E402  (after deeplc, as every import here)
    MIN_DEEPLC,
    MOD_RE,
    indexed_standard_bases,
    library_bases,
    load_base_model,
    quiet_deeplc_progress,
    require_version,
    unique_standard_bases,
)

require_version(deeplc, MIN_DEEPLC)
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from psm_utils import PSM, PSMList
from _torch_threads import capped_threads, thread_cap  # noqa: E402  (after deeplc, as every import here)

STD = set("ACDEFGHIKLMNPQRSTVWY")
# `MOD_RE` and the same rules over a whole Arrow column (`library_bases`,
# `unique_standard_bases`) are in `_deeplc_common`, which the shard recipe shares.
strip_mods = lambda s: re.sub(MOD_RE, "", s)
# Strip the decoy marker before prediction: a "DECOY_" peptidoform must be predicted on
# its underlying sequence, else is_std rejects it (the '_') and the decoy keeps the base
# (un-fine-tuned) iRT, landing on a different scale than the fine-tuned targets.
base_pf = lambda s: s[6:] if s.startswith("DECOY_") else s
# Unique peptidoforms per prediction call. Fixed, because the call is the unit DeepLC
# length-buckets and batches within, so the same chunks give the same numbers.
PREDICT_CHUNK = 100_000
# Torch threads per prediction shard under `--shards 0` (automatic). The survey's
# recommended layout on a 64-core host (K = 8 shards of 8 threads) and the per-shard rate
# docs/32 measured with 12 shards; not swept.
SHARD_AUTO_THREADS = 8
# Deterministic static-RAM shard cap parameters (PS-12):
# Reserve SHARD_RAM_FRACTION of total/cgroup RAM for this worker tree, subtract
# SHARD_PARENT_RESERVE_GB for parent/OS overhead, and budget
# SHARD_BASE_MEM_GB (Python + torch + DeepLC) + SHARD_CHUNK_MEM_GB * (chunk / 100k)
# per concurrent child (= 2.00 GiB/shard at the default 100k chunk).
SHARD_RAM_FRACTION = 0.70
SHARD_PARENT_RESERVE_GB = 1.5
SHARD_BASE_MEM_GB = 0.65
SHARD_CHUNK_MEM_GB = 1.35
# Transient scratch ceiling (bytes) for in-process parallel head evaluation (PS-13).
EVAL_SCRATCH_CAP_BYTES = 2 << 30
# Exit status of a prediction shard that noticed its parent had gone
# (`_exit_when_the_parent_exits`).
SHARD_ORPHANED_STATUS = 3


class PredictTimers:
    """Where the whole-library prediction spends its time, for `<lib_out>.summary.json`.

    DeepLC does not report its own phases, so this wraps the steps it runs:

    - featurisation: PSM parsing (`deeplc.core._parse_psms`), dataset construction
      (`DeepLCDataset.from_psm_list`), the length bucketing
      (`deeplc._model_ops._length_buckets`) and batch encoding
      (`DeepLCDataset.encode_batch`). Only the outermost of nested calls is timed.
    - forward: the model's forward calls, from a forward pre-hook and a forward hook on
      the module, synchronised first when the output is on a GPU. DeepLC 4.6.0 runs CPU
      batches in several threads at once, so each thread keeps its own start time and the
      total is the sum over threads, which can exceed the wall time.

    The wrappers call the original functions with the same arguments and the hooks return
    nothing, so the numbers they time are unchanged. These are private DeepLC names
    (present in 4.4.0 and 4.5.0): any that is missing leaves its total as None rather than
    failing the run. `install` restores every original on exit.
    """

    def __init__(self):
        self.featurisation = 0.0
        self.forward = 0.0
        self.have_featurisation = False
        self.have_forward = False
        self._depth = 0
        self._local = threading.local()
        self._lock = threading.Lock()

    def _timed(self, func):
        timers = self

        def wrapped(*a, **k):
            if timers._depth:
                return func(*a, **k)
            timers._depth += 1
            t0 = time.perf_counter()
            try:
                return func(*a, **k)
            finally:
                timers.featurisation += time.perf_counter() - t0
                timers._depth -= 1

        return wrapped

    def _pre_forward(self, module, args):
        self._local.t_forward = time.perf_counter()

    def _post_forward(self, module, args, output):
        t0 = getattr(self._local, "t_forward", None)
        if t0 is None:
            return
        if getattr(output, "is_cuda", False):
            torch.cuda.synchronize()
        self._local.t_forward = None
        with self._lock:
            self.forward += time.perf_counter() - t0

    @contextlib.contextmanager
    def install(self, model):
        restore = []
        try:
            import inspect

            from deeplc import _model_ops
            from deeplc import core as deeplc_core
            from deeplc.data import DeepLCDataset

            for owner, name in ((deeplc_core, "_parse_psms"), (_model_ops, "_length_buckets")):
                original = getattr(owner, name, None)
                if callable(original):
                    setattr(owner, name, self._timed(original))
                    restore.append((owner, name, original))
            for name in ("from_psm_list", "encode_batch"):
                static = inspect.getattr_static(DeepLCDataset, name, None)
                if isinstance(static, classmethod):
                    setattr(DeepLCDataset, name, classmethod(self._timed(static.__func__)))
                elif callable(static):
                    setattr(DeepLCDataset, name, self._timed(static))
                else:
                    continue
                restore.append((DeepLCDataset, name, static))
            self.have_featurisation = bool(restore)
        except Exception:  # noqa: BLE001 - timing is diagnostic, never a failure
            pass
        hooks = []
        if model is not None and hasattr(model, "register_forward_hook"):
            hooks = [model.register_forward_pre_hook(self._pre_forward),
                     model.register_forward_hook(self._post_forward)]
            self.have_forward = True
        try:
            yield self
        finally:
            for h in hooks:
                h.remove()
            for owner, name, original in reversed(restore):
                setattr(owner, name, original)

    def totals(self):
        return (round(self.featurisation, 3) if self.have_featurisation else None,
                round(self.forward, 3) if self.have_forward else None)


def is_std(pf):
    # Same predicate as `all(c in STD for c in strip_mods(base_pf(pf)))`, but the regex
    # substitution only runs when there is actually a bracketed modification to strip.
    # This is called once per library row (tens of millions), and most rows are unmodified.
    b = base_pf(pf)
    if "[" in b:
        b = strip_mods(b)
    return not (set(b) - STD)


def output_range_bounds(anchor_rt):
    """The plausible range of a calibrated retention time: [min - span, max + span] of the
    anchors' observed RT, span = max - min. None without two finite anchors.

    A multi-head calibration predicts on the scale of the run it was fitted to, so a value a
    whole anchor span beyond the first or last anchor is not a late or early peptide but a
    failed extrapolation: after a large-anchor refit 1.95% of target and 1.97% of decoy rows
    of one library came out as far as 3.8e5 s, with the ridge alpha moving erratically with
    the anchor count. Those values sit in the library and misplace windows directly.
    """
    rt = np.asarray([v for v in anchor_rt if v is not None], dtype=np.float64)
    rt = rt[np.isfinite(rt)]
    if len(rt) < 2:
        return None
    lo, hi = float(rt.min()), float(rt.max())
    span = hi - lo
    return lo - span, hi + span


def guard_output_range(values, bounds, in_place=False):
    """`values` (float64 predictions) with every finite value outside `bounds` clamped to it,
    and a record of what was done.

    Clamped rather than set non-finite: the engine refuses a library whose `predicted_irt`
    is not finite (`index.rs`), and a non-finite prediction would make `rewrite_irt` keep
    the imported value, on another scale. When nothing is out of range the array is returned
    as it came, so the written library is byte-identical to one written without the guard.
    Scans in 1Mi-row chunks so temporary masks stay small; pass `in_place=True` to clamp
    directly without allocating a copy of `values`.
    """
    n = int(len(values))
    if bounds is None:
        return values, {"bounds": None, "n_out_of_range": 0, "fraction": 0.0,
                        "predicted": n, "action": "none"}
    lo, hi = bounds
    step = 1 << 20
    n_out = 0
    if in_place:
        for s in range(0, n, step):
            sl = values[s:s + step]
            fin = np.isfinite(sl)
            below = fin & (sl < lo)
            above = fin & (sl > hi)
            nb = int(below.sum())
            na = int(above.sum())
            if nb:
                sl[below] = lo
                n_out += nb
            if na:
                sl[above] = hi
                n_out += na
        out = values
    else:
        for s in range(0, n, step):
            sl = values[s:s + step]
            fin = np.isfinite(sl)
            n_out += int((fin & ((sl < lo) | (sl > hi))).sum())
        if not n_out:
            out = values
        else:
            out = np.array(values, dtype=np.float64, copy=True)
            for s in range(0, n, step):
                sl = out[s:s + step]
                fin = np.isfinite(sl)
                below = fin & (sl < lo)
                above = fin & (sl > hi)
                if below.any():
                    sl[below] = lo
                if above.any():
                    sl[above] = hi
    record = {"bounds": [lo, hi], "n_out_of_range": n_out,
              "fraction": (n_out / n) if n else 0.0, "predicted": n,
              "action": "clamped" if n_out else "none"}
    return out, record


def apply_output_range_guard(values, anchor_rt, label="", in_place=False):
    """`guard_output_range` with the bounds of `anchor_rt`, saying on stdout what it did."""
    guarded, record = guard_output_range(values, output_range_bounds(anchor_rt),
                                         in_place=in_place)
    if record["n_out_of_range"]:
        prefix = f"[{label}] " if label else ""
        print(f"{prefix}WARNING: {record['n_out_of_range']} of {record['predicted']} calibrated "
              f"predictions ({100.0 * record['fraction']:.3f}%) lay outside "
              f"[{record['bounds'][0]:.1f}, {record['bounds'][1]:.1f}] s, one anchor span "
              f"beyond the anchors, and were clamped to it", flush=True)
    return guarded, record


def agg(a):
    a = np.asarray(a, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 else a


def holdout_cut(frac):
    """`round(frac * 1000)` of the held-out rule, rounded as rt_im_train.rs::is_holdout
    rounds it: half away from zero (`f64::round`), where Python's round() rounds half to
    even (0.0125 gives 13 there and 12 here)."""
    x = frac * 1000
    return int(x) + (x % 1 >= 0.5)


def build_reference(args):
    """The run's confident seed PSMs as a `PSMList`: peptidoform plus observed RT.

    Shared by the fine-tune and the multi-head calibration, so both adapt to exactly the
    same peptides and both honour the held-out window rule.
    """
    # Held-out window sizing: the same rule as rt_im_train.rs::is_holdout, on the same
    # base_peptide_id, so the peptides rt-im-train scores as held-out never enter the
    # fine-tune. Pin the shared contract with the exact cases the Rust unit test uses.
    hf = args.window_holdout_frac
    if not (0.0 <= hf <= 0.9):
        raise SystemExit(f"--window-holdout-frac must be in [0.0, 0.9], got {hf}")
    cut = holdout_cut(hf)
    is_holdout = lambda bid: bid % 1000 < cut
    if hf > 0.0:
        assert [299 < holdout_cut(0.3), 300 < holdout_cut(0.3),
                12 < holdout_cut(0.0125), 13 < holdout_cut(0.0125)] == [True, False, True, False]
    # reference: confident target seed PSMs (peptidoform + observed RT, seconds). Only the
    # columns the rule reads, and only the confident targets become Python objects: the
    # label and q filter runs in Arrow and keeps row order, so the dict below is built from
    # the same rows in the same order as a loop over the whole table.
    cols = ["peptidoform", "label", "spectrum_q", "observed_rt"]
    if hf > 0.0:
        cols.append("base_peptide_id")
    seed = pq.read_table(args.seed_path, columns=cols)
    confident = pc.and_(
        pc.equal(seed.column("label"), "target"),
        pc.less_equal(seed.column("spectrum_q").cast(pa.float64()),
                      pa.scalar(float(args.q_train), pa.float64())),
    )
    seed = seed.filter(confident).to_pydict()
    ref = {}
    n_held = 0
    for i in range(len(seed["peptidoform"])):
        pf = seed["peptidoform"][i]
        if is_std(pf):
            if hf > 0.0 and is_holdout(seed["base_peptide_id"][i]):
                n_held += 1
                continue
            ref[pf] = seed["observed_rt"][i]
    if hf > 0.0:
        print(f"window holdout: excluded {n_held} confident seed rows "
              f"(base_peptide_id %% 1000 < {cut}) from the fine-tune reference", flush=True)
    ref_items = list(ref.items())
    if args.max_ref and len(ref_items) > args.max_ref:
        ref_items = ref_items[: args.max_ref]
    ref_psms = PSMList(psm_list=[PSM(peptidoform=pf, retention_time=rt, spectrum_id=str(k))
                                 for k, (pf, rt) in enumerate(ref_items)])
    print(f"reference: {len(ref_psms)} confident seed peptides", flush=True)
    return ref_psms


def fit_multihead(args, ref_psms, model=None):
    """Fit DeepLC's calibration of the base model against this run.

    `deeplc.predict` returns ONE of the model's 6,543 LC-setup heads, the one named by
    `DEFAULT_TASK_NAME`, on that setup's own gradient. Calibrating it with a smooth
    increasing curve, which is what the engine's LOESS does, can stretch and bend the axis
    but cannot reorder two peptides, and different chromatography reorders peptides. So the
    ordering of one arbitrary setup survives into the result no matter how good the curve
    is.

    DeepLC 4.6.0's `LatentIRLSCalibration` maps the best-correlating pretrained setup onto
    observed retention times and regresses the residual directly on the shared 64-dimensional
    trunk projection under an absolute-error (IRLS) loss with a GCV-selected ridge penalty.
    It stays close to the pretrained setup unless the reference supports moving away from it,
    resists misidentified anchor outliers, and falls back to the stage-1 line only below 15
    distinct reference peptidoforms (the engine never calibrates on fewer than 50).

    `--calibration ridge` fits `MultiHeadRidgeCalibration` over the `--multihead` best heads
    instead. The engine asks for it on a run with a bootstrap search, for the library that is
    searched and for the refit on the anchors found, which hold few misidentifications: there
    it gave the lower held-out 95th percentile error, which is what the RT window is sized
    from, on 10 of 11 datasets (docs/08_rt_im_train.md section 4d).
    `min_distinct` keeps the head combination on a small reference, where DeepLC's default
    of 200 would fall back to a straight line on one head.
    """
    from deeplc.calibration import LatentIRLSCalibration, MultiHeadRidgeCalibration

    if args.calibration == "ridge":
        name = "multi-head ridge"
        cal = MultiHeadRidgeCalibration(n_heads=args.multihead, min_distinct=10)
    else:
        name = "latent-IRLS"
        cal = LatentIRLSCalibration()
    print(f"{name} calibration: fitting against {len(ref_psms)} anchors", flush=True)
    t0 = time.time()
    with quiet_deeplc_progress():
        cal = deeplc.calibrate(psm_list_reference=ref_psms, calibration=cal, model=model)
    n_distinct = getattr(cal, "n_distinct", None)
    detail = f", {n_distinct} distinct" if n_distinct is not None else ""
    print(f"{name} calibration: best head {getattr(cal, 'selected_model_head', '?')}"
          f"{detail}, {time.time() - t0:.1f}s", flush=True)
    return cal


def build_finetuned_model(args, ref_psms, threads):
    """Transfer-learn on the confident seed PSMs with `threads` torch CPU threads."""
    # Batch size: 0 -> auto-scale so each epoch runs ~30+ gradient steps. A fixed 512
    # underfits small references (e.g. ~4k E.coli seed = ~8 steps/epoch, never
    # converges); clamp to [16, 512].
    batch = args.batch
    if batch <= 0:
        batch = int(min(512, max(16, len(ref_psms) // 30)))
    print(f"fine-tune batch_size={batch} (~{max(1, len(ref_psms) // max(1, batch))} steps/epoch)", flush=True)

    train_kwargs = {
        "num_workers": 0,          # no DataLoader subprocesses
        "epochs": args.epochs,
        "batch_size": batch,
        "patience": args.patience,
        "device": args.device,
    }
    if args.device == "cpu":
        train_kwargs["num_threads"] = max(1, threads)   # cpu-only knob; absent in some deeplc builds
    ft_model = deeplc.finetune(ref_psms, train_kwargs=train_kwargs)   # <-- transfer learning
    print("fine-tuned model ready", flush=True)
    return ft_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib_in")
    ap.add_argument("seed_path")
    ap.add_argument("lib_out")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="where the fine-tune trains; cuda sidesteps the CPU OpenMP crash "
                         "entirely. The multi-head fit and the whole-library prediction do not "
                         "take it: DeepLC runs them on the GPU whenever torch sees one, and on "
                         "the CPU otherwise, whatever this says. For CPU predictions with a "
                         "CUDA torch, start the worker with CUDA_VISIBLE_DEVICES=-1")
    ap.add_argument("--threads", type=int, default=int(_THREADS),
                    help="torch CPU threads for training (bounded to avoid OpenMP oversubscription; cpu only). "
                         "Like --predict-threads it is capped at the physical cores available to the "
                         "process; MUMDIA_DEEPLC_THREAD_CAP sets the cap, 0 disables it")
    ap.add_argument("--predict-threads", type=int, default=0,
                    help="torch CPU threads for the whole-library prediction phase; "
                         "0 (default) reuses --threads, i.e. no change in behaviour. The "
                         "documented crash was OpenMP oversubscription during fine-tuning's "
                         "sustained BACKWARD pass; prediction is forward-only, and it is the "
                         "phase that dominates wall clock on a large library, so it can "
                         "usually take more threads. Raise it deliberately and watch the "
                         "per-chunk rate logged below. Capped at the physical cores "
                         "available to the process (MUMDIA_DEEPLC_THREAD_CAP, 0 = no cap): "
                         "past that, a second hyperthread on a busy core slows every "
                         "OpenMP-parallel op down (10:41 at 96 threads, 18:09 at 128 on a "
                         "64-core host).")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=0,
                    help="fine-tune batch size; 0 (default) auto-scales to the reference "
                         "size so every epoch has >= ~30 gradient steps. A fixed large "
                         "batch (e.g. 512) underfits small seeds: a ~4k-peptide E.coli "
                         "reference gives only ~8 steps/epoch and never converges.")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--q-train", dest="q_train", type=float, default=0.01,
                    help="max spectrum_q for a seed PSM to enter the fine-tune reference set")
    ap.add_argument("--max-ref", type=int, default=0,
                    help="cap reference PSMs (0 = all); use a small value for a smoke test")
    ap.add_argument("--window-holdout-frac", dest="window_holdout_frac", type=float, default=0.0,
                    help="exclude anchor peptides with base_peptide_id %% 1000 < round(frac*1000) "
                         "from the fine-tune reference. MUST match rt_im_train.window_holdout_frac: "
                         "rt-im-train sizes the RT window on exactly these held-out peptides, and "
                         "fine-tuning on them would leak adapter memorization into the residuals "
                         "(the rule is duplicated in rt_im_train.rs is_holdout; keep in sync)")
    ap.add_argument("--multihead", type=int, default=0, metavar="N",
                    help="instead of fine-tuning, calibrate the base model against the run's "
                         "confident anchors (see --calibration). 0 (default) is off; any "
                         "positive N enables it, and N is the number of heads --calibration "
                         "ridge combines. The engine's LOESS cannot "
                         "reorder peptides, so a single head fixes the gradient but keeps "
                         "that setup's elution order; this adapts the ordering in the "
                         "shared latent projection.")
    ap.add_argument("--calibration", choices=("latent", "ridge"), default="latent",
                    help="with --multihead: latent (default) fits LatentIRLSCalibration, "
                         "which tolerates misidentified anchors; ridge fits "
                         "MultiHeadRidgeCalibration, which the engine uses on a run with "
                         "a bootstrap search")
    ap.add_argument("--no-finetune", action="store_true",
                    help="skip the transfer learning and predict every peptidoform with the "
                         "DeepLC base model; seed_psms is ignored (pass '-'). The engine uses "
                         "this for rt_im_train.library_irt = deeplc, replacing an imported "
                         "library's iRT with predictions that per-run calibration then maps "
                         "onto observed RT")
    ap.add_argument("--shards", type=int, default=1, metavar="K",
                    help="split the whole-library prediction across K child processes, "
                         "with the calibration or fine-tuned model fitted once here and "
                         "handed to each. 1 (default) predicts in this process; 0 is "
                         "automatic, one shard per %d threads of the prediction thread "
                         "budget. The budget (--predict-threads after the thread cap) is "
                         "divided evenly, so K shards of budget/K threads each. The engine "
                         "passes rt_im_train.deeplc_predict_shards, automatic (0) by default: "
                         "on a budget of 64 threads (8 shards of 8) a six-run Astral "
                         "experiment took 18:02 against 26:00 in one process and a five-run "
                         "Orbitrap AIF experiment 21:04 against 29:47, while on a desktop at "
                         "8 threads or fewer the forward pass dominated and 4 shards of 2 "
                         "threads were no faster than 1 process of 8 (docs/08). Each child "
                         "is a Python process with torch and DeepLC "
                         "loaded (about 0.57 GB; the model itself about 35 MB). One process "
                         "when torch sees a GPU, because the prediction then runs there "
                         "whatever --device says." % SHARD_AUTO_THREADS)
    ap.add_argument("--bands", metavar="TSV", default=None,
                    help="predict several band tables in one process: one line "
                         "'lib_in<TAB>lib_out' per band, and the positional lib_in and "
                         "lib_out are '-'. The multi-head calibration is fitted once, the "
                         "union of the bands' unique sequences is predicted once (in the "
                         "order the bands list them), and each band is written with the "
                         "rewrite a single table gets, with its own <lib_out>.summary.json. "
                         "With --multihead or --no-finetune only: a fine-tune is refused "
                         "for banded runs by the engine.")
    ap.add_argument("--projection-cache", metavar="DIR", default=None,
                    help="keep the base model's run-independent trunk projection of every "
                         "predicted sequence (64 float32 each) in DIR, keyed by the DeepLC "
                         "version, the model file and the exact sequence list, and read it "
                         "back on a later call over the same sequences, so only the per-run "
                         "calibration is computed. Base model only (--multihead or "
                         "--no-finetune); a fine-tuned model has no factored head. The "
                         "values are float-equivalent to a plain prediction, not "
                         "bit-identical (the heads are evaluated in numpy from the cached "
                         "factors instead of in torch).")
    ap.add_argument("--projection-cache-default", action="store_true",
                    help="--projection-cache is the engine's default location (\"auto\"), not "
                         "a directory the configuration names: a DeepLC without the factored "
                         "prediction matrix (before 4.5.0) is then reported in a plain line "
                         "rather than a warning, and the prediction is the same either way.")
    ap.add_argument("--predict-chunk", type=int, default=PREDICT_CHUNK, metavar="N",
                    help="unique peptidoforms per prediction call (default %d). Shards are "
                         "cut at multiples of it. Changing it changes how DeepLC batches the "
                         "sequences, so it is a test knob, not a tuning one." % PREDICT_CHUNK)
    ap.add_argument("--seed", type=int, default=0,
                    help="seed numpy and torch before fine-tuning, so two runs on the same "
                         "input draw the same weights. Unseeded, the draw varies enough to "
                         "change results: on the AIF benchmark the held-out RT window p95 "
                         "varied 150-211 s across two draws of one arm, worth about 2 percent "
                         "of peptides, which made single-run comparisons of window sizing or "
                         "library variants unreadable. Kernel-level nondeterminism remains, "
                         "so this narrows the variance rather than removing it.")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False "
                         "(wrong env? need a +cuXXX torch build)")
    # Seed before anything touches an RNG: DeepLC's transfer learning shuffles and
    # initialises, and an unseeded draw is the largest source of run-to-run
    # variation in the whole pipeline (docs/14_build_test_deploy_gotchas.md).
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"seed={args.seed} (numpy, torch"
          f"{', cuda' if torch.cuda.is_available() else ''}); "
          "training kernels are not guaranteed bit-for-bit deterministic", flush=True)

    # Bound torch's own thread pool; only one OpenMP pool spins now (matters on cpu). Both
    # the training and the prediction pool are capped at the physical cores this process
    # may use (`_torch_threads.thread_cap`); a request at or below the cap is taken as given.
    cap, cap_why = thread_cap("MUMDIA_DEEPLC_THREAD_CAP", "auto")
    train_threads = capped_threads(args.threads, cap)
    predict_asked = args.predict_threads if args.predict_threads > 0 else args.threads
    predict_threads = capped_threads(predict_asked, cap)
    thread_record = {
        "requested_train": max(1, args.threads),
        "requested_predict": max(1, predict_asked),
        "cap": cap,
        "cap_source": cap_why,
        "train": train_threads,
        "predict": predict_threads,
    }
    torch.set_num_threads(train_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialized
    if args.device == "cuda":
        print(f"device=cuda gpu={torch.cuda.get_device_name(0)}; compute off the CPU OpenMP pools", flush=True)
    else:
        print(f"device=cpu torch threads={torch.get_num_threads()} interop=1; OMP/BLAS pinned to 1", flush=True)
    # Nothing here hands DeepLC a device for the multi-head fit or the prediction, and
    # DeepLC 4.5.0 then places the model on the GPU whenever torch sees one
    # (`_model_ops.load_model`), so --device moves the fine-tune's training only. Measured on
    # an RTX 4090 with a CUDA torch: `--device cpu` predicted on cuda:0, at most 1.2e-3 from
    # the CPU values, so not bit-identical. The shard plan follows where the prediction runs.
    predict_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"prediction device={predict_device} (DeepLC's choice; --device sets the "
          f"fine-tune's training device only)", flush=True)
    if predict_device == "cuda" and args.device == "cpu":
        # The variable has to be set before torch is imported, so it is the caller's to
        # set: this module imports DeepLC before it reads its arguments.
        print("--device cpu does not move the prediction: it runs on the GPU, and its values "
              "differ from the CPU's in the last digits. Set CUDA_VISIBLE_DEVICES=-1 in the "
              "worker's environment for CPU predictions", flush=True)
    print(f"torch thread cap {cap if cap > 0 else 'none'} ({cap_why}): training "
          f"{train_threads} of {thread_record['requested_train']} asked, prediction "
          f"{predict_threads} of {thread_record['requested_predict']} asked", flush=True)
    if (train_threads < thread_record["requested_train"]
            or predict_threads < thread_record["requested_predict"]):
        print("the thread cap lowered the requested torch threads; set "
              "MUMDIA_DEEPLC_THREAD_CAP=0 to take the request as given", flush=True)

    # Wall time per phase, in seconds, for the summary (survey P0). None where a phase did
    # not run or could not be measured.
    if args.multihead and args.no_finetune:
        raise SystemExit("--multihead and --no-finetune are alternatives: the first "
                         "calibrates the base model against this run, the second predicts "
                         "from it uncalibrated")
    if args.multihead < 0:
        raise SystemExit(f"--multihead must be >= 0, got {args.multihead}")
    if args.predict_chunk < 1:
        raise SystemExit(f"--predict-chunk must be >= 1, got {args.predict_chunk}")
    timings = {}
    band_pairs = read_band_pairs(args) if args.bands else None

    calibration = None
    base_model = None
    timings["model_load"] = None
    timings["reference"] = None
    timings["fit"] = None
    if args.multihead:
        t_phase = time.perf_counter()
        base_model = load_base_model()
        timings["model_load"] = round(time.perf_counter() - t_phase, 3)
        t_phase = time.perf_counter()
        ref_psms = build_reference(args)
        timings["reference"] = round(time.perf_counter() - t_phase, 3)
        t_phase = time.perf_counter()
        calibration = fit_multihead(args, ref_psms, model=base_model)
        timings["fit"] = round(time.perf_counter() - t_phase, 3)
        ft_model = None
        # Only the anchors' observed RT (the output-range guard) and their count are read
        # from here on, so the PSM objects go before the prediction.
        ref_rts = [psm.retention_time for psm in ref_psms]
        n_ref = len(ref_psms)
        del ref_psms
        gc.collect()
        pa.default_memory_pool().release_unused()
    elif args.no_finetune:
        ft_model = None
        print("no-finetune: predicting with the DeepLC base model (seed ignored)", flush=True)
    else:
        t_phase = time.perf_counter()
        ref_psms = build_reference(args)
        timings["reference"] = round(time.perf_counter() - t_phase, 3)
        # The fine-tune loads its own copy of the model inside `deeplc.finetune`, so that
        # load is part of "fit" here.
        t_phase = time.perf_counter()
        ft_model = build_finetuned_model(args, ref_psms, train_threads)
        timings["fit"] = round(time.perf_counter() - t_phase, 3)
        del ref_psms
        gc.collect()
        pa.default_memory_pool().release_unused()

    t_phase = time.perf_counter()
    if band_pairs is None:
        # Only `peptidoform` now: the whole table is streamed in `write_library_positions`,
        # so `predicted_irt` is never held across prediction or materialized whole.
        lib = pq.read_table(args.lib_in, columns=["peptidoform"])
    else:
        # Only the sequences now; each band's whole table is streamed when it is written.
        lib = None
        band_bases = [_read_band_bases(src) for src, _ in band_pairs]
    timings["read_library"] = round(time.perf_counter() - t_phase, 3)

    # Deduplicate and predict on the DECOY_-stripped underlying sequence so decoys are
    # fine-tuned onto the same iRT scale as targets (shift-decoys reuse their target's
    # prediction; reverse-decoys get their reversed-sequence prediction).
    t_phase = time.perf_counter()
    if band_pairs is None:
        bases = library_bases(lib.column("peptidoform"))
        del lib
        # Single-pass dictionary encoding yields both `uniq` and each row's int32 position
        # in it, so the row sequences are not held through prediction.
        uniq, row_pos = indexed_standard_bases(bases)
        del bases
        band_pos = None
    else:
        # The union over the bands, in the order the bands list the sequences, and every
        # band row's position in it. A sequence shared by bands (charge states of one
        # peptidoform fall in different m/z bands; window overlaps put rows in two) is
        # predicted once instead of once per band.
        uniq, band_pos = union_positions(band_bases)
        del band_bases
        row_pos = None
    gc.collect()
    pa.default_memory_pool().release_unused()
    timings["unique"] = round(time.perf_counter() - t_phase, 3)
    n_uniq = len(uniq)
    chunk = args.predict_chunk
    ram_bytes = static_memory_bytes()
    n_shards, shard_threads, shard_note = shard_plan(
        args.shards, predict_threads, n_uniq, chunk, predict_device == "cuda",
        ram_bytes=ram_bytes)
    which = (
        f"the base model calibrated with {type(calibration).__name__}"
        if calibration is not None
        else "the DeepLC base model"
        if ft_model is None
        else "the fine-tuned model"
    )
    shard_record = {
        "requested": args.shards,
        "used": n_shards,
        "threads_per_shard": shard_threads,
        "chunk": chunk,
        "plan": shard_note,
        "device": predict_device,
        "ram_cap_gib": round(ram_bytes / float(1 << 30), 2) if ram_bytes is not None else None,
    }
    t_pred0 = time.time()
    cache_record = None
    values = None
    if args.projection_cache and ft_model is not None:
        print("projection cache: not used with a fine-tuned model, which has no factored "
              "head; predicting as usual", flush=True)
    if args.projection_cache and ft_model is None:
        if base_model is None:
            t_phase = time.perf_counter()
            base_model = load_base_model()
            timings["model_load"] = round(time.perf_counter() - t_phase, 3)
        # A miss computes the projection in the prediction's own shard plan (K processes of
        # `shard_threads`), which is what a plain prediction of the same library costs; one
        # process on the whole budget took twice as long once sharding was the default (an
        # entrapment run 3:15 -> 6:28). This process then evaluates the heads, and a hit
        # does only that, so it keeps the single-process budget.
        if predict_threads != torch.get_num_threads():
            torch.set_num_threads(predict_threads)
        # Handed over in a holder, as `predict_sharded` takes the fine-tuned model, so a
        # sharded miss can release this process's copy while the children project.
        held = {"model": base_model, "uniq": uniq}
        base_model = uniq = None
        values, cache_record, timers = predict_from_projections(
            held, calibration, chunk, args.projection_cache,
            default_dir=args.projection_cache_default, shards=n_shards,
            shard_threads=shard_threads,
            scratch_base=os.path.dirname(os.path.abspath(
                args.lib_out if band_pairs is None else band_pairs[0][1])),
            eval_threads=predict_threads, ram_bytes=ram_bytes)
        base_model = held.get("model")
        uniq = held.get("uniq")
        del held
        if values is not None:
            n_shards = max(1, cache_record.get("shards") or 1)
            shard_record["used"] = n_shards
            shard_record["plan"] = ("projection cache hit" if cache_record["hit"] else
                                    "projection cache miss in %d process(es)" % n_shards)
            per = cache_record.get("per_shard")
            if per:
                shard_record["per_shard"] = per
                # Summed over the shards, as for a sharded prediction: process-seconds.
                for key in ("featurisation", "forward"):
                    parts = [p.get(key) for p in per]
                    timings[key] = (None if any(v is None for v in parts)
                                    else round(sum(parts), 3))
            else:
                timings["featurisation"], timings["forward"] = timers.totals()
    if values is None and uniq is None:
        if band_pairs is None:
            _b = library_bases(pq.read_table(args.lib_in, columns=["peptidoform"]).column("peptidoform"))
            uniq = unique_standard_bases(_b)
            del _b
        else:
            _bb = [_read_band_bases(src) for src, _ in band_pairs]
            _chunks = [c for b in _bb for c in b.chunks]
            uniq = (unique_standard_bases(pa.chunked_array(_chunks, type=pa.large_string()))
                    if _chunks else pa.array([], pa.large_string()))
            del _bb, _chunks
        gc.collect()
        pa.default_memory_pool().release_unused()
    if values is not None:
        pass  # predicted from the projection cache
    elif n_shards == 1:
        if ft_model is None and base_model is None:
            t_phase = time.perf_counter()
            base_model = load_base_model()
            timings["model_load"] = round(time.perf_counter() - t_phase, 3)
        model = ft_model if ft_model is not None else base_model
        if shard_threads != torch.get_num_threads():
            torch.set_num_threads(shard_threads)
        print(f"predicting {n_uniq} unique standard peptidoforms with {which} "
              f"(torch threads={torch.get_num_threads()})", flush=True)
        values, timers = predict_values(uniq, model, calibration, chunk)
        timings["featurisation"], timings["forward"] = timers.totals()
        uniq = model = None
        gc.collect()
        pa.default_memory_pool().release_unused()
    else:
        print(f"predicting {n_uniq} unique standard peptidoforms with {which} in "
              f"{n_shards} processes of {shard_threads} torch threads ({shard_note})",
              flush=True)
        # The parent predicts nothing while it shards and every child loads its own model,
        # so this process lets go of its copies before the children start: the base model
        # the multi-head fit used, and the fine-tuned model once `predict_sharded` has
        # saved it for the children (it is handed over in `fitted` for that reason).
        fitted = {"model": ft_model, "calibration": calibration, "uniq": uniq}
        ft_model = base_model = uniq = None
        gc.collect()
        pa.default_memory_pool().release_unused()
        values, per_shard = predict_sharded(
            n_shards, shard_threads, chunk, fitted,
            args.lib_out if band_pairs is None else band_pairs[0][1])
        shard_record["per_shard"] = per_shard
        # Summed over the shards, so these are process-seconds rather than wall time.
        for key in ("featurisation", "forward"):
            parts = [p.get(key) for p in per_shard]
            timings[key] = None if any(v is None for v in parts) else round(sum(parts), 3)
    timings["predict"] = round(time.time() - t_pred0, 3)
    ft_model = base_model = uniq = None
    gc.collect()
    pa.default_memory_pool().release_unused()
    # The multi-head output-range guard: one place after every prediction path (one process,
    # the projection cache and the shards), before the library is rewritten.
    range_record = None
    if calibration is not None:
        values, range_record = apply_output_range_guard(values, ref_rts, in_place=True)
    print(f"prediction phase: {time.time() - t_pred0:.1f}s total "
          f"(featurisation {_fmt_s(timings['featurisation'])}, "
          f"forward pass {_fmt_s(timings['forward'])}"
          f"{', summed over shards' if n_shards > 1 else ''})", flush=True)

    # Check finiteness on float64 before narrowing to float32, then release float64 `values`
    # (8*U -> 5*U bytes) before streaming the output table(s).
    val_finite = np.isfinite(values)
    val_f32 = values.astype(np.float32)
    del values
    gc.collect()
    pa.default_memory_pool().release_unused()

    if band_pairs is not None:
        write_bands(band_pairs, band_pos, n_uniq, val_f32, val_finite, which, thread_record,
                    shard_record, timings,
                    multihead_record(calibration, args.multihead, n_ref, range_record)
                    if calibration is not None else None,
                    cache_record)
        return

    summary, dt_rewrite, dt_write = write_library_positions(
        args.lib_in, args.lib_out, row_pos, val_f32, val_finite, n_uniq)
    del row_pos, val_f32, val_finite
    gc.collect()
    pa.default_memory_pool().release_unused()
    timings["rewrite"] = round(dt_rewrite, 3)
    timings["write"] = round(dt_write, 3)
    summary["model"] = which
    summary["lib_in"] = args.lib_in
    summary["lib_out"] = args.lib_out
    summary["unique_predicted"] = n_uniq
    summary["torch_threads"] = thread_record
    summary["shards"] = shard_record
    summary["timings_s"] = timings
    if cache_record is not None:
        summary["projection_cache"] = cache_record
    if calibration is not None:
        summary["multihead"] = multihead_record(calibration, args.multihead, n_ref,
                                                range_record)
    with open(args.lib_out + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote library with re-predicted iRT ({which}): {args.lib_out}")
    print(f"  rows={summary['rows']} repredicted={summary['repredicted']} "
          f"retained_imported={summary['retained_imported']} "
          f"(non-standard residues {summary['retained_non_standard']}, "
          f"no finite prediction {summary['retained_no_prediction']})")
    if summary["retained_imported"]:
        print(f"WARNING: {summary['retained_imported']} of {summary['rows']} rows "
              f"({100.0 * summary['retained_imported'] / max(1, summary['rows']):.2f}%) keep "
              f"their imported iRT, which is on the imported model's scale, not {which}'s; "
              f"the counts are in {args.lib_out}.summary.json", flush=True)


def multihead_record(calibration, requested, anchors, output_range=None):
    """What the base-model calibration chose, so two runs can be compared.

    A thread-count or version change moves the reference predictions in the last bits, and
    the survey's validation asks whether the selected head stayed the same. The output-range
    guard's record (`guard_output_range`: how many predictions were clamped and their
    fraction) shows an unstable fit. None of these are read back by the engine.
    """
    idx = getattr(calibration, "_head_idx", None)
    ridge = getattr(calibration, "_ridge", None)
    alpha = getattr(ridge, "alpha_", None)
    best = getattr(calibration, "selected_model_head", None)
    n_distinct = getattr(calibration, "n_distinct", None)
    return {
        "calibration": type(calibration).__name__,
        "heads_requested": int(requested),
        "anchors": int(anchors),
        "n_distinct": None if n_distinct is None else int(n_distinct),
        "heads": None if idx is None else [int(h) for h in idx],
        "best_head": None if best is None else int(best),
        "ridge_alpha": None if alpha is None else float(alpha),
        "output_range": output_range,
    }


def read_band_pairs(args):
    """The `(lib_in, lib_out)` pairs of `--bands`, validated against the other arguments.

    One line per band, `lib_in<TAB>lib_out`; blank lines are skipped. The positional
    lib_in and lib_out must be '-', so a call cannot mean both a single table and a band
    list. A fine-tune is refused: the engine trains no fine-tune for a banded run, and one
    fitted here would be applied to every band without that decision being made.
    """
    if args.lib_in != "-" or args.lib_out != "-":
        raise SystemExit("--bands takes its tables from the TSV; pass '-' for the "
                         "positional lib_in and lib_out")
    if not (args.multihead or args.no_finetune):
        raise SystemExit("--bands needs --multihead N or --no-finetune; a fine-tune is not "
                         "supported for band tables")
    pairs = []
    with open(args.bands, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2 or not all(parts):
                raise SystemExit(f"{args.bands}:{n}: expected 'lib_in<TAB>lib_out', got {line!r}")
            pairs.append((parts[0], parts[1]))
    if not pairs:
        raise SystemExit(f"{args.bands} lists no band")
    outs = [o for _, o in pairs]
    if len(set(outs)) != len(outs):
        raise SystemExit(f"{args.bands} writes the same output twice")
    return pairs


def _read_band_bases(src):
    """Read one band's DECOY_-stripped `peptidoform` column as `pa.large_string()`.

    Casting chunk-by-chunk on read prevents `union_positions` from duplicating every band
    together when widening `string` arrays past the 2 GiB offset limit.
    """
    col = pq.read_table(src, columns=["peptidoform"]).column("peptidoform")
    b = library_bases(col)
    del col
    if pa.types.is_large_string(b.type):
        return b
    chunks = [c.cast(pa.large_string()) for c in b.chunks]
    del b
    return pa.chunked_array(chunks, type=pa.large_string())


def union_positions(band_bases):
    """The union of the bands' standard sequences and each band row's position in it.

    `band_bases` holds each band's DECOY_-stripped sequences (`library_bases`). The union
    is `unique_standard_bases` over the bands' rows in band order, so for a single band it
    is exactly the set, in exactly the order, a single-table call predicts. Positions come
    from one dictionary encoding over all the rows, rather than one hash table per band,
    and are written directly into independent per-band `int32` arrays: -1 where a row's
    sequence is not in the union (non-standard residues), which is what `rewrite_irt`
    calls not found.
    """
    chunks = [
        c if pa.types.is_large_string(c.type) else c.cast(pa.large_string())
        for b in band_bases
        for c in b.chunks
    ]
    lengths = [len(b) for b in band_bases]
    if not chunks:
        return pa.array([], pa.large_string()), [np.empty(n, dtype=np.int32) for n in lengths]
    all_bases = pa.chunked_array(chunks, type=pa.large_string())
    return indexed_standard_bases(all_bases, lengths=lengths)


def write_bands(band_pairs, band_pos, n_uniq, val_f32, val_finite, which, thread_record,
                shard_record, timings, multihead, cache_record=None):
    """Rewrite and write every band of a `--bands` call, each with its own summary.

    Each band is streamed through `write_library_positions`, rewriting its `predicted_irt`
    from the union's predictions by the same rule as a single table. Each
    `<lib_out>.summary.json` carries the band's own counts and the shared model, thread,
    shard and timing records, plus `bands` (how many, which one, and the size of the union
    that was predicted).
    """
    t_rewrite = t_write = 0.0
    totals = {"rows": 0, "repredicted": 0, "retained_imported": 0}
    summaries = []
    for j, ((src, dst), pos) in enumerate(zip(band_pairs, band_pos)):
        summary, dt_rewrite, dt_write = write_library_positions(
            src, dst, pos, val_f32, val_finite, n_uniq)
        band_pos[j] = None
        del pos
        pa.default_memory_pool().release_unused()
        t_rewrite += dt_rewrite
        t_write += dt_write
        summary["model"] = which
        summary["lib_in"] = src
        summary["lib_out"] = dst
        summary["unique_predicted"] = n_uniq
        summary["bands"] = {"count": len(band_pairs), "index": j, "union_unique": n_uniq}
        summaries.append(summary)
        for k in totals:
            totals[k] += summary[k]
    timings["rewrite"] = round(t_rewrite, 3)
    timings["write"] = round(t_write, 3)
    for summary in summaries:
        summary["torch_threads"] = thread_record
        summary["shards"] = shard_record
        summary["timings_s"] = timings
        if cache_record is not None:
            summary["projection_cache"] = cache_record
        if multihead is not None:
            summary["multihead"] = multihead
        with open(summary["lib_out"] + ".summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print(f"wrote {len(band_pairs)} band libraries with re-predicted iRT ({which}), "
          f"{n_uniq} unique sequences predicted once for all of them")
    print(f"  rows={totals['rows']} repredicted={totals['repredicted']} "
          f"retained_imported={totals['retained_imported']}")
    if totals["retained_imported"]:
        print(f"WARNING: {totals['retained_imported']} of {totals['rows']} band rows keep "
              f"their imported iRT, which is on the imported model's scale, not {which}'s; "
              f"the counts are in each band's <lib_out>.summary.json", flush=True)


def _fmt_s(value):
    return "n/a" if value is None else f"{value:.1f}s"


def predict_values(uniq, model, calibration, chunk, label=""):
    """Predictions (float64, aligned with `uniq`) in `chunk`-sized calls, and their timers.

    The single loop both the one-process path and every shard run, so a shard makes exactly
    the calls the one process would have made over the same slice.
    """
    # Only needed to satisfy `predict_and_calibrate`, which parses a reference before it
    # notices the calibration is already fitted.
    ref_for_transform = ref_psms_for_transform(calibration, None)
    values = np.empty(len(uniq), dtype=np.float64)
    timers = PredictTimers()
    prefix = f"[{label}] " if label else ""
    # DeepLC's progress writer emits one blank line per update when stdout is not a
    # terminal, and the engine inherits this worker's stdout, so a real run was 98%
    # blank lines. The per-chunk progress printed inside the loop is not blank and
    # still comes through.
    with quiet_deeplc_progress(), timers.install(model):
        for s in range(0, len(uniq), chunk):
            t0 = time.time()
            batch = uniq.slice(s, chunk).to_pylist()
            if calibration is not None:
                # The calibration is already fitted, so this only predicts and transforms: it
                # pulls the head columns the ridge reads rather than materialising all 6,543,
                # which at library scale would be terabytes. The reference is passed again
                # because the signature requires one; the fitting step is skipped.
                p = agg(deeplc.predict_and_calibrate(
                    batch, psm_list_reference=ref_for_transform, calibration=calibration,
                    model=model))
            else:
                p = agg(deeplc.predict(batch, model=model))
            # A structurally short or long answer is a broken predictor, not a set of
            # unsupported peptidoforms: zipping it silently paired predictions with the wrong
            # peptidoforms and left the tail on its imported value (docs/30 R6).
            if len(p) != len(batch):
                raise SystemExit(
                    f"DeepLC returned {len(p)} predictions for {len(batch)} peptidoforms in one "
                    f"batch; refusing to rewrite the library from a malformed response")
            values[s:s + len(batch)] = p
            done = min(s + chunk, len(uniq))
            dt = time.time() - t0
            rate = len(batch) / dt if dt > 0 else float("inf")
            eta = (len(uniq) - done) / rate if rate > 0 else float("nan")
            print(f"  {prefix}{done}/{len(uniq)}  {dt:.1f}s for this chunk "
                  f"({rate:.0f} peptidoforms/s, ETA {eta / 60:.1f} min)", flush=True)
    return values, timers


def _sequence_digest(uniq, h):
    """Feed the exact bytes of every sequence in `uniq`, in order, to the hash `h`.

    Offsets are re-based per slice so the digest depends on the strings only, not on how
    the Arrow array happens to be sliced or chunked.
    """
    arr = uniq.cast(pa.large_string())
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    step = 1_000_000
    for a in range(0, len(arr), step):
        part = arr.slice(a, step)
        offsets = np.frombuffer(part.buffers()[1], dtype=np.int64)[
            part.offset:part.offset + len(part) + 1]
        data = part.buffers()[2]
        start, stop = int(offsets[0]), int(offsets[-1])
        h.update(offsets - start)
        if data is not None and stop > start:
            h.update(memoryview(data)[start:stop])


def projection_cache_key(uniq, model_path):
    """Hex key of a cached projection: the DeepLC version, the model file, the sequences."""
    h = hashlib.blake2b(digest_size=20)
    h.update(("deeplc=%s;" % getattr(deeplc, "__version__", "")).encode())
    with open(model_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    h.update(b";sequences=%d;" % len(uniq))
    _sequence_digest(uniq, h)
    return h.hexdigest()


def mark_used(entry_dir):
    """Record that the cache entry at `entry_dir` was used now: its `last_used` file, whose
    modification time the engine's cache bound orders entries by (`mumdia::cache`), so the
    least recently used ones are removed first and one read within the last hour never is.
    A cache that cannot be written still serves the read."""
    try:
        with open(os.path.join(entry_dir, "last_used"), "w", encoding="utf-8") as fh:
            fh.write("%d\n" % int(time.time()))
    except OSError:
        pass


def create_npy_file(path, shape, dtype=np.float32):
    """Create a `.npy` file with a v1.0 header and pre-sized data region; return header length."""
    dt = np.dtype(dtype)
    rows, cols = int(shape[0]), int(shape[1])
    header = {
        "descr": np.lib.format.dtype_to_descr(dt),
        "fortran_order": False,
        "shape": (rows, cols),
    }
    with open(path, "wb") as fh:
        np.lib.format.write_array_header_1_0(fh, header)
        header_len = fh.tell()
        fh.truncate(header_len + rows * cols * dt.itemsize)
    return header_len


def read_npy_header(path):
    """Read and size-validate a `.npy` header without memory-mapping."""
    with open(path, "rb") as fh:
        major, minor = np.lib.format.read_magic(fh)
        if (major, minor) == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fh)
        elif (major, minor) == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fh)
        elif (major, minor) == (3, 0):
            shape, fortran_order, dtype = np.lib.format._read_array_header(fh, version=(3, 0))
        else:
            raise ValueError(f"unsupported .npy format version {(major, minor)}")
        data_offset = fh.tell()
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
    expected_bytes = data_offset + n_elems * dtype.itemsize
    if file_size < expected_bytes:
        raise ValueError(
            f"truncated .npy file: {file_size} bytes, expected at least {expected_bytes}")
    return shape, dtype, bool(fortran_order), data_offset


def write_npy_block(fh, data_offset, row_start, rank, block):
    """Write a contiguous `(rows, rank)` float32 block at `row_start` using direct file I/O."""
    buf = np.ascontiguousarray(block, dtype=np.float32)
    if buf.ndim != 2 or buf.shape[1] != rank:
        raise ValueError(f"expected block of shape (rows, {rank}), got {buf.shape}")
    if buf.shape[0] == 0:
        return
    fh.seek(data_offset + int(row_start) * int(rank) * 4)
    fh.write(memoryview(buf).cast("B"))


def read_npy_block(fh, data_offset, row_start, row_count, rank, dtype=np.float32, buf=None):
    """Read `(row_count, rank)` rows starting at `row_start` using direct file I/O."""
    dt = np.dtype(dtype)
    shape = (int(row_count), int(rank))
    if (buf is not None and buf.shape == shape and buf.dtype == dt
            and buf.flags.c_contiguous):
        arr = buf
    else:
        arr = np.empty(shape, dtype=dt)
    nbytes = shape[0] * shape[1] * dt.itemsize
    if nbytes == 0:
        return arr
    offset = data_offset + int(row_start) * int(rank) * dt.itemsize
    fh.seek(offset)
    mv = memoryview(arr).cast("B")
    got = 0
    while got < nbytes:
        n = fh.readinto(mv[got:])
        if not n:
            raise EOFError(f"unexpected EOF reading .npy block at byte {offset + got}")
        got += n
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fh.fileno(), offset, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    return arr


def write_uniq_ipc(uniq, path, chunk):
    """Write `uniq` to one uncompressed Arrow IPC file split into `chunk`-row batches."""
    schema = pa.schema([("seq", uniq.type)])
    with pa.OSFile(path, "wb") as sink:
        with pa.ipc.new_file(sink, schema) as writer:
            for a in range(0, len(uniq), chunk):
                part = uniq.slice(a, chunk)
                if isinstance(part, pa.ChunkedArray):
                    part = part.combine_chunks()
                writer.write_batch(pa.record_batch([part], schema=schema))


def _compile_multihead_calibration(calibration, head):
    """Compile a fitted `MultiHeadRidgeCalibration` into GIL-free per-head spline specs.

    Returns `None` for any calibration that does not match the exact `SplineTransformer`
    (`extrapolation="constant"`, `include_bias=True`, dense output, `handle_missing != "zeros"`)
    + `LinearRegression` + left/right trail + `ridge` layout, falling back transparently to
    `FactoredPredictionMatrix`.
    """
    if calibration is None or not getattr(calibration, "is_fitted", False):
        return None
    head_idx = getattr(calibration, "_head_idx", None)
    head_cals = getattr(calibration, "_head_calibrations", None)
    ridge = getattr(calibration, "_ridge", None)
    if (head_idx is None or head_cals is None or len(head_idx) == 0
            or len(head_idx) != len(head_cals)
            or ridge is None or not callable(getattr(ridge, "predict", None))):
        return None
    heads = []
    max_nb = 0
    for hc in head_cals:
        model_main = getattr(hc, "_model_main", None)
        model_left = getattr(hc, "_model_left", None)
        model_right = getattr(hc, "_model_right", None)
        cmin = getattr(hc, "_calibrate_min", None)
        cmax = getattr(hc, "_calibrate_max", None)
        if (model_main is None or model_left is None or model_right is None
                or not callable(getattr(model_left, "predict", None))
                or not callable(getattr(model_right, "predict", None))
                or cmin is None or cmax is None):
            return None
        try:
            cmin_f = float(cmin)
            cmax_f = float(cmax)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(cmin_f) and np.isfinite(cmax_f) and cmin_f < cmax_f):
            return None
        steps = getattr(model_main, "steps", None)
        if steps is None or len(steps) != 2:
            return None
        st = steps[0][1]
        lr = steps[1][1]
        bsplines = getattr(st, "bsplines_", None)
        deg = getattr(st, "degree", None)
        if (bsplines is None or len(bsplines) != 1
                or isinstance(deg, bool) or not isinstance(deg, (int, np.integer)) or int(deg) < 1
                or getattr(st, "extrapolation", None) != "constant"
                or getattr(st, "include_bias", None) is not True
                or getattr(st, "sparse_output", False)
                or getattr(st, "handle_missing", "error") == "zeros"):
            return None
        deg_i = int(deg)
        t_k = np.asarray(bsplines[0].t, dtype=np.float64)
        if t_k.ndim != 1:
            return None
        nb = len(t_k) - deg_i - 1
        if nb <= 0 or not (t_k[nb] > t_k[deg_i]):
            return None
        coef = getattr(lr, "coef_", None)
        ic = getattr(lr, "intercept_", None)
        if (not isinstance(coef, np.ndarray) or coef.ndim != 1 or coef.shape != (nb,)
                or coef.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
                or not np.isscalar(ic)):
            return None
        if nb > max_nb:
            max_nb = nb
        heads.append((t_k, deg_i, nb, coef, ic, cmin_f, cmax_f, model_left, model_right, hc))
    idx = np.asarray(head_idx, dtype=np.intp)
    emb_s = np.ascontiguousarray(head[0][idx], dtype=np.float32)
    scale_s = np.ascontiguousarray(head[1][idx], dtype=np.float32)
    shift_s = np.ascontiguousarray(head[2][idx], dtype=np.float32)
    return {
        "emb_s": emb_s,
        "scale_s": scale_s,
        "shift_s": shift_s,
        "heads": heads,
        "ridge": ridge,
        "max_nb": max_nb,
    }


def _eval_compiled_head(x32, hspec, rows_idx):
    """Evaluate one compiled B-spline + linear trail head bit-identically without the GIL."""
    t_k, deg, nb, coef, ic, cmin, cmax, model_left, model_right, hc = hspec
    n = len(x32)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(x32).all():
        return np.asarray(hc.transform(x32), dtype=np.float64)
    x64 = np.clip(x32.astype(np.float64), t_k[deg], t_k[nb])
    j = np.searchsorted(t_k, x64, side="right") - 1
    np.clip(j, deg, nb - 1, out=j)
    b = np.zeros((deg + 1, n), dtype=np.float64)
    b[0] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        for d in range(1, deg + 1):
            saved = np.zeros(n, dtype=np.float64)
            for r in range(d):
                left = x64 - t_k[j + 1 + r - d]
                right = t_k[j + 1 + r] - x64
                denom = right + left
                term = np.where(denom != 0.0, b[r] / denom, 0.0)
                b[r] = saved + right * term
                saved = left * term
            b[d] = saved
    xbs = np.zeros((n, nb), dtype=np.float32)
    b32 = b.astype(np.float32)
    for r in range(deg + 1):
        xbs[rows_idx, j - deg + r] = b32[r]
    y = np.asarray(xbs @ coef + ic, dtype=np.float64)
    below = x32 < cmin
    if below.any():
        y[below] = model_left.predict(x32[below].reshape(-1, 1))
    above = x32 > cmax
    if above.any():
        y[above] = model_right.predict(x32[above].reshape(-1, 1))
    return y


def _resolve_eval_workers(eval_threads, compiled, block_rows, n_blocks,
                          ram_bytes=None, scratch_cap=EVAL_SCRATCH_CAP_BYTES):
    """Bound in-process evaluation threads by cores, heads/blocks, and transient scratch RAM."""
    t = max(1, int(eval_threads or 1))
    if compiled is not None:
        per_thread = max(1, int(block_rows)) * (int(compiled["max_nb"]) * 4 + 9 * 8)
        cap = int(scratch_cap)
        if ram_bytes is not None:
            cap = min(cap, max(256 << 20, int(ram_bytes * 0.25)))
        mem_w = max(1, cap // per_thread)
        return max(1, min(t, len(compiled["heads"]), mem_w))
    return max(1, min(t, max(1, int(n_blocks))))


def evaluate_projection_block(block, head, calibration, default_head, compiled=None, pool=None):
    """Evaluate one contiguous `(rows, rank)` projection block into float64 predictions."""
    if calibration is None:
        emb_d = np.atleast_2d(np.asarray(head[0][default_head], dtype=np.float32))
        scale_d = np.atleast_1d(np.asarray(head[1][default_head], dtype=np.float32))
        shift_d = np.atleast_1d(np.asarray(head[2][default_head], dtype=np.float32))
        p = np.asarray(((block @ emb_d.T) * scale_d + shift_d)[:, 0], dtype=np.float64)
    elif compiled is not None:
        cols32 = (block @ compiled["emb_s"].T) * compiled["scale_s"] + compiled["shift_s"]
        rows_idx = np.arange(len(block), dtype=np.intp)
        n_heads = len(compiled["heads"])
        out_c = np.empty((len(block), n_heads), dtype=np.float64)
        if pool is not None:
            def _run_head(i):
                out_c[:, i] = _eval_compiled_head(cols32[:, i], compiled["heads"][i], rows_idx)
            list(pool.map(_run_head, range(n_heads)))
        else:
            for i in range(n_heads):
                out_c[:, i] = _eval_compiled_head(cols32[:, i], compiled["heads"][i], rows_idx)
        p = np.asarray(compiled["ridge"].predict(out_c), dtype=np.float64)
    else:
        from deeplc._factored import FactoredPredictionMatrix

        source = FactoredPredictionMatrix(block, head[0], head[1], head[2])
        p = agg(calibration.transform(source))
    if len(p) != len(block):
        raise SystemExit(f"the cached projection gave {len(p)} values for {len(block)} "
                         f"sequences")
    return p


def evaluate_projections_file(proj_path, data_offset, rows, rank, head, calibration,
                              default_head, chunk, eval_threads=1, ram_bytes=None):
    """Evaluate a cached `.npy` projection file in-process using direct block I/O."""
    if rows <= 0:
        return np.empty(0, dtype=np.float64), 1
    compiled = _compile_multihead_calibration(calibration, head)
    n_blocks = -(-rows // chunk)
    workers = _resolve_eval_workers(
        eval_threads, compiled, min(chunk, rows), n_blocks, ram_bytes=ram_bytes)
    values = np.empty(rows, dtype=np.float64)
    with open(proj_path, "rb") as fh:
        if compiled is not None and workers > 1:
            read_buf = np.empty((min(chunk, rows), rank), dtype=np.float32)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for s in range(0, rows, chunk):
                    m = min(chunk, rows - s)
                    block = read_npy_block(
                        fh, data_offset, s, m, rank, np.float32, buf=read_buf[:m])
                    values[s:s + m] = evaluate_projection_block(
                        block, head, calibration, default_head, compiled=compiled, pool=pool)
        elif compiled is None and calibration is not None and workers > 1 and n_blocks > 1:
            pending = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for s in range(0, rows, chunk):
                    m = min(chunk, rows - s)
                    block = read_npy_block(fh, data_offset, s, m, rank, np.float32)
                    fut = pool.submit(
                        evaluate_projection_block, block, head, calibration, default_head)
                    pending[fut] = (s, m)
                    if len(pending) >= workers:
                        done, _ = concurrent.futures.wait(
                            pending, return_when=concurrent.futures.FIRST_COMPLETED)
                        for d in done:
                            ps, pm = pending.pop(d)
                            values[ps:ps + pm] = d.result()
                while pending:
                    done, _ = concurrent.futures.wait(
                        pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for d in done:
                        ps, pm = pending.pop(d)
                        values[ps:ps + pm] = d.result()
        else:
            read_buf = np.empty((min(chunk, rows), rank), dtype=np.float32)
            for s in range(0, rows, chunk):
                m = min(chunk, rows - s)
                block = read_npy_block(
                    fh, data_offset, s, m, rank, np.float32, buf=read_buf[:m])
                values[s:s + m] = evaluate_projection_block(
                    block, head, calibration, default_head, compiled=compiled, pool=None)
    return values, workers


def evaluate_projections(proj, start, rows, head, calibration, default_head, chunk,
                         eval_threads=1, ram_bytes=None):
    """In-memory wrapper over `evaluate_projection_block` for rows `start:start + rows`."""
    if rows <= 0:
        return np.empty(0, dtype=np.float64)
    compiled = _compile_multihead_calibration(calibration, head)
    n_blocks = -(-rows // chunk)
    workers = _resolve_eval_workers(
        eval_threads, compiled, min(chunk, rows), n_blocks, ram_bytes=ram_bytes)
    values = np.empty(rows, dtype=np.float64)
    pool_cm = (concurrent.futures.ThreadPoolExecutor(max_workers=workers)
               if compiled is not None and workers > 1
               else contextlib.nullcontext())
    with pool_cm as pool:
        for s in range(0, rows, chunk):
            block = np.ascontiguousarray(proj[start + s:start + min(s + chunk, rows)])
            values[s:s + len(block)] = evaluate_projection_block(
                block, head, calibration, default_head, compiled=compiled, pool=pool)
    return values


def compute_projections(uniq, model, chunk, proj_path, header_len, rank, head=None,
                        calibration=None, default_head=None, timers=None, label="",
                        eval_threads=1, ram_bytes=None):
    """Write trunk projections via direct block I/O and optionally evaluate heads inline."""
    from deeplc._factored import FactoredPredictionMatrix

    n_uniq = len(uniq)
    values = np.empty(n_uniq, dtype=np.float64) if head is not None else None
    t_eval = 0.0
    compiled = _compile_multihead_calibration(calibration, head) if head is not None else None
    if head is not None and n_uniq > 0:
        workers = _resolve_eval_workers(
            eval_threads, compiled, min(chunk, n_uniq), -(-n_uniq // chunk),
            ram_bytes=ram_bytes)
    else:
        workers = 1
    install = timers.install(model) if timers is not None else contextlib.nullcontext()
    pool_cm = (concurrent.futures.ThreadPoolExecutor(max_workers=workers)
               if compiled is not None and workers > 1
               else contextlib.nullcontext())
    with open(proj_path, "r+b") as proj_fh, quiet_deeplc_progress(), install, pool_cm as pool:
        for s in range(0, n_uniq, chunk):
            batch = uniq.slice(s, chunk).to_pylist()
            m = deeplc.predict(batch, model=model, return_matrix=True)
            if not isinstance(m, FactoredPredictionMatrix):
                raise TypeError("predict(return_matrix=True) returned %s, not factors"
                                % type(m).__name__)
            block = np.ascontiguousarray(m._projections, dtype=np.float32)
            if block.shape != (len(batch), rank):
                raise SystemExit(f"DeepLC returned projections of shape {block.shape} "
                                 f"for {len(batch)} sequences")
            write_npy_block(proj_fh, header_len, s, rank, block)
            if head is not None:
                te = time.perf_counter()
                values[s:s + len(batch)] = evaluate_projection_block(
                    block, head, calibration, default_head, compiled=compiled, pool=pool)
                t_eval += time.perf_counter() - te
            print(f"  {label}projection {min(s + chunk, n_uniq)}/{n_uniq}", flush=True)
    return values, t_eval


def project_sharded(held, shards, threads, chunk, proj_path, header_len, rank, work,
                    head, calibration, default_head, ram_bytes=None):
    """Compute projections and inline head evaluations in `shards` child processes."""
    uniq = held.pop("uniq")
    n_uniq = len(uniq)
    chunk_lists = shard_chunks(n_uniq, shards, chunk)
    token = f"tmp-{os.getpid()}"
    ipc_path = os.path.join(work, f"uniq.{token}.arrow")
    head_path = os.path.join(work, f"head.{token}.npz")
    cal_path = os.path.join(work, f"calibration.{token}.pkl") if calibration is not None else None
    specs = []
    with exit_on_termination_signals():
        try:
            write_uniq_ipc(uniq, ipc_path, chunk)
            np.savez(head_path, embedding=head[0], scale=head[1], shift=head[2])
            if cal_path is not None:
                with open(cal_path, "wb") as fh:
                    pickle.dump(calibration, fh, protocol=pickle.HIGHEST_PROTOCOL)
            for j, chunk_list in enumerate(chunk_lists):
                stem = os.path.join(work, f"shard_{j:03d}.{token}")
                spec = {
                    "mode": "projections",
                    "shard": j,
                    "label": f"projection shard {j + 1}/{len(chunk_lists)}",
                    "seqs_ipc": ipc_path,
                    "chunks": [[a // chunk, a, b] for a, b in chunk_list],
                    "rows": sum(b - a for a, b in chunk_list),
                    "proj": proj_path,
                    "header_len": header_len,
                    "rank": rank,
                    "head": head_path,
                    "calibration": cal_path,
                    "default_head": default_head,
                    "values": stem + ".values.npy",
                    "timings": stem + ".timings.json",
                    "spec": stem + ".spec.json",
                    "threads": threads,
                    "chunk": chunk,
                    "total_shards": len(chunk_lists),
                    "ram_bytes": (ram_bytes // len(chunk_lists)) if ram_bytes is not None else None,
                    "watch_parent": True,
                }
                specs.append(spec)
            del uniq
            gc.collect()
            pa.default_memory_pool().release_unused()
            per_shard = _run_shards(specs)
            values = np.empty(n_uniq, dtype=np.float64)
            for spec in specs:
                v = np.load(spec["values"])
                if v.shape != (spec["rows"],):
                    raise SystemExit(
                        f"{spec['label']} returned {v.shape[0]} values for "
                        f"{spec['rows']} sequences")
                off = 0
                for _, a, b in spec["chunks"]:
                    take = b - a
                    values[a:b] = v[off:off + take]
                    off += take
                del v
            t_eval = max((p.get("evaluate", 0.0) for p in per_shard), default=0.0)
        finally:
            for extra in (ipc_path, head_path, cal_path):
                if extra is not None:
                    try:
                        os.remove(extra)
                    except OSError:
                        pass
            for spec in specs:
                for key in ("values", "timings", "spec"):
                    try:
                        os.remove(spec[key])
                    except OSError:
                        pass
    return values, per_shard, t_eval


def predict_from_projections(held, calibration, chunk, cache_dir, default_dir=False,
                             shards=1, shard_threads=None, scratch_base=None,
                             eval_threads=None, ram_bytes=None):
    """Predict `held["uniq"]` from the base model's cached trunk projection, computing it once.

    Calibrated RT is `ridge(spline_h(head_h(proj(trunk(x)))))` over the selected heads, and
    only the head selection, the splines and the ridge depend on a run; `proj(trunk(x))`, 64
    float32 per sequence, depends on the sequence and the model alone. On a miss, projections
    are written via direct binary block I/O and heads are evaluated inline while each block
    is hot in cache; on a hit, the `.npy` header is validated and heads are evaluated
    in-process via direct block I/O with GIL-free compiled B-splines (no subprocesses, no
    memory mapping).
    """
    notice = "projection cache (the engine's default, rt_im_train.deeplc_projection_cache = " \
             "\"auto\")" if default_dir else "WARNING: projection cache"
    try:
        from deeplc import _model_ops
        from deeplc._factored import FactoredPredictionMatrix
        from deeplc.core import DEFAULT_MODEL, _default_task_idx
    except ImportError as exc:
        why = ("DeepLC %s has no factored prediction matrix (deeplc._factored, added in "
               "4.5.0): %s" % (getattr(deeplc, "__version__", "?"), exc))
        print("%s unavailable: %s; predicting as usual" % (notice, why), flush=True)
        return None, {"used": False, "why": why}, None
    model = held["model"]
    if model is None or not _model_ops.supports_factored(model):
        print("%s: this model has no factored head; predicting as usual" % notice,
              flush=True)
        return None, {"used": False, "why": "no factored head"}, None
    uniq = held["uniq"]
    n_uniq = len(uniq)
    eval_threads_resolved = max(
        1, int(eval_threads if eval_threads is not None else (shards * (shard_threads or 1))))
    t0 = time.perf_counter()
    key = projection_cache_key(uniq, DEFAULT_MODEL)
    t_key = time.perf_counter() - t0
    final = os.path.join(cache_dir, key)
    path = os.path.join(final, "projections.npy")
    head = model.head
    emb = head.embedding.detach().cpu().numpy()
    scale = head.scale.detach().cpu().numpy()
    shift = head.shift.detach().cpu().numpy()
    rank = emb.shape[1]
    default_head = None if calibration is not None else int(_default_task_idx(model))
    del head
    if shards > 1:
        # The children project with their own model and the heads are evaluated from the
        # parameters above, so this process's copy, and the holder's, go now.
        held["model"] = model = None
        gc.collect()
    timers = PredictTimers()
    hit = os.path.exists(path)
    t1 = time.perf_counter()

    def unusable(why):
        # The cache is an optimisation: whatever is wrong with it, predict as usual.
        print("%s: %s; predicting as usual" % (notice, why), flush=True)
        return None, {"used": False, "why": why}, None

    per_shard = None
    values = None
    t_eval = 0.0
    t_proj = 0.0
    eval_workers_used = 1
    data_offset = 0
    if not hit:
        need = n_uniq * rank * 4 + 4096
        try:
            os.makedirs(cache_dir, exist_ok=True)
            free = shutil.disk_usage(cache_dir).free
        except OSError as exc:
            return unusable("cannot use the directory %s (%s)" % (cache_dir, exc))
        if free < need + (1 << 30):
            return unusable("%s has %.2f GB free and the projection needs %.2f GB plus 1 GB "
                            "of headroom" % (cache_dir, free / 1e9, need / 1e9))
        try:
            work = tempfile.mkdtemp(prefix=f"{key}.tmp-{os.getpid()}.", dir=cache_dir)
        except OSError as exc:
            return unusable("cannot write to %s (%s)" % (cache_dir, exc))
        try:
            proj_path = os.path.join(work, "projections.npy")
            header_len = create_npy_file(proj_path, (n_uniq, rank), np.float32)
            if shards > 1:
                print(f"projection cache miss: computing the projection of {n_uniq} "
                      f"sequences in {shards} processes of {shard_threads} torch threads",
                      flush=True)
                uniq = None
                values, per_shard, t_eval = project_sharded(
                    held, shards, shard_threads, chunk, proj_path, header_len, rank, work,
                    (emb, scale, shift), calibration, default_head, ram_bytes=ram_bytes)
            else:
                values, t_eval = compute_projections(
                    uniq, model, chunk, proj_path, header_len=header_len, rank=rank,
                    head=(emb, scale, shift), calibration=calibration,
                    default_head=default_head, timers=timers,
                    eval_threads=eval_threads_resolved, ram_bytes=ram_bytes)
                uniq = model = None
                gc.collect()
                pa.default_memory_pool().release_unused()
            with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump({"key": key, "sequences": n_uniq, "rank": int(rank),
                           "deeplc": getattr(deeplc, "__version__", ""),
                           "model": str(DEFAULT_MODEL), "chunk": chunk,
                           "shards": shards,
                           "torch_threads": (shard_threads if shards > 1
                                             else torch.get_num_threads()),
                           "per_shard": per_shard}, fh, indent=2)
            mark_used(work)
            try:
                os.replace(work, final)
            except OSError:
                # Another call wrote the same key first; its projections are the same.
                shutil.rmtree(work, ignore_errors=True)
        except (TypeError, AttributeError, OSError) as exc:
            shutil.rmtree(work, ignore_errors=True)
            return unusable(str(exc))
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        t_proj = max(0.0, (time.perf_counter() - t1) - t_eval)
    else:
        mark_used(final)
        try:
            shape, dtype, fortran_order, data_offset = read_npy_header(path)
        except (OSError, ValueError) as exc:
            shape, dtype, fortran_order, data_offset = "unreadable (%s)" % exc, None, False, 0
        if shape != (n_uniq, rank) or dtype != np.dtype(np.float32) or fortran_order:
            try:
                os.replace(final, "%s.broken-%d-%d" % (final, os.getpid(), time.time_ns()))
            except OSError:
                pass
            return unusable("%s holds %s, expected (%d, %d)" % (path, shape, n_uniq, rank))
    # Cache entry is validated (or already evaluated inline on a miss); no fallback to plain
    # prediction will occur. Release `uniq` and the base model copy before hit evaluation.
    held["uniq"] = None
    held["model"] = None
    uniq = model = None
    gc.collect()
    pa.default_memory_pool().release_unused()
    if hit:
        t2 = time.perf_counter()
        try:
            values, eval_workers_used = evaluate_projections_file(
                path, data_offset, n_uniq, rank, (emb, scale, shift), calibration,
                default_head, chunk, eval_threads=eval_threads_resolved, ram_bytes=ram_bytes)
        except (OSError, EOFError) as exc:
            try:
                os.replace(final, "%s.broken-%d-%d" % (final, os.getpid(), time.time_ns()))
            except OSError:
                pass
            return unusable(str(exc))
        t_eval = time.perf_counter() - t2
    record = {
        "used": True,
        "hit": bool(hit),
        "key": key,
        "path": path,
        "rank": int(rank),
        "key_s": round(t_key, 3),
        "project_s": round(t_proj, 3) if not hit else 0.0,
        "evaluate_s": round(t_eval, 3),
        # The processes a miss computed the projection in (0 on a hit), and their timings.
        "shards": 0 if hit else (shards if per_shard else 1),
        "per_shard": per_shard,
        # In-process on a hit (1); inline in each projection shard on a sharded miss.
        "evaluate_shards": 1 if hit else (shards if per_shard else 1),
        "evaluate_threads": int(
            eval_workers_used if hit else (shard_threads if per_shard else eval_threads_resolved)),
        "per_evaluate_shard": None,
    }
    print(f"projection cache {'hit' if hit else 'written'}: {path} "
          f"({n_uniq} sequences; evaluate {t_eval:.1f}s)", flush=True)
    return values, record, timers


def _cgroup_memory_limit_bytes(cgroup_v2="/sys/fs/cgroup/memory.max",
                               cgroup_v1="/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    """Return the cgroup memory limit in bytes, or None when absent or uncapped."""
    for path in (cgroup_v2, cgroup_v1):
        try:
            with open(path, encoding="ascii") as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        if 0 < val < (1 << 60):
            return val
    return None


def static_memory_bytes():
    """Detect static host physical / cgroup RAM in bytes (never volatile free RAM)."""
    phys = None
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemoryStatusEx()
            st.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                phys = int(st.ullTotalPhys) or None
        except (AttributeError, OSError, ValueError):
            phys = None
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                phys = int(pages * page_size)
        except (AttributeError, OSError, ValueError):
            phys = None
    cg = _cgroup_memory_limit_bytes()
    if phys is not None and cg is not None:
        return min(phys, cg)
    return phys if phys is not None else cg


def max_shards_for_ram(ram_bytes, chunk=PREDICT_CHUNK, n_items=None):
    """Maximum concurrent shard processes allowed by static RAM `ram_bytes`."""
    if ram_bytes is None:
        return None
    eff_chunk = min(int(chunk), int(n_items)) if n_items is not None else int(chunk)
    eff_chunk = max(0, eff_chunk)
    per_shard_gb = SHARD_BASE_MEM_GB + SHARD_CHUNK_MEM_GB * (eff_chunk / float(PREDICT_CHUNK))
    ram_gb = float(ram_bytes) / float(1 << 30)
    usable_gb = ram_gb * SHARD_RAM_FRACTION - SHARD_PARENT_RESERVE_GB
    return max(1, int(usable_gb // per_shard_gb))


def shard_plan(requested, budget, n_items, chunk, gpu, ram_bytes=None):
    """`(shards, threads per shard, why)` for the whole-library prediction.

    A deterministic function of the request, the thread budget (the prediction threads
    after the cap), the library, and optionally static host/cgroup RAM (`ram_bytes`),
    never of free memory, so two runs of one configuration on one host split the same way.
    K = `requested`, or budget / SHARD_AUTO_THREADS when it is 0, bounded by the budget
    (at least one thread per shard) and static RAM; threads per shard are recomputed from
    `used = min(k, n_chunks)` so cores are not stranded when fewer chunks than shards exist.
    A GPU is one device, so it always gets one process.
    """
    if requested < 0:
        raise SystemExit(f"--shards must be >= 0, got {requested}")
    budget = max(1, int(budget))
    if gpu:
        return 1, budget, "a GPU is available, so one process"
    k_raw = requested if requested > 0 else max(1, budget // SHARD_AUTO_THREADS)
    k = max(1, min(k_raw, budget))
    why = (f"{k} requested" if requested > 0
           else f"automatic: budget {budget} / {SHARD_AUTO_THREADS}")
    k_ram = max_shards_for_ram(ram_bytes, chunk=chunk, n_items=n_items)
    ram_capped = False
    if k_ram is not None and k > k_ram:
        k = max(1, k_ram)
        ram_capped = True
    if k == 1:
        if ram_capped:
            ram_gb = float(ram_bytes) / float(1 << 30)
            return 1, budget, f"one process (RAM cap: {ram_gb:.1f} GiB)"
        return 1, budget, "one process"
    n_chunks = max(1, -(-n_items // chunk))
    used = min(k, n_chunks)
    if used == 1:
        return 1, budget, f"{n_chunks} chunk(s) of {chunk}, so one process"
    # Recompute threads from `used` (PS-19): avoids stranding cores when used < k.
    threads = max(1, budget // used)
    if ram_capped:
        ram_gb = float(ram_bytes) / float(1 << 30)
        why += f", capped to {k} for {ram_gb:.1f} GiB RAM"
    if used < k:
        why += f", {used} used for {n_chunks} chunks of {chunk}"
    return used, threads, why


def shard_bounds(n_items, shards, chunk):
    """Contiguous `(start, stop)` slices of `n_items`, every start a multiple of `chunk`."""
    if n_items <= 0:
        return [(0, 0)]
    n_chunks = max(1, -(-n_items // chunk))
    used = max(1, min(int(shards), n_chunks))
    base, extra = divmod(n_chunks, used)
    out, c = [], 0
    for j in range(used):
        take = base + (1 if j < extra else 0)
        out.append((c * chunk, min((c + take) * chunk, n_items)))
        c += take
    return out


def shard_chunks(n_items, shards, chunk):
    """Round-robin `(start, stop)` chunk lists across `min(shards, n_chunks)` workers.

    Chunk `c` (`[c*chunk, min((c+1)*chunk, n_items))`) goes to shard `c % used`. Every
    chunk matches single-process `range(0, n_items, chunk)` identically (preserving
    DeepLC's per-chunk length bucketing bit-for-bit at equal threads/shard), while
    interleaving short (low m/z) and long (high m/z) peptides across all shards to
    eliminate peptide-length stragglers.
    """
    if n_items <= 0:
        return [[]]
    all_chunks = [(a, min(a + chunk, n_items)) for a in range(0, n_items, chunk)]
    used = max(1, min(int(shards), len(all_chunks)))
    return [all_chunks[j::used] for j in range(used)]


def predict_sharded(shards, threads, chunk, fitted, lib_out):
    """Predict `fitted["uniq"]` in `shards` child processes and scatter the slices in order.

    `fitted` holds `uniq`, the fitted `calibration` and the fine-tuned `model`, either of
    the last two None. The calibration (pickled) or the model (`torch.save` of the module)
    is written once and every child reads it, so no shard refits. Sequences are written once
    to a shared uncompressed Arrow IPC file (`write_uniq_ipc`) and assigned round-robin
    (`shard_chunks`), so each child streams only its own `chunk`-sized batches. The model is
    taken out of `fitted` and released once it is on disk, and `uniq` is taken out and
    released once the shared IPC file is written, before any child starts.
    """
    uniq = fitted.pop("uniq")
    n_uniq = len(uniq)
    chunk_lists = shard_chunks(n_uniq, shards, chunk)
    base_dir = os.path.dirname(os.path.abspath(lib_out))
    token = f"tmp-{os.getpid()}"
    with exit_on_termination_signals():
        work = tempfile.mkdtemp(prefix=f"{os.path.basename(lib_out)}.{token}.shards.",
                                dir=base_dir)
        try:
            cal_path = model_path = None
            calibration = fitted.get("calibration")
            if calibration is not None:
                cal_path = os.path.join(work, f"calibration.{token}.pkl")
                with open(cal_path, "wb") as fh:
                    pickle.dump(calibration, fh, protocol=pickle.HIGHEST_PROTOCOL)
            ft_model = fitted.pop("model", None)
            if ft_model is not None:
                model_path = os.path.join(work, f"model.{token}.pt")
                torch.save(ft_model, model_path)
                ft_model = None
                gc.collect()
            ipc_path = os.path.join(work, f"uniq.{token}.arrow")
            write_uniq_ipc(uniq, ipc_path, chunk)
            specs = []
            for j, chunk_list in enumerate(chunk_lists):
                stem = os.path.join(work, f"shard_{j:03d}.{token}")
                spec = {
                    "shard": j,
                    "label": f"shard {j + 1}/{len(chunk_lists)}",
                    "seqs_ipc": ipc_path,
                    "chunks": [[a // chunk, a, b] for a, b in chunk_list],
                    "out": stem + ".values.npy",
                    "timings": stem + ".timings.json",
                    "spec": stem + ".spec.json",
                    "threads": threads,
                    "chunk": chunk,
                    "calibration": cal_path,
                    "model": model_path,
                    "rows": sum(b - a for a, b in chunk_list),
                    "watch_parent": True,
                }
                specs.append(spec)
            del uniq
            gc.collect()
            pa.default_memory_pool().release_unused()
            per_shard = _run_shards(specs)
            values = np.empty(n_uniq, dtype=np.float64)
            for spec in specs:
                v = np.load(spec["out"])
                if v.shape != (spec["rows"],):
                    raise SystemExit(
                        f"prediction {spec['label']} returned {v.shape[0]} values for "
                        f"{spec['rows']} sequences; refusing to rewrite the library")
                off = 0
                for _, a, b in spec["chunks"]:
                    take = b - a
                    values[a:b] = v[off:off + take]
                    off += take
                del v
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return values, per_shard


@contextlib.contextmanager
def exit_on_termination_signals():
    """While sharding, turn SIGTERM (and SIGHUP, SIGBREAK where they exist) into SystemExit.

    Python's default SIGTERM action ends the process without unwinding, so no `finally`
    runs: the shard children would outlive the parent and the scratch directory would stay
    beside the library. The desktop application stops a run with SIGTERM to the process
    group and SIGKILL 1.5 s later. A signal that is ignored (`nohup`) or already handled
    is left alone, and every handler is restored on the way out.
    """
    def _raise_exit(signum, _frame):
        raise SystemExit(128 + signum)

    previous = {}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            if signal.getsignal(sig) is signal.SIG_DFL:
                previous[sig] = signal.signal(sig, _raise_exit)
        except (ValueError, OSError):  # not the main thread, or not settable here
            continue
    try:
        yield
    finally:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def _exit_when_the_parent_exits():
    """In a shard: end this process once the parent's end of its stdin pipe closes.

    The parent holds the write end of a pipe on each child's stdin and never writes to it.
    However the parent ends (SIGKILL from the OOM killer, `taskkill /F`, a crash), the
    operating system closes that end and the read returns, so a shard cannot keep
    predicting on every core for a parent that is gone. It reads the raw descriptor rather
    than `sys.stdin`, whose buffered reader holds a lock that would stall interpreter
    shutdown while this thread waits. Runs on a daemon thread.
    """
    try:
        while os.read(0, 4096):
            pass
    except OSError:
        pass
    print("prediction shard: the parent process is gone; stopping", file=sys.stderr,
          flush=True)
    os._exit(SHARD_ORPHANED_STATUS)


def _run_shards(specs):
    """Run one `--shard-worker` child of this script per spec; return their timing records.

    Writes each spec to its `spec` path, starts the children with the parent-liveness pipe
    on their stdin (`_exit_when_the_parent_exits`; nothing is ever written to it) and waits
    for all of them: a failing child stops the others and fails the stage. Every child is
    killed and its pipe closed on any exit. The callers build the specs, read the outputs
    and remove their own files.
    """
    procs = []
    try:
        for spec in specs:
            with open(spec["spec"], "w", encoding="utf-8") as fh:
                json.dump(spec, fh)
        script = os.path.abspath(__file__)
        for spec in specs:
            procs.append(subprocess.Popen(
                [sys.executable, script, "--shard-worker", spec["spec"]],
                stdin=subprocess.PIPE))
        _wait_for_shards(procs)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdin is not None:
                proc.stdin.close()
    per_shard = []
    for spec in specs:
        with open(spec["timings"], encoding="utf-8") as fh:
            per_shard.append(json.load(fh))
    return per_shard


def _wait_for_shards(procs):
    """Wait for every shard; on the first failure stop the rest and fail the stage."""
    while True:
        alive = 0
        for j, proc in enumerate(procs):
            rc = proc.poll()
            if rc is None:
                alive += 1
            elif rc != 0:
                for other in procs:
                    if other.poll() is None:
                        other.kill()
                for other in procs:
                    other.wait()
                raise SystemExit(
                    f"prediction shard {j + 1}/{len(procs)} exited with status {rc}; its "
                    f"output is above. The other shards were stopped and no library was "
                    f"written.")
        if alive == 0:
            return
        time.sleep(0.25)


def shard_main(spec_path):
    """One prediction shard (`--shard-worker <spec.json>`), started by `predict_sharded`,
    or one projection shard (`"mode": "projections"`), started by `project_sharded`."""
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    if spec.get("watch_parent"):
        # Only when `predict_sharded` started us: its stdin is the liveness pipe. A shard
        # started by hand may have a terminal or /dev/null there, which is not.
        threading.Thread(target=_exit_when_the_parent_exits, daemon=True).start()
    torch.set_num_threads(max(1, int(spec["threads"])))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    t0 = time.perf_counter()
    if spec.get("mode") == "projections":
        # The base model's projection of this shard's chunks, written directly to canonical
        # row offsets in the parent's entry file, with inline head evaluation per chunk.
        from deeplc._factored import FactoredPredictionMatrix

        model = load_base_model()
        t_load = time.perf_counter() - t0
        with np.load(spec["head"]) as h:
            head = (h["embedding"], h["scale"], h["shift"])
        calibration = None
        if spec.get("calibration"):
            with open(spec["calibration"], "rb") as fh:
                calibration = pickle.load(fh)
        default_head = spec.get("default_head")
        compiled = _compile_multihead_calibration(calibration, head)
        chunk = int(spec["chunk"])
        chunks = spec["chunks"]
        rank = int(spec["rank"])
        header_len = int(spec["header_len"])
        n_rows = int(spec["rows"])
        total_shards = max(1, int(spec.get("total_shards", 1)))
        eval_workers = _resolve_eval_workers(
            int(spec["threads"]), compiled, min(chunk, max(1, n_rows)), max(1, len(chunks)),
            ram_bytes=spec.get("ram_bytes"),
            scratch_cap=max(256 << 20, EVAL_SCRATCH_CAP_BYTES // total_shards))
        pool_cm = (concurrent.futures.ThreadPoolExecutor(max_workers=eval_workers)
                   if compiled is not None and eval_workers > 1
                   else contextlib.nullcontext())
        shard_values = np.empty(n_rows, dtype=np.float64)
        timers = PredictTimers()
        t_eval = 0.0
        off = 0
        t1 = time.perf_counter()
        with pa.OSFile(spec["seqs_ipc"], "rb") as ipc_src, \
                open(spec["proj"], "r+b") as proj_fh, \
                quiet_deeplc_progress(), timers.install(model), pool_cm as pool:
            reader = pa.ipc.open_file(ipc_src)
            for chunk_idx, row_start, _ in chunks:
                batch = reader.get_batch(int(chunk_idx)).column(0).to_pylist()
                m = deeplc.predict(batch, model=model, return_matrix=True)
                if not isinstance(m, FactoredPredictionMatrix):
                    raise TypeError("predict(return_matrix=True) returned %s, not factors"
                                    % type(m).__name__)
                block = np.ascontiguousarray(m._projections, dtype=np.float32)
                if block.shape != (len(batch), rank):
                    raise SystemExit(f"DeepLC returned projections of shape {block.shape} "
                                     f"for {len(batch)} sequences")
                write_npy_block(proj_fh, header_len, int(row_start), rank, block)
                te = time.perf_counter()
                shard_values[off:off + len(batch)] = evaluate_projection_block(
                    block, head, calibration, default_head, compiled=compiled, pool=pool)
                t_eval += time.perf_counter() - te
                off += len(batch)
                print(f"  {spec['label']}: projection {off}/{n_rows}", flush=True)
                del batch, m, block
                pa.default_memory_pool().release_unused()
        t_project = max(0.0, (time.perf_counter() - t1) - t_eval)
        np.save(spec["values"], shard_values)
        featurisation, forward = timers.totals()
        with open(spec["timings"], "w", encoding="utf-8") as fh:
            json.dump({"shard": spec["shard"], "rows": off,
                       "threads": torch.get_num_threads(), "model_load": round(t_load, 3),
                       "project": round(t_project, 3),
                       "evaluate": round(t_eval, 3),
                       "featurisation": featurisation, "forward": forward}, fh)
        return
    if spec.get("model"):
        # A module saved whole by the parent from its own fine-tune; shards run only
        # without a GPU (`shard_plan`), so it is mapped onto the CPU.
        model = torch.load(spec["model"], map_location="cpu", weights_only=False)
    else:
        model = load_base_model()
    t_load = time.perf_counter() - t0
    calibration = None
    if spec.get("calibration"):
        with open(spec["calibration"], "rb") as fh:
            calibration = pickle.load(fh)
    ref_for_transform = ref_psms_for_transform(calibration, None)
    n_rows = int(spec["rows"])
    chunk = int(spec["chunk"])
    values = np.empty(n_rows, dtype=np.float64)
    timers = PredictTimers()
    prefix = f"[{spec['label']}] " if spec.get("label") else ""
    off = 0
    t1 = time.perf_counter()

    def _run_batch(batch):
        nonlocal off
        t_c = time.time()
        if calibration is not None:
            p = agg(deeplc.predict_and_calibrate(
                batch, psm_list_reference=ref_for_transform, calibration=calibration,
                model=model))
        else:
            p = agg(deeplc.predict(batch, model=model))
        if len(p) != len(batch):
            raise SystemExit(
                f"DeepLC returned {len(p)} predictions for {len(batch)} peptidoforms in one "
                f"batch; refusing to rewrite the library from a malformed response")
        values[off:off + len(batch)] = p
        off += len(batch)
        dt = time.time() - t_c
        rate = len(batch) / dt if dt > 0 else float("inf")
        eta = (n_rows - off) / rate if rate > 0 else float("nan")
        print(f"  {prefix}{off}/{n_rows}  {dt:.1f}s for this chunk "
              f"({rate:.0f} peptidoforms/s, ETA {eta / 60:.1f} min)", flush=True)
        del p
        pa.default_memory_pool().release_unused()

    with quiet_deeplc_progress(), timers.install(model):
        if "seqs_ipc" in spec:
            with pa.OSFile(spec["seqs_ipc"], "rb") as ipc_src:
                reader = pa.ipc.open_file(ipc_src)
                for chunk_idx, _, _ in spec["chunks"]:
                    batch = reader.get_batch(int(chunk_idx)).column(0).to_pylist()
                    _run_batch(batch)
                    del batch
        else:
            pf = pq.ParquetFile(spec["seqs"])
            for rb in pf.iter_batches(batch_size=chunk, columns=["seq"]):
                batch = rb.column(0).to_pylist()
                _run_batch(batch)
                del batch
    t_predict = time.perf_counter() - t1
    np.save(spec["out"], values)
    featurisation, forward = timers.totals()
    with open(spec["timings"], "w", encoding="utf-8") as fh:
        json.dump({
            "shard": spec["shard"],
            "rows": off,
            "threads": torch.get_num_threads(),
            "model_load": round(t_load, 3),
            "predict": round(t_predict, 3),
            "featurisation": featurisation,
            "forward": forward,
        }, fh)


def ref_psms_for_transform(calibration, args):
    """A one-row reference for the transform-only calls, or None when not calibrating."""
    if calibration is None:
        return None
    return PSMList(psm_list=[PSM(peptidoform="PEPTIDEK", retention_time=0.0, spectrum_id="0")])


def rewrite_irt(bases, orig, uniq, values):
    """The new `predicted_irt` column and a count of where each value came from.

    `bases` is the DECOY_-stripped sequence of every library row, `uniq` the sequences
    that were predicted and `values` their predictions (float64, aligned with `uniq`). A
    row whose sequence has a finite prediction takes it, rounded to float32. A row without
    one keeps its imported value: rows with non-standard residues are never sent to DeepLC
    (`is_std`), and a prediction that came back non-finite is an unsupported input
    rather than a number. Both kinds are counted so
    the mixture of RT sources in the written library is explicit instead of silent (docs/30
    R6). The counts and the column are what the per-row dictionary lookup gave; only the
    lookup moved into Arrow (`index_in`), so a 1e7-row library is not walked in Python.
    """
    return rewrite_positions(orig, row_positions(bases, uniq), values, len(uniq))


def row_positions(bases, uniq):
    """Each row's position in `uniq` (int32, -1 = not in it), from one Arrow `index_in`."""
    probe, value_set = bases, uniq
    try:
        # `index_in` needs one string type on both sides. The library column is usually
        # `string`; the unique set is large_string (see `unique_standard_bases`) and is
        # narrowed when it fits, else the probe is widened.
        value_set = uniq.cast(bases.type)
    except (pa.ArrowInvalid, pa.ArrowCapacityError, OverflowError):
        probe = bases.cast(pa.large_string())
    pos = pc.fill_null(pc.index_in(probe, value_set=value_set), -1)
    return np.asarray(pos.to_numpy(), dtype=np.int32)


# The row group `pq.write_table` cuts a table into: pyarrow's default max_row_group_length
# (1024 * 1024 rows since pyarrow 15), which `write_library` reproduces.
WRITE_ROW_GROUP = 1 << 20


def write_library(lib_in, lib_out, new):
    """`lib_in` with its `predicted_irt` replaced by `new`, written without holding the table.

    Byte-identical to `pq.write_table` of the whole table read by `pq.read_table` with the
    column set: the dataset scanner `read_table` runs yields the same batches, which set
    each column chunk's page boundaries, and they are written in the same 1Mi-row groups,
    with the new column as one chunk per group, as `set_column` and `write_table`'s slicing
    left it. Only a row group and the scanner's read-ahead are in memory at a time.
    """
    import pyarrow.dataset as ds

    dset = ds.dataset(lib_in, format="parquet")
    idx = dset.schema.get_field_index("predicted_irt")
    if dset.count_rows() != len(new):
        raise SystemExit(f"{lib_in} changed while it was being predicted: "
                         f"{dset.count_rows()} rows now, {len(new)} when it was read")
    buf, n_buf, start = [], 0, 0
    with pq.ParquetWriter(lib_out, dset.schema.set(
            idx, pa.field("predicted_irt", pa.float32()))) as writer:
        def flush(rows):
            nonlocal buf, n_buf, start
            table = pa.Table.from_batches(buf, schema=dset.schema)
            rest = table.slice(rows)
            writer.write_table(table.slice(0, rows).set_column(
                idx, "predicted_irt", pa.array(new[start:start + rows], pa.float32())))
            start += rows
            buf, n_buf = rest.to_batches(), rest.num_rows

        for batch in dset.to_batches(batch_readahead=1, fragment_readahead=1,
                                     use_threads=False):
            buf.append(batch)
            n_buf += batch.num_rows
            while n_buf >= WRITE_ROW_GROUP:
                flush(WRITE_ROW_GROUP)
        if n_buf:
            flush(n_buf)


def write_library_positions(lib_in, lib_out, pos, val_f32, val_finite, n_uniq):
    """Stream `lib_in` to `lib_out`, rewriting `predicted_irt` from `pos` and compact arrays.

    Fuses `rewrite_positions` and `write_library` so neither `orig`, `new`, nor the full
    table is materialized whole: only one `WRITE_ROW_GROUP` buffer and the scanner's
    read-ahead live in memory at once. Byte-identical to `write_library(lib_in, lib_out,
    rewrite_positions(...)[0])`. `val_finite` carries the float64 finiteness mask computed
    before `val_f32 = values.astype(np.float32)` so extreme uncalibrated values (`1e40`)
    retain the exact same classification and `float32` bits (`+inf`, counted as repredicted).
    """
    import pyarrow.dataset as ds

    dset = ds.dataset(lib_in, format="parquet")
    idx = dset.schema.get_field_index("predicted_irt")
    n_rows = dset.count_rows()
    if n_rows != len(pos):
        raise SystemExit(f"{lib_in} changed while it was being predicted: "
                         f"{n_rows} rows now, {len(pos)} when its sequences were read")
    buf, n_buf, start = [], 0, 0
    repredicted = no_prediction = non_standard = 0
    t_rewrite = t_write = 0.0
    with pq.ParquetWriter(lib_out, dset.schema.set(
            idx, pa.field("predicted_irt", pa.float32()))) as writer:
        def flush(rows):
            nonlocal buf, n_buf, start, repredicted, no_prediction, non_standard
            nonlocal t_rewrite, t_write
            t0 = time.perf_counter()
            table = pa.Table.from_batches(buf, schema=dset.schema)
            rest = table.slice(rows)
            head = table.slice(0, rows)
            orig_col = head.column(idx).combine_chunks().to_numpy(zero_copy_only=False)
            new_chunk = np.array(orig_col, dtype=np.float32, copy=True)
            pos_chunk = pos[start:start + rows]
            valid_pos = (pos_chunk >= 0) & (pos_chunk < n_uniq)
            found_idx = np.flatnonzero(valid_pos)
            n_found = int(found_idx.size)
            if n_found:
                p_found = pos_chunk[found_idx]
                fin = val_finite[p_found]
                n_good = int(fin.sum())
                if n_good:
                    new_chunk[found_idx[fin]] = val_f32[p_found[fin]]
                repredicted += n_good
                no_prediction += n_found - n_good
            non_standard += rows - n_found
            t1 = time.perf_counter()
            t_rewrite += t1 - t0
            writer.write_table(head.set_column(
                idx, "predicted_irt", pa.array(new_chunk, pa.float32())))
            t_write += time.perf_counter() - t1
            start += rows
            buf, n_buf = rest.to_batches(), rest.num_rows

        for batch in dset.to_batches(batch_readahead=1, fragment_readahead=1,
                                     use_threads=False):
            buf.append(batch)
            n_buf += batch.num_rows
            while n_buf >= WRITE_ROW_GROUP:
                flush(WRITE_ROW_GROUP)
        if n_buf:
            flush(n_buf)
    summary = {
        "rows": n_rows,
        "repredicted": repredicted,
        "retained_imported": non_standard + no_prediction,
        "retained_non_standard": non_standard,
        "retained_no_prediction": no_prediction,
    }
    return summary, t_rewrite, t_write


def rewrite_positions(orig, pos, values, n_uniq):
    """`rewrite_irt` from each row's position in the predicted set (-1 = not in it).

    A position at or past `n_uniq` counts as not found.
    """
    n = len(orig)
    pos = np.where(pos < n_uniq, pos, -1)
    found = pos >= 0
    vals = np.full(n, np.nan, dtype=np.float64)
    vals[found] = values[pos[found]]
    good = np.isfinite(vals)  # NaN where not found, so this is found AND finite
    new = orig.astype(np.float32, copy=True)
    new[good] = vals[good].astype(np.float32)
    repredicted = int(good.sum())
    non_standard = int(n - found.sum())
    no_prediction = int(found.sum()) - repredicted
    return new, {
        "rows": n,
        "repredicted": repredicted,
        "retained_imported": non_standard + no_prediction,
        "retained_non_standard": non_standard,
        "retained_no_prediction": no_prediction,
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--shard-worker":
        shard_main(sys.argv[2])
    else:
        main()
