"""AlphaPeptDeep MS2 sidecar worker (the file contract in docs/13_sidecars.md).

Usage:
    python peptdeep_worker.py <input.parquet> <output.parquet> \
        [model] [nce] [instrument] [processes]

Environment:
    MUMDIA_PEPTDEEP_DEVICE = auto    auto|cuda|cpu, as `nn_rescore_worker.py` reads
                                     MUMDIA_NN_DEVICE. auto uses the GPU when torch
                                     can see one; cuda errors rather than silently
                                     falling back on a CPU-only torch build, so a
                                     device comparison cannot quietly measure the
                                     wrong thing.

Input parquet columns:  id (uint32), peptidoform (ProForma string), charge (int)
Output parquet columns: id (uint32), ion_type (str 'b'/'y'), ordinal (int),
                        frag_charge (int, 1 or 2), intensity (float, linear)

Same five-column contract as `ms2pip_worker.py`, deliberately: the engine enumerates
its own fragments and asks a predictor only for an intensity per
`(ion_type, ordinal, frag_charge)` triple, so the two predictors are interchangeable
at this boundary.

Run with an env that has peptdeep + pyarrow. The first run downloads AlphaPeptDeep's
pretrained models into `~/peptdeep/pretrained_models`, or into
`<MUMDIA_MODEL_DIR>/peptdeep/pretrained_models` when MUMDIA_MODEL_DIR is set (docs/14,
"Where MuMDIA writes").

What this worker does NOT do:

- predict retention time or ion mobility. AlphaPeptDeep can, but MuMDIA's RT comes
  from DeepLC and its calibration machinery is built around that;
- emit a, c, x, z or neutral-loss ions. `mumdia_core::mass::IonType` is `B | Y`, so
  the engine never generates those fragments and an intensity for one has nowhere to
  go. `frag_types` below is fixed for that reason, not by preference.

Both charge states are always requested. This is the one thing that must not become
configurable: with charge-1-only predictions the engine fills the charge-2 fragments
from its native heuristic and max-normalises each charge group separately, and the
measured consequence on a real run was 0 confident PSMs at 1% (78.6% of kept
fragments were heuristics; see `predict_frag.ms2pip_model` in config.rs). The engine
decides WHICH fragment charges exist, through `charge2_from_precursor_charge`; this
worker's job is to have an intensity ready for whichever it asks about.
"""
import contextlib
import gc
import multiprocessing
import os
import queue
import sys
import threading

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from _lib_io import atomic_output, available_ram_bytes, pin_thread_env
from _torch_threads import physical_cores

# The four series the engine can use, in output order. Not configurable: see above.
FRAG_TYPES = ["b_z1", "b_z2", "y_z1", "y_z2"]
# (column, ion code 0=b 1=y, fragment charge)
SERIES = (("b_z1", 0, 1), ("b_z2", 0, 2), ("y_z1", 1, 1), ("y_z2", 1, 2))
ION_CODES = ("b", "y")

OUT_SCHEMA = pa.schema(
    [
        ("id", pa.uint32()),
        ("ion_type", pa.string()),
        ("ordinal", pa.int32()),
        ("frag_charge", pa.int32()),
        ("intensity", pa.float32()),
    ]
)


def _is_mass_delta(name):
    """`+57.021464`, `-17.03`, `42`: a mass, not a modification name."""
    return name.lstrip("+-").replace(".", "", 1).isdigit()


def parse_peptidoform(pform):
    """ProForma as MuMDIA writes it -> AlphaPeptDeep's (sequence, mods, mod_sites).

    MuMDIA's two producers, the native digest and `import_diann_lib.py`, both write
    modifications as UniMod NAMES in brackets (`PEC[Carbamidomethyl]TIDE`,
    `[Acetyl]-PEPK`), which is also alphabase's own `Name@Residue` convention, so the
    mapping is mechanical. Sites are 1-based residue positions, 0 for the N terminus
    and -1 for the C terminus, as alphabase expects.

    Returns `(sequence, mods, mod_sites)` or `None` for anything unsupported: a mass
    delta (`[+57.021464]`), or a name alphabase does not know at that residue. The
    engine drops a candidate no predictor covered, together with its target/decoy
    pair, and fails the run if more than 2% of the library goes that way, so refusing
    here is a reported outcome rather than a silent substitution.
    """
    if "[" not in pform and "-" not in pform and pform.isascii() and pform.isalpha():
        return pform.upper(), "", ""
    seq, mods, sites = [], [], []
    i, n = 0, len(pform)

    # Optional N-terminal group, `[Mod]-`.
    if i < n and pform[i] == "[":
        close = pform.find("]", i)
        if close < 0 or close + 1 >= n or pform[close + 1] != "-":
            return None
        if _is_mass_delta(pform[i + 1:close]):
            return None
        mods.append(f"{pform[i + 1:close]}@Any_N-term")
        sites.append(0)
        i = close + 2

    while i < n:
        c = pform[i]
        if c == "-":
            # C-terminal group, `-[Mod]`, only valid at the very end.
            if i + 1 >= n or pform[i + 1] != "[":
                return None
            close = pform.find("]", i + 1)
            if close < 0 or close != n - 1:
                return None
            if _is_mass_delta(pform[i + 2:close]):
                return None
            mods.append(f"{pform[i + 2:close]}@Any_C-term")
            sites.append(-1)
            break
        if not c.isalpha():
            return None
        seq.append(c.upper())
        i += 1
        if i < n and pform[i] == "[":
            close = pform.find("]", i)
            if close < 0:
                return None
            name = pform[i + 1 : close]
            # A mass delta carries no identity, and guessing one from the mass would
            # pick the wrong isobaric modification silently. Name it instead.
            if _is_mass_delta(name):
                return None
            mods.append(f"{name}@{seq[-1]}")
            sites.append(len(seq))
            i = close + 1

    if not seq:
        return None
    return "".join(seq), ";".join(mods), ";".join(str(s) for s in sites)


def check_vocabulary(mods, known):
    """Every modification in `mods` that alphabase does not define."""
    out = set()
    for spec in mods:
        for m in spec.split(";"):
            if m and m not in known:
                out.add(m)
    return out


def fragment_rows(precursor_df, intensity_df):
    """Flatten one prediction into the five aligned output arrays.

    `precursor_df` carries `mumdia_id`, `nAA` and the half-open slice
    `[frag_start_idx, frag_stop_idx)` into `intensity_df`, whose columns are the four
    `FRAG_TYPES`. Within a precursor's slice, row `i` is the cleavage after residue
    `i + 1`, so it holds b(i+1) and y(nAA-1-i).

    Finite intensities `<= 0.0` are dropped to cut intermediate parquet size and Rust
    `HashMap` memory. Non-finite intensities (`NaN`, `+-inf`) are preserved so
    `predict_frag.rs` catches them at its finite guard rather than turning them into 0.0.
    Any precursor with `width > 0` whose charge-2 series (`b_z2`, `y_z2`) had no kept row
    emits a single `(b, 1, 2, 0.0)` sentinel so the engine still sees a non-empty entry
    with charge-2 coverage (`model_has_charge2 == true`) and never drops the candidate or
    falls back to the native charge-2 heuristic.
    """
    rid = precursor_df["mumdia_id"].to_numpy(dtype=np.uint32, copy=False)
    n_aa = precursor_df["nAA"].to_numpy(dtype=np.int32, copy=False)
    start = precursor_df["frag_start_idx"].to_numpy(dtype=np.int64, copy=False)
    stop = precursor_df["frag_stop_idx"].to_numpy(dtype=np.int64, copy=False)
    width = stop - start
    keep = width > 0
    if not keep.any():
        return None
    rid = np.ascontiguousarray(rid[keep], dtype=np.uint32)
    n_aa = np.ascontiguousarray(n_aa[keep], dtype=np.int32)
    start = start[keep]
    stop = stop[keep]
    width = width[keep]
    n_prec = len(width)
    total = int(width.sum())
    idx_dtype = np.int32 if total <= 0x7FFF_FFFF else np.int64
    prec_dtype = np.int32 if n_prec <= 0x7FFF_FFFF else np.int64
    width_i = width.astype(idx_dtype, copy=False)
    off = np.empty(n_prec, dtype=idx_dtype)
    off[0] = 0
    if n_prec > 1:
        np.cumsum(width_i[:-1], dtype=idx_dtype, out=off[1:])
    rep = np.repeat(np.arange(n_prec, dtype=prec_dtype), width_i)
    pos = np.arange(total, dtype=idx_dtype) - off[rep]
    contiguous = bool(start[0] >= 0 and (n_prec == 1 or np.array_equal(start[1:], stop[:-1])))
    if contiguous:
        src_lo, src_hi = int(start[0]), int(stop[-1])
        src = None
    else:
        src_dtype = np.int32 if int(stop.max()) <= 0x7FFF_FFFF else np.int64
        src = start.astype(src_dtype, copy=False)[rep] + pos.astype(src_dtype, copy=False)

    has_z2 = np.zeros(n_prec, dtype=bool)
    ids_parts, ions_parts, ords_parts, chgs_parts, ints_parts = [], [], [], [], []
    for col, code, charge in SERIES:
        raw = intensity_df[col].to_numpy(dtype=np.float32, copy=False)
        vals = raw[src_lo:src_hi] if contiguous else raw[src]
        row_keep = (vals > 0.0) | ~np.isfinite(vals)
        k = np.flatnonzero(row_keep).astype(idx_dtype, copy=False)
        if k.size == 0:
            continue
        p_k = rep[k]
        if charge == 2:
            has_z2[p_k] = True
        ids_parts.append(rid[p_k])
        ions_parts.append(np.full(k.size, code, dtype=np.int8))
        if code == 0:
            ords_parts.append((pos[k] + 1).astype(np.int32, copy=False))
        else:
            ords_parts.append((n_aa[p_k] - 1 - pos[k]).astype(np.int32, copy=False))
        chgs_parts.append(np.full(k.size, charge, dtype=np.int32))
        ints_parts.append(np.ascontiguousarray(vals[k], dtype=np.float32))

    zero_z2 = rid[~has_z2]
    if zero_z2.size:
        ids_parts.append(zero_z2)
        ions_parts.append(np.zeros(zero_z2.size, dtype=np.int8))
        ords_parts.append(np.ones(zero_z2.size, dtype=np.int32))
        chgs_parts.append(np.full(zero_z2.size, 2, dtype=np.int32))
        ints_parts.append(np.zeros(zero_z2.size, dtype=np.float32))

    return (
        np.concatenate(ids_parts),
        np.concatenate(ions_parts),
        np.concatenate(ords_parts),
        np.concatenate(chgs_parts),
        np.concatenate(ints_parts),
    )


def to_table(parts):
    ids, ions, ords, chgs, ints = parts
    ion_type = pa.DictionaryArray.from_arrays(
        pa.array(ions, pa.int8()), pa.array(list(ION_CODES), pa.string())
    ).dictionary_decode()
    return pa.table(
        {
            "id": pa.array(ids, pa.uint32()),
            "ion_type": ion_type,
            "ordinal": pa.array(ords, pa.int32()),
            "frag_charge": pa.array(chgs, pa.int32()),
            "intensity": pa.array(ints, pa.float32()),
        },
        schema=OUT_SCHEMA,
    )


def model_dir(subdir):
    """`<MUMDIA_MODEL_DIR>/<subdir>` when MUMDIA_MODEL_DIR is set and not blank, else
    None: the predictor's own default location."""
    root = os.environ.get("MUMDIA_MODEL_DIR", "").strip()
    return os.path.join(root, subdir) if root else None


def use_model_dir(settings):
    """Point AlphaPeptDeep's home, where its pretrained models are downloaded and read, at
    `<MUMDIA_MODEL_DIR>/peptdeep` when MUMDIA_MODEL_DIR is set. Returns the directory, or
    None when the package default stays. peptdeep >= 1.5 reads `PEPTDEEP_HOME` from
    `global_settings` each time it locates the model archive, so this must run before
    `ModelManager` is created."""
    where = model_dir("peptdeep")
    if where:
        settings["PEPTDEEP_HOME"] = where
    return where


CHUNK_ROWS = 200_000
MIN_MP_ROWS = 3_000
MIN_SLICE_ROWS = 1_000

# Empirical per-worker footprint (~1.45 GB PyTorch + AlphaPeptDeep + ~0.55 GB active slice)
# and parent reserve, preventing the 64-worker x 1.45 GB (94 GB) OOM fan-out.
PEPTDEEP_WORKER_RAM_BYTES = 2 * (1 << 30)
PEPTDEEP_PARENT_RESERVE_BYTES = 2 * (1 << 30)
PEPTDEEP_TARGET_THREADS_PER_WORKER = 4
PEPTDEEP_MAX_CPU_WORKERS = 8
PEPTDEEP_FALLBACK_MAX_WORKERS = 4

_UNSET = object()
_WORKER_STATE = {}
_UNMOD_ASCII_RE = r"^[A-Za-z]+$"


def _decode_if_dict(col):
    return col.dictionary_decode() if pa.types.is_dictionary(col.type) else col


def _record_unsupported_sample(samples, pform, limit=5):
    if pform in samples:
        return
    if len(samples) < limit:
        samples.add(pform)
        return
    worst = max(samples)
    if pform < worst:
        samples.remove(worst)
        samples.add(pform)


def _validate_peptidoforms(in_path, chunk):
    """Pass 1: stream `peptidoform` column, count supported/unsupported, collect mod specs."""
    n_total = 0
    n_kept = 0
    n_unsupported = 0
    unsupported_samples = set()
    mod_specs = set()
    with pq.ParquetFile(in_path) as pf:
        for batch in pf.iter_batches(batch_size=chunk, columns=["peptidoform"]):
            n_batch = batch.num_rows
            if n_batch == 0:
                del batch
                continue
            n_total += n_batch
            pcol = _decode_if_dict(batch.column(0))
            is_unmod = pc.fill_null(pc.match_substring_regex(pcol, _UNMOD_ASCII_RE), False)
            if bool(pc.all(is_unmod).as_py()):
                n_kept += n_batch
                mod_specs.add("")
            else:
                non_unmod = pc.filter(pcol, pc.invert(is_unmod))
                n_unmod = n_batch - len(non_unmod)
                if n_unmod:
                    n_kept += n_unmod
                    mod_specs.add("")
                vc = pc.value_counts(non_unmod)
                for pform, cnt in zip(
                    vc.field("values").to_pylist(),
                    vc.field("counts").to_pylist(),
                ):
                    p = parse_peptidoform(pform)
                    if p is None:
                        n_unsupported += cnt
                        _record_unsupported_sample(unsupported_samples, pform)
                    else:
                        n_kept += cnt
                        mod_specs.add(p[1])
                del non_unmod, vc
            del batch, pcol, is_unmod
    return n_total, n_kept, n_unsupported, unsupported_samples, mod_specs


def _parse_batch(pcol, ids, charges, has_unsupported):
    pcol = _decode_if_dict(pcol)
    n_batch = len(pcol)
    is_unmod = pc.fill_null(pc.match_substring_regex(pcol, _UNMOD_ASCII_RE), False)
    if bool(pc.all(is_unmod).as_py()):
        seqs = pc.utf8_upper(pcol).to_pylist()
        return ids, seqs, [""] * n_batch, [""] * n_batch, charges
    pforms = pcol.to_pylist()
    unmod_flags = is_unmod.to_pylist()
    seqs, mods, mod_sites = [], [], []
    drop_idx = [] if has_unsupported else None
    cache = {}
    for idx, (pform, is_u) in enumerate(zip(pforms, unmod_flags)):
        if is_u:
            seqs.append(pform.upper())
            mods.append("")
            mod_sites.append("")
            continue
        parsed = cache.get(pform, _UNSET)
        if parsed is _UNSET:
            parsed = parse_peptidoform(pform)
            cache[pform] = parsed
        if parsed is None:
            if drop_idx is not None:
                drop_idx.append(idx)
            continue
        seqs.append(parsed[0])
        mods.append(parsed[1])
        mod_sites.append(parsed[2])
    if drop_idx:
        keep_mask = np.ones(n_batch, dtype=bool)
        keep_mask[drop_idx] = False
        ids = np.ascontiguousarray(ids[keep_mask], dtype=np.uint32)
        charges = np.ascontiguousarray(charges[keep_mask], dtype=np.int32)
    return ids, seqs, mods, mod_sites, charges


def _iter_supported_chunks(in_path, chunk, has_unsupported):
    """Pass 2: stream supported rows as exact `chunk`-row batches (plus final tail)."""
    carry_ids = []
    carry_charges = []
    carry_seqs = []
    carry_mods = []
    carry_sites = []
    carry_n = 0
    with pq.ParquetFile(in_path) as pf:
        for batch in pf.iter_batches(
            batch_size=chunk, columns=["id", "peptidoform", "charge"]
        ):
            if batch.num_rows == 0:
                del batch
                continue
            ids = (
                batch.column("id")
                .to_numpy(zero_copy_only=False)
                .astype(np.uint32, copy=False)
            )
            charges = (
                batch.column("charge")
                .to_numpy(zero_copy_only=False)
                .astype(np.int32, copy=False)
            )
            pcol = batch.column("peptidoform")
            del batch
            ids, seqs, mods, mod_sites, charges = _parse_batch(
                pcol, ids, charges, has_unsupported
            )
            del pcol
            n_valid = len(ids)
            if n_valid == 0:
                continue
            if carry_n == 0 and n_valid == chunk:
                yield ids, seqs, mods, mod_sites, charges
                continue
            carry_ids.append(ids)
            carry_charges.append(charges)
            carry_seqs.extend(seqs)
            carry_mods.extend(mods)
            carry_sites.extend(mod_sites)
            carry_n += n_valid
            del ids, seqs, mods, mod_sites, charges
            while carry_n >= chunk:
                all_ids = carry_ids[0] if len(carry_ids) == 1 else np.concatenate(carry_ids)
                all_chgs = (
                    carry_charges[0]
                    if len(carry_charges) == 1
                    else np.concatenate(carry_charges)
                )
                yield (
                    np.ascontiguousarray(all_ids[:chunk], dtype=np.uint32),
                    carry_seqs[:chunk],
                    carry_mods[:chunk],
                    carry_sites[:chunk],
                    np.ascontiguousarray(all_chgs[:chunk], dtype=np.int32),
                )
                rem = carry_n - chunk
                if rem:
                    carry_ids = [all_ids[chunk:].copy()]
                    carry_charges = [all_chgs[chunk:].copy()]
                    carry_seqs = carry_seqs[chunk:]
                    carry_mods = carry_mods[chunk:]
                    carry_sites = carry_sites[chunk:]
                else:
                    carry_ids = []
                    carry_charges = []
                    carry_seqs = []
                    carry_mods = []
                    carry_sites = []
                carry_n = rem
                del all_ids, all_chgs
    if carry_n > 0:
        out_ids = carry_ids[0] if len(carry_ids) == 1 else np.concatenate(carry_ids)
        out_chgs = (
            carry_charges[0]
            if len(carry_charges) == 1
            else np.concatenate(carry_charges)
        )
        yield (
            np.ascontiguousarray(out_ids, dtype=np.uint32),
            carry_seqs,
            carry_mods,
            carry_sites,
            np.ascontiguousarray(out_chgs, dtype=np.int32),
        )


def _chunk_to_df(pd, ids, seqs, mods, mod_sites, charges, nce, instrument):
    return pd.DataFrame(
        {
            "mumdia_id": ids,
            "sequence": seqs,
            "mods": mods,
            "mod_sites": mod_sites,
            "charge": charges,
            "nce": np.float32(nce),
            "instrument": instrument,
        }
    )


def _prefetch_one(iterable):
    """Yield items from `iterable` while preparing one item ahead on a daemon thread.

    `iterable` is consumed exclusively on the producer thread so readers such as
    `pq.ParquetFile` are never shared across threads.
    """
    q = queue.Queue(maxsize=1)
    stop = threading.Event()
    end = object()

    def _put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _produce():
        it = iter(iterable)
        try:
            for item in it:
                if stop.is_set():
                    break
                if not _put((False, item)):
                    break
            else:
                _put((False, end))
        except BaseException as exc:
            _put((True, exc))
        finally:
            close = getattr(it, "close", None)
            if callable(close):
                close()

    t = threading.Thread(target=_produce, name="peptdeep-prefetch", daemon=True)
    t.start()
    try:
        while True:
            is_err, val = q.get()
            if is_err:
                raise val
            if val is end:
                return
            yield val
    finally:
        stop.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        t.join()


def plan_cpu_execution(asked_procs, phys_cores=None, avail_ram_bytes=_UNSET):
    """Return `(workers, threads_per_worker, core_budget)` for CPU prediction.

    Bounds worker processes by BOTH physical cores (`_torch_threads.physical_cores`) and
    available RAM (`_lib_io.available_ram_bytes`), and pins per-worker intra-op threads so
    `workers * threads_per_worker <= core_budget` (zero N*N oversubscription).
    """
    cpu = os.cpu_count() or 1
    if phys_cores is None:
        phys, _ = physical_cores()
        phys_cores = phys or cpu
    core_budget = max(1, min(max(1, int(asked_procs)), max(1, int(phys_cores))))
    core_workers = max(1, core_budget // PEPTDEEP_TARGET_THREADS_PER_WORKER)

    if avail_ram_bytes is _UNSET:
        avail_ram_bytes = available_ram_bytes()
    if avail_ram_bytes is None:
        ram_workers = PEPTDEEP_FALLBACK_MAX_WORKERS
    else:
        usable = max(0, int(avail_ram_bytes) - PEPTDEEP_PARENT_RESERVE_BYTES)
        ram_workers = max(1, usable // PEPTDEEP_WORKER_RAM_BYTES)

    workers = max(1, min(core_budget, core_workers, ram_workers, PEPTDEEP_MAX_CPU_WORKERS))
    threads_per_worker = max(1, core_budget // workers)
    return workers, threads_per_worker, core_budget


def _configure_torch_threads(torch_mod, threads):
    """Pin PyTorch intra-op (and inter-op=1) threads; tolerates stubbed torch in tests."""
    n = max(1, int(threads))
    set_intra = getattr(torch_mod, "set_num_threads", None)
    if callable(set_intra):
        set_intra(n)
    set_interop = getattr(torch_mod, "set_num_interop_threads", None)
    if callable(set_interop):
        try:
            set_interop(1)
        except RuntimeError:
            # PyTorch refuses interop changes after parallel work has already started.
            pass


def _peptdeep_worker_init(model, nce, instrument, threads_per_worker, model_home):
    """Persistent CPU worker initializer: pins threads and loads ModelManager once."""
    pin_thread_env(threads_per_worker)
    import pandas as pd
    import torch
    from peptdeep.pretrained_models import ModelManager
    from peptdeep.settings import global_settings

    _configure_torch_threads(torch, threads_per_worker)
    if model_home:
        global_settings["PEPTDEEP_HOME"] = model_home
    mm = ModelManager(device="cpu")
    mm.load_installed_models(model)
    _WORKER_STATE.clear()
    _WORKER_STATE["pd"] = pd
    _WORKER_STATE["mm"] = mm
    _WORKER_STATE["nce"] = np.float32(nce)
    _WORKER_STATE["instrument"] = instrument


def _peptdeep_worker_predict(task):
    """Predict one compact slice in a persistent worker and flatten with PS-21 filter."""
    ids, seqs, mods, mod_sites, charges = task
    pd = _WORKER_STATE["pd"]
    mm = _WORKER_STATE["mm"]
    df = pd.DataFrame(
        {
            "mumdia_id": ids,
            "sequence": seqs,
            "mods": mods,
            "mod_sites": mod_sites,
            "charge": charges,
            "nce": _WORKER_STATE["nce"],
            "instrument": _WORKER_STATE["instrument"],
        }
    )
    out = mm.predict_all(
        df,
        predict_items=["ms2"],
        frag_types=FRAG_TYPES,
        multiprocessing=False,
        process_num=1,
    )
    part = fragment_rows(out["precursor_df"], out["fragment_intensity_df"])
    del df, out
    return part


def _split_worker_tasks(ids, seqs, mods, mod_sites, charges, workers):
    """Partition one chunk into <= `workers` contiguous slices with minimal pickle IPC."""
    n = len(seqs)
    if n == 0:
        return []
    n_tasks = min(workers, max(1, (n + MIN_SLICE_ROWS - 1) // MIN_SLICE_ROWS))
    tasks = []
    for i in range(n_tasks):
        lo = (i * n) // n_tasks
        hi = ((i + 1) * n) // n_tasks
        if hi <= lo:
            continue
        tasks.append(
            (
                np.ascontiguousarray(ids[lo:hi], dtype=np.uint32),
                seqs[lo:hi],
                mods[lo:hi],
                mod_sites[lo:hi],
                np.ascontiguousarray(charges[lo:hi], dtype=np.int32),
            )
        )
    return tasks


def _create_cpu_pool(workers, model, nce, instrument, threads_per_worker, model_home):
    """Create ONE persistent `spawn` worker pool (pinning env vars before child spawn)."""
    pin_thread_env(threads_per_worker)
    ctx = multiprocessing.get_context("spawn")
    return ctx.Pool(
        processes=workers,
        initializer=_peptdeep_worker_init,
        initargs=(model, nce, instrument, threads_per_worker, model_home),
    )


@contextlib.contextmanager
def _managed_pool(pool):
    try:
        yield pool
        pool.close()
        pool.join()
    except BaseException:
        pool.terminate()
        pool.join()
        raise


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "generic"
    nce = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
    instrument = sys.argv[5] if len(sys.argv) > 5 else "Lumos"
    cpu = os.cpu_count() or 1
    asked_procs = max(1, int(sys.argv[6]) if len(sys.argv) > 6 else min(8, cpu))

    # Before anything heavy is imported: a mistyped device is a mistyped device, and
    # reporting it as a missing module would send the reader after the wrong problem.
    want = os.environ.get("MUMDIA_PEPTDEEP_DEVICE", "auto").strip().lower()
    if want not in ("auto", "cuda", "cpu"):
        raise SystemExit(
            f"MUMDIA_PEPTDEEP_DEVICE must be auto, cuda or cpu (got {want!r})"
        )

    workers, threads_per_worker, core_budget = plan_cpu_execution(asked_procs)
    pin_thread_env(threads_per_worker if workers > 1 else core_budget)

    import pandas as pd
    import torch
    from alphabase.constants.modification import MOD_DF
    from peptdeep.pretrained_models import ModelManager
    from peptdeep.settings import global_settings

    # AlphaPeptDeep maps an unknown instrument onto its default rather than failing,
    # which would predict a different spectrum than the configuration asked for and
    # say nothing. Check it against the vocabulary the installed version defines.
    vocab = global_settings["model_mgr"]["instrument_group"]
    if instrument not in vocab:
        raise SystemExit(
            f"peptdeep_worker: unknown instrument {instrument!r}. This AlphaPeptDeep "
            f"knows: {', '.join(sorted(set(vocab)))}"
        )

    if want == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "MUMDIA_PEPTDEEP_DEVICE=cuda but torch reports no CUDA device; this torch "
            f"build is {torch.__version__} -- install a CUDA build to use the GPU"
        )
    # AlphaPeptDeep spells its own request "gpu" and falls back to CPU on its own.
    device = "cpu" if want == "cpu" else "gpu"

    # Rows per prediction call. Streamed rather than concatenated at the end: a whole
    # proteome is tens of millions of precursors and hundreds of millions of fragment
    # rows, and holding all of them as arrays before the first byte is written is how
    # the MS2PIP worker once reached 13 GB of Python objects.
    chunk = CHUNK_ROWS
    # Pass 1 streams only `peptidoform` to validate support and collect mod specs before
    # any model load or prediction; Pass 2 streams `chunk`-row supported batches without
    # materializing the full table or casting it to `large_string`.
    n_total, n_kept, n_unsupported, unsupported_samples, mod_specs = _validate_peptidoforms(
        in_path, chunk
    )
    has_unsupported = n_unsupported > 0
    if has_unsupported:
        show = ", ".join(sorted(unsupported_samples))
        print(
            f"peptdeep_worker: {n_unsupported} of {n_total} peptidoforms are not "
            f"expressible for AlphaPeptDeep and are left unpredicted (e.g. {show}). "
            "The engine drops each with its pair and fails above 2%.",
            flush=True,
        )
    if not n_kept:
        with atomic_output(out_path) as tmp:
            pq.write_table(OUT_SCHEMA.empty_table(), tmp, compression="snappy")
        print("peptdeep_worker: nothing to predict")
        return

    known = set(MOD_DF.index)
    missing = check_vocabulary(mod_specs, known)
    if missing:
        raise SystemExit(
            "peptdeep_worker: alphabase does not define these modifications, so their "
            f"intensities would be wrong rather than absent: {', '.join(sorted(missing))}"
        )

    where = use_model_dir(global_settings)
    if where:
        print(f"peptdeep_worker: models in {where} (MUMDIA_MODEL_DIR)", flush=True)
    mm = ModelManager(device=device)
    mm.load_installed_models(model)
    resolved = str(getattr(mm.ms2_model, "device", "unknown"))
    use_cpu_pool = resolved == "cpu" and workers > 1 and n_kept >= MIN_MP_ROWS
    exec_plan = (
        f"workers={workers} x threads={threads_per_worker}"
        if use_cpu_pool
        else f"threads={core_budget}"
    )
    # Said out loud because the difference is an order of magnitude in wall time on a
    # whole-proteome library, and `auto` on a CPU-only torch build looks identical to
    # a working GPU from the outside.
    print(
        f"peptdeep_worker: peptdeep model={model} nce={nce} instrument={instrument} "
        f"device={want} -> {resolved} ({exec_plan}, torch {torch.__version__})",
        flush=True,
    )
    if want == "auto" and not resolved.startswith("cuda"):
        print(
            "peptdeep_worker: running on CPU. On a whole-proteome library this is the "
            "slow path; a CUDA torch build in this environment would use the GPU.",
            flush=True,
        )

    n_rows = 0
    if use_cpu_pool:
        # Release parent model weights before spawning workers so the parent does not hold
        # an idle copy alongside the persistent CPU worker pool.
        del mm
        gc.collect()
        done = 0
        with atomic_output(out_path) as tmp, pq.ParquetWriter(
            tmp, OUT_SCHEMA, compression="snappy"
        ) as writer, _managed_pool(
            _create_cpu_pool(workers, model, nce, instrument, threads_per_worker, where)
        ) as pool:
            for ids, seqs, mods, mod_sites, charges in _iter_supported_chunks(
                in_path, chunk, has_unsupported
            ):
                n_batch = len(ids)
                tasks = _split_worker_tasks(ids, seqs, mods, mod_sites, charges, workers)
                del ids, seqs, mods, mod_sites, charges
                for part in pool.imap(_peptdeep_worker_predict, tasks):
                    if part is not None:
                        tbl_out = to_table(part)
                        writer.write_table(tbl_out)
                        n_rows += part[0].size
                        del tbl_out, part
                        pa.default_memory_pool().release_unused()
                del tasks
                pa.default_memory_pool().release_unused()
                done += n_batch
                print(
                    f"peptdeep_worker: {done}/{n_kept} peptidoforms predicted",
                    flush=True,
                )
    else:
        pin_thread_env(core_budget)
        _configure_torch_threads(torch, core_budget)

        def _df_chunks():
            for ids, seqs, mods, mod_sites, charges in _iter_supported_chunks(
                in_path, chunk, has_unsupported
            ):
                n_batch = len(ids)
                df = _chunk_to_df(pd, ids, seqs, mods, mod_sites, charges, nce, instrument)
                del ids, seqs, mods, mod_sites, charges
                yield n_batch, df

        done = 0
        with atomic_output(out_path) as tmp, pq.ParquetWriter(
            tmp, OUT_SCHEMA, compression="snappy"
        ) as writer:
            # Chunks of the supported rows: every prediction call gets the rows it got when
            # they were all parsed up front. Overlap chunk prep only on GPU; on CPU keep it
            # synchronous to avoid GIL contention with PyTorch CPU inference.
            chunk_iter = (
                _prefetch_one(_df_chunks())
                if resolved.startswith("cuda")
                else _df_chunks()
            )
            with contextlib.closing(chunk_iter):
                for n_batch, df in chunk_iter:
                    out = mm.predict_all(
                        df,
                        predict_items=["ms2"],
                        frag_types=FRAG_TYPES,
                        # AlphaPeptDeep may reorder the frame it is given (it batches by peptide
                        # length), so `mumdia_id` is carried THROUGH the call and read back from
                        # the returned precursor frame rather than zipped against the input.
                        multiprocessing=False,
                        process_num=1,
                    )
                    part = fragment_rows(out["precursor_df"], out["fragment_intensity_df"])
                    del df, out
                    if part is not None:
                        tbl_out = to_table(part)
                        writer.write_table(tbl_out)
                        n_rows += part[0].size
                        del tbl_out, part
                    pa.default_memory_pool().release_unused()
                    done += n_batch
                    print(
                        f"peptdeep_worker: {done}/{n_kept} peptidoforms predicted",
                        flush=True,
                    )
    pa.default_memory_pool().release_unused()
    print(f"peptdeep_worker: {n_kept} peptidoforms -> {n_rows} fragment rows")


if __name__ == "__main__":
    main()
