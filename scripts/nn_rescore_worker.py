"""PyTorch semi-supervised NN rescorer sidecar (Stage F, RescorerKind::NnTorch).

Usage:
    python nn_rescore_worker.py <input.pin> <output.parquet>

Reads a Percolator PIN, rescores it with a PyTorch MLP trained in the
Percolator/mokapot semi-supervised scheme, writes `candidate_id` (the SpecId tail)
+ `score` + `q_value`. Scores EVERY PSM (targets and decoys) so target-decoy FDR
downstream is intact. Same positional-CLI file contract as `mokapot_worker.py`;
select it with `rescore.classifier = "nn_torch"` and point `rescore.python` at an
interpreter with torch + pandas + pyarrow.

Algorithm (per CV fold, so every PSM is scored out-of-fold by a model that never
trained on it): initialise from the best single feature+sign, then iterate
{recompute target-decoy q on the training folds -> targets at q<=train_fdr are
positives, decoys negatives -> train the MLP (from scratch, or warm-started from the
previous round under MUMDIA_NN_WARM_START) -> rescore} for `iters` rounds; score the
held-out fold with the final model.

MEMORY (multi-run / large PINs): two feature backends behind one accessor.
    - in-memory (the default, unless the decoded matrix exceeds MUMDIA_NN_STREAM_GB):
      one n x features float32 block plus one fold's gathered training rows. The load is
      streamed row group by row group (at most two decoded groups held) and its transients
      are returned to the OS before training starts. Under MUMDIA_NN_PARALLEL (the
      default) the block is a disk-backed memmap the training processes share. Mean/std
      standardisation: one transform for every backend and every handoff, so a score does
      not depend on which one ran (docs/31 F5).
    - streaming memmap (large PINs, or MUMDIA_NN_STREAM=1): the matrix is a disk-backed
      float32 memmap, filled by the in-memory loader from a parquet or raw handoff (a
      tab-separated PIN is read once in chunks), with the per-row metadata read in
      batches; training and scoring then draw MINIBATCHES indexed into the memmap, so
      peak RAM is one batch + per-row metadata, NOT the whole matrix.

Determinism note (docs/14_build_test_deploy_gotchas.md): NN training is only
approximately reproducible. Set MUMDIA_NN_SEEDS>1 to ensemble seeds and average
out-of-fold scores.

Input format: either the legacy tab-separated PIN or a Parquet feature table, chosen by the
file extension (.parquet / .pq). Parquet avoids serialising the whole feature matrix as text -
measured at 34% of a rescore on a 1.5M-row subset, and worse at full scale where a 30 GB text
PIN also forced the streaming backend. Column names and semantics are identical either way.

A third form, the raw handoff (`rescore.handoff = raw`, the default), is given as a
`<name>.raw.json` description: the features as one row-major little-endian float32 `.npy`
matrix (rows x features), the metadata columns (SpecId, Label, ScanNr, ExpMass, CalcMass,
Peptide, Proteins) in a small parquet beside it, and in the JSON the feature names, the
per-feature min/max (for the constant-column drop the parquet footer serves otherwise) and
the row-group size of the equivalent parquet handoff. The matrix is copied into the
worker's matrix with no parquet decode and no column-to-row transpose, and the float64
moments are summed over the same partition as the parquet load, so the matrix, mean, std
and scores are byte-identical to a parquet handoff of the same rows.

Env knobs (all optional). The engine sets the training knobs from `rescore.*` on every
run, so the defaults below are those of the worker run by hand:
    MUMDIA_NN_FOLDS       = 3        cross-validation folds
    MUMDIA_NN_ITERS       = 5        semi-supervised self-training iterations
    MUMDIA_NN_EPOCHS      = 25       NN epochs per iteration
    MUMDIA_NN_HIDDEN      = "128,64" comma-separated hidden layer sizes
    MUMDIA_NN_DROPOUT     = 0.3
    MUMDIA_NN_LR          = 1e-3
    MUMDIA_NN_WD          = 1e-4     weight decay
    MUMDIA_NN_BATCH       = 4096
    MUMDIA_NN_TRAIN_FDR   = 0.01     positive-selection FDR during training
    MUMDIA_NN_SEEDS       = 1        seed models to ensemble (average OOF)
    MUMDIA_NN_SEED        = 0        base seed; ensemble member s uses SEED + s (seeded repeats)
    MUMDIA_NN_STREAM      = auto     auto|1|0  force the streaming memmap backend
    MUMDIA_NN_STREAM_GB   = auto     auto-stream when the decoded feature matrix exceeds
                                     this many GB. Unset, it is TWICE free physical
                                     memory, never below the historical 4 GB: the memmap
                                     measured ~9x slower than RAM (166 min against ~20 on
                                     a 4.52 GB matrix), so it is a last resort and the
                                     page file absorbs a matrix that merely overflows.
                                     Set it explicitly on a machine with no page file.
    MUMDIA_NN_CHUNK       = 250000   PIN rows per read chunk (streaming backend)
    MUMDIA_NN_INIT_SAMPLE = 300000   rows used to pick the init feature. When no feature
                                     reaches the training FDR on that sample the scan is
                                     repeated on 4x the rows, up to the whole fold: on an
                                     8.07M-row immunopeptidomics pool 300k rows (3.7%)
                                     held too few true PSMs for any of 347 features to
                                     pass 1%, the scan returned an arbitrary feature with
                                     0 and the fold aborted, while the same features gave
                                     150-217 at 1% on a 2M pool of the same run.
    MUMDIA_NN_INIT_FDR_MAX = 0.05    first-iteration bootstrap only: when the init feature
                                     selects no positive at the training FDR over the
                                     whole fold, the threshold is loosened in steps
                                     (0.02, 0.05, 0.1) up to this ceiling for the choice
                                     of that feature and that one selection; every later
                                     iteration re-selects at the training FDR on the
                                     model's own scores. 0 disables the ladder and
                                     restores the hard error.
    MUMDIA_NN_INIT_TOPK   = 0        > 0 sorts only a top-k window per feature in the init
                                     scan instead of the whole sample (7.2x on that phase).
                                     NOT exact: tie ordering at the window edge shifted 30 of
                                     774 counts by 1-2 in testing, though the chosen feature
                                     was unchanged. 0 (default) keeps the exact full sort.
    MUMDIA_NN_EARLY_STOP  = 1        stop self-training once the positive set stabilises
    MUMDIA_NN_EARLY_STOP_TOL = 0.01  churn tolerance for that stop; 0 means exact equality,
                                     which measurably never triggers (dropout + retraining
                                     flips a few borderline PSMs every iteration forever).
                                     Measured on a 40k pool at iters=10: tol 0.01 -> 1.59x
                                     for -0.4% peptides (within NN noise); 0.03 -> 2.15x
                                     for -1.0%; 0.002 -> only 1.06x.
    MUMDIA_NN_WARM_START  = 0        1 reuses the previous iteration's weights AND Adam
                                     state instead of rebuilding the model from random
                                     initialisation every iteration. The from-scratch default
                                     is Percolator's behaviour and is why EPOCHS=25 is needed
                                     each time; warm starting lets later iterations use far
                                     fewer (see MUMDIA_NN_WARM_EPOCHS). Changes the training
                                     trajectory, so gate on peptides + decoy% before enabling.
    MUMDIA_NN_WARM_EPOCHS = 0        epochs per iteration once warm-started (0 = keep EPOCHS).
                                     Applies from the second iteration on; the first still
                                     runs the full EPOCHS to leave random initialisation.
    MUMDIA_NN_TRAIN_SUB   = 0        subsample the per-iteration TRAINING rows: a fraction
                                     in (0, 1], or an absolute row cap if > 1. 0 (default)
                                     trains on every selected positive and every decoy, the
                                     historical behaviour. Stratified, so class balance and
                                     pos_weight are preserved; positive SELECTION still runs
                                     over the full fold, so this trades gradient steps for
                                     wall time without narrowing what can be discovered.
    MUMDIA_NN_NEG_SELECT  = random   which decoys survive NEG_RATIO: random | margin |
                                     hybrid. `margin` keeps the highest-scoring (hardest)
                                     decoys under the current model, `hybrid` splits the
                                     budget half hard / half random. Only meaningful with
                                     NEG_RATIO > 0.
    MUMDIA_NN_NEG_RATIO   = 0        cap TRAINING negatives at this multiple of the
                                     positives selected in the same iteration (e.g. 3 = at
                                     most 3 decoys per positive). 0 (default) trains on every
                                     decoy in the fold, which is ~15:1 in practice, so most
                                     gradient steps go to negatives. FDR is unaffected -
                                     decoys are thinned for TRAINING only; scoring,
                                     target/decoy competition and q-values still use the full
                                     pool. pos_weight is recomputed from the capped set.
    MUMDIA_NN_FEATURES    = ""       restrict rescoring to these features: comma-separated
                                     names, or a path to a file with one name per line.
                                     Applied before the PIN is read, so dropped columns are
                                     never parsed or moved. Empty (default) uses all.
    MUMDIA_NN_DEVICE      = auto     auto|cuda|cpu. auto uses the GPU when torch can see
                                     one. Forcing gives a device-only comparison within one
                                     environment; cuda errors out rather than silently
                                     falling back to CPU on a CPU-only torch build.
    MUMDIA_NN_THREADS     = 16       torch CPU threads asked for (0 = leave torch's default);
                                     the engine passes its --threads here
    MUMDIA_NN_DROP_CONSTANT = 1      drop feature columns that are constant over the pool
                                     (from the parquet footer's per-column statistics, so no
                                     read). A constant column standardises to exactly 0 and
                                     contributes nothing to any prediction, but its first-layer
                                     weights see only Adam's L2 term and decay below 1.2e-38;
                                     on Intel cores every FMA on a subnormal operand then takes
                                     a ~100x microcode assist, which made a desktop rescore 6x
                                     slower than the same pool on an EPYC. 0 = keep them.
    MUMDIA_NN_CLAMP_TINY  = 1e-20    once per epoch, set every parameter and buffer with
                                     |value| below this to exactly 0. Removes the subnormal
                                     source itself: Adam + L2 shrinks parameters that get no
                                     data gradient (dead units, their BatchNorm scale/shift and
                                     running variances) geometrically until they cross 1.2e-38;
                                     a value below 1e-20 contributes nothing to a float32 sum, a
                                     weight of exactly 0 stays 0, and 0 x anything is 0. Works on
                                     every CPU without touching the FPU. 0 = off.
    MUMDIA_NN_FLUSH_DENORMAL = 1     flush subnormal float32 to zero in torch (FTZ/DAZ). The
                                     constant columns are not the only subnormal source: dead
                                     hidden units and their BatchNorm buffers decay too (census
                                     on the six-run pool: up to ~6,400 parameters, 11 buffers,
                                     ~3,000 activations per round), and without this the desktop
                                     rescore took 61.8 min against 11.4 with it. Any change to
                                     the arithmetic reshuffles a single seed's count by up to
                                     ~0.4% (thread count, column set, this flag alike); means
                                     over seeds are flat. 0 = leave the FPU default.
    MUMDIA_NN_DEBUG_DENORMALS = 0    1 = after every training round, count subnormal cells in
                                     the model's parameters, buffers and one chunk's
                                     activations, and print them (diagnostic only)
    MUMDIA_NN_THREAD_CAP  = auto     ceiling on those threads. auto = the performance-core
                                     count on a hybrid (P+E core) CPU, else 16. 0 = no cap.
                                     Measured: the MLP is flat from 16 to 64 threads on two
                                     EPYC generations, and on an i9-13900KS (8P+16E) 30
                                     threads took 6x longer than 8 on a 3.1M-row pool.
    MUMDIA_NN_PREGATHER_GB= 8        pre-gather the fold's training rows when they fit in
                                     this many GB (one gather per iteration instead of a
                                     fancy-index copy per minibatch)
    MUMDIA_NN_LOAD_THREADS = auto    threads that fill the in-memory matrix from a parquet
                                     handoff: each 32,768-row moment sub-block of a row group
                                     is written straight into its rows and its float64 sums
                                     are added in the original order, so the matrix, mean and
                                     std are byte-identical. auto = min(8, torch CPU threads);
                                     each thread holds a 32,768 x features float64 buffer.
                                     0 = the original serial loop (no read-ahead/pre_buffer).
    MUMDIA_NN_READ_AHEAD  = 1        decode row group r+1 on a reader thread while r is being
                                     filled (at most two decoded groups resident). 0 = off.
    MUMDIA_NN_PRE_BUFFER  = 1        open the reader's ParquetFile with pre_buffer=True
                                     (coalesced column-chunk reads). 0 = off.
    MUMDIA_NN_SCAN_THREADS = auto    threads for the init feature scan (one column, both
                                     signs, per task; the winner is reduced in the serial
                                     (column, sign) order, so the choice is identical).
                                     auto = the torch CPU thread count. Always capped by the
                                     two knobs below. 1 = serial.
    MUMDIA_NN_SCAN_ROWS_PER_THREAD = 20000  init-sample rows per scan thread: a smaller
                                     sample starts fewer threads.
    MUMDIA_NN_SCAN_MEM_GB = 1        transient memory the scan tasks in flight may hold
                                     together, at about 64 bytes per sample row each. Binds
                                     only when the init sample escalates to millions of
                                     rows (3 tasks at 4.8M rows).
    MUMDIA_NN_SELECT      = window   how each round selects its positives: window = sort
                                     only the top rows down to the (floor(fdr * targets)+1)-th
                                     best decoy, certify that no later row can be accepted,
                                     else fall back to the full sort; the hybrid/margin decoy
                                     order uses one uint64 key sort. Both reproduce the stable
                                     argsort exactly. full = the previous full sort each round.
    MUMDIA_NN_GATHER      = torch    how `score_idx` gathers a scoring batch on the
                                     in-memory backend: torch = `torch.index_select` into
                                     one reused numpy-allocated buffer (multi-threaded);
                                     numpy = the previous `Xs[idx]` fancy index. Same
                                     values, same shapes; byte-identical scores where
                                     checked (Windows x86-64, torch 2.6, CPU and CUDA; the
                                     tests repeat it on the host that runs them). The
                                     streaming backend always uses the numpy path.
    MUMDIA_NN_PARALLEL    = auto     trains the (seed, fold) tasks in spawned processes, the
                                     default since 2026-09-27. The matrix is shared through
                                     a read-only memmap next to the output (the in-memory
                                     backend writes it there instead of to RAM), not copied
                                     per process. The epoch shuffle is keyed per (seed,
                                     fold, iteration, epoch) rather than drawn from one
                                     stream per seed, so the scores do not depend on the
                                     process count (1 runs the same keyed tasks in-process,
                                     skipping the memmap copy and child spawn). auto = as many
                                     processes as the
                                     tasks, the cores and the memory allow
                                     (`auto_parallel_processes`); N > 0 = N processes;
                                     0 = the serial loop, the scores before 2026-09-27.
    MUMDIA_NN_PARALLEL_THREADS = auto  torch threads per process under MUMDIA_NN_PARALLEL;
                                     auto = the serial worker's resolved thread count. Fixed
                                     per process, so the arithmetic of a task does not depend
                                     on how many processes run.
    MUMDIA_NN_FINAL_POOL_SCORE = 0   1 = also score the training pool after the LAST
                                     round and log its target count. Those scores feed no
                                     later selection, so by default the pass is skipped and
                                     the per-fold log line reports the held-out fold's
                                     count instead. Scores are identical either way.

Performance notes (measured on a 32-core CPU box, 1.3M-PSM rescore):
    The MLP is tiny (387->128->64->1, ~58k params) but is executed ~160,500 times
    (batches x epochs x iters x folds), so wall time is dominated by STEP COUNT, not by
    model size: cutting the model to 15k params changed runtime by 1.02x, while
    `ITERS` (linear) and `BATCH` (1.5x from 4096->16384, per-row cost 1.60->1.04 us) do
    move it. Threads saturate at 16 (32 is slower than 16). The per-minibatch
    `Xs[idx]` fancy-index gather was ~25% of runtime; `PREGATHER_GB` removes it.
"""

import hashlib
import os
import queue
import re
import sys
import threading
import time

import _torch_threads  # standard library only; torch is imported inside main()
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

NON_FEATURE = {"SpecId", "Label", "ScanNr", "ExpMass", "CalcMass", "Peptide", "Proteins"}


def env_f(name, default):
    return float(os.environ.get(name, default))


def env_i(name, default):
    return int(os.environ.get(name, default))


def strip_pep(p):
    # The dash of a terminal group goes with its bracket: `[Acetyl]-PEPK` is PEPK.
    # Keep regex calls inline so standalone AST extraction (test_terminal_mods.py) works.
    s = re.sub(r"-?\[[^\]]*\]-?", "", str(p))
    s = re.sub(r"^[A-Z-]\.", "", s)
    s = re.sub(r"\.[A-Z-]$", "", s)
    return s


def peptide_fold(peptide, folds):
    """Fallback fold index, hashed from the mod-stripped peptidoform.

    Does NOT place a target and its paired decoy in the same fold: `strip_pep` leaves
    the `DECOY_` marker in place, and for a reverse-decoy library the decoy peptidoform
    is the reversed sequence, so no string derived from it reaches its target. Kept only
    for a PIN written without fold keys.
    """
    return int(hashlib.md5(strip_pep(peptide).encode()).hexdigest(), 16) % folds


def _folds_arrow_peptides(pep_arr, folds):
    """Fold index per row for an Arrow peptide array, hashing unique strings via dictionary encode."""
    if len(pep_arr) == 0:
        return np.empty(0, np.int16)
    enc = pc.dictionary_encode(pep_arr)
    if enc.indices.null_count:
        return np.array([peptide_fold(p, folds) for p in pep_arr.to_pylist()], np.int16)
    uniq = enc.dictionary.to_pylist()
    uniq_folds = np.fromiter(
        (peptide_fold(p, folds) for p in uniq), dtype=np.int16, count=len(uniq)
    )
    return uniq_folds[enc.indices.to_numpy(zero_copy_only=False)]


def mix_fold_keys(keys, chunk=1_000_000):
    """The splitmix64 finaliser of each key (uint64, wrapping): a bijection that spreads
    keys sharing a factor. The same mix as `rescoring::mix_fold_key` in the engine."""
    arr = np.asarray(keys)
    n = len(arr)
    out = np.empty(n, dtype=np.uint64)
    if n == 0:
        return out
    step = max(1, min(int(chunk), n))
    tmp = np.empty(step, dtype=np.uint64)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    s30, s27, s31 = np.uint64(30), np.uint64(27), np.uint64(31)
    with np.errstate(over="ignore"):
        for i0 in range(0, n, step):
            k = min(step, n - i0)
            z = out[i0:i0 + k]
            t = tmp[:k]
            np.copyto(z, arr[i0:i0 + k], casting="unsafe")
            z += c1
            np.right_shift(z, s30, out=t)
            z ^= t
            z *= c2
            np.right_shift(z, s27, out=t)
            z ^= t
            z *= c3
            np.right_shift(z, s31, out=t)
            z ^= t
    return out


def _fold_keys_to_folds(fold_keys, folds, chunk=1_000_000):
    """Compute per-row `int16` fold indices directly from `fold_keys` in bounded memory.

    Matches `(fold_keys_for(fold_keys, folds) % folds).astype(np.int16)` exactly while
    keeping transient memory to one chunk instead of full `uint32`/`int64`/`uint64` copies.
    """
    arr = np.asarray(fold_keys)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.int16)
    folds_i = int(folds)
    if folds_i < 2:
        return np.zeros(n, dtype=np.int16)
    step = max(1, min(int(chunk), n))
    rem = np.empty(n, dtype=np.int16)
    counts = np.zeros(folds_i, dtype=np.int64)
    if arr.dtype.kind == "u" and folds_i < (1 << (arr.dtype.itemsize * 8)):
        folds_val = arr.dtype.type(folds_i)
    else:
        folds_val = folds_i
    for i0 in range(0, n, step):
        k = min(step, n - i0)
        r = arr[i0:i0 + k] % folds_val
        rv = rem[i0:i0 + k]
        rv[:] = r
        counts += np.bincount(rv, minlength=folds_i)
    if int(counts.min()) * 2 * folds_i >= n:
        return rem
    print(
        "nn_rescore_worker: the fold keys modulo %d leave a fold under half its share "
        "(%s); folding on a mix of the keys instead" % (folds_i, counts.tolist()),
        flush=True,
    )
    zbuf = np.empty(step, dtype=np.uint64)
    tbuf = np.empty(step, dtype=np.uint64)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    s30, s27, s31 = np.uint64(30), np.uint64(27), np.uint64(31)
    ufolds = np.uint64(folds_i)
    with np.errstate(over="ignore"):
        for i0 in range(0, n, step):
            k = min(step, n - i0)
            z = zbuf[:k]
            t = tbuf[:k]
            np.copyto(z, arr[i0:i0 + k], casting="unsafe")
            z += c1
            np.right_shift(z, s30, out=t)
            z ^= t
            z *= c2
            np.right_shift(z, s27, out=t)
            z ^= t
            z *= c3
            np.right_shift(z, s31, out=t)
            z ^= t
            z %= ufolds
            rem[i0:i0 + k] = z
    return rem


def fold_keys_for(fold_keys, folds):
    """The keys the folds are taken from: the engine's keys while `key % folds` gives every
    fold at least half its share of the rows, otherwise their mix (`mix_fold_keys`).

    A library whose keys share a factor with `folds` left folds empty under the plain
    modulo: every base_peptide_id of an imported HYE library was even, so two folds put
    every row in fold 0 and four used only two. The mix keeps a key's rows (a target and
    its paired decoy) together, and the plain modulo leaves every other library's folds,
    and so its scores, as they were. The engine's classifiers apply the same rule
    (`rescoring::fold_assignment`). Decided once over all rows, since the streaming backend
    folds chunk by chunk."""
    if fold_keys is None or folds < 2 or len(fold_keys) == 0:
        return fold_keys
    counts = np.bincount((fold_keys % folds).astype(np.int64), minlength=folds)
    if int(counts.min()) * 2 * folds >= len(fold_keys):
        return fold_keys
    print(
        "nn_rescore_worker: the fold keys modulo %d leave a fold under half its share "
        "(%s); folding on a mix of the keys instead" % (folds, counts.tolist()),
        flush=True,
    )
    return mix_fold_keys(fold_keys)


def folds_for(peptides, fold_keys, folds, off=0):
    """Fold index per row, preferring the engine's explicit keys.

    `fold_keys` is `base_peptide_id` per PIN row, which a target and its paired decoy
    share on every library path, so keying on it puts them in the same fold. That is
    what `percolator_lite` does and what docs/11 claims this worker does; the hashed
    fallback did not. `off` is the flat row offset, which is what makes one helper
    serve the chunked streaming backend as well as the two whole-table ones.
    """
    if fold_keys is not None:
        want = len(peptides)
        got = fold_keys[off:off + want]
        # Numpy slicing past the end returns a SHORT array rather than raising, and a
        # short `fold` puts the tail rows in no fold at all: `np.where(fold == f)` cannot
        # index them, they are never scored, and they keep the zero initialiser, which the
        # final rank-normalisation turns into a plausible tied mid-rank score. The Rust
        # caller's completeness contract is satisfied by that, so `rescore.strict` does not
        # catch it either (docs/31 F5).
        if len(got) != want:
            raise SystemExit(
                "MUMDIA_NN_FOLD_KEYS has %d rows but the PIN needs at least %d "
                "(rows %d..%d); the companion table does not belong to this PIN, and "
                "folding on a truncated one would leave the tail unscored."
                % (len(fold_keys), off + want, off, off + want))
        return (got % folds).astype(np.int16)
    return np.array([peptide_fold(x, folds) for x in peptides], np.int16)


# Beyond this many torch threads the rescorer's MLP does not get faster on any CPU measured
# (EPYC 7H12: 16 = 32 threads, 64 slower; EPYC 9354: 8 = 32), so more only costs the rest of
# the machine. It is a ceiling on what the engine's --threads asks for, not a target.
_THREAD_CAP = 16


def performance_cores():
    """Performance-core count on a hybrid CPU, or None when the CPU is uniform or unknown.

    Windows only: `GetLogicalProcessorInformationEx(RelationProcessorCore)` reports an
    EfficiencyClass per physical core, and the highest class is the performance tier. On
    an i9-13900KS that is 8 (with 16 efficiency cores). Every OpenMP-parallel op waits for
    its slowest thread, so a thread pinned to an efficiency core, or sharing a performance
    core's second hyperthread, sets the pace for all of them: measured on that CPU, one
    rescore of a 522k-row pool took 152 s at 4 threads and 200 s at 30, and the same ratio
    grew with pool size (docs/28). Linux desktops with hybrid CPUs are not detected here;
    MUMDIA_NN_THREAD_CAP sets the ceiling explicitly there.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import struct
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        relation_processor_core = 0
        size = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformationEx(relation_processor_core, None, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        if not k32.GetLogicalProcessorInformationEx(
            relation_processor_core, buf, ctypes.byref(size)
        ):
            return None
        raw = buf.raw
        classes = []
        off = 0
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (u32), Size (u32), then a
        # PROCESSOR_RELATIONSHIP whose second byte is EfficiencyClass. One record per core.
        while off + 10 <= size.value:
            relationship, record_size = struct.unpack_from("<II", raw, off)
            if record_size < 10:
                return None
            if relationship == relation_processor_core:
                classes.append(raw[off + 9])
            off += record_size
        if len(set(classes)) < 2:
            return None
        top = max(classes)
        return sum(1 for c in classes if c == top)
    except Exception:  # noqa: BLE001 - detection is best effort; None keeps the flat cap
        return None


def torch_thread_cap():
    """`(cap, why)` for the torch CPU thread count; 0 means uncapped."""
    raw = os.environ.get("MUMDIA_NN_THREAD_CAP", "auto").strip().lower()
    if raw not in ("", "auto"):
        try:
            return max(0, int(float(raw))), "MUMDIA_NN_THREAD_CAP"
        except (ValueError, OverflowError):
            print("WARNING: MUMDIA_NN_THREAD_CAP=%r is not a number, 0 or auto; "
                  "using auto" % raw, flush=True)
    p_cores = performance_cores()
    if p_cores:
        return p_cores, f"{p_cores} performance cores on a hybrid CPU"
    return _THREAD_CAP, "flat beyond this on every CPU measured"


def physical_cores():
    """Physical cores this process may run on, or None when they cannot be read.

    `_torch_threads.physical_cores`, the count the DeepLC and IM2Deep workers cap their torch
    pools at: on Linux the distinct cores behind the CPUs in `sched_getaffinity(0)`, from
    sysfs, so a container or a `taskset` mask is respected and two hyperthreads of one core
    count once; on Windows the `RelationProcessorCore` records of
    `GetLogicalProcessorInformationEx`. Kept as a name of this module so the process sizing
    below can be tested with a stand-in.
    """
    return _torch_threads.physical_cores()[0]


# What one child process holds beside its gathered training rows and per-row arrays: the
# torch runtime and its allocator, OpenMP/MKL buffers, and a scoring batch. A round figure,
# not a measurement of any one pool; it only keeps the memory bound from admitting a child
# on nothing.
_CHILD_BASE_BYTES = 1 << 30

# Per-row index, label, score, mask and permutation arrays held by each child process
# (`y` f32, `fold` i16, `tr_idx`/`te_idx` i64, `ytr`/`score_tr` f32, boolean selection
# masks, `sel`/`pos_i`/`neg_i` i64, epoch `order`/`perm_t` i64): ~48 B per total row.
_CHILD_PER_ROW_BYTES = 48

# Maximum bytes one init-feature scan block may materialise at a time (512 MiB). The
# default 300,000 x 387 float32 sample is ~443 MiB and gathers in one shot; when the
# escalation ladder widens the sample to millions of rows, `scan_init_features` slices
# contiguous column blocks so peak RAM stays <= 512 MiB (or one column if a single column
# exceeds it).
_INIT_SCAN_CAP_BYTES = 512 << 20


def auto_parallel_processes(n_tasks, threads, n_rows, n_cols, folds, pregather_gb, device):
    """`(processes, why)` for `MUMDIA_NN_PARALLEL=auto`.

    One process on a GPU (every child would open its own context on the device).
    Otherwise as many as the tasks, and as fit the cores at `threads` torch threads each:
    the performance cores on a hybrid CPU, where a thread on an efficiency core sets the
    pace of every OpenMP-parallel op (`torch_thread_cap`), else the physical cores, else
    the logical CPUs. Then bounded by memory: the matrix is shared through the page cache,
    and each child holds its own working matrix block (the larger of its pre-gathered
    training tensor, capped at `pregather_gb`, and its column-blocked init-scan block,
    capped at `_INIT_SCAN_CAP_BYTES`), its per-row arrays (`_CHILD_PER_ROW_BYTES` per row)
    and `_CHILD_BASE_BYTES`, so no more children start than the available memory holds
    beside the matrix. Never fewer than one: when one process is chosen, the keyed tasks
    run in-process with the same scores.
    """
    if device == "cuda":
        return 1, "one process on a GPU"
    p_cores = performance_cores()
    cores = p_cores or physical_cores()
    what = ("%d performance cores" % cores if p_cores
            else "%d physical cores" % cores if cores else None)
    if not cores:
        cores = os.cpu_count() or 1
        what = "%d logical CPUs" % cores
    k = max(1, min(int(n_tasks), cores // max(1, int(threads))))
    why = "%s / %d torch threads per process, %d task(s)" % (what, threads, n_tasks)
    avail = available_ram_bytes()
    if avail and k > 1:
        matrix = int(n_rows) * int(n_cols) * 4
        train_rows = int(n_rows) * max(1, int(folds) - 1) // max(1, int(folds))
        train_bytes = train_rows * int(n_cols) * 4
        pg = float(pregather_gb)
        if not np.isfinite(pg):
            pregather_cap = train_bytes if pg > 0 else 0
        else:
            pregather_cap = max(0, int(pg * 1024 ** 3))
        # Working matrix peak per child: `Xt` (up to `min(train_bytes, pregather_cap)`)
        # and the column-blocked init-scan sample (`min(train_bytes, _INIT_SCAN_CAP_BYTES)`)
        # are disjoint in time because the init sample is freed before training starts.
        work_bytes = max(
            min(train_bytes, pregather_cap),
            min(train_bytes, _INIT_SCAN_CAP_BYTES),
        )
        per_child = _CHILD_BASE_BYTES + int(n_rows) * _CHILD_PER_ROW_BYTES + work_bytes
        fit = max(1, int(max(0, avail - matrix) // per_child))
        if fit < k:
            k = fit
            why += ", bounded by the %.1f GiB available beside the %.1f GiB matrix" % (
                avail / 1024 ** 3, matrix / 1024 ** 3)
    return k, why


def resolve_parallel_threads(default_threads):
    """Resolve `MUMDIA_NN_PARALLEL_THREADS`: unset, empty or `auto` -> `default_threads`.

    Honours the documented `auto` default (fixing `int(float('auto'))` crashing with
    ValueError) and rejects non-numeric or non-finite values cleanly.
    """
    raw = os.environ.get("MUMDIA_NN_PARALLEL_THREADS", "auto").strip()
    if raw.lower() in ("", "auto"):
        return max(1, int(default_threads))
    try:
        val = float(raw)
        if not np.isfinite(val):
            raise ValueError
        return max(1, int(val))
    except (ValueError, OverflowError):
        raise ValueError(
            "MUMDIA_NN_PARALLEL_THREADS must be auto or a positive thread count (got %r)"
            % raw
        ) from None


def resolve_parallel_plan(parallel, n_tasks, default_threads, n_rows, n_cols, folds,
                          pregather_gb, device):
    """Resolve `(workers, threads, sizing)` for `MUMDIA_NN_PARALLEL`.

    - `parallel == 0`: `(0, 0, None)` (legacy serial loop, one numpy stream per seed).
    - `parallel < 0` (`auto`): size `workers` with `auto_parallel_processes`.
    - `parallel > 0`: `workers = max(1, min(parallel, n_tasks))`.

    Resolved before allocating the feature matrix so `workers == 1` skips `.feat.mm`
    (on the in-memory backend), skips `.par.*.npy`, and trains in-process with
    `keyed_shuffle=True` and `threads` torch threads, producing byte-identical scores.
    """
    if int(parallel) == 0:
        return 0, 0, None
    threads = resolve_parallel_threads(default_threads)
    if int(parallel) < 0:
        workers, why = auto_parallel_processes(
            n_tasks, threads, n_rows, n_cols, folds, pregather_gb, device)
        sizing = "MUMDIA_NN_PARALLEL=auto: %s" % why
    else:
        workers = max(1, min(int(parallel), int(n_tasks)))
        sizing = "MUMDIA_NN_PARALLEL=%d" % int(parallel)
    return workers, threads, sizing


def constant_columns(pin_path, cols):
    """Feature columns whose parquet footer statistics show a single value in every row group.

    No data is read: the writer records min/max per column chunk, and a column with
    min == max across all groups is constant over the pool. Columns without statistics are
    kept, so a file from a writer that omits them behaves as before.
    """
    pf = pq.ParquetFile(pin_path)
    md = pf.metadata
    position = {name: j for j, name in enumerate(pf.schema_arrow.names)}
    out = []
    for c in cols:
        j = position.get(c)
        if j is None:
            continue
        lo = hi = None
        complete = True
        for rg in range(md.num_row_groups):
            st = md.row_group(rg).column(j).statistics
            if st is None or not st.has_min_max:
                complete = False
                break
            lo = st.min if lo is None else min(lo, st.min)
            hi = st.max if hi is None else max(hi, st.max)
        if complete and lo is not None and lo == hi:
            out.append(c)
    return out


def _optimizer_tensors(opt):
    """Adam's moment tensors: they decay geometrically for a zero-gradient parameter too."""
    if opt is None:
        return []
    out = []
    for state in opt.state.values():
        for v in state.values():
            if hasattr(v, "is_floating_point") and v.is_floating_point() and v.dim() > 0:
                out.append(v)
    return out


def _clamp_tiny(model, threshold, opt=None):
    """Set every parameter, floating buffer and optimizer moment with |value| < threshold to 0.

    Adam with L2 decay shrinks a parameter that receives no data gradient by a roughly
    constant factor per step (the L2 term is normalised by a second moment that decays much
    more slowly), so dead units' weights, their BatchNorm scale and shift and the running
    variances head for the subnormal range within a few thousand steps. Adam's own moment
    tensors follow: for a zero-gradient parameter the first moment decays as 0.9^k and the
    second as 0.999^k, and every optimizer step then touches them elementwise. Below 1e-20 a value
    adds nothing to any float32 sum that matters here, a weight of exactly 0 stays 0 under
    Adam, and 0 times anything is 0, so after this no subnormal can arise in a weight, a
    buffer or an activation. Once per epoch over ~60k values: free.
    """
    if threshold <= 0:
        return
    import torch  # imported here: the module imports torch inside main(), after the device check

    with torch.no_grad():
        for t in list(model.parameters()) + list(model.buffers()) + _optimizer_tensors(opt):
            if t.is_floating_point():
                t.masked_fill_(t.abs() < threshold, 0.0)


def _denormal_census(model, xb, opt=None):
    """Subnormal float32 cells in the model's parameters, buffers and one chunk's activations.

    Diagnostic for the flush-to-zero switch above: subnormals in any of the three are what
    make every Linear on an Intel core pay the microcode assist.
    """
    import torch  # imported here: the module imports torch inside main(), after the device check

    tiny = 1.1754944e-38

    def count(t):
        a = t.detach().abs().float()
        return int(((a > 0) & (a < tiny)).sum())

    params = sum(count(p) for p in model.parameters())
    bufs = sum(count(b) for b in model.buffers())
    acts = 0
    with torch.no_grad():
        h = xb
        for layer in model.net:
            h = layer(h)
            acts += count(h)
    moments = sum(count(t) for t in _optimizer_tensors(opt))
    return params, bufs, acts, moments


def _accumulate_moments(blk, s1, s2, rows=32768):
    """Add a float32 block's per-column sum and sum of squares to `s1`/`s2`, in float64.

    In sub-blocks: `(blk.astype(np.float64) ** 2)` on a 250k-row chunk is two 0.77 GB
    temporaries per chunk, and that transient -- not the matrix -- set the worker's
    high-water mark during the load.
    """
    for a in range(0, len(blk), rows):
        sub = blk[a:a + rows].astype(np.float64)
        s1 += sub.sum(axis=0)
        np.square(sub, out=sub)
        s2 += sub.sum(axis=0)


# Rows per moment sub-block. The per-column float64 sums are accumulated one sub-block at a
# time, in this partition, so any loader that reproduces the partition reproduces the sums.
_MOMENT_ROWS = 32768

# Columns per float64 moment tile (L3-resident: 32,768 x 16 x 8 B = 4.0 MiB/thread).
_MOMENT_TILE = 16

# Target L2 row-strip tile size for fill and standardisation loops (256 KiB).
_L2_TILE_BYTES = 256 << 10


def moment_blocks(rows, chunk, sub=_MOMENT_ROWS):
    """(start, stop) rows of one row group's moment sub-blocks, in accumulation order.

    The partition of the original loop: the row group is sliced into `chunk`-row pieces from
    its first row, and each piece into `sub`-row sub-blocks from the piece's first row. The
    float64 sums depend on this partition (addition is not associative), so it is kept.
    """
    out = []
    for c0 in range(0, rows, chunk):
        k = min(chunk, rows - c0)
        for a in range(0, k, sub):
            out.append((c0 + a, c0 + min(a + sub, k)))
    return out


def moments_to_mean_std(s1, s2, n):
    """Mean and standard deviation (float32) from float64 column sums, as every backend does."""
    mean = (s1 / n).astype(np.float32)
    std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-12)).astype(np.float32)
    std[std == 0] = 1.0
    return mean, std


def _column_to_numpy(col):
    """A decoded column as numpy, nulls as NaN (older pyarrow lacks the keyword)."""
    try:
        return (col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col).to_numpy(zero_copy_only=False)
    except TypeError:
        return col.to_numpy()


def _open_parquet(path, pre_buffer):
    """`pq.ParquetFile`, with `pre_buffer` (coalesced column-chunk reads) when available."""
    if pre_buffer:
        try:
            return pq.ParquetFile(path, pre_buffer=True)
        except TypeError:  # pragma: no cover - pyarrow without the keyword
            pass
    return pq.ParquetFile(path)


_TLS = threading.local()


def _fill_block(arrays, dst, r0, r1):
    """Write rows `r0:r1` of one decoded row group into `dst` and return their moments.

    `dst` is the matrix's view of exactly those rows. Each column is narrowed to float32
    first (the cast the original `blk[:, j] = column` assignment made), then its non-finite
    cells are set to 0.0 on that narrowed column, which is what `np.nan_to_num` did to the
    block: a finite float64 beyond float32 range becomes inf in the cast and 0.0 here, as
    before. Rows are written in L2-resident strips across all columns so `dst` stays hot,
    then `_block_moments` computes the exact full-block float64 column sums.
    """
    k, nf = dst.shape
    strip = max(1, min(k, _L2_TILE_BYTES // max(1, nf * 4)))
    for s0 in range(0, k, strip):
        s1 = min(k, s0 + strip)
        dv = dst[s0:s1]
        a0, a1 = r0 + s0, r0 + s1
        for j, a in enumerate(arrays):
            src = a[a0:a1]
            if src.dtype != np.float32:
                src = src.astype(np.float32)
            finite = np.isfinite(src)
            if not finite.all():
                src = np.where(finite, src, np.float32(0.0))
            dv[:, j] = src
    return _block_moments(dst)


def _block_moments(dst):
    """The float64 column sums and sums of squares of one filled moment sub-block.

    The rows cast to a C-contiguous float64 buffer in `_MOMENT_TILE`-column tiles
    (L3-resident, byte-identical per-column `axis=0` sums), summed, squared in place and
    summed again, in a per-thread buffer reused across calls: the arithmetic of the
    original loop's sub-block, shared by the parquet and the raw load.
    """
    k, nf = dst.shape
    if k == 0 or nf == 0:
        return np.zeros(nf, np.float64), np.zeros(nf, np.float64)
    tw = min(_MOMENT_TILE, nf)
    buf = getattr(_TLS, "moments", None)
    if buf is None or buf.shape[1] != tw or buf.shape[0] < k:
        buf = _TLS.moments = np.empty((max(k, _MOMENT_ROWS), tw), np.float64)
    sub = buf[:k]
    p1 = np.empty(nf, np.float64)
    p2 = np.empty(nf, np.float64)
    for j0 in range(0, nf, tw):
        j1 = min(nf, j0 + tw)
        w = j1 - j0
        if w == 1 and tw >= 2:
            sv = sub[:, :2]
            np.copyto(sv[:, :1], dst[:, j0:j1])
            sv[:, 1] = 0.0
            p1[j0] = sv.sum(axis=0)[0]
            np.square(sv, out=sv)
            p2[j0] = sv.sum(axis=0)[0]
        else:
            sv = sub if w == tw else sub[:, :w]
            np.copyto(sv, dst[:, j0:j1])
            p1[j0:j1] = sv.sum(axis=0)
            np.square(sv, out=sv)
            p2[j0:j1] = sv.sum(axis=0)
    return p1, p2


def fill_parquet_matrix(pin_path, feat_cols, n, chunk, out, threads=1, read_ahead=True,
                        pre_buffer=True, initializer=None):
    """Decode the handoff's feature columns into `out` (n x nf float32); return (s1, s2).

    Byte-for-byte the matrix and the float64 column sums of the original loop
    (`_fill_parquet_matrix_legacy`), produced faster:
      - `read_ahead`: one reader thread, with its own ParquetFile, decodes row group r+1
        while row group r is filled, so at most two decoded groups are held;
      - `pre_buffer`: that ParquetFile coalesces column-chunk reads;
      - `threads`: the moment sub-blocks of a group (see `moment_blocks`) are filled into
        disjoint row ranges of `out` in parallel, straight from the decoded columns, with no
        intermediate block, and their partial sums are added in sub-block order.
    `initializer` runs once per pool thread (the worker's flush-to-zero setting).
    """
    from concurrent.futures import ThreadPoolExecutor

    nf = len(feat_cols)
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    nrg = pq.read_metadata(pin_path).num_row_groups
    state = {}

    def read(rg):
        t0 = time.time()
        pf = state.get("pf")
        if pf is None:
            pf = state["pf"] = _open_parquet(pin_path, pre_buffer)
        tbl = pf.read_row_group(rg, columns=feat_cols)
        rows = tbl.num_rows
        arrays = [_column_to_numpy(tbl.column(j)) for j in range(tbl.num_columns)]
        del tbl
        return rows, arrays, time.time() - t0

    reader = ThreadPoolExecutor(max_workers=1, initializer=initializer) if read_ahead else None
    pool = (ThreadPoolExecutor(max_workers=int(threads), initializer=initializer)
            if threads > 1 else None)
    off = 0
    try:
        pending = reader.submit(read, 0) if (reader is not None and nrg) else None
        for rg in range(nrg):
            tw = time.time()
            if reader is not None:
                rows, arrays, busy = pending.result()
                _detail("load: read wait", time.time() - tw)
                pending = reader.submit(read, rg + 1) if rg + 1 < nrg else None
            else:
                rows, arrays, busy = read(rg)
            _detail("load: read", busy)
            tf = time.time()
            if off + rows > n:
                raise RuntimeError(
                    f"parquet row mismatch: metadata {n}, features at least {off + rows}")
            blocks = moment_blocks(rows, chunk)
            if pool is not None:
                futs = [pool.submit(_fill_block, arrays, out[off + a:off + b], a, b)
                        for a, b in blocks]
                parts = [fu.result() for fu in futs]
            else:
                parts = [_fill_block(arrays, out[off + a:off + b], a, b) for a, b in blocks]
            for p1, p2 in parts:
                s1 += p1
                s2 += p2
            off += rows
            del arrays, parts
            _detail("load: fill + moments", time.time() - tf)
    finally:
        if reader is not None:
            reader.shutdown(wait=True)
        if pool is not None:
            pool.shutdown(wait=True)
        state.clear()
        # With one thread `_fill_block` ran here and cached its moment buffer (32,768 x
        # features float64, 0.1 GB at 387) on the main thread, which lives for the whole
        # run. Pool threads release theirs when they exit.
        vars(_TLS).pop("moments", None)
    if off != n:
        raise RuntimeError(f"parquet row mismatch: metadata {n}, features {off}")
    return s1, s2


def _fill_parquet_matrix_legacy(pin_path, feat_cols, n, chunk, out):
    """The original serial load loop (MUMDIA_NN_LOAD_THREADS=0); returns (s1, s2)."""
    nf = len(feat_cols)
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    _pf = pq.ParquetFile(pin_path)
    off = 0
    _tbl = _b = None
    # One row group at a time. `iter_batches` reads ahead and decodes groups in
    # parallel, and its buffered batches grew into a second copy of the matrix:
    # measured, the worker climbed to 11.2 GB while filling a 4.85 GB `Xs`, then
    # fell to 6.3 GB the moment the loop ended. Reading a group, slicing it into
    # CHUNK-row blocks and dropping it bounds the transient to one group, which the
    # engine writes at 131,072 rows (200 MB at 387 features); a file with parquet's
    # default 1,048,576-row groups still loads, at 1.6 GB per group.
    for _rg in range(_pf.num_row_groups):
        _tr = time.time()
        _tbl = _pf.read_row_group(_rg, columns=feat_cols)
        _tf = time.time()
        _detail("load: read", _tf - _tr)
        for _s0 in range(0, _tbl.num_rows, chunk):
            _b = _tbl.slice(_s0, chunk)
            k = _b.num_rows
            blk = np.empty((k, nf), np.float32)
            for j in range(nf):
                blk[:, j] = _b.column(j).combine_chunks().to_numpy(zero_copy_only=False)
            np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            out[off:off + k] = blk
            _accumulate_moments(blk, s1, s2)
            off += k
            del blk
        del _tbl, _b
        _tbl = _b = None
        _detail("load: fill + moments", time.time() - _tf)
    del _pf, _tbl, _b
    if off != n:
        raise RuntimeError(f"parquet row mismatch: metadata {n}, features {off}")
    return s1, s2


RAW_HANDOFF_FORMAT = "mumdia-raw-f32"
RAW_HANDOFF_VERSION = 2
RAW_HANDOFF_VERSIONS = (1, 2)


def is_raw_handoff(path):
    """Whether `path` is a raw handoff's description (`<name>.raw.json`)."""
    return str(path).lower().endswith(".raw.json")


try:
    _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else 4096
    if _PAGE_SIZE <= 0:
        _PAGE_SIZE = 4096
except (ValueError, OSError):
    _PAGE_SIZE = 4096


def _fadvise_dontneed(fd, offset, length):
    """Advise Linux to evict completed clean file pages from the page cache (best effort)."""
    if (length <= 0 or not hasattr(os, "posix_fadvise")
            or not hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        os.posix_fadvise(fd, int(offset), int(length), os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _fadvise_sequential(fd, offset, length):
    """Advise Linux of sequential read access on `[offset, offset + length)` (best effort)."""
    if (length <= 0 or not hasattr(os, "posix_fadvise")
            or not hasattr(os, "POSIX_FADV_SEQUENTIAL")):
        return
    try:
        os.posix_fadvise(fd, int(offset), int(length), os.POSIX_FADV_SEQUENTIAL)
    except OSError:
        pass


def read_raw_npy_header(path):
    """Parse a `.npy` v1.0/v2.0 header without mapping the file.

    Returns `(shape, dtype, fortran_order, data_offset, file_size)`.
    """
    with open(path, "rb") as fh:
        major, minor = np.lib.format.read_magic(fh)
        if (major, minor) == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fh)
        elif (major, minor) == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            raise ValueError(
                "%s: unsupported .npy format version %d.%d (expected 1.0 or 2.0)"
                % (path, major, minor)
            )
        data_offset = fh.tell()
        file_size = os.fstat(fh.fileno()).st_size
    return shape, np.dtype(dtype), bool(fortran_order), int(data_offset), int(file_size)


def read_raw_handoff(path, map_matrix=True):
    """Read and check a raw handoff's description; optionally memory-map the matrix.

    Keys: `rows`, `features` (names, in matrix column order), `features_file` and
    `metadata_file` (resolved against the description's directory), `row_group_rows` (the
    equivalent parquet handoff's row-group size, which the float64 moments are partitioned
    by), `min`/`max` (per feature), `data_offset` (byte offset of the matrix payload inside
    the `.npy` file), and `matrix` (read-only memmap when `map_matrix=True`, rows x
    features, little-endian float32). Accepts both v1 (7-column PIN-equivalent metadata) and
    v2 (2-column `[Label: Int8, fold_key: UInt32]` metadata plus optional
    `dropped_constant_cols`). A description of another format or version is refused rather
    than read: it would be read wrong, not merely slower. `in_place` (optional, absent =
    false) is the engine saying that nothing reads the matrix file after this worker, so
    the worker may overwrite it (`open_raw_in_place`).
    """
    import json

    with open(path, encoding="utf-8") as fh:
        info = json.load(fh)
    if info.get("format") != RAW_HANDOFF_FORMAT:
        raise ValueError("%s is not a raw rescore handoff (format %r, expected %r)"
                         % (path, info.get("format"), RAW_HANDOFF_FORMAT))
    if info.get("version") not in RAW_HANDOFF_VERSIONS:
        raise ValueError("%s is raw handoff version %r; this worker reads versions %s"
                         % (path, info.get("version"), RAW_HANDOFF_VERSIONS))
    base = os.path.dirname(os.path.abspath(path))
    for key in ("features_file", "metadata_file"):
        info[key] = os.path.join(base, info[key])
    rows = int(info["rows"])
    feats = list(info["features"])
    shape, dtype, fortran_order, data_offset, file_size = read_raw_npy_header(
        info["features_file"]
    )
    want_bytes = rows * len(feats) * 4
    if (len(shape) != 2 or tuple(shape) != (rows, len(feats)) or dtype != np.dtype("<f4")
            or fortran_order or file_size < data_offset + want_bytes):
        raise ValueError(
            "%s: expected a C-order little-endian float32 matrix of %d x %d, found %s %s"
            % (info["features_file"], rows, len(feats), dtype.str, shape))
    meta_rows = int(pq.read_metadata(info["metadata_file"]).num_rows)
    if meta_rows != rows:
        raise RuntimeError("raw handoff row mismatch: %d metadata rows, %d feature rows"
                           % (meta_rows, rows))
    if int(info["version"]) == 2:
        meta_names = pq.read_schema(info["metadata_file"]).names
        if "Label" not in meta_names or "fold_key" not in meta_names:
            raise ValueError(
                "%s: raw handoff v2 metadata must contain 'Label' and 'fold_key', found %s"
                % (info["metadata_file"], meta_names))
    if int(info["row_group_rows"]) < 1:
        raise ValueError("%s: row_group_rows must be positive" % path)
    info["data_offset"] = data_offset
    if map_matrix:
        info["matrix"] = np.load(info["features_file"], mmap_mode="r")
    return info


def raw_constant_columns(info, cols):
    """`constant_columns` for a raw handoff, from the per-feature min/max the engine
    recorded while it wrote the matrix (min == max over every row). The engine refuses a
    non-finite feature before it writes one, so the range is over finite values, as a
    parquet footer's is.

    Each bound is taken through float32, as pyarrow hands a float32 footer statistic to
    Python. That conversion is where the worker's flush-to-zero setting acts: a column of
    zeros and float32 subnormals reads from the footer as min == max == 0 once denormals
    are treated as zero, and is dropped there, so it has to be dropped here as well."""
    lo, hi = info.get("min"), info.get("max")
    if lo is None or hi is None:
        return []
    position = {name: j for j, name in enumerate(info["features"])}
    out = []
    for c in cols:
        j = position.get(c)
        if j is None or lo[j] is None or hi[j] is None:
            continue
        if float(np.float32(lo[j])) == float(np.float32(hi[j])):
            out.append(c)
    return out


def _fill_raw_block(src, col_idx, dst):
    """Copy rows of the raw matrix (the selected columns) into `dst`; return their moments.

    `_fill_block` for the raw handoff: the values are already float32, a non-finite cell
    becomes 0.0 as it does there, and the moments are `_block_moments` of the same rows.
    """
    if col_idx is None:
        np.copyto(dst, src)
    else:
        np.take(src, col_idx, axis=1, out=dst, mode="clip")
    return _zero_nonfinite_moments(dst)


def _zero_nonfinite_moments(dst):
    """Set the non-finite cells of a filled block to 0.0; return its moments."""
    p1, p2 = _block_moments(dst)
    if np.isfinite(p2).all():
        return p1, p2
    finite = np.isfinite(dst)
    np.copyto(dst, np.float32(0.0), where=~finite)
    return _block_moments(dst)


def open_raw_in_place(info, nf):
    """Map a raw handoff's matrix file for writing: `(source, out)`.

    `source` is the whole matrix, rows x every feature; `out` maps the same bytes as rows
    x `nf`, the selected features packed row-major from the same offset, and is `source`
    itself when every feature is selected. `fill_raw_in_place` moves the rows from one
    layout to the other, so the file becomes the standardised training matrix instead of
    being copied into a second file of the same size. Only for a description that says
    `in_place`: the file is not the engine's matrix afterwards.
    """
    source = np.load(info["features_file"], mmap_mode="r+")
    if nf == source.shape[1]:
        return source, source
    out = np.memmap(info["features_file"], dtype=np.float32, mode="r+",
                    offset=source.offset, shape=(source.shape[0], nf))
    return source, out


def truncate_raw_in_place(path, data_offset, n, nf):
    """Drop trailing unused bytes of an in-place raw matrix after closing all mappings."""
    import gc

    gc.collect()
    target = int(data_offset) + int(n) * int(nf) * 4
    try:
        fd = os.open(path, os.O_RDWR)
        try:
            cur = os.fstat(fd).st_size
            if cur > target:
                os.ftruncate(fd, target)
                print(
                    f"nn_rescore_worker: truncated in-place matrix {path} "
                    f"({cur / 1024 ** 3:.2f} -> {target / 1024 ** 3:.2f} GiB)",
                    flush=True,
                )
        finally:
            os.close(fd)
    except OSError as exc:
        print(f"nn_rescore_worker: could not truncate {path}: {exc}", flush=True)


def fill_raw_in_place(matrix, col_idx, n, chunk, out, group_rows, threads=1,
                      initializer=None, path=None, data_offset=0, stream=False):
    """`fill_raw_matrix` when `out` maps the file `matrix` maps (`open_raw_in_place`).

    The same values and the same float64 sums, group by group. With every feature
    selected the rows are already in place and only their moments are taken. Otherwise a
    group's rows are gathered into a buffer (in parallel over its moment sub-blocks) and
    written back once the whole group has been read: packed row `i` ends at byte
    `(i + 1) * nf * 4`, at or before the start of source row `i + 1`, so a group's packed
    rows never reach a group that is still to be read, and no later group's write reaches
    back into this one.
    """
    from concurrent.futures import ThreadPoolExecutor

    all_nf = int(matrix.shape[1])
    nf = int(out.shape[1])
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    _madvise_memmap(matrix, "sequential")
    buf = None if col_idx is None else np.empty((min(group_rows, n), nf), np.float32)
    pool = (ThreadPoolExecutor(max_workers=int(threads), initializer=initializer)
            if threads > 1 else None)
    adv_fd = None
    if (stream and path is not None and col_idx is not None
            and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        try:
            adv_fd = os.open(path, os.O_RDONLY)
        except OSError:
            adv_fd = None
    base_off = int(data_offset)

    def block(g0, a, b):
        if buf is None:
            return _zero_nonfinite_moments(out[g0 + a:g0 + b])
        return _fill_raw_block(matrix[g0 + a:g0 + b], col_idx, buf[a:b])

    try:
        for g0 in range(0, n, group_rows):
            tf = time.time()
            rows = min(group_rows, n - g0)
            spans = moment_blocks(rows, chunk)
            if pool is not None:
                futs = [pool.submit(block, g0, a, b) for a, b in spans]
                parts = [fu.result() for fu in futs]
            else:
                parts = [block(g0, a, b) for a, b in spans]
            if buf is not None:
                out[g0:g0 + rows] = buf[:rows]
            if adv_fd is not None:
                src_start = base_off + g0 * all_nf * 4
                src_end = base_off + (g0 + rows) * all_nf * 4
                dst_end = base_off + (g0 + rows) * nf * 4
                dead_start = max(src_start, dst_end)
                d_lo = ((dead_start + _PAGE_SIZE - 1) // _PAGE_SIZE) * _PAGE_SIZE
                d_hi = (src_end // _PAGE_SIZE) * _PAGE_SIZE
                if d_hi > d_lo:
                    _fadvise_dontneed(adv_fd, d_lo, d_hi - d_lo)
            for p1, p2 in parts:
                s1 += p1
                s2 += p2
            _detail("load: fill + moments", time.time() - tf)
    finally:
        if adv_fd is not None:
            try:
                os.close(adv_fd)
            except OSError:
                pass
        if pool is not None:
            pool.shutdown(wait=True)
        vars(_TLS).pop("moments", None)
    return s1, s2


def release_rows(matrix, r0, r1):
    """Drop rows `[r0, r1)` of a read-only memory-mapped matrix from this process's
    resident set (`MADV_DONTNEED`), once they have been copied out.

    A mapped page that has been read stays in the process's RSS until it is unmapped, so
    copying the 48 GB raw handoff of the six-run HYE diaPASEF pool into a 48 GB matrix
    held both, and the rescore's resident peak was 95 GB against 51 GB once the copy was
    done. The pages stay in the page cache, so a later read only faults them back in, with
    the same bytes: dropping a page that holds rows still to be copied costs a refault,
    never a value. A no-op where the platform has no `madvise` (Windows) or the array is
    not memory-mapped.
    """
    import mmap

    mm = getattr(matrix, "_mmap", None)
    flag = getattr(mmap, "MADV_DONTNEED", None)
    if mm is None or flag is None or not hasattr(mm, "madvise") or r1 <= r0:
        return
    try:
        base = np.frombuffer(mm, dtype=np.uint8).ctypes.data
        row = matrix.strides[0]
        a = matrix.ctypes.data - base + r0 * row
        b = matrix.ctypes.data - base + r1 * row
        a -= a % mmap.PAGESIZE
        if b > a:
            mm.madvise(flag, a, b - a)
    except (OSError, ValueError, BufferError):
        pass


def _madvise_memmap(matrix, advice):
    """Advise the OS kernel about upcoming access order on a memory-mapped matrix.

    `advice` is `"sequential"` or `"random"`. Safe no-op on Windows, macOS, plain
    `ndarray`s, or platforms without `madvise` flags.
    """
    import mmap

    mm = getattr(matrix, "_mmap", None)
    if mm is None or not hasattr(mm, "madvise"):
        return
    flag_name = "MADV_SEQUENTIAL" if advice == "sequential" else "MADV_RANDOM"
    flag = getattr(mmap, flag_name, None)
    if flag is None:
        return
    try:
        mm.madvise(flag)
    except (OSError, ValueError, BufferError):
        pass


def fill_raw_matrix(matrix, col_idx, n, chunk, out, group_rows, threads=1, initializer=None):
    """Fill `out` (n x nf float32) from a raw handoff's matrix; return (s1, s2).

    The matrix and the float64 column sums `fill_parquet_matrix` produces from the parquet
    handoff of the same rows: the rows are cut into `group_rows`-row groups, as that file's
    row groups are, each group into its `moment_blocks`, and the sub-blocks' partial sums
    are added in order. `col_idx` is the selected columns' positions in the matrix, or
    None for all of them in order. `threads` fill disjoint sub-blocks of a group at once.
    Each group's rows of a memory-mapped `matrix` leave the resident set once copied
    (`release_rows`).
    """
    from concurrent.futures import ThreadPoolExecutor

    nf = out.shape[1]
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    _madvise_memmap(matrix, "sequential")
    pool = (ThreadPoolExecutor(max_workers=int(threads), initializer=initializer)
            if threads > 1 else None)
    try:
        for g0 in range(0, n, group_rows):
            tf = time.time()
            rows = min(group_rows, n - g0)
            spans = [(g0 + a, g0 + b) for a, b in moment_blocks(rows, chunk)]
            if pool is not None:
                futs = [pool.submit(_fill_raw_block, matrix[r0:r1], col_idx, out[r0:r1])
                        for r0, r1 in spans]
                parts = [fu.result() for fu in futs]
            else:
                parts = [_fill_raw_block(matrix[r0:r1], col_idx, out[r0:r1])
                         for r0, r1 in spans]
            for p1, p2 in parts:
                s1 += p1
                s2 += p2
            release_rows(matrix, g0, g0 + rows)
            _detail("load: fill + moments", time.time() - tf)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        vars(_TLS).pop("moments", None)
    return s1, s2


_RAW_READ_BUF_BYTES = 256 << 20


def _read_exact(fh, target_mv):
    """Fill `target_mv` completely from `fh`, looping over short reads."""
    got = 0
    want = len(target_mv)
    while got < want:
        r = fh.readinto(target_mv[got:])
        if not r:
            raise RuntimeError(
                f"unexpected EOF reading raw feature matrix (got {got} of {want} bytes)"
            )
        got += r


def _batch_raw_spans(spans, max_rows):
    """Group consecutive `(a, b)` moment spans into batches spanning at most `max_rows` rows."""
    batches = []
    cur = []
    b0 = 0
    for a, b in spans:
        if cur and (b - b0) > max_rows:
            batches.append((b0, cur[-1][1], cur))
            cur = []
        if not cur:
            b0 = a
        cur.append((a, b))
    if cur:
        batches.append((b0, cur[-1][1], cur))
    return batches


def fill_raw_matrix_file(path, data_offset, n, all_nf, col_idx, chunk, out, group_rows,
                         threads=1, initializer=None, max_buf_bytes=_RAW_READ_BUF_BYTES):
    """Sequentially read a raw `.npy` matrix into `out` without mapping the source file.

    Preserves the exact `group_rows` / `moment_blocks` partition and float64 column sums of
    `fill_raw_matrix`, reads through a single reusable buffer (`<= max_buf_bytes`, grown only
    if a single moment span exceeds it), and advises `POSIX_FADV_SEQUENTIAL` + completed-page
    `POSIX_FADV_DONTNEED` on Linux so the kernel never retains a second copy in page cache.
    """
    from concurrent.futures import ThreadPoolExecutor

    nf = int(out.shape[1])
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    if n == 0 or nf == 0:
        return s1, s2
    all_nf_i = int(all_nf)
    row_bytes = all_nf_i * 4
    data_start = int(data_offset)
    data_end = data_start + int(n) * row_bytes
    buf_rows = min(min(int(group_rows), int(n)), max(1, int(max_buf_bytes) // max(1, row_bytes)))
    byte_buf = np.empty(buf_rows * row_bytes, np.uint8)
    read_buf = byte_buf.view(np.float32).reshape(buf_rows, all_nf_i)
    read_mv = memoryview(byte_buf)
    pool = (ThreadPoolExecutor(max_workers=int(threads), initializer=initializer)
            if threads > 1 else None)
    adv_cursor = (data_start // _PAGE_SIZE) * _PAGE_SIZE
    try:
        with open(path, "rb") as fh:
            fd = fh.fileno()
            _fadvise_sequential(fd, data_start, data_end - data_start)
            fh.seek(data_start)
            for g0 in range(0, n, group_rows):
                tf = time.time()
                rows = min(group_rows, n - g0)
                spans = moment_blocks(rows, chunk)
                for b0, b1, b_spans in _batch_raw_spans(spans, buf_rows):
                    batch_rows = b1 - b0
                    if batch_rows > buf_rows:
                        read_mv = read_buf = byte_buf = None
                        buf_rows = batch_rows
                        byte_buf = np.empty(buf_rows * row_bytes, np.uint8)
                        read_buf = byte_buf.view(np.float32).reshape(buf_rows, all_nf_i)
                        read_mv = memoryview(byte_buf)
                    nbytes = batch_rows * row_bytes
                    file_pos = data_start + (g0 + b0) * row_bytes
                    _read_exact(fh, read_mv[:nbytes])
                    if sys.byteorder != "little":
                        read_buf[:batch_rows].byteswap(inplace=True)
                    if pool is not None:
                        futs = [
                            pool.submit(
                                _fill_raw_block,
                                read_buf[a - b0:b - b0],
                                col_idx,
                                out[g0 + a:g0 + b],
                            )
                            for a, b in b_spans
                        ]
                        parts = [fu.result() for fu in futs]
                    else:
                        parts = [
                            _fill_raw_block(
                                read_buf[a - b0:b - b0], col_idx, out[g0 + a:g0 + b]
                            )
                            for a, b in b_spans
                        ]
                    for p1, p2 in parts:
                        s1 += p1
                        s2 += p2
                    adv_end = ((file_pos + nbytes) // _PAGE_SIZE) * _PAGE_SIZE
                    if adv_end > adv_cursor:
                        _fadvise_dontneed(fd, adv_cursor, adv_end - adv_cursor)
                        adv_cursor = adv_end
                _detail("load: fill + moments", time.time() - tf)
            if data_end > adv_cursor:
                _fadvise_dontneed(fd, adv_cursor, data_end - adv_cursor)
    finally:
        read_mv = read_buf = byte_buf = None
        if pool is not None:
            pool.shutdown(wait=True)
        vars(_TLS).pop("moments", None)
    return s1, s2


def fill_and_standardise_raw_matrix_file(
    path, data_offset, n, all_nf, col_idx, chunk, out, group_rows,
    threads=1, initializer=None, avail_bytes=None, max_buf_bytes=_RAW_READ_BUF_BYTES,
):
    """Fused 2-pass sequential raw-file loader + standardiser for `.feat.mm` exceeding RAM.

    Pass 1 reads the source `.npy` sequentially (dropping clean pages on Linux only when
    the file exceeds `avail_bytes`), projects `col_idx` (if any) into a reusable buffer,
    zeroes non-finite cells, and accumulates exact `s1, s2` without writing `out`. Pass 2
    re-reads sequentially (unconditionally dropping clean pages on Linux), projects, zeroes
    non-finite cells where Pass 1 saw any, standardises in RAM with L2-tiled
    `_standardise_rows`, and writes each standardised batch to `out` once.
    """
    from concurrent.futures import ThreadPoolExecutor

    nf = int(out.shape[1])
    s1 = np.zeros(nf, np.float64)
    s2 = np.zeros(nf, np.float64)
    if n == 0 or nf == 0:
        return s1, s2
    all_nf_i = int(all_nf)
    row_bytes = all_nf_i * 4
    file_bytes = int(n) * row_bytes
    data_start = int(data_offset)
    data_end = data_start + file_bytes
    drop_pass1 = (not avail_bytes) or (file_bytes > int(avail_bytes))
    buf_rows = min(min(int(group_rows), int(n)), max(1, int(max_buf_bytes) // max(1, row_bytes)))
    byte_buf = np.empty(buf_rows * row_bytes, np.uint8)
    read_buf = byte_buf.view(np.float32).reshape(buf_rows, all_nf_i)
    read_mv = memoryview(byte_buf)
    work_buf = None if col_idx is None else np.empty((buf_rows, nf), np.float32)
    pool = (ThreadPoolExecutor(max_workers=int(threads), initializer=initializer)
            if threads > 1 else None)
    nonfinite_flags = []

    def pass1_block(src_view, dst_view):
        if col_idx is None:
            target = src_view
        else:
            np.take(src_view, col_idx, axis=1, out=dst_view, mode="clip")
            target = dst_view
        p1, p2 = _block_moments(target)
        if np.isfinite(p2).all():
            return p1, p2, False
        finite = np.isfinite(target)
        np.copyto(target, np.float32(0.0), where=~finite)
        p1, p2 = _block_moments(target)
        return p1, p2, True

    def pass2_block(src_view, dst_view, has_bad, mean, std):
        if col_idx is None:
            target = src_view
        else:
            np.take(src_view, col_idx, axis=1, out=dst_view, mode="clip")
            target = dst_view
        if has_bad:
            finite = np.isfinite(target)
            if not finite.all():
                np.copyto(target, np.float32(0.0), where=~finite)
        _standardise_rows(target, mean, std, 0, target.shape[0])

    try:
        with open(path, "rb") as fh:
            fd = fh.fileno()
            _fadvise_sequential(fd, data_start, data_end - data_start)
            fh.seek(data_start)
            adv_cursor = (data_start // _PAGE_SIZE) * _PAGE_SIZE
            for g0 in range(0, n, group_rows):
                tf = time.time()
                rows = min(group_rows, n - g0)
                spans = moment_blocks(rows, chunk)
                for b0, b1, b_spans in _batch_raw_spans(spans, buf_rows):
                    batch_rows = b1 - b0
                    if batch_rows > buf_rows:
                        read_mv = read_buf = byte_buf = work_buf = None
                        buf_rows = batch_rows
                        byte_buf = np.empty(buf_rows * row_bytes, np.uint8)
                        read_buf = byte_buf.view(np.float32).reshape(buf_rows, all_nf_i)
                        read_mv = memoryview(byte_buf)
                        if col_idx is not None:
                            work_buf = np.empty((buf_rows, nf), np.float32)
                    nbytes = batch_rows * row_bytes
                    file_pos = data_start + (g0 + b0) * row_bytes
                    _read_exact(fh, read_mv[:nbytes])
                    if sys.byteorder != "little":
                        read_buf[:batch_rows].byteswap(inplace=True)
                    if pool is not None:
                        futs = [
                            pool.submit(
                                pass1_block,
                                read_buf[a - b0:b - b0],
                                None if work_buf is None else work_buf[a - b0:b - b0],
                            )
                            for a, b in b_spans
                        ]
                        parts = [fu.result() for fu in futs]
                    else:
                        parts = [
                            pass1_block(
                                read_buf[a - b0:b - b0],
                                None if work_buf is None else work_buf[a - b0:b - b0],
                            )
                            for a, b in b_spans
                        ]
                    for p1, p2, bad in parts:
                        s1 += p1
                        s2 += p2
                        nonfinite_flags.append(bad)
                    if drop_pass1:
                        adv_end = ((file_pos + nbytes) // _PAGE_SIZE) * _PAGE_SIZE
                        if adv_end > adv_cursor:
                            _fadvise_dontneed(fd, adv_cursor, adv_end - adv_cursor)
                            adv_cursor = adv_end
                _detail("load: fill + moments", time.time() - tf)
            if drop_pass1 and data_end > adv_cursor:
                _fadvise_dontneed(fd, adv_cursor, data_end - adv_cursor)

            mean, std = moments_to_mean_std(s1, s2, n)
            _fadvise_sequential(fd, data_start, data_end - data_start)
            fh.seek(data_start)
            adv_cursor = (data_start // _PAGE_SIZE) * _PAGE_SIZE
            span_i = 0
            for g0 in range(0, n, group_rows):
                ts = time.time()
                rows = min(group_rows, n - g0)
                spans = moment_blocks(rows, chunk)
                for b0, b1, b_spans in _batch_raw_spans(spans, buf_rows):
                    batch_rows = b1 - b0
                    nbytes = batch_rows * row_bytes
                    file_pos = data_start + (g0 + b0) * row_bytes
                    _read_exact(fh, read_mv[:nbytes])
                    if sys.byteorder != "little":
                        read_buf[:batch_rows].byteswap(inplace=True)
                    flags = nonfinite_flags[span_i:span_i + len(b_spans)]
                    span_i += len(b_spans)
                    if pool is not None:
                        futs = [
                            pool.submit(
                                pass2_block,
                                read_buf[a - b0:b - b0],
                                None if work_buf is None else work_buf[a - b0:b - b0],
                                bad,
                                mean,
                                std,
                            )
                            for (a, b), bad in zip(b_spans, flags)
                        ]
                        for fu in futs:
                            fu.result()
                    else:
                        for (a, b), bad in zip(b_spans, flags):
                            pass2_block(
                                read_buf[a - b0:b - b0],
                                None if work_buf is None else work_buf[a - b0:b - b0],
                                bad,
                                mean,
                                std,
                            )
                    src_out = read_buf if work_buf is None else work_buf
                    out[g0 + b0:g0 + b1] = src_out[:batch_rows]
                    adv_end = ((file_pos + nbytes) // _PAGE_SIZE) * _PAGE_SIZE
                    if adv_end > adv_cursor:
                        _fadvise_dontneed(fd, adv_cursor, adv_end - adv_cursor)
                        adv_cursor = adv_end
                _detail("load: standardise", time.time() - ts)
            if data_end > adv_cursor:
                _fadvise_dontneed(fd, adv_cursor, data_end - adv_cursor)
    finally:
        read_mv = read_buf = byte_buf = work_buf = None
        if pool is not None:
            pool.shutdown(wait=True)
        vars(_TLS).pop("moments", None)
    return s1, s2


def _standardise_rows(X, mean, std, i0, i1):
    end = min(X.shape[0], i1)
    if end <= i0:
        return
    nf = X.shape[1]
    strip = max(1, min(end - i0, _L2_TILE_BYTES // max(1, nf * 4)))
    for s0 in range(i0, end, strip):
        view = X[s0:min(end, s0 + strip)]
        np.subtract(view, mean, out=view)
        np.divide(view, std, out=view)
        np.clip(view, -8, 8, out=view)


def standardise_matrix(X, mean, std, chunk, threads=1, initializer=None, block=65536):
    """`X = clip((X - mean) / std, -8, 8)` in place.

    Every operation is elementwise, so the bytes do not depend on how the rows are
    partitioned; with `threads > 1` row blocks are processed on a thread pool. `threads <= 1`
    is the original serial loop over `chunk`-row views.
    """
    n = X.shape[0]
    _madvise_memmap(X, "sequential")
    if threads <= 1:
        # In place on each chunk: `(Xs[i:j] - mean) / std` made two chunk-sized copies.
        for i in range(0, n, chunk):
            _standardise_rows(X, mean, std, i, i + chunk)
        return
    from concurrent.futures import ThreadPoolExecutor

    step = max(1, min(int(chunk), int(block)))
    with ThreadPoolExecutor(max_workers=int(threads), initializer=initializer) as ex:
        list(ex.map(lambda i: _standardise_rows(X, mean, std, i, i + step),
                    range(0, n, step)))


def _row_ids(spec_ids):
    """`<prefix>_<flat row>` -> uint32 flat rows, without a Python string per row."""
    tail = pc.replace_substring_regex(spec_ids, pattern="^.*_", replacement="")
    return pc.cast(tail, pa.uint32()).to_numpy()


def _release_allocator_slack():
    """Return freed memory to the OS after a bulk load.

    Arrow's pool and glibc both keep freed pages mapped by default, so RSS after the load
    stays at the load's transient peak rather than at what is still referenced. Every call
    here is best effort and platform-dependent.
    """
    import gc

    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001 - older pyarrow without the call
        pass
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:  # noqa: BLE001 - not glibc
            pass


PHASE = {}
# How the self-training rounds selected their positives: from a certified window, or with
# the full sort. Printed with the sub-timers.
SELECT_COUNTS = {}

# Sub-timers, kept apart from PHASE so `sum(PHASE.values())` stays a sum of disjoint wall
# intervals. The load entries split `1_pin_read_standardise` (so they are already inside
# that phase); `selection` is the positive re-selection between a pool score and the next
# training round, which no phase covers.
DETAIL = {}


def _tick(name, t0):
    "Accumulate elapsed wall time under `name` and return a fresh timestamp."
    PHASE[name] = PHASE.get(name, 0.0) + (time.time() - t0)
    return time.time()


def _detail(name, seconds):
    "Accumulate `seconds` under the sub-timer `name` (never into PHASE)."
    DETAIL[name] = DETAIL.get(name, 0.0) + seconds


def _print_timers():
    """The phase breakdown, then the sub-timers that are not part of its total."""
    tot = sum(PHASE.values())
    print("nn_rescore_worker: phase breakdown (wall seconds)", flush=True)
    for k in sorted(PHASE):
        v = PHASE[k]
        print("    %-26s %8.1f s  %5.1f%%" % (k[2:], v, 100 * v / max(tot, 1e-9)), flush=True)
    print("    %-26s %8.1f s" % ("MEASURED TOTAL", tot), flush=True)
    if DETAIL:
        print("nn_rescore_worker: sub-timers (wall seconds; not added to the total above)",
              flush=True)
        for k in sorted(DETAIL):
            print("    %-26s %8.1f s" % (k, DETAIL[k]), flush=True)
    if CHILD_PHASE:
        print("nn_rescore_worker: parallel tasks, summed over all tasks (process seconds; "
              "they overlap in wall time)", flush=True)
        for k in sorted(CHILD_PHASE):
            print("    %-26s %8.1f s" % (k[2:], CHILD_PHASE[k]), flush=True)
        for k in sorted(CHILD_DETAIL):
            print("    %-26s %8.1f s" % (k, CHILD_DETAIL[k]), flush=True)
    if SELECT_COUNTS:
        print("nn_rescore_worker: positive selection: %d from a certified window, %d full "
              "sort(s)" % (SELECT_COUNTS.get("window", 0), SELECT_COUNTS.get("full", 0)),
              flush=True)


def tda_q(scores, is_target):
    """Target-decoy q-values. scores desc; FDR=(decoys+1)/max(1,targets), q=running min."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = desc_order(scores)                       # 8 B/row
    t = np.asarray(is_target)[order] == 1            # 1 B/row (bool)
    ct = np.cumsum(t, dtype=np.int64)                # 8 B/row (peak: 17 B)
    np.logical_not(t, out=t)                         # flip in place (no temp!)
    fdr = np.cumsum(t, dtype=np.float64)             # 8 B/row (peak: 25 B)
    del t                                            # 24 B/row
    fdr += 1.0
    np.maximum(ct, 1, out=ct)
    np.divide(fdr, ct, out=fdr)                      # exact f64/i64->f64
    del ct                                           # 16 B/row
    np.minimum.accumulate(fdr[::-1], out=fdr[::-1])  # reverse running min in place
    out = np.empty(n, dtype=np.float64)              # 8 B/row (peak: 24 B)
    out[order] = fdr
    return out


def n_targets_at(scores, is_target, fdr):
    q = tda_q(scores, is_target)
    return int(((q <= fdr) & (is_target == 1)).sum())


def desc_order(scores):
    """`np.argsort(-scores, kind="stable")` for a float32 vector, from one uint64 sort.

    Each score is mapped to an order-preserving 32-bit key in the high half of a uint64 and
    its position fills the low half, so the keys are distinct and an unstable sort of them
    yields exactly the stable order (numpy's SIMD sort of 64-bit integers: 2.7x a stable
    argsort on 2M scores). The mapping reproduces the comparison the stable sort makes:
    `-0.0` and `+0.0` get one key (they compare equal), every NaN gets the key of one
    positive quiet NaN, above +inf (numpy sorts NaN last, in index order), and the `+ 0.0`
    that merges the zeros also treats a subnormal as the sort's comparison does under the
    thread's DAZ setting. Anything that is not float32, or longer than 2**32, takes the
    argsort itself.
    """
    s = np.asarray(scores)
    n = s.shape[0]
    if s.dtype != np.float32 or s.ndim != 1 or n >= 2 ** 32:
        return np.argsort(-s, kind="stable")
    v = np.negative(s)
    v += np.float32(0.0)
    nan = np.isnan(v)
    if nan.any():
        v[nan] = np.float32(np.nan)
    b = v.view(np.uint32)
    sign = np.uint32(0x80000000)
    key = np.where((b & sign) != 0, ~b, b | sign).astype(np.uint64)
    del v, b, nan
    key <<= np.uint64(32)
    key |= np.arange(n, dtype=np.uint64)
    key.sort()
    key &= np.uint64(0xFFFFFFFF)
    return key.view(np.int64)


def select_positives(scores, is_target, thr, max_frac=0.5):
    """`(tda_q(scores, is_target) <= thr) & is_target`, from a top window when it is certified.

    Returns the boolean mask, or None when the window cannot be certified (the caller then
    runs the full `tda_q`). The accepted set of `tda_q` is the prefix of the stable
    descending order up to the LAST position whose FDR `(cd+1)/max(ct,1)` is at or below
    `thr` (q is a reverse running minimum), so only a prefix long enough to contain that
    position needs sorting:
      - the window is every row scoring at least the `need`-th best decoy score, with
        `need = floor(thr * T) + 1` for T targets. All ties at the cut are included, so
        the window is exactly a prefix of the full stable order, sorted here in that order;
      - certificate: past the window every position has at least the window's cd decoys
        and at most T targets, so its FDR is at least `(cd_W + 1) / T`. When that exceeds
        `thr` (checked in the same float64 arithmetic; division is monotone), no later
        position can be accepted and the window's own last accepted position is the
        global one.
    The counts, FDR values and comparison are those of `tda_q`, so the mask is identical.
    NaN scores, too few decoys, a failed certificate or a window above `max_frac` of the
    rows (where the full sort costs little more) return None.
    """
    s = np.asarray(scores)
    tgt = np.asarray(is_target, dtype=bool)
    n = s.shape[0]
    n_t = int(np.count_nonzero(tgt))
    n_d = n - n_t
    if n == 0 or n_t == 0:
        return None
    need = int(thr * n_t) + 1
    if need > n_d or np.isnan(s).any():
        return None
    dec = s[~tgt]
    dec.partition(n_d - need)
    cut = dec[n_d - need]
    del dec
    win = np.flatnonzero(s >= cut)
    if win.shape[0] > max_frac * n:
        return None
    order = win[desc_order(s[win])]
    t = tgt[order]
    ct = np.cumsum(t, dtype=np.int64)
    cd = np.cumsum(~t, dtype=np.int64)
    if not ((float(cd[-1]) + 1.0) / float(max(n_t, 1)) > thr):
        return None
    ok = (cd + 1) / np.maximum(ct, 1) <= thr
    pos = np.zeros(n, dtype=bool)
    if ok.any():
        last = int(np.flatnonzero(ok)[-1])
        head = order[:last + 1]
        pos[head[t[:last + 1]]] = True
    return pos


def n_targets_at_windowed(scores, is_target, fdr):
    """`n_targets_at`, from `select_positives` when its window is certified."""
    pos = select_positives(scores, np.asarray(is_target) == 1, fdr)
    if pos is None:
        return n_targets_at(scores, is_target, fdr)
    return int(np.count_nonzero(pos))


def _count_at_fdr_sorted(t_sorted, fdr):
    """Targets accepted at `fdr` given the target mask in DESCENDING score order.

    Exactly `n_targets_at`'s result: cumulative target/decoy counts, FDR = (cd+1)/max(ct,1),
    and because the q-value is a reverse running minimum the accepted set is the prefix up to
    the LAST index whose FDR is at or below the threshold. Returns (count, last_index) with
    last_index = -1 when nothing is accepted.
    """
    ct = np.cumsum(t_sorted, dtype=np.int64)
    cd = np.cumsum(~t_sorted, dtype=np.int64)
    ok = (cd + 1) <= fdr * np.maximum(ct, 1)
    if not ok.any():
        return 0, -1
    last = int(np.flatnonzero(ok)[-1])
    return int(ct[last]), last


def n_targets_at_col(col, tgt, fdr, topk=0, n_t=None):
    """`n_targets_at(col, tgt, fdr)` for one column, without sorting all of it.

    With topk > 0, only the top-k scores are sorted (argpartition is O(n)), falling back to
    the full sort when the FDR boundary is not resolved inside the window.

    NOT exact. `argpartition` does not reproduce `kind="stable"` ordering among equal scores
    at the window edge, so cumulative counts can shift there. Measured on 300k rows x 387
    features: 30 of 774 (column, sign) counts differed, all by 1-2, and the selected feature
    was unchanged. 7.2x faster (17.0s -> 2.3s). Off by default for that reason - it only
    chooses the INITIALISATION feature, which the model then retrains away from, so the
    deviation is defensible, but it should be measured end to end before being turned on.

    With topk == 0, uses a certified top window matching `_count_at_fdr_sorted`'s exact
    inequality `(cd + 1) <= fdr * np.maximum(ct, 1)`, falling back to `desc_order` when the
    window cannot be certified or exceeds half the rows. Never mutates `col`.
    """
    n = col.shape[0]
    if topk and topk < n:
        idx = np.argpartition(-col, topk - 1)[:topk]
        idx = idx[np.argsort(-col[idx], kind="stable")]
        cnt, last = _count_at_fdr_sorted(tgt[idx], fdr)
        if last < topk - 1:            # boundary resolved inside the window
            return cnt
    n_t = int(np.count_nonzero(tgt)) if n_t is None else int(n_t)
    n_d = n - n_t
    if n == 0 or n_t == 0:
        return 0
    if np.isfinite(fdr) and fdr >= 0.0:
        need = int(fdr * n_t) + 1
        if need <= n_d and not np.isnan(col).any():
            dec = col[~tgt]
            dec.partition(n_d - need)
            cut = dec[n_d - need]
            del dec
            win = np.flatnonzero(col >= cut)
            if win.shape[0] <= 0.5 * n:
                order = win[desc_order(col[win])]
                t = tgt[order]
                ct = np.cumsum(t, dtype=np.int64)
                cd = np.cumsum(~t, dtype=np.int64)
                if float(cd[-1]) + 1.0 > fdr * float(n_t):
                    ok = (cd + 1) <= fdr * np.maximum(ct, 1)
                    if not ok.any():
                        return 0
                    return int(ct[int(np.flatnonzero(ok)[-1])])
    order = desc_order(col)
    return _count_at_fdr_sorted(tgt[order], fdr)[0]


# Rows of init sample per scan thread before another thread is worth starting: below this
# a column's sort is a few milliseconds and the pool's start-up and GIL hand-offs dominate.
_SCAN_ROWS_PER_THREAD = 20000

# Transient bytes one scan task holds per sample row while it counts a column: the column
# copy and its negation (float32), the int64 sort order, the sorted target mask and the
# int64 cumulative counts. Measured 58 B/row with tracemalloc on a 1M-row column; rounded up.
_SCAN_BYTES_PER_ROW = 64

# Transient memory the concurrent scan tasks may hold together, beyond the sample itself.
_SCAN_MEM_BYTES = 1 << 30


def scan_workers(requested, rows, cols, rows_per_thread=None, mem_bytes=None):
    """Threads for the init feature scan.

    Capped by the column count, by the sample size (one thread per `rows_per_thread` rows,
    default `_SCAN_ROWS_PER_THREAD`) and by memory: every task in flight holds about
    `_SCAN_BYTES_PER_ROW` bytes per sample row, so at most `mem_bytes` (default
    `_SCAN_MEM_BYTES`) of them together. The memory cap binds only when the init sample
    escalates: at 4.8M rows, a step of the ladder on the 8.07M-row immunopeptidomics pool,
    16 tasks would hold about 4.5 GB beside the 6.7 GB sample, where the serial scan held
    0.3 GB; under the 1 GiB default that is 3 tasks. At the 300,000-row default sample the
    cap is 55 tasks, so it does not bind. The thread count never changes the result.
    """
    rpt = _SCAN_ROWS_PER_THREAD if rows_per_thread is None else max(1, int(rows_per_thread))
    budget = _SCAN_MEM_BYTES if mem_bytes is None else max(0, int(mem_bytes))
    rows = int(rows)
    by_mem = budget // max(1, rows * _SCAN_BYTES_PER_ROW)
    return max(1, min(int(requested), int(cols), rows // rpt, by_mem))


def n_targets_at_many(X, is_target, fdr, topk=0, workers=1, initializer=None):
    """Best (column, sign) by targets accepted at `fdr`, over every column of X.

    Ties resolve toward the lowest column index and sign +1, matching the original nested
    loop, which scanned j ascending with sign +1 before -1 and used a strict `>`.

    Reads `X` in cache-line tiled column strips (up to 16 columns, capped at 256 MiB)
    transposed in L2-resident row strips, negates each owned contiguous column in place for
    the second sign, and reuses one `ThreadPoolExecutor` across tiles when `workers > 1`.
    The winner is reduced in ascending `(j, sign=(1, -1))` order with strict `>`.
    """
    tgt = np.asarray(is_target).astype(bool)
    n_rows, ncol = X.shape
    if ncol == 0:
        return 0, 1, -1
    n_t = int(np.count_nonzero(tgt))
    itemsize = int(getattr(X, "dtype", np.dtype(np.float32)).itemsize) or 4
    tile_w = max(1, min(16, ncol, (256 << 20) // max(1, n_rows * itemsize)))
    strip = 4096
    best_j, best_sign, best_n = 0, 1, -1
    pool = None
    if workers > 1 and ncol > 1:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(
            max_workers=min(int(workers), ncol), initializer=initializer
        )
    try:
        for j0 in range(0, ncol, tile_w):
            j1 = min(ncol, j0 + tile_w)
            w = j1 - j0
            if w == 1:
                tile = np.array(X[:, j0], copy=True).reshape(1, n_rows)
            else:
                tile = np.empty((w, n_rows), dtype=X.dtype)
                for r0 in range(0, n_rows, strip):
                    r1 = min(n_rows, r0 + strip)
                    np.copyto(tile[:, r0:r1], X[r0:r1, j0:j1].T)

            def both_signs(k, _tile=tile):
                col = _tile[k]
                c_pos = n_targets_at_col(col, tgt, fdr, topk=topk, n_t=n_t)
                np.negative(col, out=col)
                c_neg = n_targets_at_col(col, tgt, fdr, topk=topk, n_t=n_t)
                return c_pos, c_neg

            if pool is not None and w > 1:
                counts = list(pool.map(both_signs, range(w)))
            else:
                counts = [both_signs(k) for k in range(w)]
            del both_signs, tile
            for k, pair in enumerate(counts):
                j = j0 + k
                for sign, c in zip((1, -1), pair):
                    if c > best_n:
                        best_n, best_j, best_sign = c, j, sign
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return best_j, best_sign, best_n


def scan_init_features(X, row_idx, ysamp, fdr, topk=0, workers=1, initializer=None,
                       max_bytes=_INIT_SCAN_CAP_BYTES, return_best_col=False):
    """Best `(column, sign, count)` over `X[row_idx]`, column-blocked to <= `max_bytes`.

    When `(len(row_idx), ncol)` fits within `max_bytes` (the default 300,000 x 387 sample
    is ~443 MiB <= 512 MiB), gathers in one shot and runs `n_targets_at_many`. When it
    exceeds `max_bytes` (e.g. after the init-scan escalation ladder widens to millions of
    rows), gathers contiguous column slices `X[row_idx, j0:j1]` of at most
    `max(1, max_bytes // (len(row_idx) * itemsize))` columns and deletes each block before
    gathering the next, capping peak RAM at <= `max_bytes` (or one column if a single
    column exceeds `max_bytes`). Tie-breaking is identical to `n_targets_at_many` on the
    full sample: lowest column index, sign +1 before -1, strict `>`.

    When `return_best_col=True`, returns `(best_j, best_sign, best_n, best_col)` with an
    owned contiguous float32 copy of the winning column so the caller does not re-gather it.
    """
    idx = np.asarray(row_idx)
    n_rows = len(idx)
    ncol = X.shape[1]
    itemsize = int(getattr(X, "dtype", np.dtype(np.float32)).itemsize) or 4
    row_bytes = max(1, n_rows * itemsize)
    if max_bytes <= 0 or n_rows * ncol * itemsize <= max_bytes:
        Xsamp = np.ascontiguousarray(X[idx])
        best_col = None
        try:
            bj, bs, bn = n_targets_at_many(
                Xsamp, ysamp, fdr, topk=topk, workers=workers, initializer=initializer,
            )
            if return_best_col:
                best_col = np.array(Xsamp[:, bj], dtype=np.float32, copy=True)
        finally:
            del Xsamp
        if return_best_col:
            return bj, bs, bn, best_col
        return bj, bs, bn
    block_cols = max(1, int(max_bytes) // row_bytes)
    best_j, best_sign, best_n = 0, 1, -1
    best_col = None
    for j0 in range(0, ncol, block_cols):
        j1 = min(ncol, j0 + block_cols)
        blk = np.ascontiguousarray(X[idx, j0:j1])
        try:
            bj, bs, bn = n_targets_at_many(
                blk, ysamp, fdr, topk=topk, workers=workers, initializer=initializer,
            )
            if bn > best_n:
                best_n, best_j, best_sign = bn, j0 + bj, bs
                if return_best_col:
                    best_col = None
                    best_col = np.array(blk[:, bj], dtype=np.float32, copy=True)
        finally:
            del blk
    if return_best_col:
        return best_j, best_sign, best_n, best_col
    return best_j, best_sign, best_n



# How much larger than free physical memory a feature matrix may be before the
# disk-backed memmap is used at all.
#
# Deliberately greater than 1: the memmap is a LAST RESORT, not a safety margin. Its
# indexed minibatch reads measured about 9x slower than holding the matrix in RAM -- 166
# minutes against roughly 20 on a 4.52 GiB matrix -- whereas a matrix that merely
# overflows physical memory is paged by the operating system, which for the largely
# sequential access this training does is far cheaper than the explicit memmap path.
# Above this ratio the paging itself would thrash and the memmap wins again.
#
# The consequence is deliberate and worth stating: between 1x and 2x free memory the
# rescore relies on the page file. A machine with no page file, or a small fixed one,
# will hit the allocator instead -- set MUMDIA_NN_STREAM_GB explicitly there.
_FREE_MULTIPLIER = 2.0


def available_memory_bytes():
    """`(avail_phys, avail_swap, avail_commit)` in bytes, with unknown entries as None.

    No new dependency: `psutil` is not in the rescore environment and adding it to reach
    one number is not worth the resolver risk. Windows goes through `GlobalMemoryStatusEx`
    (`ullAvailPhys`, `None`, `ullAvailPageFile` -- remaining commit limit = free RAM + free
    pagefile), Linux reads `MemAvailable` and `SwapFree` from `/proc/meminfo` (setting
    `swap = 0` when `MemAvailable` is present and `SwapFree` is absent), and anything else
    returns `(None, None, None)` so the caller keeps the fixed default rather than guessing.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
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

            m = _MemStatus()
            m.dwLength = ctypes.sizeof(_MemStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return (None, None, None)
            return (int(m.ullAvailPhys), None, int(m.ullAvailPageFile))
        avail_phys = None
        avail_swap = None
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_phys = int(line.split()[1]) * 1024
                elif line.startswith("SwapFree:"):
                    avail_swap = int(line.split()[1]) * 1024
        if avail_phys is not None and avail_swap is None:
            avail_swap = 0
        return (avail_phys, avail_swap, None)
    except Exception:  # noqa: BLE001 - any failure means "cannot tell", never fatal
        return (None, None, None)


def available_ram_bytes():
    """Physical memory currently available, or None when it cannot be determined."""
    return available_memory_bytes()[0]


def auto_stream_threshold_gb(default_gb):
    """How large a feature matrix may be before the disk-backed backend is used.

    The fixed 4 GB this replaces cost 166 minutes on the machine that prompted the
    change: 96 GiB total, 42 free, and a 4.52 GiB matrix that crossed the threshold by
    13% and took the memmap path instead of the roughly 20 minutes it needed in RAM.

    The memmap is treated as a last resort rather than a safety margin, so the threshold
    is `_FREE_MULTIPLIER` times free memory -- capped by available swap on Linux or
    remaining commit limit on Windows so a swapless or low-pagefile host streams before
    OOM. Never returns less than `default_gb`, so a machine too small to benefit keeps
    today's behaviour.

    Returns `(threshold_gb, why)` so the caller can say where the number came from.
    """
    free, swap_free, avail_commit = available_memory_bytes()
    if not free:
        return default_gb, "default (available memory could not be determined)"
    free_gb = free / 1024 ** 3
    base = free_gb * _FREE_MULTIPLIER
    why = f"{_FREE_MULTIPLIER:g}x the {free_gb:.1f} GiB free"
    derived = base
    if swap_free is not None:
        if swap_free == 0:
            cap = free_gb * 0.80
            cap_why = f"capped at 0.80x {free_gb:.1f} GiB free (no free swap)"
        else:
            swap_gb = swap_free / 1024 ** 3
            cap = free_gb * 0.85 + swap_gb * 0.50
            cap_why = (
                f"capped at 0.85x {free_gb:.1f} GiB free + 0.50x {swap_gb:.1f} GiB free swap"
            )
        if cap < base:
            derived = cap
            why = cap_why
    elif avail_commit is not None:
        commit_gb = avail_commit / 1024 ** 3
        cap = commit_gb * 0.85
        if cap < base:
            derived = cap
            why = f"capped at 0.85x {commit_gb:.1f} GiB available commit"
    if derived <= default_gb:
        return default_gb, f"default ({free_gb:.1f} GiB free is not enough to raise it)"
    return derived, why

# Whether this process flushes subnormals to zero; `_fp_thread_init` copies it to a thread.
_FLUSH = {"on": False}


def _fp_thread_init():
    """Give a Python pool thread the main thread's flush-to-zero state.

    FTZ/DAZ live in each thread's MXCSR, and a thread started on Windows begins with the
    default state rather than inheriting its creator's. Numpy work on a pool thread must see
    the same state as the serial code it replaces, or a subnormal operand could round or
    compare differently there.
    """
    if _FLUSH["on"]:
        import torch

        torch.set_flush_denormal(True)


class _TrainConfig:
    """The training hyperparameters, as plain attributes (picklable for a child process)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _keyed_rng(key):
    """A numpy Generator seeded from a tuple of non-negative integers."""
    return np.random.default_rng([int(k) % (2 ** 63) for k in key])


_SUPERBATCH_CAP_BYTES = 2 << 30


def _pregather_budget_bytes(pregather_gb, device, cuda_mem_info=None):
    """Byte budget for full training-set pregather, capped by free VRAM on CUDA."""
    import math

    pg = float(pregather_gb)
    if math.isnan(pg) or pg <= 0:
        return 0
    cpu_budget = (1 << 60) if math.isinf(pg) else int(pg * 1024 ** 3)
    if device == "cuda" and cuda_mem_info is not None:
        free_vram, _ = cuda_mem_info()
        return min(cpu_budget, max(0, int(free_vram * 0.65)))
    return cpu_budget


def _superbatch_rows(n_use, nf, batch, pregather_gb, cap_bytes=_SUPERBATCH_CAP_BYTES):
    """Rows per sorted super-batch: an exact multiple of `batch` when `< n_use`."""
    import math

    pg = float(pregather_gb)
    if math.isinf(pg) and pg > 0:
        budget = int(cap_bytes)
    elif not math.isfinite(pg) or pg <= 0:
        budget = 0
    else:
        budget = min(int(cap_bytes), int((pg * 1024 ** 3) // 4))
    batch_i = int(batch)
    max_rows = max(batch_i, budget // max(1, int(nf) * 4))
    sb_rows = (max_rows // batch_i) * batch_i
    return min(int(n_use), max(batch_i, sb_rows))


def _draws_dropout_serially(torch):
    """Whether this torch draws a CPU dropout mask on one thread.

    torch 2.7 replaced the parallel MKL draw by a serial one, several milliseconds for a
    4096 x 192 minibatch and over half of a training step at 16 threads. The older kernel
    is fast, and would start a second OpenMP team if a helper thread called it.
    """
    m = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    return m is not None and (int(m[1]), int(m[2])) >= (2, 7)


def _dropout_draws(torch, batch_sizes, widths, keep):
    """Yield the 0/1 dropout masks of a training call, drawn ahead by a helper thread.

    One mask per (minibatch, hidden layer), in the order the forward passes ask for them, from
    the global torch stream: the draws `nn.Dropout` would make, so the trained weights are
    bit for bit the same. `bernoulli_` releases the GIL. Nothing else may draw from the
    global stream until the generator is exhausted or closed.
    """
    ahead = queue.Queue(2 * len(widths))
    stop = threading.Event()

    def draw():
        try:
            for n in batch_sizes:
                for w in widths:
                    if stop.is_set():
                        return
                    ahead.put(torch.empty(n, w).bernoulli_(keep))
            ahead.put(None)
        except BaseException as e:  # noqa: BLE001 - re-raised in the training thread
            ahead.put(e)

    helper = threading.Thread(target=draw, name="dropout-masks", daemon=True)
    helper.start()
    try:
        while (mask := ahead.get()) is not None:
            if isinstance(mask, BaseException):
                raise mask
            yield mask
    finally:
        stop.set()
        while helper.is_alive():
            try:
                ahead.get(timeout=0.01)
            except queue.Empty:
                pass


def _build_trainer(torch, cfg, X, stream, y, fold, feat_cols, keyed_shuffle=False):
    """The per-fold trainer over the standardised matrix `X`; returns `run_fold(seed, f)`.

    Built by the serial path in `main` and by each `MUMDIA_NN_PARALLEL` child process from
    the same `cfg`, so both run the same code. `X` is the in-memory matrix or a memmap;
    `stream` selects the accessors the streaming backend uses.
    """
    nn = torch.nn
    TRAIN_SUB = cfg.TRAIN_SUB
    WARM = cfg.WARM
    WARM_EPOCHS = cfg.WARM_EPOCHS
    NEG_RATIO = cfg.NEG_RATIO
    NEG_SELECT = cfg.NEG_SELECT
    MARGIN_FRAC = cfg.MARGIN_FRAC
    ITERS = cfg.ITERS
    EPOCHS = cfg.EPOCHS
    HIDDEN = cfg.HIDDEN
    DROPOUT = cfg.DROPOUT
    LR = cfg.LR
    WD = cfg.WD
    BATCH = cfg.BATCH
    TRAIN_FDR = cfg.TRAIN_FDR
    INIT_FDR_MAX = cfg.INIT_FDR_MAX
    EARLY_STOP = cfg.EARLY_STOP
    EARLY_STOP_TOL = cfg.EARLY_STOP_TOL
    PREGATHER_GB = cfg.PREGATHER_GB
    CLAMP_TINY = cfg.CLAMP_TINY
    FINAL_POOL_SCORE = cfg.FINAL_POOL_SCORE
    SELECT = cfg.SELECT
    GATHER = cfg.GATHER
    DEVICE = cfg.DEVICE
    DEBUG_DENORMALS = cfg.DEBUG_DENORMALS
    SCAN_THREADS = cfg.SCAN_THREADS
    SCAN_ROWS_PER_THREAD = cfg.SCAN_ROWS_PER_THREAD
    SCAN_MEM_BYTES = cfg.SCAN_MEM_BYTES
    init_sample_limit = cfg.INIT_SAMPLE
    KEYED_SHUFFLE = bool(keyed_shuffle)
    nf = len(feat_cols)
    if stream:
        get = lambda idx: np.ascontiguousarray(X[idx])
        get_col = lambda idx, j: np.asarray(X[idx, j])
    else:
        get = lambda idx: X[idx]
        get_col = lambda idx, j: np.asarray(X[idx, j])
    # A torch view of the matrix or memmap (shared memory, no copy) for `score_idx` and
    # `train_model`. A read-only memmap makes torch warn that writes would be undefined;
    # nothing here writes to it. Guarded with `isinstance(X, np.ndarray)` (`np.memmap` is
    # a subclass) so spy objects in unit tests cleanly take the numpy accessor path.
    if GATHER == "torch" and isinstance(X, np.ndarray):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            X_t = torch.from_numpy(X)
    else:
        X_t = None
    _score_buf = [None]
    _init_cache = {}

    class Dropout(nn.Dropout):
        """`nn.Dropout` that takes its training masks from `draws` when set."""

        draws = None

        def forward(self, x):
            if self.draws is None or not self.training:
                return super().forward(x)
            return x * next(self.draws).div_(1 - self.p)

    draws_ahead = DEVICE == "cpu" and HIDDEN and 0.0 < DROPOUT < 1.0 \
        and _draws_dropout_serially(torch)

    class MLP(nn.Module):
        def __init__(self, d_in, hidden, p):
            super().__init__()
            layers, d = [], d_in
            for h in hidden:
                layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), Dropout(p)]
                d = h
            layers += [nn.Linear(d, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    def train_model(train_idx, pos_weight, seed, warm=None, epochs=None, shuffle_key=None):
        """Minibatch train the MLP on `train_idx`.

        When `ntr * nf * 4` fits inside `_pregather_budget_bytes(...)`, gather the fixed
        training row set ONCE into a contiguous tensor and index each minibatch out of it
        with reused `xb_buf` and `yb_buf`. Otherwise use sorted super-batch gathering
        (bounded by `min(2 GiB, PREGATHER_GB / 4)`, rounded down to a multiple of `BATCH`)
        with ascending row reads into a single staging buffer and exact `perm` minibatch
        order, double-buffered with pinned memory and CUDA events on GPU.
        """
        torch.manual_seed(seed)
        if warm is None:
            m = MLP(nf, HIDDEN, DROPOUT).to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
        else:
            # Warm start: carry both the weights AND the Adam moments forward. Keeping the
            # optimiser matters - a fresh Adam would re-enter its bias-correction warmup
            # every iteration and undo much of the benefit.
            m, opt = warm
        n_ep = EPOCHS if epochs is None else max(1, int(epochs))
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=DEVICE))
        idx = np.asarray(train_idx)
        ntr = len(idx)
        # A trailing minibatch of exactly one row makes BatchNorm1d raise "Expected more
        # than 1 value per channel when training" (it cannot compute a batch variance
        # from one sample). Drop that single row for this epoch; the permutation is
        # reshuffled next epoch, so no row is systematically excluded from training.
        n_use = ntr - 1 if (ntr % BATCH) == 1 and ntr > BATCH else ntr
        if draws_ahead:
            # Both gathering paths cut an epoch into these minibatches.
            sizes = [min(BATCH, n_use - i) for i in range(0, n_use, BATCH)]
            draws = _dropout_draws(
                torch, (n for _ in range(n_ep) for n in sizes), HIDDEN, 1 - DROPOUT
            )
            for mod in m.modules():
                if isinstance(mod, Dropout):
                    mod.draws = draws
        pg_budget = _pregather_budget_bytes(
            PREGATHER_GB,
            DEVICE,
            torch.cuda.mem_get_info if DEVICE == "cuda" else None,
        )
        pregather = (ntr * nf * 4) <= pg_budget
        if pregather:
            _madvise_memmap(X, "sequential")
            if X_t is not None:
                Xt = torch.index_select(
                    X_t, 0, torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64))
                ).to(DEVICE)
            else:
                Xt = torch.from_numpy(np.ascontiguousarray(get(idx))).to(DEVICE)
            yt = torch.from_numpy(np.ascontiguousarray(y[idx], dtype=np.float32)).to(DEVICE)
            # Reused minibatch buffers for the whole call (eliminates per-step `Xt[b]`
            # and `yt[b]` allocations while preserving torch allocator alignment).
            xb_buf = torch.empty((min(BATCH, ntr), nf), dtype=Xt.dtype, device=DEVICE)
            yb_buf = torch.empty(min(BATCH, ntr), dtype=yt.dtype, device=DEVICE)
            for ep_i in range(n_ep):
                m.train()
                if shuffle_key is None:
                    order = np.random.permutation(ntr)
                else:
                    order = _keyed_rng(shuffle_key + (ep_i,)).permutation(ntr)
                perm_t = torch.from_numpy(order).to(DEVICE)
                for i in range(0, n_use, BATCH):
                    b = perm_t[i:i + BATCH]
                    mb = len(b)
                    xb = xb_buf[:mb]
                    yb = yb_buf[:mb]
                    torch.index_select(Xt, 0, b, out=xb)
                    torch.index_select(yt, 0, b, out=yb)
                    opt.zero_grad(set_to_none=True)
                    lossf(m(xb), yb).backward()
                    opt.step()
                _clamp_tiny(m, CLAMP_TINY, opt)
            return m, opt

        _madvise_memmap(X, "random")
        sb_rows = _superbatch_rows(n_use, nf, BATCH, PREGATHER_GB)
        sb_buf = torch.empty((sb_rows, nf), dtype=torch.float32)
        sb_buf_np = sb_buf.numpy() if X_t is None else None
        mb_cap = min(BATCH, n_use)
        is_cuda = DEVICE == "cuda"
        if is_cuda:
            xb_bufs = [
                torch.empty((mb_cap, nf), dtype=torch.float32, pin_memory=True)
                for _ in range(2)
            ]
            yb_bufs = [
                torch.empty(mb_cap, dtype=torch.float32, pin_memory=True)
                for _ in range(2)
            ]
            h2d_events = [torch.cuda.Event() for _ in range(2)]
            slot_used = [False, False]
            slot = 0
        else:
            xb_buf = torch.empty((mb_cap, nf), dtype=torch.float32)
        try:
            for ep_i in range(n_ep):
                m.train()
                if shuffle_key is None:
                    order = np.random.permutation(ntr)
                else:
                    order = _keyed_rng(shuffle_key + (ep_i,)).permutation(ntr)
                perm = idx[order[:n_use]]
                for s0 in range(0, n_use, sb_rows):
                    sb_perm = perm[s0:min(n_use, s0 + sb_rows)]
                    k = len(sb_perm)
                    sort_ord = np.argsort(sb_perm)
                    sorted_rows = np.ascontiguousarray(sb_perm[sort_ord], dtype=np.int64)
                    inv_ord = np.empty(k, dtype=np.int64)
                    inv_ord[sort_ord] = np.arange(k, dtype=np.int64)
                    if X_t is not None:
                        torch.index_select(
                            X_t, 0, torch.from_numpy(sorted_rows), out=sb_buf[:k]
                        )
                    else:
                        sb_buf_np[:k] = get(sorted_rows)
                    sb_y = torch.from_numpy(np.ascontiguousarray(y[sb_perm], dtype=np.float32))
                    inv_ord_t = torch.from_numpy(inv_ord)
                    for j in range(0, k, BATCH):
                        loc = inv_ord_t[j:j + BATCH]
                        mb = len(loc)
                        if is_cuda:
                            if slot_used[slot]:
                                h2d_events[slot].synchronize()
                            torch.index_select(sb_buf, 0, loc, out=xb_bufs[slot][:mb])
                            yb_bufs[slot][:mb].copy_(sb_y[j:j + mb])
                            xb = xb_bufs[slot][:mb].to(DEVICE, non_blocking=True)
                            yb = yb_bufs[slot][:mb].to(DEVICE, non_blocking=True)
                            h2d_events[slot].record()
                            slot_used[slot] = True
                            slot ^= 1
                        else:
                            xb = xb_buf[:mb]
                            torch.index_select(sb_buf, 0, loc, out=xb)
                            yb = sb_y[j:j + mb]
                        opt.zero_grad(set_to_none=True)
                        lossf(m(xb), yb).backward()
                        opt.step()
                _clamp_tiny(m, CLAMP_TINY, opt)
        finally:
            if is_cuda:
                for si in range(2):
                    if slot_used[si]:
                        h2d_events[si].synchronize()
        return m, opt

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        _madvise_memmap(X, "sequential")
        idx = np.asarray(idx)
        # The scores stay on the model's device until the end: `.cpu().numpy()` per batch
        # was a device synchronisation per batch on CUDA. On the CPU it is the same memory.
        out = torch.empty(len(idx), dtype=torch.float32, device=DEVICE)
        step = BATCH * 4
        if X_t is None:
            for i in range(0, len(idx), step):
                b = idx[i:i + step]
                out[i:i + len(b)] = m(torch.from_numpy(get(b)).to(DEVICE))
            return out.cpu().numpy()
        idx_t = torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64))
        if DEVICE == "cuda":
            state = _score_buf[0]
            if state is None:
                bufs = [
                    torch.empty((step, nf), dtype=torch.float32, pin_memory=True)
                    for _ in range(2)
                ]
                events = [torch.cuda.Event() for _ in range(2)]
                state = _score_buf[0] = (bufs, events, [False, False])
            bufs, events, used = state
            slot = 0
            try:
                for i in range(0, len(idx), step):
                    k = min(step, len(idx) - i)
                    if used[slot]:
                        events[slot].synchronize()
                    xb = bufs[slot][:k]
                    torch.index_select(X_t, 0, idx_t[i:i + k], out=xb)
                    out[i:i + k] = m(xb.to(DEVICE, non_blocking=True))
                    events[slot].record()
                    used[slot] = True
                    slot ^= 1
            finally:
                for si in range(2):
                    if used[si]:
                        events[si].synchronize()
                        used[si] = False
            return out.cpu().numpy()
        # CPU path: numpy-allocated buffer preserves allocator alignment for BLAS kernels.
        buf = _score_buf[0]
        if buf is None:
            buf = _score_buf[0] = torch.from_numpy(np.empty((step, nf), np.float32))
        for i in range(0, len(idx), step):
            k = min(step, len(idx) - i)
            xb = buf[:k]
            torch.index_select(X_t, 0, idx_t[i:i + k], out=xb)
            out[i:i + k] = m(xb.to(DEVICE))
        return out.cpu().numpy()

    def run_fold(seed, f, init_override=None):
        """Train fold `f` under seed `seed`; return (held-out rows, their scores).

        The fold body of the original per-seed loop, unchanged. Every fold's work is
        self-contained except the epoch shuffle, which draws from the global numpy stream
        (seeded once per seed by the caller) unless `KEYED_SHUFFLE` keys it per
        (seed, fold, iteration, epoch).
        """
        tr_idx = np.where(fold != f)[0]
        te_idx = np.where(fold == f)[0]
        ytr = y[tr_idx]
        tgt_tr = ytr == 1
        neg = ~tgt_tr
        neg_count = int(np.count_nonzero(neg))
        if len(tr_idx) == 0 or len(te_idx) == 0:
            raise RuntimeError(
                f"fold {f} is empty in training or holdout; reduce MUMDIA_NN_FOLDS"
            )
        if not (np.any(ytr == 1) and np.any(ytr == 0)):
            raise RuntimeError(
                f"fold {f} training rows do not contain both targets and decoys"
            )
        # Select the initial feature and sign using this fold's training rows
        # only. The old global selection inspected held-out labels and made
        # the nominal OOF scores optimistic. For very large folds, sample
        # evenly across the deterministic training order rather than taking
        # only the file head. Cache the winning metadata per fold across seeds.
        _t = time.time()
        cached_init = init_override if init_override is not None else _init_cache.get(f)
        best_col = None
        if cached_init is not None:
            best_j, best_sign, best_n, sample_n, scan_n = cached_init
            _init_cache[f] = cached_init
        else:
            sample_n = min(len(tr_idx), init_sample_limit)
            init_topk = env_i("MUMDIA_NN_INIT_TOPK", 0)
            while True:
                use_full = sample_n >= len(tr_idx)
                if use_full:
                    sample_n, init_idx = len(tr_idx), tr_idx
                else:
                    init_idx = tr_idx[np.linspace(0, len(tr_idx) - 1, sample_n, dtype=np.int64)]
                ysamp = y[init_idx]
                # One column at a time, both signs from the SAME column read, vectorised
                # over feature blocks (see scan_init_features / n_targets_at_many): same
                # counts and tie-breaking as the per-feature scan, column-blocked to <= 512 MiB
                # when escalated so peak RAM stays bounded.
                scan_n = scan_workers(SCAN_THREADS, len(init_idx), nf,
                                      SCAN_ROWS_PER_THREAD, SCAN_MEM_BYTES)
                if use_full:
                    best_j, best_sign, best_n, best_col = scan_init_features(
                        X, init_idx, ysamp, TRAIN_FDR, topk=init_topk,
                        workers=scan_n, initializer=_fp_thread_init,
                        max_bytes=_INIT_SCAN_CAP_BYTES, return_best_col=True,
                    )
                else:
                    best_j, best_sign, best_n = scan_init_features(
                        X, init_idx, ysamp, TRAIN_FDR, topk=init_topk,
                        workers=scan_n, initializer=_fp_thread_init,
                        max_bytes=_INIT_SCAN_CAP_BYTES,
                    )
                if best_n > 0 or use_full:
                    break
                # Nothing passes on this sample. That is a property of the sample size
                # relative to the pool's true fraction, not of the features: a pool that
                # is overwhelmingly false (35M candidates screened, 8M PSMs accepted, a
                # few thousand true) puts too few true rows into a fixed 300k sample for
                # any column to accumulate 100 targets before its first decoy. Rescan on
                # 4x the rows rather than rank the fold by an arbitrary column.
                next_n = min(len(tr_idx), sample_n * 4)
                print(f"  seed {seed} fold {f}: no feature reaches {TRAIN_FDR:.0%} on a "
                      f"{sample_n}-row init sample; rescanning on {next_n} rows", flush=True)
                del ysamp, init_idx
                sample_n = next_n
            if best_n <= 0:
                # A scan without a single target returns column 0, whatever it holds, and the
                # ladder below cannot loosen its way out of a column that ranks nothing. Pick
                # the column at the ladder's own thresholds instead. `best_n` stays the count
                # at TRAIN_FDR.
                for fdr in (0.02, 0.05, 0.1):
                    if fdr > INIT_FDR_MAX + 1e-12:
                        break
                    loose_j, loose_sign, loose_n, loose_col = scan_init_features(
                        X, init_idx, ysamp, fdr, topk=init_topk,
                        workers=scan_n, initializer=_fp_thread_init,
                        max_bytes=_INIT_SCAN_CAP_BYTES, return_best_col=True,
                    )
                    if loose_n > 0:
                        best_j, best_sign, best_col = loose_j, loose_sign, loose_col
                        print(f"  seed {seed} fold {f}: no feature reaches {TRAIN_FDR:.0%} on the "
                              f"whole fold; starting from the best one at {fdr:.0%} "
                              f"({loose_n} targets)",
                              flush=True)
                        break
            del ysamp, init_idx
            _init_cache[f] = (best_j, best_sign, best_n, sample_n, scan_n)
        if best_col is not None:
            score_tr = best_col
            del best_col
        else:
            del best_col
            n_tr = len(tr_idx)
            score_tr = np.empty(n_tr, dtype=np.float32)
            col_step = 262144
            for c0 in range(0, n_tr, col_step):
                c1 = min(n_tr, c0 + col_step)
                score_tr[c0:c1] = get_col(tr_idx[c0:c1], best_j)
        if best_sign < 0:
            np.negative(score_tr, out=score_tr)
        _t = _tick("2_init_feature_scan", _t)
        print(f"  seed {seed} fold {f}: init={feat_cols[best_j]} "
              f"sign{best_sign:+d} ({best_n}@{TRAIN_FDR:.0%} "
              f"on {sample_n} training rows, {scan_n} scan thread(s))", flush=True)
        model = None
        optim = None
        prev_pos = None
        used_iters = 0
        score_tr_current = True
        stopped_early = False
        pos_count = 0
        for it in range(ITERS):
            _tsel = time.time()
            pos = (select_positives(score_tr, tgt_tr, TRAIN_FDR)
                   if SELECT == "window" else None)
            if pos is not None and pos.any():
                SELECT_COUNTS["window"] = SELECT_COUNTS.get("window", 0) + 1
            else:
                # The full sort: when the window is not certified, or selects nothing
                # (the bootstrap ladder below needs every q-value).
                SELECT_COUNTS["full"] = SELECT_COUNTS.get("full", 0) + 1
                q = tda_q(score_tr, ytr)
                pos = (q <= TRAIN_FDR) & tgt_tr
                if model is None and not np.any(pos) and INIT_FDR_MAX > 0:
                    # Bootstrap only. The init feature ranks the whole fold here, and on a
                    # pool that is overwhelmingly false no single column may reach the
                    # training FDR although the model trained on a looser first selection
                    # will. Loosen this one selection in steps up to INIT_FDR_MAX; the next
                    # iteration re-selects at TRAIN_FDR on the model's scores as always.
                    for fdr in (0.02, 0.05, 0.1):
                        if fdr > INIT_FDR_MAX + 1e-12:
                            break
                        pos = (q <= fdr) & tgt_tr
                        if np.any(pos):
                            print(f"  seed {seed} fold {f}: init feature has no target at "
                                  f"{TRAIN_FDR:.0%}; bootstrap positives selected at {fdr:.0%} "
                                  f"({int(np.count_nonzero(pos))} rows), later iterations use {TRAIN_FDR:.0%}",
                                  flush=True)
                            break
                del q
            pos_count = int(np.count_nonzero(pos))
            if pos_count == 0:
                raise RuntimeError(
                    f"fold {f} selected no positive targets at training FDR "
                    f"{TRAIN_FDR}; use a larger PSM pool or review the feature contract"
                )
            # Convergence on the selected positive set (Percolator's criterion). Exact
            # equality is too strict to ever trigger in practice: dropout plus the
            # retrained-from-scratch model perturbs scores enough that a handful of
            # borderline PSMs flip every iteration forever (measured: it never fired
            # on a 40k pool over 10 iterations). So stop when the CHURN - the symmetric
            # difference as a fraction of the selected set - falls below a tolerance,
            # i.e. the training set has stabilised to within noise.
            # MUMDIA_NN_EARLY_STOP_TOL=0 restores exact-equality; EARLY_STOP=0 disables.
            if model is not None and prev_pos is not None:
                churn = int(np.count_nonzero(pos != prev_pos))
                frac = churn / max(1, pos_count)
                print(f"  seed {seed} fold {f}: iter {used_iters} positive-set churn "
                      f"{churn} ({frac:.3%} of {pos_count})", flush=True)
                if EARLY_STOP and frac <= EARLY_STOP_TOL:
                    print(f"  seed {seed} fold {f}: converged after {used_iters} "
                          f"iteration(s) (churn {frac:.3%} <= tol "
                          f"{EARLY_STOP_TOL:.3%}); skipping "
                          f"{ITERS - used_iters} remaining", flush=True)
                    stopped_early = True
                    _detail("selection", time.time() - _tsel)
                    break
            prev_pos = pos
            sel_pos, sel_neg = pos_count, neg_count
            need_split = (NEG_RATIO > 0) or (TRAIN_SUB > 0)
            if need_split:
                pos_i = tr_idx[pos]
                neg_i = tr_idx[neg]
                sel = None
                if NEG_RATIO > 0 and len(neg_i) > NEG_RATIO * len(pos_i):
                    # Cap negatives at NEG_RATIO x the positives selected THIS iteration.
                    # Training on every decoy in the fold is ~15-19:1 in practice, so most
                    # gradient steps are spent on negatives. `pos_weight` below is recomputed
                    # from the capped set, so the loss stays balanced for what is actually
                    # trained on.
                    #
                    # This does NOT touch the FDR: decoys are thinned for TRAINING only, while
                    # scoring, target/decoy competition and q-values still use the full pool.
                    # It can move the learned boundary, hence a knob rather than a default.
                    #
                    # NEG_SELECT decides WHICH decoys survive. `random` keeps the shape of the
                    # decoy distribution. `margin` keeps the highest-scoring ones, i.e. the
                    # only part of that distribution still competing with accepted targets,
                    # at the cost of never showing the model the easy bulk. `hybrid` splits
                    # the budget between the two.
                    keep_n = max(1, int(round(NEG_RATIO * len(pos_i))))
                    rs_n = np.random.RandomState(
                        (int(seed) * 7919 + int(f) * 104729 + used_iters * 31) % (2 ** 32)
                    )
                    if NEG_SELECT == "random":
                        neg_i = rs_n.choice(neg_i, size=min(keep_n, len(neg_i)), replace=False)
                    else:
                        s_neg = score_tr[neg]
                        order = (desc_order(s_neg) if SELECT == "window"
                                 else np.argsort(-s_neg, kind="stable"))
                        if NEG_SELECT == "margin":
                            take = order[:keep_n]
                        else:
                            k_hard = max(1, int(round(MARGIN_FRAC * keep_n)))
                            hard, rest = order[:k_hard], order[k_hard:]
                            k_rand = min(max(0, keep_n - k_hard), len(rest))
                            rand = (
                                rs_n.choice(rest, size=k_rand, replace=False)
                                if k_rand
                                else np.empty(0, np.int64)
                            )
                            take = np.concatenate([hard, rand]).astype(np.int64)
                        neg_i = neg_i[np.sort(take)]
                    sel = np.sort(np.concatenate([pos_i, neg_i]))
                    sel_pos, sel_neg = len(pos_i), len(neg_i)
                    print(
                        "  seed %s fold %s: negative cap %.2fx (%s) -> %d neg for %d pos"
                        % (seed, f, NEG_RATIO, NEG_SELECT, sel_neg, sel_pos),
                        flush=True,
                    )
                if TRAIN_SUB > 0:
                    # Stratified subsample of the training rows for THIS iteration.
                    # Positives and negatives are thinned by the same factor, so the class
                    # balance -- and therefore pos_weight below -- is unchanged and only the
                    # number of gradient steps falls. Seeded per (seed, fold, iteration) so a
                    # rerun reproduces. Positive SELECTION still runs over the FULL fold, so
                    # this trades gradient steps for wall time without narrowing what can be
                    # discovered.
                    # thin whatever survived the negative cap above
                    sel_len = len(pos_i) + len(neg_i) if sel is None else len(sel)
                    frac = (
                        TRAIN_SUB
                        if TRAIN_SUB <= 1.0
                        else min(1.0, TRAIN_SUB / max(1, sel_len))
                    )
                    rs = np.random.RandomState(
                        (int(seed) * 1000003 + int(f) * 1009 + used_iters) % (2 ** 32)
                    )
                    kp = max(1, int(round(len(pos_i) * frac)))
                    kn = max(1, int(round(len(neg_i) * frac)))
                    pos_i = rs.choice(pos_i, size=min(kp, len(pos_i)), replace=False)
                    neg_i = rs.choice(neg_i, size=min(kn, len(neg_i)), replace=False)
                    sel = np.sort(np.concatenate([pos_i, neg_i]))
                    sel_pos, sel_neg = len(pos_i), len(neg_i)
                    print(
                        "  seed %s fold %s: train subsample frac=%.4f -> %d rows "
                        "(%d pos / %d neg)"
                        % (seed, f, frac, len(sel), sel_pos, sel_neg),
                        flush=True,
                    )
                if sel is None:
                    sel = tr_idx[pos | neg]
                del pos_i, neg_i
            else:
                sel = tr_idx[pos | neg]
            pw = float(sel_neg) / max(1.0, float(sel_pos))
            _detail("selection", time.time() - _tsel)
            _t = time.time()
            # Warm start reuses the previous iteration's weights and Adam state, so a
            # later iteration only adapts to the changed positive set. WARM_EPOCHS (when
            # set) applies from the SECOND iteration on: the first still needs a full
            # run to get off random initialisation.
            warm_in = (model, optim) if (WARM and model is not None) else None
            ep = None
            if WARM and model is not None and WARM_EPOCHS > 0:
                ep = WARM_EPOCHS
            model, optim = train_model(
                sel, pw, seed, warm=warm_in, epochs=ep,
                shuffle_key=(seed, f, used_iters) if KEYED_SHUFFLE else None,
            )
            del sel
            _t = _tick("3_train", _t)
            if DEBUG_DENORMALS:
                model.eval()
                _xb = torch.from_numpy(get(tr_idx[:BATCH * 4])).to(DEVICE)
                print(
                    "  seed %d fold %d: subnormals params=%d buffers=%d activations=%d "
                    "adam_moments=%d" % ((seed, f) + _denormal_census(model, _xb, optim)),
                    flush=True,
                )
            if it == ITERS - 1 and not FINAL_POOL_SCORE:
                # The last round's pool scores would feed nothing but the log line
                # below: there is no next selection to make from them. Skipping the
                # pass leaves every score untouched (it neither trains nor draws from an
                # RNG), and saves one full training-pool forward pass per fold.
                score_tr_current = False
            else:
                score_tr = score_idx(model, tr_idx)
                _t = _tick("4_score_pool_per_iter", _t)
            used_iters += 1
        _t = time.time()
        te_scores = score_idx(model, te_idx)
        _t = _tick("5_score_holdout", _t)
        if stopped_early:
            print(f"  seed {seed} fold {f}: train targets@{TRAIN_FDR:.0%} = "
                  f"{pos_count}", flush=True)
        elif score_tr_current:
            print(f"  seed {seed} fold {f}: train targets@{TRAIN_FDR:.0%} = "
                  f"{n_targets_at_windowed(score_tr, ytr, TRAIN_FDR)}", flush=True)
        else:
            print(f"  seed {seed} fold {f}: held-out targets@{TRAIN_FDR:.0%} = "
                  f"{n_targets_at_windowed(te_scores, y[te_idx], TRAIN_FDR)}",
                  flush=True)
        return te_idx, te_scores
    run_fold.init_cache = _init_cache
    return run_fold


# Files this run created and removes on exit: the memmap and the parallel side arrays.
_LEFTOVERS = []


def _remove_leftovers():
    """Delete `_LEFTOVERS` that are no longer mapped; keep the rest for a later retry."""
    import gc

    gc.collect()
    for path in list(_LEFTOVERS):
        try:
            if os.path.exists(path):
                os.remove(path)
            _LEFTOVERS.remove(path)
        except OSError:
            pass


# Per-task phases and sub-timers reported by MUMDIA_NN_PARALLEL children, summed. They are
# process seconds that overlap in wall time, so they are printed apart from PHASE.
CHILD_PHASE = {}
CHILD_DETAIL = {}

# State of a MUMDIA_NN_PARALLEL child process, set once by `_parallel_child_init`.
_CHILD = {}


def _exit_with_parent(parent):
    """Stop this child when the parent worker dies, instead of training for nobody.

    The engine kills the worker it spawned on error or interrupt (`ChildGuard`), but not the
    worker's own children; without this they would finish their current fold first.
    """
    parent.join()
    os._exit(3)


def _parallel_child_init(spec):
    """Initialise one fold-training child: threads, flush-to-zero, the shared matrix."""
    import multiprocessing

    import torch

    if spec["threads"] > 0:
        torch.set_num_threads(int(spec["threads"]))
    _FLUSH["on"] = bool(spec["flush"])
    if spec["flush"]:
        torch.set_flush_denormal(True)
    # Read-only and shared: every child maps the same file, so the page cache holds one copy
    # of the matrix however many children read it.
    X = np.memmap(spec["mm_path"], dtype=np.float32, mode="r",
                  offset=int(spec.get("offset", 0)),
                  shape=(int(spec["n"]), int(spec["nf"])))
    y = np.load(spec["y_path"])
    fold = np.load(spec["fold_path"])
    cfg = spec["cfg"]
    # The init scan's thread pool shares this process's budget; its result does not depend
    # on the thread count. Divide the transient scan memory budget across concurrent workers.
    cfg.SCAN_THREADS = max(1, min(int(cfg.SCAN_THREADS), int(spec["threads"])))
    cfg.SCAN_MEM_BYTES = max(
        0, int(cfg.SCAN_MEM_BYTES) // max(1, int(spec.get("workers", 1)))
    )
    _CHILD["run_fold"] = _build_trainer(torch, cfg, X, spec["stream"], y, fold,
                                        spec["feat_cols"], keyed_shuffle=True)
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=_exit_with_parent, args=(parent,), daemon=True).start()


def _parallel_child_task(seed, f, init_override=None):
    """Train one (seed, fold) in a child; return its held-out scores, timers, log and init."""
    import contextlib
    import io

    PHASE.clear()
    DETAIL.clear()
    SELECT_COUNTS.clear()
    log = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(log):
            _te_idx, te_scores = _CHILD["run_fold"](seed, f, init_override=init_override)
        init_info = getattr(_CHILD["run_fold"], "init_cache", {}).get(f)
    except Exception as exc:
        # Only the exception crosses the process boundary, so carry the task's log in it:
        # the init feature, rescan, bootstrap and churn lines are what explain a failed
        # fold, and the serial path prints them before its traceback.
        text = log.getvalue().rstrip()
        raise RuntimeError(
            "seed %s fold %s failed in child %d: %s: %s%s"
            % (seed, f, os.getpid(), type(exc).__name__, exc,
               "\n--- log of that task ---\n" + text if text else "")
        ) from exc
    return (seed, f, te_scores, dict(PHASE), dict(DETAIL), dict(SELECT_COUNTS),
            log.getvalue(), time.time() - t0, os.getpid(), init_info)


def _run_parallel(spec, seeds, folds, workers, fold):
    """Train every (seed, fold) in `workers` spawned processes; return {(seed, fold): scores}.

    Tasks are independent under the keyed shuffle, so which process runs which task, and in
    what order, cannot change a score. When `len(seeds) > 1`, dispatches in two waves per
    fold: Wave 1 runs `(seeds[0], f)` and captures its deterministic init-scan tuple; as
    each finishes, Wave 2 submits `(sd, f, init_info)` for `seeds[1:]` into the same pool
    so every fold scans its init feature only once across all seeds and aborts before later
    seeds if Wave 1 fails.
    """
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    ctx = multiprocessing.get_context("spawn")
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_parallel_child_init, initargs=(spec,))
    results = {}
    pending = set()
    try:
        for f in range(folds):
            pending.add(ex.submit(_parallel_child_task, seeds[0], f, None))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fu in done:
                sd, f, scores, ph, de, sc, log, wall, pid, init_info = fu.result()
                want = int(np.count_nonzero(fold == f))
                if len(scores) != want:
                    raise RuntimeError(
                        f"parallel task seed {sd} fold {f} returned {len(scores)} scores for "
                        f"{want} held-out rows")
                results[(sd, f)] = scores
                for k, v in ph.items():
                    CHILD_PHASE[k] = CHILD_PHASE.get(k, 0.0) + v
                for k, v in de.items():
                    CHILD_DETAIL[k] = CHILD_DETAIL.get(k, 0.0) + v
                for k, v in sc.items():
                    SELECT_COUNTS[k] = SELECT_COUNTS.get(k, 0) + v
                sys.stdout.write(log)
                print(f"  seed {sd} fold {f}: trained in child {pid} ({wall:.1f} s)",
                      flush=True)
                if sd == seeds[0] and len(seeds) > 1:
                    for sd2 in seeds[1:]:
                        pending.add(ex.submit(_parallel_child_task, sd2, f, init_info))
    except BaseException:
        for fu in pending:
            fu.cancel()
        for proc in list(getattr(ex, "_processes", {}).values()):
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001 - best effort on the way out
                pass
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return results


def _log_parallel_plan(workers, threads, n_seeds, folds, sizing, in_process=False):
    """Log the resolved keyed-training plan and warn when it oversubscribes visible CPUs."""
    n_tasks = n_seeds * folds
    mode = " (in-process)" if in_process else ""
    print(
        "nn_rescore_worker: parallel training: %d process(es) x %d torch thread(s) for "
        "%d task(s) (%d seed(s) x %d fold(s)); %s%s. The epoch shuffle is keyed per (seed, "
        "fold, iteration, epoch), so the scores do not depend on the process count, and "
        "differ from the serial loop (MUMDIA_NN_PARALLEL=0) as a seed change would"
        % (workers, threads, n_tasks, n_seeds, folds, sizing, mode),
        flush=True,
    )
    cpus = os.cpu_count() or 0
    if cpus and workers * threads > cpus:
        print(
            "nn_rescore_worker: %d processes x %d threads oversubscribe the %d visible CPUs; "
            "lower MUMDIA_NN_PARALLEL_THREADS" % (workers, threads, cpus),
            flush=True,
        )


def _train_in_processes(cfg, mm_path, mm_offset, n_rows, n_cols, out_path, stream, y, fold,
                        feat_cols, seeds, folds, workers, threads, sizing, side_paths, flush):
    """MUMDIA_NN_PARALLEL (>1 worker): write the per-row arrays beside the memmap and run.

    The caller has already resolved `(workers, threads, sizing)` before allocating the
    matrix and unmapped its own memmap view (`Xs = X = None`) without a synchronous
    `X.flush()`: temporary memmaps share the OS unified page cache with spawned children.
    """
    if not mm_path:
        raise RuntimeError("MUMDIA_NN_PARALLEL needs the matrix in a memmap file")
    base = os.path.abspath(out_path)
    y_path, fold_path = base + ".par.y.npy", base + ".par.fold.npy"
    side_paths += [y_path, fold_path]
    np.save(y_path, y)
    np.save(fold_path, fold)
    _log_parallel_plan(workers, threads, len(seeds), folds, sizing, in_process=False)
    spec = {
        "cfg": cfg, "mm_path": mm_path, "offset": int(mm_offset), "n": int(n_rows),
        "nf": int(n_cols), "stream": bool(stream), "y_path": y_path, "fold_path": fold_path,
        "feat_cols": list(feat_cols), "threads": int(threads), "flush": bool(flush),
        "workers": int(workers),
    }
    return _run_parallel(spec, seeds, folds, int(workers), fold)


def _rank_average_norm_into(scores, acc, chunk=1_000_000):
    """Add `pd.Series(scores).rank(method="average") / len(scores)` into `acc` in place.

    Uses `desc_order` (one uint64 sort for float32) and walks ascending in `chunk`-row
    slices carrying only the open tie run across chunk boundaries. Falls back to pandas
    only when NaN is present (O(1) check on `order[-1]`).
    """
    s = np.asarray(scores)
    n = s.shape[0]
    if n == 0:
        return
    order = desc_order(s)
    if np.isnan(s[order[-1]]):
        acc += pd.Series(s).rank(method="average").to_numpy() / n
        return
    asc = order[::-1]
    fn = float(n)
    step = max(1, int(chunk))
    run_start = 0
    run_val = s[asc[0]]
    for c0 in range(0, n, step):
        c1 = min(n, c0 + step)
        idx = asc[c0:c1]
        vals = s[idx]
        if c0 > 0 and vals[0] != run_val:
            acc[asc[run_start:c0]] += (0.5 * (run_start + 1 + c0)) / fn
            run_start = c0
            run_val = vals[0]
        if len(vals) <= 1:
            continue
        starts_local = np.flatnonzero(vals[1:] != vals[:-1]) + 1
        if len(starts_local) == 0:
            continue
        first_end = c0 + int(starts_local[0])
        acc[asc[run_start:first_end]] += (0.5 * (run_start + 1 + first_end)) / fn
        if len(starts_local) > 1:
            g_s = c0 + starts_local[:-1]
            g_e = c0 + starts_local[1:]
            ranks = (0.5 * (g_s + 1 + g_e)) / fn
            acc[idx[starts_local[0]:starts_local[-1]]] += np.repeat(ranks, g_e - g_s)
        last_s = int(starts_local[-1])
        run_start = c0 + last_s
        run_val = vals[last_s]
    acc[asc[run_start:n]] += (0.5 * (run_start + 1 + n)) / fn


def main():
    pin_path, out_path = sys.argv[1], sys.argv[2]

    # Before torch loads its OpenMP runtime; the fold processes inherit it. GNU OpenMP threads
    # busy-wait about 300,000 rounds at every barrier by default. A training step has dozens of
    # barriers, so on a host that runs anything else the waiting threads hold the cores the
    # last thread needs. 2,000 rounds bridge the gaps inside a step. The results do not depend
    # on it. Runtimes other than libgomp ignore it.
    if "OMP_WAIT_POLICY" not in os.environ:
        os.environ.setdefault("GOMP_SPINCOUNT", "2000")

    import torch

    FOLDS = env_i("MUMDIA_NN_FOLDS", 3)
    TRAIN_SUB = env_f("MUMDIA_NN_TRAIN_SUB", 0.0)
    WARM = env_i("MUMDIA_NN_WARM_START", 0) != 0
    WARM_EPOCHS = env_i("MUMDIA_NN_WARM_EPOCHS", 0)
    NEG_RATIO = env_f("MUMDIA_NN_NEG_RATIO", 0.0)
    NEG_SELECT = os.environ.get("MUMDIA_NN_NEG_SELECT", "random").strip().lower()
    if NEG_SELECT not in ("random", "margin", "hybrid"):
        raise ValueError(
            "MUMDIA_NN_NEG_SELECT must be random, margin or hybrid (got %r)" % NEG_SELECT
        )
    MARGIN_FRAC = env_f("MUMDIA_NN_MARGIN_FRAC", 0.5)
    ITERS = env_i("MUMDIA_NN_ITERS", 5)
    EPOCHS = env_i("MUMDIA_NN_EPOCHS", 25)
    HIDDEN = [int(x) for x in os.environ.get("MUMDIA_NN_HIDDEN", "128,64").split(",") if x]
    DROPOUT = env_f("MUMDIA_NN_DROPOUT", 0.3)
    LR = env_f("MUMDIA_NN_LR", 1e-3)
    WD = env_f("MUMDIA_NN_WD", 1e-4)
    BATCH = env_i("MUMDIA_NN_BATCH", 4096)
    TRAIN_FDR = env_f("MUMDIA_NN_TRAIN_FDR", 0.01)
    INIT_FDR_MAX = env_f("MUMDIA_NN_INIT_FDR_MAX", 0.05)
    N_SEEDS = env_i("MUMDIA_NN_SEEDS", 1)
    BASE_SEED = env_i("MUMDIA_NN_SEED", 0)
    CHUNK = env_i("MUMDIA_NN_CHUNK", 250000)
    EARLY_STOP = env_i("MUMDIA_NN_EARLY_STOP", 1) != 0
    EARLY_STOP_TOL = env_f("MUMDIA_NN_EARLY_STOP_TOL", 0.01)
    PREGATHER_GB = env_f("MUMDIA_NN_PREGATHER_GB", 8)
    CLAMP_TINY = env_f("MUMDIA_NN_CLAMP_TINY", 1e-20)
    FINAL_POOL_SCORE = env_i("MUMDIA_NN_FINAL_POOL_SCORE", 0) != 0
    # The (seed, fold) tasks in spawned processes with the epoch shuffle keyed per task, the
    # default since 2026-09-27: "auto" (stored as -1) sizes the process count once the
    # matrix is known (`auto_parallel_processes`), N > 0 fixes it, 0 is the serial loop
    # with one numpy stream per seed (the default scores before then).
    _par = os.environ.get("MUMDIA_NN_PARALLEL", "auto").strip().lower()
    if _par in ("", "auto"):
        PARALLEL = -1
    else:
        try:
            _par_f = float(_par)
            if not np.isfinite(_par_f):
                raise ValueError
            PARALLEL = max(0, int(_par_f))
        except (ValueError, OverflowError):
            raise ValueError(
                "MUMDIA_NN_PARALLEL must be auto, 0 or a process count (got %r)" % _par) from None
    SELECT = os.environ.get("MUMDIA_NN_SELECT", "window").strip().lower()
    if SELECT not in ("window", "full"):
        raise ValueError("MUMDIA_NN_SELECT must be window or full (got %r)" % SELECT)
    GATHER = os.environ.get("MUMDIA_NN_GATHER", "torch").strip().lower()
    if GATHER not in ("torch", "numpy"):
        raise ValueError("MUMDIA_NN_GATHER must be torch or numpy (got %r)" % GATHER)
    # auto (default) uses the GPU when torch can see one; cuda/cpu force it. Forcing is
    # what makes a device-only comparison possible: same environment, same package
    # versions, same data, only the device differs (CUDA_VISIBLE_DEVICES="" does NOT
    # reliably hide the GPU from torch).
    _dev = os.environ.get("MUMDIA_NN_DEVICE", "auto").strip().lower()
    if _dev not in ("auto", "cuda", "cpu"):
        raise ValueError("MUMDIA_NN_DEVICE must be auto, cuda or cpu (got %r)" % _dev)
    if _dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "MUMDIA_NN_DEVICE=cuda but torch reports no CUDA device; this torch build is "
            "%s -- install a CUDA build to use the GPU" % torch.__version__
        )
    DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if _dev == "auto" else _dev
    if FOLDS < 2 or ITERS < 1 or EPOCHS < 1 or N_SEEDS < 1:
        raise ValueError("folds>=2, iterations>=1, epochs>=1, and seeds>=1 are required")

    # Torch CPU threads. Measured: the tiny MLP saturates at ~16 threads and is SLOWER at
    # 32 (oversubscription on small GEMMs), so cap rather than inherit all cores.
    #
    # Precedence: an EXPLICIT MUMDIA_NN_THREADS wins over OMP_NUM_THREADS. It used to be the
    # other way round, which meant a site-wide OMP_NUM_THREADS=1 - a common cluster module
    # default - silently pinned the rescore to one thread with no way to override it from
    # MuMDIA's own knob. OMP_NUM_THREADS is still honoured when MUMDIA_NN_THREADS is unset, so
    # a caller who sets only the generic variable still gets what they asked for.
    if DEVICE == "cpu":
        if "MUMDIA_NN_THREADS" in os.environ:
            want = env_i("MUMDIA_NN_THREADS", 16)
            src = "MUMDIA_NN_THREADS"
        elif "OMP_NUM_THREADS" in os.environ:
            want = env_i("OMP_NUM_THREADS", 16)
            src = "OMP_NUM_THREADS"
        else:
            want, src = 16, "default"
        # The engine's --threads sizes its own rayon pool for the whole machine; for the
        # MLP it is an upper bound, not a target. See `performance_cores`.
        cap, cap_why = torch_thread_cap()
        use = want if (want <= 0 or cap <= 0) else min(want, cap)
        if use > 0:
            torch.set_num_threads(max(1, min(use, os.cpu_count() or use)))
        print(
            "nn_rescore_worker: torch cpu threads=%d (asked %d from %s; cap %d: %s; "
            "%d cores visible)"
            % (torch.get_num_threads(), want, src, cap, cap_why, os.cpu_count() or -1),
            flush=True,
        )
    # Subnormal float32 values are handled by microcode assists on Intel cores, at roughly
    # a hundred times the cost of a normal FMA. Measured on an i9-13900KS: one 16384 x 387
    # Linear takes 4.2 ms with normal inputs, 475 ms with subnormal ones, 150 ms with
    # subnormal weights, and 3.5 ms again with flush-to-zero; an EPYC 9354 pays nothing
    # either way (12.1 against 11.4 ms). The subnormals are the first-layer weights of the
    # constant feature columns (see `constant_columns`), which is why the same six-run pool
    # took 118 minutes on that desktop and 19 on the fleet while single-threaded epoch
    # speed was identical. Dropping those columns (`constant_columns`) removes that source
    # but not the others: dead hidden units and their BatchNorm running variances decay the
    # same way (census on the six-run pool: up to ~6,400 parameters, 11 buffers, ~3,000
    # activations in a round), and without flushing the desktop still took 61.8 min against
    # 11.4 with it. Flushing perturbs the arithmetic below 1.2e-38, and any such perturbation
    # reshuffles a single seed's count by up to ~0.4% -- changing the thread count or the
    # column set does the same (116,405 -> 116,192 at 8 threads, -> 116,025 with the constant
    # columns dropped, -> 115,937 flushed, all seed 0) -- while the mean over seeds is flat
    # (Astral, flushed, three seeds: -0.24 / -0.04 / +0.03%).
    FLUSH_DENORMAL = env_i("MUMDIA_NN_FLUSH_DENORMAL", 1) != 0
    if FLUSH_DENORMAL:
        _ftz = torch.set_flush_denormal(True)
        print(
            "nn_rescore_worker: flush subnormal floats to zero: %s"
            % ("on" if _ftz else "unsupported on this CPU"),
            flush=True,
        )
    DEBUG_DENORMALS = env_i("MUMDIA_NN_DEBUG_DENORMALS", 0) != 0

    _FLUSH["on"] = FLUSH_DENORMAL

    # The parquet in-memory load: threads that fill the matrix (0 = the original serial loop,
    # with no read-ahead and no pre_buffer), a one-deep row-group read-ahead, and pre_buffer.
    # auto is at most 8: each fill thread holds a 32,768-row float64 moment buffer (0.1 GB at
    # 387 features), and the fill is memory-bound well before 8 threads.
    _load_raw = os.environ.get("MUMDIA_NN_LOAD_THREADS", "auto").strip().lower()
    LOAD_THREADS = (
        min(8, torch.get_num_threads())
        if _load_raw in ("", "auto")
        else max(0, int(float(_load_raw)))
    )
    READ_AHEAD = env_i("MUMDIA_NN_READ_AHEAD", 1) != 0
    PRE_BUFFER = env_i("MUMDIA_NN_PRE_BUFFER", 1) != 0
    # Threads for the worker's own numpy thread pools (the init scan here). Defaults to the
    # torch CPU thread count resolved above, which already carries the cap.
    _scan_raw = os.environ.get("MUMDIA_NN_SCAN_THREADS", "auto").strip().lower()
    SCAN_THREADS = (
        min(torch.get_num_threads(), _THREAD_CAP)
        if _scan_raw in ("", "auto")
        else max(1, int(float(_scan_raw)))
    )
    # The two caps on those threads: sample rows per thread, and the transient memory the
    # tasks in flight may hold together (see `scan_workers`). The defaults are those of
    # `_SCAN_ROWS_PER_THREAD` and `_SCAN_MEM_BYTES`, written out for the config reference.
    SCAN_ROWS_PER_THREAD = max(1, env_i("MUMDIA_NN_SCAN_ROWS_PER_THREAD", 20000))
    SCAN_MEM_BYTES = int(env_f("MUMDIA_NN_SCAN_MEM_GB", 1.0) * 1024 ** 3)

    stream_env = os.environ.get("MUMDIA_NN_STREAM", "auto").lower()
    IS_RAW = is_raw_handoff(pin_path)
    RAW = read_raw_handoff(pin_path, map_matrix=False) if IS_RAW else None
    filesize = os.path.getsize(pin_path)
    if IS_RAW:
        # The decoded matrix, as for parquet: rows x features x 4 bytes.
        filesize = int(RAW["rows"]) * max(1, len(RAW["features"])) * 4
    elif pin_path.lower().endswith((".parquet", ".pq")):
        # Compare DECODED bytes, not compressed-on-disk bytes: a column store is several
        # times smaller than the equivalent text, so the raw file size would understate the
        # memory a full read actually needs.
        _md = pq.read_metadata(pin_path)
        # Count the feature columns by name. Subtracting a hardcoded 3 undercounted the
        # non-feature columns, of which NON_FEATURE lists 7, so the estimate that picks the
        # backend was biased upward and could stream a matrix that fits (docs/31 F5).
        _nf_guess = max(1, sum(1 for c in pq.read_schema(pin_path).names if c not in NON_FEATURE))
        filesize = int(_md.num_rows) * _nf_guess * 4
    # An explicit MUMDIA_NN_STREAM_GB wins; otherwise size it from free memory, because
    # a fixed 4 GB is both too small on a workstation and too large on a laptop.
    if os.environ.get("MUMDIA_NN_STREAM_GB"):
        stream_gb, stream_why = env_f("MUMDIA_NN_STREAM_GB", 4), "MUMDIA_NN_STREAM_GB"
    else:
        stream_gb, stream_why = auto_stream_threshold_gb(4)
    stream = stream_env in ("1", "on", "true") or (
        stream_env == "auto" and filesize > stream_gb * 1024 ** 3
    )
    # Say WHY a backend was chosen. The auto-threshold is on PIN *text* size, so crossing
    # ~1M PSMs silently switched to the disk-backed memmap and started requiring a
    # writable path -- an invisible change of behaviour when it went wrong.
    print(
        f"nn_rescore_worker: PIN {filesize / 1024 ** 3:.2f} GB, threshold {stream_gb:.2f} GB "
        f"({stream_why}), MUMDIA_NN_STREAM={stream_env} -> "
        f"backend={'stream(memmap)' if stream else 'in-memory'}"
        f", format={'raw' if IS_RAW else 'parquet' if pin_path.lower().endswith(('.parquet', '.pq')) else 'tsv'}",
        flush=True,
    )

    if stream and stream_env == "auto":
        print(
            f"nn_rescore_worker: the {filesize / 1024 ** 3:.2f} GB feature matrix exceeds the "
            f"{stream_gb:.2f} GB threshold, so scoring runs from a disk-backed memmap. That is "
            "correct but MUCH slower than holding it in RAM. Raise MUMDIA_NN_STREAM_GB if the "
            "machine has the memory, or set rescore.feature_preset = compact to shrink the "
            "matrix.",
            flush=True,
        )

    _t = time.time()
    # Parquet or the legacy tab-separated PIN, decided by extension.
    IS_PQ = pin_path.lower().endswith((".parquet", ".pq"))
    if IS_RAW:
        header = list(RAW["features"])
    elif IS_PQ:
        _sch = pq.read_schema(pin_path)
        header = list(_sch.names)
    else:
        header = pd.read_csv(pin_path, sep=chr(9), nrows=0).columns.tolist()
    feat_cols = [c for c in header if c not in NON_FEATURE]
    # Optional feature subset. Applied HERE, before either backend reads the PIN, so the
    # dropped columns are never parsed, never standardised and never moved -- which is the
    # point, since at scale the cost is data movement rather than arithmetic. Accepts a
    # comma-separated list of names or a path to a file with one name per line. The ranking
    # is deliberately NOT computed here: the caller chooses the subset, so an experiment can
    # sweep any selection criterion without the worker taking a position on importance.
    _all_feats = list(feat_cols)
    _pre_dropped = list(RAW.get("dropped_constant_cols") or []) if IS_RAW else []
    _pre_dropped_set = set(_pre_dropped)
    _drop_const_on = env_i("MUMDIA_NN_DROP_CONSTANT", 1) != 0
    keepset = None
    want = os.environ.get("MUMDIA_NN_FEATURES", "").strip()
    if want:
        if os.path.exists(want):
            names = [ln.strip() for ln in open(want, encoding="utf-8") if ln.strip()]
        else:
            names = [x.strip() for x in want.split(",") if x.strip()]
        if _pre_dropped and not _drop_const_on:
            pre_req = [x for x in names if x in _pre_dropped_set]
            if pre_req:
                raise ValueError(
                    "MUMDIA_NN_DROP_CONSTANT=0 but the raw handoff pre-dropped constant "
                    "column(s): %s" % pre_req[:5]
                )
        missing = [
            x for x in names
            if x not in _all_feats and not (_drop_const_on and x in _pre_dropped_set)
        ]
        if missing:
            raise ValueError(
                "MUMDIA_NN_FEATURES lists %d column(s) absent from the PIN, first few: %s"
                % (len(missing), missing[:5])
            )
        keepset = set(names)
        # Keep PIN order, so the selection is a projection and not a reordering.
        feat_cols = [c for c in _all_feats if c in keepset]
        if not feat_cols:
            raise ValueError("MUMDIA_NN_FEATURES resolved to an empty feature list")
        print(
            "nn_rescore_worker: feature subset active -- %d of %d features"
            % (len(feat_cols), len(_all_feats)),
            flush=True,
        )
    # Constant columns never train. Standardised to exactly 0 they contribute nothing to any
    # prediction, but their first-layer weights receive only Adam's L2 term and decay below
    # 1.2e-38 within a few thousand steps (measured census: about 10 columns x 128 units on
    # the six-run Astral pool). Every FMA on a subnormal operand then takes a microcode
    # assist on Intel cores, ~100x a normal one, which made a desktop rescore 6x slower than
    # the same pool on an EPYC. Dropping them here removes the source without touching the
    # arithmetic of anything else; the parquet footer identifies them, so nothing is read.
    if (IS_PQ or IS_RAW) and _drop_const_on:
        _const = (raw_constant_columns(RAW, feat_cols) if IS_RAW
                  else constant_columns(pin_path, feat_cols))
        if _const and len(_const) < len(feat_cols):
            _drop = set(_const)
            feat_cols = [c for c in feat_cols if c not in _drop]
        else:
            _const = []
        _all_dropped = (
            (_pre_dropped if keepset is None else [c for c in _pre_dropped if c in keepset])
            + _const
        )
        if _all_dropped:
            print(
                "nn_rescore_worker: dropped %d constant feature column(s): %s%s"
                % (len(_all_dropped), ", ".join(_all_dropped[:6]),
                   ", ..." if len(_all_dropped) > 6 else ""),
                flush=True,
            )
    nf = len(feat_cols)
    if nf == 0:
        raise ValueError("PIN contains no rescoring feature columns")
    # Cross-validation fold assignment.
    #
    # The engine writes a fold key per PIN row (`base_peptide_id`) and names the file in
    # MUMDIA_NN_FOLD_KEYS (for RawHandoff v2, `fold_key` is already stored in `meta.parquet`
    # and MUMDIA_NN_FOLD_KEYS is empty unless explicitly overridden). Use it when present:
    # a target and its paired decoy share base_peptide_id, so they land in the same fold.
    _is_raw_v2 = IS_RAW and int(RAW["version"]) == 2
    fold_keys = None
    _fk_path = os.environ.get("MUMDIA_NN_FOLD_KEYS", "")
    if _fk_path and os.path.exists(_fk_path):
        try:
            fold_keys = pq.read_table(_fk_path).column("fold_key").to_numpy()
        except Exception as exc:  # pragma: no cover - unreadable companion file
            print(
                "nn_rescore_worker: could not read MUMDIA_NN_FOLD_KEYS (%s: %s); "
                "falling back to the peptidoform hash, which does not pair a target "
                "with its decoy" % (_fk_path, exc),
                flush=True,
            )
            fold_keys = None
    if fold_keys is None and not _is_raw_v2:
        print(
            "nn_rescore_worker: no fold-key file; folding on the peptidoform hash, which "
            "does not place a target and its paired decoy in the same fold",
            flush=True,
        )

    _folds = None
    if not (IS_PQ or IS_RAW):
        fold_keys = fold_keys_for(fold_keys, FOLDS)
        _folds = lambda peptides, off=0: folds_for(peptides, fold_keys, FOLDS, off)

    mm_path = None
    # A raw handoff's metadata columns are the parquet beside its matrix, and the selected
    # features are positions in that matrix (None = all of them, in order).
    meta_path = RAW["metadata_file"] if IS_RAW else pin_path
    raw_idx = None
    if IS_RAW:
        _pos = {name: j for j, name in enumerate(RAW["features"])}
        _idx = [_pos[c] for c in feat_cols]
        if _idx != list(range(len(RAW["features"]))):
            raw_idx = np.asarray(_idx, dtype=np.intp)
    if IS_PQ or IS_RAW:
        # ---- Parquet or raw handoff: always-batched metadata, compact uint8 y / uint32 cids ----
        _pf = pq.ParquetFile(meta_path)
        n = int(_pf.metadata.num_rows)
        if fold_keys is not None:
            if len(fold_keys) < n:
                raise SystemExit(
                    "MUMDIA_NN_FOLD_KEYS has %d rows but the PIN needs at least %d "
                    "(rows %d..%d); the companion table does not belong to this PIN, and "
                    "folding on a truncated one would leave the tail unscored."
                    % (len(fold_keys), n, 0, n)
                )
            if len(fold_keys) > n:
                _fk_all = fold_keys_for(fold_keys, FOLDS)
                fold = (_fk_all[:n] % FOLDS).astype(np.int16)
                del _fk_all
            else:
                fold = _fold_keys_to_folds(fold_keys, FOLDS)
        y = np.empty(n, np.uint8)
        _b = None
        off = 0
        if _is_raw_v2:
            # RawHandoff v2: implicit candidate_id 0..n-1 and embedded `[Label, fold_key]`.
            cids = None
            if fold_keys is None:
                _fk = np.empty(n, np.uint32)
                for _b in _pf.iter_batches(batch_size=CHUNK, columns=["Label", "fold_key"]):
                    k = _b.num_rows
                    y[off:off + k] = _b.column("Label").to_numpy() == 1
                    _fk[off:off + k] = _b.column("fold_key").to_numpy()
                    off += k
                if off != n:
                    raise RuntimeError(f"metadata row mismatch: expected {n}, read {off}")
                del _b, _pf
                fold = _fold_keys_to_folds(_fk, FOLDS)
                del _fk
            else:
                for _b in _pf.iter_batches(batch_size=CHUNK, columns=["Label"]):
                    k = _b.num_rows
                    y[off:off + k] = _b.column("Label").to_numpy() == 1
                    off += k
                if off != n:
                    raise RuntimeError(f"metadata row mismatch: expected {n}, read {off}")
                del _b, _pf
        else:
            # Metadata columns first; they are small as long as they stay Arrow and stream
            # in CHUNK-row batches. Peptide is only needed when there is no fold-key table.
            _cols = ["SpecId", "Label"] + ([] if fold_keys is not None else ["Peptide"])
            cids = np.empty(n, np.uint32)
            if fold_keys is None:
                fold = np.empty(n, np.int16)
            for _b in _pf.iter_batches(batch_size=CHUNK, columns=_cols):
                k = _b.num_rows
                y[off:off + k] = _b.column("Label").to_numpy() == 1
                cids[off:off + k] = _row_ids(_b.column("SpecId"))
                if fold_keys is None:
                    fold[off:off + k] = _folds_arrow_peptides(_b.column("Peptide"), FOLDS)
                off += k
            if off != n:
                raise RuntimeError(f"metadata row mismatch: expected {n}, read {off}")
            del _b, _pf
        fold_keys = _folds = None
        _release_allocator_slack()
        workers, par_threads, par_sizing = resolve_parallel_plan(
            PARALLEL, N_SEEDS * FOLDS, torch.get_num_threads(),
            n, nf, FOLDS, PREGATHER_GB, DEVICE,
        )
        use_processes = workers > 1
        # A raw matrix the engine will not read again becomes the training matrix where it
        # lies, instead of being copied into a `.feat.mm` of the same size: half the disk
        # and one full write pass less. The engine deletes it, so it is not a leftover.
        in_place = (IS_RAW and RAW.get("in_place") is True and sys.byteorder == "little"
                    and (stream or use_processes))
        data_offset = 0
        all_nf = nf
        if in_place:
            RAW["matrix"], Xs = open_raw_in_place(RAW, nf)
            mm_path = os.path.abspath(RAW["features_file"])
            data_offset = int(Xs.offset)
            all_nf = int(RAW["matrix"].shape[1])
            print("nn_rescore_worker: standardising the raw matrix in place (%s); no "
                  ".feat.mm copy" % mm_path, flush=True)
        elif stream or use_processes:
            # On disk: the streaming backend's memmap, and under multi-process parallel
            # training the file the children map read-only instead of each copying the
            # matrix. Resolved absolutely, so a rescore launched from another directory
            # can create it.
            mm_path = os.path.abspath(out_path + ".feat.mm")
            _LEFTOVERS.append(mm_path)
            Xs = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, nf))
        else:
            Xs = np.empty((n, nf), np.float32)
        _did_standardise = False
        if in_place:
            s1, s2 = fill_raw_in_place(
                RAW["matrix"], raw_idx, n, CHUNK, Xs, int(RAW["row_group_rows"]),
                threads=LOAD_THREADS, initializer=_fp_thread_init,
                path=mm_path, data_offset=data_offset, stream=stream,
            )
            RAW.pop("matrix", None)
            if nf < all_nf:
                Xs = None
                truncate_raw_in_place(mm_path, data_offset, n, nf)
                Xs = np.memmap(mm_path, dtype=np.float32, mode="r+",
                               offset=data_offset, shape=(n, nf))
        elif IS_RAW:
            _avail = available_ram_bytes()
            _fused_raw = (
                isinstance(Xs, np.memmap)
                and (not _avail or int(n) * int(nf) * 4 > int(_avail))
            )
            if _fused_raw:
                s1, s2 = fill_and_standardise_raw_matrix_file(
                    RAW["features_file"], RAW["data_offset"], n, len(RAW["features"]),
                    raw_idx, CHUNK, Xs, int(RAW["row_group_rows"]),
                    threads=LOAD_THREADS, initializer=_fp_thread_init,
                    avail_bytes=_avail,
                )
                _did_standardise = True
            else:
                s1, s2 = fill_raw_matrix_file(
                    RAW["features_file"], RAW["data_offset"], n, len(RAW["features"]),
                    raw_idx, CHUNK, Xs, int(RAW["row_group_rows"]),
                    threads=LOAD_THREADS, initializer=_fp_thread_init,
                )
            RAW.pop("matrix", None)
        elif LOAD_THREADS == 0:
            s1, s2 = _fill_parquet_matrix_legacy(pin_path, feat_cols, n, CHUNK, Xs)
        else:
            s1, s2 = fill_parquet_matrix(
                pin_path, feat_cols, n, CHUNK, Xs, threads=LOAD_THREADS,
                read_ahead=READ_AHEAD, pre_buffer=PRE_BUFFER,
                initializer=_fp_thread_init,
            )
        # The decoded Arrow buffers are garbage now; hand them back before training
        # starts, or they stay in RSS for the whole run.
        _release_allocator_slack()
        if not _did_standardise:
            _ts = time.time()
            mean, std = moments_to_mean_std(s1, s2, n)
            standardise_matrix(Xs, mean, std, CHUNK, threads=LOAD_THREADS,
                               initializer=_fp_thread_init)
            _detail("load: standardise", time.time() - _ts)
    elif not stream:
        # ---- the tab-separated PIN, in memory ----
        pin = pd.read_csv(pin_path, sep=chr(9))
        y = (pin["Label"].to_numpy() == 1).astype(np.uint8)
        cids = np.array(
            [int(s.rsplit("_", 1)[-1]) for s in pin["SpecId"].astype(str)], np.uint32
        )
        fold = _folds(pin["Peptide"].tolist())
        X = np.nan_to_num(
            pin[feat_cols].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        del pin
        # Mean/std, the same transform as the parquet and streaming backends.
        #
        # This path used median/IQR while the other two used mean/std, so the same PSM
        # pool produced different scores depending on `rescore.handoff` and on which
        # side of MUMDIA_NN_STREAM_GB the matrix fell: a 3.99 GB PIN was standardised
        # one way and a 4.01 GB PIN the other, with nothing in the log to say which
        # (docs/31 F5). Converging on mean/std leaves the shipped default (parquet)
        # and every published benchmark unchanged, and only moves this legacy path.
        mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = X.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std == 0] = 1.0
        Xs = np.clip((X - mean) / std, -8, 8).astype(np.float32)
        del X
        n = len(y)
        workers, par_threads, par_sizing = resolve_parallel_plan(
            PARALLEL, N_SEEDS * FOLDS, torch.get_num_threads(),
            n, nf, FOLDS, PREGATHER_GB, DEVICE,
        )
        use_processes = workers > 1
        if use_processes:
            mm_path = os.path.abspath(out_path + ".feat.mm")
            _LEFTOVERS.append(mm_path)
            _mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=Xs.shape)
            _mm[:] = Xs
            Xs = _mm
            del _mm
    else:
        # ---- the tab-separated PIN, streamed into a memmap (mean/std, one text pass) ----
        with open(pin_path, "rb") as fh:
            n = sum(1 for _ in fh) - 1
        workers, par_threads, par_sizing = resolve_parallel_plan(
            PARALLEL, N_SEEDS * FOLDS, torch.get_num_threads(),
            n, nf, FOLDS, PREGATHER_GB, DEVICE,
        )
        use_processes = workers > 1
        mm_path = os.path.abspath(out_path + ".feat.mm")
        _LEFTOVERS.append(mm_path)
        Xs = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, nf))
        y = np.empty(n, np.uint8)
        cids = np.empty(n, np.uint32)
        fold = np.empty(n, np.int16)
        s1 = np.zeros(nf, np.float64)
        s2 = np.zeros(nf, np.float64)
        keep = set(["SpecId", "Label", "Peptide"] + feat_cols)
        off = 0
        for chunk in pd.read_csv(pin_path, sep=chr(9), usecols=lambda c: c in keep,
                                 chunksize=CHUNK):
            k = len(chunk)
            xf = np.nan_to_num(chunk[feat_cols].to_numpy(np.float32), nan=0.0, posinf=0.0,
                               neginf=0.0)
            Xs[off:off + k] = xf
            _accumulate_moments(xf, s1, s2)
            y[off:off + k] = (chunk["Label"].to_numpy() == 1).astype(np.uint8)
            cids[off:off + k] = [int(s.rsplit("_", 1)[-1]) for s in chunk["SpecId"].astype(str)]
            fold[off:off + k] = _folds(chunk["Peptide"].tolist(), off)
            off += k
        mean, std = moments_to_mean_std(s1, s2, n)
        # standardise the memmap in place, chunked (binary, sequential, low RAM)
        for i in range(0, n, CHUNK):
            Xs[i:i + CHUNK] = np.clip((Xs[i:i + CHUNK] - mean) / std, -8, 8)
        # Skip synchronous Xs.flush() (msync/FlushViewOfFile): `.feat.mm` is a temp memmap
        # deleted on exit, and in-process / spawned-child readers share the OS page cache.
    _t = _tick("1_pin_read_standardise", _t)
    fold_keys = _folds = None
    init_sample_limit = env_i("MUMDIA_NN_INIT_SAMPLE", 300000)
    print(f"nn_rescore_worker: device={DEVICE} backend={'stream' if stream else 'in-memory'} "
          f"pool={n} feats={nf}", flush=True)

    cfg = _TrainConfig(
        FOLDS=FOLDS, TRAIN_SUB=TRAIN_SUB, WARM=WARM, WARM_EPOCHS=WARM_EPOCHS,
        NEG_RATIO=NEG_RATIO, NEG_SELECT=NEG_SELECT, MARGIN_FRAC=MARGIN_FRAC, ITERS=ITERS,
        EPOCHS=EPOCHS, HIDDEN=HIDDEN, DROPOUT=DROPOUT, LR=LR, WD=WD, BATCH=BATCH,
        TRAIN_FDR=TRAIN_FDR, INIT_FDR_MAX=INIT_FDR_MAX, EARLY_STOP=EARLY_STOP,
        EARLY_STOP_TOL=EARLY_STOP_TOL, PREGATHER_GB=PREGATHER_GB, CLAMP_TINY=CLAMP_TINY,
        FINAL_POOL_SCORE=FINAL_POOL_SCORE, SELECT=SELECT, GATHER=GATHER, DEVICE=DEVICE,
        DEBUG_DENORMALS=DEBUG_DENORMALS, SCAN_THREADS=SCAN_THREADS,
        SCAN_ROWS_PER_THREAD=SCAN_ROWS_PER_THREAD, SCAN_MEM_BYTES=SCAN_MEM_BYTES,
        INIT_SAMPLE=init_sample_limit,
    )
    X = Xs
    side_paths = _LEFTOVERS
    run_fold = None
    by_task = None
    try:
        seeds = list(range(BASE_SEED, BASE_SEED + N_SEEDS))
        if use_processes:
            if not isinstance(X, np.memmap) or not mm_path:
                raise RuntimeError("MUMDIA_NN_PARALLEL needs the matrix in a memmap file")
            n_rows, n_cols = int(X.shape[0]), int(X.shape[1])
            # Where the matrix starts in its file: 0 for a `.feat.mm`, the `.npy` header's
            # length for a raw handoff standardised in place.
            mm_offset = int(X.offset)
            # Unmap in the parent BEFORE spawning children (skipping synchronous X.flush()
            # on the temp memmap: children read from the OS unified page cache). Dropping
            # both `Xs` and `X` releases the parent's mapping and RSS before children start.
            Xs = X = None
            _release_allocator_slack()
            _t = time.time()
            by_task = _train_in_processes(
                cfg, mm_path, mm_offset, n_rows, n_cols, out_path, stream, y, fold,
                feat_cols, seeds, FOLDS, workers, par_threads, par_sizing, side_paths,
                FLUSH_DENORMAL,
            )
            del y
            _t = _tick("6_parallel_folds_wall", _t)
        elif workers == 1:
            _log_parallel_plan(workers, par_threads, len(seeds), FOLDS, par_sizing,
                               in_process=True)
            # Match `_parallel_child_init` verbatim so workers==1 in-process produces
            # byte-identical scores to workers>1 even when MUMDIA_NN_PARALLEL_THREADS
            # differs from MUMDIA_NN_THREADS.
            if par_threads > 0:
                torch.set_num_threads(par_threads)
            cfg.SCAN_THREADS = max(1, min(int(cfg.SCAN_THREADS), par_threads))
            run_fold = _build_trainer(
                torch, cfg, X, stream, y, fold, feat_cols, keyed_shuffle=True,
            )
        else:
            run_fold = _build_trainer(torch, cfg, X, stream, y, fold, feat_cols)

        # Seed ensemble: for a single seed keep rank-normalised scores (bit-identical to
        # historical runs); for multi-seed ensembles average z-scored OOF logits so tail
        # separation is preserved rather than compressed to uniform ranks.
        acc = np.zeros(n, np.float64)
        last_seed = seeds[-1]
        for s in seeds:
            oof = np.zeros(n, np.float32)
            if use_processes:
                for f in range(FOLDS):
                    oof[fold == f] = by_task.pop((s, f))
                if s == last_seed:
                    del fold, by_task
                    _release_allocator_slack()
            else:
                if workers == 0:
                    np.random.seed(s)
                    torch.manual_seed(s)
                for f in range(FOLDS):
                    te_idx, te_scores = run_fold(s, f)
                    oof[te_idx] = te_scores
                if s == last_seed:
                    Xs = X = run_fold = None
                    del y, fold
                    _release_allocator_slack()
            if N_SEEDS > 1:
                mu = float(np.mean(oof))
                sd = max(float(np.std(oof)), 1e-6)
                acc += (oof.astype(np.float64) - mu) / sd
            else:
                _rank_average_norm_into(oof, acc)
            del oof
        if N_SEEDS > 1:
            acc /= N_SEEDS

        out_schema = pa.schema([
            ("candidate_id", pa.uint32()),
            ("score", pa.float64()),
            ("q_value", pa.float64()),
        ])
        out_step = max(1, min(int(CHUNK), 1_000_000))
        zeros_buf = np.zeros(min(out_step, max(1, n)), dtype=np.float64)
        if cids is not None and cids.dtype != np.uint32:
            cids = cids.astype(np.uint32, copy=False)
        with pq.ParquetWriter(out_path, out_schema) as writer:
            for i0 in range(0, n, out_step):
                i1 = min(n, i0 + out_step)
                k = i1 - i0
                cid_chunk = (
                    np.arange(i0, i1, dtype=np.uint32)
                    if cids is None
                    else cids[i0:i1]
                )
                batch = pa.table(
                    {
                        "candidate_id": pa.array(cid_chunk, type=pa.uint32()),
                        "score": pa.array(acc[i0:i1], type=pa.float64()),
                        "q_value": pa.array(zeros_buf[:k], type=pa.float64()),
                    },
                    schema=out_schema,
                )
                writer.write_table(batch)
        del zeros_buf, acc, cids
    finally:
        # Drop every reference to the memmap (the trainer's torch view included) before
        # removing its file: Windows refuses to delete a file that is still mapped. On an
        # error the traceback still references it; `_entry` retries once that is released.
        Xs = X = run_fold = None
        _remove_leftovers()
    _print_timers()
    print(f"nn_rescore_worker: {n} PSMs rescored (targets+decoys), {N_SEEDS} seed(s), "
          f"OOF at {FOLDS} folds, backend={'stream' if stream else 'in-memory'}", flush=True)


# Exit code for "nothing to train on": no feature, not even the loosened first selection,
# yields a single target at the training FDR. The engine reads this code and ranks by its
# prelim_score instead of failing the run (`rescore::NoTrainingSignal`).
NO_TRAINING_SIGNAL_EXIT = 3
NO_TRAINING_SIGNAL_TEXT = "selected no positive targets"


def _first_line_with(text, needle):
    """The line of `text` that contains `needle`, stripped; `text`'s last line otherwise."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return next((ln for ln in lines if needle in ln), lines[-1] if lines else "")


def _entry():
    """Run `main`, then remove this run's files even when it failed.

    The memmap and the parallel side arrays are useless once the worker exits. On an error
    the in-flight traceback's frames still reference the matrix, and Windows refuses to
    delete a mapped file, so the removal is retried here, outside the handler, after the
    traceback has been printed and released. Exit codes and the printed traceback are those
    of an uncaught exception.
    """
    code = None
    try:
        main()
    except SystemExit as exc:
        code = exc.code
    except BaseException as exc:  # noqa: BLE001 - reported below, then the worker exits nonzero
        if NO_TRAINING_SIGNAL_TEXT in str(exc):
            # Not a crash: the data give the classifier nothing to learn from. Said in one
            # line, without a traceback, and with the code the engine acts on.
            print(
                "nn_rescore_worker: no training signal: no feature separates targets from "
                "decoys at the training FDR, so no classifier can be trained "
                f"({_first_line_with(str(exc), NO_TRAINING_SIGNAL_TEXT)})",
                file=sys.stderr,
                flush=True,
            )
            # The full message as well (no traceback frames): for a parallel fold it carries
            # the child's own log, the rescans and the init feature, which say how close the
            # data came.
            print(str(exc), file=sys.stderr, flush=True)
            code = NO_TRAINING_SIGNAL_EXIT
        else:
            import traceback

            traceback.print_exc()
            code = 1
    _remove_leftovers()
    if code is not None:
        sys.exit(code)


if __name__ == "__main__":
    _entry()
