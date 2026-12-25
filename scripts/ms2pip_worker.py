"""MS2PIP sidecar worker (the file contract in docs/13_sidecars.md).

Usage:
    python ms2pip_worker.py <input.parquet> <output.parquet> [model] [processes]

Input parquet columns:  id (uint32), peptidoform (ProForma string), charge (int)
Output parquet columns: id (uint32), ion_type (str 'b'/'y'), ordinal (int),
                        frag_charge (int, 1 or 2), intensity (float, linear)

Run with an env that has ms2pip + pyarrow. MS2PIP predicts b/y intensities in log2
space; converted to linear here (2**x - 0.001, clipped at 0). The `*ch2` models
(HCDch2, CIDch2) also predict the doubly charged series, which MS2PIP keys `b2`/`y2`;
those rows carry `frag_charge` 2. Every other model emits charge 1 only.

`processes` is the size of the MS2PIP worker pool. The engine passes its own thread
count; without the argument the historical cap of min(8, cpu_count) applies. On the
9.8M-peptidoform HYE library that cap left 24 of the 32 requested cores idle for the
whole prediction.

`MUMDIA_MODEL_DIR`, when set, moves MS2PIP's XGBoost model files (downloaded on first
use) from `~/.ms2pip` to `<MUMDIA_MODEL_DIR>/ms2pip`, for an account whose home
directory cannot hold them or must not be written (docs/14, "Where MuMDIA writes").

The output is assembled from numpy arrays per chunk rather than from four Python
lists appended one fragment at a time. At 9.8M peptidoforms the lists were about
300M appends and 13 GB of Python objects before the first byte was written. Each chunk
is written as soon as it is predicted, so the whole fragment table is never held.
"""
import collections
import contextlib
import multiprocessing
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from _lib_io import atomic_output, available_ram_bytes, pin_thread_env
from _torch_threads import physical_cores

ION_CODES = ("b", "y")
# Predictions that were not a finite float32 intensity and were written as 0 (absent).
NONFINITE = [0]
# MS2PIP result key -> (ion code, fragment charge), in output order.
SERIES = (("b", 0, 1), ("y", 1, 1), ("b2", 0, 2), ("y2", 1, 2))

_BLOCK_ELEMS = 1 << 20      # 1,048,576 raw fragments (~25 MB reusable staging; fits 10k *ch2 task in 1 block!)
_BLOCK_PRECS = 65_536       # max precursors tracked per block for zero-sentinel scatter
_ORD_LUT = np.arange(1, 257, dtype=np.int32)


def fragment_rows(results):
    """Flatten MS2PIP results into five aligned arrays: id, ion code, ordinal, fragment
    charge, intensity.

    `results` yields objects with `.psm.spectrum_id` (the row id as text) and
    `.predicted_intensity`, a dict series -> log2-intensity array, possibly None. Rows
    come out in the order the per-fragment loop produced them: per result, series b, y,
    then b2, y2 when the model emits them; ordinals ascending and 1-based; intensities
    are 2**x - 0.001 clipped at 0, computed in float64 and stored as float32. A value that
    is not finite as float32 (a NaN prediction, or one that overflows) is converted to 0
    and counted in `NONFINITE`: `np.clip` passes a NaN through. Exact `0.0` float32
    intensities are dropped after casting and non-finite replacement, emitting at most
    one sentinel per precursor with non-empty predictions: `(b, 1, 2, 0.0)` when `b2`/`y2`
    is present and no charge-2 row survived, or `(b, 1, 1, 0.0)` when charge-2 is absent,
    `b`/`y` is present, and no charge-1 row survived. A result with no predictions
    contributes no rows, and the engine then falls back to its native intensities for that
    candidate.
    """
    init_cap = (
        min(_BLOCK_ELEMS, max(256, len(results) * 64))
        if hasattr(results, "__len__")
        else 65_536
    )
    init_precs = (
        min(_BLOCK_PRECS, max(16, len(results)))
        if hasattr(results, "__len__")
        else 4_096
    )
    cap = init_cap
    prec_cap = init_precs
    raw_buf = np.empty(cap, dtype=np.float64)
    id_buf = np.empty(cap, dtype=np.uint32)
    ion_buf = np.empty(cap, dtype=np.int8)
    ord_buf = np.empty(cap, dtype=np.int32)
    chg_buf = np.empty(cap, dtype=np.int32)
    pidx_buf = np.empty(cap, dtype=np.int32)
    blk_rid = np.empty(prec_cap, dtype=np.uint32)
    blk_saw_z1 = np.empty(prec_cap, dtype=bool)
    blk_saw_z2 = np.empty(prec_cap, dtype=bool)

    cur = 0
    n_p = 0
    bad_cnt = 0
    p_ids, p_ions, p_ords, p_chgs, p_ints = [], [], [], [], []

    def _grow(new_cap, new_prec_cap):
        nonlocal cap, prec_cap, raw_buf, id_buf, ion_buf, ord_buf, chg_buf, pidx_buf
        nonlocal blk_rid, blk_saw_z1, blk_saw_z2
        if new_cap > cap:
            old_raw, old_id, old_ion = raw_buf, id_buf, ion_buf
            old_ord, old_chg, old_pidx = ord_buf, chg_buf, pidx_buf
            raw_buf = np.empty(new_cap, dtype=np.float64)
            id_buf = np.empty(new_cap, dtype=np.uint32)
            ion_buf = np.empty(new_cap, dtype=np.int8)
            ord_buf = np.empty(new_cap, dtype=np.int32)
            chg_buf = np.empty(new_cap, dtype=np.int32)
            pidx_buf = np.empty(new_cap, dtype=np.int32)
            if cur:
                raw_buf[:cur] = old_raw[:cur]
                id_buf[:cur] = old_id[:cur]
                ion_buf[:cur] = old_ion[:cur]
                ord_buf[:cur] = old_ord[:cur]
                chg_buf[:cur] = old_chg[:cur]
                pidx_buf[:cur] = old_pidx[:cur]
            cap = new_cap
        if new_prec_cap > prec_cap:
            old_rid, old_z1, old_z2 = blk_rid, blk_saw_z1, blk_saw_z2
            blk_rid = np.empty(new_prec_cap, dtype=np.uint32)
            blk_saw_z1 = np.empty(new_prec_cap, dtype=bool)
            blk_saw_z2 = np.empty(new_prec_cap, dtype=bool)
            if n_p:
                blk_rid[:n_p] = old_rid[:n_p]
                blk_saw_z1[:n_p] = old_z1[:n_p]
                blk_saw_z2[:n_p] = old_z2[:n_p]
            prec_cap = new_prec_cap

    def _flush():
        nonlocal cur, n_p, bad_cnt
        if cur == 0:
            return
        lin = np.clip(np.power(2.0, raw_buf[:cur]) - 0.001, 0.0, None).astype(np.float32)
        bad = ~np.isfinite(lin)
        if bad.any():
            bad_cnt += int(bad.sum())
            lin[bad] = 0.0
        keep = lin > 0.0
        has_z1 = np.zeros(n_p, dtype=bool)
        has_z2 = np.zeros(n_p, dtype=bool)
        if keep.any():
            p_k = pidx_buf[:cur][keep]
            c_k = chg_buf[:cur][keep]
            z1_m = c_k == 1
            has_z1[p_k[z1_m]] = True
            has_z2[p_k[~z1_m]] = True
            p_ids.append(id_buf[:cur][keep])
            p_ions.append(ion_buf[:cur][keep])
            p_ords.append(ord_buf[:cur][keep])
            p_chgs.append(c_k)
            p_ints.append(lin[keep])
        need_z2 = blk_rid[:n_p][blk_saw_z2[:n_p] & ~has_z2]
        if need_z2.size:
            p_ids.append(need_z2)
            p_ions.append(np.zeros(need_z2.size, dtype=np.int8))
            p_ords.append(np.ones(need_z2.size, dtype=np.int32))
            p_chgs.append(np.full(need_z2.size, 2, dtype=np.int32))
            p_ints.append(np.zeros(need_z2.size, dtype=np.float32))
        need_z1 = blk_rid[:n_p][(~blk_saw_z2[:n_p]) & blk_saw_z1[:n_p] & ~has_z1]
        if need_z1.size:
            p_ids.append(need_z1)
            p_ions.append(np.zeros(need_z1.size, dtype=np.int8))
            p_ords.append(np.ones(need_z1.size, dtype=np.int32))
            p_chgs.append(np.full(need_z1.size, 1, dtype=np.int32))
            p_ints.append(np.zeros(need_z1.size, dtype=np.float32))
        cur = 0
        n_p = 0

    ord_lut = _ORD_LUT
    with np.errstate(over="ignore", invalid="ignore"):
        for r in results:
            pred = r.predicted_intensity
            if not pred:
                continue
            active = []
            needed = 0
            saw_z1 = False
            saw_z2 = False
            for key, code, charge in SERIES:
                arr = pred.get(key)
                if arr is None:
                    continue
                if not isinstance(arr, np.ndarray) or arr.ndim != 1:
                    arr = np.asarray(arr, dtype=np.float64).ravel()
                n = arr.size
                if n == 0:
                    continue
                active.append((code, charge, arr, n))
                needed += n
                if charge == 1:
                    saw_z1 = True
                else:
                    saw_z2 = True
            if not active:
                continue
            need_elem_grow = cur + needed > cap
            need_prec_grow = n_p >= prec_cap
            if need_elem_grow or need_prec_grow:
                target_cap = (
                    min(_BLOCK_ELEMS, max(cap * 2, cur + needed))
                    if (need_elem_grow and cap < _BLOCK_ELEMS)
                    else cap
                )
                target_prec = (
                    min(_BLOCK_PRECS, max(prec_cap * 2, n_p + 1))
                    if (need_prec_grow and prec_cap < _BLOCK_PRECS)
                    else prec_cap
                )
                can_grow_elem = not need_elem_grow or (cur + needed <= target_cap)
                can_grow_prec = not need_prec_grow or (n_p < target_prec)
                if can_grow_elem and can_grow_prec:
                    _grow(target_cap, target_prec)
                else:
                    if cur > 0:
                        _flush()
                    if needed > cap or n_p >= prec_cap:
                        _grow(
                            max(cap * 2, needed) if needed > cap else cap,
                            max(prec_cap * 2, n_p + 1) if n_p >= prec_cap else prec_cap,
                        )
            rid = int(r.psm.spectrum_id)
            blk_rid[n_p] = rid
            blk_saw_z1[n_p] = saw_z1
            blk_saw_z2[n_p] = saw_z2
            for code, charge, arr, n in active:
                end = cur + n
                raw_buf[cur:end] = arr
                id_buf[cur:end] = rid
                ion_buf[cur:end] = code
                ord_buf[cur:end] = (
                    ord_lut[:n] if n <= ord_lut.size else np.arange(1, n + 1, dtype=np.int32)
                )
                chg_buf[cur:end] = charge
                pidx_buf[cur:end] = n_p
                cur = end
            n_p += 1
        _flush()

    if bad_cnt:
        NONFINITE[0] += bad_cnt
    if not p_ids:
        return (
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    if len(p_ids) == 1:
        return (p_ids[0], p_ions[0], p_ords[0], p_chgs[0], p_ints[0])
    return (
        np.concatenate(p_ids),
        np.concatenate(p_ions),
        np.concatenate(p_ords),
        np.concatenate(p_chgs),
        np.concatenate(p_ints),
    )


def to_table(ids, ions, ords, chgs, ints):
    """The five arrays as the arrow table the engine reads: plain utf8 `ion_type`, not a
    dictionary column, because `TableFile::str` accepts utf8 only."""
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
        }
    )


def model_dir(subdir):
    """`<MUMDIA_MODEL_DIR>/<subdir>` when MUMDIA_MODEL_DIR is set and not blank, else
    None: the predictor's own default location."""
    root = os.environ.get("MUMDIA_MODEL_DIR", "").strip()
    return os.path.join(root, subdir) if root else None


# Per-worker RAM budget (~0.6 GiB: XGBoost model + Python/numpy + 10k-row slice) and
# parent reserve (1 GiB). Caps tree RSS to ~4-9 GB even on 64-128 CPU servers (vs 56 GB).
MS2PIP_WORKER_RAM_BYTES = int(0.6 * (1 << 30))
MS2PIP_PARENT_RESERVE_BYTES = 1 << 30
MS2PIP_MAX_WORKERS = 32
MS2PIP_FALLBACK_MAX_WORKERS = 8

# Fixed bounded chunk sizes, completely decoupled from `workers` (eliminates the
# `5_000 * procs = 640_000` chunk explosion).
TASK_ROWS = 10_000
SINGLE_PROC_CHUNK_ROWS = 50_000
PROGRESS_STEP = 100_000

_UNSET = object()
_WORKER_STATE = {}


def plan_workers(asked_procs, phys_cores=None, avail_ram_bytes=_UNSET):
    """Return `(workers, core_budget)` bounded by physical cores and available RAM."""
    cpu = os.cpu_count() or 1
    if phys_cores is None:
        phys, _ = physical_cores()
        phys_cores = phys or cpu
    core_budget = max(1, min(max(1, int(asked_procs)), max(1, int(phys_cores))))
    if avail_ram_bytes is _UNSET:
        avail_ram_bytes = available_ram_bytes()
    if avail_ram_bytes is None:
        ram_workers = MS2PIP_FALLBACK_MAX_WORKERS
    else:
        usable = max(0, int(avail_ram_bytes) - MS2PIP_PARENT_RESERVE_BYTES)
        ram_workers = max(1, usable // MS2PIP_WORKER_RAM_BYTES)
    workers = max(1, min(core_budget, ram_workers, MS2PIP_MAX_WORKERS))
    return workers, core_budget


def _batch_to_task(batch):
    """Extract compact numpy arrays + string list from one Arrow RecordBatch."""
    ids = np.ascontiguousarray(
        batch.column("id").to_numpy(zero_copy_only=False), dtype=np.uint32
    )
    pforms = batch.column("peptidoform").to_pylist()
    charges = np.ascontiguousarray(
        batch.column("charge").to_numpy(zero_copy_only=False), dtype=np.int32
    )
    return ids, pforms, charges


def _ms2pip_worker_init(model, where):
    """Persistent worker initializer: pins BLAS/OpenMP=1 and imports MS2PIP once."""
    pin_thread_env(1)
    from psm_utils import PSM, PSMList
    from ms2pip import predict_batch

    _WORKER_STATE.clear()
    _WORKER_STATE["PSM"] = PSM
    _WORKER_STATE["PSMList"] = PSMList
    _WORKER_STATE["predict_batch"] = predict_batch
    _WORKER_STATE["model"] = model
    _WORKER_STATE["extra"] = {"model_dir": where} if where else {}


def _ms2pip_worker_predict(task):
    """Predict and flatten one bounded batch inside a persistent worker (`processes=1`)."""
    ids, pforms, charges = task
    PSM = _WORKER_STATE["PSM"]
    PSMList = _WORKER_STATE["PSMList"]
    predict_batch = _WORKER_STATE["predict_batch"]
    psms = PSMList(
        psm_list=[
            PSM(peptidoform=f"{pf}/{z}", spectrum_id=str(i))
            for i, pf, z in zip(ids.tolist(), pforms, charges.tolist())
        ]
    )
    results = predict_batch(
        psms,
        model=_WORKER_STATE["model"],
        processes=1,
        **_WORKER_STATE["extra"],
    )
    prev_nonfinite = NONFINITE[0]
    NONFINITE[0] = 0
    try:
        part = fragment_rows(results)
        n_bad = NONFINITE[0]
    finally:
        NONFINITE[0] = prev_nonfinite
    del psms, results
    return len(pforms), part, n_bad


def _create_ms2pip_pool(workers, model, where):
    """Create ONE persistent `spawn` pool (pinning BLAS/OpenMP=1 before spawn)."""
    pin_thread_env(1)
    ctx = multiprocessing.get_context("spawn")
    return ctx.Pool(
        processes=workers,
        initializer=_ms2pip_worker_init,
        initargs=(model, where),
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


def _iter_remaining(tail, batches):
    if tail is not None and tail.num_rows > 0:
        task = _batch_to_task(tail)
        del tail
        yield task
    else:
        del tail
    for b in batches:
        if b.num_rows == 0:
            del b
            continue
        task = _batch_to_task(b)
        del b
        yield task


def main():
    NONFINITE[0] = 0
    in_path, out_path = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "HCD"
    cpu = os.cpu_count() or 1
    asked_procs = max(1, int(sys.argv[4]) if len(sys.argv) > 4 else min(8, cpu))

    workers, core_budget = plan_workers(asked_procs)
    threads_per_worker = 1 if workers > 1 else max(1, min(core_budget, 8))
    pin_thread_env(threads_per_worker)

    from psm_utils import PSM, PSMList
    from ms2pip import predict_batch

    # Passed only when set, so MS2PIP keeps its own default (`~/.ms2pip`) otherwise.
    where = model_dir("ms2pip")
    extra = {"model_dir": where} if where else {}
    if where:
        print(f"ms2pip_worker: model files in {where} (MUMDIA_MODEL_DIR)", flush=True)

    n_rows = 0
    empty = to_table(*fragment_rows([]))
    with pq.ParquetFile(in_path) as pf:
        n_in = pf.metadata.num_rows
        use_pool = workers > 1 and n_in > TASK_ROWS
        exec_plan = (
            f"workers={workers} x threads=1"
            if use_pool
            else f"threads={threads_per_worker}"
        )
        print(
            f"ms2pip_worker: model={model} rows={n_in} ({exec_plan})",
            flush=True,
        )
        with atomic_output(out_path) as tmp, pq.ParquetWriter(
            tmp, empty.schema, compression="snappy"
        ) as writer:
            if use_pool:
                batch_iter = pf.iter_batches(
                    batch_size=TASK_ROWS, columns=["id", "peptidoform", "charge"]
                )
                first_batch = None
                for b in batch_iter:
                    if b.num_rows > 0:
                        first_batch = b
                        break
                done = 0
                next_log = PROGRESS_STEP
                if first_batch is not None:
                    # Predict one row in parent first: validates `model` and warms/downloads
                    # XGBoost files once without racing across `workers` children.
                    ids0, pforms0, charges0 = _batch_to_task(first_batch.slice(0, 1))
                    psms0 = PSMList(
                        psm_list=[
                            PSM(peptidoform=f"{pf_s}/{z}", spectrum_id=str(i))
                            for i, pf_s, z in zip(ids0.tolist(), pforms0, charges0.tolist())
                        ]
                    )
                    del ids0, pforms0, charges0
                    res0 = predict_batch(psms0, model=model, processes=1, **extra)
                    part0 = fragment_rows(res0)
                    del psms0, res0
                    if part0[0].size:
                        tbl = to_table(*part0)
                        writer.write_table(tbl)
                        n_rows += part0[0].size
                        del tbl
                    del part0
                    pa.default_memory_pool().release_unused()
                    done = 1

                    first_tail = first_batch.slice(1) if first_batch.num_rows > 1 else None
                    del first_batch
                    task_iter = _iter_remaining(first_tail, batch_iter)
                    first_tail = None

                    def _drain_one(async_res):
                        nonlocal n_rows, done, next_log
                        n_batch, part, n_bad = async_res.get()
                        NONFINITE[0] += n_bad
                        if part[0].size:
                            tbl = to_table(*part)
                            writer.write_table(tbl)
                            n_rows += part[0].size
                            del tbl
                        del part
                        pa.default_memory_pool().release_unused()
                        done += n_batch
                        if done >= next_log or done == n_in:
                            print(
                                f"ms2pip_worker: {done}/{n_in} peptidoforms predicted",
                                flush=True,
                            )
                            while next_log <= done:
                                next_log += PROGRESS_STEP

                    max_in_flight = max(2, 2 * workers)
                    pending = collections.deque()
                    # __main__ guard below makes the Windows 'spawn' start method safe for the pool.
                    with _managed_pool(_create_ms2pip_pool(workers, model, where)) as pool:
                        for task in task_iter:
                            pending.append(pool.apply_async(_ms2pip_worker_predict, (task,)))
                            del task
                            if len(pending) >= max_in_flight:
                                _drain_one(pending.popleft())
                        while pending:
                            _drain_one(pending.popleft())
            else:
                done = 0
                for batch in pf.iter_batches(
                    batch_size=SINGLE_PROC_CHUNK_ROWS,
                    columns=["id", "peptidoform", "charge"],
                ):
                    if batch.num_rows == 0:
                        del batch
                        continue
                    n_batch = batch.num_rows
                    ids, pforms, charges = _batch_to_task(batch)
                    del batch
                    psms = PSMList(
                        psm_list=[
                            PSM(peptidoform=f"{pf_s}/{z}", spectrum_id=str(i))
                            for i, pf_s, z in zip(ids.tolist(), pforms, charges.tolist())
                        ]
                    )
                    del ids, pforms, charges
                    results = predict_batch(psms, model=model, processes=1, **extra)
                    part = fragment_rows(results)
                    del psms, results
                    if part[0].size:
                        tbl = to_table(*part)
                        writer.write_table(tbl)
                        n_rows += part[0].size
                        del tbl
                    del part
                    pa.default_memory_pool().release_unused()
                    done += n_batch
                    print(
                        f"ms2pip_worker: {done}/{n_in} peptidoforms predicted",
                        flush=True,
                    )
            if n_rows == 0:
                # Nothing predicted: the table still carries the schema the engine reads.
                writer.write_table(empty)
    pa.default_memory_pool().release_unused()
    if NONFINITE[0]:
        print(f"ms2pip_worker: WARNING: {NONFINITE[0]} predicted intensities were not finite "
              "and were written as 0 (absent)", flush=True)
    print(f"ms2pip_worker: {n_in} peptidoforms -> {n_rows} fragment rows")


if __name__ == "__main__":
    main()
