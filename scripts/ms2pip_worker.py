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
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from _lib_io import atomic_output

ION_CODES = ("b", "y")
# Predictions that were not a finite float32 intensity and were written as 0 (absent).
NONFINITE = [0]
# MS2PIP result key -> (ion code, fragment charge), in output order.
SERIES = (("b", 0, 1), ("y", 1, 1), ("b2", 0, 2), ("y2", 1, 2))


def fragment_rows(results):
    """Flatten MS2PIP results into five aligned arrays: id, ion code, ordinal, fragment
    charge, intensity.

    `results` yields objects with `.psm.spectrum_id` (the row id as text) and
    `.predicted_intensity`, a dict series -> log2-intensity array, possibly None. Rows
    come out in the order the per-fragment loop produced them: per result, series b, y,
    then b2, y2 when the model emits them; ordinals ascending and 1-based; intensities
    are 2**x - 0.001 clipped at 0, computed in float64 and stored as float32. A value that
    is not finite as float32 (a NaN prediction, or one that overflows) is written as 0, an
    absent fragment, and counted in `NONFINITE`: `np.clip` passes a NaN through. A result
    with no predictions contributes no rows, and the engine then falls back to its
    native intensities for that candidate.
    """
    ids, ions, ords, chgs, ints = [], [], [], [], []
    for r in results:
        pred = r.predicted_intensity
        if not pred:
            continue
        rid = int(r.psm.spectrum_id)
        for key, code, charge in SERIES:
            arr = pred.get(key)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=np.float64)
            if arr.size == 0:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                lin = np.clip(np.power(2.0, arr) - 0.001, 0.0, None).astype(np.float32)
            bad = ~np.isfinite(lin)
            if bad.any():
                NONFINITE[0] += int(bad.sum())
                lin[bad] = 0.0
            n = lin.size
            ids.append(np.full(n, rid, dtype=np.uint32))
            ions.append(np.full(n, code, dtype=np.int8))
            ords.append(np.arange(1, n + 1, dtype=np.int32))
            chgs.append(np.full(n, charge, dtype=np.int32))
            ints.append(lin)
    if not ids:
        return (
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    return (
        np.concatenate(ids),
        np.concatenate(ions),
        np.concatenate(ords),
        np.concatenate(chgs),
        np.concatenate(ints),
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


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "HCD"
    cpu = os.cpu_count() or 1
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else min(8, cpu)
    procs = max(1, min(procs, cpu))

    from psm_utils import PSM, PSMList
    from ms2pip import predict_batch

    # Kept as Arrow; each chunk's rows become Python objects only while it is predicted.
    tbl = pq.read_table(in_path, columns=["id", "peptidoform", "charge"])
    n_in = tbl.num_rows

    # Rows per predict_batch call. Each call starts one worker pool, so the chunk grows
    # with the pool (5k rows per process, 100k floor) to keep pool start-up a small part
    # of the work. It does not grow further because MS2PIP holds a chunk's results,
    # with their parsed peptidoforms, in the main process until the chunk is flattened:
    # 640k-row chunks peaked at 56 GB on the 9.8M-peptidoform HYE library.
    chunk = max(100_000, 5_000 * procs)
    # Passed only when set, so MS2PIP keeps its own default (`~/.ms2pip`) otherwise.
    where = model_dir("ms2pip")
    extra = {"model_dir": where} if where else {}
    if where:
        print(f"ms2pip_worker: model files in {where} (MUMDIA_MODEL_DIR)", flush=True)
    n_rows = 0
    empty = to_table(*fragment_rows([]))
    with atomic_output(out_path) as tmp, pq.ParquetWriter(
            tmp, empty.schema, compression="snappy") as writer:
        for start in range(0, n_in, chunk):
            end = min(start + chunk, n_in)
            rows = tbl.slice(start, end - start)
            # __main__ guard below makes the Windows 'spawn' start method safe for the pool.
            # MS2PIP predictions are deterministic regardless of the process count.
            psms = PSMList(
                psm_list=[
                    PSM(peptidoform=f"{pf}/{z}", spectrum_id=str(i))
                    for i, pf, z in zip(rows.column("id").to_pylist(),
                                        rows.column("peptidoform").to_pylist(),
                                        rows.column("charge").to_pylist())
                ]
            )
            results = predict_batch(psms, model=model, processes=procs, **extra)
            part = fragment_rows(results)
            if part[0].size:
                writer.write_table(to_table(*part))
            n_rows += part[0].size
            print(f"ms2pip_worker: {end}/{n_in} peptidoforms predicted", flush=True)
        if n_rows == 0:
            # Nothing predicted: the table still carries the schema the engine reads.
            writer.write_table(empty)
    if NONFINITE[0]:
        print(f"ms2pip_worker: WARNING: {NONFINITE[0]} predicted intensities were not finite "
              "and were written as 0 (absent)", flush=True)
    print(f"ms2pip_worker: {n_in} peptidoforms -> {n_rows} fragment rows")


if __name__ == "__main__":
    main()
