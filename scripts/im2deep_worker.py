"""IM2Deep sidecar worker (the file contract in docs/13_sidecars.md).

Usage:
    python im2deep_worker.py <input.parquet> <output.parquet> [threads]

Input parquet columns:  id (uint32), peptidoform (ProForma string), charge (int32),
                        precursor_mz (float64)
Output parquet columns: id (uint32), ccs (float32, A^2), predicted_im (float64, 1/K0 in
                        V s cm^-2)

The single-conformer model, uncalibrated. Each (peptidoform, charge) gets one CCS, which is
converted to 1/K0 with IM2Deep's own Mason-Schamp conversion (N2) at the precursor m/z the
engine sends, so `mumdia_core::constants::im_to_ccs` inverts it to rounding. A value that is
not a finite positive 1/K0 stops the worker: the engine would refuse it anyway.

`threads` (optional, the engine passes its own thread count) sets torch's CPU pool, capped at
the physical cores available to the process, as the DeepLC workers cap theirs;
MUMDIA_IM2DEEP_THREAD_CAP=N sets the cap and 0 disables it.
"""
import os
import sys

# `im2deep` first, before numpy/pyarrow: it is torch-backed like DeepLC, and on Windows the
# other order aborts torch's DLL initialisation (see deeplc_worker.py). Load-bearing order.
import im2deep  # noqa: E402

# The engine's floor (`mumdia_core::constants::MIN_IM2DEEP_VERSION`), repeated here because
# the worker can be run by hand: 2.x is the `im2deep.predict` / `im2deep.ccs2im` API this
# worker calls.
_MIN_IM2DEEP = (2, 0, 0)

from _deeplc_common import require_version  # noqa: E402

require_version(im2deep, _MIN_IM2DEEP)

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402  (already loaded by im2deep; named here to size its thread pool)
from psm_utils import PSM, PSMList  # noqa: E402

from _lib_io import atomic_output  # noqa: E402
from _torch_threads import capped_threads, thread_cap  # noqa: E402

# Rows per `im2deep.predict` call: bounds the PSMList and feature-matrix memory.
_CHUNK = 200_000

OUT_SCHEMA = pa.schema(
    [
        ("id", pa.uint32()),
        ("ccs", pa.float32()),
        ("predicted_im", pa.float64()),
    ]
)


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    asked = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else 0
    cap, cap_why = thread_cap("MUMDIA_IM2DEEP_THREAD_CAP", "auto")
    base = asked if asked > 0 else torch.get_num_threads()
    use = capped_threads(base, cap)
    print("im2deep_worker: torch threads=%d (asked %s; cap %s: %s)"
          % (use, asked if asked > 0 else "torch default %d" % base,
             cap if cap > 0 else "none", cap_why), flush=True)

    # The prediction loop draws a progress bar; keep it out of a non-terminal log.
    os.environ.setdefault("TERM", "dumb")
    # `num_threads` is passed on to `torch.set_num_threads` inside IM2Deep.
    kwargs = {"batch_size": 4096, "num_threads": use}

    offset = 0
    with pq.ParquetFile(in_path) as pf:
        n_total = pf.metadata.num_rows
        with atomic_output(out_path) as tmp, pq.ParquetWriter(
            tmp, OUT_SCHEMA, compression="snappy"
        ) as writer:
            for batch in pf.iter_batches(
                batch_size=_CHUNK,
                columns=["id", "peptidoform", "charge", "precursor_mz"],
            ):
                n_batch = batch.num_rows
                if n_batch == 0:
                    del batch
                    continue
                ids_chunk = (
                    batch.column("id")
                    .to_numpy(zero_copy_only=False)
                    .astype(np.uint32, copy=False)
                )
                pforms_chunk = batch.column("peptidoform").to_pylist()
                # Keep int64 for exact dtype parity with im2deep.ccs2im (only 1.6 MB per 200k chunk).
                charges_chunk = (
                    batch.column("charge")
                    .to_numpy(zero_copy_only=False)
                    .astype(np.int64, copy=False)
                )
                mz_chunk = (
                    batch.column("precursor_mz")
                    .to_numpy(zero_copy_only=False)
                    .astype(np.float64, copy=False)
                )
                del batch
                psms = PSMList(
                    psm_list=[
                        PSM(peptidoform=f"{pf_s}/{z}", spectrum_id=str(i))
                        for i, pf_s, z in zip(
                            range(offset, offset + n_batch),
                            pforms_chunk,
                            charges_chunk.tolist(),
                        )
                    ]
                )
                del pforms_chunk
                ccs_chunk = np.asarray(
                    im2deep.predict(psms, predict_kwargs=kwargs), dtype=np.float64
                )
                del psms
                im_chunk = np.asarray(
                    im2deep.ccs2im(ccs_chunk, mz_chunk, charges_chunk), dtype=np.float64
                )
                bad = ~(np.isfinite(im_chunk) & (im_chunk > 0))
                if bad.any():
                    sys.exit(
                        f"im2deep_worker: {int(bad.sum())} predictions are not a finite positive 1/K0"
                    )
                del bad
                tbl_chunk = pa.table(
                    {
                        "id": pa.array(ids_chunk, pa.uint32()),
                        "ccs": pa.array(ccs_chunk.astype(np.float32, copy=False), pa.float32()),
                        "predicted_im": pa.array(im_chunk, pa.float64()),
                    },
                    schema=OUT_SCHEMA,
                )
                writer.write_table(tbl_chunk)
                del tbl_chunk, ccs_chunk, im_chunk, ids_chunk, mz_chunk, charges_chunk
                pa.default_memory_pool().release_unused()
                offset += n_batch
                print(f"im2deep_worker: {offset}/{n_total} precursors predicted", flush=True)
    pa.default_memory_pool().release_unused()
    print(f"im2deep_worker: {offset} precursors written", flush=True)


if __name__ == "__main__":
    main()
