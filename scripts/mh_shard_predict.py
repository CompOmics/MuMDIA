"""Sharded, deduplicated multi-head DeepLC calibration of a very large precursor table.

  python mh_shard_predict.py uniq    <lib_precursors> <out_prefix> <n_shards>
  python mh_shard_predict.py fit     <seed_psms.parquet> <calibration.pkl>
                                     [--holdout F] [--q-train Q] [--threads T] [--heads N]
  python mh_shard_predict.py predict <shard.parquet> <seed_psms.parquet> <out_preds.parquet>
                                     --calibration calibration.pkl [--holdout F]
                                     [--q-train Q] [--threads T] [--heads N] [--limit K]
  python mh_shard_predict.py merge   <lib_precursors> <out_precursors> <preds.parquet> [...]

Reuses deeplc_finetune.py's reference builder, multi-head fit and calibrated prediction
call (imported from the script directory, or MUMDIA_SCRIPTS), so the merged table is what one
`deeplc_finetune.py --multihead` run writes, minus its single-process wall clock: the
unique DECOY_-stripped standard sequences are predicted once across all shards. A row-range
shard of an m/z-sorted table would predict every charge state separately (2.4x the work on
the 9-mer immunopeptidomics library).

Fit once with `fit` and pass the pickle to every `predict --calibration` (required): no
shard refits, and every shard transforms with the same calibration. A refit per shard
repeated the fit and could select another head at rank 80 if the shards predicted the
reference on different thread counts. `--q-train` must match `rt_im_train.q_train`
(default 0.01), and `--holdout` `rt_im_train.window_holdout_frac`. The engine shards the
same prediction itself under
`rt_im_train.deeplc_predict_shards`; this recipe streams the library by row group, which
is the reason to keep it for tables of 1e8 rows.
"""
import argparse
import json
import os
import sys
import time

# --- thread caps MUST be set before deeplc / numpy / torch import ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

# deeplc_finetune.py lives next to this script; MUMDIA_SCRIPTS points elsewhere when a
# different checkout of the worker should be used.
sys.path.insert(0, os.environ.get("MUMDIA_SCRIPTS", os.path.dirname(os.path.abspath(__file__))))

# `deeplc` before numpy/pyarrow in the two modes that run it: DeepLC is torch-backed, and on
# Windows the other order aborts torch's DLL initialisation (see deeplc_worker.py). `uniq`
# and `merge` run without DeepLC and must not need it.
if len(sys.argv) > 1 and sys.argv[1] in ("fit", "predict"):
    import deeplc  # noqa: F401

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# The worker's sequence rules, from the module it shares with the recipe: `uniq` runs
# without DeepLC, and importing the worker imports it.
from _deeplc_common import filter_standard_bases, library_bases  # noqa: E402
from _torch_threads import capped_threads, thread_cap  # noqa: E402


def uniq(lib, prefix, n):
    if n < 1:
        raise SystemExit("n_shards must be >= 1")
    t0 = time.time()
    parts = []
    pf = pq.ParquetFile(lib)
    try:
        n_rows = pf.metadata.num_rows
        for rg in range(pf.num_row_groups):
            col = library_bases(pf.read_row_group(rg, columns=["peptidoform"]).column(0))
            u = pc.unique(col)
            if isinstance(u, pa.ChunkedArray):
                u = u.combine_chunks()
            # large_string for the concatenation: the per-row-group uniques of a 200M-row
            # table add up past the 2 GiB `string` offset limit ("offset overflow while
            # concatenating arrays"); the sequences go to the shards as large_string too.
            parts.append(pc.cast(u, pa.large_string()))
    finally:
        if hasattr(pf, "close"):
            pf.close()
    allu = (pc.unique(pa.chunked_array(parts, type=pa.large_string()))
            if parts else pa.array([], pa.large_string()))
    del parts
    pa.default_memory_pool().release_unused()
    n_raw = len(allu)
    allu = filter_standard_bases(allu)
    n_u = len(allu)
    per = 0 if n_u == 0 else -(-n_u // n)
    for k in range(n):
        sl = allu.slice(k * per, per)
        pq.write_table(pa.table({"seq": sl}), f"{prefix}{k:02d}.parquet", compression="snappy")
    print(f"uniq: {n_rows} rows -> {n_raw} unique bases -> {n_u} standard, "
          f"{n} shards of <= {per} -> {prefix}NN.parquet in {time.time() - t0:.0f}s", flush=True)


def _fit(a, W, model):
    """The multi-head calibration from the seeds, as `deeplc_finetune.py --multihead` fits it."""
    args = argparse.Namespace(seed_path=a.seed, q_train=a.q_train, window_holdout_frac=a.holdout,
                              max_ref=0, multihead=a.heads)
    ref = W.build_reference(args)
    bounds = W.output_range_bounds([psm.retention_time for psm in ref])
    return W.fit_multihead(args, ref, model=model), len(ref), bounds


def fit(a):
    import pickle

    import deeplc_finetune as W  # deeplc itself was imported first, at module scope
    import torch

    cap, cap_why = thread_cap("MUMDIA_DEEPLC_THREAD_CAP", "auto")
    use_threads = capped_threads(a.threads, cap)
    torch.set_num_threads(use_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialized
    print(f"fit: torch threads={torch.get_num_threads()} (asked {a.threads}; "
          f"cap {cap if cap > 0 else 'none'}: {cap_why}; interop=1)", flush=True)
    model = W.load_base_model()
    cal, anchors, bounds = _fit(a, W, model)
    with open(a.out, "wb") as fh:
        pickle.dump(cal, fh, protocol=pickle.HIGHEST_PROTOCOL)
    record = W.multihead_record(cal, a.heads, anchors)
    record["output_range_bounds"] = None if bounds is None else [bounds[0], bounds[1]]
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(f"fit: {len(record['heads'] or [])} heads, best head {record['best_head']}, "
          f"{anchors} anchors -> {a.out}", flush=True)


def predict(a):
    import pickle

    import deeplc_finetune as W  # deeplc itself was imported first, at module scope
    import deeplc
    import torch

    cap, cap_why = thread_cap("MUMDIA_DEEPLC_THREAD_CAP", "auto")
    use_threads = capped_threads(a.threads, cap)
    torch.set_num_threads(use_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialized
    model = W.load_base_model()
    with open(a.calibration, "rb") as fh:
        cal = pickle.load(fh)
    print(f"calibration from {a.calibration} (fitted once, not refitted here)", flush=True)

    cal_meta_path = a.calibration + ".json"
    bounds = None
    have_bounds = False
    if os.path.exists(cal_meta_path):
        with open(cal_meta_path, encoding="utf-8") as fh:
            cal_meta = json.load(fh)
        if isinstance(cal_meta, dict) and "output_range_bounds" in cal_meta:
            raw_bounds = cal_meta["output_range_bounds"]
            bounds = None if raw_bounds is None else (float(raw_bounds[0]), float(raw_bounds[1]))
            have_bounds = True
    if not have_bounds:
        # The worker's output-range guard, on the anchors the calibration was fitted to (the
        # same reference `fit` builds), used when a legacy calibration has no persisted bounds.
        ref_args = argparse.Namespace(seed_path=a.seed, q_train=a.q_train,
                                      window_holdout_frac=a.holdout, max_ref=0, multihead=a.heads)
        anchor_rt = [psm.retention_time for psm in W.build_reference(ref_args)]
        bounds = W.output_range_bounds(anchor_rt)

    ref_t = W.ref_psms_for_transform(cal, None)
    out_schema = pa.schema([("seq", pa.large_string()), ("irt", pa.float32())])
    chunk = 100_000
    remaining = a.limit if a.limit > 0 else None
    t0 = time.time()
    total_pred = 0
    total_out = 0
    label = os.path.basename(a.shard)
    pf = pq.ParquetFile(a.shard)
    try:
        planned = pf.metadata.num_rows
        if remaining is not None:
            planned = min(planned, remaining)
        print(f"predicting {planned} sequences from {a.shard} "
              f"(torch threads={torch.get_num_threads()}; cap {cap if cap > 0 else 'none'}: "
              f"{cap_why}; interop=1)", flush=True)
        with pq.ParquetWriter(a.out, out_schema, compression="snappy") as writer, \
                W.quiet_deeplc_progress():
            for rb in pf.iter_batches(batch_size=chunk, columns=["seq"]):
                if remaining is not None:
                    if remaining <= 0:
                        break
                    if rb.num_rows > remaining:
                        rb = rb.slice(0, remaining)
                    remaining -= rb.num_rows
                if rb.num_rows == 0:
                    continue
                t1 = time.time()
                seq_col = rb.column(0)
                if not pa.types.is_large_string(seq_col.type):
                    seq_col = seq_col.cast(pa.large_string())
                batch = seq_col.to_pylist()
                p = np.asarray(
                    W.agg(deeplc.predict_and_calibrate(batch, psm_list_reference=ref_t,
                                                       calibration=cal, model=model)),
                    dtype=np.float64,
                )
                if len(p) != len(batch):
                    raise SystemExit(
                        f"DeepLC returned {len(p)} predictions for {len(batch)} sequences")
                if not p.flags.writeable:
                    p = p.copy()
                # Guard on float64 BEFORE float32 cast so extreme extrapolations (> 3.4e38)
                # are clamped to [lo, hi] instead of overflowing to +/-inf and being dropped
                # by merge().
                p_guarded, rec = W.guard_output_range(p, bounds, in_place=True)
                total_pred += rec["predicted"]
                total_out += rec["n_out_of_range"]
                p32 = p_guarded.astype(np.float32)
                writer.write_table(
                    pa.table({"seq": seq_col, "irt": pa.array(p32, pa.float32())},
                             schema=out_schema))
                rate = len(batch) / max(1e-9, time.time() - t1)
                print(f"  {total_pred}/{planned}  {rate:.0f}/s  "
                      f"ETA {(planned - total_pred) / rate / 60:.1f} min", flush=True)
                del batch, seq_col, p, p_guarded, p32
    finally:
        if hasattr(pf, "close"):
            pf.close()

    record = {
        "bounds": None if bounds is None else [bounds[0], bounds[1]],
        "n_out_of_range": total_out,
        "fraction": (total_out / total_pred) if total_pred else 0.0,
        "predicted": total_pred,
        "action": "clamped" if total_out else "none",
    }
    if total_out:
        print(f"[{label}] WARNING: {total_out} of {total_pred} calibrated predictions "
              f"({100.0 * record['fraction']:.3f}%) lay outside "
              f"[{bounds[0]:.1f}, {bounds[1]:.1f}] s, one anchor span beyond the anchors, "
              f"and were clamped to it", flush=True)
    with open(a.out + ".range.json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(f"wrote {total_pred} predictions -> {a.out} in {time.time() - t0:.0f}s", flush=True)


def merge(lib, out, preds):
    t0 = time.time()
    seq_parts, irt_parts = [], []
    for p in preds:
        t = pq.read_table(p, columns=["seq", "irt"])
        for c in t.column("seq").chunks:
            seq_parts.append(c if pa.types.is_large_string(c.type) else c.cast(pa.large_string()))
        ic = t.column("irt")
        if ic.type != pa.float32():
            ic = ic.cast(pa.float32())
        irt_parts.extend(ic.chunks)
        del t
    seq_arr = pa.chunked_array(seq_parts, type=pa.large_string())
    del seq_parts
    irt_col = (pa.chunked_array(irt_parts, type=pa.float32()).combine_chunks()
               if irt_parts else pa.array([], pa.float32()))
    del irt_parts
    irt = (irt_col.combine_chunks() if isinstance(irt_col, pa.ChunkedArray) else irt_col).to_numpy(zero_copy_only=False)
    if irt.dtype != np.float32:
        irt = irt.astype(np.float32, copy=False)
    # Keep `irt_col` referenced by `irt.base` (zero-copy when null_count == 0).
    pa.default_memory_pool().release_unused()
    if len(pc.unique(seq_arr)) != len(seq_arr):
        raise SystemExit("prediction shards overlap: a sequence was predicted twice")
    print(f"merge: {len(seq_arr)} predicted sequences indexed in {time.time() - t0:.0f}s", flush=True)
    rows = re = missing = 0
    pf = pq.ParquetFile(lib)
    try:
        irt_idx = pf.schema_arrow.get_field_index("predicted_irt")
        out_schema = pf.schema_arrow.set(irt_idx, pa.field("predicted_irt", pa.float32()))
        with pq.ParquetWriter(out, out_schema, compression="snappy") as w:
            for rg in range(pf.num_row_groups):
                rt = pf.read_row_group(rg)
                bases_ls = library_bases(rt.column("peptidoform")).cast(pa.large_string())
                try:
                    idx_col = pc.index_in(bases_ls, value_set=seq_arr)
                except (TypeError, pa.ArrowTypeError):
                    if not isinstance(seq_arr, pa.ChunkedArray):
                        raise
                    seq_arr = seq_arr.combine_chunks()
                    idx_col = pc.index_in(bases_ls, value_set=seq_arr)
                idx_arr = pc.fill_null(idx_col, pa.scalar(-1, idx_col.type))
                if isinstance(idx_arr, pa.ChunkedArray):
                    idx_arr = idx_arr.combine_chunks()
                pos = idx_arr.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                orig_np = rt.column(irt_idx).combine_chunks().to_numpy(zero_copy_only=False)
                new = np.array(orig_np, dtype=np.float32, copy=True)
                hit = np.flatnonzero(pos >= 0)
                vals = irt[pos[hit]]
                fin = np.isfinite(vals)
                new[hit[fin]] = vals[fin]
                re += int(fin.sum())
                missing += int(len(pos) - len(hit))
                rows += len(pos)
                w.write_table(rt.set_column(irt_idx, "predicted_irt", pa.array(new, pa.float32())))
                del rt, bases_ls, idx_col, idx_arr, pos, orig_np, new, hit, vals, fin
    finally:
        if hasattr(pf, "close"):
            pf.close()
    # The same fields deeplc_finetune.py writes, so `sidecar::warn_on_retained_imported`
    # and a reader of either file see one layout: rows whose sequence was never predicted
    # (non-standard residues) and rows whose prediction was not finite.
    summary = {"rows": rows, "repredicted": re, "retained_imported": rows - re,
               "retained_non_standard": missing, "retained_no_prediction": rows - re - missing,
               "model": "the base model calibrated over multiple heads (sharded)", "lib_in": lib, "lib_out": out}
    # The shards' output-range guard records (`predict`), summed.
    ranges = []
    for p in preds:
        rpath = p + ".range.json"
        if os.path.exists(rpath):
            with open(rpath, encoding="utf-8") as fh:
                ranges.append(json.load(fh))
    if ranges:
        n_out = sum(r["n_out_of_range"] for r in ranges)
        n_pred = sum(r["predicted"] for r in ranges)
        summary["output_range"] = {"bounds": ranges[0]["bounds"], "n_out_of_range": n_out,
                                   "fraction": (n_out / n_pred) if n_pred else 0.0,
                                   "predicted": n_pred,
                                   "action": "clamped" if n_out else "none"}
    with open(out + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"merge: rows={rows} repredicted={re} retained_imported={rows - re} -> {out} in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    u = sub.add_parser("uniq"); u.add_argument("lib"); u.add_argument("prefix"); u.add_argument("n", type=int)
    f = sub.add_parser("fit"); f.add_argument("seed"); f.add_argument("out")
    p = sub.add_parser("predict"); p.add_argument("shard"); p.add_argument("seed"); p.add_argument("out")
    p.add_argument("--calibration", required=True,
                   help="the calibration `fit` pickled; every shard transforms with it")
    p.add_argument("--limit", type=int, default=0)
    for q in (f, p):
        q.add_argument("--holdout", type=float, default=0.0)
        q.add_argument("--q-train", dest="q_train", type=float, default=0.01,
                       help="max spectrum_q of a seed anchor; must match rt_im_train.q_train")
        q.add_argument("--threads", type=int, default=16)
        q.add_argument("--heads", type=int, default=80)
    m = sub.add_parser("merge"); m.add_argument("lib"); m.add_argument("out"); m.add_argument("preds", nargs="+")
    a = ap.parse_args()
    if a.mode == "uniq":
        uniq(a.lib, a.prefix, a.n)
    elif a.mode == "fit":
        fit(a)
    elif a.mode == "predict":
        predict(a)
    else:
        merge(a.lib, a.out, a.preds)


if __name__ == "__main__":
    main()
