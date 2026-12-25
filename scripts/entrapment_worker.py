"""Entrapment (spike-in negative) rescorer sidecar (docs/11_compete_rescore_fdr.md).

Usage:
    python entrapment_worker.py <input.parquet> <output.parquet> [folds]

Trains a gradient-boosted classifier that separates real target PSMs (positive)
from spike-in foreign-proteome PSMs (negative). The spike-in population, unlike
in-silico decoys, experiences the same chimeric DIA interference as real targets,
so it is an empirically valid negative set. Scores are produced OUT OF FOLD with
GroupKFold grouped by base peptide, so no peptide leaks between train and test
and the entrapment negatives are scored by a model that never saw them. Decoy
rows are scored by a final model fit on all non-decoy PSMs.

A training fold that holds a single class is an error, not a gap to fill: the
previous behaviour skipped such a fold and then scored its held-out rows with the
final model, which had been trained on those very rows, so the confidence estimate
downstream rested on in-sample scores (docs/29 #3).

Input columns: candidate_id, base_peptide_id, is_entrapment (0/1), is_decoy
(0/1), and one column per feature. Output columns: candidate_id, score. Run with
an env that has scikit-learn + pyarrow (py312_mumdia).
"""
import gc
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from _lib_io import atomic_output

META_COLS = ("row_id", "candidate_id", "base_peptide_id", "is_entrapment", "is_decoy")
RG_MEM_CAP_BYTES = 256 << 20
TILE_ROWS = 4096
SCORE_CHUNK = 200_000
OUT_CHUNK_ROWS = 2_000_000


def _new_model():
    # Classifier is env-switchable so the GBM-vs-NN comparison needs no code edit:
    #   MUMDIA_ENTRAPMENT_MODEL = gbm (default) | nn
    # Both train on the SAME real-target-vs-entrapment(human) negatives, so the NN
    # learns from empirically valid negatives (not in-silico decoys) - the regime
    # where a flexible model actually helps (AUC ~0.97 vs ~0.62 on decoys).
    kind = os.environ.get("MUMDIA_ENTRAPMENT_MODEL", "gbm").lower()
    if kind == "nn":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # StandardScaler is fit inside each fold's pipeline (no leakage). The MLP
        # needs standardized inputs; the 330-feature extended battery is on mixed
        # scales. predict_proba works through the pipeline.
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=0,
            ),
        )
    # Histogram-based GBM (default): fast and scales to hundreds of features (the
    # extended battery), unlike the exact GradientBoostingClassifier.
    # early_stopping=False removes the random validation split so a fixed
    # random_state is reproducible.
    return HistGradientBoostingClassifier(random_state=0, early_stopping=False)


def _col_to_numpy(col):
    """Convert an Arrow Column/ChunkedArray to numpy, turning nulls into NaN (PA 11+25)."""
    if pa.types.is_floating(col.type):
        return col.combine_chunks().to_numpy(zero_copy_only=False)
    if col.null_count > 0:
        return col.cast(pa.float64()).combine_chunks().to_numpy(zero_copy_only=False)
    return col.combine_chunks().to_numpy(zero_copy_only=False)


def _score_decoys_streaming(inp, feat_cols, is_dec, model, scores, chunk_rows=SCORE_CHUNK):
    """Score decoy rows row-group by row-group after training matrix `Xt` is dropped."""
    n_feats = len(feat_cols)
    chunk_rows = max(1, int(chunk_rows))
    with pq.ParquetFile(inp) as pf:
        row_off = 0
        for rg in range(pf.num_row_groups):
            rg_rows = int(pf.metadata.row_group(rg).num_rows)
            if rg_rows == 0:
                continue
            rg_dec_local = np.flatnonzero(is_dec[row_off : row_off + rg_rows])
            if rg_dec_local.size == 0:
                row_off += rg_rows
                continue
            if rg_rows * max(1, n_feats) * 4 <= RG_MEM_CAP_BYTES:
                rg_tbl = pf.read_row_group(rg, columns=feat_cols)
                col_arrays = [_col_to_numpy(rg_tbl.column(j)) for j in range(n_feats)]
                for s0 in range(0, rg_dec_local.size, chunk_rows):
                    sub = rg_dec_local[s0 : s0 + chunk_rows]
                    X_dec = np.empty((sub.size, n_feats), dtype=np.float64)
                    for j in range(n_feats):
                        X_dec[:, j] = col_arrays[j][sub]
                    scores[row_off + sub] = model.predict_proba(X_dec)[:, 1]
                    del X_dec
                del rg_tbl, col_arrays
                pa.default_memory_pool().release_unused()
            else:
                for s0 in range(0, rg_dec_local.size, chunk_rows):
                    sub = rg_dec_local[s0 : s0 + chunk_rows]
                    X_dec = np.empty((sub.size, n_feats), dtype=np.float64)
                    for j, col_name in enumerate(feat_cols):
                        col_tbl = pf.read_row_group(rg, columns=[col_name])
                        arr = _col_to_numpy(col_tbl.column(0))
                        X_dec[:, j] = arr[sub]
                        del col_tbl, arr
                        pa.default_memory_pool().release_unused()
                    scores[row_off + sub] = model.predict_proba(X_dec)[:, 1]
                    del X_dec
            row_off += rg_rows


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    folds = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    with pq.ParquetFile(inp) as pf:
        schema_names = pf.schema_arrow.names
        n_rows = int(pf.metadata.num_rows)
        meta_present = [c for c in META_COLS if c in schema_names]
        feat_cols = [c for c in schema_names if c not in META_COLS]
        n_feats = len(feat_cols)

        meta_tbl = pf.read(columns=meta_present)
        cid = _col_to_numpy(meta_tbl.column("candidate_id")).astype(np.uint32, copy=False)
        # Unique flat row id for collision-free score readback (candidate_id repeats
        # across competed runs). Fall back to positional index if absent.
        rid = (
            _col_to_numpy(meta_tbl.column("row_id")).astype(np.uint32, copy=False)
            if "row_id" in meta_present
            else np.arange(n_rows, dtype=np.uint32)
        )
        grp = _col_to_numpy(meta_tbl.column("base_peptide_id"))
        is_ent = _col_to_numpy(meta_tbl.column("is_entrapment")) != 0
        is_dec = _col_to_numpy(meta_tbl.column("is_decoy")) != 0
        del meta_tbl
        pa.default_memory_pool().release_unused()

        # y = 1 for real targets, 0 for entrapment; decoys excluded from training.
        train = ~is_dec
        idx = np.flatnonzero(train)
        n_train = int(idx.size)
        n_ent = int(is_ent.sum())
        n_real = int((train & ~is_ent).sum())
        yt = np.where(is_ent[train], 0, 1).astype(int)
        gt = grp[train]
        dec_idx = np.flatnonzero(is_dec)
        del grp, is_ent
        if dec_idx.size == 0:
            del is_dec

        # Stream finiteness validation across ALL rows (including decoys) while
        # materializing only non-decoy rows into C-contiguous float64 `Xt`.
        # The engine refuses a non-finite feature before it writes a handoff, so
        # one here is a corrupt table; scoring it as 0 would hide that.
        Xt = np.empty((n_train, n_feats), dtype=np.float64)
        bad_total = 0
        bad_cols = [False] * n_feats
        row_off = 0
        tr_off = 0
        for rg in range(pf.num_row_groups):
            rg_rows = int(pf.metadata.row_group(rg).num_rows)
            if rg_rows == 0:
                continue
            rg_tr_idx = np.flatnonzero(train[row_off : row_off + rg_rows])
            k_tr = int(rg_tr_idx.size)
            if rg_rows * max(1, n_feats) * 4 <= RG_MEM_CAP_BYTES:
                rg_tbl = pf.read_row_group(rg, columns=feat_cols)
                col_arrays = [_col_to_numpy(rg_tbl.column(j)) for j in range(n_feats)]
                for j, arr in enumerate(col_arrays):
                    finite = np.isfinite(arr)
                    if not bool(finite.all()):
                        bad_total += int(rg_rows - int(finite.sum()))
                        bad_cols[j] = True
                if k_tr > 0 and bad_total == 0:
                    for t0 in range(0, k_tr, TILE_ROWS):
                        t1 = min(k_tr, t0 + TILE_ROWS)
                        sub_idx = rg_tr_idx[t0:t1]
                        for j in range(n_feats):
                            Xt[tr_off + t0 : tr_off + t1, j] = col_arrays[j][sub_idx]
                del rg_tbl, col_arrays
                pa.default_memory_pool().release_unused()
            else:
                for j, col_name in enumerate(feat_cols):
                    col_tbl = pf.read_row_group(rg, columns=[col_name])
                    arr = _col_to_numpy(col_tbl.column(0))
                    for c0 in range(0, rg_rows, 1_000_000):
                        c1 = min(rg_rows, c0 + 1_000_000)
                        finite = np.isfinite(arr[c0:c1])
                        if not bool(finite.all()):
                            bad_total += int((c1 - c0) - int(finite.sum()))
                            bad_cols[j] = True
                    if k_tr > 0 and bad_total == 0:
                        Xt[tr_off : tr_off + k_tr, j] = arr[rg_tr_idx]
                    del col_tbl, arr
                    pa.default_memory_pool().release_unused()
            row_off += rg_rows
            tr_off += k_tr

    if bad_total > 0:
        cols = [c for c, b in zip(feat_cols, bad_cols) if b]
        raise SystemExit(
            f"entrapment_worker: {bad_total} non-finite feature value(s) in "
            f"{len(cols)} column(s), e.g. {', '.join(cols[:5])}"
        )

    if len(np.unique(yt)) < 2:
        raise SystemExit("entrapment_worker: need both real-target and entrapment PSMs to train")

    n_groups = len(np.unique(gt))
    k = max(2, min(folds, n_groups))

    scores = np.full(n_rows, np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=k)
    for fold_no, (tr, te) in enumerate(gkf.split(Xt, yt, gt)):
        classes = np.unique(yt[tr])
        if len(classes) < 2:
            raise SystemExit(
                f"entrapment_worker: training fold {fold_no + 1} of {k} holds a single "
                f"class ({'real targets' if classes[0] == 1 else 'entrapment'} only). Every "
                "training fold needs both real-target and entrapment PSMs: use more base "
                "peptides, fewer folds, or a larger spike-in library. Scoring the held-out "
                "rows with a model trained on them would inflate the entrapment FDR, so the "
                "worker refuses instead of filling the gap."
            )
        m = _new_model()
        m.fit(Xt[tr], yt[tr])
        for s0 in range(0, len(te), SCORE_CHUNK):
            te_sub = te[s0 : s0 + SCORE_CHUNK]
            scores[idx[te_sub]] = m.predict_proba(Xt[te_sub])[:, 1]
        del m

    # Every non-decoy row now carries an out-of-fold score; anything else is a fold
    # construction bug, not a data condition.
    gap = np.isnan(scores) & train
    if gap.any():
        raise SystemExit(
            f"entrapment_worker: {int(gap.sum())} non-decoy rows received no out-of-fold "
            "score; GroupKFold did not cover the training set"
        )
    del train, idx

    # Final model on all non-decoy PSMs scores the decoys, which took no part in
    # training and have no fold. Skip when there are no decoys to score.
    if len(dec_idx):
        mf = _new_model()
        mf.fit(Xt, yt)
        del Xt, yt, gt
        gc.collect()
        _score_decoys_streaming(
            inp, feat_cols, is_dec, mf, scores, chunk_rows=SCORE_CHUNK
        )
        del mf, is_dec, dec_idx
    else:
        del Xt, yt, gt, dec_idx

    out_schema = pa.schema(
        [
            ("row_id", pa.uint32()),
            ("candidate_id", pa.uint32()),
            ("score", pa.float64()),
        ]
    )
    chunk_rows = max(1, int(OUT_CHUNK_ROWS))
    with atomic_output(outp) as tmp:
        with pq.ParquetWriter(tmp, out_schema, compression="snappy") as writer:
            if n_rows == 0:
                writer.write_table(
                    pa.table(
                        {
                            "row_id": pa.array([], type=pa.uint32()),
                            "candidate_id": pa.array([], type=pa.uint32()),
                            "score": pa.array([], type=pa.float64()),
                        },
                        schema=out_schema,
                    )
                )
            else:
                for s0 in range(0, n_rows, chunk_rows):
                    s1 = min(n_rows, s0 + chunk_rows)
                    tbl = pa.table(
                        {
                            "row_id": pa.array(rid[s0:s1], type=pa.uint32()),
                            "candidate_id": pa.array(cid[s0:s1], type=pa.uint32()),
                            "score": pa.array(scores[s0:s1], type=pa.float64()),
                        },
                        schema=out_schema,
                    )
                    writer.write_table(tbl)
                    del tbl
                    pa.default_memory_pool().release_unused()
    print(
        f"entrapment_worker: {n_rows} PSMs scored, "
        f"{n_ent} entrapment negatives, {n_real} real positives, k={k}"
    )


if __name__ == "__main__":
    main()
