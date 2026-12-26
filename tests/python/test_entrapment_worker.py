"""Contract tests for `scripts/entrapment_worker.py` (Stage F, `entrapment`).

Skipped without scikit-learn. Selecting entrapment flips the engine's internal
`QMode` from `Decoy` to `Entrapment` (`rescore.rs:145`), so every q level (PSM,
per-run, peptide, protein group, precursor) is then computed against the
real-target-vs-spike-in null. The scores this worker returns are therefore the
input to the reported FDR, and the readback is validated with the same
exact/unique/finite rule as the other sidecars, keyed on `row_id`
(`rescore.rs:729-732`).
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import (
    SCRIPTS,
    assert_complete_finite_coverage,
    assert_engine_readable_parquet,
    importorskip_any,
    read_columns,
    run_worker,
    run_worker_ok,
)

N_REAL = 120
N_ENTRAP = 120
N_DECOY = 60
N_ROWS = N_REAL + N_ENTRAP + N_DECOY
N_FEATURES = 4
N_GROUPS = 30


@pytest.fixture(scope="module")
def sklearn_available():
    importorskip_any("sklearn", "the entrapment rescorer needs a usable scikit-learn")


def _build_input(path, with_row_id=True, n_entrap=N_ENTRAP, seed=0):
    """Write `entrapment_in.parquet` in the layout `rescore.rs:693-714` writes.

    `candidate_id` deliberately collides (two rows share each value), the way it
    does in a competed multi-run pool where it is the library index. Only
    `row_id` is unique, so a worker keying its output on `candidate_id` would
    lose half the rows.
    """
    n_rows = N_REAL + n_entrap + N_DECOY
    rng = np.random.default_rng(seed)
    is_entrapment = np.zeros(n_rows, dtype=np.int32)
    is_entrapment[N_REAL:N_REAL + n_entrap] = 1
    is_decoy = np.zeros(n_rows, dtype=np.int32)
    is_decoy[N_REAL + n_entrap:] = 1

    feats = rng.normal(0.0, 1.0, size=(n_rows, N_FEATURES))
    feats[:N_REAL, 0] += 3.0          # real targets separate from the spike-in
    feats[N_REAL + n_entrap:, 0] -= 1.0  # decoys sit below both

    cols = {
        "candidate_id": pa.array(
            np.arange(n_rows, dtype=np.uint32) % np.uint32(max(1, n_rows // 2)),
            pa.uint32(),
        ),
        "base_peptide_id": pa.array(
            np.arange(n_rows, dtype=np.uint32) % np.uint32(N_GROUPS), pa.uint32()
        ),
        "is_entrapment": pa.array(is_entrapment, pa.int32()),
        "is_decoy": pa.array(is_decoy, pa.int32()),
    }
    if with_row_id:
        cols = {"row_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
                **cols}
    for j in range(N_FEATURES):
        cols["feat_{}".format(j)] = pa.array(feats[:, j], pa.float64())
    pq.write_table(pa.table(cols), str(path), compression="snappy")
    return {
        "path": path,
        "n_rows": n_rows,
        "is_entrapment": is_entrapment.astype(bool),
        "is_decoy": is_decoy.astype(bool),
        "candidate_id": [int(x) for x in cols["candidate_id"].to_pylist()],
    }


def test_scores_every_row_including_decoys(sklearn_available, tmp_path):
    """Every input row must get exactly one finite score, decoys included.

    Decoys are excluded from training (`entrapment_worker.py:80-83`) but must
    still be SCORED, by the final model fit on all non-decoy PSMs. A NaN or a
    missing decoy row makes the Rust readback bail, and if it did not, the
    decoy population behind the reported q-values would be silently truncated.
    """
    spec = _build_input(tmp_path / "entrapment_in.parquet")
    out = tmp_path / "entrapment_out.parquet"
    run_worker_ok("entrapment_worker.py", spec["path"], out, 3)

    assert_complete_finite_coverage(
        out, spec["n_rows"], key="row_id", sidecar="entrapment_worker"
    )
    cols = read_columns(out)
    order = np.argsort([int(x) for x in cols["row_id"]])
    scores = np.asarray(cols["score"], dtype=float)[order]
    assert np.isfinite(scores[spec["is_decoy"]]).all(), "a decoy row was left NaN"


def test_row_id_not_candidate_id_is_the_readback_key(sklearn_available, tmp_path):
    """`candidate_id` must be echoed per row, never used to deduplicate.

    `candidate_id` is the library index and repeats across competed runs, so
    keying the score map on it collides and later runs overwrite earlier ones.
    The separate `row_id` exists for exactly that reason
    (`docs/13_sidecars.md`, "Row index vs candidate_id").
    """
    spec = _build_input(tmp_path / "entrapment_in.parquet")
    out = tmp_path / "entrapment_out.parquet"
    run_worker_ok("entrapment_worker.py", spec["path"], out, 3)

    cols = read_columns(out)
    assert len(set(spec["candidate_id"])) < spec["n_rows"], (
        "the fixture no longer contains colliding candidate_id values, so this "
        "test cannot detect a candidate_id-keyed output"
    )
    row_id = [int(x) for x in cols["row_id"]]
    echoed = dict(zip(row_id, (int(x) for x in cols["candidate_id"])))
    assert len(row_id) == spec["n_rows"]
    for i, cid in enumerate(spec["candidate_id"]):
        assert echoed[i] == cid, "candidate_id was not echoed for row {}".format(i)


def test_out_of_fold_scores_separate_real_targets_from_spike_ins(
    sklearn_available, tmp_path
):
    """Real targets must outscore the spike-in negatives.

    Higher is better everywhere in the engine, and `entrapment_q` compares real
    targets against the spike-in null. An inverted or flat score would report
    the entrapment population as the confident one, i.e. an FDR computed the
    wrong way round with no error anywhere.
    """
    spec = _build_input(tmp_path / "entrapment_in.parquet")
    out = tmp_path / "entrapment_out.parquet"
    run_worker_ok("entrapment_worker.py", spec["path"], out, 3)

    cols = read_columns(out)
    order = np.argsort([int(x) for x in cols["row_id"]])
    scores = np.asarray(cols["score"], dtype=float)[order]
    real = ~(spec["is_entrapment"] | spec["is_decoy"])
    assert scores[real].mean() > scores[spec["is_entrapment"]].mean()


def test_missing_row_id_falls_back_to_positional_index(sklearn_available, tmp_path):
    """An input without `row_id` must still be scored positionally.

    The worker keeps that fallback (`entrapment_worker.py:75`) so an older
    feature table remains readable. If the fallback disappeared, the run would
    fail on a KeyError inside the sidecar rather than on anything the caller
    can act on.
    """
    spec = _build_input(tmp_path / "no_row_id.parquet", with_row_id=False)
    out = tmp_path / "entrapment_out.parquet"
    run_worker_ok("entrapment_worker.py", spec["path"], out, 3)
    assert_complete_finite_coverage(
        out, spec["n_rows"], key="row_id", sidecar="entrapment_worker"
    )


def test_single_class_input_fails_instead_of_scoring(sklearn_available, tmp_path):
    """With no spike-in rows the worker must exit nonzero.

    Training real-target-vs-spike-in is impossible without both classes, and a
    worker that returned constants would give the engine a complete, finite
    output that passes every coverage check while `QMode::Entrapment` computes
    q-values against an empty null. The Rust side guards this too
    (`rescore.rs:218-234`), so both layers must keep refusing.
    """
    spec = _build_input(tmp_path / "targets_only.parquet", n_entrap=0)
    out = tmp_path / "out.parquet"
    rc, _, err = run_worker("entrapment_worker.py", spec["path"], out, 3)
    assert rc != 0
    assert "entrapment" in err.lower()
    assert not out.exists()


def test_a_single_class_training_fold_is_an_error_not_an_in_sample_fill(sklearn_available, tmp_path):
    """Two groups, one all real and one all entrapment: every training fold is
    single-class. The worker used to skip such folds and score their held-out rows
    with the final model trained on those very rows (docs/29 #3). It must refuse,
    naming the condition, rather than hand in-sample scores to the FDR estimate.
    """
    n_real, n_ent, n_dec = 40, 40, 10
    n_rows = n_real + n_ent + n_dec
    rng = np.random.default_rng(1)
    feats = rng.normal(0.0, 1.0, size=(n_rows, N_FEATURES))
    feats[:n_real, 0] += 3.0
    is_entrapment = np.zeros(n_rows, dtype=np.int32)
    is_entrapment[n_real:n_real + n_ent] = 1
    is_decoy = np.zeros(n_rows, dtype=np.int32)
    is_decoy[n_real + n_ent:] = 1
    # group 0 = every real target, group 1 = every entrapment PSM, group 2 = decoys.
    groups = np.concatenate([np.zeros(n_real), np.ones(n_ent), np.full(n_dec, 2)]).astype(np.uint32)
    cols = {
        "row_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
        "candidate_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
        "base_peptide_id": pa.array(groups, pa.uint32()),
        "is_entrapment": pa.array(is_entrapment, pa.int32()),
        "is_decoy": pa.array(is_decoy, pa.int32()),
    }
    for j in range(N_FEATURES):
        cols["feat_{}".format(j)] = pa.array(feats[:, j], pa.float64())
    inp = tmp_path / "entrapment_in.parquet"
    pq.write_table(pa.table(cols), str(inp), compression="snappy")
    out = tmp_path / "entrapment_out.parquet"

    rc, _, err = run_worker("entrapment_worker.py", inp, out, 2)
    assert rc != 0, "a single-class training fold must fail the worker"
    assert "single" in err and "class" in err, err
    assert not out.exists(), "no output may be written for a refused run"


def _load_worker():
    spec = importlib.util.spec_from_file_location(
        "mumdia_entrapment_worker", SCRIPTS / "entrapment_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_multi_rg_input(
    path,
    dtype=pa.float32(),
    row_group_size=37,
    n_real=N_REAL,
    n_entrap=N_ENTRAP,
    n_decoy=N_DECOY,
    seed=3,
):
    n_rows = n_real + n_entrap + n_decoy
    rng = np.random.default_rng(seed)
    is_entrapment = np.zeros(n_rows, dtype=np.int32)
    is_entrapment[n_real : n_real + n_entrap] = 1
    is_decoy = np.zeros(n_rows, dtype=np.int32)
    is_decoy[n_real + n_entrap :] = 1
    feats = rng.normal(0.0, 1.0, size=(n_rows, N_FEATURES))
    feats[:n_real, 0] += 3.0
    feats[n_real + n_entrap :, 0] -= 1.0
    np_dtype = np.float32 if dtype == pa.float32() else np.float64
    cols = {
        "row_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
        "candidate_id": pa.array(
            np.arange(n_rows, dtype=np.uint32) % np.uint32(max(1, n_rows // 2)),
            pa.uint32(),
        ),
        "base_peptide_id": pa.array(
            np.arange(n_rows, dtype=np.uint32) % np.uint32(N_GROUPS), pa.uint32()
        ),
        "is_entrapment": pa.array(is_entrapment, pa.int32()),
        "is_decoy": pa.array(is_decoy, pa.int32()),
    }
    for j in range(N_FEATURES):
        cols[f"feat_{j}"] = pa.array(feats[:, j].astype(np_dtype), dtype)
    tbl = pa.table(cols)
    pq.write_table(tbl, str(path), compression="snappy", row_group_size=row_group_size)
    return n_rows, is_decoy.astype(bool)


def _reference_scores(inp_path, worker, folds=3):
    from sklearn.model_selection import GroupKFold

    t = pq.read_table(str(inp_path)).to_pandas()
    meta = ["row_id", "candidate_id", "base_peptide_id", "is_entrapment", "is_decoy"]
    feat_cols = [c for c in t.columns if c not in meta]
    X = t[feat_cols].to_numpy(dtype=np.float64)
    grp = t["base_peptide_id"].to_numpy()
    is_ent = t["is_entrapment"].to_numpy() != 0
    is_dec = t["is_decoy"].to_numpy() != 0
    train = ~is_dec
    y = np.where(is_ent, 0, 1).astype(int)
    Xt, yt, gt = X[train], y[train], grp[train]
    idx = np.where(train)[0]
    k = max(2, min(folds, len(np.unique(gt))))
    scores = np.full(len(t), np.nan, dtype=np.float64)
    for tr, te in GroupKFold(n_splits=k).split(Xt, yt, gt):
        m = worker._new_model()
        m.fit(Xt[tr], yt[tr])
        scores[idx[te]] = m.predict_proba(Xt[te])[:, 1]
    dec_idx = np.where(is_dec)[0]
    if len(dec_idx):
        mf = worker._new_model()
        mf.fit(Xt, yt)
        scores[dec_idx] = mf.predict_proba(X[dec_idx])[:, 1]
    return scores


@pytest.mark.parametrize("model_kind", ["gbm", "nn"])
@pytest.mark.parametrize("arrow_dtype", [pa.float32(), pa.float64()])
def test_streaming_scores_bit_identical_to_reference_gbm_and_nn(
    sklearn_available, tmp_path, monkeypatch, model_kind, arrow_dtype
):
    worker = _load_worker()
    monkeypatch.setenv("MUMDIA_ENTRAPMENT_MODEL", model_kind)
    inp = tmp_path / f"in_{model_kind}_{arrow_dtype}.parquet"
    out = tmp_path / f"out_{model_kind}_{arrow_dtype}.parquet"
    n_rows, is_dec = _build_multi_rg_input(inp, dtype=arrow_dtype, row_group_size=37)

    # Confirm the fixture exercises 0-decoy RGs and decoy-only RGs.
    pf = pq.ParquetFile(str(inp))
    has_zero_dec = False
    has_only_dec = False
    off = 0
    for rg in range(pf.num_row_groups):
        k = pf.metadata.row_group(rg).num_rows
        d = is_dec[off : off + k]
        has_zero_dec |= not d.any()
        has_only_dec |= d.all()
        off += k
    assert has_zero_dec and has_only_dec

    ref = _reference_scores(inp, worker, folds=3)
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out), "3"])
    worker.main()

    got_tbl = assert_complete_finite_coverage(out, n_rows, key="row_id", sidecar="entrapment")
    got = got_tbl.column("score").combine_chunks().to_numpy(zero_copy_only=False)
    if model_kind == "gbm":
        assert np.array_equal(got, ref)
    else:
        # All non-decoy OOF rows are bit-identical. Streaming decoy scoring splits
        # decoys into per-RG batches (19/37/4 vs 60), which changes BLAS DGEMM
        # tiling in MLPClassifier.predict_proba by at most ~1 ULP (1.11e-16).
        assert np.array_equal(got[~is_dec], ref[~is_dec])
        assert np.allclose(got[is_dec], ref[is_dec], rtol=0.0, atol=1e-15)


def test_oversized_row_group_column_fallback_is_bit_identical(
    sklearn_available, tmp_path, monkeypatch
):
    worker = _load_worker()
    inp = tmp_path / "in.parquet"
    out_norm = tmp_path / "out_norm.parquet"
    out_fb = tmp_path / "out_fb.parquet"
    _build_multi_rg_input(inp, dtype=pa.float32(), row_group_size=37)

    monkeypatch.setenv("MUMDIA_ENTRAPMENT_MODEL", "gbm")
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out_norm), "3"])
    worker.main()

    monkeypatch.setattr(worker, "RG_MEM_CAP_BYTES", 1)
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out_fb), "3"])
    worker.main()

    s_norm = pq.read_table(str(out_norm)).column("score").combine_chunks().to_numpy()
    s_fb = pq.read_table(str(out_fb)).column("score").combine_chunks().to_numpy()
    assert np.array_equal(s_fb, s_norm)


def test_zero_decoys_skips_final_model_fit(sklearn_available, tmp_path, monkeypatch):
    worker = _load_worker()
    inp = tmp_path / "no_decoys.parquet"
    out = tmp_path / "out.parquet"
    n_rows, _ = _build_multi_rg_input(inp, dtype=pa.float32(), row_group_size=37, n_decoy=0)

    calls = []
    orig_new_model = worker._new_model

    def _spy():
        calls.append(1)
        return orig_new_model()

    monkeypatch.setattr(worker, "_new_model", _spy)
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out), "3"])
    worker.main()

    assert len(calls) == 3  # k=3 folds only; final mf.fit skipped
    assert_complete_finite_coverage(out, n_rows, key="row_id", sidecar="entrapment_worker")


def test_non_finite_in_decoy_row_and_arrow_null_refused(sklearn_available, tmp_path):
    # Case 1: NaN and inf strictly inside decoy rows.
    rng = np.random.default_rng(11)
    n_real, n_ent, n_dec = 20, 20, 10
    n_rows = n_real + n_ent + n_dec
    is_ent = np.zeros(n_rows, dtype=np.int32)
    is_ent[n_real : n_real + n_ent] = 1
    is_dec = np.zeros(n_rows, dtype=np.int32)
    is_dec[n_real + n_ent :] = 1
    feats = rng.normal(0.0, 1.0, size=(n_rows, N_FEATURES)).astype(np.float32)
    feats[n_real + n_ent + 1, 2] = np.nan
    feats[n_real + n_ent + 3, 2] = np.inf

    inp1 = tmp_path / "decoy_nan.parquet"
    out1 = tmp_path / "out1.parquet"
    cols1 = {
        "row_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
        "candidate_id": pa.array(np.arange(n_rows, dtype=np.uint32), pa.uint32()),
        "base_peptide_id": pa.array(np.arange(n_rows, dtype=np.uint32) % 10, pa.uint32()),
        "is_entrapment": pa.array(is_ent, pa.int32()),
        "is_decoy": pa.array(is_dec, pa.int32()),
        **{f"feat_{j}": pa.array(feats[:, j], pa.float32()) for j in range(N_FEATURES)},
    }
    pq.write_table(pa.table(cols1), str(inp1), compression="snappy", row_group_size=17)
    rc1, _, err1 = run_worker("entrapment_worker.py", inp1, out1, 3)
    assert rc1 != 0
    assert "2 non-finite feature value(s)" in err1
    assert "feat_2" in err1
    assert not out1.exists()

    # Case 2: Arrow null in a Float32 feature column.
    vals = [float(x) for x in rng.normal(0.0, 1.0, size=n_rows)]
    vals[5] = None
    inp2 = tmp_path / "arrow_null.parquet"
    out2 = tmp_path / "out2.parquet"
    cols2 = dict(cols1)
    cols2["feat_2"] = pa.array(rng.normal(0.0, 1.0, size=n_rows).astype(np.float32), pa.float32())
    cols2["feat_1"] = pa.array(vals, pa.float32())
    pq.write_table(pa.table(cols2), str(inp2), compression="snappy", row_group_size=17)
    rc2, _, err2 = run_worker("entrapment_worker.py", inp2, out2, 3)
    assert rc2 != 0
    assert "1 non-finite feature value(s)" in err2
    assert "feat_1" in err2
    assert not out2.exists()


def test_chunked_scoring_and_chunked_output_write(
    sklearn_available, tmp_path, monkeypatch
):
    worker = _load_worker()
    inp = tmp_path / "in.parquet"
    out_def = tmp_path / "out_def.parquet"
    out_chk = tmp_path / "out_chk.parquet"
    n_rows, _ = _build_multi_rg_input(inp, dtype=pa.float32(), row_group_size=37)

    monkeypatch.setenv("MUMDIA_ENTRAPMENT_MODEL", "gbm")
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out_def), "3"])
    worker.main()

    monkeypatch.setattr(worker, "SCORE_CHUNK", 23)
    monkeypatch.setattr(worker, "OUT_CHUNK_ROWS", 41)
    monkeypatch.setattr(sys, "argv", ["entrapment_worker.py", str(inp), str(out_chk), "3"])
    worker.main()

    assert_engine_readable_parquet(out_chk)
    pf = pq.ParquetFile(str(out_chk))
    assert pf.schema_arrow == pa.schema(
        [
            ("row_id", pa.uint32()),
            ("candidate_id", pa.uint32()),
            ("score", pa.float64()),
        ]
    )
    assert pf.num_row_groups == (n_rows + 40) // 41
    s_def = pq.read_table(str(out_def)).column("score").combine_chunks().to_numpy()
    s_chk = pf.read().column("score").combine_chunks().to_numpy()
    assert np.array_equal(s_chk, s_def)
