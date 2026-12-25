"""Contract tests for `scripts/mokapot_worker.py` (Stage F, `mokapot`).

Skipped without mokapot. Two contracts:

1. Complete out-of-fold coverage. `_oof_scores` merges mokapot's held-out
   target and decoy confidence tables and raises unless they cover the PIN rows
   exactly once with finite scores (`mokapot_worker.py:136-163`). There is
   deliberately no in-sample or fold-averaging fallback, because averaging all
   fold models over all rows is not out-of-fold (two of three folds trained on
   each row) and makes nominal q-values anti-conservative.
2. Model selection. `MUMDIA_RESCORE_MODEL` chooses the classifier, and the
   worker's default is logistic regression on every install, as the Docker image
   used to set by itself. A silently substituted model invalidates any A/B comparison and
   contradicts the rule that an explicitly requested external classifier must
   not become something else (`CLAUDE.md`, "FDR and sidecar rules").
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import (
    SCRIPTS,
    assert_complete_finite_coverage,
    assert_engine_readable_parquet,
    import_module_in_fresh_interpreter,
    importorskip_any,
    read_columns,
    run_worker,
    run_worker_ok,
    synthetic_psms,
    write_features_parquet,
    write_pin,
)

# mokapot's model is built with a hard-coded train_fdr of 0.01
# (`mokapot_worker.py:53`), so the pool has to be large enough for the
# semi-supervised step to find positives at 1%.
FAST_ENV = {
    "MUMDIA_RESCORE_MODEL": "logreg",
    "MUMDIA_BREW_ITERS": "2",
    "MUMDIA_MOKAPOT_WORKERS": "1",
    "MUMDIA_LR_MAX_ITER": "200",
    "PYTHONUTF8": "1",
}


@pytest.fixture(scope="module")
def mokapot_module():
    return importorskip_any("mokapot", "the mokapot rescorer needs a usable mokapot")


@pytest.fixture(scope="module")
def worker_module(mokapot_module):
    """Import `mokapot_worker.py` in-process to exercise `make_model` directly."""
    spec = importlib.util.spec_from_file_location(
        "mumdia_mokapot_worker", SCRIPTS / "mokapot_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def psms():
    return synthetic_psms(n_targets=600, n_decoys=600, n_features=5, seed=2)


def test_logreg_run_scores_every_pin_row_exactly_once(mokapot_module, psms, tmp_path):
    """Every PIN row must come back once, finite, from a held-out fold.

    The Rust caller validates exact, unique, finite coverage and bails
    otherwise (`rescore.rs:1046-1082`), so an incomplete confidence table costs
    the whole run under `rescore.strict = true`. The stdout line asserted here
    is the only place the out-of-fold branch announces itself, and there is no
    in-sample fallback behind it by design.
    """
    pin = write_pin(tmp_path / "rescore.pin", psms)
    out = tmp_path / "rescore_sidecar_out.parquet"
    stdout, _ = run_worker_ok("mokapot_worker.py", pin, out, env=FAST_ENV)
    assert "using complete out-of-fold confidence scores" in stdout
    assert "mokapot_worker[logreg]" in stdout, (
        "the worker did not report the requested model; a substituted "
        "classifier must never be silent"
    )
    assert_complete_finite_coverage(out, psms["n"], sidecar="mokapot_worker")

    cols = read_columns(out)
    assert np.allclose(np.asarray(cols["q_value"], dtype=float), 0.0), (
        "q_value must be written as zeros; the Rust caller computes q"
    )
    order = np.argsort([int(x) for x in cols["candidate_id"]])
    scores = np.asarray(cols["score"], dtype=float)[order]
    is_target = psms["labels"] == 1
    assert scores[is_target].mean() > scores[~is_target].mean(), (
        "targets do not outscore decoys, so the scores are not aligned to the "
        "input rows (candidate_id echoes the SpecId tail, i.e. the row index)"
    )


def test_rescore_model_env_selects_logistic_regression(worker_module, mokapot_module):
    """`MUMDIA_RESCORE_MODEL=logreg` must build a LogisticRegression.

    It is also the default, which the Rust caller relies on: it sets nothing. If
    this mapping breaks, a run configured for the fast convex path silently trains
    another model: different scores, different identification counts, and
    near-bit-exact reproducibility lost.
    """
    from sklearn.linear_model import LogisticRegression

    prior = os.environ.get("MUMDIA_RESCORE_MODEL")
    try:
        os.environ["MUMDIA_RESCORE_MODEL"] = "logreg"
        model = worker_module.make_model(mokapot_module)
        assert isinstance(model.estimator, LogisticRegression)
        for alias in ("logistic", "lr"):
            os.environ["MUMDIA_RESCORE_MODEL"] = alias
            assert isinstance(
                worker_module.make_model(mokapot_module).estimator, LogisticRegression
            ), "the documented alias {} no longer selects logreg".format(alias)
    finally:
        if prior is None:
            os.environ.pop("MUMDIA_RESCORE_MODEL", None)
        else:
            os.environ["MUMDIA_RESCORE_MODEL"] = prior


def test_default_and_percolator_models_are_unchanged(worker_module, mokapot_module):
    """The unset default is logistic regression on every install, `nn` the sklearn MLP,
    and `percolator` means mokapot's own `PercolatorModel`.

    `PercolatorModel` is mokapot's own grid-searched linear SVM, built as `brew` builds
    it for `model=None` but with the engine's training FDR. Confusing the two would make `classifier = mokapot` mean a
    different algorithm than every recorded benchmark used, while
    `psms_scored.parquet.report.json` still reports "mokapot".
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    prior = os.environ.get("MUMDIA_RESCORE_MODEL")
    try:
        os.environ.pop("MUMDIA_RESCORE_MODEL", None)
        assert isinstance(worker_module.make_model(mokapot_module).estimator,
                          LogisticRegression)
        os.environ["MUMDIA_RESCORE_MODEL"] = "nn"
        assert isinstance(worker_module.make_model(mokapot_module).estimator,
                          MLPClassifier)
        for alias in ("percolator", "linear", "svm"):
            os.environ["MUMDIA_RESCORE_MODEL"] = alias
            model = worker_module.make_model(mokapot_module)
            assert isinstance(model, mokapot_module.PercolatorModel)
            assert model.train_fdr == 0.01
    finally:
        if prior is None:
            os.environ.pop("MUMDIA_RESCORE_MODEL", None)
        else:
            os.environ["MUMDIA_RESCORE_MODEL"] = prior


def test_unknown_model_name_fails_loudly(mokapot_module, psms, tmp_path):
    """An unrecognised `MUMDIA_RESCORE_MODEL` must abort, not fall back.

    A typo that quietly resolved to the default would run a different
    classifier from the one the operator asked for, and the artifact report
    would still name `mokapot`, so the substitution would never be noticed.
    """
    pin = write_pin(tmp_path / "rescore.pin", psms)
    out = tmp_path / "out.parquet"
    env = dict(FAST_ENV)
    env["MUMDIA_RESCORE_MODEL"] = "randomforest"
    rc, _, err = run_worker("mokapot_worker.py", pin, out, env=env)
    assert rc != 0
    assert "MUMDIA_RESCORE_MODEL" in err
    assert not out.exists()


# ---------------------------------------------------------------------------
# Always-run unit tests (no mokapot / xgboost required)
# ---------------------------------------------------------------------------


def _load_worker_no_mokapot():
    spec = importlib.util.spec_from_file_location(
        "mumdia_mokapot_worker_nomk", SCRIPTS / "mokapot_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_raw_handoff(tmp_path, psms, version=2, stem="rescore"):
    n = psms["n"]
    feats = psms["features"].astype("<f4")
    npy_path = tmp_path / f"{stem}.features.f32.npy"
    meta_path = tmp_path / f"{stem}.meta.parquet"
    json_path = tmp_path / f"{stem}.features.raw.json"
    np.save(str(npy_path), feats, allow_pickle=False)
    if version == 2:
        meta_tbl = pa.table(
            {
                "Label": pa.array(psms["labels"].astype(np.int8), pa.int8()),
                "fold_key": pa.array(np.arange(n, dtype=np.uint32) % 37, pa.uint32()),
            }
        )
    else:
        meta_tbl = pa.table(
            {
                "SpecId": pa.array([f"psm_{i}" for i in range(n)], pa.string()),
                "Label": pa.array(psms["labels"].astype(np.int32), pa.int32()),
                "ScanNr": pa.array(np.arange(n, dtype=np.int32), pa.int32()),
                "ExpMass": pa.array(psms["precursor_mz"], pa.float64()),
                "CalcMass": pa.array(psms["precursor_mz"], pa.float64()),
                "Peptide": pa.array([f"-.{p}.-" for p in psms["peptidoform"]], pa.string()),
                "Proteins": pa.array(psms["protein"], pa.string()),
            }
        )
    pq.write_table(meta_tbl, str(meta_path), compression="snappy")
    desc = {
        "format": "mumdia-raw-f32",
        "version": version,
        "rows": n,
        "features": list(psms["feature_names"]),
        "features_file": npy_path.name,
        "metadata_file": meta_path.name,
        "row_group_rows": 128,
        "min": feats.min(axis=0).astype(float).tolist(),
        "max": feats.max(axis=0).astype(float).tolist(),
    }
    json_path.write_text(json.dumps(desc), encoding="utf-8")
    return json_path, npy_path


def test_import_defers_numpy_and_pyarrow_for_thread_pinning():
    """Heavy packages must not import at module scope, so thread env vars pin first."""
    rc, out, err = import_module_in_fresh_interpreter(
        "mokapot_worker.py",
        then=(
            "import sys\n"
            "for mod in ('numpy', 'pyarrow', 'pandas', 'sklearn', 'xgboost', 'mokapot'):\n"
            "    assert mod not in sys.modules, f'{mod} imported at module scope'\n"
        ),
    )
    assert rc == 0 and "MODULE_IMPORT_OK" in out, err


def test_resolve_workers_respects_xgb_and_memory_budget():
    wmod = _load_worker_no_mokapot()
    matrix_5m = 5_000_000 * 330 * 8  # 13.2 GB float64

    w, why = wmod._resolve_workers(3, 3, "xgb", 1024, 100 << 30)
    assert w == 1 and "xgb" in why
    w, why = wmod._resolve_workers(3, 3, "xgboost", 1024, 100 << 30)
    assert w == 1 and "xgb" in why

    # 50 GB free with 13.2 GB matrix -> headroom 36.8 GB, 1.5x = 19.8 GB -> 1 worker.
    w, why = wmod._resolve_workers(3, 3, "logreg", matrix_5m, 50_000_000_000)
    assert w == 1 and why is not None

    # 55 GB free -> headroom 41.8 GB // 19.8 GB -> 2 workers.
    w, why = wmod._resolve_workers(3, 3, "logreg", matrix_5m, 55_000_000_000)
    assert w == 2 and why is not None

    # requested > folds clamped to folds.
    w, why = wmod._resolve_workers(8, 3, "logreg", 1024, 100 << 30)
    assert w == 3 and why is None

    # Unknown free RAM -> min(requested, folds).
    w, why = wmod._resolve_workers(2, 5, "logreg", matrix_5m, None)
    assert w == 2 and why is None


def test_resolve_blas_threads_caps_to_physical_cores_and_omp():
    wmod = _load_worker_no_mokapot()
    total = wmod._resolve_total_threads(phys_cores=16, omp_env=None)
    assert total == 16
    assert wmod._resolve_blas_threads(3, total) == 5

    # Lower OMP_NUM_THREADS honored.
    assert wmod._resolve_total_threads(phys_cores=16, omp_env="6") == 6
    assert wmod._resolve_blas_threads(2, 6) == 3

    # Higher OMP_NUM_THREADS capped to physical cores.
    assert wmod._resolve_total_threads(phys_cores=16, omp_env="64") == 16

    # Floor >= 1.
    assert wmod._resolve_blas_threads(32, 4) == 1
    assert wmod._resolve_total_threads(phys_cores=1, omp_env="0") == 1


def test_make_model_xgb_uses_as_is_scaler_and_divided_n_jobs(monkeypatch):
    wmod = _load_worker_no_mokapot()

    class _FakeModel:
        def __init__(self, estimator, scaler=None, train_fdr=0.01, max_iter=10, rng=None):
            self.estimator = estimator
            self.scaler = scaler
            self.train_fdr = train_fdr
            self.max_iter = max_iter
            self.rng = rng

    class _FakeXGB:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_mokapot = types.SimpleNamespace(
        Model=_FakeModel,
        PercolatorModel=lambda train_fdr=0.01: types.SimpleNamespace(train_fdr=train_fdr),
    )
    fake_xgb = types.SimpleNamespace(XGBClassifier=_FakeXGB)
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)

    monkeypatch.setenv("MUMDIA_RESCORE_MODEL", "xgb")
    monkeypatch.setenv("MUMDIA_XGB_JOBS", "0")
    m = wmod.make_model(fake_mokapot, workers=3, total_threads=12)
    assert m.scaler == "as-is"
    assert m.estimator.kwargs["n_jobs"] == 4

    monkeypatch.setenv("MUMDIA_XGB_JOBS", "8")
    m2 = wmod.make_model(fake_mokapot, workers=2, total_threads=32)
    assert m2.scaler == "as-is"
    assert m2.estimator.kwargs["n_jobs"] == 4

    # Floor >= 1.
    m3 = wmod.make_model(fake_mokapot, workers=16, total_threads=32)
    assert m3.estimator.kwargs["n_jobs"] == 1

    # logreg and nn keep scaler=None.
    importorskip_any("sklearn", "need sklearn for logreg/nn make_model check")
    monkeypatch.setenv("MUMDIA_RESCORE_MODEL", "logreg")
    assert wmod.make_model(fake_mokapot).scaler is None
    monkeypatch.setenv("MUMDIA_RESCORE_MODEL", "nn")
    assert wmod.make_model(fake_mokapot).scaler is None


def test_align_oof_scores_dense_sorted_string_and_error_contracts():
    wmod = _load_worker_no_mokapot()

    # 1. Contiguous canonical psm_0..psm_{N-1} (dense fast path), shuffled ddf/tdf.
    pin_ids, pin_c = wmod._extract_specid_keys(np.array([f"psm_{i}" for i in range(6)]))
    assert pin_c
    ddf_ids, ddf_c = wmod._extract_specid_keys(np.array(["psm_5", "psm_1", "psm_3"]))
    tdf_ids, tdf_c = wmod._extract_specid_keys(np.array(["psm_4", "psm_0", "psm_2"]))
    cids, scores = wmod._align_oof_scores(
        pin_ids, pin_c,
        ddf_ids, ddf_c, np.array([0.5, 0.1, 0.3]),
        tdf_ids, tdf_c, np.array([0.4, 0.0, 0.2]),
    )
    assert cids.dtype == np.uint32
    assert np.array_equal(cids, np.arange(6, dtype=np.uint32))
    assert np.array_equal(scores, np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]))

    # 2. uint32 SpecId (Raw v2 dense path).
    u_pin, u_c = wmod._extract_specid_keys(np.arange(4, dtype=np.uint32))
    assert u_c
    cids_u, scores_u = wmod._align_oof_scores(
        u_pin, u_c,
        np.array([3, 1], dtype=np.int64), True, np.array([3.0, 1.0]),
        np.array([2, 0], dtype=np.int64), True, np.array([2.0, 0.0]),
    )
    assert np.array_equal(cids_u, np.arange(4, dtype=np.uint32))
    assert np.array_equal(scores_u, np.array([0.0, 1.0, 2.0, 3.0]))

    # 3. Sparse/shuffled canonical psm_* (sorted-ID fallback).
    s_pin, s_c = wmod._extract_specid_keys(np.array(["psm_10", "psm_2", "psm_7"]))
    assert s_c
    cids_s, scores_s = wmod._align_oof_scores(
        s_pin, s_c,
        np.array([7], dtype=np.int64), True, np.array([7.5]),
        np.array([2, 10], dtype=np.int64), True, np.array([2.5, 10.5]),
    )
    assert np.array_equal(cids_s, np.array([10, 2, 7], dtype=np.uint32))
    assert np.array_equal(scores_s, np.array([10.5, 2.5, 7.5]))

    # 4. Non-canonical colliding-suffix strings (full-string fallback).
    ns_pin, ns_c = wmod._extract_specid_keys(np.array(["runA_0", "runB_0", "runA_1"]))
    assert not ns_c
    ns_ddf, ns_dc = wmod._extract_specid_keys(np.array(["runB_0"]))
    ns_tdf, ns_tc = wmod._extract_specid_keys(np.array(["runA_1", "runA_0"]))
    cids_ns, scores_ns = wmod._align_oof_scores(
        ns_pin, ns_c,
        ns_ddf, ns_dc, np.array([20.0]),
        ns_tdf, ns_tc, np.array([30.0, 10.0]),
    )
    assert np.array_equal(cids_ns, np.array([0, 0, 1], dtype=np.uint32))
    assert np.array_equal(scores_ns, np.array([10.0, 20.0, 30.0]))

    # 5. Error contracts on dense fast path.
    p4 = np.arange(4, dtype=np.int64)
    # Missing SpecId
    with pytest.raises(RuntimeError):
        wmod._align_oof_scores(
            p4, True,
            np.array([0], dtype=np.int64), True, np.array([0.1]),
            np.array([1, 2], dtype=np.int64), True, np.array([0.2, 0.3]),
        )
    # Extra / out-of-range SpecId
    with pytest.raises(RuntimeError):
        wmod._align_oof_scores(
            p4, True,
            np.array([0, 4], dtype=np.int64), True, np.array([0.1, 0.4]),
            np.array([1, 2, 3], dtype=np.int64), True, np.array([0.2, 0.3, 0.5]),
        )
    # Duplicate within one table
    with pytest.raises(RuntimeError):
        wmod._align_oof_scores(
            p4, True,
            np.array([0, 0], dtype=np.int64), True, np.array([0.1, 0.2]),
            np.array([1, 2, 3], dtype=np.int64), True, np.array([0.2, 0.3, 0.4]),
        )
    # Duplicate across ddf and tdf
    with pytest.raises(RuntimeError):
        wmod._align_oof_scores(
            p4, True,
            np.array([0, 1], dtype=np.int64), True, np.array([0.1, 0.2]),
            np.array([1, 2, 3], dtype=np.int64), True, np.array([0.2, 0.3, 0.4]),
        )
    # Non-finite NaN and inf scores
    for bad_val in (np.nan, np.inf, -np.inf):
        with pytest.raises(RuntimeError, match="non-finite"):
            wmod._align_oof_scores(
                p4, True,
                np.array([0, 1], dtype=np.int64), True, np.array([0.1, bad_val]),
                np.array([2, 3], dtype=np.int64), True, np.array([0.3, 0.4]),
            )


def test_load_psm_dataset_parquet_and_raw_v1_v2_and_windows_unmap(tmp_path):
    wmod = _load_worker_no_mokapot()
    data = synthetic_psms(n_targets=20, n_decoys=20, n_features=5, seed=7)
    captured = {}

    class _FakeDataset:
        def __init__(self, **kwargs):
            captured.clear()
            captured.update(kwargs)

    fake_mokapot = types.SimpleNamespace(LinearPsmDataset=_FakeDataset, read_pin=None)

    def _assert_zero_copy_f32(df, feat_cols):
        # pandas BlockManager stores an (N, F) F-order array zero-copy as an
        # (F, N) C-order 2D block (its transpose is F-contiguous).
        f32_f_blocks = [
            blk
            for blk in df._mgr.blocks
            if blk.values.dtype == np.float32
            and blk.values.ndim == 2
            and (
                (blk.values.shape == (len(feat_cols), len(df)) and blk.values.flags.c_contiguous)
                or (blk.values.shape == (len(df), len(feat_cols)) and blk.values.flags.f_contiguous)
            )
        ]
        assert f32_f_blocks, "expected zero-copy F-order float32 feature block"
        assert df["Label"].dtype == bool
        assert captured["copy_data"] is False

    # Parquet handoff.
    pq_path = write_features_parquet(tmp_path / "rescore.features.parquet", data)
    wmod._load_psm_dataset(str(pq_path), fake_mokapot)
    df_pq = captured["psms"]
    _assert_zero_copy_f32(df_pq, data["feature_names"])
    assert df_pq["SpecId"].dtype == np.uint32
    assert captured["protein_column"] == "Proteins"
    assert captured["spectrum_columns"] == ["ScanNr", "ExpMass"]

    # Raw v1 handoff + Windows immediate unmap check.
    raw1, npy1 = _write_raw_handoff(tmp_path, data, version=1, stem="v1")
    wmod._load_psm_dataset(str(raw1), fake_mokapot)
    df_r1 = captured["psms"]
    _assert_zero_copy_f32(df_r1, data["feature_names"])
    assert df_r1["SpecId"].dtype == np.uint32
    assert captured["protein_column"] == "Proteins"
    assert captured["spectrum_columns"] == ["ScanNr", "ExpMass"]
    os.remove(npy1)
    assert not npy1.exists()

    # Raw v2 handoff + Windows immediate unmap check.
    raw2, npy2 = _write_raw_handoff(tmp_path, data, version=2, stem="v2")
    wmod._load_psm_dataset(str(raw2), fake_mokapot)
    df_r2 = captured["psms"]
    _assert_zero_copy_f32(df_r2, data["feature_names"])
    assert df_r2["SpecId"].dtype == np.uint32
    assert df_r2["Peptide"].dtype == np.uint32
    assert captured["protein_column"] is None
    assert captured["spectrum_columns"] == ["ScanNr"]
    os.remove(npy2)
    assert not npy2.exists()


def test_write_output_parquet_chunked_schema_and_codec(tmp_path):
    wmod = _load_worker_no_mokapot()
    out = tmp_path / "out.parquet"
    cids = np.arange(25, dtype=np.uint32)
    scores = np.linspace(-1.0, 3.0, 25, dtype=np.float64)
    wmod._write_output_parquet(str(out), cids, scores, chunk_rows=7)

    assert_engine_readable_parquet(out)
    assert not list(tmp_path.glob("*.tmp-*"))
    pf = pq.ParquetFile(str(out))
    assert pf.schema_arrow == pa.schema(
        [
            ("candidate_id", pa.uint32()),
            ("score", pa.float64()),
            ("q_value", pa.float64()),
        ]
    )
    assert pf.num_row_groups == 4  # 7 + 7 + 7 + 4
    tbl = pf.read()
    assert np.array_equal(tbl.column("candidate_id").combine_chunks().to_numpy(), cids)
    assert np.array_equal(tbl.column("score").combine_chunks().to_numpy(), scores)
    assert np.all(tbl.column("q_value").combine_chunks().to_numpy() == 0.0)


def test_parquet_and_raw_v2_handoffs_score_end_to_end(mokapot_module, psms, tmp_path):
    """End-to-end subprocess check for binary parquet and raw v2 handoffs."""
    pq_in = write_features_parquet(tmp_path / "rescore.features.parquet", psms)
    pq_out = tmp_path / "pq_out.parquet"
    stdout, _ = run_worker_ok("mokapot_worker.py", pq_in, pq_out, env=FAST_ENV)
    assert "using complete out-of-fold confidence scores" in stdout
    assert_complete_finite_coverage(pq_out, psms["n"], sidecar="mokapot_worker")
    cols = read_columns(pq_out)
    assert np.allclose(np.asarray(cols["q_value"], dtype=float), 0.0)
    order = np.argsort([int(x) for x in cols["candidate_id"]])
    scores = np.asarray(cols["score"], dtype=float)[order]
    is_target = psms["labels"] == 1
    assert scores[is_target].mean() > scores[~is_target].mean()

    raw_in, npy_path = _write_raw_handoff(tmp_path, psms, version=2, stem="e2e")
    raw_out = tmp_path / "raw_out.parquet"
    stdout_r, _ = run_worker_ok("mokapot_worker.py", raw_in, raw_out, env=FAST_ENV)
    assert "using complete out-of-fold confidence scores" in stdout_r
    assert_complete_finite_coverage(raw_out, psms["n"], sidecar="mokapot_worker")
    cols_r = read_columns(raw_out)
    assert np.allclose(np.asarray(cols_r["q_value"], dtype=float), 0.0)
    order_r = np.argsort([int(x) for x in cols_r["candidate_id"]])
    scores_r = np.asarray(cols_r["score"], dtype=float)[order_r]
    assert scores_r[is_target].mean() > scores_r[~is_target].mean()
    os.remove(npy_path)
    assert not npy_path.exists()
