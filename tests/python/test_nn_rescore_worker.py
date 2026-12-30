"""Contract tests for `scripts/nn_rescore_worker.py` (Stage F, `nn_torch`).

Skipped without torch. The contract under test is the one `CLAUDE.md` states
and `align_sidecar_scores` (`rescore.rs:1046-1082`) enforces: every input row
gets exactly one finite out-of-fold score, the output row count equals the
input row count, and no row is silently dropped. Under the production default
`rescore.strict = true` a violation aborts the run; with strict off the
requested classifier is silently replaced by `native_tda`, which is worse,
because the artifact then reports a model nobody asked for.

The PSM pool is tiny and the `MUMDIA_NN_*` knobs are turned down so the whole
file runs in seconds. Scores from a retrained MLP are only approximately
reproducible (`docs/13_sidecars.md`, determinism), so nothing here asserts an
exact score; the assertions are coverage, finiteness, and the direction of
separation.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from conftest import (
    SCRIPTS,
    assert_complete_finite_coverage,
    importorskip_any,
    read_columns,
    run_worker,
    run_worker_ok,
    synthetic_psms,
    write_features_parquet,
    write_pin,
)

pytestmark = pytest.mark.usefixtures("scripts_dir")

# Small, deterministic, and far below the streaming threshold, so the backend
# is chosen by MUMDIA_NN_STREAM alone rather than by the size heuristic.
FAST_ENV = {
    "MUMDIA_NN_FOLDS": "2",
    "MUMDIA_NN_ITERS": "2",
    # ~10 minibatches per epoch on this pool. Far fewer gradient steps leave the
    # MLP at its random initialisation, where the sign of the separation is
    # arbitrary; the assertions below are about the contract, not about how few
    # steps the worker can survive.
    "MUMDIA_NN_EPOCHS": "40",
    "MUMDIA_NN_HIDDEN": "16,8",
    "MUMDIA_NN_BATCH": "64",
    "MUMDIA_NN_SEEDS": "1",
    "MUMDIA_NN_TRAIN_FDR": "0.05",
    "MUMDIA_NN_THREADS": "1",
    "MUMDIA_NN_DEVICE": "cpu",
    "MUMDIA_NN_FEATURES": "",
    "MUMDIA_NN_STREAM_GB": "64",
    "MUMDIA_NN_CHUNK": "128",
    "MUMDIA_NN_INIT_TOPK": "0",
    "PYTHONUTF8": "1",
}


@pytest.fixture(scope="module")
def torch_available():
    importorskip_any("torch", "nn_torch rescoring needs a usable torch")
    importorskip_any("pandas", "nn_rescore_worker reads the PIN with pandas")


@pytest.fixture(scope="module")
def psms():
    return synthetic_psms(n_targets=200, n_decoys=200, n_features=5, seed=0)


def _env(**overrides):
    env = dict(FAST_ENV)
    env.update({k: str(v) for k, v in overrides.items()})
    return env


def _assert_rescore_contract(out_path, psms, label):
    table = assert_complete_finite_coverage(out_path, psms["n"], sidecar=label)
    cols = read_columns(out_path)
    assert "q_value" in cols, "the sidecar must emit a q_value column"
    assert np.allclose(np.asarray(cols["q_value"], dtype=float), 0.0), (
        "q_value must be written as zeros; the Rust caller computes q itself "
        "(docs/13_sidecars.md), and a sidecar-computed q would be reported as "
        "the engine's own FDR"
    )
    # `candidate_id` echoes the SpecId tail, i.e. the flat row index, so score i
    # belongs to row i. If that mapping breaks, every PSM keeps another PSM's
    # score and the whole rescore is scrambled without any error.
    order = np.argsort([int(x) for x in cols["candidate_id"]])
    scores = np.asarray(cols["score"], dtype=float)[order]
    is_target = psms["labels"] == 1
    assert scores[is_target].mean() > scores[~is_target].mean(), (
        "targets do not outscore decoys, so the returned scores are not aligned "
        "to the input rows or carry no discrimination at all"
    )
    return table


def test_tsv_pin_scores_every_row_exactly_once(torch_available, psms, tmp_path):
    """Every PIN row must come back with exactly one finite score.

    A short, long, duplicated or non-finite output makes the Rust caller bail
    (`rescore.rs:1046-1082`). Under `rescore.strict = true`, the production
    default, that aborts the run after the whole search has already been paid
    for; under strict off it downgrades to `native_tda` and the artifact
    reports a classifier the user did not request.
    """
    pin = write_pin(tmp_path / "rescore.pin", psms)
    out = tmp_path / "rescore_sidecar_out.parquet"
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, out, env=_env(MUMDIA_NN_STREAM=0))
    assert "format=tsv" in stdout
    assert "backend=in-memory" in stdout
    _assert_rescore_contract(out, psms, "nn_rescore_worker[tsv]")


def test_parquet_handoff_scores_every_row_exactly_once(torch_available, psms, tmp_path):
    """The `rescore.handoff = parquet` table must satisfy the same contract.

    Parquet is accepted by this worker only (`rescore.rs:943-959`) and is the
    path used at experiment scale, where a 30 GB text PIN also forced the
    streaming backend. Column names and semantics are identical either way, so
    a divergence here means the two handoffs disagree about which row is which.
    """
    features = write_features_parquet(tmp_path / "rescore.features.parquet", psms)
    out = tmp_path / "rescore_sidecar_out.parquet"
    stdout, _ = run_worker_ok(
        "nn_rescore_worker.py", features, out, env=_env(MUMDIA_NN_STREAM=0)
    )
    assert "format=parquet" in stdout
    _assert_rescore_contract(out, psms, "nn_rescore_worker[parquet]")


def test_streaming_memmap_backend_scores_every_row_and_cleans_up(
    torch_available, psms, tmp_path
):
    """The disk-backed backend must cover every row and delete its memmap.

    The streaming backend is what makes an experiment-wide rescore tractable,
    and it is selected by a size cliff rather than a preference, so it runs
    unattended. A leftover `<out>.feat.mm` is not cosmetic: an orphaned worker
    holding that file made every later rescore fail on a path it did not own
    (`nn_rescore_worker.py:424-425, 719-722`).
    """
    pin = write_pin(tmp_path / "rescore.pin", psms)
    out = tmp_path / "rescore_sidecar_out.parquet"
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, out, env=_env(MUMDIA_NN_STREAM=1))
    assert "backend=stream(memmap)" in stdout
    _assert_rescore_contract(out, psms, "nn_rescore_worker[stream]")
    leftover = tmp_path / "rescore_sidecar_out.parquet.feat.mm"
    assert not leftover.exists(), "the streaming backend left its memmap behind"


def test_single_class_pin_fails_instead_of_scoring(torch_available, tmp_path):
    """A PIN with no decoys must exit nonzero rather than emit scores.

    Target-decoy competition is meaningless without both populations, and a
    worker that returned scores anyway would hand the engine a complete,
    finite, entirely uncalibrated output that passes every coverage check and
    produces a q-value column with no null behind it.
    """
    psms = synthetic_psms(n_targets=200, n_decoys=0, n_features=5, seed=1)
    pin = write_pin(tmp_path / "targets_only.pin", psms)
    out = tmp_path / "out.parquet"
    rc, _, err = run_worker(
        "nn_rescore_worker.py", pin, out, env=_env(MUMDIA_NN_STREAM=0)
    )
    assert rc != 0, "a single-class PIN was accepted"
    assert "targets and decoys" in err or "both targets and decoys" in err
    assert not out.exists(), "a failing worker still wrote an output table"


def test_unknown_feature_subset_fails_before_training(torch_available, psms, tmp_path):
    """`MUMDIA_NN_FEATURES` naming an absent column must abort immediately.

    The subset is applied before either backend reads the PIN, so a typo would
    otherwise silently rescore on fewer features than intended and quietly
    change the identification count of a benchmark arm.
    """
    pin = write_pin(tmp_path / "rescore.pin", psms)
    out = tmp_path / "out.parquet"
    rc, _, err = run_worker(
        "nn_rescore_worker.py", pin, out,
        env=_env(MUMDIA_NN_STREAM=0, MUMDIA_NN_FEATURES="feat_0,not_a_feature"),
    )
    assert rc != 0
    assert "MUMDIA_NN_FEATURES" in err


def _import_worker():
    """Import `nn_rescore_worker` as a module, for the helpers that need no torch.

    The worker imports torch lazily inside `main`, so the module itself loads with
    numpy and pyarrow alone. That keeps this test running in CI, where the rest of
    this file skips.
    """
    import importlib.util
    import pathlib

    importorskip_any("numpy", "folds_for returns a numpy array")
    scripts = pathlib.Path(__file__).resolve().parents[2] / "scripts"
    path = scripts / "nn_rescore_worker.py"
    # The worker imports `_torch_threads` from its own directory, which Python puts on
    # `sys.path` only when it runs the file as a script.
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("nn_rescore_worker_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_fold_keys_pair_a_target_with_its_decoy():
    """A target and its paired decoy must share a CV fold.

    `docs/11` states this worker uses "the same CV-fold scheme" as `percolator_lite`,
    which keys on `base_peptide_id`. It did not: the fold came from
    `md5(strip_pep(Peptide))`, and `strip_pep` leaves the `DECOY_` marker in place, so
    `DECOY_PEPTIDE` and `PEPTIDE` hashed apart. Stripping the marker would only have
    fixed a shift-decoy library; a reverse decoy's peptidoform is the reversed sequence,
    so no string derived from it can reach its target. The engine now writes
    `base_peptide_id` per row and names the file in `MUMDIA_NN_FOLD_KEYS`.
    """
    w = _import_worker()
    np = pytest.importorskip("numpy")

    # Rows 0 and 1 are a target and its REVERSE decoy: different sequences, one
    # base_peptide_id. Row 2 is an unrelated peptide.
    keys = np.array([7, 7, 9], dtype=np.uint32)
    peptides = ["-.PEPTIDEK.-", "-.DECOY_KEDITPEP.-", "-.SAMPLER.-"]

    folds = w.folds_for(peptides, keys, 3)
    assert folds[0] == folds[1], (
        "a target and its paired decoy must train in the same fold, else the model "
        "sees one of the pair while scoring the other"
    )
    assert len(folds) == 3
    assert folds.dtype == np.int16

    # The hashed fallback is what the fold-key file exists to replace: it splits the
    # pair. Asserted so the regression is visible if the file is ever dropped.
    hashed = w.folds_for(peptides, None, 3)
    assert hashed[0] != hashed[1]


def test_a_short_fold_key_file_is_refused_rather_than_leaving_rows_unfolded():
    """A fold-key companion shorter than the PIN must stop the run.

    Numpy slicing past the end returns a SHORT array instead of raising, and a short
    `fold` puts the tail rows in no fold at all: `np.where(fold == f)` cannot reach
    them, they are never scored, and they keep the zero initialiser, which the final
    rank-normalisation turns into a plausible tied mid-rank score. The Rust caller's
    completeness contract is satisfied by that, so `rescore.strict` does not catch it
    either (docs/31 F5).
    """
    w = _import_worker()
    np = pytest.importorskip("numpy")

    keys = np.arange(6, dtype=np.uint32)
    peptides = [f"p{i}" for i in range(10)]
    with pytest.raises(SystemExit) as exc:
        w.folds_for(peptides, keys, 3)
    assert "MUMDIA_NN_FOLD_KEYS" in str(exc.value)
    # A companion that covers the rows is unaffected, at an offset too.
    full = np.arange(10, dtype=np.uint32)
    assert len(w.folds_for(peptides, full, 3)) == 10
    assert len(w.folds_for(peptides[7:], full, 3, off=7)) == 3
    with pytest.raises(SystemExit):
        w.folds_for(peptides[7:], keys, 3, off=7)


def test_fold_keys_respect_the_streaming_row_offset():
    """The chunked backend passes a flat row offset; the keys must be sliced by it.

    Without the offset the streaming backend would fold every chunk as if it started
    at row 0, so the same PSM would land in a different fold depending on which
    backend the size heuristic chose.
    """
    w = _import_worker()
    np = pytest.importorskip("numpy")

    keys = np.arange(10, dtype=np.uint32)
    whole = w.folds_for([f"p{i}" for i in range(10)], keys, 3)
    chunk = w.folds_for([f"p{i}" for i in range(4, 7)], keys, 3, off=4)
    assert list(chunk) == list(whole[4:7])


# ------------------------------------------------- streaming threshold from free memory

def _load_nn_worker():
    import importlib.util

    from conftest import SCRIPTS

    spec = importlib.util.spec_from_file_location(
        "mumdia_nn_worker_threshold", SCRIPTS / "nn_rescore_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stream_threshold_is_sized_from_free_memory_and_never_below_the_old_default():
    """The fixed 4 GB was wrong at both ends; the replacement may only ever raise it.

    What prompted this: a 4.52 GiB feature matrix on a 96 GiB machine crossed the fixed
    threshold by 13% and took the disk-backed memmap, costing 166 minutes against roughly
    20 in memory. Sizing from free memory fixes that without making a small machine
    stream LESS eagerly than it does today, which is why the historical default is a
    floor rather than a starting point.
    """
    m = _load_nn_worker()

    # The helper reads the real machine, so the size-dependent behaviour is exercised
    # through the arithmetic it uses, which is deterministic.
    def derived(free_gb):
        return free_gb * m._FREE_MULTIPLIER

    # Greater than 1 on purpose: the memmap is a last resort, and between 1x and 2x free
    # memory the operating system's page file is the cheaper way to overflow.
    assert m._FREE_MULTIPLIER > 1, "the memmap must not be preferred over paging"
    assert derived(40) > 40, "a matrix larger than free memory still goes in memory"
    assert derived(90) > 4, "a 90 GiB-free workstation must not be held at 4 GB"
    assert derived(1) < 4, "a machine this small falls back to the floor"

    # The floor holds whatever the arithmetic says, on whatever machine this runs.
    gb, why = m.auto_stream_threshold_gb(4)
    assert gb >= 4
    assert isinstance(why, str) and why, "the threshold must explain where it came from"
    assert m.auto_stream_threshold_gb(99)[0] >= 99, "a higher default is never lowered"


def test_available_ram_is_optional_and_never_fatal():
    """It must degrade to the fixed default rather than raise, on any platform.

    `psutil` is deliberately not a dependency of the rescore environment, so this reads
    the platform directly; anywhere that fails, the caller keeps the old behaviour.
    """
    m = _load_nn_worker()
    free = m.available_ram_bytes()
    assert free is None or (isinstance(free, int) and free > 0)
    # Whatever it returns, the threshold is usable.
    gb, why = m.auto_stream_threshold_gb(4)
    assert gb >= 4 and isinstance(why, str)


def test_a_thread_cap_that_is_not_a_number_falls_back_to_auto(monkeypatch, capsys):
    """`inf` used to raise OverflowError and fail the rescore, and `eight` was ignored
    without a word; both now warn and take the automatic cap."""
    w = _import_worker()
    monkeypatch.setenv("MUMDIA_NN_THREAD_CAP", "auto")
    auto = w.torch_thread_cap()
    for raw in ("inf", "-inf", "nan", "eight"):
        monkeypatch.setenv("MUMDIA_NN_THREAD_CAP", raw)
        assert w.torch_thread_cap() == auto, raw
        assert "MUMDIA_NN_THREAD_CAP" in capsys.readouterr().out, raw
    monkeypatch.setenv("MUMDIA_NN_THREAD_CAP", "12")
    assert w.torch_thread_cap() == (12, "MUMDIA_NN_THREAD_CAP")


# ------------------------------------------ default-path speed-ups are score-identical

# Every speed-up on the default path is meant to leave the output scores byte-identical,
# so each one keeps a switch back to the code it replaced. Running the worker once with
# all of them switched back and once with the defaults, on the same host and seed, must
# give the same bytes. A single-seed count is not a measurement (CLAUDE.md), so nothing
# weaker than exact equality would catch a change that only moves the arithmetic.
LEGACY_ENV = {
    # W6: score the training pool after the last round as well.
    "MUMDIA_NN_FINAL_POOL_SCORE": "1",
    # W1: gather scoring batches with a numpy fancy index.
    "MUMDIA_NN_GATHER": "numpy",
    # W5: scan the init features on one thread.
    "MUMDIA_NN_SCAN_THREADS": "1",
    # W2/W3: the serial load loop, without read-ahead or pre_buffer.
    "MUMDIA_NN_LOAD_THREADS": "0",
    # W4: the full stable sort for every positive selection and decoy order.
    "MUMDIA_NN_SELECT": "full",
}

IDENTITY_ENV = dict(
    FAST_ENV,
    MUMDIA_NN_FOLDS="3",
    MUMDIA_NN_ITERS="3",
    MUMDIA_NN_EPOCHS="8",
    MUMDIA_NN_HIDDEN="16,8",
    MUMDIA_NN_BATCH="128",
    # Run every round, so the last one (the one W6 skips scoring after) is reached.
    MUMDIA_NN_EARLY_STOP="0",
    MUMDIA_NN_NEG_RATIO="2",
    MUMDIA_NN_NEG_SELECT="hybrid",
    MUMDIA_NN_WARM_START="1",
    MUMDIA_NN_WARM_EPOCHS="2",
    MUMDIA_NN_INIT_SAMPLE="2000",
    MUMDIA_NN_CHUNK="700",
    MUMDIA_NN_THREADS="2",
    # One scan thread per 500 sample rows, so the default arm really runs the threaded init
    # scan (W5) on the 2,000-row sample; the production default of 20,000 would keep it
    # serial here.
    MUMDIA_NN_SCAN_ROWS_PER_THREAD="500",
)


def _identity_pool(tmp_path, n=6000, nf=13, row_group=1500, seed=3):
    """A parquet handoff with the awkward cells the load path must treat exactly as before.

    Several row groups (and a CHUNK smaller than one), NaN and infinite cells, a float64
    column with values beyond float32 range, a column with nulls, a constant column, -0.0
    cells, heavily tied columns and subnormal cells: float32 subnormals in an ordinary
    column, a float64 column with values that are normal in float64 but subnormal once
    narrowed to float32 plus float64 subnormals, and a column of zeros and float32
    subnormals only, whose float64 sums flush-to-zero decides. Returns (features path,
    fold-key path, n).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    labels = np.where(rng.random(n) < 0.5, 1, -1).astype(np.int32)
    true = (labels == 1) & (rng.random(n) < 0.4)
    x = rng.normal(0.0, 1.0, (n, nf))
    x[true] += np.linspace(2.5, 0.2, nf)
    x[:, 2] = np.round(x[:, 2], 1)
    x[rng.random(n) < 0.02, 3] = -0.0
    x[rng.random(n) < 0.01, 4] = np.nan
    x[rng.random(n) < 0.005, 5] = np.inf
    x[rng.random(n) < 0.005, 6] = -np.inf
    x[:, 7] = 1.5
    x[rng.random(n) < 0.01, 10] = 1e-40          # float32 subnormal
    x[:, 12] = 0.0
    x[true & (rng.random(n) < 0.5), 12] = 1e-40  # zeros and float32 subnormals only
    x[rng.random(n) < 0.01, 12] = -3e-42
    cols = {
        "SpecId": pa.array(["psm_%d" % i for i in range(n)], pa.string()),
        "Label": pa.array(labels, pa.int32()),
        "ScanNr": pa.array(np.arange(n, dtype=np.int32), pa.int32()),
        "ExpMass": pa.array(np.full(n, 500.0), pa.float64()),
        "CalcMass": pa.array(np.full(n, 500.0), pa.float64()),
    }
    for j in range(nf):
        if j == 8:
            v = x[:, j].copy()
            v[rng.random(n) < 0.005] = 1e300
            cols["f%02d" % j] = pa.array(v, pa.float64())
        elif j == 9:
            cols["f%02d" % j] = pa.array(
                x[:, j].astype(np.float32), pa.float32(), mask=rng.random(n) < 0.01
            )
        elif j == 11:
            v = x[:, j].copy()
            v[rng.random(n) < 0.01] = 1e-40      # normal float64, subnormal in float32
            v[rng.random(n) < 0.01] = -1e-310    # float64 subnormal
            cols["f%02d" % j] = pa.array(v, pa.float64())
        else:
            cols["f%02d" % j] = pa.array(x[:, j].astype(np.float32), pa.float32())
    cols["Peptide"] = pa.array(["-.PEP%dK.-" % (i // 2) for i in range(n)], pa.string())
    cols["Proteins"] = pa.array(["P%d" % (i % 7) for i in range(n)], pa.string())
    features = tmp_path / "identity.features.parquet"
    pq.write_table(pa.table(cols), str(features), row_group_size=row_group,
                   compression="snappy")
    keys = tmp_path / "identity.foldkeys.parquet"
    pq.write_table(
        pa.table({"fold_key": pa.array((np.arange(n) // 2).astype(np.uint32), pa.uint32())}),
        str(keys),
    )
    return features, keys, n


def _scores_by_row(out_path):
    cols = read_columns(out_path)
    cid = np.asarray(cols["candidate_id"], dtype=np.int64)
    return cid, np.asarray(cols["score"], dtype=np.float64)


def _identity_tsv(tmp_path, features):
    """The same pool as a tab-separated PIN (the `rescore.handoff = tsv` layout)."""
    import pyarrow.parquet as pq

    path = tmp_path / "identity.pin"
    pq.read_table(str(features)).to_pandas().to_csv(path, sep="\t", index=False)
    return path


def _identity_inputs(tmp_path, backend):
    """(PIN path, fold-key path, n, env) for one backend of the identity pool."""
    features, keys, n = _identity_pool(tmp_path)
    pin = _identity_tsv(tmp_path, features) if backend == "tsv" else features
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys),
               MUMDIA_NN_STREAM="1" if backend == "stream" else "0")
    return pin, keys, n, env


def _assert_same_scores(ref, new, n, what):
    rc, rs = _scores_by_row(ref)
    nc, ns = _scores_by_row(new)
    assert len(rs) == len(ns) == n
    assert np.array_equal(rc, nc), "the row order of the output changed"
    assert rs.tobytes() == ns.tobytes(), (
        "%s changed the scores (%d of %d rows differ)"
        % (what, int(np.count_nonzero(rs != ns)), n)
    )


@pytest.mark.parametrize("backend", ["in-memory", "stream"])
def test_default_speedups_leave_scores_byte_identical(torch_available, tmp_path, backend):
    """The default path must score exactly as the code it replaced, on the same host."""
    pin, _keys, n, env = _identity_inputs(tmp_path, backend)
    ref = tmp_path / "legacy.parquet"
    new = tmp_path / "default.parquet"
    stdout_ref, _ = run_worker_ok("nn_rescore_worker.py", pin, ref, env=dict(env, **LEGACY_ENV))
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, new, env=env)
    # The comparison is only as strong as the paths it runs: the default arm must have
    # threaded its init scan, and the legacy arm must not have.
    assert "2 scan thread(s)" in stdout, "the default arm did not run the threaded init scan"
    assert "2 scan thread(s)" not in stdout_ref
    _assert_same_scores(ref, new, n, "a default-path speed-up")


# The worker whose default scores the current default must reproduce. When a later change
# moves the default scores on purpose, point this at the commit that made it: here the
# commit that made keyed parallel training (`MUMDIA_NN_PARALLEL=auto`) the default.
REFERENCE_COMMIT = "84031cd7017d5a9d49db259fde49add764e3ebcf"

# The worker as it was before the default-path speed-ups (W1-W6) and the move of the
# training loop into `_build_trainer`: origin/main when they were written, and the last
# default of the serial loop. The switches in LEGACY_ENV only reach code that kept a switch;
# comparing against this commit also covers the refactors that have none. The serial loop
# (`MUMDIA_NN_PARALLEL=0`) must still reproduce it.
SERIAL_REFERENCE_COMMIT = "6887c41b7ed04ace7eb1d744d750e83bb2c93e9e"


def _reference_worker(tmp_path, commit=None):
    """Write the worker at `commit` (REFERENCE_COMMIT) to tmp_path, or skip when git cannot
    supply it."""
    import pathlib
    import shutil
    import subprocess

    commit = commit or REFERENCE_COMMIT
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not available to extract the reference worker")
    root = pathlib.Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [git, "-C", str(root), "show", commit + ":scripts/nn_rescore_worker.py"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        pytest.skip("reference commit %s is not in this clone (a shallow checkout?)"
                    % commit[:7])
    path = tmp_path / ("nn_rescore_worker_reference_%s.py" % commit[:7])
    path.write_bytes(proc.stdout)
    return path


@pytest.mark.parametrize("backend", ["in-memory", "tsv"])
def test_default_path_scores_as_the_reference_worker(torch_available, tmp_path, backend):
    """The default path must give the reference worker's score bytes, on the same host.

    A host-local comparison of two code versions rather than a committed hash, so it holds
    on any CPU generation. The default arm runs the threaded init scan
    (`MUMDIA_NN_SCAN_ROWS_PER_THREAD` in IDENTITY_ENV) and every other default speed-up.
    """
    reference = _reference_worker(tmp_path)
    pin, _keys, n, env = _identity_inputs(tmp_path, backend)
    ref = tmp_path / "reference.parquet"
    new = tmp_path / "default.parquet"
    run_worker_ok(str(reference), pin, ref, env=env)
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, new, env=env)
    # The comparison is only as strong as the paths it runs.
    assert "2 scan thread(s)" in stdout, "the default arm did not run the threaded init scan"
    _assert_same_scores(ref, new, n, "the current worker (against %s)" % REFERENCE_COMMIT[:7])


@pytest.mark.parametrize("parallel", ["auto", "0"])
def test_the_streaming_backend_scores_as_the_in_memory_backend(torch_available, tmp_path,
                                                               parallel):
    """A parquet or raw handoff is streamed into a memmap by the in-memory loader, so the
    streaming backend must give the in-memory scores byte for byte, under the default
    parallel training and the serial loop alike.

    The reference workers streamed through a loader of their own, whose float64 moments
    were summed over other blocks, so they are not the oracle for this backend any more.
    """
    pin, _keys, n, env = _identity_inputs(tmp_path, "in-memory")
    env = dict(env, MUMDIA_NN_PARALLEL=parallel)
    ref = tmp_path / "in_memory.parquet"
    new = tmp_path / "stream.parquet"
    run_worker_ok("nn_rescore_worker.py", pin, ref, env=env)
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, new,
                              env=dict(env, MUMDIA_NN_STREAM="1"))
    assert "backend=stream(memmap)" in stdout
    _assert_same_scores(ref, new, n, "the streaming backend (against in-memory)")


@pytest.mark.parametrize("backend", ["in-memory", "tsv"])
def test_the_serial_loop_scores_as_the_serial_reference_worker(torch_available, tmp_path,
                                                              backend):
    """`MUMDIA_NN_PARALLEL=0` keeps the serial loop, and with it the scores of the worker
    whose default it was (SERIAL_REFERENCE_COMMIT), byte for byte on the same host.

    The reference worker is run with the same variable; a worker from before keyed training
    existed ignores it and trains serially anyway.
    """
    reference = _reference_worker(tmp_path, SERIAL_REFERENCE_COMMIT)
    pin, _keys, n, env = _identity_inputs(tmp_path, backend)
    env = dict(env, MUMDIA_NN_PARALLEL="0")
    ref = tmp_path / "serial_reference.parquet"
    new = tmp_path / "serial.parquet"
    run_worker_ok(str(reference), pin, ref, env=env)
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, new, env=env)
    assert "parallel training" not in stdout, "MUMDIA_NN_PARALLEL=0 did not train serially"
    _assert_same_scores(ref, new, n,
                        "the serial loop (against %s)" % SERIAL_REFERENCE_COMMIT[:7])


def test_the_default_trains_keyed_tasks_in_processes_sized_from_the_host(torch_available,
                                                                         tmp_path):
    """The default is `MUMDIA_NN_PARALLEL=auto`: keyed tasks in child processes, as many as
    the tasks, cores and memory allow, and the same scores as an explicit process count."""
    pin, _keys, n, env = _identity_inputs(tmp_path, "in-memory")
    env = dict(env, MUMDIA_NN_PARALLEL_THREADS="1")
    env.pop("MUMDIA_NN_PARALLEL", None)
    auto = tmp_path / "auto.parquet"
    one = tmp_path / "one.parquet"
    stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, auto, env=env)
    assert "MUMDIA_NN_PARALLEL=auto:" in stdout, "the default did not size its processes"
    run_worker_ok("nn_rescore_worker.py", pin, one, env=dict(env, MUMDIA_NN_PARALLEL="1"))
    _assert_same_scores(one, auto, n, "the automatic process count")


def test_the_automatic_process_count_follows_tasks_cores_and_memory(monkeypatch):
    """`auto_parallel_processes`: one on a GPU; min(tasks, cores / threads) on a CPU, the
    performance cores on a hybrid CPU; bounded by the memory beside the shared matrix."""
    w = _import_worker()
    gib = 1024 ** 3
    monkeypatch.setattr(w, "performance_cores", lambda: None)
    monkeypatch.setattr(w, "physical_cores", lambda: 64)
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 700 * gib)
    # 64 cores at 16 threads is 4 slots, and 3 tasks use three of them.
    assert w.auto_parallel_processes(3, 16, 1_000_000, 377, 3, 8, "cpu")[0] == 3
    assert w.auto_parallel_processes(9, 16, 1_000_000, 377, 3, 8, "cpu")[0] == 4
    assert w.auto_parallel_processes(3, 16, 1_000_000, 377, 3, 8, "cuda")[0] == 1
    # A hybrid CPU counts its performance cores: 8 of them at 8 threads is one process.
    monkeypatch.setattr(w, "performance_cores", lambda: 8)
    assert w.auto_parallel_processes(3, 8, 1_000_000, 377, 3, 8, "cpu")[0] == 1
    monkeypatch.setattr(w, "performance_cores", lambda: None)
    # 20 GiB available beside a 13 GiB matrix holds one 8 GiB training block and its child.
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 20 * gib)
    k, why = w.auto_parallel_processes(3, 16, 9_218_534, 377, 3, 8, "cpu")
    assert k == 1 and "bounded by" in why, why
    # No reading of the cores falls back to the logical CPUs.
    monkeypatch.setattr(w, "physical_cores", lambda: None)
    monkeypatch.setattr(w, "available_ram_bytes", lambda: None)
    monkeypatch.setattr(w.os, "cpu_count", lambda: 32)
    k, why = w.auto_parallel_processes(3, 16, 1_000_000, 377, 3, 8, "cpu")
    assert k == 2 and "logical CPUs" in why, why


# The metadata columns of a handoff (`NON_FEATURE` in the worker).
_HANDOFF_META = ("SpecId", "Label", "ScanNr", "ExpMass", "CalcMass", "Peptide", "Proteins")


def _identity_pool_f32(tmp_path, row_group=1500):
    """The identity pool with every feature column float32, as the engine writes a parquet
    handoff (the float64 columns are narrowed here, outside the worker, as the engine's
    `v as f32` narrows them), in `row_group`-row groups. Returns (path, fold keys, n)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    features, keys, n = _identity_pool(tmp_path, row_group=row_group)
    tbl = pq.read_table(str(features))
    cols = {}
    for name in tbl.column_names:
        col = tbl.column(name)
        if name not in _HANDOFF_META and col.type != pa.float32():
            col = pc.cast(col, pa.float32(), safe=False)
        cols[name] = col
    path = tmp_path / "identity_f32.features.parquet"
    pq.write_table(pa.table(cols), str(path), row_group_size=row_group, compression="snappy")
    return path, keys, n


def _raw_handoff_of(tmp_path, features, version=1):
    """The raw handoff (`rescore.handoff = raw`) of a float32 parquet handoff, in the layout
    `HandoffSink::Raw` writes: a C-order `<f4` .npy matrix, the metadata parquet, and the
    description, whose min/max are the per-feature ranges a parquet footer records."""
    import json

    import pyarrow.parquet as pq

    tbl = pq.read_table(str(features))
    feats = [c for c in tbl.column_names if c not in _HANDOFF_META]
    n = tbl.num_rows
    mat = np.empty((n, len(feats)), np.float32)
    for j, c in enumerate(feats):
        mat[:, j] = tbl.column(c).combine_chunks().to_numpy(zero_copy_only=False)
    stem = "identity"
    np.save(tmp_path / (stem + ".features.f32.npy"), mat)
    pq.write_table(tbl.select(list(_HANDOFF_META)), str(tmp_path / (stem + ".features.meta.parquet")))
    md = pq.ParquetFile(str(features)).metadata
    names = pq.read_schema(str(features)).names
    lo, hi = [], []
    for c in feats:
        j = names.index(c)
        mins = [md.row_group(g).column(j).statistics.min for g in range(md.num_row_groups)]
        maxs = [md.row_group(g).column(j).statistics.max for g in range(md.num_row_groups)]
        lo.append(float(min(mins)))
        hi.append(float(max(maxs)))
    desc = tmp_path / (stem + ".features.raw.json")
    desc.write_text(json.dumps({
        "format": "mumdia-raw-f32",
        "version": version,
        "rows": n,
        "features": feats,
        "features_file": stem + ".features.f32.npy",
        "metadata_file": stem + ".features.meta.parquet",
        "row_group_rows": md.row_group(0).num_rows,
        "min": lo,
        "max": hi,
    }), encoding="utf-8")
    return desc


@pytest.mark.parametrize("backend", ["in-memory", "stream"])
@pytest.mark.parametrize("subset", [False, True])
def test_the_raw_handoff_scores_as_the_parquet_handoff(torch_available, tmp_path, backend, subset):
    """The raw handoff must give the parquet handoff's score bytes: the same matrix from a
    copy instead of a decode, the moments over the same partition, the same constant
    columns dropped (`f07`), and the same projection under MUMDIA_NN_FEATURES."""
    features, keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys),
               MUMDIA_NN_STREAM="1" if backend == "stream" else "0")
    if subset:
        env["MUMDIA_NN_FEATURES"] = "f00,f02,f03,f05,f07,f09,f10,f12"
    ref = tmp_path / "parquet.parquet"
    new = tmp_path / "raw.parquet"
    stdout_ref, _ = run_worker_ok("nn_rescore_worker.py", features, ref, env=env)
    stdout, _ = run_worker_ok("nn_rescore_worker.py", raw, new, env=env)
    assert "format=raw" in stdout and "format=parquet" in stdout_ref
    # The same constant columns: f07, and under flush-to-zero f12, whose zeros and float32
    # subnormals read from the footer as one value.
    drop = [ln for ln in stdout.splitlines() if "constant feature column" in ln]
    drop_ref = [ln for ln in stdout_ref.splitlines() if "constant feature column" in ln]
    assert drop == drop_ref and drop and "f07" in drop[0], (drop, drop_ref)
    _assert_same_scores(ref, new, n, "the raw handoff (%s)" % backend)


def test_a_raw_handoff_of_another_version_is_refused(tmp_path):
    """A description the worker does not know must fail loudly, not be read as another
    layout; the one it does know is read with its matrix mapped. The reader imports no
    torch, so this runs wherever pandas does."""
    import importlib.util
    import json

    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location(
        "nn_rescore_worker_mod", SCRIPTS / "nn_rescore_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    info = mod.read_raw_handoff(raw)
    assert info["matrix"].shape == (n, len(info["features"]))
    # Without flush-to-zero in this process, f12's subnormal range is not one value.
    assert mod.raw_constant_columns(info, info["features"]) == ["f07"]
    desc = json.loads(raw.read_text(encoding="utf-8"))
    for key, value, message in [("version", 99, "version 99"),
                                ("version", 3, "version 3"),
                                ("format", "something-else", "not a raw rescore handoff"),
                                ("rows", n + 1, "expected a C-order")]:
        bad = dict(desc, **{key: value})
        path = tmp_path / ("bad_%s.raw.json" % key)
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises((ValueError, RuntimeError), match=message):
            mod.read_raw_handoff(path)


def test_released_rows_of_the_raw_matrix_read_back_unchanged(tmp_path):
    """`release_rows` drops rows of the mapped raw matrix from the resident set once they
    are copied (`MADV_DONTNEED` on Linux, a no-op elsewhere): a later read faults them back
    in with the same bytes, a page shared with rows still to be copied included, and the
    copy `fill_raw_matrix` makes, releasing as it goes, is the matrix exactly."""
    import importlib.util

    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location(
        "nn_rescore_worker_mod", SCRIPTS / "nn_rescore_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    m = mod.read_raw_handoff(raw)["matrix"]
    want = np.array(m)
    for r0, r1 in [(0, n), (3, 5), (5, 3), (n - 1, n)]:
        mod.release_rows(m, r0, r1)
        assert np.array_equal(np.asarray(m), want, equal_nan=True), (r0, r1)
    # The fill writes a non-finite cell (the fixture has some) as 0.0.
    copied = np.where(np.isfinite(want), want, np.float32(0.0)).astype(np.float32)
    for threads in (1, 2):
        out = np.empty_like(want)
        mod.fill_raw_matrix(m, None, n, 7, out, 5, threads=threads)
        assert np.array_equal(out, copied), threads
        assert np.array_equal(np.asarray(m), want, equal_nan=True), threads


def test_scoring_forward_does_not_depend_on_the_batch_address(torch_available):
    """The MLP forward must give the same bytes wherever its input batch sits in memory.

    W1 hands the model one reused buffer where the numpy fancy index handed it a fresh
    allocation per batch. The worker allocates that buffer with numpy, as the fancy index
    was, but its address still differs from batch to batch of the old path (16 bytes past
    a 64-byte boundary on glibc for an mmap'd block, any 16-byte multiple from the heap).
    A BLAS kernel may choose its code path by alignment, so the production shape is
    checked here: a 16,384-row scoring batch (MUMDIA_NN_BATCH 4096 x 4) of 387 features
    through the 128-64 network in eval mode, fed from the numpy gather, from the worker's
    numpy-backed buffer and a 64-byte aligned `torch.empty` one, and from numpy views at
    4 to 48 bytes past a 64-byte boundary.
    """
    torch = pytest.importorskip("torch")
    nn = torch.nn
    threads = torch.get_num_threads()
    torch.set_num_threads(max(1, min(8, threads)))
    try:
        torch.manual_seed(0)
        nf, step = 387, 16384
        layers, d = [], nf
        for h in (128, 64):
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]
            d = h
        model = nn.Sequential(*layers, nn.Linear(d, 1))
        with torch.no_grad():
            model.train()
            for _ in range(3):                  # non-trivial BatchNorm running statistics
                model(torch.randn(4096, nf))
        model.eval()

        def forward(x):
            with torch.no_grad():
                return model(x).squeeze(-1).numpy().tobytes()

        rng = np.random.default_rng(1)
        xs = np.clip(rng.normal(size=(20000, nf)).astype(np.float32), -8, 8)
        idx = np.sort(rng.choice(len(xs), step, replace=False)).astype(np.int64)
        want = forward(torch.from_numpy(xs[idx]))            # the numpy gather
        for buf in (torch.from_numpy(np.empty((step, nf), np.float32)),   # the worker's
                    torch.empty((step, nf), dtype=torch.float32)):
            torch.index_select(torch.from_numpy(xs), 0, torch.from_numpy(idx), out=buf)
            assert forward(buf) == want, "the torch gather changed the forward pass"
            # The last, partial batch is gathered into a leading view of the same buffer.
            torch.index_select(torch.from_numpy(xs), 0, torch.from_numpy(idx[:5000]),
                               out=buf[:5000])
            assert forward(buf[:5000]) == forward(torch.from_numpy(xs[idx[:5000]]))
        raw = np.empty(step * nf * 4 + 128, np.uint8)
        base = (-raw.ctypes.data) % 64
        for off in (0, 4, 8, 16, 32, 48):
            view = raw[base + off:base + off + step * nf * 4].view(np.float32)
            view = view.reshape(step, nf)
            view[:] = xs[idx]
            assert view.ctypes.data % 64 == off
            assert forward(torch.from_numpy(view)) == want, (
                "the forward pass depends on the input address (%d bytes past 64)" % off)
    finally:
        torch.set_num_threads(threads)


def test_threaded_init_scan_picks_the_serial_feature_and_count():
    """The threaded init scan must return the serial scan's (column, sign, count) exactly.

    Tied columns make the tie-breaking rule (lowest column, sign +1 first, strict `>`)
    decide the winner, which is the part a completion-order reduction would get wrong.
    """
    w = _import_worker()
    rng = np.random.default_rng(11)
    n, nf = 30000, 9
    tgt = rng.random(n) < 0.5
    x = rng.normal(size=(n, nf)).astype(np.float32)
    x[tgt, 1] += 2.0
    x[:, 4] = x[:, 1]           # an exact duplicate of the best column
    x[:, 6] = -x[:, 1]          # its mirror image, tying on sign -1
    x[:, 7] = np.round(x[:, 7], 1)
    for topk in (0, 500):
        serial = w.n_targets_at_many(x, tgt, 0.01, topk=topk, workers=1)
        for workers in (2, 3, 8):
            assert w.n_targets_at_many(x, tgt, 0.01, topk=topk, workers=workers) == serial
    assert serial[0] == 1 and serial[1] == 1, "the tie must go to the lowest column"
    assert w.scan_workers(16, 300000, 387) == 15
    assert w.scan_workers(16, 10000, 387) == 1
    assert w.scan_workers(16, 300000, 3) == 3
    assert w.scan_workers(16, 10000, 387, rows_per_thread=500) == 16
    # The memory cap: each task in flight holds ~64 B per sample row. It binds only when the
    # init sample escalates (the 8.07M-row immunopeptidomics ladder reaches 4.8M rows).
    assert w.scan_workers(16, 1_200_000, 347) == 13
    assert w.scan_workers(16, 4_800_000, 347) == 3
    assert w.scan_workers(16, 20_000_000, 347) == 1
    assert w.scan_workers(16, 4_800_000, 347, mem_bytes=0) == 1
    assert w.scan_workers(16, 4_800_000, 347, mem_bytes=8 << 30) == 16


def test_single_threaded_load_releases_its_moment_buffer(tmp_path):
    """With one fill thread the moment buffer lives on the main thread; it must not stay.

    Pool threads drop theirs when they exit. The main thread lives for the whole run, so a
    cached 32,768 x features float64 buffer (0.1 GB at 387 features) would stay resident
    through training.
    """
    w = _import_worker()
    import pyarrow.parquet as pq

    features, _keys, n = _identity_pool(tmp_path)
    names = [c for c in pq.read_schema(str(features)).names if c not in w.NON_FEATURE]
    out = np.empty((n, len(names)), np.float32)
    w.fill_parquet_matrix(str(features), names, n, 700, out, threads=1, read_ahead=False)
    assert getattr(w._TLS, "moments", None) is None, "the main thread kept its moment buffer"


@pytest.mark.parametrize("chunk", [250000, 700])
def test_parallel_parquet_load_reproduces_the_serial_matrix_and_moments(tmp_path, chunk):
    """The threaded, read-ahead load must give the serial loop's matrix, mean and std bytes.

    The float64 column sums depend on the order of their additions, so the parallel loader
    keeps the serial loop's sub-block partition and adds the partial sums in that order.
    The pool carries non-finite cells, a float64 column beyond float32 range, nulls, -0.0
    and a CHUNK smaller than a row group (700 rows against 1,500).
    """
    w = _import_worker()
    import pyarrow.parquet as pq

    features, _keys, n = _identity_pool(tmp_path)
    names = [c for c in pq.read_schema(str(features)).names if c not in w.NON_FEATURE]
    nf = len(names)

    ref = np.empty((n, nf), np.float32)
    r1, r2 = w._fill_parquet_matrix_legacy(str(features), names, n, chunk, ref)
    rmean, rstd = w.moments_to_mean_std(r1, r2, n)
    w.standardise_matrix(ref, rmean, rstd, chunk, threads=1)

    for threads, read_ahead, pre_buffer in [(1, False, False), (1, True, True),
                                            (3, True, True), (8, False, True)]:
        got = np.empty((n, nf), np.float32)
        g1, g2 = w.fill_parquet_matrix(str(features), names, n, chunk, got, threads=threads,
                                       read_ahead=read_ahead, pre_buffer=pre_buffer)
        assert g1.tobytes() == r1.tobytes() and g2.tobytes() == r2.tobytes(), (
            "column sums differ at threads=%d read_ahead=%s" % (threads, read_ahead))
        gmean, gstd = w.moments_to_mean_std(g1, g2, n)
        w.standardise_matrix(got, gmean, gstd, chunk, threads=threads, block=256)
        assert gmean.tobytes() == rmean.tobytes() and gstd.tobytes() == rstd.tobytes()
        assert got.tobytes() == ref.tobytes(), (
            "matrix differs at threads=%d read_ahead=%s" % (threads, read_ahead))
    assert np.isfinite(ref).all()


def test_moment_blocks_follow_the_serial_partition():
    w = _import_worker()
    assert w.moment_blocks(7000, 3000, sub=1000) == [
        (0, 1000), (1000, 2000), (2000, 3000),
        (3000, 4000), (4000, 5000), (5000, 6000),
        (6000, 7000),
    ]
    assert w.moment_blocks(131072, 250000) == [
        (0, 32768), (32768, 65536), (65536, 98304), (98304, 131072)
    ]
    assert w.moment_blocks(5, 2, sub=32768) == [(0, 2), (2, 4), (4, 5)]
    assert w.moment_blocks(0, 250000) == []


def _awkward_scores(rng, n, kind):
    """float32 scores with the values an exact order must get right."""
    if kind == "ties":
        s = np.round(rng.normal(size=n), 1)
    elif kind == "coarse":
        s = rng.integers(-3, 4, size=n).astype(np.float64)
    else:
        s = rng.normal(size=n)
    s = s.astype(np.float32)
    k = max(1, n // 50)
    s[rng.integers(0, n, k)] = np.float32(-0.0)
    s[rng.integers(0, n, k)] = np.float32(0.0)
    s[rng.integers(0, n, 3)] = np.float32(np.inf)
    s[rng.integers(0, n, 3)] = np.float32(-np.inf)
    s[rng.integers(0, n, 2)] = np.float32(1e-41)      # subnormal
    s[rng.integers(0, n, 2)] = np.float32(-1e-41)
    return s


def test_desc_order_is_the_stable_descending_argsort():
    """One uint64 key sort must reproduce `np.argsort(-s, kind="stable")` exactly."""
    w = _import_worker()
    rng = np.random.default_rng(5)
    for kind in ("ties", "coarse", "normal"):
        for n in (1, 2, 17, 5000):
            s = _awkward_scores(rng, n, kind) if n > 4 else rng.normal(size=n).astype(np.float32)
            want = np.argsort(-s, kind="stable")
            assert np.array_equal(w.desc_order(s), want), (kind, n)
            s2 = s.copy()
            s2[rng.integers(0, n, max(1, n // 100))] = np.float32(np.nan)
            s2[:1] = -np.float32(np.nan)                   # a NaN with its sign bit set
            assert np.array_equal(w.desc_order(s2), np.argsort(-s2, kind="stable")), (kind, n)
    assert w.desc_order(np.zeros(0, np.float32)).shape == (0,)
    f64 = rng.normal(size=100)
    assert np.array_equal(w.desc_order(f64), np.argsort(-f64, kind="stable"))


@pytest.mark.parametrize("kind", ["ties", "coarse", "normal"])
def test_windowed_positive_selection_equals_the_full_tda_q_selection(kind):
    """The certified window must select exactly `(tda_q <= thr) & target`, or decline.

    Randomised over pool size, target fraction, separation and threshold, with ties at
    the window edge, +-0.0, infinities and subnormals. A NaN anywhere must make it decline
    rather than guess where the sort puts NaN.
    """
    w = _import_worker()
    rng = np.random.default_rng({"ties": 1, "coarse": 2, "normal": 3}[kind])
    windowed = declined = 0
    for trial in range(60):
        n = int(rng.integers(50, 20000))
        tgt = rng.random(n) < rng.uniform(0.2, 0.8)
        s = _awkward_scores(rng, n, kind)
        s[tgt] += np.float32(rng.uniform(0.0, 3.0))
        thr = float(rng.choice([0.001, 0.01, 0.05, 0.2]))
        want = (w.tda_q(s, tgt.astype(np.float32)) <= thr) & tgt
        got = w.select_positives(s, tgt, thr)
        if got is None:
            declined += 1
        else:
            windowed += 1
            assert np.array_equal(got, want), (kind, trial, n, thr)
        assert w.n_targets_at_windowed(s, tgt.astype(np.float32), thr) == int(want.sum())
        s_nan = s.copy()
        s_nan[int(rng.integers(0, n))] = np.float32(np.nan)
        assert w.select_positives(s_nan, tgt, thr) is None
    assert windowed > 10, "the window was almost never certified; the test lost its point"


def test_thread_pools_compute_under_the_main_threads_flush_to_zero(torch_available, tmp_path):
    """Under the worker's default flush-to-zero, pool threads must match the serial code.

    FTZ/DAZ live in each thread's MXCSR, and a thread started on Windows does not inherit
    them, so every pool the worker starts runs `_fp_thread_init`. Checked where the state
    decides the bytes: the float64-to-float32 narrowing of a value that is subnormal in
    float32 (the fill), the float64 sums of a column of zeros and float32 subnormals (the
    moments), standardisation, and the init scan on a column whose only signal is
    subnormal, which DAZ turns into a tie. `desc_order` and the windowed selection run on
    the main thread and must still reproduce the stable argsort and `tda_q` under DAZ.

    Every input is built before flush-to-zero is switched on: under FTZ, `np.float32(1e-40)`
    is already 0.0, and the checks would pass on inputs without a single subnormal.
    """
    torch = pytest.importorskip("torch")
    w = _import_worker()
    import pyarrow.parquet as pq

    tiny = np.float32(1.2e-38)
    features, _keys, n = _identity_pool(tmp_path)
    names = [c for c in pq.read_schema(str(features)).names if c not in w.NON_FEATURE]
    nf = len(names)
    rng = np.random.default_rng(13)
    m = 40000
    tgt = rng.random(m) < 0.5
    x = rng.normal(size=(m, 3)).astype(np.float32)
    x[tgt, 0] += np.float32(1.0)
    x[:, 1] = np.float32(0.0)
    x[tgt & (rng.random(m) < 0.6), 1] = np.float32(1e-40)
    assert np.count_nonzero(x[:, 1]) > 1000
    scores = []
    for kind in ("ties", "coarse", "normal"):
        s = _awkward_scores(rng, 5000, kind)
        lab = rng.random(5000) < 0.5
        shifted = s.copy()
        shifted[lab] += np.float32(1.5)
        shifted[rng.integers(0, 5000, 20)] = np.float32(3e-41)
        assert np.any((s != 0) & (np.abs(s) < tiny))
        assert np.any((shifted != 0) & (np.abs(shifted) < tiny))
        scores.append((kind, s, lab, shifted))

    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush subnormals to zero")
    w._FLUSH["on"] = True
    try:
        init = w._fp_thread_init
        serial = w.n_targets_at_many(x, tgt, 0.01, workers=1)
        assert serial[0] == 0, "DAZ is not in effect: the subnormal column separated"
        assert w.n_targets_at_many(x, tgt, 0.01, workers=4, initializer=init) == serial

        ref = np.empty((n, nf), np.float32)
        r1, r2 = w._fill_parquet_matrix_legacy(str(features), names, n, 700, ref)
        j11 = names.index("f11")
        assert not np.any((ref[:, j11] != 0) & (np.abs(ref[:, j11]) < tiny)), (
            "flush-to-zero is not in effect on the main thread")
        got = np.empty((n, nf), np.float32)
        g1, g2 = w.fill_parquet_matrix(str(features), names, n, 700, got, threads=4,
                                       initializer=init)
        assert got.tobytes() == ref.tobytes(), "a fill thread narrowed without FTZ"
        assert g1.tobytes() == r1.tobytes() and g2.tobytes() == r2.tobytes(), (
            "a fill thread summed float32 subnormals without DAZ")
        mean, std = w.moments_to_mean_std(r1, r2, n)
        a, b = ref.copy(), ref.copy()
        w.standardise_matrix(a, mean, std, 700, threads=1)
        w.standardise_matrix(b, mean, std, 700, threads=4, initializer=init, block=256)
        assert a.tobytes() == b.tobytes()

        for kind, s, lab, shifted in scores:
            assert np.array_equal(w.desc_order(s), np.argsort(-s, kind="stable")), kind
            want = (w.tda_q(shifted, lab.astype(np.float32)) <= 0.05) & lab
            got_sel = w.select_positives(shifted, lab, 0.05)
            assert got_sel is None or np.array_equal(got_sel, want), kind
    finally:
        torch.set_flush_denormal(False)
        w._FLUSH["on"] = False


@pytest.mark.parametrize("backend", ["in-memory", "stream", "tsv"])
def test_parallel_folds_do_not_depend_on_the_process_count(torch_available, tmp_path, backend):
    """MUMDIA_NN_PARALLEL: the scores are a function of the tasks, not of the processes.

    The keyed epoch shuffle makes every (seed, fold) task self-contained, so one process
    running the six tasks in turn and three running them at once must return the same
    bytes, at the same per-process thread count. Every row is still scored exactly once,
    and neither the shared memmap nor the side arrays may be left behind. Each backend
    reaches the children by its own route: the parquet in-memory load writes the matrix
    into the memmap, the streaming backend hands over its own memmap, and the TSV load
    copies its standardised matrix into one.
    """
    pin, _keys, n, env = _identity_inputs(tmp_path, backend)
    env = dict(env, MUMDIA_NN_SEEDS="2", MUMDIA_NN_PARALLEL_THREADS="1")
    outs = {}
    for k in (1, 3):
        out = tmp_path / ("parallel_%d.parquet" % k)
        stdout, _ = run_worker_ok("nn_rescore_worker.py", pin, out,
                                  env=dict(env, MUMDIA_NN_PARALLEL=str(k)))
        assert "parallel training: %d process(es) x 1 torch thread(s) for 6 task(s)" % k in stdout
        assert ("backend=stream(memmap)" in stdout) == (backend == "stream")
        assert ("format=tsv" in stdout) == (backend == "tsv")
        assert_complete_finite_coverage(out, n, sidecar="nn_rescore_worker[parallel=%d]" % k)
        outs[k] = _scores_by_row(out)
    assert np.array_equal(outs[1][0], outs[3][0])
    assert outs[1][1].tobytes() == outs[3][1].tobytes(), (
        "the parallel scores depend on the process count")
    leftovers = [p.name for p in tmp_path.iterdir()
                 if p.name.endswith((".feat.mm", ".npy"))]
    assert not leftovers, "parallel training left files behind: %s" % leftovers


def test_failed_run_removes_its_memmap(torch_available, tmp_path):
    """A worker that fails must not leave its memmap behind (Windows keeps it mapped until
    the traceback is released, so the removal is retried after it is printed)."""
    features, keys, n = _identity_pool(tmp_path)
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_STREAM="1",
               MUMDIA_NN_TRAIN_FDR="0.0000001", MUMDIA_NN_INIT_FDR_MAX="0")
    out = tmp_path / "failing.parquet"
    rc, _, err = run_worker("nn_rescore_worker.py", features, out, env=env)
    # Nothing to train on is its own exit code, which the engine turns into a prelim_score
    # ranking rather than a failed run (rescore::NoTrainingSignal).
    assert rc == 3, err
    assert "no training signal" in err
    assert "selected no positive targets" in err
    assert not (tmp_path / "failing.parquet.feat.mm").exists()
    rc, _, err = run_worker("nn_rescore_worker.py", features, out,
                            env=dict(env, MUMDIA_NN_STREAM="0", MUMDIA_NN_PARALLEL="2"))
    # Nothing to train on is its own exit code, which the engine turns into a prelim_score
    # ranking rather than a failed run (rescore::NoTrainingSignal).
    assert rc == 3, err
    assert "no training signal" in err
    assert "selected no positive targets" in err
    # A child's log reaches the parent only inside the exception, and it is what explains
    # the failure: the rescans and the init feature the fold started from.
    assert "--- log of that task ---" in err
    assert "rescanning on" in err and "init=" in err
    assert not [p.name for p in tmp_path.iterdir() if p.name.startswith("failing.parquet.")]


def test_start_uses_the_best_feature_when_none_reaches_the_training_fdr(torch_available, tmp_path):
    """No feature reaches 1% in any fold, the first column is noise, and eight others reach a
    looser cut-off: the fold starts from one of those and the trained model finds the targets.
    The scan used to hand over column 0, on which the looser cut-offs found nothing."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n, rng = 6000, np.random.default_rng(5)
    labels = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int32)
    true = np.zeros(n, bool)
    true[rng.choice(np.flatnonzero(labels == 1), 300, replace=False)] = True
    x = rng.normal(0.0, 1.0, (n, 9)).astype(np.float32)
    x[true, 1:] += 2.6
    cols = {"SpecId": pa.array(["psm_%d" % i for i in range(n)], pa.string()),
            "Label": pa.array(labels, pa.int32()),
            "ScanNr": pa.array(np.arange(n, dtype=np.int32), pa.int32()),
            "ExpMass": pa.array(np.full(n, 500.0), pa.float64()),
            "CalcMass": pa.array(np.full(n, 500.0), pa.float64())}
    cols.update({"f%d" % j: pa.array(x[:, j], pa.float32()) for j in range(9)})
    cols["Peptide"] = pa.array(["-.PEP%dK.-" % i for i in range(n)], pa.string())
    cols["Proteins"] = pa.array(["P"] * n, pa.string())
    features, keys = tmp_path / "weak.features.parquet", tmp_path / "weak.foldkeys.parquet"
    pq.write_table(pa.table(cols), str(features))
    pq.write_table(pa.table({"fold_key": pa.array(np.arange(n, dtype=np.uint32))}), str(keys))
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_STREAM="0",
               MUMDIA_NN_TRAIN_FDR="0.01", MUMDIA_NN_EPOCHS="25")

    rc, log, err = run_worker("nn_rescore_worker.py", features, tmp_path / "off.parquet",
                            env=dict(env, MUMDIA_NN_INIT_FDR_MAX="0"))
    assert rc == 3, log + err
    out = tmp_path / "on.parquet"
    stdout, _ = run_worker_ok("nn_rescore_worker.py", features, out, env=env)
    assert "starting from the best one at" in stdout
    assert "init=f0 " not in stdout
    cid, score = _scores_by_row(out)
    top = cid[np.argsort(-score)[:200]]
    assert true[top].mean() > 0.95


def _mark_in_place(raw):
    """The description the engine writes when nothing reads the matrix after the worker."""
    import json

    desc = json.loads(raw.read_text(encoding="utf-8"))
    desc["in_place"] = True
    raw.write_text(json.dumps(desc), encoding="utf-8")


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("subset", [False, True])
def test_the_in_place_fill_is_the_copied_fill(tmp_path, subset, threads):
    """`fill_raw_in_place` packs the selected columns inside the matrix's own file. The
    packed rows and the float64 moments must be the ones `fill_raw_matrix` copies out,
    with groups and chunks small enough that a group's packed rows overlap the source rows
    of the groups before it. No torch: this runs wherever pandas does."""
    import importlib.util

    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location(
        "nn_rescore_worker_mod", SCRIPTS / "nn_rescore_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    info = mod.read_raw_handoff(raw)
    n_all = len(info["features"])
    idx = np.asarray([0, 2, 3, 5, 9], dtype=np.intp) if subset else None
    nf = n_all if idx is None else len(idx)
    want = np.empty((n, nf), np.float32)
    w1, w2 = mod.fill_raw_matrix(info["matrix"], idx, n, 7, want, 64, threads=threads)
    del info["matrix"]
    source, out = mod.open_raw_in_place(info, nf)
    assert (out is source) == (idx is None)
    g1, g2 = mod.fill_raw_in_place(source, idx, n, 7, out, 64, threads=threads)
    assert np.array_equal(np.asarray(out).view(np.uint32), want.view(np.uint32))
    assert g1.tobytes() == w1.tobytes() and g2.tobytes() == w2.tobytes()
    del source, out


@pytest.mark.parametrize("mode", ["stream", "parallel"])
@pytest.mark.parametrize("subset", [False, True])
def test_an_in_place_raw_handoff_scores_as_the_copied_one(torch_available, tmp_path, mode,
                                                          subset):
    """A description marked `in_place` lets the worker standardise the matrix where it
    lies. The scores must be the bytes of the same handoff copied into a `.feat.mm`, under
    the streaming backend and under parallel training (whose children map the file past
    its `.npy` header), and no `.feat.mm` may be written."""
    import shutil

    features, keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys))
    if mode == "stream":
        env["MUMDIA_NN_STREAM"] = "1"
    else:
        env.update(MUMDIA_NN_STREAM="0", MUMDIA_NN_PARALLEL="2",
                   MUMDIA_NN_PARALLEL_THREADS="1")
    if subset:
        env["MUMDIA_NN_FEATURES"] = "f00,f02,f03,f05,f07,f09,f10,f12"
    matrix = tmp_path / "identity.features.f32.npy"
    shutil.copy(matrix, tmp_path / "matrix.keep")
    ref = tmp_path / "copied.parquet"
    stdout_ref, _ = run_worker_ok("nn_rescore_worker.py", raw, ref, env=env)
    assert "in place" not in stdout_ref
    # Not marked: the matrix is still the engine's bytes.
    assert matrix.read_bytes() == (tmp_path / "matrix.keep").read_bytes()
    _mark_in_place(raw)
    new = tmp_path / "in_place.parquet"
    stdout, _ = run_worker_ok("nn_rescore_worker.py", raw, new, env=env)
    assert "standardising the raw matrix in place" in stdout, stdout
    _assert_same_scores(ref, new, n, "the in-place raw handoff (%s)" % mode)
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".feat.mm")]


def test_parallel_threads_accepts_auto_and_rejects_invalid(monkeypatch):
    """`resolve_parallel_threads` accepts unset/empty/`auto` and rejects invalid values."""
    w = _import_worker()
    for raw in (None, "", "   ", "auto", "AUTO", "  Auto  "):
        if raw is None:
            monkeypatch.delenv("MUMDIA_NN_PARALLEL_THREADS", raising=False)
        else:
            monkeypatch.setenv("MUMDIA_NN_PARALLEL_THREADS", raw)
        assert w.resolve_parallel_threads(8) == 8
        assert w.resolve_parallel_threads(0) == 1
    for raw, want in (("1", 1), ("4", 4), ("4.0", 4), ("0", 1)):
        monkeypatch.setenv("MUMDIA_NN_PARALLEL_THREADS", raw)
        assert w.resolve_parallel_threads(8) == want
    for bad in ("inf", "-inf", "nan", "eight"):
        monkeypatch.setenv("MUMDIA_NN_PARALLEL_THREADS", bad)
        with pytest.raises(ValueError, match="MUMDIA_NN_PARALLEL_THREADS"):
            w.resolve_parallel_threads(8)
    monkeypatch.setenv("MUMDIA_NN_PARALLEL_THREADS", "auto")
    monkeypatch.setattr(w, "performance_cores", lambda: None)
    monkeypatch.setattr(w, "physical_cores", lambda: 16)
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 256 * 1024 ** 3)
    workers, threads, sizing = w.resolve_parallel_plan(
        -1, 3, 8, 1_000_000, 377, 3, 8, "cpu")
    assert workers == 2 and threads == 8 and "MUMDIA_NN_PARALLEL=auto:" in sizing
    assert w.resolve_parallel_plan(0, 3, 8, 1_000_000, 377, 3, 8, "cpu") == (0, 0, None)


def test_scan_init_features_column_blocked_matches_full_scan_and_caps_block_width(tmp_path):
    """`scan_init_features` matches `n_targets_at_many` and caps every gathered block."""
    w = _import_worker()
    rng = np.random.default_rng(7)
    n_rows, n_cols = 20_000, 17
    y = np.zeros(n_rows, dtype=np.float32)
    y[:4_000] = 1.0
    rng.shuffle(y)
    base = rng.standard_normal((n_rows, n_cols), dtype=np.float32)
    signal = (y * 3.0 + rng.standard_normal(n_rows)).astype(np.float32)
    # Earlier exact duplicate (col 2 == col 5) verifies lowest-column tie-break;
    # col 8 mirrors -signal; col 11 has heavy rounding ties.
    base[:, 5] = signal
    base[:, 2] = signal
    base[:, 8] = -signal
    base[:, 11] = np.round(signal, 0)
    mirror_pos = np.zeros((n_rows, n_cols), dtype=np.float32)
    mirror_pos[:, 4] = np.where(y == 1.0, 1.0, -1.0)
    mirror_tie = np.zeros((n_rows, n_cols), dtype=np.float32)
    # Symmetric +/-1 values around zero yield identical target counts for both signs.
    sym = rng.standard_normal(n_rows).astype(np.float32)
    mirror_tie[:, 3] = sym * (2.0 * (np.arange(n_rows) % 2) - 1.0)
    zero_sig = np.zeros((n_rows, n_cols), dtype=np.float32)

    mm_path = tmp_path / "init_scan.mm"
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=base.shape)
    mm[:] = base
    mm.flush()
    row_idx = np.arange(0, n_rows, 2, dtype=np.int64)
    ysamp = y[row_idx]
    row_bytes = len(row_idx) * 4

    class _BlockSpy:
        def __init__(self, arr, max_cols, max_nbytes):
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.max_cols = max_cols
            self.max_nbytes = max_nbytes
            self.calls = 0

        def __getitem__(self, key):
            blk = self._arr[key]
            self.calls += 1
            assert blk.ndim == 2
            assert blk.shape[1] <= self.max_cols
            assert blk.nbytes <= self.max_nbytes
            return blk

    for mat in (base, mm, zero_sig, mirror_pos, mirror_tie):
        for workers in (1, 3):
            for topk in (0, 500):
                want = w.n_targets_at_many(
                    np.ascontiguousarray(mat[row_idx]), ysamp, 0.05,
                    topk=topk, workers=workers,
                )
                for max_bytes in (512 << 20, row_bytes * 3, row_bytes, 1):
                    block_cols = max(1, max_bytes // row_bytes)
                    if len(row_idx) * n_cols * 4 <= max_bytes:
                        spy_cols, spy_bytes = n_cols, max_bytes
                    else:
                        spy_cols = block_cols
                        spy_bytes = max(max_bytes, row_bytes)
                    spy = _BlockSpy(mat, spy_cols, spy_bytes)
                    got = w.scan_init_features(
                        spy, row_idx, ysamp, 0.05, topk=topk, workers=workers,
                        max_bytes=max_bytes,
                    )
                    assert got == want
                    assert spy.calls >= 1
    del mm


def test_auto_parallel_processes_per_child_accounts_for_per_row_and_pregather_bounds(
    monkeypatch,
):
    """`per_child` includes per-row arrays and the disjoint init-scan / pregather cap."""
    w = _import_worker()
    gib = 1024 ** 3
    monkeypatch.setattr(w, "performance_cores", lambda: None)
    monkeypatch.setattr(w, "physical_cores", lambda: 64)
    # 50M x 377 matrix = 70.22 GiB; 100 GiB avail leaves 29.78 GiB.
    # per_child = 1 GiB + 50M*48 B + 8 GiB = 11.24 GiB -> k=2 (old 9 GiB gave 3).
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 100 * gib)
    k, why = w.auto_parallel_processes(6, 1, 50_000_000, 377, 3, 8, "cpu")
    assert k == 2 and "bounded by" in why, why
    # 30M x 100 matrix = 11.18 GiB; 16 GiB avail leaves 4.82 GiB.
    # per_child = 1 GiB + 30M*48 B + 512 MiB = 2.84 GiB -> k=1 (old 1 GiB gave 4).
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 16 * gib)
    k, why = w.auto_parallel_processes(6, 1, 30_000_000, 100, 3, 0, "cpu")
    assert k == 1 and "bounded by" in why, why
    # Non-positive and non-finite pregather_gb never raise.
    monkeypatch.setattr(w, "available_ram_bytes", lambda: 200 * gib)
    assert w.auto_parallel_processes(3, 1, 1_000_000, 377, 3, -5, "cpu")[0] >= 1
    assert w.auto_parallel_processes(3, 1, 1_000_000, 377, 3, float("inf"), "cpu")[0] >= 1


def test_workers_one_runs_in_process_skips_memmap_and_accepts_auto_parallel_threads(
    torch_available, tmp_path
):
    """`workers == 1` trains in-process, leaves raw files untouched, and matches k=2."""
    features, keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    _mark_in_place(raw)
    matrix = tmp_path / "identity.features.f32.npy"
    orig_bytes = matrix.read_bytes()

    base_env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_STREAM="0")
    out_one_auto = tmp_path / "one_auto.parquet"
    stdout_one, _ = run_worker_ok(
        "nn_rescore_worker.py", raw, out_one_auto,
        env=dict(base_env, MUMDIA_NN_PARALLEL="1", MUMDIA_NN_PARALLEL_THREADS="auto"),
    )
    assert "(in-process)" in stdout_one
    assert "trained in child" not in stdout_one
    assert "6_parallel_folds_wall" not in stdout_one
    assert "init_feature_scan" in stdout_one and "train" in stdout_one
    assert matrix.read_bytes() == orig_bytes
    assert not [p.name for p in tmp_path.iterdir()
                if p.name.endswith(".feat.mm") or ".par." in p.name]

    out_two_auto = tmp_path / "two_auto.parquet"
    run_worker_ok(
        "nn_rescore_worker.py", raw, out_two_auto,
        env=dict(base_env, MUMDIA_NN_PARALLEL="2", MUMDIA_NN_PARALLEL_THREADS="auto"),
    )
    _assert_same_scores(out_one_auto, out_two_auto, n, "workers=1 in-process (auto threads)")

    # Recreate pristine raw bytes (the k=2 in-place run above standardised `matrix`).
    matrix.write_bytes(orig_bytes)
    out_one_t1 = tmp_path / "one_t1.parquet"
    out_two_t1 = tmp_path / "two_t1.parquet"
    run_worker_ok(
        "nn_rescore_worker.py", raw, out_one_t1,
        env=dict(base_env, MUMDIA_NN_PARALLEL="1", MUMDIA_NN_PARALLEL_THREADS="1"),
    )
    assert matrix.read_bytes() == orig_bytes
    run_worker_ok(
        "nn_rescore_worker.py", raw, out_two_t1,
        env=dict(base_env, MUMDIA_NN_PARALLEL="2", MUMDIA_NN_PARALLEL_THREADS="1"),
    )
    _assert_same_scores(out_one_t1, out_two_t1, n, "workers=1 in-process (threads=1)")


def test_run_fold_releases_init_sample_before_training(torch_available, monkeypatch):
    """`run_fold` must not retain init-scan locals once training epochs begin."""
    import inspect
    import torch

    w = _import_worker()
    rng = np.random.default_rng(11)
    n, nf = 400, 8
    y = np.zeros(n, dtype=np.float32)
    y[:200] = 1.0
    rng.shuffle(y)
    X = rng.standard_normal((n, nf), dtype=np.float32)
    X[:, 0] = (y * 4.0 + rng.standard_normal(n)).astype(np.float32)
    fold = (np.arange(n) % 2).astype(np.int16)
    feat_cols = [f"f{j}" for j in range(nf)]
    cfg = w._TrainConfig(
        FOLDS=2, TRAIN_SUB=0.0, WARM=False, WARM_EPOCHS=0,
        NEG_RATIO=0.0, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=1,
        EPOCHS=3, HIDDEN=[8], DROPOUT=0.0, LR=1e-3, WD=0.0, BATCH=64,
        TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=False,
        EARLY_STOP_TOL=0.0, PREGATHER_GB=1.0, CLAMP_TINY=1e-20,
        FINAL_POOL_SCORE=False, SELECT="window", GATHER="torch", DEVICE="cpu",
        DEBUG_DENORMALS=False, SCAN_THREADS=1,
        SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 20,
        INIT_SAMPLE=100,
    )
    leaked = []
    real_clamp = w._clamp_tiny

    def _spy_clamp(model, threshold, opt=None):
        frame = inspect.currentframe()
        try:
            while frame is not None:
                if frame.f_code.co_name == "run_fold":
                    leaked.append(
                        {"Xsamp", "ysamp", "init_idx", "positions"} & set(frame.f_locals)
                    )
                    break
                frame = frame.f_back
        finally:
            del frame
        return real_clamp(model, threshold, opt)

    monkeypatch.setattr(w, "_clamp_tiny", _spy_clamp)
    for cap in (512 << 20, 1024):
        leaked.clear()
        monkeypatch.setattr(w, "_INIT_SCAN_CAP_BYTES", cap)
        run_fold = w._build_trainer(torch, cfg, X, False, y, fold, feat_cols, keyed_shuffle=True)
        run_fold(0, 0)
        assert leaked and all(not s for s in leaked), leaked


def test_parallel_parent_unmaps_memmap_and_skips_temp_flush(
    torch_available, tmp_path, monkeypatch
):
    """Parent unmaps `Xs`/`X` before spawning children and never calls memmap `.flush()`."""
    import inspect
    import nn_rescore_worker as w

    features, keys, n = _identity_pool(tmp_path)
    out_par = tmp_path / "par_noflush.parquet"
    env = dict(IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys),
               MUMDIA_NN_STREAM="0", MUMDIA_NN_PARALLEL="2",
               MUMDIA_NN_PARALLEL_THREADS="1")
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "nn_rescore_worker.py"), str(features), str(out_par)])

    def _forbid_flush(self):
        raise AssertionError("temp memmap must not call synchronous flush()")

    monkeypatch.setattr(np.memmap, "flush", _forbid_flush)
    saw_unmapped = []
    real_train = w._train_in_processes

    def _spy_train(*args, **kwargs):
        frame = inspect.currentframe()
        try:
            while frame is not None:
                if frame.f_code.co_name == "main":
                    assert frame.f_locals["Xs"] is None and frame.f_locals["X"] is None
                    saw_unmapped.append(True)
                    break
                frame = frame.f_back
        finally:
            del frame
        return real_train(*args, **kwargs)

    monkeypatch.setattr(w, "_train_in_processes", _spy_train)
    w._LEFTOVERS.clear()
    w.main()
    assert saw_unmapped == [True]
    assert_complete_finite_coverage(out_par, n, sidecar="nn_rescore_worker[parent_unmap]")

    tsv = _identity_tsv(tmp_path, features)
    out_tsv = tmp_path / "tsv_stream_noflush.parquet"
    monkeypatch.setenv("MUMDIA_NN_STREAM", "1")
    monkeypatch.setenv("MUMDIA_NN_PARALLEL", "1")
    monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "nn_rescore_worker.py"), str(tsv), str(out_tsv)])
    w._LEFTOVERS.clear()
    w.main()
    assert_complete_finite_coverage(out_tsv, n, sidecar="nn_rescore_worker[tsv_stream_noflush]")


def _raw_handoff_v2_of(tmp_path, features, keys_path, *, drop_cols=(), in_place=False, stem="v2"):
    """Build a RawHandoff v2 directory entry: `[Label: int8, fold_key: uint32]` metadata."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(features))
    all_feats = [c for c in tbl.column_names if c not in _HANDOFF_META]
    drop_set = set(drop_cols)
    feats = [c for c in all_feats if c not in drop_set]
    n = tbl.num_rows
    mat = np.empty((n, len(feats)), np.float32)
    for j, c in enumerate(feats):
        mat[:, j] = tbl.column(c).combine_chunks().to_numpy(zero_copy_only=False)
    mat_path = tmp_path / (stem + ".features.f32.npy")
    meta_path = tmp_path / (stem + ".features.meta.parquet")
    np.save(mat_path, mat)
    labels = tbl.column("Label").to_numpy().astype(np.int8)
    fold_keys = pq.read_table(str(keys_path)).column("fold_key").to_numpy().astype(np.uint32)
    pq.write_table(
        pa.table({
            "Label": pa.array(labels, type=pa.int8()),
            "fold_key": pa.array(fold_keys, type=pa.uint32()),
        }),
        str(meta_path),
    )
    md = pq.ParquetFile(str(features)).metadata
    names = pq.read_schema(str(features)).names
    lo, hi = [], []
    for c in feats:
        j = names.index(c)
        mins = [md.row_group(g).column(j).statistics.min for g in range(md.num_row_groups)]
        maxs = [md.row_group(g).column(j).statistics.max for g in range(md.num_row_groups)]
        lo.append(float(min(mins)))
        hi.append(float(max(maxs)))
    desc = tmp_path / (stem + ".features.raw.json")
    desc.write_text(json.dumps({
        "format": "mumdia-raw-f32",
        "version": 2,
        "rows": n,
        "features": feats,
        "dropped_constant_cols": [c for c in all_feats if c in drop_set],
        "features_file": mat_path.name,
        "metadata_file": meta_path.name,
        "row_group_rows": md.row_group(0).num_rows,
        "in_place": bool(in_place),
        "min": lo,
        "max": hi,
    }), encoding="utf-8")
    return desc, n


@pytest.mark.parametrize("backend", ["in-memory", "stream"])
@pytest.mark.parametrize("in_place", [False, True])
def test_raw_handoff_v2_with_prepruned_constants_scores_bit_identical_to_parquet_and_v1(
    torch_available, tmp_path, monkeypatch, backend, in_place
):
    """RawHandoff v2 (`RS-09` + `RS-10`) matches parquet & v1 byte for byte."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    import nn_rescore_worker as w

    features, keys, n = _identity_pool_f32(tmp_path)
    raw_v1 = _raw_handoff_of(tmp_path, features, version=1)
    raw_v2, _ = _raw_handoff_v2_of(
        tmp_path, features, keys, drop_cols=("f07",), in_place=in_place, stem="v2_main"
    )
    # Disable FTZ on all three when checking `col_idx is None` so `f12` stays non-constant
    # and zero extra constant columns remain after `f07` was pre-pruned.
    base_env = dict(
        IDENTITY_ENV,
        MUMDIA_NN_STREAM="1" if backend == "stream" else "0",
        MUMDIA_NN_FLUSH_DENORMAL="0" if in_place else "1",
    )
    env_ref = dict(base_env, MUMDIA_NN_FOLD_KEYS=str(keys))
    env_v2 = dict(base_env)
    env_v2.pop("MUMDIA_NN_FOLD_KEYS", None)
    if in_place and backend == "in-memory":
        env_ref["MUMDIA_NN_PARALLEL"] = "2"
        env_v2["MUMDIA_NN_PARALLEL"] = "2"

    ref_pq = tmp_path / "ref_pq.parquet"
    ref_v1 = tmp_path / "ref_v1.parquet"
    out_v2 = tmp_path / "out_v2.parquet"
    out_pq, _ = run_worker_ok("nn_rescore_worker.py", features, ref_pq, env=env_ref)
    out_v1_txt, _ = run_worker_ok("nn_rescore_worker.py", raw_v1, ref_v1, env=env_ref)
    out_v2_txt, _ = run_worker_ok("nn_rescore_worker.py", raw_v2, out_v2, env=env_v2)

    assert "no fold-key file" not in out_v2_txt
    drop_pq = [ln for ln in out_pq.splitlines() if "constant feature column" in ln]
    drop_v1 = [ln for ln in out_v1_txt.splitlines() if "constant feature column" in ln]
    drop_v2 = [ln for ln in out_v2_txt.splitlines() if "constant feature column" in ln]
    assert drop_v2 == drop_pq == drop_v1 and drop_v2 and "f07" in drop_v2[0], (
        drop_pq, drop_v1, drop_v2
    )
    _assert_same_scores(ref_pq, out_v2, n, f"raw v2 vs parquet ({backend}, in_place={in_place})")
    _assert_same_scores(ref_v1, out_v2, n, f"raw v2 vs v1 ({backend}, in_place={in_place})")

    if in_place and backend == "stream":
        # Verify `fill_raw_in_place` receives `col_idx is None` (zero repack/rewrite pass).
        # Pre-prune both `f07` and FTZ-constant `f12` under the default `FLUSH_DENORMAL=1`
        # so zero extra constants remain regardless of prior in-process MXCSR FTZ state.
        raw_v2_spy, _ = _raw_handoff_v2_of(
            tmp_path, features, keys, drop_cols=("f07", "f12"), in_place=True, stem="v2_spy"
        )
        env_spy = dict(env_v2, MUMDIA_NN_FLUSH_DENORMAL="1", MUMDIA_NN_PARALLEL="1")
        ref_spy = tmp_path / "ref_spy.parquet"
        run_worker_ok(
            "nn_rescore_worker.py",
            features,
            ref_spy,
            env=dict(env_spy, MUMDIA_NN_FOLD_KEYS=str(keys)),
        )
        seen_col_idx = []
        real_fill = w.fill_raw_in_place

        def _spy_fill(matrix, col_idx, *args, **kwargs):
            seen_col_idx.append(col_idx)
            return real_fill(matrix, col_idx, *args, **kwargs)

        monkeypatch.setattr(w, "fill_raw_in_place", _spy_fill)
        for k, v in env_spy.items():
            monkeypatch.setenv(k, str(v))
        monkeypatch.delenv("MUMDIA_NN_FOLD_KEYS", raising=False)
        out_spy = tmp_path / "out_v2_spy.parquet"
        monkeypatch.setattr(
            sys, "argv", [str(SCRIPTS / "nn_rescore_worker.py"), str(raw_v2_spy), str(out_spy)]
        )
        w._LEFTOVERS.clear()
        w.main()
        assert len(seen_col_idx) == 1 and seen_col_idx[0] is None, seen_col_idx
        _assert_same_scores(ref_spy, out_spy, n, "raw v2 in-place spy")

    if not in_place and backend == "stream":
        # External `MUMDIA_NN_FOLD_KEYS` override on v2 works cleanly.
        fk_override = tmp_path / "override_fk.parquet"
        alt_keys = (np.arange(n, dtype=np.uint32) * 3 + 1) % 7
        pq.write_table(pa.table({"fold_key": pa.array(alt_keys, pa.uint32())}), str(fk_override))
        out_ovr = tmp_path / "out_v2_ovr.parquet"
        out_v1_ovr = tmp_path / "out_v1_ovr.parquet"
        env_ovr = dict(base_env, MUMDIA_NN_FOLD_KEYS=str(fk_override))
        run_worker_ok("nn_rescore_worker.py", raw_v1, out_v1_ovr, env=env_ovr)
        run_worker_ok("nn_rescore_worker.py", raw_v2, out_ovr, env=env_ovr)
        _assert_same_scores(out_v1_ovr, out_ovr, n, "raw v2 external fold_keys override")

        # Corrupt v2 missing `fold_key` in meta parquet is refused.
        bad_meta = tmp_path / "corrupt_v2.features.meta.parquet"
        pq.write_table(pa.table({"Label": pa.array(np.ones(n, np.int8), pa.int8())}), str(bad_meta))
        desc = json.loads(raw_v2.read_text(encoding="utf-8"))
        desc["metadata_file"] = bad_meta.name
        bad_desc = tmp_path / "corrupt_v2.features.raw.json"
        bad_desc.write_text(json.dumps(desc), encoding="utf-8")
        with pytest.raises(ValueError, match="fold_key"):
            w.read_raw_handoff(bad_desc)


@pytest.mark.parametrize("stream", ["0", "1"])
@pytest.mark.parametrize("parallel", ["0", "1", "2"])
def test_sorted_superbatch_training_is_bit_identical_to_pregather(
    torch_available, tmp_path, stream, parallel
):
    """Sorted super-batch training matches full pregather byte for byte."""
    import nn_rescore_worker as w

    features, _keys, n = _identity_pool(tmp_path)
    nf = 14
    batch = int(IDENTITY_ENV["MUMDIA_NN_BATCH"])
    # Pick a tiny `PREGATHER_GB` so `sb_rows` is strictly between `batch` and `n_use` (~2*batch).
    sb_target_bytes = 2 * batch * nf * 4 * 4  # divided by 4 inside `_superbatch_rows`
    mid_gb = sb_target_bytes / (1024 ** 3)
    sb_check = w._superbatch_rows(n // 2, nf, batch, mid_gb)
    assert batch < sb_check < n // 2, (batch, sb_check, n // 2)

    base_env = dict(
        IDENTITY_ENV,
        MUMDIA_NN_STREAM=stream,
        MUMDIA_NN_PARALLEL=parallel,
        MUMDIA_NN_PARALLEL_THREADS="1",
    )
    outs = {}
    for label, pg in [("pg8", "8"), ("pg0", "0"), ("mid", repr(mid_gb))]:
        out = tmp_path / f"sb_{stream}_{parallel}_{label}.parquet"
        run_worker_ok(
            "nn_rescore_worker.py",
            features,
            out,
            env=dict(base_env, MUMDIA_NN_PREGATHER_GB=pg),
        )
        outs[label] = out
    _assert_same_scores(outs["pg8"], outs["pg0"], n, f"pg8 vs pg0 ({stream}/{parallel})")
    _assert_same_scores(outs["pg8"], outs["mid"], n, f"pg8 vs mid ({stream}/{parallel})")


def test_sorted_superbatch_spy_gathers_ascending_and_preserves_perm_order(
    torch_available, monkeypatch
):
    """Non-pregather super-batching reads `X` in strictly ascending order and feeds `perm` order."""
    import torch
    import nn_rescore_worker as w

    rng = np.random.default_rng(7)
    n, nf, batch = 128, 6, 16
    raw_X = rng.standard_normal((n, nf), dtype=np.float32)
    # Alternate pairs so BOTH folds (even & odd rows) have 50% targets and 50% decoys.
    y = ((np.arange(n) // 2) % 2 == 0).astype(np.float32)
    # Unique marker in column 0 lets us identify exact row order inside every minibatch.
    raw_X[:, 0] = np.arange(n, dtype=np.float32) * 10.0 + y
    raw_X[:, 1] = y * 5.0
    fold = (np.arange(n) % 2).astype(np.int16)
    gather_calls = []

    class _SpyMatrix:
        shape = raw_X.shape
        dtype = raw_X.dtype

        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                return raw_X[idx]
            arr = np.asarray(idx, dtype=np.int64)
            gather_calls.append(arr.copy())
            return raw_X[arr]

    seen_first_col = []
    real_linear_forward = torch.nn.Linear.forward

    def _spy_linear_forward(self, inp):
        if self.in_features == nf:
            seen_first_col.append(inp[:, 0].detach().cpu().numpy().copy())
        return real_linear_forward(self, inp)

    sb_perms = []
    real_argsort = np.argsort

    def _spy_argsort(arr, *args, **kwargs):
        a = np.asarray(arr)
        if a.ndim == 1 and a.dtype.kind in ("i", "u"):
            sb_perms.append(a.copy())
        return real_argsort(arr, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Linear, "forward", _spy_linear_forward)
    monkeypatch.setattr(np, "argsort", _spy_argsort)
    # Size `PREGATHER_GB` so `pregather=False` and `sb_rows == 2 * batch` (< training size).
    cfg = w._TrainConfig(
        FOLDS=2, TRAIN_SUB=0.0, WARM=False, WARM_EPOCHS=0,
        NEG_RATIO=0.0, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=1,
        EPOCHS=2, HIDDEN=[8], DROPOUT=0.0, LR=1e-3, WD=0.0, BATCH=batch,
        TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=False,
        EARLY_STOP_TOL=0.0, PREGATHER_GB=0.0, CLAMP_TINY=1e-20,
        FINAL_POOL_SCORE=False, SELECT="window", GATHER="torch", DEVICE="cpu",
        DEBUG_DENORMALS=False, SCAN_THREADS=1,
        SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 20,
        INIT_SAMPLE=100,
    )
    np.random.seed(0)
    run_fold = w._build_trainer(
        torch, cfg, _SpyMatrix(), False, y, fold, [f"f{j}" for j in range(nf)]
    )
    gather_calls.clear()
    seen_first_col.clear()
    sb_perms.clear()
    run_fold(0, 0)
    assert sb_perms, "expected super-batch argsort calls in train_model"
    assert gather_calls, "expected super-batch gathers on _SpyMatrix"
    for idx_arr in gather_calls:
        assert np.all(idx_arr[:-1] <= idx_arr[1:]), f"gather not ascending: {idx_arr}"
    # Every super-batch `sb_perm` captured by `np.argsort` was gathered sorted and fed
    # to the first linear layer in its exact unsorted `sb_perm` row order.
    expected_batches = [
        raw_X[sp[j:j + batch], 0]
        for sp in sb_perms
        for j in range(0, len(sp), batch)
    ]
    for want in expected_batches:
        assert any(np.array_equal(got, want) for got in seen_first_col), (
            f"minibatch order did not match exact perm order: {want}"
        )


def test_cuda_pregather_vram_cap_and_superbatch_sizing():
    """Unit test CUDA VRAM cap (65% of free) and `_superbatch_rows` rounding (CPU-safe)."""
    import nn_rescore_worker as w

    gib = 1024 ** 3
    assert w._pregather_budget_bytes(8, "cpu") == 8 * gib
    assert w._pregather_budget_bytes(0, "cpu") == 0
    assert w._pregather_budget_bytes(-1, "cpu") == 0
    assert w._pregather_budget_bytes(float("nan"), "cpu") == 0
    assert w._pregather_budget_bytes(float("inf"), "cpu") == 1 << 60
    assert w._pregather_budget_bytes(8, "cuda", lambda: (8 * gib, 8 * gib)) == int(8 * gib * 0.65)
    assert w._pregather_budget_bytes(8, "cuda", lambda: (24 * gib, 24 * gib)) == 8 * gib
    assert w._pregather_budget_bytes(0, "cuda", lambda: (24 * gib, 24 * gib)) == 0
    assert w._pregather_budget_bytes(float("inf"), "cuda", lambda: (8 * gib, 8 * gib)) == int(
        8 * gib * 0.65
    )

    cap = 2 << 30
    assert w._superbatch_rows(1_000_000, 100, 4096, 0) == 4096
    assert w._superbatch_rows(1_000_000, 100, 4096, -1) == 4096
    assert w._superbatch_rows(1_000_000, 100, 4096, float("nan")) == 4096
    assert w._superbatch_rows(100, 100, 4096, 0) == 100
    sb_inf = w._superbatch_rows(10_000_000, 100, 4096, float("inf"), cap_bytes=cap)
    assert sb_inf % 4096 == 0 and sb_inf * 100 * 4 <= cap
    sb_mid = w._superbatch_rows(10_000_000, 100, 4096, 1.0, cap_bytes=cap)
    assert sb_mid % 4096 == 0 and sb_mid * 100 * 4 <= int(gib // 4)
    sb_cap = w._superbatch_rows(10_000_000, 100, 4096, 100.0, cap_bytes=cap)
    assert sb_cap == sb_inf


def test_stream_true_uses_torch_index_select_and_madvise_is_safe(torch_available, tmp_path):
    """`stream=True, GATHER='torch'` builds a non-None `X_t` over a memmap and matches numpy."""
    import torch
    import nn_rescore_worker as w

    rng = np.random.default_rng(19)
    n, nf = 512, 10
    mm_path = tmp_path / "stream_xt.mm"
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, nf))
    y = np.zeros(n, dtype=np.float32)
    y[:n // 2] = 1.0
    rng.shuffle(y)
    data = rng.standard_normal((n, nf), dtype=np.float32)
    data[:, 0] += y * 8.0
    mm[:] = data
    mm.flush()
    del mm
    mm_ro = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(n, nf))
    try:
        w._madvise_memmap(mm_ro, "sequential")
        w._madvise_memmap(mm_ro, "random")
        w._madvise_memmap(data, "sequential")
        w._madvise_memmap(data, "random")
        fold = (np.arange(n) % 2).astype(np.int16)
        feats = [f"f{j}" for j in range(nf)]
        make_cfg = lambda gather: w._TrainConfig(
            FOLDS=2, TRAIN_SUB=0.0, WARM=False, WARM_EPOCHS=0,
            NEG_RATIO=0.0, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=2,
            EPOCHS=12, HIDDEN=[8], DROPOUT=0.0, LR=1e-2, WD=0.0, BATCH=64,
            TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=False,
            EARLY_STOP_TOL=0.0, PREGATHER_GB=1.0, CLAMP_TINY=1e-20,
            FINAL_POOL_SCORE=False, SELECT="window", GATHER=gather, DEVICE="cpu",
            DEBUG_DENORMALS=False, SCAN_THREADS=1,
            SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 20,
            INIT_SAMPLE=100,
        )
        run_torch = w._build_trainer(
            torch, make_cfg("torch"), mm_ro, True, y, fold, feats, keyed_shuffle=True
        )
        run_numpy = w._build_trainer(
            torch, make_cfg("numpy"), mm_ro, True, y, fold, feats, keyed_shuffle=True
        )
        assert run_torch.__closure__ is not None
        x_t_cells = []
        for fn_name, fn_cell in zip(run_torch.__code__.co_freevars, run_torch.__closure__):
            if fn_name in ("train_model", "score_idx"):
                fn = fn_cell.cell_contents
                for nm, c in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
                    if nm == "X_t":
                        x_t_cells.append(c.cell_contents)
        assert x_t_cells and all(x is not None for x in x_t_cells)
        idx_t, s_t = run_torch(0, 0)
        idx_n, s_n = run_numpy(0, 0)
        assert np.array_equal(idx_t, idx_n)
        assert np.array_equal(s_t, s_n)
    finally:
        run_torch = run_numpy = x_t_cells = None
        del mm_ro


# ----------------------------------------- Wave 3E T3E-1 tests (PS-04..PS-08, PS-10)

def test_read_raw_handoff_header_only_and_fill_raw_matrix_file(tmp_path):
    """Header-only raw read omits `matrix`, rejects truncation, and `fill_raw_matrix_file`
    matches `fill_raw_matrix` byte-for-byte across layouts, threads, and buffer sizes."""
    w = _import_worker()
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)

    info_nomap = w.read_raw_handoff(raw, map_matrix=False)
    assert "data_offset" in info_nomap and info_nomap["data_offset"] > 0
    assert "matrix" not in info_nomap

    # Truncated `.npy` payload must raise ValueError without mapping.
    import json

    desc = json.loads(raw.read_text(encoding="utf-8"))
    npy_src = tmp_path / desc["features_file"]
    npy_trunc = tmp_path / "trunc.features.f32.npy"
    npy_trunc.write_bytes(npy_src.read_bytes()[:-8])
    bad_desc = tmp_path / "trunc.features.raw.json"
    bad_desc.write_text(
        json.dumps(dict(desc, features_file=npy_trunc.name)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected a C-order"):
        w.read_raw_handoff(bad_desc, map_matrix=False)

    info_map = w.read_raw_handoff(raw, map_matrix=True)
    mat = info_map["matrix"]
    all_nf = len(info_map["features"])
    data_offset = info_nomap["data_offset"]
    row_bytes = all_nf * 4

    for col_idx in (None, np.asarray([0, 2, 3, 5, 9], dtype=np.intp)):
        nf = all_nf if col_idx is None else len(col_idx)
        for group_rows, chunk in ((32, 70), (200, 64)):
            want = np.empty((n, nf), np.float32)
            w1, w2 = w.fill_raw_matrix(mat, col_idx, n, chunk, want, group_rows, threads=1)
            for threads in (1, 3):
                for max_buf in (w._RAW_READ_BUF_BYTES, 48 * row_bytes, 1):
                    got = np.empty((n, nf), np.float32)
                    g1, g2 = w.fill_raw_matrix_file(
                        str(npy_src), data_offset, n, all_nf, col_idx, chunk, got,
                        group_rows, threads=threads, max_buf_bytes=max_buf,
                    )
                    assert got.tobytes() == want.tobytes(), (col_idx, group_rows, chunk, threads, max_buf)
                    assert g1.tobytes() == w1.tobytes() and g2.tobytes() == w2.tobytes()

    # Empty n=0 returns zero moments cleanly.
    empty = np.empty((0, all_nf), np.float32)
    e1, e2 = w.fill_raw_matrix_file(
        str(npy_src), data_offset, 0, all_nf, None, 64, empty, 128, threads=2
    )
    assert np.array_equal(e1, np.zeros(all_nf, np.float64))
    assert np.array_equal(e2, np.zeros(all_nf, np.float64))
    del mat, info_map


def test_truncate_raw_in_place_reclaims_trailing_bytes(tmp_path):
    """After closing `source` and `out`, `truncate_raw_in_place` shrinks a subset `.npy`."""
    import os

    w = _import_worker()
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    info = w.read_raw_handoff(raw, map_matrix=True)
    idx = np.asarray([0, 2, 3, 5, 9], dtype=np.intp)
    nf = len(idx)
    data_offset = info["data_offset"]
    want = np.empty((n, nf), np.float32)
    w1, w2 = w.fill_raw_matrix(info["matrix"], idx, n, 7, want, 64, threads=2)
    del info["matrix"]

    source, out = w.open_raw_in_place(info, nf)
    path = info["features_file"]
    orig_size = os.path.getsize(path)
    g1, g2 = w.fill_raw_in_place(
        source, idx, n, 7, out, 64, threads=2,
        path=path, data_offset=data_offset, stream=True,
    )
    del source, out
    w.truncate_raw_in_place(path, data_offset, n, nf)
    want_size = data_offset + n * nf * 4
    assert os.path.getsize(path) == want_size < orig_size
    reopened = np.memmap(path, dtype=np.float32, mode="r", offset=data_offset, shape=(n, nf))
    try:
        assert np.asarray(reopened).tobytes() == want.tobytes()
        assert g1.tobytes() == w1.tobytes() and g2.tobytes() == w2.tobytes()
    finally:
        del reopened


def test_fill_and_standardise_raw_matrix_file_matches_two_step(tmp_path):
    """Fused 2-pass raw loader+standardiser matches `fill_raw_matrix` + `standardise_matrix`."""
    w = _import_worker()
    features, _keys, n = _identity_pool_f32(tmp_path)
    raw = _raw_handoff_of(tmp_path, features)
    info = w.read_raw_handoff(raw, map_matrix=True)
    mat = info["matrix"]
    all_nf = len(info["features"])
    data_offset = info["data_offset"]
    npy_path = info["features_file"]
    row_bytes = all_nf * 4

    for col_idx in (None, np.asarray([0, 2, 3, 5, 9, 10, 11, 12], dtype=np.intp)):
        nf = all_nf if col_idx is None else len(col_idx)
        want = np.empty((n, nf), np.float32)
        w1, w2 = w.fill_raw_matrix(mat, col_idx, n, 700, want, 1500, threads=1)
        wmean, wstd = w.moments_to_mean_std(w1, w2, n)
        w.standardise_matrix(want, wmean, wstd, 700, threads=1)
        for threads in (1, 3):
            for avail in (1, 10 ** 12):
                for max_buf in (w._RAW_READ_BUF_BYTES, 40 * row_bytes, 1):
                    mm_path = tmp_path / f"fused_{nf}_{threads}_{avail}_{max_buf}.mm"
                    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, nf))
                    try:
                        g1, g2 = w.fill_and_standardise_raw_matrix_file(
                            npy_path, data_offset, n, all_nf, col_idx, 700, mm, 1500,
                            threads=threads, avail_bytes=avail, max_buf_bytes=max_buf,
                        )
                        assert g1.tobytes() == w1.tobytes() and g2.tobytes() == w2.tobytes()
                        assert np.asarray(mm).tobytes() == want.tobytes()
                    finally:
                        del mm
    del mat, info


def test_auto_stream_threshold_respects_swap_and_pagefile(monkeypatch):
    """`auto_stream_threshold_gb` caps by Linux swap or Windows commit limit."""
    w = _import_worker()
    gib = 1024 ** 3

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (64 * gib, 0, None))
    assert w.available_ram_bytes() == 64 * gib
    gb, why = w.auto_stream_threshold_gb(4)
    assert gb == pytest.approx(51.2) and "swap" in why

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (64 * gib, 20 * gib, None))
    gb, why = w.auto_stream_threshold_gb(4)
    assert gb == pytest.approx(64.4) and "swap" in why

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (64 * gib, None, 40 * gib))
    gb, why = w.auto_stream_threshold_gb(4)
    assert gb == pytest.approx(34.0) and "commit" in why

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (64 * gib, None, None))
    gb, why = w.auto_stream_threshold_gb(4)
    assert gb == pytest.approx(128.0) and "2x" in why

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (64 * gib, 0, None))
    gb, _why = w.auto_stream_threshold_gb(99)
    assert gb == 99

    monkeypatch.setattr(w, "available_memory_bytes", lambda: (None, None, None))
    assert w.available_ram_bytes() is None
    assert w.auto_stream_threshold_gb(4)[0] == 4


def test_row_ids_uint32_and_folds_arrow_peptides_parity():
    """`_row_ids` yields `uint32` with overflow check; `_folds_arrow_peptides` matches scalar."""
    import pyarrow as pa

    w = _import_worker()
    ids = w._row_ids(pa.array(["psm_0", "runA_42", "x_4294967295"], type=pa.string()))
    assert ids.dtype == np.uint32
    assert ids.tolist() == [0, 42, 4294967295]
    with pytest.raises(pa.ArrowInvalid):
        w._row_ids(pa.array(["psm_4294967296"], type=pa.string()))

    peps = [
        "[Acetyl]-PEPK",
        "R.PEPTIDEK.G",
        "-.PEPK.-",
        "[Acetyl]-PEPK",
        "R.PE[UNIMOD:21]PTIDEK.G",
        "-.DECOY_KEDITPEP.-",
    ]
    for folds in (2, 3, 5):
        arr = pa.array(peps, type=pa.string())
        got = w._folds_arrow_peptides(arr, folds)
        want = np.array([w.peptide_fold(p, folds) for p in peps], dtype=np.int16)
        assert got.dtype == np.int16 and np.array_equal(got, want)

        peps_null = peps + [None, "-.PEPK.-"]
        arr_null = pa.array(peps_null, type=pa.string())
        got_null = w._folds_arrow_peptides(arr_null, folds)
        want_null = np.array([w.peptide_fold(p, folds) for p in peps_null], dtype=np.int16)
        assert got_null.dtype == np.int16 and np.array_equal(got_null, want_null)

        empty = w._folds_arrow_peptides(pa.array([], type=pa.string()), folds)
        assert empty.dtype == np.int16 and empty.shape == (0,)


def test_n_targets_at_col_certified_window_matches_argsort_exactly():
    """Certified-window `n_targets_at_col` and tiled `n_targets_at_many` match naive argsort."""
    w = _import_worker()
    rng = np.random.default_rng(23)

    def naive_col(col, tgt, fdr):
        order = np.argsort(-col, kind="stable")
        return w._count_at_fdr_sorted(tgt[order], fdr)[0]

    for kind in ("ties", "coarse", "normal"):
        for fdr in (0.0, 0.001, 0.01, 0.05, 0.2):
            for _ in range(15):
                n = int(rng.integers(20, 4000))
                tgt = rng.random(n) < rng.uniform(0.2, 0.8)
                col = _awkward_scores(rng, n, kind)
                col[tgt] += np.float32(rng.uniform(0.0, 2.5))
                orig = col.copy()
                assert w.n_targets_at_col(col, tgt, fdr) == naive_col(col, tgt, fdr)
                assert col.view(np.uint32).tobytes() == orig.view(np.uint32).tobytes()
                col_nan = col.copy()
                col_nan[int(rng.integers(0, n))] = np.float32(np.nan)
                assert w.n_targets_at_col(col_nan, tgt, fdr) == naive_col(col_nan, tgt, fdr)

    # Boundary case where `(cd + 1) / ct <= fdr` and `(cd + 1) <= fdr * ct` can differ by 1 ULP.
    for ct in (7, 10, 49, 100, 333):
        for cd in (0, 1, 2, 3, 5):
            fdr = (cd + 1) / ct
            tgt_b = np.array([True] * ct + [False] * (cd + 3), dtype=bool)
            scores_b = np.zeros(len(tgt_b), dtype=np.float32)
            scores_b[:ct] = np.float32(2.0)
            scores_b[ct:ct + cd] = np.float32(1.5)
            scores_b[ct + cd] = np.float32(1.0)
            for f in (fdr, float(np.nextafter(fdr, 0.0)), float(np.nextafter(fdr, 1.0))):
                assert w.n_targets_at_col(scores_b, tgt_b, f) == naive_col(scores_b, tgt_b, f)

    # Tiled `n_targets_at_many` across 1, 15, 16, 17, 35 columns without mutating X.
    n = 1500
    tgt_m = rng.random(n) < 0.4
    for ncol in (1, 15, 16, 17, 35):
        X = np.column_stack([_awkward_scores(rng, n, "ties" if j % 2 == 0 else "normal")
                             for j in range(ncol)]).astype(np.float32)
        X[tgt_m, ncol // 2] += np.float32(1.8)
        if ncol >= 17:
            X[:, 16] = -X[:, 0]
        X_copy = X.copy()
        best_j, best_s, best_n = 0, 1, -1
        for j in range(ncol):
            for sign, c in ((1, naive_col(X[:, j], tgt_m, 0.05)),
                            (-1, naive_col(-X[:, j], tgt_m, 0.05))):
                if c > best_n:
                    best_n, best_j, best_s = c, j, sign
        want = (best_j, best_s, best_n)
        for workers in (1, 4):
            assert w.n_targets_at_many(X, tgt_m, 0.05, workers=workers) == want
            assert X.view(np.uint32).tobytes() == X_copy.view(np.uint32).tobytes()


def test_tda_q_inplace_matches_reference_exact():
    """In-place `tda_q` reproduces the float64 reference formula byte-for-byte."""
    w = _import_worker()
    rng = np.random.default_rng(31)

    def ref_tda_q(scores, is_target):
        order = np.argsort(-scores, kind="stable")
        t = is_target[order].astype(float)
        ct = np.cumsum(t)
        cd = np.cumsum(1 - t)
        fdr = (cd + 1) / np.maximum(ct, 1)
        q = np.minimum.accumulate(fdr[::-1])[::-1]
        out = np.empty_like(q)
        out[order] = q
        return out

    assert w.tda_q(np.zeros(0, np.float32), np.zeros(0, np.uint8)).tobytes() == (
        np.empty(0, dtype=np.float64).tobytes()
    )
    for kind in ("ties", "coarse", "normal"):
        for n in (1, 2, 17, 4000):
            s = _awkward_scores(rng, n, kind)
            s_nan = s.copy()
            s_nan[0] = -np.float32(np.nan)
            for arr in (s, s_nan):
                for tgt in (
                    (rng.random(n) < 0.5).astype(np.uint8),
                    np.ones(n, np.uint8),
                    np.zeros(n, np.uint8),
                ):
                    got_u8 = w.tda_q(arr, tgt)
                    got_f32 = w.tda_q(arr, tgt.astype(np.float32))
                    want = ref_tda_q(arr, tgt.astype(np.float32))
                    assert got_u8.dtype == np.float64
                    assert got_u8.tobytes() == want.tobytes(), (kind, n)
                    assert got_f32.tobytes() == want.tobytes(), (kind, n)


def test_mix_fold_keys_and_fold_keys_to_folds_parity():
    """Chunked `mix_fold_keys` and `_fold_keys_to_folds` match the one-shot definitions."""
    w = _import_worker()

    def ref_mix(keys):
        z = keys.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

    keys_u32 = np.array(
        [0, 1, 2, 3, 7, 42, 65535, 2 ** 31 - 1, 2 ** 32 - 2, 2 ** 32 - 1] * 3,
        dtype=np.uint32,
    )
    keys_u64 = np.array(
        [0, 1, 2 ** 32 - 1, 2 ** 32, 2 ** 63 - 1, 2 ** 64 - 1] * 4,
        dtype=np.uint64,
    )
    for arr in (keys_u32, keys_u64, np.zeros(0, np.uint32)):
        with np.errstate(over="ignore"):
            want_mix = ref_mix(arr)
        assert w.mix_fold_keys(arr, chunk=7).tobytes() == want_mix.tobytes()

    even_keys = np.arange(0, 100, 2, dtype=np.uint32)
    balanced_keys = np.arange(0, 100, dtype=np.uint32)
    for keys in (balanced_keys, even_keys, keys_u32, keys_u64, np.zeros(0, np.uint32)):
        for folds in (1, 2, 3, 4):
            want = (w.fold_keys_for(keys, folds) % folds).astype(np.int16)
            got = w._fold_keys_to_folds(keys, folds, chunk=7)
            assert got.dtype == np.int16 and got.tobytes() == want.tobytes()


def test_rank_average_norm_into_matches_pandas_exact():
    """Chunked pure-NumPy average-tie rank norm matches `pd.Series.rank` byte-for-byte."""
    pd = pytest.importorskip("pandas")
    w = _import_worker()
    rng = np.random.default_rng(41)

    cases = [
        np.zeros(0, np.float32),
        np.array([3.5], np.float32),
        np.array([2.0, 1.0], np.float32),
        np.array([1.0, 1.0], np.float32),
        np.full(25, 4.0, np.float32),
        np.arange(25, dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0,
                  -0.0, +0.0, np.inf, np.inf, -np.inf, -np.inf, 0.0, 0.0, 0.0], np.float32),
        _awkward_scores(rng, 2500, "ties"),
        _awkward_scores(rng, 2500, "coarse"),
        _awkward_scores(rng, 2500, "normal"),
    ]
    nan_case = _awkward_scores(rng, 300, "ties")
    nan_case[[0, 17, 299]] = np.float32(np.nan)
    cases.append(nan_case)

    for s in cases:
        if len(s) == 0:
            acc = np.zeros(0, np.float64)
            w._rank_average_norm_into(s, acc, chunk=7)
            assert acc.shape == (0,)
            continue
        want = pd.Series(s).rank(method="average").to_numpy() / len(s)
        for chunk in (1, 3, 7, 1000):
            if len(s) > 100 and chunk < 7:
                continue
            acc = np.zeros(len(s), np.float64)
            w._rank_average_norm_into(s, acc, chunk=chunk)
            assert acc.tobytes() == want.tobytes(), (len(s), chunk)
        # Accumulation onto nonzero buffer matches addition.
        base = np.full(len(s), 0.25, np.float64)
        got = base.copy()
        w._rank_average_norm_into(s, got, chunk=7)
        assert got.tobytes() == (base + want).tobytes()


def test_block_moments_16col_tile_and_zero_nonfinite_fast_path(monkeypatch):
    """16-column `_block_moments` matches full float64 buffer; `_zero_nonfinite_moments`
    skips `np.isfinite(dst)` on finite blocks and zeroes non-finite cells accurately."""
    w = _import_worker()
    rng = np.random.default_rng(53)

    for nf in (1, 13, 16, 17, 387):
        ks = (0, 1, 700, 32768) if nf in (13, 387) else (0, 1, 700)
        for k in ks:
            dst = rng.normal(0.0, 1.0, (k, nf)).astype(np.float32)
            if k > 0:
                dst[0, 0] = np.float32(1e20)
                if k > 1:
                    dst[1, -1] = np.float32(1e-40)
            full = dst.astype(np.float64)
            want1 = full.sum(axis=0)
            np.square(full, out=full)
            want2 = full.sum(axis=0)
            g1, g2 = w._block_moments(dst)
            assert g1.tobytes() == want1.tobytes(), (k, nf)
            assert g2.tobytes() == want2.tobytes(), (k, nf)
            if k > 0:
                assert w._TLS.moments.shape[1] == min(16, nf)
    vars(w._TLS).pop("moments", None)

    # Spy `np.isfinite` on finite block: must only be called on `p2` (1D length nf).
    finite_dst = rng.normal(0.0, 1.0, (64, 17)).astype(np.float32)
    seen_shapes = []
    real_isfinite = np.isfinite

    def _spy_isfinite(x, *args, **kwargs):
        seen_shapes.append(np.asarray(x).shape)
        return real_isfinite(x, *args, **kwargs)

    monkeypatch.setattr(np, "isfinite", _spy_isfinite)
    p1, p2 = w._zero_nonfinite_moments(finite_dst)
    assert seen_shapes == [(17,)], seen_shapes
    full_f = finite_dst.astype(np.float64)
    assert p1.tobytes() == full_f.sum(axis=0).tobytes()
    assert p2.tobytes() == np.square(full_f).sum(axis=0).tobytes()

    # Non-finite cells (`inf`, `-inf`, `nan`) are zeroed and moments match cleaned block.
    bad_dst = finite_dst.copy()
    bad_dst[0, 0] = np.float32(np.inf)
    bad_dst[1, 5] = np.float32(-np.inf)
    bad_dst[2, 16] = np.float32(np.nan)
    seen_shapes.clear()
    b1, b2 = w._zero_nonfinite_moments(bad_dst)
    assert (64, 17) in seen_shapes
    assert np.isfinite(bad_dst).all()
    assert bad_dst[0, 0] == 0.0 and bad_dst[1, 5] == 0.0 and bad_dst[2, 16] == 0.0
    cleaned = bad_dst.astype(np.float64)
    assert b1.tobytes() == cleaned.sum(axis=0).tobytes()
    assert b2.tobytes() == np.square(cleaned).sum(axis=0).tobytes()
    vars(w._TLS).pop("moments", None)


def test_main_passes_read_ahead_pre_buffer_and_legacy_loader(tmp_path, monkeypatch):
    """`main()` forwards `READ_AHEAD`/`PRE_BUFFER` and dispatches `_fill_parquet_matrix_legacy`."""
    import types

    w = _import_worker()
    features, keys, n = _identity_pool(tmp_path)

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "0.0-stub"
    fake_cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.cuda = fake_cuda
    fake_torch.set_num_threads = lambda _t: None
    fake_torch.get_num_threads = lambda: 2
    fake_torch.set_flush_denormal = lambda _b: False
    fake_torch.manual_seed = lambda _s: None
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    calls = []

    def _spy_fill(pin_path, feat_cols, nrows, chunk, out, threads=1,
                  read_ahead=True, pre_buffer=True, initializer=None):
        calls.append(("fill", threads, read_ahead, pre_buffer))
        out.fill(0.0)
        nf = len(feat_cols)
        return np.zeros(nf, np.float64), np.full(nf, float(nrows), np.float64)

    def _spy_legacy(pin_path, feat_cols, nrows, chunk, out):
        calls.append(("legacy",))
        out.fill(0.0)
        nf = len(feat_cols)
        return np.zeros(nf, np.float64), np.full(nf, float(nrows), np.float64)

    def _stub_trainer(_torch, _cfg, _X, _stream, _y, fold, _feat_cols, keyed_shuffle=False):
        def _run(_seed, f):
            idx = np.where(fold == f)[0]
            return idx, np.arange(len(idx), dtype=np.float32)
        return _run

    monkeypatch.setattr(w, "fill_parquet_matrix", _spy_fill)
    monkeypatch.setattr(w, "_fill_parquet_matrix_legacy", _spy_legacy)
    monkeypatch.setattr(w, "_build_trainer", _stub_trainer)

    base_env = {
        "MUMDIA_NN_FOLDS": "2",
        "MUMDIA_NN_ITERS": "1",
        "MUMDIA_NN_EPOCHS": "1",
        "MUMDIA_NN_SEEDS": "1",
        "MUMDIA_NN_DEVICE": "cpu",
        "MUMDIA_NN_STREAM": "0",
        "MUMDIA_NN_PARALLEL": "0",
        "MUMDIA_NN_FOLD_KEYS": str(keys),
        "MUMDIA_NN_FLUSH_DENORMAL": "0",
    }
    for k, v in base_env.items():
        monkeypatch.setenv(k, v)

    for lt, ra, pb, want in (
        ("2", "0", "0", ("fill", 2, False, False)),
        ("2", "1", "0", ("fill", 2, True, False)),
        ("0", "1", "1", ("legacy",)),
    ):
        calls.clear()
        monkeypatch.setenv("MUMDIA_NN_LOAD_THREADS", lt)
        monkeypatch.setenv("MUMDIA_NN_READ_AHEAD", ra)
        monkeypatch.setenv("MUMDIA_NN_PRE_BUFFER", pb)
        out = tmp_path / f"loader_{lt}_{ra}_{pb}.parquet"
        monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "nn_rescore_worker.py"), str(features), str(out)])
        w._LEFTOVERS.clear()
        w.PHASE.clear()
        w.DETAIL.clear()
        w.SELECT_COUNTS.clear()
        w.main()
        assert calls == [want], (lt, ra, pb, calls)
        assert out.exists()


@pytest.mark.parametrize(
    "version,in_place,stream,parallel",
    [
        (1, False, "0", "0"),
        (1, True, "1", "1"),
        (1, True, "0", "2"),
        (2, False, "1", "0"),
        (2, True, "1", "1"),
        (2, True, "0", "2"),
    ],
)
def test_uint8_y_trains_and_in_place_subset_truncates_end_to_end(
    torch_available, tmp_path, version, in_place, stream, parallel
):
    """`uint8 y` trains cleanly in `BCEWithLogitsLoss`, matches parquet, and truncates subsets."""
    import os

    w = _import_worker()
    features, keys, n = _identity_pool_f32(tmp_path)
    subset_cols = "f00,f02,f03,f05,f07,f09,f10,f12"
    if version == 1:
        raw = _raw_handoff_of(tmp_path, features, version=1)
        if in_place:
            _mark_in_place(raw)
        env_raw = dict(
            IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_STREAM=stream,
            MUMDIA_NN_PARALLEL=parallel, MUMDIA_NN_PARALLEL_THREADS="1",
            MUMDIA_NN_FEATURES=subset_cols, MUMDIA_NN_FLUSH_DENORMAL="1",
        )
    else:
        raw, _ = _raw_handoff_v2_of(tmp_path, features, keys, in_place=in_place, stem="v2_trunc")
        env_raw = dict(
            IDENTITY_ENV, MUMDIA_NN_STREAM=stream,
            MUMDIA_NN_PARALLEL=parallel, MUMDIA_NN_PARALLEL_THREADS="1",
            MUMDIA_NN_FEATURES=subset_cols, MUMDIA_NN_FLUSH_DENORMAL="1",
        )
        env_raw.pop("MUMDIA_NN_FOLD_KEYS", None)

    info_before = w.read_raw_handoff(raw, map_matrix=False)
    data_offset = info_before["data_offset"]
    npy_path = info_before["features_file"]
    orig_size = os.path.getsize(npy_path)

    env_pq = dict(
        IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_STREAM=stream,
        MUMDIA_NN_PARALLEL=parallel, MUMDIA_NN_PARALLEL_THREADS="1",
        MUMDIA_NN_FEATURES=subset_cols, MUMDIA_NN_FLUSH_DENORMAL="1",
    )
    ref = tmp_path / "ref_pq.parquet"
    out = tmp_path / "out_raw.parquet"
    run_worker_ok("nn_rescore_worker.py", features, ref, env=env_pq)
    stdout, _ = run_worker_ok("nn_rescore_worker.py", raw, out, env=env_raw)
    _assert_same_scores(ref, out, n, f"v{version} in_place={in_place} s={stream} p={parallel}")

    if in_place:
        # f07 is constant; f12 is constant under FTZ -> 6 active features of 8 requested.
        nf_kept = 6 if "flush subnormal floats to zero: on" in stdout else 7
        assert os.path.getsize(npy_path) == data_offset + n * nf_kept * 4 < orig_size


def test_init_scan_cache_and_scan_mem_division_across_seeds(
    torch_available, tmp_path, monkeypatch
):
    """Per-fold init scan runs once per fold across seeds and children divide `SCAN_MEM_BYTES`."""
    import torch

    w = _import_worker()
    rng = np.random.default_rng(29)
    n, nf = 600, 8
    y = np.zeros(n, dtype=np.uint8)
    y[:300] = 1
    rng.shuffle(y)
    X = rng.standard_normal((n, nf), dtype=np.float32)
    X[:, 0] += y.astype(np.float32) * 3.0
    fold = (np.arange(n) % 2).astype(np.int16)
    feat_cols = [f"f{j}" for j in range(nf)]
    make_cfg = lambda: w._TrainConfig(
        FOLDS=2, TRAIN_SUB=0.0, WARM=False, WARM_EPOCHS=0,
        NEG_RATIO=0.0, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=2,
        EPOCHS=4, HIDDEN=[8], DROPOUT=0.0, LR=1e-2, WD=0.0, BATCH=64,
        TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=False,
        EARLY_STOP_TOL=0.0, PREGATHER_GB=1.0, CLAMP_TINY=1e-20,
        FINAL_POOL_SCORE=False, SELECT="window", GATHER="torch", DEVICE="cpu",
        DEBUG_DENORMALS=False, SCAN_THREADS=1,
        SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 30,
        INIT_SAMPLE=1000,
    )

    scan_calls = []
    real_scan = w.scan_init_features

    def _spy_scan(*args, **kwargs):
        scan_calls.append(len(args[1]))
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(w, "scan_init_features", _spy_scan)
    cached_trainer = w._build_trainer(
        torch, make_cfg(), X, False, y, fold, feat_cols, keyed_shuffle=True
    )
    cached_scores = {}
    for sd in (0, 1, 2):
        for f in (0, 1):
            cached_scores[(sd, f)] = cached_trainer(sd, f)[1]
    assert len(scan_calls) == 2, f"expected 1 init scan per fold, got {len(scan_calls)}"

    # Uncached reference (fresh trainer per seed/fold) must match byte-for-byte.
    for sd in (0, 1, 2):
        for f in (0, 1):
            fresh = w._build_trainer(
                torch, make_cfg(), X, False, y, fold, feat_cols, keyed_shuffle=True
            )
            assert fresh(sd, f)[1].tobytes() == cached_scores[(sd, f)].tobytes()

    # `_parallel_child_init` divides `cfg.SCAN_MEM_BYTES` across `workers`.
    mm_path = tmp_path / "scan_mem.mm"
    y_path = tmp_path / "scan_mem.y.npy"
    fold_path = tmp_path / "scan_mem.fold.npy"
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, nf))
    mm[:] = X
    mm.flush()
    del mm
    np.save(y_path, y)
    np.save(fold_path, fold)
    child_cfg = make_cfg()
    spec = {
        "cfg": child_cfg, "mm_path": str(mm_path), "offset": 0, "n": n, "nf": nf,
        "stream": False, "y_path": str(y_path), "fold_path": str(fold_path),
        "feat_cols": feat_cols, "threads": 1, "flush": False, "workers": 4,
    }
    saved_child = dict(w._CHILD)
    try:
        w._parallel_child_init(spec)
        assert child_cfg.SCAN_MEM_BYTES == (1 << 30) // 4
    finally:
        w._CHILD.clear()
        w._CHILD.update(saved_child)

    # End-to-end 2-wave spawned run (N_SEEDS=3, FOLDS=2, PARALLEL=2) matches PARALLEL=1.
    features, keys, n_pool = _identity_pool(tmp_path)
    env_base = dict(
        IDENTITY_ENV, MUMDIA_NN_FOLD_KEYS=str(keys), MUMDIA_NN_FOLDS="2",
        MUMDIA_NN_SEEDS="3", MUMDIA_NN_PARALLEL_THREADS="1",
    )
    out_p1 = tmp_path / "cache_p1.parquet"
    out_p2 = tmp_path / "cache_p2.parquet"
    run_worker_ok("nn_rescore_worker.py", features, out_p1, env=dict(env_base, MUMDIA_NN_PARALLEL="1"))
    run_worker_ok("nn_rescore_worker.py", features, out_p2, env=dict(env_base, MUMDIA_NN_PARALLEL="2"))
    _assert_same_scores(out_p1, out_p2, n_pool, "2-wave init cache (PARALLEL=2 vs 1)")


def test_early_stop_skips_redundant_tda_q_and_logs_exact_count(
    torch_available, monkeypatch, capsys
):
    """On `EARLY_STOP`, `tda_q` is not re-run and logged target count is exact."""
    import re
    import torch

    w = _import_worker()
    rng = np.random.default_rng(37)
    n, nf = 600, 6
    y = np.zeros(n, dtype=np.uint8)
    y[:150] = 1
    rng.shuffle(y)
    X = rng.normal(0.0, 0.2, (n, nf)).astype(np.float32)
    X[:, 0] += y.astype(np.float32) * 10.0
    fold = (np.arange(n) % 2).astype(np.int16)
    feats = [f"f{j}" for j in range(nf)]
    want_tr_targets = int(np.count_nonzero(y[fold != 0] == 1))

    events = []
    real_tda_q = w.tda_q

    def _spy_tda_q(scores, is_target):
        events.append("tda_q")
        return real_tda_q(scores, is_target)

    monkeypatch.setattr(w, "tda_q", _spy_tda_q)

    for select_mode in ("window", "full"):
        for neg_ratio, train_sub in ((0.0, 0.0), (2.0, 0.8), (0.5, 0.8)):
            events.clear()
            cfg = w._TrainConfig(
                FOLDS=2, TRAIN_SUB=train_sub, WARM=False, WARM_EPOCHS=0,
                NEG_RATIO=neg_ratio, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=4,
                EPOCHS=20, HIDDEN=[8], DROPOUT=0.0, LR=1e-2, WD=0.0, BATCH=64,
                TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=True,
                EARLY_STOP_TOL=0.05, PREGATHER_GB=1.0, CLAMP_TINY=1e-20,
                FINAL_POOL_SCORE=False, SELECT=select_mode, GATHER="torch", DEVICE="cpu",
                DEBUG_DENORMALS=False, SCAN_THREADS=1,
                SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 20,
                INIT_SAMPLE=1000,
            )
            run_fold = w._build_trainer(torch, cfg, X, False, y, fold, feats, keyed_shuffle=True)
            run_fold(0, 0)
            out_txt = capsys.readouterr().out
            mc = re.search(r"converged after (\d+) iteration", out_txt)
            assert mc is not None, out_txt
            stopped_iter = int(mc.group(1))
            m = re.search(r"train targets@5% = (\d+)", out_txt)
            assert m is not None, out_txt
            assert int(m.group(1)) == want_tr_targets, (select_mode, neg_ratio, train_sub, out_txt)
            if select_mode == "window":
                assert not events, f"expected zero tda_q calls under window mode, got {events}"
            else:
                # Exactly one tda_q per selection (0..stopped_iter inclusive); none after break.
                assert len(events) == stopped_iter + 1, (stopped_iter, len(events), out_txt)


@pytest.mark.parametrize("hidden", [[8], [16, 8]])
@pytest.mark.parametrize("pregather_gb", [1.0, 0.0])
def test_dropout_masks_drawn_ahead_train_the_same_model(
    torch_available, monkeypatch, hidden, pregather_gb
):
    """The helper thread's masks give bit-identical scores to `nn.Dropout`'s own draws."""
    import threading

    import torch
    import nn_rescore_worker as w

    rng = np.random.default_rng(3)
    n, nf = 1000, 10  # minibatches of 64 with a short last one
    y = (np.arange(n) % 2).astype(np.float32)
    X = rng.standard_normal((n, nf)).astype(np.float32)
    X[:, 0] += y * 6.0
    fold = ((np.arange(n) // 2) % 2).astype(np.int16)
    cfg = w._TrainConfig(
        FOLDS=2, TRAIN_SUB=0.0, WARM=True, WARM_EPOCHS=2,
        NEG_RATIO=0.0, NEG_SELECT="random", MARGIN_FRAC=0.5, ITERS=3,
        EPOCHS=4, HIDDEN=hidden, DROPOUT=0.3, LR=1e-2, WD=1e-4, BATCH=64,
        TRAIN_FDR=0.05, INIT_FDR_MAX=0.05, EARLY_STOP=False,
        EARLY_STOP_TOL=0.0, PREGATHER_GB=pregather_gb, CLAMP_TINY=1e-20,
        FINAL_POOL_SCORE=False, SELECT="window", GATHER="torch", DEVICE="cpu",
        DEBUG_DENORMALS=False, SCAN_THREADS=1,
        SCAN_ROWS_PER_THREAD=20_000, SCAN_MEM_BYTES=1 << 20, INIT_SAMPLE=100,
    )
    calls = []
    real = w._dropout_draws

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(w, "_dropout_draws", counted)
    scores, states = [], []
    for ahead in (False, True):
        monkeypatch.setattr(w, "_draws_dropout_serially", lambda _torch, on=ahead: on)
        run_fold = w._build_trainer(
            torch, cfg, X, False, y, fold, [f"f{j}" for j in range(nf)], keyed_shuffle=True
        )
        scores.append(run_fold(0, 0)[1])
        states.append(torch.get_rng_state())
        assert bool(calls) == ahead
    assert scores[0].std() > 0
    assert np.array_equal(scores[0], scores[1])
    assert torch.equal(states[0], states[1])
    assert not [t for t in threading.enumerate() if t.name == "dropout-masks"]


def test_dropout_draws_stop_early_and_report_errors(torch_available):
    """Closing the generator ends its thread, and a failed draw raises in the consumer."""
    import threading

    import torch
    import nn_rescore_worker as w

    draws = w._dropout_draws(torch, iter([4] * 1000), [8, 2], 0.7)
    assert next(draws).shape == (4, 8)
    assert next(draws).shape == (4, 2)
    draws.close()
    assert not [t for t in threading.enumerate() if t.name == "dropout-masks"]
    with pytest.raises(RuntimeError):
        next(w._dropout_draws(torch, [4], [8], 7.0))  # not a probability
