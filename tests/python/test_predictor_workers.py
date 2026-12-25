"""Import-order and structural contract tests for the predictor sidecars:
`deeplc_worker.py`, `deeplc_finetune.py`, `ms2pip_worker.py`, `peptdeep_worker.py`.

The static assertions here need no ML dependency and always run. They exist
because the failure they guard keeps recurring and is invisible in review: in
both DeepLC workers `import deeplc` MUST execute before numpy and pyarrow at
module scope. DeepLC 4.x is torch-backed, and on Windows importing numpy (and
the pyarrow that follows) first aborts torch's DLL initialisation outright:

    OSError: [WinError 1114] A dynamic link library (DLL) initialization
    routine failed. Error loading "...\\torch\\lib\\c10.dll" or one of its
    dependencies.

`deeplc_worker.py` previously deferred `import deeplc` into `main()`, which put
it after the module-level numpy/pyarrow and reproduced the crash. The fault
stayed latent because imported-library mode skips predict-frag entirely, so only
a FASTA-mode library build reaches this worker. `mumdia doctor` cannot catch it
either: it probes with `importlib.util.find_spec`, which only asks whether a
module is importable. An import sorter or a routine tidy-up is enough to
reintroduce it, and the predictor sidecars have no strict gate and no fallback,
so the crash aborts the whole run.

`deeplc_finetune.py` has a second ordering rule of the same kind: the
`OMP/MKL/OPENBLAS` thread caps must be set before numpy and torch are imported.
Without them numpy's OpenBLAS (GNU OpenMP) and torch's Intel OpenMP each spawn a
full thread pool and oversubscribe the CPU during fine-tuning's sustained
backward pass, which crashed the development machine intermittently.
"""

from __future__ import annotations

import importlib.util

import pytest

from conftest import (
    SCRIPTS,
    first_line_matching,
    import_module_in_fresh_interpreter,
    importorskip_any,
    run_in_imported_worker,
)

DEEPLC_WORKERS = ["deeplc_worker.py", "deeplc_finetune.py"]


def _source(name):
    return (SCRIPTS / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("script", DEEPLC_WORKERS)
def test_deeplc_is_imported_before_numpy_and_pyarrow(script):
    """`import deeplc` must appear before numpy and pyarrow at module scope.

    If it does not, a FASTA-mode library build on Windows dies with
    `OSError: [WinError 1114] ... c10.dll` before predicting anything, and
    because the predictor sidecars abort the run rather than falling back, the
    whole search is lost. `mumdia doctor` reports green either way.
    """
    text = _source(script)
    deeplc_at = first_line_matching(text, r"import deeplc\b")
    assert deeplc_at is not None, "{} no longer imports deeplc".format(script)
    for module in ("numpy", "pyarrow", "torch"):
        at = first_line_matching(text, r"import {}\b".format(module))
        if at is None:
            continue
        assert deeplc_at < at, (
            "{}: `import deeplc` is on line {} but `import {}` is on line {}; "
            "deeplc must load torch first or torch's DLL init fails on Windows"
            .format(script, deeplc_at + 1, module, at + 1)
        )


@pytest.mark.parametrize("script", DEEPLC_WORKERS)
def test_deeplc_import_is_at_module_scope_not_inside_a_function(script):
    """The `import deeplc` line must be unindented.

    Deferring it into `main()` is exactly the regression that reintroduced the
    crash: the line still reads `import deeplc`, an ordering check on line
    numbers alone would still pass, but numpy and pyarrow have already been
    imported by then.
    """
    lines = _source(script).splitlines()
    module_level = [ln for ln in lines
                    if ln.startswith("import deeplc") or ln.startswith("from deeplc")]
    assert module_level, (
        "{}: deeplc is imported only inside a function; the module-level "
        "ordering guarantee is gone".format(script)
    )


def test_deeplc_finetune_caps_thread_pools_before_importing_numpy_or_torch():
    """The OpenMP thread caps must be set before numpy and torch are imported.

    numpy's OpenBLAS links GNU OpenMP while torch ships Intel OpenMP; they
    coexist only under `KMP_DUPLICATE_LIB_OK=TRUE`. Setting the caps after the
    import is a no-op, both runtimes then spin a full thread pool, and the
    sustained backward pass of a fine-tune crashes the machine intermittently,
    which looks like a hardware fault rather than an import-order bug.
    """
    text = _source("deeplc_finetune.py")
    caps = [
        r'os\.environ\["OMP_NUM_THREADS"\]',
        r'os\.environ\["OPENBLAS_NUM_THREADS"\]',
        r'os\.environ\["MKL_NUM_THREADS"\]',
        r'os\.environ\["KMP_DUPLICATE_LIB_OK"\]',
    ]
    numpy_at = first_line_matching(text, r"import numpy\b")
    torch_at = first_line_matching(text, r"import torch\b")
    assert numpy_at is not None and torch_at is not None
    for cap in caps:
        at = first_line_matching(text, r"\s*" + cap)
        assert at is not None, "the thread cap {} is gone".format(cap)
        assert at < numpy_at and at < torch_at, (
            "the thread cap on line {} runs after numpy/torch import and is "
            "therefore a no-op".format(at + 1)
        )


def test_ms2pip_worker_defers_its_heavy_imports_into_main():
    """`ms2pip` and `psm_utils` must be imported inside `main()`, not at module scope.

    They are imported inside `main` so the module itself loads on any
    interpreter, which is what lets `mumdia doctor` and any tooling inspect the
    worker without the MS2PIP environment. Hoisting them to module scope would
    turn a missing MS2PIP into an import error at a different point in the run
    than the interpreter probe reports.
    """
    text = _source("ms2pip_worker.py")
    for line in text.splitlines():
        assert not line.startswith("import ms2pip"), "ms2pip hoisted to module scope"
        assert not line.startswith("from ms2pip"), "ms2pip hoisted to module scope"
        assert not line.startswith("from psm_utils"), "psm_utils hoisted to module scope"
    assert "from ms2pip import predict_batch" in text
    assert "from psm_utils import PSM, PSMList" in text


@pytest.mark.parametrize(
    "script", ["ms2pip_worker.py", "deeplc_worker.py", "deeplc_finetune.py", "peptdeep_worker.py"]
)
def test_workers_guard_main_for_the_windows_spawn_start_method(script):
    """Every predictor worker needs an `if __name__ == "__main__"` guard.

    `ms2pip_worker.py` calls `predict_batch(..., processes=...)`, and on Windows
    multiprocessing uses `spawn`: each child re-imports the module, so without
    the guard the module body runs again in every child and the worker forks
    without bound instead of predicting.
    """
    assert '__name__ == "__main__"' in _source(script) or \
        "__name__ == '__main__'" in _source(script)


def test_ms2pip_worker_module_imports_without_ms2pip_installed():
    """The module must import with only numpy and pyarrow available.

    This is the flip side of the deferred import: a worker whose module body
    needed MS2PIP could not be loaded for inspection, and the failure would come
    from the module import rather than from the interpreter resolution that is
    supposed to report a missing package by name.
    """
    spec = importlib.util.spec_from_file_location(
        "mumdia_ms2pip_worker", SCRIPTS / "ms2pip_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def _load_ms2pip_worker():
    spec = importlib.util.spec_from_file_location(
        "mumdia_ms2pip_worker_rows", SCRIPTS / "ms2pip_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ms2pip_worker_flattens_predictions_like_the_per_fragment_loop():
    """`fragment_rows` must reproduce the loop it replaced, row for row.

    Per result: ions b then y, ordinals 1-based and ascending, the id repeated per
    fragment, `2**x - 0.001` clipped at 0 in float64 and stored as float32; a missing
    ion contributes nothing and a result without predictions is skipped rather than
    crashing the worker. `to_table` must emit `ion_type` as plain utf8, which is the
    only string encoding the engine reads.
    """
    import numpy as np
    import pyarrow as pa

    module = _load_ms2pip_worker()

    class Psm:
        def __init__(self, sid):
            self.spectrum_id = sid

    class Res:
        def __init__(self, sid, pred):
            self.psm = Psm(sid)
            self.predicted_intensity = pred

    results = [
        Res("7", {"b": np.array([-1.0, 0.0]), "y": np.array([-20.0])}),
        Res("9", {"b": None, "y": np.array([2.0])}),
        Res("11", None),
        Res("13", {"b": np.array([]), "y": None}),
    ]
    ids, ions, ords, chgs, ints = module.fragment_rows(results)
    assert ids.tolist() == [7, 7, 9]
    assert ions.tolist() == [0, 0, 1]
    assert ords.tolist() == [1, 2, 1]
    assert chgs.tolist() == [1, 1, 1]
    expected = np.clip(
        np.power(2.0, np.array([-1.0, 0.0, 2.0])) - 0.001, 0.0, None
    ).astype(np.float32)
    assert ints.dtype == np.float32
    assert np.array_equal(ints, expected)

    tbl = module.to_table(ids, ions, ords, chgs, ints)
    assert tbl.schema.field("ion_type").type == pa.string()
    assert tbl.column("ion_type").to_pylist() == ["b", "b", "y"]
    assert tbl.schema.field("id").type == pa.uint32()
    assert tbl.schema.field("frag_charge").type == pa.int32()
    assert tbl.schema.field("intensity").type == pa.float32()

    # A *ch2 model: the b2/y2 series follow b and y, carrying charge 2.
    ch2 = [Res("3", {"b": np.array([0.0]), "y": np.array([1.0]),
                     "b2": np.array([-2.0]), "y2": np.array([-1.0, -3.0])})]
    ids, ions, ords, chgs, ints = module.fragment_rows(ch2)
    assert ids.tolist() == [3, 3, 3, 3, 3]
    assert ions.tolist() == [0, 1, 0, 1, 1]
    assert ords.tolist() == [1, 1, 1, 1, 2]
    assert chgs.tolist() == [1, 1, 2, 2, 2]

    empty = module.fragment_rows([])
    assert all(a.size == 0 for a in empty)
    assert module.to_table(*empty).num_rows == 0


@pytest.mark.parametrize("script", DEEPLC_WORKERS)
def test_deeplc_worker_imports_in_a_fresh_interpreter(script):
    """With DeepLC present, a fresh-interpreter module import must succeed.

    This is the only test that exercises the real import order rather than the
    source text, and it has to run in a subprocess: inside pytest numpy and
    pyarrow are already loaded, which is the broken order, and importing a
    DeepLC worker in that state reproduces `WinError 1114` and would fail for
    the wrong reason. The subprocess is also how the engine runs the worker, so
    a green static check plus a red import here means the ordering rule moved.
    """
    # Gate on PRESENCE, not importability: importing deeplc inside pytest is
    # itself the broken order (numpy and pyarrow are already loaded), so an
    # importorskip here would skip on the very failure under test.
    for package in (["deeplc"] if script == "deeplc_worker.py"
                    else ["deeplc", "torch", "psm_utils"]):
        if importlib.util.find_spec(package) is None:
            pytest.skip("{} is not installed".format(package))

    rc, out, err = import_module_in_fresh_interpreter(script)
    if rc != 0:
        assert "WinError 1114" not in err and "c10.dll" not in err, (
            "{} reproduced the documented torch DLL-init failure: `import deeplc` "
            "no longer runs before numpy/pyarrow at module scope\n"
            "--- stderr ---\n{}".format(script, err)
        )
        tail = [ln for ln in err.strip().splitlines() if ln.strip()]
        pytest.skip(
            "{} is not importable in this environment for an unrelated reason: "
            "{}".format(script, tail[-1] if tail else "no stderr")
        )
    assert "MODULE_IMPORT_OK" in out, (
        "{} imported without confirming\n--- stdout ---\n{}".format(script, out)
    )


def test_ms2pip_worker_writes_the_documented_output_schema(tmp_path):
    """`id`, `ion_type`, `ordinal` (1-based), `frag_charge`, `intensity` (linear).

    The Rust side folds this into `HashMap<u32, HashMap<(ion, ordinal, charge), f32>>`
    (`sidecar::run_ms2pip`). A 0-based ordinal shifts every predicted intensity by one
    residue, and log2 intensities left unconverted would be compared against
    max-normalised native values on an entirely different scale. A single-charge model
    emits charge 1 throughout; a `*ch2` model adds the doubly charged series as charge 2,
    which is what lets `predict-frag` put every fragment on the model's scale.
    """
    importorskip_any("ms2pip", "the MS2PIP sidecar needs a usable ms2pip")
    importorskip_any("psm_utils", "the MS2PIP sidecar needs a usable psm_utils")
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from conftest import read_columns, run_worker_ok

    inp = tmp_path / "ms2pip_in.parquet"
    out = tmp_path / "ms2pip_out.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array([0, 1], pa.uint32()),
            "peptidoform": pa.array(["PEPTIDEK", "SAMPLER"], pa.string()),
            "charge": pa.array([2, 2], pa.int32()),
        }),
        str(inp), compression="snappy",
    )
    run_worker_ok("ms2pip_worker.py", inp, out, "HCD")
    cols = read_columns(out)
    assert set(cols) == {"id", "ion_type", "ordinal", "frag_charge", "intensity"}
    assert set(int(x) for x in cols["id"]) <= {0, 1}
    assert set(cols["ion_type"]) <= {"b", "y"}
    assert int(min(int(o) for o in cols["ordinal"])) == 1, "ordinals must be 1-based"
    assert set(int(z) for z in cols["frag_charge"]) == {1}, "HCD predicts charge 1 only"
    intensity = np.asarray(cols["intensity"], dtype=float)
    assert np.isfinite(intensity).all()
    assert (intensity >= 0.0).all(), "log2 intensities were not converted to linear"

    # The doubly charged series of a *ch2 model arrive as charge 2, same columns.
    out2 = tmp_path / "ms2pip_out_ch2.parquet"
    run_worker_ok("ms2pip_worker.py", inp, out2, "HCDch2")
    cols2 = read_columns(out2)
    assert set(cols2) == set(cols)
    assert set(int(z) for z in cols2["frag_charge"]) == {1, 2}
    n1 = sum(1 for z in cols2["frag_charge"] if int(z) == 1)
    assert n1 == len(cols["frag_charge"]), "the charge-1 series must be as long as before"


# ---------------------------------------------------------------- peptdeep_worker

def _load_peptdeep_worker():
    spec = importlib.util.spec_from_file_location(
        "mumdia_peptdeep_worker", SCRIPTS / "peptdeep_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_peptdeep_worker_module_imports_without_peptdeep_installed():
    """Same deferred-import contract as the MS2PIP worker, for the same reason."""
    module = _load_peptdeep_worker()
    assert callable(module.main)
    text = _source("peptdeep_worker.py")
    for line in text.splitlines():
        assert not line.startswith("import peptdeep"), "peptdeep hoisted to module scope"
        assert not line.startswith("from peptdeep"), "peptdeep hoisted to module scope"
        assert not line.startswith("from alphabase"), "alphabase hoisted to module scope"


def test_peptdeep_worker_translates_proforma_to_alphabase():
    """`parse_peptidoform` must map MuMDIA's ProForma onto alphabase's convention.

    MuMDIA writes UniMod NAMES in brackets and alphabase spells a modification
    `Name@Residue` with 1-based sites, 0 for the N terminus and -1 for the C terminus,
    so the mapping is mechanical. Getting a site off by one would put the modification
    on the wrong residue and predict a plausible-looking wrong spectrum, which no
    later stage could detect.
    """
    module = _load_peptdeep_worker()
    p = module.parse_peptidoform

    assert p("PEPTIDEK") == ("PEPTIDEK", "", "")
    assert p("PEC[Carbamidomethyl]TIDE") == (
        "PECTIDE",
        "Carbamidomethyl@C",
        "3",
    ), "1-based site on the residue the bracket follows"
    assert p("[Acetyl]-PEPK") == ("PEPK", "Acetyl@Any_N-term", "0")
    assert p("PEPK-[Amidated]") == ("PEPK", "Amidated@Any_C-term", "-1")
    # Several modifications keep their order and their own sites.
    assert p("M[Oxidation]PEC[Carbamidomethyl]K") == (
        "MPECK",
        "Oxidation@M;Carbamidomethyl@C",
        "1;4",
    )


def _fragment_rows_reference(module, precursor_df, intensity_df):
    """Per-precursor reference for the PS-21 filtering contract: drop finite <= 0.0, keep
    > 0.0 and non-finite intensities, and emit one (b, 1, 2, +0.0) sentinel per width > 0
    precursor lacking any kept charge-2 row."""
    np = pytest.importorskip("numpy")
    ids, ions, ords, chgs, ints = [], [], [], [], []
    vals = {c: intensity_df[c].to_numpy(dtype=np.float32) for c in module.FRAG_TYPES}
    for rid, n_aa, start, stop in zip(
        precursor_df["mumdia_id"], precursor_df["nAA"],
        precursor_df["frag_start_idx"], precursor_df["frag_stop_idx"],
    ):
        width = int(stop) - int(start)
        if width <= 0:
            continue
        pos = np.arange(width, dtype=np.int32)
        has_z2 = False
        for col, code, charge in module.SERIES:
            sl = vals[col][int(start):int(stop)]
            keep = (sl > 0.0) | ~np.isfinite(sl)
            if not keep.any():
                continue
            if charge == 2:
                has_z2 = True
            k = np.flatnonzero(keep)
            ids.append(np.full(k.size, rid, dtype=np.uint32))
            ions.append(np.full(k.size, code, dtype=np.int8))
            ords.append(pos[k] + 1 if code == 0 else np.int32(n_aa) - 1 - pos[k])
            chgs.append(np.full(k.size, charge, dtype=np.int32))
            ints.append(sl[k])
        if not has_z2:
            ids.append(np.array([rid], dtype=np.uint32))
            ions.append(np.array([0], dtype=np.int8))
            ords.append(np.array([1], dtype=np.int32))
            chgs.append(np.array([2], dtype=np.int32))
            ints.append(np.array([0.0], dtype=np.float32))
    return tuple(np.concatenate(x) for x in (ids, ions, ords, chgs, ints))


def _rows_bit_map(parts):
    """Map (id, ion, ordinal, charge) -> float32 uint32 bit pattern, asserting uniqueness."""
    import numpy as np

    ids, ions, ords, chgs, ints = parts
    bits = ints.view(np.uint32)
    out = {}
    for rid, ion, ordinal, charge, b in zip(
        ids.tolist(), ions.tolist(), ords.tolist(), chgs.tolist(), bits.tolist()
    ):
        key = (rid, ion, ordinal, charge)
        assert key not in out, f"duplicate key {key}"
        out[key] = b
    return out


def test_peptdeep_fragment_rows_matches_the_per_precursor_loop():
    """The vectorised flattening matches the PS-21 reference on dtypes, row count, key
    uniqueness, and exact float32 bit patterns across zeros, negatives, non-finite values,
    zero-z2, all-zero, shuffled slices, and zero-width precursors."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    module = _load_peptdeep_worker()
    rng = np.random.default_rng(7)
    n = 3000
    n_aa = rng.integers(5, 30, n)
    width = n_aa - 1
    width[rng.random(n) < 0.02] = 0
    start = np.zeros(n, dtype=np.int64)
    cur = 0
    for i in rng.permutation(n):
        start[i] = cur
        cur += width[i]
    pre = pd.DataFrame({
        "mumdia_id": rng.permutation(n).astype(np.uint32),
        "nAA": n_aa,
        "frag_start_idx": start,
        "frag_stop_idx": start + width,
    })
    data = {c: rng.random(cur).astype(np.float32) for c in module.FRAG_TYPES}
    # Seed exact 0.0, -0.0, negative finite, NaN, +inf, -inf across series.
    for c in module.FRAG_TYPES:
        r = rng.random(cur)
        data[c][r < 0.15] = np.float32(0.0)
        data[c][(r >= 0.15) & (r < 0.20)] = np.float32(-0.0)
        data[c][(r >= 0.20) & (r < 0.25)] = np.float32(-0.5)
        data[c][(r >= 0.25) & (r < 0.255)] = np.float32(np.nan)
        data[c][(r >= 0.255) & (r < 0.26)] = np.float32(np.inf)
        data[c][(r >= 0.26) & (r < 0.265)] = np.float32(-np.inf)
    # Seed explicit zero-z2 and all-zero precursors among width > 0 rows.
    nonzero_idx = np.flatnonzero(width > 0)
    for i in nonzero_idx[:20]:
        s, e = int(start[i]), int(start[i] + width[i])
        data["b_z2"][s:e] = np.float32(0.0)
        data["y_z2"][s:e] = np.float32(-0.25)
    for i in nonzero_idx[20:40]:
        s, e = int(start[i]), int(start[i] + width[i])
        for c in module.FRAG_TYPES:
            data[c][s:e] = np.float32(0.0)
    inten = pd.DataFrame(data)
    got = module.fragment_rows(pre, inten)
    want = _fragment_rows_reference(module, pre, inten)
    assert got[0].size == want[0].size
    for g, w in zip(got, want):
        assert g.dtype == w.dtype
    assert _rows_bit_map(got) == _rows_bit_map(want)


def test_peptdeep_fragment_rows_drops_nonpositive_preserves_nonfinite_and_emits_z2_sentinel():
    """PS-21 contract on both contiguous and shuffled slices for the five edge classes."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    module = _load_peptdeep_worker()

    # Five precursors: widths 2, 2, 2, 2, 0 -> 8 total intensity rows.
    base_rows = {
        "b_z1": np.array([0.2, -0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "b_z2": np.array([-0.5, 0.4, -0.5, 0.0, 0.0, 0.0, np.nan, 0.0], dtype=np.float32),
        "y_z1": np.array([0.0, 0.6, 0.7, -0.2, 0.0, 0.0, -np.inf, 0.0], dtype=np.float32),
        "y_z2": np.array([0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, np.inf], dtype=np.float32),
    }
    base_pre = [
        (10, 3, 0, 2),  # 1: normal positive z1 & z2, finite <= 0 dropped, no sentinel
        (20, 3, 2, 4),  # 2: zero-z2 (with negative b_z2[0]), single (b, 1, 2, +0.0) sentinel
        (30, 3, 4, 6),  # 3: all-zero width > 0, ONLY (b, 1, 2, +0.0) sentinel
        (40, 3, 6, 8),  # 4: non-finite (b1^2=NaN, y2^1=-inf, y1^2=+inf), NO duplicate sentinel
        (50, 1, 8, 8),  # 5: width == 0, 0 rows
    ]
    pos_zero = np.float32(0.0).view(np.uint32).item()

    for shuffled in (False, True):
        if not shuffled:
            pre = pd.DataFrame(base_pre, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"])
            inten = pd.DataFrame(base_rows)
        else:
            perm = [3, 0, 4, 2, 1]
            cur = 0
            new_pre = []
            new_inten = {c: np.empty(8, dtype=np.float32) for c in module.FRAG_TYPES}
            for idx in perm:
                rid, naa, s, e = base_pre[idx]
                w = e - s
                for c in module.FRAG_TYPES:
                    new_inten[c][cur:cur + w] = base_rows[c][s:e]
                new_pre.append((rid, naa, cur, cur + w))
                cur += w
            pre = pd.DataFrame(new_pre, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"])
            inten = pd.DataFrame(new_inten)

        got = module.fragment_rows(pre, inten)
        m = _rows_bit_map(got)
        # 1: normal precursor
        assert m[(10, 0, 1, 1)] == np.float32(0.2).view(np.uint32).item()
        assert m[(10, 0, 2, 2)] == np.float32(0.4).view(np.uint32).item()
        assert m[(10, 1, 1, 1)] == np.float32(0.6).view(np.uint32).item()
        assert {k for k in m if k[0] == 10} == {(10, 0, 1, 1), (10, 0, 2, 2), (10, 1, 1, 1)}
        # 2: zero-z2 precursor -> single +0.0 sentinel at (b, 1, 2)
        assert {k for k in m if k[0] == 20} == {(20, 0, 1, 1), (20, 1, 2, 1), (20, 0, 1, 2)}
        assert m[(20, 0, 1, 2)] == pos_zero == 0
        # 3: all-zero precursor -> ONLY +0.0 sentinel
        assert {k for k in m if k[0] == 30} == {(30, 0, 1, 2)}
        assert m[(30, 0, 1, 2)] == pos_zero == 0
        # 4: non-finite precursor -> all 3 non-finite rows preserved, no duplicate sentinel
        assert {k for k in m if k[0] == 40} == {(40, 0, 1, 2), (40, 1, 2, 1), (40, 1, 1, 2)}
        assert np.isnan(np.uint32(m[(40, 0, 1, 2)]).view(np.float32))
        assert np.uint32(m[(40, 1, 2, 1)]).view(np.float32) == np.float32(-np.inf)
        assert np.uint32(m[(40, 1, 1, 2)]).view(np.float32) == np.float32(np.inf)
        # 5: width == 0 -> 0 rows
        assert not any(k[0] == 50 for k in m)


def test_peptdeep_worker_main_uses_atomic_output_and_handles_zero_kept_and_mixed_supported(
    monkeypatch, tmp_path
):
    """Stubbed peptdeep/alphabase/torch test of `main()` atomic output, empty-kept table,
    mixed supported/unsupported `int32` `take`, and error cleanup."""
    import sys
    import types

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    module = _load_peptdeep_worker()
    behavior = {"fail": False}

    class FakeModelManager:
        def __init__(self, device="gpu"):
            self.ms2_model = types.SimpleNamespace(device="cpu")

        def load_installed_models(self, model):
            pass

        def predict_all(self, df, predict_items, frag_types, multiprocessing, process_num):
            if behavior["fail"]:
                raise RuntimeError("boom inside predict_all")
            pre_rows = []
            inten_rows = {c: [] for c in frag_types}
            cur = 0
            for idx, row in df.iterrows():
                n_aa = len(row["sequence"])
                w = n_aa - 1
                pre_rows.append((int(row["mumdia_id"]), n_aa, cur, cur + w))
                if int(row["mumdia_id"]) == 11:
                    # Positive z1, all zero z2 -> expects sentinel (b, 1, 2, 0.0).
                    inten_rows["b_z1"].extend([0.5] + [0.0] * (w - 1))
                    inten_rows["b_z2"].extend([0.0] * w)
                    inten_rows["y_z1"].extend([0.0] * w)
                    inten_rows["y_z2"].extend([0.0] * w)
                else:
                    # Positive z1 & z2 -> zeros dropped, no sentinel.
                    inten_rows["b_z1"].extend([0.2] + [0.0] * (w - 1))
                    inten_rows["b_z2"].extend([0.0] * w)
                    inten_rows["y_z1"].extend([0.3] + [0.0] * (w - 1))
                    inten_rows["y_z2"].extend([0.4] + [0.0] * (w - 1))
                cur += w
            pre = pd.DataFrame(
                pre_rows, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"]
            )
            return {
                "precursor_df": pre,
                "fragment_intensity_df": pd.DataFrame(inten_rows, dtype=np.float32),
            }

    fake_torch = types.SimpleNamespace(
        __version__="0.0-stub", cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    fake_mod_df = pd.DataFrame(index=["Carbamidomethyl@C"])
    fake_settings = {"model_mgr": {"instrument_group": ["Lumos"]}}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "alphabase", types.ModuleType("alphabase"))
    monkeypatch.setitem(sys.modules, "alphabase.constants", types.ModuleType("alphabase.constants"))
    monkeypatch.setitem(
        sys.modules,
        "alphabase.constants.modification",
        types.SimpleNamespace(MOD_DF=fake_mod_df),
    )
    monkeypatch.setitem(sys.modules, "peptdeep", types.ModuleType("peptdeep"))
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.pretrained_models",
        types.SimpleNamespace(ModelManager=FakeModelManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.settings",
        types.SimpleNamespace(global_settings=fake_settings),
    )
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "cpu")
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)

    # (a) All-unsupported input writes valid 0-row OUT_SCHEMA parquet atomically.
    inp_empty = tmp_path / "all_bad.parquet"
    out_empty = tmp_path / "all_bad_out.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array([1, 2], pa.uint32()),
            "peptidoform": pa.array(["PEPT[+79.96]IDE", "BAD["], pa.string()),
            "charge": pa.array([2, 3], pa.int32()),
        }),
        inp_empty,
    )
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp_empty), str(out_empty)])
    module.main()
    empty_tbl = pq.read_table(out_empty)
    assert empty_tbl.num_rows == 0
    assert empty_tbl.schema == module.OUT_SCHEMA
    assert not list(tmp_path.glob(f"{out_empty.name}.tmp-*"))

    # (b) Mixed supported/unsupported input exercises int32 kept + take + PS-21 filter.
    inp_mix = tmp_path / "mix.parquet"
    out_mix = tmp_path / "mix_out.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array([10, 11, 12], pa.uint32()),
            "peptidoform": pa.array(["PEPT[+57.02]K", "ACDE", "FGHI"], pa.string()),
            "charge": pa.array([2, 2, 3], pa.int32()),
        }),
        inp_mix,
    )
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp_mix), str(out_mix)])
    module.main()
    mix_tbl = pq.read_table(out_mix)
    assert mix_tbl.schema == module.OUT_SCHEMA
    rows = {
        (rid, ion, ordinal, chg): val
        for rid, ion, ordinal, chg, val in zip(
            mix_tbl.column("id").to_pylist(),
            mix_tbl.column("ion_type").to_pylist(),
            mix_tbl.column("ordinal").to_pylist(),
            mix_tbl.column("frag_charge").to_pylist(),
            mix_tbl.column("intensity").to_pylist(),
        )
    }
    assert set(rows) == {
        (11, "b", 1, 1),
        (11, "b", 1, 2),
        (12, "b", 1, 1),
        (12, "y", 3, 1),
        (12, "y", 3, 2),
    }
    assert rows[(11, "b", 1, 2)] == 0.0
    assert 10 not in {k[0] for k in rows}
    assert not list(tmp_path.glob(f"{out_mix.name}.tmp-*"))

    # (c) Exception inside predict_all leaves no output file and no .tmp-* leftover.
    out_fail = tmp_path / "fail_out.parquet"
    behavior["fail"] = True
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp_mix), str(out_fail)])
    with pytest.raises(RuntimeError, match="boom inside predict_all"):
        module.main()
    assert not out_fail.exists()
    assert not list(tmp_path.glob(f"{out_fail.name}.tmp-*"))


def test_peptdeep_worker_refuses_a_mass_delta_rather_than_guessing():
    """A bare delta names no modification, and the nearest UniMod is not necessarily
    the right one, so it is left unpredicted instead of silently substituted.

    The engine drops a candidate no predictor covered together with its target/decoy
    pair and fails the run above 2%, so refusing here is reported, not lost.
    """
    module = _load_peptdeep_worker()
    for bad in ["PEPT[+79.96633]IDEK", "PEC[57.021464]TIDE", "PEPT[-18.0106]IDEK"]:
        assert module.parse_peptidoform(bad) is None, bad
    # An unparseable string is refused rather than raising.
    assert module.parse_peptidoform("") is None
    assert module.parse_peptidoform("PEPT[Oxidation") is None


def test_peptdeep_worker_always_asks_for_both_fragment_charges():
    """`FRAG_TYPES` must keep the doubly charged series.

    The engine decides a model predicted charge 2 by finding ANY charge-2 key for that
    candidate; without one it fills those fragments from the native heuristic and
    max-normalises the two charge groups separately. That is the measured `HCD2021`
    failure: 78.6% of kept fragments heuristic and 0 confident PSMs at 1% on a real
    run. This is a contract of the worker, not a setting.
    """
    module = _load_peptdeep_worker()
    assert module.FRAG_TYPES == ["b_z1", "b_z2", "y_z1", "y_z2"]
    assert {c for c, _, _ in module.SERIES} == set(module.FRAG_TYPES)
    assert {z for _, _, z in module.SERIES} == {1, 2}
    assert {i for _, i, _ in module.SERIES} == {0, 1}


def test_peptdeep_worker_maps_fragment_rows_to_ordinals():
    """Row `i` of a precursor's slice is b(i+1) and y(nAA-1-i).

    Verified against AlphaPeptDeep's own `fragment_mz_df` for a 9-mer: row 0 carries
    b1 (72.0444) and y8, row 7 carries b8 and y1 (147.1128). An inverted y ordinal
    would pair every predicted intensity with the wrong fragment m/z, which the
    engine cannot notice: both series exist and both are plausible.
    """
    import pandas as pd

    import pyarrow as pa

    module = _load_peptdeep_worker()
    n_aa = 5
    width = n_aa - 1
    precursor_df = pd.DataFrame(
        {
            "mumdia_id": [7],
            "nAA": [n_aa],
            "frag_start_idx": [0],
            "frag_stop_idx": [width],
        }
    )
    intensity_df = pd.DataFrame(
        {
            "b_z1": [0.1, 0.2, 0.3, 0.4],
            "b_z2": [0.0, 0.0, 0.0, 0.0],
            "y_z1": [0.5, 0.6, 0.7, 0.8],
            "y_z2": [0.9, 0.0, 0.0, 0.0],
        }
    )
    ids, ions, ords, chgs, ints = module.fragment_rows(precursor_df, intensity_df)
    assert set(ids.tolist()) == {7}
    table = {}
    for ion, ordinal, charge, value in zip(ions, ords, chgs, ints):
        table[("by"[ion], int(ordinal), int(charge))] = round(float(value), 4)

    assert table[("b", 1, 1)] == 0.1 and table[("b", 4, 1)] == 0.4
    # y counts from the other end: row 0 is y(n-1) = y4, row 3 is y1.
    assert table[("y", 4, 1)] == 0.5 and table[("y", 1, 1)] == 0.8
    assert table[("y", 4, 2)] == 0.9
    # Finite <= 0.0 rows are dropped; y4^2 = 0.9 already supplies charge-2 coverage, so
    # no (b, 1, 2, 0.0) sentinel is emitted.
    assert ("b", 1, 2) not in table
    assert len(table) == 9

    arrow = module.to_table((ids, ions, ords, chgs, ints))
    assert arrow.schema.field("ion_type").type == pa.string(), "utf8, not dictionary"
    assert arrow.column_names == [
        "id",
        "ion_type",
        "ordinal",
        "frag_charge",
        "intensity",
    ], "the same five columns the MS2PIP worker writes"


def test_peptdeep_worker_end_to_end(tmp_path):
    """The real worker over the real model, when peptdeep is installed.

    Skipped without it. What this adds over the unit tests is the contract the engine
    actually reads: five columns, snappy, ids only from the request, both fragment
    charges present, intensities finite and in [0, 1].
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from conftest import read_columns, run_worker_ok

    importorskip_any("peptdeep")

    inp = tmp_path / "peptdeep_in.parquet"
    out = tmp_path / "peptdeep_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([0, 1], pa.uint32()),
                "peptidoform": pa.array(
                    ["ACDEFGHIK", "PEC[Carbamidomethyl]TIDEK"], pa.string()
                ),
                "charge": pa.array([2, 3], pa.int32()),
            }
        ),
        inp,
        compression="snappy",
    )
    run_worker_ok("peptdeep_worker.py", inp, out, "generic", "30", "Lumos", "2")

    cols = read_columns(out)
    assert set(cols) == {"id", "ion_type", "ordinal", "frag_charge", "intensity"}
    assert set(int(x) for x in cols["id"]) <= {0, 1}
    assert set(cols["ion_type"]) <= {"b", "y"}
    assert min(int(o) for o in cols["ordinal"]) == 1, "ordinals must be 1-based"
    assert set(int(z) for z in cols["frag_charge"]) == {1, 2}, "both charges, always"
    intensity = np.asarray(cols["intensity"], dtype=float)
    assert np.isfinite(intensity).all()
    assert ((intensity >= 0.0) & (intensity <= 1.0)).all()
    assert intensity.max() > 0.0, "an all-zero library is not a prediction"


def test_peptdeep_worker_refuses_an_unknown_instrument(tmp_path):
    """AlphaPeptDeep maps an unknown instrument onto its default silently, which would
    predict a different spectrum than the configuration asked for and say nothing."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from conftest import run_worker

    importorskip_any("peptdeep")

    inp = tmp_path / "peptdeep_in.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([0], pa.uint32()),
                "peptidoform": pa.array(["PEPTIDEK"], pa.string()),
                "charge": pa.array([2], pa.int32()),
            }
        ),
        inp,
        compression="snappy",
    )
    rc, _, err = run_worker(
        "peptdeep_worker.py",
        inp,
        tmp_path / "out.parquet",
        "generic",
        "30",
        "NoSuchInstrument",
        "1",
    )
    assert rc != 0
    assert "unknown instrument" in err.lower()


def test_peptdeep_worker_rejects_a_bad_device_request(tmp_path):
    """`MUMDIA_PEPTDEEP_DEVICE` follows `MUMDIA_NN_DEVICE`: auto|cuda|cpu, and `cuda`
    on a CPU-only torch errors rather than quietly measuring the wrong device.

    No dependency is needed to reach this, deliberately: the name is checked before
    the worker imports torch, peptdeep or alphabase, so a mistyped variable reports
    itself instead of surfacing as a missing module from a stack it never needed.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from conftest import run_worker

    inp = tmp_path / "peptdeep_in.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([0], pa.uint32()),
                "peptidoform": pa.array(["PEPTIDEK"], pa.string()),
                "charge": pa.array([2], pa.int32()),
            }
        ),
        inp,
        compression="snappy",
    )
    rc, _, err = run_worker(
        "peptdeep_worker.py",
        inp,
        tmp_path / "out.parquet",
        env={"MUMDIA_PEPTDEEP_DEVICE": "tpu"},
    )
    assert rc != 0
    assert "must be auto, cuda or cpu" in err


# ---------------------------------------------------- DeepLC progress-line filtering

# Written inside the worker's own `quiet_deeplc_progress` block: a blank progress update,
# a real line, a whitespace-only update and a line without a newline.
_PROGRESS_PROBE = (
    "import _deeplc_common\n"
    "assert m.quiet_deeplc_progress is _deeplc_common.quiet_deeplc_progress\n"
    "with m.quiet_deeplc_progress():\n"
    "    sys.stdout.write('\\r\\n'); print('PROBE_KEPT'); sys.stdout.write('   \\r\\n')\n"
    "    sys.stdout.write('PROBE_TAIL')\n"
    "sys.stdout.write('\\n')\n"
)


@pytest.mark.parametrize("script", ["deeplc_worker.py", "deeplc_finetune.py"])
def test_deeplc_workers_filter_the_blank_progress_lines(script):
    """Both DeepLC workers must route their prediction through the stdout filter.

    DeepLC's progress writer emits a bare `\r\n` per update when stdout is not a
    terminal. The engine INHERITS a worker's stdout rather than capturing it
    (`sidecar.rs::run_worker`), so those lines reach the terminal, any redirected log
    file, and the desktop application's run log. Measured before the filter: 5,697 blank
    lines from one 2.9M-peptide prediction, and 98-99% of two real run logs.

    The worker is imported as the engine runs it, in a fresh interpreter, and the filter
    it binds is used there: the blank updates are dropped and the content is kept. The
    prediction itself needs a DeepLC model, so that it is wrapped is checked in the source.
    """
    out = run_in_imported_worker(script, _PROGRESS_PROBE, packages=(
        ("deeplc",) if script == "deeplc_worker.py" else ("deeplc", "torch", "psm_utils")))
    probe = out[out.index("PROBE_KEPT"):out.index("PROBE_TAIL") + len("PROBE_TAIL")]
    assert probe.replace("\r\n", "\n") == "PROBE_KEPT\nPROBE_TAIL", repr(probe)
    assert _source(script).count("with quiet_deeplc_progress():") >= 1, (
        "nothing is wrapped in the filter")


def test_deeplc_progress_filter_keeps_content_and_drops_blanks():
    """The filter drops only what says nothing, and keeps order. It lives in
    `_deeplc_common.py`, which is plain stdlib, so this runs without DeepLC."""
    import io as _io
    import sys

    sys.path.insert(0, str(SCRIPTS))
    try:
        from _deeplc_common import _DropBlankProgress
    finally:
        sys.path.remove(str(SCRIPTS))

    sink = _io.StringIO()
    proxy = _DropBlankProgress(sink)
    proxy.write("\r")                       # a bare progress update
    proxy.write("\r\n")                     # and another
    proxy.write("real message\n")
    proxy.write("   \r\n")                  # whitespace only
    proxy.write("second\n")
    proxy.write("trailing without newline")
    proxy.close()

    assert sink.getvalue() == "real message\nsecond\ntrailing without newline"


# ------------------------------------------------------------------ IM2Deep worker

def test_im2deep_is_imported_first_at_module_scope():
    """`import im2deep` precedes numpy, pyarrow and torch, as `import deeplc` does.

    IM2Deep is torch-backed and imports DeepLC itself, so the Windows DLL-init failure the
    DeepLC workers guard against applies to it unchanged.
    """
    text = _source("im2deep_worker.py")
    lines = text.splitlines()
    assert any(ln.startswith("import im2deep") for ln in lines), "not at module scope"
    im2deep_at = first_line_matching(text, r"import im2deep\b")
    for module in ("numpy", "pyarrow", "torch"):
        at = first_line_matching(text, r"import {}\b".format(module))
        assert at is not None and im2deep_at < at, module
    assert '__name__ == "__main__"' in text


# A stand-in for the IM2Deep 2.x API, psm_utils and torch, so the worker's file contract
# runs without the real packages. `predict` returns a CCS that depends on the charge and the
# sequence length; `ccs2im` is the Mason-Schamp conversion with IM2Deep's constants.
_STUBS = {
    "im2deep/__init__.py": '''
import numpy as np
__version__ = "{version}"
SUMMARY, GAS, TEMP = 18509.8632163405, 28.013, 31.85 + 273.15

def predict(psm_list, predict_kwargs=None):
    assert predict_kwargs["num_threads"] >= 1
    out = []
    for psm in psm_list:
        seq, z = psm.peptidoform.rsplit("/", 1)
        out.append({ccs})
    return np.asarray(out)

def ccs2im(ccs, mz, charge):
    m = mz * charge
    reduced = m * GAS / (m + GAS)
    return ccs / (SUMMARY * charge / np.sqrt(reduced * TEMP))
''',
    "psm_utils/__init__.py": '''
class PSM:
    def __init__(self, peptidoform, spectrum_id):
        self.peptidoform, self.spectrum_id = peptidoform, spectrum_id

class PSMList(list):
    def __init__(self, psm_list):
        super().__init__(psm_list)
''',
    "torch/__init__.py": '''
def get_num_threads():
    return 4
''',
}


def _im2deep_stubs(root, version="2.0.2", ccs="300.0 + 10.0 * int(z) + len(seq)"):
    for rel, body in _STUBS.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body.replace("{version}", version).replace("{ccs}", ccs),
                        encoding="utf-8")
    return {"PYTHONPATH": str(root)}


def _im2deep_request(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({
        "id": pa.array([0, 1, 2], pa.uint32()),
        "peptidoform": pa.array(["PEPTIDEK", "PEPTIDEK", "SAM[Oxidation]PLER"], pa.string()),
        "charge": pa.array([2, 3, 2], pa.int32()),
        "precursor_mz": pa.array([465.73, 310.82, 409.20], pa.float64()),
    }), str(path))


def test_im2deep_worker_writes_one_finite_positive_im_per_request(tmp_path):
    import numpy as np

    from conftest import assert_engine_readable_parquet, read_columns, run_worker_ok

    env = _im2deep_stubs(tmp_path / "stubs")
    env["MUMDIA_IM2DEEP_THREAD_CAP"] = "2"
    _im2deep_request(tmp_path / "in.parquet")
    out = tmp_path / "out.parquet"
    stdout, _ = run_worker_ok("im2deep_worker.py", tmp_path / "in.parquet", out, 8, env=env)
    assert "torch threads=2" in stdout and "MUMDIA_IM2DEEP_THREAD_CAP" in stdout
    assert_engine_readable_parquet(out)
    got = read_columns(out)
    assert got["id"].tolist() == [0, 1, 2]
    ccs = np.array([300.0 + 20 + 8, 300.0 + 30 + 8, 300.0 + 20 + 18])
    assert np.allclose(got["ccs"], ccs.astype(np.float32))
    mz, z = np.array([465.73, 310.82, 409.20]), np.array([2, 3, 2])
    m = mz * z
    factor = 18509.8632163405 * z / np.sqrt(m * 28.013 / (m + 28.013) * (31.85 + 273.15))
    assert np.allclose(got["predicted_im"], ccs / factor, rtol=0, atol=1e-12)
    assert np.all((got["predicted_im"] > 0.3) & (got["predicted_im"] < 2.0))


def test_im2deep_worker_refuses_an_old_release_and_a_non_physical_value(tmp_path):
    from conftest import run_worker

    _im2deep_request(tmp_path / "in.parquet")
    old = _im2deep_stubs(tmp_path / "old", version="1.1.0")
    rc, _, err = run_worker("im2deep_worker.py", tmp_path / "in.parquet",
                            tmp_path / "a.parquet", 1, env=old)
    assert rc != 0 and "older than the required 2.0.0" in err
    bad = _im2deep_stubs(tmp_path / "bad", ccs="-1.0")
    rc, _, err = run_worker("im2deep_worker.py", tmp_path / "in.parquet",
                            tmp_path / "b.parquet", 1, env=bad)
    assert rc != 0 and "not a finite positive 1/K0" in err
    assert not (tmp_path / "b.parquet").exists()


@pytest.mark.parametrize("script", ["ms2pip_worker.py", "peptdeep_worker.py"])
def test_model_dir_follows_mumdia_model_dir(script, monkeypatch, tmp_path):
    """`MUMDIA_MODEL_DIR` moves a predictor's model downloads to `<dir>/<predictor>`;
    unset or blank, the predictor keeps its own default (None)."""
    spec = importlib.util.spec_from_file_location("mumdia_model_dir_" + script[:-3],
                                                  SCRIPTS / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    assert module.model_dir("x") is None
    monkeypatch.setenv("MUMDIA_MODEL_DIR", "  ")
    assert module.model_dir("x") is None
    monkeypatch.setenv("MUMDIA_MODEL_DIR", str(tmp_path))
    assert module.model_dir("x") == str(tmp_path / "x")


def test_peptdeep_home_is_set_only_when_mumdia_model_dir_is(monkeypatch, tmp_path):
    module = _load_peptdeep_worker()
    settings = {"PEPTDEEP_HOME": "~/peptdeep"}
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    assert module.use_model_dir(settings) is None
    assert settings["PEPTDEEP_HOME"] == "~/peptdeep"
    monkeypatch.setenv("MUMDIA_MODEL_DIR", str(tmp_path))
    assert module.use_model_dir(settings) == str(tmp_path / "peptdeep")
    assert settings["PEPTDEEP_HOME"] == str(tmp_path / "peptdeep")


@pytest.mark.parametrize("model_root", [None, "models"])
def test_ms2pip_worker_passes_the_model_dir_to_predict_batch(model_root, monkeypatch,
                                                             tmp_path):
    """The worker hands `<MUMDIA_MODEL_DIR>/ms2pip` to `predict_batch` as `model_dir`, and
    passes no `model_dir` at all without the variable, so MS2PIP's own default holds.
    MS2PIP and psm_utils are stood in for, so this runs without either installed."""
    import sys
    import types

    import pyarrow as pa
    import pyarrow.parquet as pq

    calls = []

    class PSM:
        def __init__(self, peptidoform, spectrum_id):
            self.peptidoform = peptidoform
            self.spectrum_id = spectrum_id

    class PSMList:
        def __init__(self, psm_list):
            self.psm_list = psm_list

    class Result:
        def __init__(self, psm):
            self.psm = psm
            self.predicted_intensity = None

    def predict_batch(psms, **kwargs):
        calls.append(kwargs)
        return [Result(p) for p in psms.psm_list]

    monkeypatch.setitem(sys.modules, "psm_utils",
                        types.SimpleNamespace(PSM=PSM, PSMList=PSMList))
    monkeypatch.setitem(sys.modules, "ms2pip",
                        types.SimpleNamespace(predict_batch=predict_batch))
    if model_root is None:
        monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    else:
        monkeypatch.setenv("MUMDIA_MODEL_DIR", str(tmp_path / model_root))
    inp, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    pq.write_table(pa.table({"id": pa.array([0, 1], pa.uint32()),
                             "peptidoform": ["PEPTIDE", "PEPTIDEK"],
                             "charge": [2, 3]}), inp)
    module = _load_ms2pip_worker()
    monkeypatch.setattr(sys, "argv", ["ms2pip_worker.py", str(inp), str(out), "HCD", "1"])
    module.main()
    assert len(calls) == 1
    if model_root is None:
        assert "model_dir" not in calls[0], calls[0]
    else:
        assert calls[0]["model_dir"] == str(tmp_path / model_root / "ms2pip")
    assert pq.read_table(out).num_rows == 0


def test_ms2pip_worker_writes_the_predictions_chunk_by_chunk(monkeypatch, tmp_path):
    """The worker writes each chunk's rows as soon as they are predicted: the file holds the
    flattened predictions in order, a result without predictions adds no rows, and the
    schema is the one an empty run writes. MS2PIP and psm_utils are stood in for."""
    import sys
    import types

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    class PSM:
        def __init__(self, peptidoform, spectrum_id):
            self.peptidoform = peptidoform
            self.spectrum_id = spectrum_id

    class PSMList:
        def __init__(self, psm_list):
            self.psm_list = psm_list

    class Result:
        def __init__(self, psm):
            self.psm = psm
            n = len(psm.peptidoform.split("/")[0]) - 1
            self.predicted_intensity = (
                None if psm.spectrum_id == "1"
                else {"b": np.linspace(-4.0, 1.0, n), "y": np.full(n, 0.5),
                      "b2": np.linspace(-9.0, -2.0, n)})

    results = []

    def predict_batch(psms, **kwargs):
        results.extend(Result(p) for p in psms.psm_list)
        return results[-len(psms.psm_list):]

    monkeypatch.setitem(sys.modules, "psm_utils",
                        types.SimpleNamespace(PSM=PSM, PSMList=PSMList))
    monkeypatch.setitem(sys.modules, "ms2pip",
                        types.SimpleNamespace(predict_batch=predict_batch))
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    inp, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    pq.write_table(pa.table({"id": pa.array([0, 1, 2], pa.uint32()),
                             "peptidoform": ["PEPTIDEK", "PEPTIDE", "ACDEFGHIK"],
                             "charge": [2, 2, 3]}), inp)
    module = _load_ms2pip_worker()
    monkeypatch.setattr(sys, "argv", ["ms2pip_worker.py", str(inp), str(out), "HCDch2", "1"])
    module.main()
    got = pq.read_table(out)
    want = module.to_table(*module.fragment_rows(results))
    assert got.num_rows == 3 * 7 + 3 * 8
    assert got.equals(want)
    assert got.schema.equals(module.to_table(*module.fragment_rows([])).schema)


# ------------------------------------------------ PS-20 / PS-23 sizing & pools


def test_peptdeep_worker_plan_cpu_execution_bounds_workers_by_cores_and_ram():
    """`plan_cpu_execution` caps workers by both physical cores and available RAM and
    guarantees `workers * threads_per_worker <= core_budget`."""
    module = _load_peptdeep_worker()
    gib = 1 << 30
    assert module.plan_cpu_execution(1, phys_cores=64, avail_ram_bytes=256 * gib) == (1, 1, 1)
    assert module.plan_cpu_execution(4, phys_cores=4, avail_ram_bytes=16 * gib) == (1, 4, 4)
    assert module.plan_cpu_execution(128, phys_cores=64, avail_ram_bytes=256 * gib) == (8, 8, 64)
    assert module.plan_cpu_execution(128, phys_cores=64, avail_ram_bytes=6 * gib) == (2, 32, 64)
    assert module.plan_cpu_execution(64, phys_cores=64, avail_ram_bytes=3 * gib) == (1, 64, 64)
    assert module.plan_cpu_execution(32, phys_cores=32, avail_ram_bytes=None) == (4, 8, 32)
    for asked in (1, 2, 3, 4, 7, 8, 16, 32, 64, 128):
        for phys in (1, 2, 4, 8, 16, 64):
            for ram in (None, 1 * gib, 4 * gib, 8 * gib, 64 * gib):
                w, tpw, budget = module.plan_cpu_execution(asked, phys_cores=phys, avail_ram_bytes=ram)
                assert 1 <= w <= module.PEPTDEEP_MAX_CPU_WORKERS
                assert tpw >= 1
                assert w * tpw <= budget


def test_peptdeep_worker_persistent_cpu_pool_reused_across_chunks_and_pins_threads(
    monkeypatch, tmp_path
):
    """One persistent pool is created across all chunks, thread env vars are overwritten
    before spawn, `torch.set_num_threads` is pinned, `predict_all` never spawns internal
    pools, PS-21 output is exact, and failures terminate/join the pool and clean up."""
    import os
    import sys
    import types

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from _lib_io import THREAD_ENV_VARS

    module = _load_peptdeep_worker()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "128")

    state = {"fail": False, "torch_intra": [], "torch_interop": [], "predict_calls": []}

    class FakeModelManager:
        def __init__(self, device="gpu"):
            self.ms2_model = types.SimpleNamespace(device="cpu")

        def load_installed_models(self, model):
            pass

        def predict_all(self, df, predict_items, frag_types, multiprocessing, process_num):
            state["predict_calls"].append((multiprocessing, process_num, len(df)))
            if state["fail"]:
                raise RuntimeError("boom in worker predict_all")
            pre_rows = []
            inten_rows = {c: [] for c in frag_types}
            cur = 0
            for _, row in df.iterrows():
                rid = int(row["mumdia_id"])
                n_aa = len(row["sequence"])
                w = n_aa - 1
                pre_rows.append((rid, n_aa, cur, cur + w))
                if rid % 3 == 0:
                    # Zero z2 -> expects single (b, 1, 2, 0.0) sentinel.
                    inten_rows["b_z1"].extend([0.5] + [0.0] * (w - 1))
                    inten_rows["b_z2"].extend([0.0] * w)
                    inten_rows["y_z1"].extend([0.0] * w)
                    inten_rows["y_z2"].extend([0.0] * w)
                else:
                    inten_rows["b_z1"].extend([0.2] + [0.0] * (w - 1))
                    inten_rows["b_z2"].extend([0.0] * w)
                    inten_rows["y_z1"].extend([0.3] + [0.0] * (w - 1))
                    inten_rows["y_z2"].extend([0.4] + [0.0] * (w - 1))
                cur += w
            pre = pd.DataFrame(
                pre_rows, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"]
            )
            return {
                "precursor_df": pre,
                "fragment_intensity_df": pd.DataFrame(inten_rows, dtype=np.float32),
            }

    fake_torch = types.SimpleNamespace(
        __version__="0.0-stub",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        set_num_threads=lambda n: state["torch_intra"].append(n),
        set_num_interop_threads=lambda n: state["torch_interop"].append(n),
    )
    fake_mod_df = pd.DataFrame(index=["Carbamidomethyl@C"])
    fake_settings = {"model_mgr": {"instrument_group": ["Lumos"]}}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "alphabase", types.ModuleType("alphabase"))
    monkeypatch.setitem(sys.modules, "alphabase.constants", types.ModuleType("alphabase.constants"))
    monkeypatch.setitem(
        sys.modules,
        "alphabase.constants.modification",
        types.SimpleNamespace(MOD_DF=fake_mod_df),
    )
    monkeypatch.setitem(sys.modules, "peptdeep", types.ModuleType("peptdeep"))
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.pretrained_models",
        types.SimpleNamespace(ModelManager=FakeModelManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.settings",
        types.SimpleNamespace(global_settings=fake_settings),
    )
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "cpu")
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    monkeypatch.setattr(module, "CHUNK_ROWS", 10)
    monkeypatch.setattr(module, "MIN_MP_ROWS", 5)
    monkeypatch.setattr(module, "MIN_SLICE_ROWS", 2)
    monkeypatch.setattr(module, "plan_cpu_execution", lambda asked: (3, 2, 6))

    pools = []

    class FakePool:
        def __init__(self, init_fn, initargs):
            self.closed = 0
            self.joined = 0
            self.terminated = 0
            self.inits = 1
            init_fn(*initargs)

        def imap(self, fn, tasks):
            for task in tasks:
                yield fn(task)

        def close(self):
            self.closed += 1

        def join(self):
            self.joined += 1

        def terminate(self):
            self.terminated += 1

    def fake_create_pool(workers, model, nce, instrument, threads_per_worker, model_home):
        assert workers == 3 and threads_per_worker == 2
        for var in THREAD_ENV_VARS:
            assert os.environ[var] == "2", f"{var} was {os.environ.get(var)!r}"
        p = FakePool(
            module._peptdeep_worker_init,
            (model, nce, instrument, threads_per_worker, model_home),
        )
        pools.append(p)
        return p

    monkeypatch.setattr(module, "_create_cpu_pool", fake_create_pool)

    # 25 rows: 2 unsupported (ids 1, 14) -> 23 supported -> 3 chunks (10, 10, 3).
    pforms = [
        "PEPT[+57.02]K" if i in (1, 14) else ("ACDE" if i % 2 == 0 else "FGHI")
        for i in range(25)
    ]
    inp = tmp_path / "mp_in.parquet"
    out = tmp_path / "mp_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(list(range(25)), pa.uint32()),
                "peptidoform": pa.array(pforms, pa.string()),
                "charge": pa.array([2] * 25, pa.int32()),
            }
        ),
        inp,
    )
    monkeypatch.setattr(
        sys, "argv", ["peptdeep_worker.py", str(inp), str(out), "generic", "30", "Lumos", "6"]
    )
    module.main()

    assert len(pools) == 1
    assert pools[0].inits == 1
    assert pools[0].closed == 1 and pools[0].joined == 1 and pools[0].terminated == 0
    assert 2 in state["torch_intra"]
    assert state["torch_interop"] == [1]
    assert all(mp is False and pn == 1 for mp, pn, _ in state["predict_calls"])

    got = pq.read_table(out)
    assert got.schema == module.OUT_SCHEMA
    row_map = {
        (rid, ion, ordinal, chg): val
        for rid, ion, ordinal, chg, val in zip(
            got.column("id").to_pylist(),
            got.column("ion_type").to_pylist(),
            got.column("ordinal").to_pylist(),
            got.column("frag_charge").to_pylist(),
            got.column("intensity").to_pylist(),
        )
    }
    supported_ids = [i for i in range(25) if i not in (1, 14)]
    assert {k[0] for k in row_map} == set(supported_ids)
    for rid in supported_ids:
        if rid % 3 == 0:
            assert {k for k in row_map if k[0] == rid} == {(rid, "b", 1, 1), (rid, "b", 1, 2)}
            assert row_map[(rid, "b", 1, 2)] == 0.0
        else:
            assert {k for k in row_map if k[0] == rid} == {
                (rid, "b", 1, 1),
                (rid, "y", 3, 1),
                (rid, "y", 3, 2),
            }
    assert not list(tmp_path.glob(f"{out.name}.tmp-*"))

    # Failure inside worker predict_all terminates and joins the pool, leaving no output/tmp.
    pools.clear()
    state["fail"] = True
    out_fail = tmp_path / "mp_fail.parquet"
    monkeypatch.setattr(
        sys, "argv", ["peptdeep_worker.py", str(inp), str(out_fail), "generic", "30", "Lumos", "6"]
    )
    with pytest.raises(RuntimeError, match="boom in worker predict_all"):
        module.main()
    assert len(pools) == 1
    assert pools[0].terminated == 1 and pools[0].joined == 1
    assert not out_fail.exists()
    assert not list(tmp_path.glob(f"{out_fail.name}.tmp-*"))


def test_peptdeep_worker_single_process_pins_threads_and_never_uses_internal_mp(
    monkeypatch, tmp_path
):
    """Single-process CPU execution (`asked=1`, `n_kept >= MIN_MP_ROWS`) never spawns a pool,
    pins BLAS/OMP env and torch threads to 1, and always passes `multiprocessing=False`."""
    import os
    import sys
    import types

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from _lib_io import THREAD_ENV_VARS

    module = _load_peptdeep_worker()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "64")

    calls = []
    torch_intra = []

    class FakeModelManager:
        def __init__(self, device="gpu"):
            self.ms2_model = types.SimpleNamespace(device="cpu")

        def load_installed_models(self, model):
            pass

        def predict_all(self, df, predict_items, frag_types, multiprocessing, process_num):
            calls.append((multiprocessing, process_num))
            pre_rows = []
            inten_rows = {c: [] for c in frag_types}
            cur = 0
            for _, row in df.iterrows():
                n_aa = len(row["sequence"])
                w = n_aa - 1
                pre_rows.append((int(row["mumdia_id"]), n_aa, cur, cur + w))
                inten_rows["b_z1"].extend([0.5] * w)
                inten_rows["b_z2"].extend([0.0] * w)
                inten_rows["y_z1"].extend([0.0] * w)
                inten_rows["y_z2"].extend([0.2] * w)
                cur += w
            pre = pd.DataFrame(
                pre_rows, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"]
            )
            return {
                "precursor_df": pre,
                "fragment_intensity_df": pd.DataFrame(inten_rows, dtype=np.float32),
            }

    fake_torch = types.SimpleNamespace(
        __version__="0.0-stub",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        set_num_threads=lambda n: torch_intra.append(n),
    )
    fake_settings = {"model_mgr": {"instrument_group": ["Lumos"]}}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "alphabase", types.ModuleType("alphabase"))
    monkeypatch.setitem(sys.modules, "alphabase.constants", types.ModuleType("alphabase.constants"))
    monkeypatch.setitem(
        sys.modules,
        "alphabase.constants.modification",
        types.SimpleNamespace(MOD_DF=pd.DataFrame(index=["Carbamidomethyl@C"])),
    )
    monkeypatch.setitem(sys.modules, "peptdeep", types.ModuleType("peptdeep"))
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.pretrained_models",
        types.SimpleNamespace(ModelManager=FakeModelManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.settings",
        types.SimpleNamespace(global_settings=fake_settings),
    )
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "cpu")
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    monkeypatch.setattr(module, "MIN_MP_ROWS", 2)
    monkeypatch.setattr(
        module,
        "_create_cpu_pool",
        lambda *a, **kw: pytest.fail("single-process path must not create a pool"),
    )

    inp = tmp_path / "single_in.parquet"
    out = tmp_path / "single_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(list(range(6)), pa.uint32()),
                "peptidoform": pa.array(["ACDE"] * 6, pa.string()),
                "charge": pa.array([2] * 6, pa.int32()),
            }
        ),
        inp,
    )
    monkeypatch.setattr(
        sys, "argv", ["peptdeep_worker.py", str(inp), str(out), "generic", "30", "Lumos", "1"]
    )
    module.main()

    assert calls == [(False, 1)]
    assert torch_intra and torch_intra[-1] == 1
    for var in THREAD_ENV_VARS:
        assert os.environ[var] == "1", f"{var} was {os.environ.get(var)!r}"
    assert pq.read_table(out).schema == module.OUT_SCHEMA


def test_ms2pip_worker_plan_workers_bounds_by_cores_and_ram_and_decouples_chunk():
    """`plan_workers` caps workers by cores, RAM, and `MS2PIP_MAX_WORKERS`, and chunk sizes
    are fixed constants decoupled from the worker count."""
    module = _load_ms2pip_worker()
    gib = 1 << 30
    assert module.plan_workers(1, phys_cores=32, avail_ram_bytes=64 * gib) == (1, 1)
    assert module.plan_workers(32, phys_cores=32, avail_ram_bytes=64 * gib) == (32, 32)
    assert module.plan_workers(128, phys_cores=64, avail_ram_bytes=256 * gib) == (32, 64)
    assert module.plan_workers(128, phys_cores=64, avail_ram_bytes=4 * gib) == (5, 64)
    assert module.plan_workers(128, phys_cores=64, avail_ram_bytes=1 * gib) == (1, 64)
    assert module.plan_workers(32, phys_cores=32, avail_ram_bytes=None) == (8, 32)
    assert module.TASK_ROWS <= 100_000
    assert module.SINGLE_PROC_CHUNK_ROWS <= 100_000


def test_ms2pip_worker_persistent_pool_reused_across_chunks_pins_threads_and_aggregates_nonfinite(
    monkeypatch, tmp_path
):
    """One persistent spawn pool handles all streaming batches with BLAS/OMP pinned to 1,
    bounded in-flight deque, exact FIFO order matching single-process output, aggregated
    `NONFINITE` count, and proper terminate/join cleanup on worker error."""
    import os
    import sys
    import types

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from _lib_io import THREAD_ENV_VARS

    module = _load_ms2pip_worker()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "128")

    state = {"fail": False, "calls": []}

    class PSM:
        def __init__(self, peptidoform, spectrum_id):
            self.peptidoform = peptidoform
            self.spectrum_id = spectrum_id

    class PSMList:
        def __init__(self, psm_list):
            self.psm_list = psm_list

    class Result:
        def __init__(self, psm):
            self.psm = psm
            rid = int(psm.spectrum_id)
            if rid == 5:
                self.predicted_intensity = None
            else:
                n = len(psm.peptidoform.split("/")[0]) - 1
                b = np.linspace(-3.0, 0.5, n) + rid * 0.01
                if rid == 12:
                    b[0] = np.nan
                self.predicted_intensity = {
                    "b": b,
                    "y": np.full(n, 0.25 + rid * 0.01),
                    "b2": np.linspace(-6.0, -1.0, n),
                }

    def predict_batch(psms, **kwargs):
        state["calls"].append((len(psms.psm_list), dict(kwargs)))
        if state["fail"] and any(int(p.spectrum_id) >= 10 for p in psms.psm_list):
            raise RuntimeError("boom in ms2pip worker batch")
        return [Result(p) for p in psms.psm_list]

    monkeypatch.setitem(sys.modules, "psm_utils", types.SimpleNamespace(PSM=PSM, PSMList=PSMList))
    monkeypatch.setitem(sys.modules, "ms2pip", types.SimpleNamespace(predict_batch=predict_batch))
    monkeypatch.setenv("MUMDIA_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(module, "TASK_ROWS", 5)
    monkeypatch.setattr(module, "plan_workers", lambda asked: (3, 6))

    pools = []

    class _FakeAsyncResult:
        def __init__(self, pool, fn, args):
            self._pool = pool
            self._fn = fn
            self._args = args
            self._pool.in_flight += 1
            self._pool.max_in_flight = max(self._pool.max_in_flight, self._pool.in_flight)

        def get(self):
            self._pool.in_flight -= 1
            return self._fn(*self._args)

    class FakePool:
        def __init__(self, init_fn, initargs):
            self.closed = 0
            self.joined = 0
            self.terminated = 0
            self.inits = 1
            self.in_flight = 0
            self.max_in_flight = 0
            init_fn(*initargs)

        def apply_async(self, fn, args):
            return _FakeAsyncResult(self, fn, args)

        def close(self):
            self.closed += 1

        def join(self):
            self.joined += 1

        def terminate(self):
            self.terminated += 1

    def fake_create_pool(workers, model, where):
        assert workers == 3
        for var in THREAD_ENV_VARS:
            assert os.environ[var] == "1", f"{var} was {os.environ.get(var)!r}"
        p = FakePool(module._ms2pip_worker_init, (model, where))
        pools.append(p)
        return p

    monkeypatch.setattr(module, "_create_ms2pip_pool", fake_create_pool)

    pforms = ["PEPTIDEK" if i % 2 == 0 else "ACDEFGHIK" for i in range(18)]
    charges = [2 if i % 3 == 0 else 3 for i in range(18)]
    inp = tmp_path / "ms2pip_mp_in.parquet"
    out = tmp_path / "ms2pip_mp_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(list(range(18)), pa.uint32()),
                "peptidoform": pa.array(pforms, pa.string()),
                "charge": pa.array(charges, pa.int32()),
            }
        ),
        inp,
    )
    monkeypatch.setattr(
        sys, "argv", ["ms2pip_worker.py", str(inp), str(out), "HCDch2", "6"]
    )
    module.main()

    assert len(pools) == 1
    assert pools[0].inits == 1
    assert pools[0].closed == 1 and pools[0].joined == 1 and pools[0].terminated == 0
    assert 1 <= pools[0].max_in_flight <= 6
    expected_model_dir = str(tmp_path / "models" / "ms2pip")
    for batch_len, kw in state["calls"]:
        assert kw["processes"] == 1
        assert kw["model_dir"] == expected_model_dir
        assert batch_len <= module.TASK_ROWS
    assert module.NONFINITE[0] == 1

    # Single-process reference over ids 0..17.
    ref_psms = PSMList(
        [PSM(f"{pf}/{z}", str(i)) for i, (pf, z) in enumerate(zip(pforms, charges))]
    )
    saved_nf = module.NONFINITE[0]
    module.NONFINITE[0] = 0
    want = module.to_table(*module.fragment_rows([Result(p) for p in ref_psms.psm_list]))
    assert module.NONFINITE[0] == 1
    module.NONFINITE[0] = saved_nf
    got = pq.read_table(out)
    assert got.equals(want)
    assert not list(tmp_path.glob(f"{out.name}.tmp-*"))

    # Exception inside a worker batch terminates and joins pool, leaving no output/tmp.
    pools.clear()
    state["fail"] = True
    out_fail = tmp_path / "ms2pip_mp_fail.parquet"
    monkeypatch.setattr(
        sys, "argv", ["ms2pip_worker.py", str(inp), str(out_fail), "HCDch2", "6"]
    )
    with pytest.raises(RuntimeError, match="boom in ms2pip worker batch"):
        module.main()
    assert len(pools) == 1
    assert pools[0].terminated == 1 and pools[0].joined == 1
    assert not out_fail.exists()
    assert not list(tmp_path.glob(f"{out_fail.name}.tmp-*"))


def test_ms2pip_worker_single_process_streams_fixed_chunks_and_handles_empty(
    monkeypatch, tmp_path
):
    """Single-process mode streams `SINGLE_PROC_CHUNK_ROWS` batches with `processes=1`,
    never spawns a pool, and handles 0-row inputs cleanly even when `procs=8`."""
    import sys
    import types

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    module = _load_ms2pip_worker()
    calls = []

    class PSM:
        def __init__(self, peptidoform, spectrum_id):
            self.peptidoform = peptidoform
            self.spectrum_id = spectrum_id

    class PSMList:
        def __init__(self, psm_list):
            self.psm_list = psm_list

    class Result:
        def __init__(self, psm):
            self.psm = psm
            n = len(psm.peptidoform.split("/")[0]) - 1
            self.predicted_intensity = {"b": np.zeros(n), "y": np.ones(n)}

    def predict_batch(psms, **kwargs):
        calls.append((len(psms.psm_list), kwargs["processes"]))
        return [Result(p) for p in psms.psm_list]

    monkeypatch.setitem(sys.modules, "psm_utils", types.SimpleNamespace(PSM=PSM, PSMList=PSMList))
    monkeypatch.setitem(sys.modules, "ms2pip", types.SimpleNamespace(predict_batch=predict_batch))
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    monkeypatch.setattr(module, "SINGLE_PROC_CHUNK_ROWS", 4)
    monkeypatch.setattr(
        module,
        "_create_ms2pip_pool",
        lambda *a, **kw: pytest.fail("must not spawn a pool here"),
    )

    pforms = ["PEPTK"] * 10
    inp = tmp_path / "single10.parquet"
    out = tmp_path / "single10_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(list(range(10)), pa.uint32()),
                "peptidoform": pa.array(pforms, pa.string()),
                "charge": pa.array([2] * 10, pa.int32()),
            }
        ),
        inp,
    )
    monkeypatch.setattr(sys, "argv", ["ms2pip_worker.py", str(inp), str(out), "HCD", "1"])
    module.main()
    assert calls == [(4, 1), (4, 1), (2, 1)]
    ref = module.to_table(
        *module.fragment_rows([Result(PSM(f"{pf}/2", str(i))) for i, pf in enumerate(pforms)])
    )
    assert pq.read_table(out).equals(ref)

    calls.clear()
    inp_empty = tmp_path / "empty.parquet"
    out_empty = tmp_path / "empty_out.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([], pa.uint32()),
                "peptidoform": pa.array([], pa.string()),
                "charge": pa.array([], pa.int32()),
            }
        ),
        inp_empty,
    )
    monkeypatch.setattr(
        sys, "argv", ["ms2pip_worker.py", str(inp_empty), str(out_empty), "HCD", "8"]
    )
    module.main()
    assert calls == []
    got_empty = pq.read_table(out_empty)
    assert got_empty.num_rows == 0
    assert got_empty.schema.equals(module.to_table(*module.fragment_rows([])).schema)


# ------------------------------------------------ PS-22 / PS-24 / PS-28


def test_peptdeep_parse_peptidoform_fast_path_and_edge_cases():
    """ASCII unmodified fast path matches the char-by-char reference on all edge cases."""
    module = _load_peptdeep_worker()

    def _ref_parse(pform):
        seq, mods, sites = [], [], []
        i, n = 0, len(pform)
        if i < n and pform[i] == "[":
            close = pform.find("]", i)
            if close < 0 or close + 1 >= n or pform[close + 1] != "-":
                return None
            if module._is_mass_delta(pform[i + 1:close]):
                return None
            mods.append(f"{pform[i + 1:close]}@Any_N-term")
            sites.append(0)
            i = close + 2
        while i < n:
            c = pform[i]
            if c == "-":
                if i + 1 >= n or pform[i + 1] != "[":
                    return None
                close = pform.find("]", i + 1)
                if close < 0 or close != n - 1:
                    return None
                if module._is_mass_delta(pform[i + 2:close]):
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
                name = pform[i + 1:close]
                if module._is_mass_delta(name):
                    return None
                mods.append(f"{name}@{seq[-1]}")
                sites.append(len(seq))
                i = close + 1
        if not seq:
            return None
        return "".join(seq), ";".join(mods), ";".join(str(s) for s in sites)

    cases = [
        "",
        "PEPTIDEK",
        "peptidek",
        "PEPTÏDE",
        "PEP1TIDE",
        "PEP TIDE",
        "PEPTIDE\n",
        "PEP-TIDE",
        "[Acetyl]-PEPK",
        "PEPK-[Amidated]",
        "PEC[Carbamidomethyl]TIDE",
        "M[Oxidation]PEC[Carbamidomethyl]K",
        "[+42.0]-PEPK",
        "PEPK-[-1.0]",
        "PEPT[Oxidation",
    ]
    for s in cases:
        assert module.parse_peptidoform(s) == _ref_parse(s), repr(s)


def test_peptdeep_worker_streams_large_string_dict_and_multi_rg_with_exact_unsupported_summary(
    monkeypatch, tmp_path, capsys
):
    """Two-pass streaming handles string, large_string, dictionary, and 0-row inputs across
    uneven row groups without calling `pq.read_table`, emits exact CHUNK_ROWS-aligned
    supported batches, and prints the exact count and lexicographically smallest 5 samples."""
    import sys
    import types

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    module = _load_peptdeep_worker()
    orig_read_table = pq.read_table
    chunk_sizes = []

    class FakeModelManager:
        def __init__(self, device="gpu"):
            self.ms2_model = types.SimpleNamespace(device="cpu")

        def load_installed_models(self, model):
            pass

        def predict_all(self, df, predict_items, frag_types, multiprocessing, process_num):
            chunk_sizes.append(len(df))
            pre_rows = []
            inten_rows = {c: [] for c in frag_types}
            cur = 0
            for _, row in df.iterrows():
                n_aa = len(row["sequence"])
                w = n_aa - 1
                pre_rows.append((int(row["mumdia_id"]), n_aa, cur, cur + w))
                inten_rows["b_z1"].extend([0.5] + [0.0] * (w - 1))
                inten_rows["b_z2"].extend([0.0] * w)
                inten_rows["y_z1"].extend([0.0] * w)
                inten_rows["y_z2"].extend([0.25] + [0.0] * (w - 1))
                cur += w
            return {
                "precursor_df": pd.DataFrame(
                    pre_rows, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"]
                ),
                "fragment_intensity_df": pd.DataFrame(inten_rows, dtype=np.float32),
            }

    fake_torch = types.SimpleNamespace(
        __version__="0.0-stub", cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "alphabase", types.ModuleType("alphabase"))
    monkeypatch.setitem(sys.modules, "alphabase.constants", types.ModuleType("alphabase.constants"))
    monkeypatch.setitem(
        sys.modules,
        "alphabase.constants.modification",
        types.SimpleNamespace(MOD_DF=pd.DataFrame(index=["Carbamidomethyl@C"])),
    )
    monkeypatch.setitem(sys.modules, "peptdeep", types.ModuleType("peptdeep"))
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.pretrained_models",
        types.SimpleNamespace(ModelManager=FakeModelManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.settings",
        types.SimpleNamespace(
            global_settings={"model_mgr": {"instrument_group": ["Lumos"]}}
        ),
    )
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "cpu")
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    monkeypatch.setattr(module, "CHUNK_ROWS", 5)
    monkeypatch.setattr(
        pq,
        "read_table",
        lambda *a, **kw: pytest.fail("peptdeep_worker must not call pq.read_table"),
    )

    # 23 rows across uneven row groups [6, 9, 8]: 9 unsupported (8 distinct, "A_BAD[" dup)
    # and 14 supported (including duplicate modified peptidoform across z=2, 3) -> [5, 5, 4].
    pforms = [
        # RG 0 (6 rows: 2 bad, 4 good)
        "Z_BAD[",
        "ACDE",
        "PEC[Carbamidomethyl]TIDE",
        "A_BAD[",
        "acde",
        "PEC[Carbamidomethyl]TIDE",
        # RG 1 (9 rows: 4 bad, 5 good)
        "M_BAD[",
        "FGHI",
        "B_BAD[",
        "KLMN",
        "F_BAD[",
        "PEC[Carbamidomethyl]TIDE",
        "C_BAD[",
        "PEPTIDEK",
        "ACDE",
        # RG 2 (8 rows: 3 bad, 5 good)
        "A_BAD[",
        "D_BAD[",
        "FGHI",
        "E_BAD[",
        "acde",
        "KLMN",
        "PEPTIDEK",
        "PEC[Carbamidomethyl]TIDE",
    ]
    charges = [2 if i % 2 == 0 else 3 for i in range(len(pforms))]
    ids = list(range(len(pforms)))

    # Direct dictionary-decode smoke check even if a Parquet version decodes on read.
    dict_col = pa.array(["ACDE", "FGHI"], pa.string()).dictionary_encode()
    assert module._decode_if_dict(dict_col).type == pa.string()
    parsed_ids, parsed_seqs, parsed_mods, parsed_sites, parsed_chgs = module._parse_batch(
        dict_col,
        np.array([0, 1], dtype=np.uint32),
        np.array([2, 3], dtype=np.int32),
        False,
    )
    assert parsed_ids.tolist() == [0, 1]
    assert parsed_seqs == ["ACDE", "FGHI"]
    assert parsed_mods == ["", ""]
    assert parsed_sites == ["", ""]
    assert parsed_chgs.tolist() == [2, 3]

    variants = [
        ("string", pa.array(pforms, pa.string())),
        ("large_string", pa.array(pforms, pa.large_string())),
        ("dict", pa.array(pforms, pa.string()).dictionary_encode()),
    ]
    expected_bad_ids = {i for i, p in enumerate(pforms) if p.endswith("[")}
    expected_good_ids = set(ids) - expected_bad_ids

    for label, pf_arr in variants:
        inp = tmp_path / f"in_{label}.parquet"
        out = tmp_path / f"out_{label}.parquet"
        tbl = pa.table(
            {
                "id": pa.array(ids, pa.uint32()),
                "peptidoform": pf_arr,
                "charge": pa.array(charges, pa.int32()),
            }
        )
        with pq.ParquetWriter(str(inp), tbl.schema, compression="snappy") as writer:
            writer.write_table(tbl.slice(0, 6))
            writer.write_table(tbl.slice(6, 9))
            writer.write_table(tbl.slice(15, 8))
        chunk_sizes.clear()
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp), str(out)])
        module.main()
        stdout = capsys.readouterr().out
        assert "9 of 23 peptidoforms are not" in stdout
        assert "e.g. A_BAD[, B_BAD[, C_BAD[, D_BAD[, E_BAD[" in stdout
        assert chunk_sizes == [5, 5, 4], label
        got = orig_read_table(out)
        assert got.schema == module.OUT_SCHEMA
        assert set(got.column("id").to_pylist()) == expected_good_ids
        assert not (set(got.column("id").to_pylist()) & expected_bad_ids)
        assert not list(tmp_path.glob(f"{out.name}.tmp-*"))

    # 0-row input writes valid 0-row OUT_SCHEMA parquet with no leftover tmp files.
    inp_empty = tmp_path / "in_empty.parquet"
    out_empty = tmp_path / "out_empty.parquet"
    in_schema = pa.schema(
        [("id", pa.uint32()), ("peptidoform", pa.string()), ("charge", pa.int32())]
    )
    with pq.ParquetWriter(str(inp_empty), in_schema, compression="snappy"):
        pass
    chunk_sizes.clear()
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp_empty), str(out_empty)])
    module.main()
    assert chunk_sizes == []
    got_empty = orig_read_table(out_empty)
    assert got_empty.num_rows == 0
    assert got_empty.schema == module.OUT_SCHEMA
    assert not list(tmp_path.glob(f"{out_empty.name}.tmp-*"))


def test_peptdeep_worker_gpu_prefetch_preserves_order_and_propagates_errors(
    monkeypatch, tmp_path
):
    """`_prefetch_one` preserves FIFO order, propagates producer errors, stops cleanly on
    early consumer exit without leaking threads, and `main()` enables it only on CUDA."""
    import sys
    import threading
    import types

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    module = _load_peptdeep_worker()

    # (a) Normal FIFO order and empty iterable.
    assert list(module._prefetch_one(range(5))) == [0, 1, 2, 3, 4]
    assert list(module._prefetch_one([])) == []
    assert [t for t in threading.enumerate() if t.name == "peptdeep-prefetch"] == []

    # (b) Producer exception is re-raised on the consumer thread and thread is joined.
    def _boom_gen():
        yield 0
        yield 1
        raise ValueError("prefetch boom")

    got = []
    with pytest.raises(ValueError, match="prefetch boom"):
        for x in module._prefetch_one(_boom_gen()):
            got.append(x)
    assert got == [0, 1]
    assert [t for t in threading.enumerate() if t.name == "peptdeep-prefetch"] == []

    # (c) Early consumer break halts producer via stop event, closes generator, and joins.
    state = {"closed": False}

    def _long_gen():
        try:
            for i in range(1000):
                yield i
        finally:
            state["closed"] = True

    gen = module._prefetch_one(_long_gen())
    first = next(gen)
    gen.close()
    assert first == 0
    assert state["closed"] is True
    assert [t for t in threading.enumerate() if t.name == "peptdeep-prefetch"] == []

    # (d) `main()` uses `_prefetch_one` on CUDA and stays synchronous on CPU.
    dev_state = {"device": "cuda"}
    prefetch_calls = []
    orig_prefetch = module._prefetch_one

    def _spy_prefetch(it):
        prefetch_calls.append(1)
        return orig_prefetch(it)

    class FakeModelManager:
        def __init__(self, device="gpu"):
            self.ms2_model = types.SimpleNamespace(device=dev_state["device"])

        def load_installed_models(self, model):
            pass

        def predict_all(self, df, predict_items, frag_types, multiprocessing, process_num):
            pre_rows = []
            inten_rows = {c: [] for c in frag_types}
            cur = 0
            for _, row in df.iterrows():
                n_aa = len(row["sequence"])
                w = n_aa - 1
                pre_rows.append((int(row["mumdia_id"]), n_aa, cur, cur + w))
                inten_rows["b_z1"].extend([0.4] + [0.0] * (w - 1))
                inten_rows["b_z2"].extend([0.0] * w)
                inten_rows["y_z1"].extend([0.0] * w)
                inten_rows["y_z2"].extend([0.2] + [0.0] * (w - 1))
                cur += w
            return {
                "precursor_df": pd.DataFrame(
                    pre_rows, columns=["mumdia_id", "nAA", "frag_start_idx", "frag_stop_idx"]
                ),
                "fragment_intensity_df": pd.DataFrame(inten_rows, dtype=np.float32),
            }

    fake_torch = types.SimpleNamespace(
        __version__="0.0-stub", cuda=types.SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "alphabase", types.ModuleType("alphabase"))
    monkeypatch.setitem(sys.modules, "alphabase.constants", types.ModuleType("alphabase.constants"))
    monkeypatch.setitem(
        sys.modules,
        "alphabase.constants.modification",
        types.SimpleNamespace(MOD_DF=pd.DataFrame(index=["Carbamidomethyl@C"])),
    )
    monkeypatch.setitem(sys.modules, "peptdeep", types.ModuleType("peptdeep"))
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.pretrained_models",
        types.SimpleNamespace(ModelManager=FakeModelManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "peptdeep.settings",
        types.SimpleNamespace(
            global_settings={"model_mgr": {"instrument_group": ["Lumos"]}}
        ),
    )
    monkeypatch.delenv("MUMDIA_MODEL_DIR", raising=False)
    monkeypatch.setattr(module, "CHUNK_ROWS", 2)
    monkeypatch.setattr(module, "_prefetch_one", _spy_prefetch)

    inp = tmp_path / "pf_in.parquet"
    out_cuda = tmp_path / "pf_cuda.parquet"
    out_cpu = tmp_path / "pf_cpu.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([0, 1, 2, 3, 4], pa.uint32()),
                "peptidoform": pa.array(["ACDE", "FGHI", "KLMN", "PEPTK", "ACDE"], pa.string()),
                "charge": pa.array([2, 3, 2, 3, 2], pa.int32()),
            }
        ),
        inp,
    )

    dev_state["device"] = "cuda"
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "auto")
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp), str(out_cuda)])
    module.main()
    assert len(prefetch_calls) == 1

    prefetch_calls.clear()
    dev_state["device"] = "cpu"
    monkeypatch.setenv("MUMDIA_PEPTDEEP_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["peptdeep_worker.py", str(inp), str(out_cpu)])
    module.main()
    assert prefetch_calls == []

    assert pq.read_table(out_cuda).equals(pq.read_table(out_cpu))
    assert not list(tmp_path.glob("*.tmp-*"))


def test_ms2pip_fragment_rows_filters_zeros_and_emits_charge_aware_sentinels():
    """PS-24 drops exact `0.0` float32 intensities after clipping and non-finite zeroing,
    emits charge-aware sentinels, consumes generators single-pass, and keeps keys unique."""
    import numpy as np

    module = _load_ms2pip_worker()

    class Psm:
        def __init__(self, sid):
            self.spectrum_id = sid

    class Res:
        def __init__(self, sid, pred):
            self.psm = Psm(sid)
            self.predicted_intensity = pred

    cases = [
        # 1: normal *ch2 with positives, clipped zeros (-20, -10, -15, -inf), and non-finites.
        Res(
            "1",
            {
                "b": np.array([-1.0, -20.0, np.nan, 2000.0]),
                "y": np.array([-2.0, np.inf, -np.inf, -10.0]),
                "b2": np.array([-3.0, -20.0]),
                "y2": np.array([-15.0]),
            },
        ),
        # 2: *ch2 with positive z=1 and all z=2 <= -10 or NaN -> single (b, 1, 2, +0.0).
        Res("2", {"b": np.array([-1.0]), "b2": np.array([-10.0, -20.0]), "y2": np.array([np.nan])}),
        # 3: *ch2 with all z=1 and all z=2 <= -10 -> ONLY single (b, 1, 2, +0.0).
        Res(
            "3",
            {
                "b": np.array([-20.0]),
                "y": np.array([-1000.0]),
                "b2": np.array([-15.0]),
                "y2": np.array([-30.0]),
            },
        ),
        # 4: charge-1-only with all z=1 <= -10 -> single (b, 1, 1, +0.0), NEVER charge 2.
        Res("4", {"b": np.array([-20.0]), "y": np.array([-10.0])}),
        # 5: charge-1-only with all z=1 non-finite -> single (b, 1, 1, +0.0), NEVER charge 2.
        Res("5", {"b": np.array([np.nan]), "y": np.array([np.inf])}),
        # 6: empty predictions -> 0 rows.
        Res("6", None),
        Res("7", {}),
        Res("8", {"b": [], "y": None}),
    ]

    module.NONFINITE[0] = 0
    got = module.fragment_rows(r for r in cases)
    assert module.NONFINITE[0] == 6
    m = _rows_bit_map(got)
    pos_zero = np.float32(0.0).view(np.uint32).item()

    def _f32_bits(x):
        return np.float32(np.clip(np.power(2.0, np.float64(x)) - 0.001, 0.0, None)).view(
            np.uint32
        ).item()

    assert {k for k in m if k[0] == 1} == {(1, 0, 1, 1), (1, 1, 1, 1), (1, 0, 1, 2)}
    assert m[(1, 0, 1, 1)] == _f32_bits(-1.0)
    assert m[(1, 1, 1, 1)] == _f32_bits(-2.0)
    assert m[(1, 0, 1, 2)] == _f32_bits(-3.0)
    assert {k for k in m if k[0] == 2} == {(2, 0, 1, 1), (2, 0, 1, 2)}
    assert m[(2, 0, 1, 1)] == _f32_bits(-1.0)
    assert m[(2, 0, 1, 2)] == pos_zero == 0
    assert {k for k in m if k[0] == 3} == {(3, 0, 1, 2)}
    assert m[(3, 0, 1, 2)] == pos_zero == 0
    assert {k for k in m if k[0] == 4} == {(4, 0, 1, 1)}
    assert m[(4, 0, 1, 1)] == pos_zero == 0
    assert {k for k in m if k[0] == 5} == {(5, 0, 1, 1)}
    assert m[(5, 0, 1, 1)] == pos_zero == 0
    assert not any(k[0] in (6, 7, 8) for k in m)


def test_ms2pip_fragment_rows_matches_reference_across_block_flushes_and_long_series(
    monkeypatch,
):
    """Bit-exact parity against per-fragment reference across forced block flushes,
    series longer than `_BLOCK_ELEMS` and `_ORD_LUT`, mixed input types, and the
    single-block fast path."""
    import numpy as np

    module = _load_ms2pip_worker()

    class Psm:
        def __init__(self, sid):
            self.spectrum_id = sid

    class Res:
        def __init__(self, sid, pred):
            self.psm = Psm(sid)
            self.predicted_intensity = pred

    def _ref(results):
        ids, ions, ords, chgs, ints = [], [], [], [], []
        n_bad = 0
        for r in results:
            pred = r.predicted_intensity
            if not pred:
                continue
            rid = int(r.psm.spectrum_id)
            saw_z1 = saw_z2 = has_z1 = has_z2 = False
            for key, code, charge in module.SERIES:
                arr = pred.get(key)
                if arr is None:
                    continue
                arr = np.asarray(arr, dtype=np.float64).ravel()
                if arr.size == 0:
                    continue
                if charge == 1:
                    saw_z1 = True
                else:
                    saw_z2 = True
                with np.errstate(over="ignore", invalid="ignore"):
                    lin = np.clip(np.power(2.0, arr) - 0.001, 0.0, None).astype(np.float32)
                bad = ~np.isfinite(lin)
                if bad.any():
                    n_bad += int(bad.sum())
                    lin[bad] = 0.0
                for idx, val in enumerate(lin, 1):
                    if val > 0.0:
                        if charge == 1:
                            has_z1 = True
                        else:
                            has_z2 = True
                        ids.append(rid)
                        ions.append(code)
                        ords.append(idx)
                        chgs.append(charge)
                        ints.append(val)
            if saw_z2 and not has_z2:
                ids.append(rid)
                ions.append(0)
                ords.append(1)
                chgs.append(2)
                ints.append(np.float32(0.0))
            elif (not saw_z2) and saw_z1 and not has_z1:
                ids.append(rid)
                ions.append(0)
                ords.append(1)
                chgs.append(1)
                ints.append(np.float32(0.0))
        return (
            (
                np.asarray(ids, dtype=np.uint32),
                np.asarray(ions, dtype=np.int8),
                np.asarray(ords, dtype=np.int32),
                np.asarray(chgs, dtype=np.int32),
                np.asarray(ints, dtype=np.float32),
            ),
            n_bad,
        )

    # Single-block fast path (`len(p_ids) == 1`): exact dtypes and values.
    simple = [
        Res("1", {"b": np.array([0.0, 1.0]), "y": np.array([-1.0])}),
        Res("2", {"b": np.array([2.0]), "b2": np.array([0.5])}),
    ]
    module.NONFINITE[0] = 0
    got_single = module.fragment_rows(simple)
    want_single, bad_single = _ref(simple)
    assert module.NONFINITE[0] == bad_single == 0
    for g, w in zip(got_single, want_single):
        assert g.dtype == w.dtype
    assert _rows_bit_map(got_single) == _rows_bit_map(want_single)

    # Forced block flushes, long series, float32, list of ints, 0-d array, and empty array.
    monkeypatch.setattr(module, "_BLOCK_ELEMS", 64)
    monkeypatch.setattr(module, "_BLOCK_PRECS", 3)
    monkeypatch.setattr(module, "_ORD_LUT", np.arange(1, 5, dtype=np.int32))

    rng = np.random.default_rng(42)
    cases = [
        Res(
            "100",
            {
                "b": rng.uniform(-15.0, 2.0, 100),
                "y": np.array([], dtype=np.float64),
                "b2": np.array([-20.0, 0.0, 2.0], dtype=np.float32),
            },
        ),
        Res("101", {"b": [-1, 0, 2, -20], "y": np.array(-1.0)}),
    ]
    for rid in range(102, 130):
        pred = {}
        keys = ("b", "y", "b2", "y2") if rid % 2 == 0 else ("b", "y")
        for key in keys:
            arr = rng.uniform(-14.0, 1.5, int(rng.integers(1, 12)))
            r = rng.random(arr.size)
            arr[r < 0.05] = np.nan
            arr[(r >= 0.05) & (r < 0.08)] = np.inf
            arr[(r >= 0.08) & (r < 0.11)] = -np.inf
            arr[(r >= 0.11) & (r < 0.14)] = 2000.0
            if rid % 5 == 0 and key in ("b2", "y2"):
                arr[:] = -20.0
            if rid % 7 == 0:
                arr[:] = -20.0
            pred[key] = arr.astype(np.float32) if rid % 3 == 0 else arr
        cases.append(Res(str(rid), pred))

    module.NONFINITE[0] = 0
    got = module.fragment_rows(cases)
    want, want_bad = _ref(cases)
    assert module.NONFINITE[0] == want_bad
    for g, w in zip(got, want):
        assert g.dtype == w.dtype
    assert _rows_bit_map(got) == _rows_bit_map(want)


def test_im2deep_worker_streams_multiple_chunks_handles_empty_and_cleans_up_on_chunk_error(
    tmp_path,
):
    """Streaming IM2Deep worker runs bounded chunks releasing each `PSMList` before the next
    chunk, handles 0-row inputs, and removes `.tmp-*` cleanly when a later chunk fails."""
    import json
    import os
    import subprocess
    import sys

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from conftest import assert_engine_readable_parquet, read_columns

    def _make_stubs(root, ccs_expr):
        stubs = {
            "im2deep/__init__.py": (
                "import numpy as np\n"
                "__version__ = '2.0.2'\n"
                "SUMMARY, GAS, TEMP = 18509.8632163405, 28.013, 31.85 + 273.15\n"
                "CALLS = []\n"
                "SIDS = []\n"
                "LIVE = 0\n"
                "MAX_LIVE = 0\n"
                "def predict(psm_list, predict_kwargs=None):\n"
                "    assert predict_kwargs['num_threads'] >= 1\n"
                "    CALLS.append(len(psm_list))\n"
                "    SIDS.extend(p.spectrum_id for p in psm_list)\n"
                "    out = []\n"
                "    for psm in psm_list:\n"
                "        seq, z = psm.peptidoform.rsplit('/', 1)\n"
                f"        out.append({ccs_expr})\n"
                "    return np.asarray(out)\n"
                "def ccs2im(ccs, mz, charge):\n"
                "    m = mz * charge\n"
                "    reduced = m * GAS / (m + GAS)\n"
                "    return ccs / (SUMMARY * charge / np.sqrt(reduced * TEMP))\n"
            ),
            "psm_utils/__init__.py": (
                "import im2deep\n"
                "class PSM:\n"
                "    def __init__(self, peptidoform, spectrum_id):\n"
                "        self.peptidoform, self.spectrum_id = peptidoform, spectrum_id\n"
                "class PSMList(list):\n"
                "    def __init__(self, psm_list):\n"
                "        super().__init__(psm_list)\n"
                "        im2deep.LIVE += 1\n"
                "        im2deep.MAX_LIVE = max(im2deep.MAX_LIVE, im2deep.LIVE)\n"
                "    def __del__(self):\n"
                "        im2deep.LIVE -= 1\n"
            ),
            "torch/__init__.py": "def get_num_threads():\n    return 4\n",
        }
        for rel, body in stubs.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        return root

    def _run_chunked(stub_root, inp, out, chunk_size=2):
        runner = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
            "import im2deep_worker as m\n"
            f"m._CHUNK = {chunk_size}\n"
            "sys.argv = ['im2deep_worker.py', sys.argv[1], sys.argv[2], '2']\n"
            "m.main()\n"
            "print('STATS:' + json.dumps({"
            "'calls': m.im2deep.CALLS, "
            "'sids': m.im2deep.SIDS, "
            "'max_live': m.im2deep.MAX_LIVE, "
            "'live': m.im2deep.LIVE}))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(stub_root)
        return subprocess.run(
            [sys.executable, "-c", runner, str(inp), str(out)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )

    out_schema = pa.schema(
        [("id", pa.uint32()), ("ccs", pa.float32()), ("predicted_im", pa.float64())]
    )

    # (a) 5 rows across chunks [2, 2, 1].
    pforms = ["PEPTIDEK", "ACDEFGHK", "SAM[Oxidation]PLER", "KLMNPQR", "GGGGK"]
    charges = [2, 2, 3, 2, 2]
    mzs = [465.73, 450.20, 409.20, 420.50, 300.15]
    inp5 = tmp_path / "in5.parquet"
    out5 = tmp_path / "out5.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([0, 1, 2, 3, 4], pa.uint32()),
                "peptidoform": pa.array(pforms, pa.string()),
                "charge": pa.array(charges, pa.int32()),
                "precursor_mz": pa.array(mzs, pa.float64()),
            }
        ),
        str(inp5),
    )
    ok_stubs = _make_stubs(tmp_path / "ok_stubs", "300.0 + 10.0 * int(z) + len(seq)")
    proc = _run_chunked(ok_stubs, inp5, out5, chunk_size=2)
    assert proc.returncode == 0, proc.stderr
    stats_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("STATS:"))
    stats = json.loads(stats_line[len("STATS:"):])
    assert stats == {
        "calls": [2, 2, 1],
        "sids": ["0", "1", "2", "3", "4"],
        "max_live": 1,
        "live": 0,
    }
    assert "2/5 precursors predicted" in proc.stdout
    assert "4/5 precursors predicted" in proc.stdout
    assert "5/5 precursors predicted" in proc.stdout
    assert "5 precursors written" in proc.stdout
    assert_engine_readable_parquet(out5)
    assert pq.read_schema(str(out5)) == out_schema
    got = read_columns(out5)
    assert got["id"].tolist() == [0, 1, 2, 3, 4]
    want_ccs = np.array(
        [300.0 + 10.0 * z + len(pf) for pf, z in zip(pforms, charges)], dtype=np.float64
    )
    got_ccs = pq.read_table(str(out5)).column("ccs").combine_chunks().to_numpy()
    assert got_ccs.dtype == np.float32
    assert np.array_equal(got_ccs.view(np.uint32), want_ccs.astype(np.float32).view(np.uint32))
    mz_arr, z_arr = np.asarray(mzs, dtype=np.float64), np.asarray(charges, dtype=np.int64)
    m = mz_arr * z_arr
    factor = 18509.8632163405 * z_arr / np.sqrt(m * 28.013 / (m + 28.013) * (31.85 + 273.15))
    assert np.allclose(got["predicted_im"], want_ccs / factor, rtol=0, atol=1e-12)
    assert not list(tmp_path.glob(f"{out5.name}.tmp-*"))

    # (b) 0-row input writes valid 0-row OUT_SCHEMA parquet with no leftover tmp files.
    inp0 = tmp_path / "in0.parquet"
    out0 = tmp_path / "out0.parquet"
    in_schema = pa.schema(
        [
            ("id", pa.uint32()),
            ("peptidoform", pa.string()),
            ("charge", pa.int32()),
            ("precursor_mz", pa.float64()),
        ]
    )
    with pq.ParquetWriter(str(inp0), in_schema, compression="snappy"):
        pass
    proc0 = _run_chunked(ok_stubs, inp0, out0, chunk_size=2)
    assert proc0.returncode == 0, proc0.stderr
    assert "0 precursors written" in proc0.stdout
    got0 = pq.read_table(str(out0))
    assert got0.num_rows == 0
    assert got0.schema == out_schema
    assert not list(tmp_path.glob(f"{out0.name}.tmp-*"))

    # (c) Invalid prediction in chunk 2 (row 2 has z=3) aborts and cleans up tmp file.
    bad_stubs = _make_stubs(
        tmp_path / "bad_stubs",
        "-1.0 if int(z) == 3 else 300.0 + 10.0 * int(z) + len(seq)",
    )
    out_bad = tmp_path / "out_bad.parquet"
    proc_bad = _run_chunked(bad_stubs, inp5, out_bad, chunk_size=2)
    assert proc_bad.returncode != 0
    assert "not a finite positive 1/K0" in proc_bad.stderr
    assert not out_bad.exists()
    assert not list(tmp_path.glob(f"{out_bad.name}.tmp-*"))
