"""Contract tests for the sidecar fixes of the 0.16.0 sidecar pass.

Each test pins one behaviour that was wrong or silent before: a partial output under the
name the engine reads, a NaN intensity that `np.clip` passed through, a mass delta at a
terminus, an empty library in the sharded merge, a non-finite feature scored as 0, a
modification dropped at import without a word, and a negative mass refused by the decoy
predictor. Nothing here needs torch, DeepLC, MS2PIP or AlphaPeptDeep.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import SCRIPTS, importorskip_any, run_worker, run_worker_ok


def _load(script):
    """Import a worker module from `scripts/`, with its shared modules importable."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("fixes_" + script[:-3], SCRIPTS / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_atomic_output_publishes_on_success_and_leaves_nothing_on_failure(tmp_path):
    lib_io = _load("_lib_io.py")
    out = tmp_path / "scores.parquet"
    with lib_io.atomic_output(out) as tmp:
        assert not out.exists() and ".tmp-" in tmp
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("whole")
    assert out.read_text("utf-8") == "whole"
    with pytest.raises(RuntimeError):
        with lib_io.atomic_output(out) as tmp:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("partial")
            raise RuntimeError("the worker failed mid-write")
    # The earlier file is untouched and the partial one is gone.
    assert out.read_text("utf-8") == "whole"
    assert [p.name for p in tmp_path.iterdir()] == ["scores.parquet"]


def test_ms2pip_worker_writes_a_non_finite_prediction_as_absent():
    """`np.clip` passes a NaN through, and 2**x overflows float32 above 128: neither may
    reach the fragment table as an intensity."""
    module = _load("ms2pip_worker.py")

    class _Psm:
        spectrum_id = "7"

    class _Result:
        psm = _Psm()
        predicted_intensity = {
            "b": np.array([-1.0, np.nan, 2000.0], dtype=np.float32),
            "y": np.array([-2.0, np.inf, -np.inf], dtype=np.float32),
        }

    module.NONFINITE[0] = 0
    ids, _ions, ords, _chgs, ints = module.fragment_rows([_Result()])
    assert ids.tolist() == [7] * 6 and ords.tolist() == [1, 2, 3, 1, 2, 3]
    assert np.isfinite(ints).all() and ints.dtype == np.float32
    want = np.float32(np.clip(2.0 ** np.array([-1.0, -2.0]) - 0.001, 0.0, None))
    assert ints[0] == want[0] and ints[3] == want[1]
    # NaN, the float32 overflow and +inf are absent; 2**-inf - 0.001 clips to 0 by itself.
    assert ints[[1, 2, 4, 5]].tolist() == [0.0] * 4
    assert module.NONFINITE[0] == 3


def test_peptdeep_worker_refuses_a_mass_delta_at_either_terminus():
    """A residue's mass delta was refused; a terminal one was sent on as a modification
    name, and the vocabulary check then stopped the whole prediction."""
    module = _load("peptdeep_worker.py")
    for bad in ["[+42.010565]-PEPTIDEK", "[42.010565]-PEPTIDEK", "PEPTIDEK-[-0.984016]"]:
        assert module.parse_peptidoform(bad) is None, bad
    assert module.parse_peptidoform("[Acetyl]-PEPK") == ("PEPK", "Acetyl@Any_N-term", "0")
    assert module.parse_peptidoform("PEPK-[Amidated]") == ("PEPK", "Amidated@Any_C-term", "-1")


def test_the_sharded_merge_writes_an_empty_library(tmp_path, monkeypatch):
    """A library without a row group left the writer unopened and `merge` closed None."""
    pytest.importorskip("pandas")
    if int(pa.__version__.split(".")[0]) < 13:
        pytest.skip("merge reads its shards with ChunkedArray.to_numpy(zero_copy_only=)")
    monkeypatch.setattr(sys, "argv", ["mh_shard_predict.py", "merge"])
    module = _load("mh_shard_predict.py")
    schema = pa.schema([("candidate_id", pa.uint32()), ("peptidoform", pa.string()),
                        ("predicted_irt", pa.float64())])
    lib, out, preds = (tmp_path / n for n in ("lib.parquet", "out.parquet", "p.parquet"))
    with pq.ParquetWriter(str(lib), schema):
        pass
    assert pq.ParquetFile(str(lib)).num_row_groups == 0
    pq.write_table(pa.table({"seq": pa.array(["PEPTIDEK"], pa.large_string()),
                             "irt": pa.array([1.5], pa.float32())}), str(preds))
    module.merge(str(lib), str(out), [str(preds)])
    got = pq.read_table(str(out))
    assert got.num_rows == 0 and got.schema.field("predicted_irt").type == pa.float32()


def test_the_sharded_recipe_imports_deeplc_before_numpy_where_it_runs_it():
    """`fit` and `predict` run DeepLC, which must be imported before numpy and pyarrow on
    Windows; the module imported both first and DeepLC inside the subcommand."""
    lines = (SCRIPTS / "mh_shard_predict.py").read_text("utf-8").splitlines()
    first = {name: next(i for i, ln in enumerate(lines) if ln.strip().startswith(name))
             for name in ("import deeplc", "import numpy", "import pyarrow")}
    assert first["import deeplc"] < min(first["import numpy"], first["import pyarrow"]), first


def test_entrapment_worker_refuses_a_non_finite_feature(tmp_path):
    """A NaN or infinite feature was scored as 0. The engine never writes one, so it is a
    corrupt table and must stop the worker, with nothing under the output's name."""
    importorskip_any("sklearn")
    rng = np.random.default_rng(0)
    n = 60
    feat = rng.normal(0.0, 1.0, n)
    feat[5] = np.nan
    pq.write_table(pa.table({
        "row_id": pa.array(np.arange(n, dtype=np.uint32)),
        "candidate_id": pa.array(np.arange(n, dtype=np.uint32)),
        "base_peptide_id": pa.array(np.arange(n, dtype=np.uint32) % 12),
        "is_entrapment": pa.array((np.arange(n) % 3 == 0).astype(np.int32)),
        "is_decoy": pa.array((np.arange(n) % 3 == 1).astype(np.int32)),
        "feat_0": pa.array(feat),
    }), str(tmp_path / "in.parquet"))
    out = tmp_path / "out.parquet"
    rc, _, err = run_worker("entrapment_worker.py", tmp_path / "in.parquet", out, 3)
    assert rc != 0 and "non-finite feature" in err and "feat_0" in err, err
    assert not list(tmp_path.glob("out.parquet*"))


def test_the_decoy_predictor_accepts_a_negative_declared_mass():
    """A loss (pyro-Glu, dehydration, amidation) has a negative mass; only 0 and text are
    not a declaration."""
    pytest.importorskip("pandas")
    module = _load("predict_decoys.py")
    assert module.diann_mods([], extra=["UniMod:28,-17.026549"]) == ["UniMod:28,-17.026549"]
    for bad in ["UniMod:28,0", "UniMod:28,abc", "Gln->pyro-Glu,-17.026549"]:
        with pytest.raises(SystemExit):
            module.diann_mods([], extra=[bad])


def test_the_reverse_decoy_builder_strips_only_a_leading_decoy_marker():
    pytest.importorskip("pandas")
    module = _load("make_reverse_decoys.py")
    assert module.split_nterm("DECOY_[Acetyl]-PEPK") == ("Acetyl", "PEPK")
    assert module.split_nterm("PEPDECOY_K") == ("", "PEPDECOY_K")


def test_the_importer_names_the_modifications_it_drops(tmp_path):
    """Every catalogue accession (including UniMod:21 Phospho) is kept by default; any
    accession outside the kept set — uncatalogued by default, or excluded via
    `--keep-unimod` — is dropped with a loud warning naming each accession and count."""
    pytest.importorskip("pandas")
    rows = []
    for seq, mod, z in [("PEPTIDEK", "PEPTIDEK", 2), ("PEPSIDEK", "PEPS(UniMod:21)IDEK", 2),
                        ("PEPSIDEK", "PEPS(UniMod:21)IDEK", 3),
                        ("MEPTIDEK", "M(UniMod:35)EPTIDEK", 2),
                        ("WEIRDPEK", "W(UniMod:999)EIRDPEK", 2)]:
        for k in (1, 2, 3):
            rows.append({
                "Modified.Sequence": mod, "Stripped.Sequence": seq, "Precursor.Charge": z,
                "Precursor.Mz": 400.0 + 10 * len(rows), "RT": 10.0, "Protein.Ids": "P1",
                "Product.Mz": 200.0 + 50 * k, "Relative.Intensity": 1.0 / k,
                "Fragment.Type": "y", "Fragment.Charge": 1, "Fragment.Series.Number": k,
                "Fragment.Loss.Type": "noloss", "Decoy": 0,
            })
    lib = tmp_path / "lib.parquet"
    pq.write_table(pa.Table.from_pylist(rows), str(lib))
    p_def = tmp_path / "p_def.parquet"
    out, _ = run_worker_ok("import_diann_lib.py", lib, p_def, tmp_path / "f_def.parquet")
    kept = set(pq.read_table(p_def, columns=["peptidoform"])["peptidoform"].to_pylist())
    assert "PEPS[Phospho]IDEK" in kept
    assert "UniMod:21" not in out
    assert "UniMod:999 ? x1" in out and "scripts/_unimod.py" in out, out
    out, _ = run_worker_ok("import_diann_lib.py", lib, tmp_path / "p.parquet",
                           tmp_path / "f.parquet", "--keep-unimod", "4,35")
    assert "UniMod:21 Phospho x2" in out and "--keep-unimod 4,35,21" in out, out
    assert "UniMod:999 ? x1" in out, out
    out, _ = run_worker_ok("import_diann_lib.py", lib, tmp_path / "p2.parquet",
                           tmp_path / "f2.parquet", "--keep-unimod", "4,35,21")
    assert "UniMod:21" not in out and "UniMod:999 ? x1" in out, out
