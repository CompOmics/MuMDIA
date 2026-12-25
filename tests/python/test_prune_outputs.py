"""`scripts/prune_outputs.py`: the retention tiers on a synthetic output directory.

Standard library only: the script reads JSON and walks the directory, so these tests need
neither pyarrow nor the engine. The one exception is thinning under ``evidence``, which
rewrites a parquet table; its test is skipped without pyarrow.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prune_outputs", ROOT / "scripts" / "prune_outputs.py")
prune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune)

RUN_FILES = [
    "cal.json",
    "scored.parquet",
    "peptide_quant.parquet",
    "peptide_quant.parquet.report.json",
    "protein_group_quant.parquet",
    "fragment_quant.parquet",
    "run_windows.parquet",
    "run_windows.parquet.report.json",
    "chromatograms.parquet",
    "features.parquet",
    "features.parquet.schema.json",
    "psms_extracted.parquet",
    "psms_extracted.parquet.peaks.parquet",
    "seed_psms.parquet",
    "seed_psms.parquet.masscal.json",
    "fragment_library_precursors_multihead.parquet",
    "fragment_library_precursors_multihead.parquet.summary.json",
    "rt_bootstrap/run_windows.parquet",
    "rt_bootstrap/cal.json",
    "spectra/spectra_ms2.parquet",
    "spectra/spectra_ms2.parquet.report.json",
    "spectra/isolation_windows.parquet",
]
SECOND_FILES = ["chromatograms.parquet", "features.parquet", "psms_extracted.parquet", "cal.json"]


def _write(p: Path, n: int = 10) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)


def make_experiment(tmp: Path, *, second_pass: bool, vendor: bool = False) -> Path:
    out = tmp / "out"
    runs = ["r0", "r1"]
    for r in runs:
        for f in RUN_FILES:
            _write(out / r / f)
        os.link(out / r / "features.parquet", out / r / "psms_competed.parquet")
        if second_pass:
            for f in SECOND_FILES:
                _write(out / "second_pass" / r / f, 3)
    if second_pass:
        _write(out / "second_pass" / "library" / "lib_precursors.parquet", 5)
        _write(out / "second_pass" / "library" / "empirical_library.json", 5)
    _write(out / "first_pass" / "scored_combined.parquet")
    _write(out / "first_pass" / "scored_combined.parquet.report.json")
    (out / "sidecar_work").mkdir()
    _write(out / "sidecar_work" / "handoff.npy")
    for f in ["scored_combined.parquet", "lfq_maxlfq.parquet", "peptides.tsv", "proteins.tsv"]:
        _write(out / f)
    _write(out / "my_notes.txt")
    inputs = {}
    cli = ["mumdia", "run", "--out-dir", "out"]
    for i, r in enumerate(runs):
        stem = f"in/run{i}"
        if vendor:
            _write(tmp / f"{stem}.raw")
            cli += ["--mzml", f"{stem}.raw"]
        else:
            cli += ["--mzml", f"{stem}.mzML"]
        _write(tmp / f"{stem}.mzML", 100)
        inputs[f"mzml[{i}]"] = {"path": f"{stem}.mzML", "content_hash": f"h{i}"}
    manifest = {
        "artifacts": {
            "scored_first_pass": {"path": "out/first_pass/scored_combined.parquet", "content_hash": "fp"},
        },
        "cli_args": cli,
        "inputs": inputs,
        "experiment": {
            "runs": runs,
            "second_pass": {"runs": ["out/second_pass/r0", "out/second_pass/r1"]} if second_pass else None,
        },
    }
    (out / "experiment_manifest.json").write_text(json.dumps(manifest))
    return out


def removed(p: dict) -> set:
    return {e["path"] for e in p["removed"]}


def test_refuses_without_manifest(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="did not finish"):
        prune.plan(tmp_path / "out", "results", with_mzml=False)


def test_all_removes_nothing(tmp_path):
    out = make_experiment(tmp_path, second_pass=True)
    assert prune.plan(out, "all", with_mzml=True)["removed"] == []


def test_second_pass_viewer_and_results(tmp_path):
    out = make_experiment(tmp_path, second_pass=True)
    v = prune.plan(out, "viewer", with_mzml=False)
    rv = removed(v)
    # First-pass evidence, the library copy, rt_bootstrap, first_pass/ and scratch go.
    for r in ("r0", "r1"):
        for f in ("run_windows.parquet", "chromatograms.parquet", "features.parquet",
                  "psms_competed.parquet", "psms_extracted.parquet",
                  "psms_extracted.parquet.peaks.parquet", "seed_psms.parquet",
                  "fragment_library_precursors_multihead.parquet",
                  "rt_bootstrap/run_windows.parquet"):
            assert f"{r}/{f}" in rv, f
        # Kept: spectra, results, every json sidecar.
        for f in ("spectra/spectra_ms2.parquet", "scored.parquet", "fragment_quant.parquet",
                  "cal.json", "seed_psms.parquet.masscal.json", "rt_bootstrap/cal.json",
                  "run_windows.parquet.report.json"):
            assert f"{r}/{f}" not in rv, f
        assert f"second_pass/{r}/chromatograms.parquet" not in rv
    assert "first_pass/scored_combined.parquet" in rv
    assert "first_pass/scored_combined.parquet.report.json" not in rv
    assert "sidecar_work/handoff.npy" in rv
    assert "my_notes.txt" not in rv and "my_notes.txt" in v["unclassified_kept"]
    hashes = {e["path"]: e["content_hash"] for e in v["removed"]}
    assert hashes["first_pass/scored_combined.parquet"] == "fp"

    res = prune.plan(out, "results", with_mzml=False)
    rr = removed(res)
    assert rv <= rr
    assert "r0/spectra/isolation_windows.parquet" in rr
    for r in ("r0", "r1"):
        assert f"{r}/spectra/spectra_ms2.parquet" in rr
        assert f"second_pass/{r}/chromatograms.parquet" in rr
        assert f"second_pass/{r}/cal.json" not in rr
    assert "second_pass/library/lib_precursors.parquet" not in rr
    # The MS2 peak tables `evidence` keeps thinned are in no tier total below `viewer`: their
    # size after thinning is not known, so they are reported beside the totals.
    tb = res["tier_bytes"]
    assert tb["results"] < tb["evidence"] < tb["viewer"] < tb["all"]
    assert res["evidence_spectra_ms2"] == {"tables": 2, "bytes_now": 20}
    assert tb["viewer"] - tb["evidence"] == 20
    assert res["thinned"] == [] and res["already_thinned"] == []


def test_only_evidence_needs_pyarrow(tmp_path, monkeypatch):
    def missing():
        raise SystemExit("needs pyarrow")

    monkeypatch.setattr(prune, "_pyarrow", missing)
    out = make_experiment(tmp_path, second_pass=True)
    for tier in ("all", "viewer", "results"):
        prune.plan(out, tier, with_mzml=False)
    with pytest.raises(SystemExit, match="needs pyarrow"):
        prune.plan(out, "evidence", with_mzml=False)


def test_evidence_thins_the_ms2_table_to_the_apex_scans(tmp_path):
    """`evidence` keeps every MS2 row and scalar, empties the peak lists of the scans that
    are no scored row's apex (retention times compared bit for bit), marks the table, removes
    the MS1 table, and removes the MS2 table of a run whose scored table has no `apex_rt`."""
    pa = pytest.importorskip("pyarrow", reason="thinning spectra_ms2.parquet needs pyarrow")
    import pyarrow.parquet as pq

    out = make_experiment(tmp_path, second_pass=True)
    lists = pa.large_list(pa.float32())
    rt = [1.0, 2.0, math.nextafter(2.0, 3.0), 4.0, 5.0]
    full = pa.table({
        "scan_index": pa.array([4, 3, 2, 1, 0], pa.uint32()),
        "id": ["a", "b", "c", "d", "e"],
        "rt_seconds": pa.array(rt, pa.float64()),
        "mz": pa.array([[1.0], [2.0, 2.5], [3.0], [], [5.0, 5.5, 5.75]], lists),
        "intensity": pa.array([[10.0], [20.0, 25.0], [30.0], [], [50.0, 55.0, 57.5]], lists),
        "q1_step": pa.array([0, 1, 2, 0, 1], pa.uint32()),
    })
    for r in ("r0", "r1"):
        pq.write_table(full, out / r / "spectra" / "spectra_ms2.parquet", row_group_size=2)
        _write(out / r / "spectra" / "spectra_ms1.parquet")
    ms2 = out / "r0" / "spectra" / "spectra_ms2.parquet"
    report = ms2.with_name(ms2.name + ".report.json")
    report.write_text(json.dumps({"content_hash": "full", "stats": {}}))
    # r0: two rows at one apex (one past the q cut), one at another on the cut, one at no
    # scan, one null, and one past the cut at a scan of its own, which keeps no peaks.
    # r1: no apex_rt.
    pq.write_table(pa.table({
        "apex_rt": pa.array([2.0, 2.0, 5.0, 9.0, None, 1.0], pa.float64()),
        "run_psm_q": pa.array([0.01, 0.5, prune.THIN_Q_MAX, 0.01, 0.01, 0.06], pa.float64()),
    }), out / "r0" / "scored.parquet")
    pq.write_table(pa.table({"score": [1.0]}), out / "r1" / "scored.parquet")
    manifest = json.loads((out / "experiment_manifest.json").read_text())
    manifest["artifacts"]["ms2"] = {"path": "out/r0/spectra/spectra_ms2.parquet",
                                    "content_hash": "full"}
    (out / "experiment_manifest.json").write_text(json.dumps(manifest))

    viewer = removed(prune.plan(out, "viewer", with_mzml=False))
    p = prune.plan(out, "evidence", with_mzml=False)
    assert [(e["path"], e["scored"], e["content_hash"]) for e in p["thinned"]] == [
        ("r0/spectra/spectra_ms2.parquet", "r0/scored.parquet", "full")]
    assert removed(p) - viewer == {"r0/spectra/spectra_ms1.parquet",
                                   "r1/spectra/spectra_ms1.parquet",
                                   "r1/spectra/spectra_ms2.parquet"}
    before = ms2.stat().st_size
    assert pq.read_table(ms2).equals(full), "a plan changes nothing"

    prune.apply(out, p)
    got = pq.read_table(ms2)
    assert got.schema.equals(full.schema), got.schema
    for name in ("scan_index", "id", "rt_seconds", "q1_step"):
        assert got[name].equals(full[name]), name
    assert got["mz"].to_pylist() == [[], [2.0, 2.5], [], [], [5.0, 5.5, 5.75]]
    assert got["intensity"].to_pylist() == [[], [20.0, 25.0], [], [], [50.0, 55.0, 57.5]]
    meta = pq.read_metadata(ms2)
    assert meta.metadata[b"mumdia.thinned"] == b"apex_scans"
    assert meta.num_row_groups == 3
    assert not (out / "r0" / "spectra" / "spectra_ms1.parquet").exists()
    assert not (out / "r1" / "spectra" / "spectra_ms2.parquet").exists()
    assert (out / "r0" / "spectra" / "isolation_windows.parquet").exists()
    assert not list(ms2.parent.glob("*.tmp-*"))
    rep = json.loads(report.read_text())
    assert rep["content_hash"] == "full"
    assert rep["stats"] == {"thinned": "apex_scans", "thinned_scans": 5, "thinned_scans_kept": 2,
                            "thinned_peaks_before": 7, "thinned_peaks_after": 5}
    rec = json.loads((out / "pruned.json").read_text())["prunes"][0]
    after = ms2.stat().st_size
    assert rec["thinned"] == [{"path": "r0/spectra/spectra_ms2.parquet", "bytes_before": before,
                               "bytes_after": after, "scans": 5, "scans_kept": 2,
                               "content_hash": "full"}]
    assert rec["bytes_freed"] == p["bytes_freed"] + max(before - after, 0)
    assert "r0/spectra/spectra_ms2.parquet" not in {e["path"] for e in rec["removed"]}

    # A table that carries the marker is left alone.
    p2 = prune.plan(out, "evidence", with_mzml=False)
    assert p2["thinned"] == [] and p2["removed"] == []
    assert p2["already_thinned"] == ["r0/spectra/spectra_ms2.parquet"]
    prune.apply(out, p2)
    assert pq.read_table(ms2).equals(got) and ms2.stat().st_size == after


def test_without_second_pass_viewer_keeps_first_pass_evidence(tmp_path):
    out = make_experiment(tmp_path, second_pass=False)
    rv = removed(prune.plan(out, "viewer", with_mzml=False))
    for f in ("run_windows.parquet", "chromatograms.parquet", "features.parquet",
              "psms_competed.parquet", "psms_extracted.parquet", "seed_psms.parquet"):
        assert f"r0/{f}" not in rv, f
    assert "r0/fragment_library_precursors_multihead.parquet" in rv
    rr = removed(prune.plan(out, "results", with_mzml=False))
    assert "r0/chromatograms.parquet" in rr and "r0/scored.parquet" not in rr


def test_an_input_in_the_directory_is_never_removed(tmp_path):
    """A library the run was given as input and that lies in its output directory is the
    user's file, also under the name of a FASTA-built library a second pass supersedes."""
    out = make_experiment(tmp_path, second_pass=True)
    for name in ("fragment_library_precursors.parquet", "fragment_library_fragments.parquet"):
        _write(out / name)
    assert "fragment_library_precursors.parquet" in removed(prune.plan(out, "viewer", with_mzml=False))
    mpath = out / "experiment_manifest.json"
    m = json.loads(mpath.read_text())
    m["inputs"]["lib_precursors"] = {"path": "out/fragment_library_precursors.parquet", "content_hash": "lp"}
    mpath.write_text(json.dumps(m))
    for tier in ("viewer", "results"):  # `evidence` removes what `viewer` does, and thins
        gone = removed(prune.plan(out, tier, with_mzml=False))
        assert "fragment_library_precursors.parquet" not in gone, tier
        assert "fragment_library_fragments.parquet" in gone, tier


def test_hard_links_count_once(tmp_path):
    out = make_experiment(tmp_path, second_pass=True)
    p = prune.plan(out, "viewer", with_mzml=False)
    by_path = {e["path"]: e["bytes"] for e in p["removed"]}
    # features.parquet and psms_competed.parquet are one inode: removed twice, freed once.
    assert p["bytes_removed"] - p["bytes_freed"] == 2 * by_path["r0/features.parquet"]


def test_apply_writes_record_and_keeps_kept(tmp_path):
    out = make_experiment(tmp_path, second_pass=True)
    p = prune.plan(out, "results", with_mzml=False)
    prune.apply(out, p)
    assert not (out / "r0" / "chromatograms.parquet").exists()
    assert not (out / "r0" / "spectra" / "spectra_ms2.parquet").exists()
    assert (out / "r0" / "spectra" / "spectra_ms2.parquet.report.json").exists()
    assert not (out / "first_pass" / "scored_combined.parquet").exists()
    assert (out / "r0" / "scored.parquet").exists()
    assert (out / "my_notes.txt").exists()
    rec = json.loads((out / "pruned.json").read_text())
    assert rec["prunes"][0]["tier"] == "results"
    assert len(rec["prunes"][0]["manifest"]["sha256"]) == 64
    # A second prune appends, and has nothing left to remove.
    p2 = prune.plan(out, "results", with_mzml=False)
    assert p2["removed"] == []
    prune.apply(out, p2)
    assert len(json.loads((out / "pruned.json").read_text())["prunes"]) == 2


def test_a_failed_removal_still_records_what_was_removed(tmp_path, monkeypatch):
    """A file that cannot be removed (held open on Windows) stops the prune; the files removed
    before it are recorded, so none disappears without provenance."""
    out = make_experiment(tmp_path, second_pass=True)
    p = prune.plan(out, "results", with_mzml=False)
    stuck = out / p["removed"][1]["path"]
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == stuck:
            raise PermissionError(f"{self} is open in another program")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(PermissionError):
        prune.apply(out, p)
    rec = json.loads((out / "pruned.json").read_text())["prunes"][0]
    assert [e["path"] for e in rec["removed"]] == [p["removed"][0]["path"]]
    assert stuck.exists() and not (out / p["removed"][0]["path"]).exists()


def test_the_file_lists_are_the_engines():
    """The engine's `output.retain` (`retain.rs`) and this script must classify a file alike:
    every list here is the engine's const of the same name."""
    src = (ROOT / "rust" / "mumdia" / "crates" / "mumdia" / "src" / "retain.rs").read_text(
        encoding="utf-8")
    lists = {name: set(re.findall(r'"([^"]+)"', re.sub(r"//[^\n]*", "", body)))
             for name, body in re.findall(r"const (\w+): &\[&str\] = &\[(.*?)\];", src, re.S)}
    assert len(lists) == 7, sorted(lists)
    for name, files in lists.items():
        assert getattr(prune, name) == files, name


def test_converted_mzml_only_beside_vendor_inputs(tmp_path):
    user = make_experiment(tmp_path / "a", second_pass=True, vendor=False)
    assert prune.plan(user, "results", with_mzml=True)["converted_mzml"] == []
    conv = make_experiment(tmp_path / "b", second_pass=True, vendor=True)
    p = prune.plan(conv, "results", with_mzml=True)
    assert sorted(Path(e["path"]).name for e in p["converted_mzml"]) == ["run0.mzML", "run1.mzML"]
    assert prune.plan(conv, "results", with_mzml=False)["converted_mzml"] == []
    prune.apply(conv, p)
    assert not (tmp_path / "b" / "in" / "run0.mzML").exists()
    assert (tmp_path / "b" / "in" / "run0.raw").exists()


def test_single_run(tmp_path):
    out = tmp_path / "single"
    for f in ("psms_scored.parquet", "chromatograms.parquet", "features.parquet",
              "spectra/spectra_ms2.parquet", "peptide_quant.parquet",
              "fragment_library_precursors.parquet", "peptides.parquet"):
        _write(out / f)
    (out / "manifest.json").write_text(json.dumps({"artifacts": {}, "cli_args": []}))
    rv = removed(prune.plan(out, "viewer", with_mzml=False))
    assert rv == {"peptides.parquet"}
    rr = removed(prune.plan(out, "results", with_mzml=False))
    assert rr == {"peptides.parquet", "chromatograms.parquet", "features.parquet",
                  "spectra/spectra_ms2.parquet", "fragment_library_precursors.parquet"}


def _make_multi_run_evidence(tmp: Path, n_runs: int = 6, *, vendor: bool = False):
    pa = pytest.importorskip("pyarrow", reason="thinning spectra_ms2.parquet needs pyarrow")
    import pyarrow.parquet as pq

    out = tmp / "out"
    runs = [f"r{i}" for i in range(n_runs)]
    lists = pa.large_list(pa.float32())
    expected_mz = {}
    inputs = {}
    cli = ["mumdia", "run", "--out-dir", "out"]
    artifacts = {}
    for i, r in enumerate(runs):
        for f in RUN_FILES:
            _write(out / r / f)
        os.link(out / r / "features.parquet", out / r / "psms_competed.parquet")
        _write(out / "second_pass" / r / "chromatograms.parquet", 3)
        rts = [1.0 + i * 0.1, 2.0 + i * 0.1, 3.0 + i * 0.1, 4.0 + i * 0.1]
        tbl = pa.table({
            "scan_index": pa.array([0, 1, 2, 3], pa.uint32()),
            "rt_seconds": pa.array(rts, pa.float64()),
            "mz": pa.array([[10.0], [20.0, 21.0], [30.0], [40.0]], lists),
            "intensity": pa.array([[1.0], [2.0, 3.0], [4.0], [5.0]], lists),
        })
        ms2 = out / r / "spectra" / "spectra_ms2.parquet"
        pq.write_table(tbl, ms2, row_group_size=(i % 3) + 1)
        _write(out / r / "spectra" / "spectra_ms1.parquet", 12)
        (ms2.with_name(ms2.name + ".report.json")).write_text(
            json.dumps({"content_hash": f"h_ms2_{i}", "stats": {}})
        )
        keep_rt = rts[1] if i % 2 == 0 else rts[2]
        pq.write_table(pa.table({
            "apex_rt": pa.array([keep_rt], pa.float64()),
            "run_psm_q": pa.array([0.01], pa.float64()),
        }), out / r / "scored.parquet")
        expected_mz[r] = [[], [20.0, 21.0], [], []] if i % 2 == 0 else [[], [], [30.0], []]
        artifacts[f"ms2_{r}"] = {"path": f"out/{r}/spectra/spectra_ms2.parquet", "content_hash": f"h_ms2_{i}"}
        stem = f"in/run{i}"
        if vendor:
            _write(tmp / f"{stem}.raw")
            cli += ["--mzml", f"{stem}.raw"]
        else:
            cli += ["--mzml", f"{stem}.mzML"]
        _write(tmp / f"{stem}.mzML", 100)
        inputs[f"mzml[{i}]"] = {"path": f"{stem}.mzML", "content_hash": f"hmz{i}"}

    manifest = {
        "artifacts": artifacts,
        "cli_args": cli,
        "inputs": inputs,
        "experiment": {
            "runs": runs,
            "second_pass": {"runs": [f"out/second_pass/{r}" for r in runs]},
        },
    }
    (out / "experiment_manifest.json").write_text(json.dumps(manifest))
    return out, runs, expected_mz


def test_evidence_parallel_thinning_deterministic_order_and_unique_tmp(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow", reason="thinning spectra_ms2.parquet needs pyarrow")
    import threading
    import time
    import pyarrow.parquet as pq

    out, runs, expected_mz = _make_multi_run_evidence(tmp_path / "api", n_runs=6)
    p = prune.plan(out, "evidence", with_mzml=False)
    assert len(p["thinned"]) == 6

    real_thin = prune.thin_ms2
    lock = threading.Lock()
    seen_idx = []
    active = 0
    max_active = 0

    def spy_thin(table, scored, *, tmp_idx=0):
        nonlocal active, max_active
        with lock:
            seen_idx.append(tmp_idx)
            active += 1
            if active > max_active:
                max_active = active
        try:
            time.sleep(0.05)
            return real_thin(table, scored, tmp_idx=tmp_idx)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(prune, "thin_ms2", spy_thin)
    prune.apply(out, p, jobs=3)
    assert sorted(seen_idx) == list(range(6))
    assert max_active >= 2

    for r in runs:
        ms2 = out / r / "spectra" / "spectra_ms2.parquet"
        got = pq.read_table(ms2)
        assert got["mz"].to_pylist() == expected_mz[r]
        assert pq.read_metadata(ms2).metadata[b"mumdia.thinned"] == b"apex_scans"
        assert not list(ms2.parent.glob("*.tmp-*"))
        rep = json.loads(ms2.with_name(ms2.name + ".report.json").read_text())
        assert rep["stats"]["thinned"] == "apex_scans"
        assert rep["stats"]["thinned_scans"] == 4
        assert rep["stats"]["thinned_scans_kept"] == 1

    rec = json.loads((out / "pruned.json").read_text())["prunes"][0]
    assert [e["path"] for e in rec["thinned"]] == [e["path"] for e in p["thinned"]]

    # CLI --jobs 3 end-to-end check.
    monkeypatch.setattr(prune, "thin_ms2", real_thin)
    out2, runs2, expected_mz2 = _make_multi_run_evidence(tmp_path / "cli", n_runs=6)
    rc = prune.main([str(out2), "--tier", "evidence", "--apply", "--jobs", "3"])
    assert rc == 0
    rec2 = json.loads((out2 / "pruned.json").read_text())["prunes"][0]
    assert [e["path"] for e in rec2["thinned"]] == [f"{r}/spectra/spectra_ms2.parquet" for r in runs2]
    for r in runs2:
        assert pq.read_table(out2 / r / "spectra" / "spectra_ms2.parquet")["mz"].to_pylist() == expected_mz2[r]


def test_evidence_parallel_failure_preserves_fail_before_delete_and_records_completed(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow", reason="thinning spectra_ms2.parquet needs pyarrow")
    import threading

    out, runs, _ = _make_multi_run_evidence(tmp_path, n_runs=4, vendor=True)
    p = prune.plan(out, "evidence", with_mzml=True)
    assert len(p["thinned"]) == 4
    assert len(p["removed"]) > 0
    assert len(p["converted_mzml"]) == 4

    real_thin = prune.thin_ms2
    lock = threading.Lock()
    done_ok = 0
    go_fail = threading.Event()

    def flaky_thin(table, scored, *, tmp_idx=0):
        nonlocal done_ok
        if tmp_idx == 1:
            go_fail.wait(timeout=10.0)
            raise OSError("simulated failure")
        res = real_thin(table, scored, tmp_idx=tmp_idx)
        with lock:
            done_ok += 1
            if done_ok >= 3:
                go_fail.set()
        return res

    monkeypatch.setattr(prune, "thin_ms2", flaky_thin)
    with pytest.raises(OSError, match="simulated failure"):
        prune.apply(out, p, jobs=4)

    # Fail-before-delete: nothing in removed or converted_mzml was deleted.
    for e in p["removed"]:
        assert (out / e["path"]).exists(), e["path"]
    for e in p["converted_mzml"]:
        assert Path(e["path"]).exists(), e["path"]

    rec = json.loads((out / "pruned.json").read_text())["prunes"][0]
    expected_ok = [p["thinned"][i]["path"] for i in (0, 2, 3)]
    assert [e["path"] for e in rec["thinned"]] == expected_ok
    assert rec["removed"] == []
    assert rec["converted_mzml"] == []
    for r in runs:
        assert not list((out / r / "spectra").glob("*.tmp-*"))


def test_jobs_validation_and_no_pyarrow_on_other_tiers(tmp_path, monkeypatch):
    out = make_experiment(tmp_path / "val", second_pass=True)
    with pytest.raises(SystemExit, match="--jobs must be >= 1"):
        prune.main([str(out), "--tier", "evidence", "--jobs", "0"])
    with pytest.raises(ValueError, match="jobs must be >= 1"):
        prune.apply(out, prune.plan(out, "all", with_mzml=False), jobs=0)

    def missing():
        raise SystemExit("needs pyarrow")

    monkeypatch.setattr(prune, "_pyarrow", missing)
    for tier in ("all", "viewer", "results"):
        prune.plan(out, tier, with_mzml=False)
    with pytest.raises(SystemExit, match="needs pyarrow"):
        prune.main([str(out), "--tier", "evidence", "--jobs", "4"])

    # Undo monkeypatch and verify report temp cleanup when report os.replace fails.
    monkeypatch.undo()
    pytest.importorskip("pyarrow", reason="thinning spectra_ms2.parquet needs pyarrow")
    out2, _, _ = _make_multi_run_evidence(tmp_path / "repfail", n_runs=1)
    ms2 = out2 / "r0" / "spectra" / "spectra_ms2.parquet"
    scored = out2 / "r0" / "scored.parquet"
    real_replace = os.replace

    def bad_replace(src, dst):
        if str(dst).endswith(".report.json"):
            raise OSError("report locked")
        return real_replace(src, dst)

    monkeypatch.setattr(prune.os, "replace", bad_replace)
    with pytest.raises(OSError, match="report locked"):
        prune.thin_ms2(ms2, scored, tmp_idx=7)
    assert not list(ms2.parent.glob("*.tmp-*"))
