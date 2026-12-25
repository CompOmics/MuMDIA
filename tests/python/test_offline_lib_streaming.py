"""Comprehensive streaming, equivalence, and edge-case tests for the 5 offline library scripts.

Covers Tier-1 Wave-1A unit T1A-12 (PS-29, PS-31, PS-32, PS-33, PS-41, PS-42, PS-43):
- scripts/make_reverse_decoys.py
- scripts/predict_decoys.py
- scripts/import_diann_lib.py
- scripts/remap_library.py
- scripts/merge_libraries.py
"""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import (
    PROTON,
    RESIDUE_MASS,
    SCRIPTS,
    WATER,
    assert_library_load_invariants,
    assert_string_columns_utf8,
    fragment_mz,
    parse_proforma,
    precursor_mz,
    read_columns,
    run_worker_ok,
)
from test_decoy_builders import _with_annotation_columns, _write_target_library
from test_import_diann_lib import ANNOTATED, _with_annotation_columns as _diann_with_ann
from test_import_diann_lib import diann_lib  # noqa: F401
from test_merge_libraries import (
    _fragments_by_key,
    _mixed_charge_fake_prediction,
    _write_empirical_lib,
    _write_predicted_with_decoys,
)


def _load_mod(filename: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    name = "t1a12_" + filename[:-3]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. make_reverse_decoys.py (PS-29)
# ---------------------------------------------------------------------------


def test_make_reverse_decoys_equal_mz_ties_and_unsorted_cids(tmp_path):
    """Equal precursor_mz ties, out-of-order candidate_ids, repeated peptidoforms at z=2 & z=3,
    N-term [Acetyl]-, palindrome + I/L collision, invalid/unknown-mod peptides weighted by
    multiplicity, and 3-row-group fragment input."""
    mrd = _load_mod("make_reverse_decoys.py")

    # PEPTIDEK/2 (cid=10) and PDETIPEK/2 (cid=3) are exact composition isomers -> identical m/z!
    # Also include two charges of an unknown-mod peptide (cid=12, cid=1) -> warning must say x2!
    entries = [
        # (cid, pf, z, mz_override, prot)
        (10, "PEPTIDEK", 2, 464.750000, "P_ISO1"),
        (3, "PDETIPEK", 2, 464.750000, "P_ISO2"),
        (7, "PEPTIDEK", 3, precursor_mz(parse_proforma("PEPTIDEK"), 3), "P_ISO1"),
        (5, "[Acetyl]-SAMPLEDK", 2, precursor_mz(parse_proforma("[Acetyl]-SAMPLEDK"), 2), "P_NT"),
        (2, "AKAK", 2, precursor_mz(parse_proforma("AKAK"), 2), "P_PAL"),
        (8, "IEVNVELR", 2, precursor_mz(parse_proforma("IEVNVELR"), 2), "P_IL"),
        (12, "WE[NoSuchMod]K", 2, 500.0, "P_BAD"),
        (1, "WE[NoSuchMod]K", 3, 333.6, "P_BAD"),
    ]
    n = len(entries)
    prec_tbl = pa.table({
        "candidate_id": pa.array([e[0] for e in entries], pa.uint32()),
        "peptidoform_id": pa.array([e[0] for e in entries], pa.uint32()),
        "base_peptide_id": pa.array(list(range(n)), pa.uint32()),
        "peptidoform": pa.array([e[1] for e in entries], pa.string()),
        "charge": pa.array([e[2] for e in entries], pa.int32()),
        "precursor_mz": pa.array([e[3] for e in entries], pa.float64()),
        "predicted_irt": pa.array([float(10 + i) for i in range(n)], pa.float32()),
        "label": pa.array(["target"] * n, pa.string()),
        "protein": pa.array([e[4] for e in entries], pa.string()),
        "n_fragments": pa.array([4] * n, pa.int32()),
    })
    inp = tmp_path / "in_prec.parquet"
    pq.write_table(prec_tbl, str(inp))

    fcols = {k: [] for k in ("candidate_id", "mz", "predicted_intensity", "name",
                             "ion_type", "ordinal", "frag_charge", "cardinality")}
    for cid, pf, _, _, _ in entries:
        toks = parse_proforma(pf) if "NoSuchMod" not in pf else [("W", ""), ("E", ""), ("K", "")]
        nt = "Acetyl" if pf.startswith("[Acetyl]-") else ""
        if "NoSuchMod" in pf:
            frags = [("y", 1, 1), ("b", 1, 1), ("y", 2, 1), ("b", 2, 1)]
            mzs = [147.1128, 187.0866, 276.1554, 316.1292]
        else:
            frags = [("b", 2, 1), ("b", 3, 1), ("y", 2, 1), ("y", 3, 2)]
            mzs = [mrd.frag_mz(toks, ion, k, z, nt) for ion, k, z in frags]
        for (ion, k, z), fmz in zip(frags, mzs):
            fcols["candidate_id"].append(cid)
            fcols["mz"].append(fmz)
            fcols["predicted_intensity"].append(0.5)
            fcols["name"].append(f"{ion}{k}^{z}" if z > 1 else f"{ion}{k}")
            fcols["ion_type"].append(ion)
            fcols["ordinal"].append(k)
            fcols["frag_charge"].append(z)
            fcols["cardinality"].append(1)

    frag_tbl = pa.table({
        "candidate_id": pa.array(fcols["candidate_id"], pa.uint32()),
        "mz": pa.array(fcols["mz"], pa.float64()),
        "predicted_intensity": pa.array(fcols["predicted_intensity"], pa.float32()),
        "name": pa.array(fcols["name"], pa.string()),
        "ion_type": pa.array(fcols["ion_type"], pa.string()),
        "ordinal": pa.array(fcols["ordinal"], pa.int32()),
        "frag_charge": pa.array(fcols["frag_charge"], pa.int32()),
        "cardinality": pa.array(fcols["cardinality"], pa.int32()),
    })
    inf = tmp_path / "in_frag.parquet"
    pq.write_table(frag_tbl, str(inf), row_group_size=11)
    assert pq.ParquetFile(str(inf)).num_row_groups == 3

    outp, outf = tmp_path / "out_prec.parquet", tmp_path / "out_frag.parquet"
    stdout, _ = run_worker_ok("make_reverse_decoys.py", inp, inf, outp, outf)
    assert_library_load_invariants(outp, outf, require_both_labels=True, check_string_type=True)
    assert "'NoSuchMod' x2" in stdout, stdout
    assert "skipped-nonstd=2" in stdout, stdout

    # Exact stable-mergesort tie-breaking: at precursor_mz == 464.75, both targets precede both decoys.
    p = read_columns(outp)
    tie_rows = [
        (p["label"][i], p["peptidoform"][i])
        for i in range(len(p["candidate_id"]))
        if abs(float(p["precursor_mz"][i]) - 464.75) < 1e-12
    ]
    assert [lab for lab, _ in tie_rows] == ["target", "target", "decoy", "decoy"]
    assert [pf for _, pf in tie_rows[:2]] == ["PEPTIDEK", "PDETIPEK"]

    # Exact decoy fragment m/z vs scalar frag_mz to atol=1e-12 (b/y, z=1/2, N-term acetylated + plain).
    f = read_columns(outf)
    pf_by_cid = {int(c): pf for c, pf in zip(p["candidate_id"], p["peptidoform"])}
    lab_by_cid = {int(c): lab for c, lab in zip(p["candidate_id"], p["label"])}
    checked = 0
    for cid, ion, k, z, got_mz in zip(
        f["candidate_id"], f["ion_type"], f["ordinal"], f["frag_charge"], f["mz"]
    ):
        if lab_by_cid[int(cid)] != "decoy":
            continue
        dpf = pf_by_cid[int(cid)]
        nt = mrd.nterm(dpf)
        toks = mrd.parse(dpf)
        want = mrd.frag_mz(toks, ion, int(k), int(z), nt)
        assert np.isclose(float(got_mz), want, atol=1e-12, rtol=0.0), (dpf, ion, k, z, got_mz, want)
        checked += 1
    assert checked == 6 * 4


def test_make_reverse_decoys_mixed_target_decoy_input(tmp_path):
    """Input already carrying old decoys filters cleanly to targets and builds fresh paired decoys."""
    tgt = _write_target_library(tmp_path)
    rp1, rf1 = tmp_path / "rev1_prec.parquet", tmp_path / "rev1_frag.parquet"
    run_worker_ok("make_reverse_decoys.py", tgt["prec"], tgt["frag"], rp1, rf1)
    rp2, rf2 = tmp_path / "rev2_prec.parquet", tmp_path / "rev2_frag.parquet"
    run_worker_ok("make_reverse_decoys.py", rp1, rf1, rp2, rf2)
    assert_library_load_invariants(rp2, rf2, require_both_labels=True, check_string_type=True)
    assert pq.read_table(str(rp1)).equals(pq.read_table(str(rp2)))
    assert pq.read_table(str(rf1)).equals(pq.read_table(str(rf2)))


# ---------------------------------------------------------------------------
# 2. predict_decoys.py (PS-31)
# ---------------------------------------------------------------------------


def test_predict_decoys_tsv_return_value_and_multi_rg_early_exit(tmp_path, monkeypatch):
    """tsv() returns exact (n_uniq_decoy_pforms, mod_names), handles unmodified fast path +
    modified path ([Acetyl]-, [Carbamidomethyl], [Oxidation]), and exits early before RG 1+."""
    pd_mod = _load_mod("predict_decoys.py")

    rows = [
        # (cid, pid, pf, z, mz, label)
        (0, 0, "PEPTIDEK", 2, 464.7, "target"),
        (1, 1, "PEPTIDEK", 3, 310.1, "target"),
        (2, 2, "[Acetyl]-M[Oxidation]SC[Carbamidomethyl]K", 2, 300.5, "target"),
        (3, 0, "DECOY_EDITPEPK", 2, 464.7, "decoy"),
        (4, 1, "DECOY_EDITPEPK", 3, 310.1, "decoy"),
        (5, 2, "DECOY_[Acetyl]-C[Carbamidomethyl]SM[Oxidation]K", 2, 300.5, "decoy"),
    ]
    in_prec = tmp_path / "prec.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array([r[0] for r in rows], pa.uint32()),
        "peptidoform_id": pa.array([r[1] for r in rows], pa.uint32()),
        "peptidoform": pa.array([r[2] for r in rows], pa.string()),
        "charge": pa.array([r[3] for r in rows], pa.int32()),
        "precursor_mz": pa.array([r[4] for r in rows], pa.float64()),
        "label": pa.array([r[5] for r in rows], pa.string()),
    }), str(in_prec))

    # All 3 decoy candidate_ids appear in RG 0; RG 1+ holds only dummy target rows.
    rg_cids = [3, 4, 5, 0, 1, 2]
    rg_mzs = [201.0, 202.0, 203.0, 301.0, 302.0, 303.0]
    in_frag = tmp_path / "frag.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array(rg_cids, pa.uint32()),
        "mz": pa.array(rg_mzs, pa.float64()),
    }), str(in_frag), row_group_size=3)
    assert pq.ParquetFile(str(in_frag)).num_row_groups == 2

    read_rgs = []
    real_pf = pq.ParquetFile

    class _CountingPF:
        def __init__(self, path):
            self._pf = real_pf(path)
            self.metadata = self._pf.metadata

        def read_row_group(self, i, columns=None):
            read_rgs.append(i)
            return self._pf.read_row_group(i, columns=columns)

        def close(self):
            self._pf.close()

    monkeypatch.setattr(pd_mod.pq, "ParquetFile", _CountingPF)
    out_tsv = tmp_path / "decoys.tsv"
    n_uniq, mod_names = pd_mod.tsv(str(in_prec), str(in_frag), str(out_tsv))
    assert read_rgs == [0], f"expected early exit after RG 0, read RGs {read_rgs}"
    assert n_uniq == 2
    assert mod_names == ["Acetyl", "Carbamidomethyl", "Oxidation"]

    lines = out_tsv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4  # header + 3 decoy precursors
    assert lines[1].startswith("_EDITPEPK_\tEDITPEPK\t2\t464.700000\t201.000000\t")
    assert lines[2].startswith("_EDITPEPK_\tEDITPEPK\t3\t310.100000\t202.000000\t")
    assert lines[3].startswith("_[UniMod:1]C[UniMod:4]SM[UniMod:35]K_\tCSMK\t2\t300.500000\t203.000000\t")


@pytest.mark.parametrize("monotonic", [False, True])
def test_predict_decoys_merge_shared_decoy_sequence_extra_and_unsorted_mz(tmp_path, monotonic):
    """Two distinct target/decoy pairs sharing the same (decoy_peptidoform, charge) exercise
    the `extra` copy path, both with unsorted and already-monotonic precursor_mz."""
    mzs = [400.0, 400.0, 450.0, 450.0] if monotonic else [450.0, 400.0, 450.0, 400.0]
    in_prec = tmp_path / f"in_prec_{monotonic}.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array([0, 1, 2, 3], pa.uint32()),
        "peptidoform_id": pa.array([0, 1, 0, 1], pa.uint32()),
        "base_peptide_id": pa.array([0, 1, 0, 1], pa.uint32()),
        "peptidoform": pa.array(["ABCEK", "CBAEK", "DECOY_BCAEK", "DECOY_BCAEK"], pa.string()),
        "charge": pa.array([2, 2, 2, 2], pa.int32()),
        "precursor_mz": pa.array(mzs, pa.float64()),
        "predicted_irt": pa.array([10.0, 20.0, 10.0, 20.0], pa.float32()),
        "label": pa.array(["target", "target", "decoy", "decoy"], pa.string()),
        "protein": pa.array(["P1", "P2", "DECOY_P1", "DECOY_P2"], pa.string()),
        "n_fragments": pa.array([2, 2, 2, 2], pa.int32()),
    }), str(in_prec))

    in_frag = tmp_path / f"in_frag_{monotonic}.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array([0, 0, 1, 1, 2, 2, 3, 3], pa.uint32()),
        "mz": pa.array([200.0, 300.0] * 4, pa.float64()),
        "predicted_intensity": pa.array([0.5] * 8, pa.float32()),
        "name": pa.array(["y1", "y2"] * 4, pa.string()),
        "ion_type": pa.array(["y", "y"] * 4, pa.string()),
        "ordinal": pa.array([1, 2] * 4, pa.int32()),
        "frag_charge": pa.array([1, 1] * 4, pa.int32()),
        "cardinality": pa.array([1] * 8, pa.int32()),
    }), str(in_frag))

    pred_prec = tmp_path / f"pred_prec_{monotonic}.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array([0], pa.uint32()),
        "peptidoform": pa.array(["BCAEK"], pa.string()),
        "charge": pa.array([2], pa.int32()),
    }), str(pred_prec))
    pred_frag = tmp_path / f"pred_frag_{monotonic}.parquet"
    pq.write_table(pa.table({
        "candidate_id": pa.array([0, 0, 0], pa.uint32()),
        "mz": pa.array([150.0, 250.0, 350.0], pa.float64()),
        "predicted_intensity": pa.array([0.9, 0.7, 0.3], pa.float32()),
        "name": pa.array(["y1", "y2", "b2"], pa.string()),
        "ion_type": pa.array(["y", "y", "b"], pa.string()),
        "ordinal": pa.array([1, 2, 2], pa.int32()),
        "frag_charge": pa.array([1, 1, 1], pa.int32()),
        "cardinality": pa.array([1, 1, 1], pa.int32()),
    }), str(pred_frag))

    out_prec = tmp_path / f"out_prec_{monotonic}.parquet"
    out_frag = tmp_path / f"out_frag_{monotonic}.parquet"
    run_worker_ok("predict_decoys.py", "merge", in_prec, in_frag, pred_prec, pred_frag, out_prec, out_frag)
    assert_library_load_invariants(out_prec, out_frag, require_both_labels=True, check_string_type=True)

    p = read_columns(out_prec)
    f = read_columns(out_frag)
    for i, lab in enumerate(p["label"]):
        cid = int(p["candidate_id"][i])
        inten = [float(v) for c, v in zip(f["candidate_id"], f["predicted_intensity"]) if int(c) == cid]
        if lab == "target":
            assert p["n_fragments"][i] == 2
            assert inten == pytest.approx([0.5, 0.5])
        else:
            assert p["n_fragments"][i] == 3
            assert sorted(inten) == pytest.approx([0.3, 0.7, 0.9])


# ---------------------------------------------------------------------------
# 3. import_diann_lib.py (PS-32)
# ---------------------------------------------------------------------------


def test_import_diann_multi_row_group_split_precursor_equivalence(diann_lib, tmp_path):  # noqa: F811
    """Splitting a DIA-NN library into 5 small row groups so precursors and identical 0.01 Da
    bins straddle boundaries must produce 100% identical output to single-RG import."""
    src_path = _diann_with_ann(diann_lib, tmp_path, ANNOTATED)
    src = pq.read_table(str(src_path))
    # Duplicate one precursor's bin across two adjacent row groups to stress boundary carry logic.
    single_pq = tmp_path / "single.parquet"
    multi_pq = tmp_path / "multi.parquet"
    pq.write_table(src, str(single_pq), row_group_size=src.num_rows)
    pq.write_table(src, str(multi_pq), row_group_size=max(3, src.num_rows // 5))
    assert pq.ParquetFile(str(multi_pq)).num_row_groups >= 5

    sp, sf = tmp_path / "sp.parquet", tmp_path / "sf.parquet"
    mp, mf = tmp_path / "mp.parquet", tmp_path / "mf.parquet"
    run_worker_ok("import_diann_lib.py", single_pq, sp, sf)
    run_worker_ok("import_diann_lib.py", multi_pq, mp, mf)

    assert_library_load_invariants(mp, mf, require_both_labels=False, check_string_type=True)
    assert pq.read_table(str(sp)).equals(pq.read_table(str(mp)))
    assert pq.read_table(str(sf)).equals(pq.read_table(str(mf)))


def test_import_diann_remap_fasta_with_annotations_side_table(diann_lib, tmp_path):  # noqa: F811
    """Exercises --remap-fasta + --annotations (projected column reload for side table rewrite)."""
    fasta = tmp_path / "remap.fasta"
    fasta.write_text(
        ">sp|P11111|ONE_HUMAN Protein one OS=Homo sapiens GN=ONE\nMKITTENRPEPTLDEKGG\n"
        ">sp|P22222|TWO_YEAST Protein two OS=Saccharomyces GN=TWO\nGKSCENICKPEPTIDEKAA\n",
        encoding="utf-8",
    )
    outp, outf = tmp_path / "p.parquet", tmp_path / "f.parquet"
    ann_out = tmp_path / "ann.parquet"
    run_worker_ok(
        "import_diann_lib.py",
        diann_lib,
        outp,
        outf,
        "--remap-fasta",
        fasta,
        "--annotations",
        ann_out,
    )
    assert_library_load_invariants(outp, outf, require_both_labels=False, check_string_type=True)
    assert ann_out.is_file()
    ann = read_columns(ann_out)
    by_prot = dict(zip(ann["protein"], zip(ann["protein_ids"], ann["protein_names"], ann["genes"])))
    assert by_prot["sp|P11111|ONE_HUMAN;sp|P22222|TWO_YEAST"] == (
        "P11111;P22222",
        "ONE_HUMAN;TWO_YEAST",
        "ONE;TWO",
    )


# ---------------------------------------------------------------------------
# 4. remap_library.py (PS-33)
# ---------------------------------------------------------------------------


def test_remap_library_packed_and_structured_fallback_and_lazy_by_base(tmp_path, monkeypatch):
    """Tests _pack_pair_keys packed vs structured fallback, duplicate target first-occurrence
    tie-breaking, lazy by_base + orphan handling, and failed in-place cleanup."""
    rl = _load_mod("remap_library.py")

    packed = rl._pack_pair_keys(np.array([0, 42], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    assert packed.dtype == np.int64
    big = rl._pack_pair_keys(np.array([1 << 55, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    assert big.dtype.names == ("pfid", "charge")
    hi_z = rl._pack_pair_keys(np.array([1, 2], dtype=np.int64), np.array([256, 2], dtype=np.int64))
    assert hi_z.dtype.names == ("pfid", "charge")

    fasta = tmp_path / "f.fasta"
    fasta.write_text(">P1\nGGPEPTIDEKGG\n>P2\nPEPTLDEK\n>P3\nSAMPLER\n", encoding="utf-8")

    # Duplicate target (pfid=10, charge=2) -> first occurrence (P1;P2) must win via mergesort.
    # Decoy 4 pairs via (pfid, charge) with large pfid >= 2^55.
    # Decoy 5 falls back lazily to base_peptide_id=7 (SAMPLER -> P3).
    # Decoy 6 is an orphan (base_peptide_id=99).
    big_id = (1 << 55) + 7
    prec = pd.DataFrame({
        "candidate_id": np.arange(7, dtype=np.uint32),
        "peptidoform_id": np.array([10, 10, big_id, 20, big_id, 30, 40], dtype=np.int64),
        "base_peptide_id": np.array([1, 2, 1, 7, 1, 7, 99], dtype=np.int64),
        "peptidoform": ["PEPTIDEK", "SAMPLER", "PEPTIDEK", "SAMPLER", "KEDITPEP", "ELPMASR", "ORPHANK"],
        "charge": np.array([2, 2, 2, 2, 2, 2, 2], dtype=np.int32),
        "label": ["target", "target", "target", "target", "decoy", "decoy", "decoy"],
        "protein": ["old"] * 7,
        "n_fragments": np.array([1] * 7, dtype=np.int32),
    })
    out, keep, summary = rl.remap_precursors(prec, str(fasta), log=lambda *_: None)
    assert keep.tolist() == [True, True, True, True, True, True, False]
    assert out["protein"].tolist() == ["P1;P2", "P3", "P1;P2", "P3", "DECOY_P1;P2", "DECOY_P3"]
    assert summary["decoys_paired_by_peptidoform"] == 1
    assert summary["decoys_paired_by_base_peptide"] == 1
    assert summary["decoys_without_target"] == 1

    # Verify duplicate target (pfid=10, z=2) picks FIRST row (P1;P2), not second (P3).
    prec_dup = pd.DataFrame({
        "candidate_id": np.arange(3, dtype=np.uint32),
        "peptidoform_id": np.array([10, 10, 10], dtype=np.int64),
        "base_peptide_id": np.array([1, 2, 1], dtype=np.int64),
        "peptidoform": ["PEPTIDEK", "SAMPLER", "KEDITPEP"],
        "charge": np.array([2, 2, 2], dtype=np.int32),
        "label": ["target", "target", "decoy"],
        "protein": ["old"] * 3,
    })
    out_dup, _, _ = rl.remap_precursors(prec_dup, str(fasta), log=lambda *_: None)
    assert out_dup["protein"].tolist() == ["P1;P2", "P3", "DECOY_P1;P2"]

    # Failed in-place remap leaves zero .remap.tmp debris and keeps inputs byte-identical.
    in_p, in_f = tmp_path / "inplace_prec.parquet", tmp_path / "inplace_frag.parquet"
    in_prec_tbl = pa.table({
        "candidate_id": pa.array([0], pa.uint32()),
        "peptidoform_id": pa.array([0], pa.uint32()),
        "base_peptide_id": pa.array([0], pa.uint32()),
        "peptidoform": pa.array(["PEPTIDEK"], pa.string()),
        "charge": pa.array([2], pa.int32()),
        "label": pa.array(["target"], pa.string()),
        "protein": pa.array(["old"], pa.string()),
        "n_fragments": pa.array([1], pa.int32()),
    })
    in_frag_tbl = pa.table({
        "candidate_id": pa.array([0], pa.uint32()),
        "mz": pa.array([200.0], pa.float64()),
    })
    pq.write_table(in_prec_tbl, str(in_p))
    pq.write_table(in_frag_tbl, str(in_f))
    before = [in_p.read_bytes(), in_f.read_bytes()]

    def boom(*_args, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(rl, "write_engine_parquet", boom)
    with pytest.raises(OSError, match="disk full"):
        rl.remap_files(str(in_p), str(in_f), str(in_p), str(in_f), str(fasta), log=lambda *_: None)
    assert [in_p.read_bytes(), in_f.read_bytes()] == before
    assert not list(tmp_path.glob("*.remap.tmp"))


# ---------------------------------------------------------------------------
# 5. merge_libraries.py (PS-41, PS-42, PS-43)
# ---------------------------------------------------------------------------


def test_merge_libraries_csr_dedup_max_frags_and_chunked_streaming(tmp_path, monkeypatch):
    """Empirical duplicates (keep max intensity), --max-emp-fragments 4, --empirical-only drop
    with exact rejected_min_fragments / empirical_only_candidates counts, and MEM_FRAG_BATCH=5."""
    ml = _load_mod("merge_libraries.py")
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction, with_annotations=True
    )
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            # Shared PEPTIDEK/2: duplicate y2 (50 vs 200 -> keep 200), 6 unique b/y -> capped to top 4.
            (
                "PEPTIDEK",
                2,
                [
                    ("y", 2, 1, 50.0),
                    ("y", 2, 1, 200.0),
                    ("y", 3, 2, 150.0),
                    ("b", 2, 1, 100.0),
                    ("y", 1, 1, 80.0),
                    ("b", 3, 1, 10.0),
                    ("y", 4, 1, 5.0),
                ],
            ),
            # Empirical-only above min_frags=3 -> counts in empirical_only_candidates (1).
            ("AEWVALYK", 2, [("y", 1, 1, 10.0), ("y", 2, 1, 8.0), ("b", 2, 1, 6.0)]),
            # Empirical-only below min_frags=3 -> counts in rejected_min_fragments (1).
            ("SARTPEK", 2, [("y", 1, 1, 10.0), ("y", 2, 1, 8.0)]),
        ],
        include_decoy=False,
    )
    monkeypatch.setattr(ml, "MEM_FRAG_BATCH", 5)
    op, of = tmp_path / "merged_prec.parquet", tmp_path / "merged_frag.parquet"
    args = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pred_p),
        "--predicted-fragments", str(pred_f),
        "--out-precursors", str(op),
        "--out-fragments", str(of),
        "--min-emp-fragments", "3",
        "--max-emp-fragments", "4",
        "--empirical-only", "drop",
    ])
    summary = ml.run_merge(args, log=lambda *_: None)
    assert summary["shared_admitted"] == 1
    assert summary["empirical_only_candidates"] == 1
    assert summary["rejected_min_fragments"] == 1

    assert_library_load_invariants(op, of, require_both_labels=True, check_string_type=True)
    assert_string_columns_utf8(op)
    rows = _fragments_by_key(op, of)
    pt = rows[("PEPTIDEK", 2, "target")]
    assert pt["n_fragments"] == 4
    # Kept top 4: y2=200 (1.0), y3^2=150 (0.75), b2=100 (0.5), y1=80 (0.4).
    assert pt["frags"] == [
        ("b", 2, 1, 0.5),
        ("y", 1, 1, 0.4),
        ("y", 2, 1, 1.0),
        ("y", 3, 2, 0.75),
    ]
    assert ("AEWVALYK", 2, "target") not in rows
    assert ("SARTPEK", 2, "target") not in rows


def test_merge_libraries_mod_composition_and_strategy2_pairing_errors():
    """Tests fast mod_composition across unmodified, N-term, multi-mod, C-term, DECOY_, and
    Strategy 2 pair_predicted_library exact pairing + exact unpaired/off-mass SystemExit counts."""
    ml = _load_mod("merge_libraries.py")

    assert ml.mod_composition("PEPTIDEK") == ()
    assert ml.mod_composition("DECOY_[Acetyl]-PEPK") == (round(ml.mrd.mod_mass("Acetyl") * 1e4),)
    c_multi = ml.mod_composition("M[Oxidation]C[Carbamidomethyl]K-[-0.984016]")
    assert c_multi == tuple(sorted([
        round(ml.mrd.mod_mass("Oxidation") * 1e4),
        round(ml.mrd.mod_mass("Carbamidomethyl") * 1e4),
        round(-0.984016 * 1e4),
    ]))

    # Valid Strategy 2 positional-isomer pairing with distinct decoy peptidoform_ids.
    ok_df = pd.DataFrame({
        "candidate_id": [0, 1, 2, 3],
        "peptidoform_id": [0, 1, 2, 3],
        "base_peptide_id": [0, 0, 0, 0],
        "peptidoform": [
            "M[Oxidation]PEPMK",
            "MPEPM[Oxidation]K",
            "DECOY_MPEPM[Oxidation]K",
            "DECOY_M[Oxidation]PEPMK",
        ],
        "charge": [2, 2, 2, 2],
        "precursor_mz": [400.0, 400.0005, 400.0, 400.0005],
        "label": ["target", "target", "decoy", "decoy"],
    })
    t_idx, d_idx, pair_decoy_cid, has_decoys = ml.pair_predicted_library(ok_df, log=lambda *_: None)
    assert has_decoys is True
    assert t_idx.tolist() == [0, 1]
    assert d_idx.tolist() == [2, 3]
    assert pair_decoy_cid[0] == 2 and pair_decoy_cid[1] == 3

    # Mismatched counts (1 unpaired) + off-mass pair (1 pair > 1e-3 Da).
    bad_df = pd.DataFrame({
        "candidate_id": [0, 1, 2, 3, 4],
        "peptidoform_id": [0, 1, 2, 3, 4],
        "base_peptide_id": [0, 1, 0, 1, 2],
        "peptidoform": ["PEPTIDEK", "SAMPLER", "DECOY_EDITPEPK", "DECOY_ELPMASR", "DECOY_EXTRAK"],
        "charge": [2, 2, 2, 2, 2],
        "precursor_mz": [400.0, 500.0, 400.0, 500.5, 600.0],
        "label": ["target", "target", "decoy", "decoy", "decoy"],
    })
    with pytest.raises(SystemExit, match=r"1 unpaired row\(s\), 1 pair\(s\)"):
        ml.pair_predicted_library(bad_df, log=lambda *_: None)


@pytest.mark.parametrize("return_mode", ["dict", "csr"])
def test_merge_libraries_predict_extra_decoys_csr_and_dict_compat(tmp_path, monkeypatch, return_mode):
    """FragmentCSR.from_df_dict round-trip and run_merge compatibility with predict_extra_decoys
    returning either FragmentCSR directly or legacy dict[int, pd.DataFrame]."""
    ml = _load_mod("merge_libraries.py")

    # Direct FragmentCSR.from_df_dict round-trip check.
    sample = {
        7: pd.DataFrame({
            "mz": [200.0, 300.0],
            "predicted_intensity": np.array([1.0, 0.5], dtype=np.float32),
            "name": ["y1", "b2^2"],
            "ion_type": ["Y", "b"],
            "ordinal": np.array([1, 2], dtype=np.int32),
            "frag_charge": np.array([1, 2], dtype=np.int32),
        })
    }
    csr = ml.FragmentCSR.from_df_dict(sample)
    assert len(csr) == 1 and csr.num_fragments() == 2 and 7 in csr
    assert csr.count_of(7) == 2 and csr.charge_counts(7) == (1, 1)
    rt_df = csr.to_dataframe(7)
    assert rt_df["ion_type"].tolist() == ["y", "b"]
    assert rt_df["name"].tolist() == ["y1", "b2^2"]

    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    ep, ef = _write_empirical_lib(
        tmp_path,
        [("NEWPEPK", 2, [("y", 1, 1, 1.0), ("y", 2, 1, 0.6), ("b", 2, 1, 0.4)])],
        include_decoy=False,
    )

    def fake_predict(decoys_meta, work_dir, args, log=print):
        out = {}
        for rid, pf in zip(decoys_meta["req_id"], decoys_meta["peptidoform"]):
            toks = ml.mrd.parse(pf)
            nt = ml.mrd.nterm(pf)
            out[int(rid)] = pd.DataFrame([
                {
                    "mz": ml.mrd.frag_mz(toks, "y", o, 1, nt),
                    "predicted_intensity": np.float32(inten),
                    "name": f"y{o}",
                    "ion_type": "y",
                    "ordinal": np.int32(o),
                    "frag_charge": np.int32(1),
                }
                for o, inten in ((1, 1.0), (2, 0.7), (3, 0.5))
                if o < len(toks)
            ])
        return ml.FragmentCSR.from_df_dict(out) if return_mode == "csr" else out

    monkeypatch.setattr(ml, "predict_extra_decoys", fake_predict)
    op = tmp_path / f"out_{return_mode}_prec.parquet"
    of = tmp_path / f"out_{return_mode}_frag.parquet"
    args = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pred_p),
        "--predicted-fragments", str(pred_f),
        "--out-precursors", str(op),
        "--out-fragments", str(of),
        "--min-emp-fragments", "2",
        "--empirical-only", "keep",
        "--decoy-predictor", "peptdeep",
    ])
    summary = ml.run_merge(args, log=lambda *_: None)
    assert summary["empirical_only_kept"] == 1
    assert_library_load_invariants(op, of, require_both_labels=True, check_string_type=True)
    rows = _fragments_by_key(op, of)
    assert ("NEWPEPK", 2, "target") in rows
    assert rows[("NEWPEPK", 2, "target")]["library_tier"] == 0


# ---------------------------------------------------------------------------
# 6. merge_libraries.py Wave 3E optimizations (PS-44, PS-45, PS-46, PS-47)
# ---------------------------------------------------------------------------


def _write_simple_target_only_lib(directory, prefix, entries, *, frag_rows=None, row_group_size=None):
    """Write a minimal target-only MuMDIA precursor/fragment library for focused merge tests."""
    p_tbl = pa.table({
        "candidate_id": pa.array(list(range(len(entries))), pa.uint32()),
        "peptidoform_id": pa.array([e[0] for e in entries], pa.uint32()),
        "base_peptide_id": pa.array([e[1] for e in entries], pa.uint32()),
        "peptidoform": pa.array([e[2] for e in entries], pa.string()),
        "charge": pa.array([e[3] for e in entries], pa.int32()),
        "precursor_mz": pa.array([e[4] for e in entries], pa.float64()),
        "predicted_irt": pa.array([e[5] for e in entries], pa.float32()),
        "label": pa.array(["target"] * len(entries), pa.string()),
        "protein": pa.array([e[6] for e in entries], pa.string()),
        "n_fragments": pa.array([e[7] for e in entries], pa.int32()),
    })
    pp = directory / f"{prefix}_prec.parquet"
    pq.write_table(p_tbl, str(pp), compression="snappy")

    if frag_rows is None:
        frag_rows = []
        for cid in range(len(entries)):
            frag_rows.append((cid, 200.0 + cid, 1.0, "y1", "y", 1, 1, 1))
    f_tbl = pa.table({
        "candidate_id": pa.array([r[0] for r in frag_rows], pa.uint32()),
        "mz": pa.array([r[1] for r in frag_rows], pa.float64()),
        "predicted_intensity": pa.array([r[2] for r in frag_rows], pa.float32()),
        "name": pa.array([r[3] for r in frag_rows], pa.string()),
        "ion_type": pa.array([r[4] for r in frag_rows], pa.string()),
        "ordinal": pa.array([r[5] for r in frag_rows], pa.int32()),
        "frag_charge": pa.array([r[6] for r in frag_rows], pa.int32()),
        "cardinality": pa.array([r[7] for r in frag_rows], pa.int32()),
    })
    fp = directory / f"{prefix}_frag.parquet"
    if row_group_size is not None:
        pq.write_table(f_tbl, str(fp), row_group_size=row_group_size, compression="snappy")
    else:
        pq.write_table(f_tbl, str(fp), compression="snappy")
    return pp, fp


def _write_multi_rg_fragments(path, rg_rows_list, schema=None):
    """Write explicit row groups so tests can control exact per-RG candidate_id stats and ordering."""
    tables = []
    for rows in rg_rows_list:
        t = pa.table({
            "candidate_id": pa.array([r[0] for r in rows], pa.uint32()),
            "mz": pa.array([r[1] for r in rows], pa.float64()),
            "predicted_intensity": pa.array([r[2] for r in rows], pa.float32()),
            "name": pa.array([r[3] for r in rows], pa.string()),
            "ion_type": pa.array([r[4] for r in rows], pa.string()),
            "ordinal": pa.array([r[5] for r in rows], pa.int32()),
            "frag_charge": pa.array([r[6] for r in rows], pa.int32()),
            "cardinality": pa.array([r[7] for r in rows], pa.int32()),
        })
        if schema is not None:
            t = t.cast(schema)
        tables.append(t)
    w_schema = schema or tables[0].schema
    with pq.ParquetWriter(str(path), w_schema, compression="snappy") as w:
        for t in tables:
            w.write_table(t, row_group_size=max(1, t.num_rows))


def test_merge_libraries_ps44_src_to_new_and_frag_counts_sparse_and_dense(tmp_path, monkeypatch):
    ml = _load_mod("merge_libraries.py")

    # 1. Sparse + dense frag_counts branches with 102 target precursors.
    entries = [(i, i, f"PEP{i}K", 2, 400.0 + i, float(i), f"P{i}", 1) for i in range(102)]
    # RG0 holds cids [0, 100] (span=101 > 4*2 -> sparse np.unique branch).
    # RG1 holds cids [1..99, 101] (span=101 <= 4*100 -> dense shifted bincount branch).
    rg0 = [(0, 200.0, 1.0, "y1", "y", 1, 1, 1), (100, 300.0, 1.0, "y1", "y", 1, 1, 1)]
    rg1 = [(c, 200.0 + c, 1.0, "y1", "y", 1, 1, 1) for c in list(range(1, 100)) + [101]]
    pp, fp = _write_simple_target_only_lib(tmp_path, "pred_sd", entries)
    _write_multi_rg_fragments(fp, [rg0, rg1])

    ep, ef = _write_simple_target_only_lib(
        tmp_path,
        "emp_sd",
        [(0, 0, "PEP50K", 2, 450.0, 1.0, "EP", 1)],
        frag_rows=[(0, 250.0, 1.0, "y1", "y", 1, 1, 1)],
    )

    real_bincount = np.bincount
    real_full = np.full
    real_unique = np.unique
    bincount_minlengths = []
    full_src_to_new = []
    sparse_unique_hits = 0

    def spy_bincount(x, weights=None, minlength=0):
        bincount_minlengths.append(int(minlength))
        return real_bincount(x, weights=weights, minlength=minlength)

    def spy_full(shape, fill_value, dtype=None, *args, **kwargs):
        res = real_full(shape, fill_value, dtype=dtype, *args, **kwargs)
        if fill_value == -1 and dtype is not None:
            full_src_to_new.append((int(shape), np.dtype(dtype)))
        return res

    def spy_unique(ar, *args, **kwargs):
        nonlocal sparse_unique_hits
        if kwargs.get("return_counts"):
            sparse_unique_hits += 1
        return real_unique(ar, *args, **kwargs)

    monkeypatch.setattr(ml.np, "bincount", spy_bincount)
    monkeypatch.setattr(ml.np, "full", spy_full)
    monkeypatch.setattr(ml.np, "unique", spy_unique)

    op, of = tmp_path / "out_sd_prec.parquet", tmp_path / "out_sd_frag.parquet"
    args = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pp),
        "--predicted-fragments", str(fp),
        "--out-precursors", str(op),
        "--out-fragments", str(of),
        "--min-emp-fragments", "1",
        "--empirical-only", "drop",
    ])
    ml.run_merge(args, log=lambda *_: None)
    assert_library_load_invariants(op, of, require_both_labels=False, check_string_type=True)
    assert sparse_unique_hits >= 1
    assert bincount_minlengths and all(m < 102 for m in bincount_minlengths)
    assert any(sz <= 102 and dt == np.dtype(np.int32) for sz, dt in full_src_to_new)
    out_p = pq.read_table(str(op))
    assert out_p.schema.field("n_fragments").type == pa.int32()
    assert out_p.column("n_fragments").to_pylist() == [1] * 102

    # 2. All-in-memory case: Steps 9 & 10 must skip predicted_fragments.parquet completely.
    pred2_p, pred2_f = _write_simple_target_only_lib(
        tmp_path,
        "pred_mem",
        [(0, 0, "ALPHAK", 2, 400.0, 1.0, "P1", 1)],
        frag_rows=[(0, 210.0, 1.0, "y1", "y", 1, 1, 1)],
    )
    emp2_p, emp2_f = _write_simple_target_only_lib(
        tmp_path,
        "emp_mem",
        [(0, 0, "ALPHAK", 2, 400.0, 1.0, "E1", 1)],
        frag_rows=[(0, 210.0, 1.0, "y1", "y", 1, 1, 1)],
    )
    opened_paths = []
    real_pf = pq.ParquetFile

    def spy_pf(path, *a, **kw):
        opened_paths.append(str(path))
        return real_pf(path, *a, **kw)

    monkeypatch.setattr(ml.pq, "ParquetFile", spy_pf)
    op2, of2 = tmp_path / "out_mem_prec.parquet", tmp_path / "out_mem_frag.parquet"
    args2 = ml.build_parser().parse_args([
        "--empirical-precursors", str(emp2_p),
        "--empirical-fragments", str(emp2_f),
        "--predicted-precursors", str(pred2_p),
        "--predicted-fragments", str(pred2_f),
        "--out-precursors", str(op2),
        "--out-fragments", str(of2),
        "--min-emp-fragments", "1",
        "--empirical-only", "drop",
    ])
    ml.run_merge(args2, log=lambda *_: None)
    assert_library_load_invariants(op2, of2, require_both_labels=False, check_string_type=True)
    # Only collect_pred_fragments_for (1 open) should touch pred2_f; Steps 9 & 10 must skip it.
    assert opened_paths.count(str(pred2_f)) == 1, opened_paths


def test_merge_libraries_ps45_cosine_csr_parity_and_edge_cases():
    ml = _load_mod("merge_libraries.py")

    def _make_csr(cid, mzs, intens, ions, ords, fcs, vocab, ord_dtype=np.int16):
        n = len(mzs)
        return ml.FragmentCSR(
            np.array([cid], dtype=np.int64),
            np.array([0, n], dtype=np.int64),
            np.asarray(mzs, dtype=np.float64),
            np.asarray(intens, dtype=np.float32),
            np.asarray(ions, dtype=np.uint8),
            np.asarray(ords, dtype=ord_dtype),
            np.asarray(fcs, dtype=np.uint8),
            tuple(vocab),
        )

    cases = [
        # (a) normal b/y z=1,2
        (
            _make_csr(0, [100, 200, 300], [1.0, 0.5, 0.25], [0, 1, 1], [2, 1, 3], [1, 1, 2], ("b", "y")),
            _make_csr(0, [100, 200, 300], [0.9, 0.6, 0.1], [0, 1, 1], [2, 1, 3], [1, 1, 2], ("b", "y")),
        ),
        # (b) uppercase B/Y and (c) non-b/y ions (a, c) contributing to pred norm
        (
            _make_csr(0, [100, 200], [1.0, 0.5], [0, 1], [2, 1], [1, 1], ("b", "y")),
            _make_csr(0, [100, 200, 300, 400], [0.8, 0.4, 0.7, 0.3], [0, 1, 2, 3], [2, 1, 1, 2], [1, 1, 1, 1], ("B", "Y", "a", "c")),
        ),
        # (d) duplicate (ion, ord, z) keys across y and Y (last-wins parity)
        (
            _make_csr(0, [200, 300], [0.6, 0.8], [1, 0], [2, 1], [1, 1], ("b", "y")),
            _make_csr(0, [200, 200, 200, 300], [0.1, 0.9, 0.3, 0.5], [1, 2, 1, 0], [2, 2, 2, 1], [1, 1, 1, 1], ("b", "y", "Y")),
        ),
        # (e) NaN, zero, negative, +inf intensities (and last duplicate being invalid -> skipped)
        (
            _make_csr(0, [100, 200, 300, 400], [np.nan, 0.0, -1.0, 0.7], [0, 1, 1, 1], [1, 1, 2, 3], [1, 1, 1, 1], ("b", "y")),
            _make_csr(0, [400, 400, 500], [0.5, 0.0, np.inf], [1, 1, 0], [3, 3, 2], [1, 1, 1], ("b", "y")),
        ),
        # (f1) out-of-range ordinal >= 1<<20 triggers dict fallback
        (
            _make_csr(0, [100, 200], [1.0, 0.4], [0, 1], [1 << 20, 2], [1, 1], ("b", "y"), ord_dtype=np.int32),
            _make_csr(0, [100, 200], [0.8, 0.5], [0, 1], [1 << 20, 2], [1, 1], ("b", "y"), ord_dtype=np.int32),
        ),
        # (f2) out-of-range frag_charge >= 16 triggers dict fallback
        (
            _make_csr(0, [100, 200], [1.0, 0.4], [0, 1], [2, 3], [16, 1], ("b", "y")),
            _make_csr(0, [100, 200], [0.8, 0.5], [0, 1], [2, 3], [16, 1], ("b", "y")),
        ),
    ]
    for idx, (e_csr, p_csr) in enumerate(cases):
        got = ml.fragment_cosine_csr(e_csr, 0, p_csr, 0)
        want = ml.fragment_cosine(e_csr.to_dataframe(0), p_csr.to_dataframe(0))
        assert np.isclose(got, want, atol=1e-15, rtol=0.0), (idx, got, want)

    # trim_decoy_fragments_csr parity with intensity ties and non-("b", "y") ion_vocab.
    d_vocab = ("y", "b", "a")
    d_csr = _make_csr(
        5,
        [100.0, 110.0, 120.0, 130.0, 140.0, 150.0],
        [0.8, 0.8, 0.8, 0.5, 0.9, 0.5],
        [0, 1, 2, 0, 1, 2],
        [2, 2, 2, 1, 3, 1],
        [1, 1, 2, 2, 2, 1],
        d_vocab,
    )
    ref_df = ml.trim_decoy_fragments(d_csr.to_dataframe(5), 1, 1)
    rank = ml._ion_vocab_rank(d_vocab)
    for kw in ({}, {"ion_rank": rank}, {"ion_rank": rank, "span": d_csr.find(5)}):
        mz, inten, ion, ord_, fc = ml.trim_decoy_fragments_csr(d_csr, 5, 1, 1, **kw)
        assert [d_vocab[int(i)] for i in ion] == ref_df["ion_type"].tolist()
        assert ord_.tolist() == ref_df["ordinal"].tolist()
        assert fc.tolist() == ref_df["frag_charge"].tolist()
        assert np.allclose(mz, ref_df["mz"].to_numpy(), atol=0.0, rtol=0.0)
        assert np.allclose(inten, ref_df["predicted_intensity"].to_numpy(), atol=1e-7, rtol=0.0)


def test_merge_libraries_ps46_rg_stats_pruning_and_pyarrow_filter(tmp_path, monkeypatch):
    ml = _load_mod("merge_libraries.py")

    # 5 RGs: RG0 [0..1] < min_cid=10, RG1 [10..11] hit, RG2 [20..21] gap,
    # RG3 [30..39] low selectivity (40 rows, queried 35 absent -> probe candidate_id only),
    # RG4 [50..51] > max_cid=40.
    rg0 = [(0, 200.0, 1.0, "y1", "y", 1, 1, 1), (1, 201.0, 1.0, "y1", "y", 1, 1, 1)]
    rg1 = [(10, 210.0, 1.0, "y1", "y", 1, 1, 1), (11, 211.0, 0.5, "b2", "b", 2, 1, 1)]
    rg2 = [(20, 220.0, 1.0, "y1", "y", 1, 1, 1), (21, 221.0, 1.0, "y1", "y", 1, 1, 1)]
    rg3 = [(30, 230.0, 1.0, "y1", "y", 1, 1, 1)] * 20 + [(39, 239.0, 1.0, "y1", "y", 1, 1, 1)] * 20
    rg4 = [(50, 250.0, 1.0, "y1", "y", 1, 1, 1), (51, 251.0, 1.0, "y1", "y", 1, 1, 1)]
    frag_path = tmp_path / "multi_rg_frag.parquet"
    _write_multi_rg_fragments(frag_path, [rg0, rg1, rg2, rg3, rg4])

    reads = []
    real_pf = pq.ParquetFile

    class _CountingPF:
        def __init__(self, path, *args, **kwargs):
            self._pf = real_pf(path, *args, **kwargs)
            self.metadata = self._pf.metadata
            self.schema_arrow = self._pf.schema_arrow
            self.num_row_groups = self._pf.num_row_groups

        def read_row_group(self, i, columns=None, *args, **kwargs):
            reads.append((i, tuple(columns or ())))
            return self._pf.read_row_group(i, columns=columns, *args, **kwargs)

        def close(self):
            self._pf.close()

    monkeypatch.setattr(ml.pq, "ParquetFile", _CountingPF)
    for fn in (
        lambda: ml.clean_empirical_fragments(str(frag_path), np.array([10, 35, 40], dtype=np.int64)),
        lambda: ml.collect_pred_fragments_for(str(frag_path), {10, 35, 40}),
    ):
        reads.clear()
        csr = fn()
        assert csr.cids.tolist() == [10]
        rgs_read = {rg for rg, _ in reads}
        assert 0 not in rgs_read and 2 not in rgs_read and 4 not in rgs_read
        assert [cols for rg, cols in reads if rg == 3] == [("candidate_id",)]
        assert all("name" not in cols for _, cols in reads)

    # PyArrow filter parity (uppercase B/Y, a ion, z=3, nulls, NaN, zero/neg, dictionary ion_type, mz bounds).
    filt_path = tmp_path / "emp_filter.parquet"
    mixed_tbl = pa.table({
        "candidate_id": pa.array([7] * 12, pa.uint32()),
        "mz": pa.array([200.0, 300.0, 100.0, 600.0, 250.0, 260.0, None, 270.0, 280.0, 290.0, 310.0, 320.0], pa.float64()),
        "predicted_intensity": pa.array([10.0, 20.0, 5.0, 5.0, 5.0, 5.0, 5.0, None, np.nan, 0.0, -5.0, 5.0], pa.float64()),
        "name": pa.array(["x"] * 12, pa.string()),
        "ion_type": pa.array(["B", "Y", "b", "y", "a", "b", "y", "y", "y", "y", "y", "y"], pa.string()).dictionary_encode(),
        "ordinal": pa.array([2, 1, 1, 2, 1, 3, 1, 1, 1, 1, 4, None], pa.int32()),
        "frag_charge": pa.array([1, 2, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1], pa.int32()),
    })
    pq.write_table(mixed_tbl, str(filt_path), compression="snappy")

    monkeypatch.setattr(ml.pq, "ParquetFile", real_pf)
    res = ml.clean_empirical_fragments(
        str(filt_path), np.array([7], dtype=np.int64), mz_min=150.0, mz_max=500.0
    )
    df = res.to_dataframe(7)
    assert df["ion_type"].tolist() == ["b", "y"]
    assert df["ordinal"].tolist() == [2, 1]
    assert df["frag_charge"].tolist() == [1, 2]
    assert np.allclose(df["predicted_intensity"].to_numpy(), [0.5, 1.0])


def test_merge_libraries_ps46_step10_interleave_tie_groups_straddling_rg_and_fallback(tmp_path, monkeypatch):
    ml = _load_mod("merge_libraries.py")

    # Predicted target+decoy library with exact precursor_mz tie group [t0, d0, t1, d1] at 450.0,
    # plus an earlier pair at 400.0 and later pair at 500.0.
    prec_tbl = pa.table({
        "candidate_id": pa.array([0, 1, 2, 3, 4, 5, 6, 7], pa.uint32()),
        "peptidoform_id": pa.array([0, 0, 1, 2, 1, 2, 3, 3], pa.uint32()),
        "base_peptide_id": pa.array([0, 0, 1, 2, 1, 2, 3, 3], pa.uint32()),
        "peptidoform": pa.array([
            "PEPTIDEK", "DECOY_EDITPEPK",
            "TIEONEK", "TIETWOK",
            "DECOY_EONETIK", "DECOY_OWTEITK",
            "LATEPEPK", "DECOY_PEPETALK",
        ], pa.string()),
        "charge": pa.array([2] * 8, pa.int32()),
        "precursor_mz": pa.array([400.0, 400.0, 450.0, 450.0, 450.0, 450.0, 500.0, 500.0], pa.float64()),
        "predicted_irt": pa.array([10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 30.0, 30.0], pa.float32()),
        "label": pa.array(["target", "decoy", "target", "target", "decoy", "decoy", "target", "decoy"], pa.string()),
        "protein": pa.array(["P0", "DECOY_P0", "P1", "P2", "DECOY_P1", "DECOY_P2", "P3", "DECOY_P3"], pa.string()),
        "n_fragments": pa.array([6, 6, 4, 4, 4, 4, 4, 4], pa.int32()),
    })
    pp = tmp_path / "pred_tie_prec.parquet"
    pq.write_table(prec_tbl, str(pp), compression="snappy")

    # Give cid=0 six fragments so with row_group_size=3/4 it straddles RG boundary, and keep distinct mzs
    # to verify exact within-candidate order preservation.
    def _frags(cid, n, base_mz):
        return [(cid, base_mz + k * 10.0, float(n - k) / n, f"y{k + 1}", "y", k + 1, 1, 1) for k in range(n)]

    all_frags = (
        _frags(0, 6, 200.0)
        + _frags(1, 6, 205.0)
        + _frags(2, 4, 300.0)
        + _frags(3, 4, 310.0)
        + _frags(4, 4, 320.0)
        + _frags(5, 4, 330.0)
        + _frags(6, 4, 400.0)
        + _frags(7, 4, 405.0)
    )
    # Split cid=0 across RG0 and RG1, tie group across RG2/RG3, late pair in RG4.
    rgs_sorted = [
        all_frags[0:4],
        all_frags[4:12],
        all_frags[12:20],
        all_frags[20:28],
        all_frags[28:],
    ]
    fp_sorted = tmp_path / "pred_tie_sorted_frag.parquet"
    _write_multi_rg_fragments(fp_sorted, rgs_sorted)

    # Empirical replaces TIEONEK (tier-0 right inside the tie group!)
    ep, ef = _write_simple_target_only_lib(
        tmp_path,
        "emp_tie",
        [(0, 0, "TIEONEK", 2, 450.0, 20.0, "EP1", 2)],
        frag_rows=[
            (0, 301.0, 10.0, "y1", "y", 1, 1, 1),
            (0, 302.0, 20.0, "y2", "y", 2, 1, 1),
        ],
    )

    sort_calls = []
    real_sort = ml.sort_fragments_by_candidate

    def spy_sort(path, buckets=64, tmp_dir=None):
        sort_calls.append((str(path), tmp_dir))
        return real_sort(path, buckets=buckets, tmp_dir=tmp_dir)

    monkeypatch.setattr(ml, "sort_fragments_by_candidate", spy_sort)

    # Case 1: Interleave fast path (0 calls to sort_fragments_by_candidate).
    wd1 = tmp_path / "wd1"
    op1, of1 = tmp_path / "out1_prec.parquet", tmp_path / "out1_frag.parquet"
    args1 = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pp),
        "--predicted-fragments", str(fp_sorted),
        "--out-precursors", str(op1),
        "--out-fragments", str(of1),
        "--min-emp-fragments", "2",
        "--empirical-only", "drop",
        "--work-dir", str(wd1),
    ])
    ml.run_merge(args1, log=lambda *_: None)
    assert sort_calls == [], f"expected zero external sorts, got {sort_calls}"
    assert_library_load_invariants(op1, of1, require_both_labels=True, check_string_type=True)
    ref_table = pq.read_table(str(of1))
    # Verify exact within-candidate order of straddling cid=0 (base_mz 200..250).
    p1 = read_columns(op1)
    cid0 = next(int(c) for c, pf, lab in zip(p1["candidate_id"], p1["peptidoform"], p1["label"]) if pf == "PEPTIDEK" and lab == "target")
    f1 = read_columns(of1)
    assert [float(m) for c, m in zip(f1["candidate_id"], f1["mz"]) if int(c) == cid0] == [200.0 + k * 10.0 for k in range(6)]

    # Case 2: Unsorted across RGs -> fallback sort with tmp_dir == str(work_dir).
    fp_unsorted = tmp_path / "pred_tie_unsorted_frag.parquet"
    _write_multi_rg_fragments(fp_unsorted, list(reversed(rgs_sorted)))
    sort_calls.clear()
    wd2 = tmp_path / "wd2"
    op2, of2 = tmp_path / "out2_prec.parquet", tmp_path / "out2_frag.parquet"
    args2 = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pp),
        "--predicted-fragments", str(fp_unsorted),
        "--out-precursors", str(op2),
        "--out-fragments", str(of2),
        "--min-emp-fragments", "2",
        "--empirical-only", "drop",
        "--work-dir", str(wd2),
    ])
    ml.run_merge(args2, log=lambda *_: None)
    assert len(sort_calls) == 1 and sort_calls[0][1] == str(wd2)
    assert_library_load_invariants(op2, of2, require_both_labels=True, check_string_type=True)
    assert pq.read_table(str(of2)).num_rows == ref_table.num_rows

    # Case 3: Lying footer (RG mins/maxs appear monotonic, RG0 internally disordered [0, 1, 0, 1]).
    fp_lying = tmp_path / "pred_tie_lying_frag.parquet"
    rg0_lying = [all_frags[0], all_frags[6], all_frags[1], all_frags[7]]  # cids [0, 1, 0, 1]
    rg1_rest = all_frags[2:6] + all_frags[8:12]
    _write_multi_rg_fragments(fp_lying, [rg0_lying, rg1_rest, *rgs_sorted[2:]])
    sort_calls.clear()
    wd3 = tmp_path / "wd3"
    op3, of3 = tmp_path / "out3_prec.parquet", tmp_path / "out3_frag.parquet"
    args3 = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pp),
        "--predicted-fragments", str(fp_lying),
        "--out-precursors", str(op3),
        "--out-fragments", str(of3),
        "--min-emp-fragments", "2",
        "--empirical-only", "drop",
        "--work-dir", str(wd3),
    ])
    ml.run_merge(args3, log=lambda *_: None)
    assert len(sort_calls) == 1 and sort_calls[0][1] == str(wd3)
    assert_library_load_invariants(op3, of3, require_both_labels=True, check_string_type=True)
    assert pq.read_table(str(of3)).num_rows == ref_table.num_rows


def test_merge_libraries_ps47_memory_shedding_and_vectorized_frag_mz(tmp_path, monkeypatch):
    import gc
    import weakref

    ml = _load_mod("merge_libraries.py")

    # 1. _default_threads() respects physical_cores().
    monkeypatch.setattr(ml, "physical_cores", lambda: (6, "mock"))
    assert ml._default_threads() == 6
    parsed = ml.build_parser().parse_args([
        "--empirical-precursors", "a",
        "--empirical-fragments", "b",
        "--predicted-precursors", "c",
        "--predicted-fragments", "d",
        "--out-precursors", "e",
        "--out-fragments", "f",
    ])
    assert parsed.threads == 6

    # 2. Pre-spawn memory shedding + SPILL_FRAG_THRESHOLD round-trip.
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            ("PEPTIDEK", 2, [("y", 1, 1, 1.0), ("y", 2, 1, 0.7), ("b", 2, 1, 0.5)]),
            ("NEWPEPK", 2, [("y", 1, 1, 1.0), ("y", 2, 1, 0.6), ("b", 2, 1, 0.4)]),
        ],
        include_decoy=False,
    )
    monkeypatch.setattr(ml, "SPILL_FRAG_THRESHOLD", 1)

    real_load = ml.load_precursor_table
    load_calls = []
    pred_ref = None

    def spy_load(path, what):
        nonlocal pred_ref
        df = real_load(path, what)
        load_calls.append((str(path), what))
        if what == "predicted" and pred_ref is None:
            pred_ref = weakref.ref(df)
        return df

    monkeypatch.setattr(ml, "load_precursor_table", spy_load)

    def fake_predict(decoys_meta, work_dir, args, log=print):
        gc.collect()
        assert pred_ref is not None and pred_ref() is None, "pred_all was still alive during child spawn"
        out = {}
        for rid, pf in zip(decoys_meta["req_id"], decoys_meta["peptidoform"]):
            toks = ml.mrd.parse(pf)
            nt = ml.mrd.nterm(pf)
            out[int(rid)] = pd.DataFrame([
                {
                    "mz": ml.mrd.frag_mz(toks, "y", o, 1, nt),
                    "predicted_intensity": np.float32(inten),
                    "name": f"y{o}",
                    "ion_type": "y",
                    "ordinal": np.int32(o),
                    "frag_charge": np.int32(1),
                }
                for o, inten in ((1, 1.0), (2, 0.7), (3, 0.5))
                if o < len(toks)
            ])
        return ml.FragmentCSR.from_df_dict(out)

    monkeypatch.setattr(ml, "predict_extra_decoys", fake_predict)
    wd = tmp_path / "wd_shed"
    op, of = tmp_path / "shed_prec.parquet", tmp_path / "shed_frag.parquet"
    args = ml.build_parser().parse_args([
        "--empirical-precursors", str(ep),
        "--empirical-fragments", str(ef),
        "--predicted-precursors", str(pred_p),
        "--predicted-fragments", str(pred_f),
        "--out-precursors", str(op),
        "--out-fragments", str(of),
        "--min-emp-fragments", "2",
        "--empirical-only", "keep",
        "--decoy-predictor", "peptdeep",
        "--work-dir", str(wd),
    ])
    summary = ml.run_merge(args, log=lambda *_: None)
    assert summary["empirical_only_kept"] == 1
    assert sum(1 for _, w in load_calls if w == "predicted") == 2
    assert sum(1 for _, w in load_calls if w == "empirical") == 2
    assert not list(wd.glob("spill_*"))
    assert_library_load_invariants(op, of, require_both_labels=True, check_string_type=True)

    # 3. Vectorized predict_extra_decoys m/z parity vs scalar mrd.frag_mz.
    monkeypatch.undo()
    monkeypatch.setattr(ml, "MEM_FRAG_BATCH", 5)

    def fake_worker(cmd, log=print):
        out_pq = cmd[3]
        worker_rows = [
            # Unsorted req_ids, variable lengths, mods, b/y z=1/2, invalid ion 'a', ord 0 / L, zero intensity.
            (30, "y", 1, 1, 0.8),
            (30, "b", 2, 2, 0.4),
            (30, "a", 1, 1, 0.9),
            (30, "y", 0, 1, 0.9),
            (30, "y", 99, 1, 0.9),
            (30, "y", 2, 1, 0.0),
            (10, "y", 2, 1, 1.0),
            (10, "b", 1, 1, 0.5),
            (20, "y", 3, 2, 2.0),
            (20, "b", 2, 1, 1.0),
        ]
        pq.write_table(pa.table({
            "id": pa.array([r[0] for r in worker_rows], pa.uint32()),
            "ion_type": pa.array([r[1] for r in worker_rows], pa.string()),
            "ordinal": pa.array([r[2] for r in worker_rows], pa.int32()),
            "frag_charge": pa.array([r[3] for r in worker_rows], pa.int32()),
            "intensity": pa.array([r[4] for r in worker_rows], pa.float32()),
        }), out_pq)

    monkeypatch.setattr(ml, "_run_cmd", fake_worker)
    meta = pd.DataFrame({
        "req_id": [30, 10, 20],
        "peptidoform": [
            "DECOY_[Acetyl]-M[Oxidation]C[Carbamidomethyl]K",
            "DECOY_PEPTK",
            "DECOY_EDITPEPK",
        ],
        "charge": [2, 2, 2],
        "precursor_mz": [350.0, 300.0, 464.7],
        "mz_placeholder": [200.0, 200.0, 200.0],
    })
    p_args = ml.build_parser().parse_args([
        "--empirical-precursors", "a",
        "--empirical-fragments", "b",
        "--predicted-precursors", "c",
        "--predicted-fragments", "d",
        "--out-precursors", "e",
        "--out-fragments", "f",
        "--decoy-predictor", "peptdeep",
        "--peptdeep-python", sys.executable,
        "--fragment-mz-min", "100.0",
        "--fragment-mz-max", "1000.0",
    ])
    csr = ml.predict_extra_decoys(meta, str(tmp_path / "wd_vec"), p_args, log=lambda *_: None)
    assert csr.cids.tolist() == [10, 20, 30]
    pf_by_id = dict(zip(meta["req_id"], meta["peptidoform"]))
    for rid in (10, 20, 30):
        df = csr.to_dataframe(rid)
        assert not df.empty
        assert np.isclose(float(df["predicted_intensity"].max()), 1.0, atol=1e-6)
        toks = ml.mrd.parse(pf_by_id[rid])
        nt = ml.mrd.nterm(pf_by_id[rid])
        for _, row in df.iterrows():
            want_mz = ml.mrd.frag_mz(toks, row["ion_type"], int(row["ordinal"]), int(row["frag_charge"]), nt)
            assert np.isclose(float(row["mz"]), want_mz, atol=1e-12, rtol=0.0)
            assert 100.0 <= float(row["mz"]) <= 1000.0
