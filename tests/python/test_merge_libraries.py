"""Contract tests for `scripts/merge_libraries.py` (hybrid empirical + predicted MS2)."""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import (
    SCRIPTS,
    assert_library_load_invariants,
    assert_string_columns_utf8,
    fragment_mz,
    library_im,
    parse_proforma,
    precursor_mz,
    read_columns,
    reverse_keep_cterm,
    run_worker,
    run_worker_ok,
    stripped,
)
from test_decoy_builders import _with_annotation_columns, _write_target_library
from test_predict_decoys import _fake_prediction


def _load():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "mumdia_merge_libraries", SCRIPTS / "merge_libraries.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_predicted_with_decoys(directory, extra_frag_fn=None, with_annotations=True):
    """Build a MuMDIA predicted target+decoy library (via make_reverse_decoys + fake prediction)."""
    tgt = _write_target_library(directory)
    if with_annotations:
        tgt = _with_annotation_columns(tgt, directory / "ann")
    rp, rf = directory / "rev_prec.parquet", directory / "rev_frag.parquet"
    run_worker_ok("make_reverse_decoys.py", tgt["prec"], tgt["frag"], rp, rf)

    if extra_frag_fn is None:
        pp, pf, _ = _fake_prediction(rp, directory)
    else:
        pp, pf = extra_frag_fn(rp, directory)

    out_p, out_f = directory / "pred_full_prec.parquet", directory / "pred_full_frag.parquet"
    run_worker_ok("predict_decoys.py", "merge", rp, rf, pp, pf, out_p, out_f)
    return out_p, out_f


def _mixed_charge_fake_prediction(rev_prec, directory):
    """6 predicted fragments per decoy (3x z=1, 3x z=2) so charge-aware trimming is testable."""
    prec = read_columns(rev_prec)
    rows = [
        (pf[6:], z, parse_proforma(pf[6:]))
        for pf, z, lab in zip(prec["peptidoform"], prec["charge"], prec["label"])
        if lab == "decoy"
    ]
    pp = pa.table(
        {
            "candidate_id": pa.array(range(len(rows)), pa.uint32()),
            "peptidoform": pa.array([r[0] for r in rows], pa.string()),
            "charge": pa.array([r[1] for r in rows], pa.int32()),
        }
    )
    frags = [
        ("y", 1, 1, 0.9),
        ("y", 2, 1, 0.7),
        ("b", 2, 1, 0.4),
        ("y", 3, 2, 0.8),
        ("b", 3, 2, 0.5),
        ("y", 2, 2, 0.2),
    ]
    cid_col, mz_col, int_col, nm_col, ion_col, ord_col, fz_col = [], [], [], [], [], [], []
    for i, (_, _, toks) in enumerate(rows):
        for ion, ordinal, fz, inten in frags:
            if ordinal >= len(toks):
                ordinal = 1
            cid_col.append(i)
            mz_col.append(fragment_mz(toks, ion, ordinal, fz))
            int_col.append(inten)
            nm_col.append(f"{ion}{ordinal}^{fz}" if fz > 1 else f"{ion}{ordinal}")
            ion_col.append(ion)
            ord_col.append(ordinal)
            fz_col.append(fz)
    frag = pa.table(
        {
            "candidate_id": pa.array(cid_col, pa.uint32()),
            "mz": pa.array(mz_col, pa.float64()),
            "predicted_intensity": pa.array(int_col, pa.float32()),
            "name": pa.array(nm_col, pa.string()),
            "ion_type": pa.array(ion_col, pa.string()),
            "ordinal": pa.array(ord_col, pa.int32()),
            "frag_charge": pa.array(fz_col, pa.int32()),
            "cardinality": pa.array([1] * len(cid_col), pa.int32()),
        }
    )
    p, f = directory / "fake_pred_prec.parquet", directory / "fake_pred_frag.parquet"
    pq.write_table(pp, str(p))
    pq.write_table(frag, str(f))
    return p, f


def _write_empirical_lib(directory, entries, name="emp", include_decoy=True):
    """Write a synthetic empirical MuMDIA library: `entries = [(pform, z, frags_list)]`
    where `frags_list = [(ion, ordinal, fz, inten), ...]`.
    """
    rows = []
    for i, (pf, z, frs) in enumerate(entries):
        toks = parse_proforma(pf)
        rows.append((pf, z, toks, precursor_mz(toks, z), 25.0 + i * 10.0, 0.99, frs))
    if include_decoy:
        dtoks = parse_proforma("KEDITPEP")
        rows.append(
            (
                "DECOY_KEDITPEP",
                2,
                dtoks,
                precursor_mz(dtoks, 2),
                1.0,
                0.75,
                [("y", 2, 1, 1.0), ("b", 2, 1, 0.5)],
            )
        )
    rows.sort(key=lambda r: r[3])

    prec = pa.table(
        {
            "candidate_id": pa.array(range(len(rows)), pa.uint32()),
            "peptidoform_id": pa.array(range(len(rows)), pa.uint32()),
            "base_peptide_id": pa.array(range(len(rows)), pa.uint32()),
            "peptidoform": pa.array([r[0] for r in rows], pa.string()),
            "charge": pa.array([r[1] for r in rows], pa.int32()),
            "precursor_mz": pa.array([r[3] for r in rows], pa.float64()),
            "predicted_irt": pa.array([r[4] for r in rows], pa.float32()),
            "predicted_im": pa.array([r[5] for r in rows], pa.float64()),
            "label": pa.array(
                ["decoy" if r[0].startswith("DECOY_") else "target" for r in rows], pa.string()
            ),
            "protein": pa.array(["EMP_" + r[0] for r in rows], pa.string()),
            "n_fragments": pa.array([len(r[6]) for r in rows], pa.int32()),
        }
    )

    cols = {
        k: []
        for k in (
            "candidate_id",
            "mz",
            "predicted_intensity",
            "name",
            "ion_type",
            "ordinal",
            "frag_charge",
            "cardinality",
        )
    }
    for cid, r in enumerate(rows):
        for ion, ordinal, fz, inten in r[6]:
            cols["candidate_id"].append(cid)
            cols["mz"].append(fragment_mz(r[2], ion, ordinal, fz))
            cols["predicted_intensity"].append(inten)
            cols["name"].append(f"{ion}{ordinal}^{fz}" if fz > 1 else f"{ion}{ordinal}")
            cols["ion_type"].append(ion)
            cols["ordinal"].append(ordinal)
            cols["frag_charge"].append(fz)
            cols["cardinality"].append(99)

    frag = pa.table(
        {
            "candidate_id": pa.array(cols["candidate_id"], pa.uint32()),
            "mz": pa.array(cols["mz"], pa.float64()),
            "predicted_intensity": pa.array(cols["predicted_intensity"], pa.float32()),
            "name": pa.array(cols["name"], pa.string()),
            "ion_type": pa.array(cols["ion_type"], pa.string()),
            "ordinal": pa.array(cols["ordinal"], pa.int32()),
            "frag_charge": pa.array(cols["frag_charge"], pa.int32()),
            "cardinality": pa.array(cols["cardinality"], pa.int32()),
        }
    )
    ep, ef = directory / f"{name}_prec.parquet", directory / f"{name}_frag.parquet"
    pq.write_table(prec, str(ep))
    pq.write_table(frag, str(ef))
    return ep, ef


def _fragments_by_key(prec_path, frag_path):
    p = read_columns(prec_path)
    f = read_columns(frag_path)
    by_cid = {}
    for cid, it, o, fz, inten in zip(
        f["candidate_id"],
        f["ion_type"],
        f["ordinal"],
        f["frag_charge"],
        f["predicted_intensity"],
    ):
        by_cid.setdefault(int(cid), []).append((str(it), int(o), int(fz), round(float(inten), 4)))
    out = {}
    for i in range(len(p["candidate_id"])):
        cid = int(p["candidate_id"][i])
        row = {k: p[k][i] for k in p}
        row["frags"] = sorted(by_cid[cid])
        out[(str(row["peptidoform"]), int(row["charge"]), str(row["label"]))] = row
    return out


def test_shared_replacement_reuses_and_trims_decoys_with_warnings(tmp_path):
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    pred_cols = read_columns(pred_p)
    pred_by_pf = {
        (pf, int(z), lab): (float(irt), None if im is None else float(im), prot)
        for pf, z, lab, irt, im, prot in zip(
            pred_cols["peptidoform"],
            pred_cols["charge"],
            pred_cols["label"],
            pred_cols["predicted_irt"],
            pred_cols["predicted_im"],
            pred_cols["protein"],
        )
    }

    # Two shared entries + one empirical-only entry (dropped by default).
    # Include unnormalized intensities and a charge-2 fragment + invalid/zero/a-ion rows to test filtering.
    emp_frags_1 = [
        ("y", 2, 1, 200.0),
        ("b", 2, 1, 50.0),
        ("y", 3, 2, 100.0),
        ("a", 1, 1, 500.0),  # stripped: non-b/y
        ("y", 4, 1, 0.0),    # stripped: zero intensity
    ]
    emp_frags_2 = [("y", 1, 1, 10.0), ("b", 2, 1, 4.0)]
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            ("PEPTIDEK", 2, emp_frags_1),
            ("SC[Carbamidomethyl]ENICK", 2, emp_frags_2),
            ("AEWVALYK", 2, [("y", 2, 1, 1.0), ("b", 2, 1, 0.5)]),
        ],
    )

    out_p, out_f = tmp_path / "merged_prec.parquet", tmp_path / "merged_frag.parquet"
    summary_p = tmp_path / "summary.json"
    out, err = run_worker_ok(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        pred_p,
        "--predicted-fragments",
        pred_f,
        "--out-precursors",
        out_p,
        "--out-fragments",
        out_f,
        "--min-emp-fragments",
        "2",
        "--summary",
        summary_p,
    )

    assert_library_load_invariants(out_p, out_f, require_both_labels=True, check_string_type=True)
    assert_string_columns_utf8(out_p)
    assert "WARNING (FDR):" in err and "WARNING (RT):" in err

    s = json.loads(summary_p.read_text())
    assert s["shared_admitted"] == 2
    assert s["empirical_only_candidates"] == 1
    assert s["empirical_only_kept"] == 0
    assert s["targets_with_empirical_spectrum"] == 2
    assert s["targets_with_predicted_spectrum"] == 6
    assert len(s["warnings"]) == 2
    assert s["cosine_emp_vs_pred"]["count"] == 2

    rows = _fragments_by_key(out_p, out_f)
    # Empirical-only entry and empirical decoy were dropped.
    assert ("AEWVALYK", 2, "target") not in rows
    assert ("DECOY_KEDITPEP", 2, "decoy") not in rows

    # Shared PEPTIDEK/2 took empirical MS2 (normalized 0.25, 0.5, 1.0), kept predicted protein/RT/IM.
    pt = rows[("PEPTIDEK", 2, "target")]
    assert pt["library_tier"] == 0
    assert pt["n_fragments"] == 3
    assert sorted(f[3] for f in pt["frags"]) == [0.25, 0.5, 1.0]
    p_irt, p_im, p_prot = pred_by_pf[("PEPTIDEK", 2, "target")]
    assert pt["predicted_irt"] == pytest.approx(p_irt)
    assert pt["predicted_im"] == pytest.approx(p_im)
    assert pt["protein"] == p_prot

    # Its paired decoy was reused (not rebuilt) and trimmed to 2x z=1 + 1x z=2 (total 3).
    pd_row = rows[("DECOY_EDITPEPK", 2, "decoy")]
    assert pd_row["library_tier"] == 0
    assert pd_row["n_fragments"] == 3
    assert pd_row["peptidoform_id"] == pt["peptidoform_id"]
    assert pd_row["base_peptide_id"] == pt["base_peptide_id"]
    assert pd_row["predicted_irt"] == pytest.approx(pt["predicted_irt"])
    assert pd_row["predicted_im"] == pytest.approx(pt["predicted_im"])
    assert sum(1 for f in pd_row["frags"] if f[2] == 1) == 2
    assert sum(1 for f in pd_row["frags"] if f[2] == 2) == 1
    assert max(f[3] for f in pd_row["frags"]) == pytest.approx(1.0)

    # Predicted-only PEPTIDEK/3 remained untouched in Tier 1 with all 6 predicted fragments.
    p3_t = rows[("PEPTIDEK", 3, "target")]
    p3_d = rows[("DECOY_EDITPEPK", 3, "decoy")]
    assert p3_t["library_tier"] == 1 and p3_d["library_tier"] == 1
    assert p3_d["n_fragments"] == 6


def test_fasta_built_library_pairing_with_distinct_decoy_peptidoform_ids(tmp_path):
    """FASTA-built libraries (`mumdia predict-frag`) give every decoy a distinct `peptidoform_id`;
    merge_libraries must still pair via `(base_peptide_id, charge, mod_composition)`.
    """
    pairs = [
        ("M[Oxidation]PEPC[Carbamidomethyl]IDEK", "DECOY_M[Oxidation]KEDIC[Carbamidomethyl]PEP", 2, 0),
        ("MPEPC[Carbamidomethyl]M[Oxidation]DEK", "DECOY_MKEDM[Oxidation]C[Carbamidomethyl]PEP", 2, 0),
        ("SAMPLER", "DECOY_ELPMASR", 2, 1),
    ]
    p_rows = []
    f_cols = {k: [] for k in ("candidate_id", "mz", "predicted_intensity", "name", "ion_type", "ordinal", "frag_charge", "cardinality")}
    for pf, dpf, z, bid in pairs:
        toks_t = parse_proforma(pf)
        mz = precursor_mz(toks_t, z)
        p_rows.append((pf, z, bid, mz, "target", f"PROT{bid}"))
        p_rows.append((dpf, z, bid, mz, "decoy", f"DECOY_PROT{bid}"))

    p_rows.sort(key=lambda r: (r[3], 0 if r[4] == "target" else 1))
    prec = pa.table(
        {
            "candidate_id": pa.array(range(len(p_rows)), pa.uint32()),
            # Deliberately unique per row, mimicking `mumdia predict-frag`!
            "peptidoform_id": pa.array(range(len(p_rows)), pa.uint32()),
            "base_peptide_id": pa.array([r[2] for r in p_rows], pa.uint32()),
            "peptidoform": pa.array([r[0] for r in p_rows], pa.string()),
            "charge": pa.array([r[1] for r in p_rows], pa.int32()),
            "precursor_mz": pa.array([r[3] for r in p_rows], pa.float64()),
            "predicted_irt": pa.array([10.0 * r[2] for r in p_rows], pa.float32()),
            "label": pa.array([r[4] for r in p_rows], pa.string()),
            "protein": pa.array([r[5] for r in p_rows], pa.string()),
            "n_fragments": pa.array([4] * len(p_rows), pa.int32()),
        }
    )
    for cid, r in enumerate(p_rows):
        toks = parse_proforma(r[0][6:] if r[4] == "decoy" else r[0])
        for ord_i, inten in ((1, 1.0), (2, 0.8), (3, 0.6), (4, 0.4)):
            f_cols["candidate_id"].append(cid)
            f_cols["mz"].append(fragment_mz(toks, "y", ord_i, 1))
            f_cols["predicted_intensity"].append(inten)
            f_cols["name"].append(f"y{ord_i}")
            f_cols["ion_type"].append("y")
            f_cols["ordinal"].append(ord_i)
            f_cols["frag_charge"].append(1)
            f_cols["cardinality"].append(1)
    frag = pa.table(
        {
            "candidate_id": pa.array(f_cols["candidate_id"], pa.uint32()),
            "mz": pa.array(f_cols["mz"], pa.float64()),
            "predicted_intensity": pa.array(f_cols["predicted_intensity"], pa.float32()),
            "name": pa.array(f_cols["name"], pa.string()),
            "ion_type": pa.array(f_cols["ion_type"], pa.string()),
            "ordinal": pa.array(f_cols["ordinal"], pa.int32()),
            "frag_charge": pa.array(f_cols["frag_charge"], pa.int32()),
            "cardinality": pa.array(f_cols["cardinality"], pa.int32()),
        }
    )
    pp, pf_path = tmp_path / "fasta_prec.parquet", tmp_path / "fasta_frag.parquet"
    pq.write_table(prec, str(pp))
    pq.write_table(frag, str(pf_path))

    ep, ef = _write_empirical_lib(
        tmp_path,
        [("MPEPC[Carbamidomethyl]M[Oxidation]DEK", 2, [("y", 1, 1, 1.0), ("b", 2, 1, 0.5)])],
        include_decoy=False,
    )
    op, of = tmp_path / "out_prec.parquet", tmp_path / "out_frag.parquet"
    run_worker_ok(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        pp,
        "--predicted-fragments",
        pf_path,
        "--out-precursors",
        op,
        "--out-fragments",
        of,
        "--min-emp-fragments",
        "2",
    )
    assert_library_load_invariants(op, of, require_both_labels=True, check_string_type=True)
    assert "predicted_im" not in pq.read_schema(str(op)).names
    rows = _fragments_by_key(op, of)
    phos_t = rows[("MPEPC[Carbamidomethyl]M[Oxidation]DEK", 2, "target")]
    phos_d = rows[("DECOY_MKEDM[Oxidation]C[Carbamidomethyl]PEP", 2, "decoy")]
    ox_t = rows[("M[Oxidation]PEPC[Carbamidomethyl]IDEK", 2, "target")]
    ox_d = rows[("DECOY_M[Oxidation]KEDIC[Carbamidomethyl]PEP", 2, "decoy")]
    # Phospho pair replaced & trimmed to 2; Oxidation modform stayed predicted with 4 fragments.
    assert phos_t["library_tier"] == 0 and phos_d["library_tier"] == 0
    assert phos_d["n_fragments"] == 2
    assert phos_t["peptidoform_id"] == phos_d["peptidoform_id"]
    assert ox_t["library_tier"] == 1 and ox_d["library_tier"] == 1
    assert ox_d["n_fragments"] == 4
    assert ox_t["peptidoform_id"] == ox_d["peptidoform_id"]


def test_min_emp_fragments_emp_report_and_min_pred_cosine_filters(tmp_path):
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    six_frags = [("y", 1, 1, 1.0), ("y", 2, 1, 0.8), ("b", 2, 1, 0.6), ("y", 3, 1, 0.4), ("b", 3, 1, 0.2), ("y", 4, 1, 0.1)]
    # PEPTIDEK/2: 6 frags, passes strict q and has identical top ions to predicted -> cos > 0.
    # SAMPLER/2: 6 frags, fails q cut (0.02 > 0.001).
    # SC[Carbamidomethyl]ENICK/2: only 3 frags < default 6 -> fails min_emp_fragments.
    # PEPTIDEK/3: 6 frags with orthogonal ions (b6/b5/b4/y5/b1/y1) so cosine vs y2/b2/y3(z2) is low.
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            ("PEPTIDEK", 2, six_frags),
            ("SAMPLER", 2, six_frags),
            ("SC[Carbamidomethyl]ENICK", 2, six_frags[:3]),
            ("PEPTIDEK", 3, [("b", 1, 1, 1.0), ("b", 4, 1, 0.9), ("b", 5, 1, 0.8), ("b", 6, 1, 0.7), ("y", 4, 1, 0.6), ("y", 5, 1, 0.5)]),
        ],
        include_decoy=False,
    )
    report = tmp_path / "emp_report.tsv"
    report.write_text(
        "Modified.Sequence\tPrecursor.Charge\tGlobal.Q.Value\n"
        "PEPTIDEK\t2\t0.0005\n"
        "SAMPLER\t2\t0.0200\n"
        "SC(UniMod:4)ENICK\t2\t0.0001\n"
        "PEPTIDEK\t3\t0.0001\n",
        encoding="utf-8",
    )

    op, of = tmp_path / "filtered_prec.parquet", tmp_path / "filtered_frag.parquet"
    sp = tmp_path / "filtered.json"
    run_worker_ok(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        pred_p,
        "--predicted-fragments",
        pred_f,
        "--out-precursors",
        op,
        "--out-fragments",
        of,
        "--emp-report",
        report,
        "--max-emp-q",
        "0.001",
        "--min-pred-cosine",
        "0.2",
        "--summary",
        sp,
    )
    assert_library_load_invariants(op, of, require_both_labels=True)
    s = json.loads(sp.read_text())
    assert s["rejected_report_q"] == 1
    assert s["rejected_min_fragments"] == 1
    assert s["rejected_pred_cosine"] == 1
    assert s["targets_with_empirical_spectrum"] == 1

    rows = _fragments_by_key(op, of)
    assert rows[("PEPTIDEK", 2, "target")]["library_tier"] == 0
    assert rows[("SAMPLER", 2, "target")]["library_tier"] == 1
    assert rows[("SC[Carbamidomethyl]ENICK", 2, "target")]["library_tier"] == 1
    assert rows[("PEPTIDEK", 3, "target")]["library_tier"] == 1


@pytest.mark.parametrize("fmt", ["parquet", "tsv"])
def test_empirical_diann_parquet_and_tsv_inputs(tmp_path, fmt):
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    toks = parse_proforma("SC[Carbamidomethyl]ENICK")
    pmz = precursor_mz(toks, 2)
    rows = []
    for k, it in ((1, "y"), (2, "y"), (3, "y"), (2, "b"), (3, "b"), (4, "y")):
        rows.append(
            {
                "Mod": "_SC[UniMod:4]ENICK_" if fmt == "tsv" else "SC(UniMod:4)ENICK",
                "Strip": "SCENICK",
                "Z": 2,
                "PMZ": pmz,
                "RT": 42.5,
                "FMZ": fragment_mz(toks, it, k, 1),
                "Int": 100.0 / k,
                "Type": it,
                "Num": k,
                "FZ": 1,
                "Prot": "ENO1_YEAST",
            }
        )

    if fmt == "parquet":
        dpath = tmp_path / "diann.parquet"
        tbl = pa.table(
            {
                "Modified.Sequence": pa.array([r["Mod"] for r in rows], pa.string()),
                "Stripped.Sequence": pa.array([r["Strip"] for r in rows], pa.string()),
                "Precursor.Charge": pa.array([r["Z"] for r in rows], pa.int32()),
                "Precursor.Mz": pa.array([r["PMZ"] for r in rows], pa.float64()),
                "RT": pa.array([r["RT"] for r in rows], pa.float32()),
                "Product.Mz": pa.array([r["FMZ"] for r in rows], pa.float64()),
                "Relative.Intensity": pa.array([r["Int"] for r in rows], pa.float32()),
                "Fragment.Type": pa.array([r["Type"] for r in rows], pa.string()),
                "Fragment.Series.Number": pa.array([r["Num"] for r in rows], pa.int32()),
                "Fragment.Charge": pa.array([r["FZ"] for r in rows], pa.int32()),
                "Protein.Names": pa.array([r["Prot"] for r in rows], pa.string()),
            }
        )
        pq.write_table(tbl, str(dpath))
    else:
        dpath = tmp_path / "diann.tsv"
        lines = [
            "ModifiedPeptideSequence\tStrippedPeptideSequence\tPrecursorCharge\tPrecursorMz\t"
            "NormalizedRetentionTime\tProductMz\tLibraryIntensity\tFragmentType\t"
            "FragmentNumber\tFragmentCharge\tProteinName"
        ]
        for r in rows:
            lines.append(
                f"{r['Mod']}\t{r['Strip']}\t{r['Z']}\t{r['PMZ']}\t{r['RT']}\t"
                f"{r['FMZ']}\t{r['Int']}\t{r['Type']}\t{r['Num']}\t{r['FZ']}\t{r['Prot']}"
            )
        dpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    op, of = tmp_path / f"out_{fmt}_prec.parquet", tmp_path / f"out_{fmt}_frag.parquet"
    run_worker_ok(
        "merge_libraries.py",
        "--empirical-diann",
        dpath,
        "--predicted-precursors",
        pred_p,
        "--predicted-fragments",
        pred_f,
        "--out-precursors",
        op,
        "--out-fragments",
        of,
    )
    assert_library_load_invariants(op, of, require_both_labels=True)
    res = _fragments_by_key(op, of)
    assert res[("SC[Carbamidomethyl]ENICK", 2, "target")]["library_tier"] == 0
    assert res[("PEPTIDEK", 2, "target")]["library_tier"] == 1


def test_empirical_only_keep_requires_predictor_and_resolves_il_collisions(tmp_path, monkeypatch):
    pred_p, pred_f = _write_predicted_with_decoys(
        tmp_path, extra_frag_fn=_mixed_charge_fake_prediction
    )
    # PEPTIDEK's reverse decoy (keeping C-term K fixed) is `DECOY_EDITPEPK`; replace I->L (`EDLTPEPK`)
    # and pass `EDLTPEPK` as an empirical-only target! That forces both empirical-only decoy
    # creation (colliding against PEPTIDEK too) AND collision re-scrambling of PEPTIDEK/2 and /3's decoys!
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            ("EDLTPEPK", 2, [("y", 1, 1, 1.0), ("b", 2, 1, 0.5)]),
            ("NEWPEPK", 2, [("y", 1, 1, 1.0), ("y", 2, 1, 0.4), ("b", 2, 1, 0.3)]),
        ],
        include_decoy=False,
    )

    op, of = tmp_path / "eok_prec.parquet", tmp_path / "eok_frag.parquet"
    rc, _, err = run_worker(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        pred_p,
        "--predicted-fragments",
        pred_f,
        "--out-precursors",
        op,
        "--out-fragments",
        of,
        "--empirical-only",
        "keep",
    )
    assert rc != 0 and "--decoy-predictor" in err

    # With monkeypatched predict_extra_decoys: verifies decoy prediction only touches the new/colliding entries.
    m = _load()
    called_req_ids = []

    def fake_predict_extra(decoys_meta, work_dir, args, log=print):
        import pandas as pd

        out = {}
        for rid, pf in zip(decoys_meta["req_id"], decoys_meta["peptidoform"]):
            called_req_ids.append(pf)
            toks = m.mrd.parse(pf)
            nt = m.mrd.nterm(pf)
            rows = []
            for o, inten in ((1, 1.0), (2, 0.8), (3, 0.5)):
                if o >= len(toks):
                    continue
                rows.append(
                    {
                        "mz": m.mrd.frag_mz(toks, "y", o, 1, nt),
                        "predicted_intensity": np.float32(inten),
                        "name": f"y{o}",
                        "ion_type": "y",
                        "ordinal": np.int32(o),
                        "frag_charge": np.int32(1),
                    }
                )
            out[int(rid)] = pd.DataFrame(rows)
        return out

    monkeypatch.setattr(m, "predict_extra_decoys", fake_predict_extra)
    args = m.build_parser().parse_args(
        [
            "--empirical-precursors",
            str(ep),
            "--empirical-fragments",
            str(ef),
            "--predicted-precursors",
            str(pred_p),
            "--predicted-fragments",
            str(pred_f),
            "--out-precursors",
            str(op),
            "--out-fragments",
            str(of),
            "--min-emp-fragments",
            "2",
            "--empirical-only",
            "keep",
            "--decoy-predictor",
            "peptdeep",
        ]
    )
    summary = m.run_merge(args)
    assert summary["empirical_only_kept"] == 2
    # Called for the 2 empirical-only entries + PEPTIDEK/2 & PEPTIDEK/3 colliding decoys (4 total).
    assert len(called_req_ids) == 4
    assert_library_load_invariants(op, of, require_both_labels=True, check_string_type=True)

    rows = _fragments_by_key(op, of)
    emp_new = rows[("EDLTPEPK", 2, "target")]
    assert ("DECOY_EDITPEPK", 2, "decoy") not in rows
    assert ("DECOY_EDITPEPK", 3, "decoy") not in rows
    assert emp_new["library_tier"] == 0
    assert emp_new["predicted_im"] is None or np.isnan(emp_new["predicted_im"])
    assert np.isfinite(emp_new["predicted_irt"])


def test_target_only_predicted_library_allows_empirical_only_keep_and_fasta_remap(tmp_path):
    tgt = _write_target_library(tmp_path)
    ep, ef = _write_empirical_lib(
        tmp_path,
        [
            ("PEPTIDEK", 2, [("y", 1, 1, 1.0), ("b", 2, 1, 0.5)]),
            ("VALNEWK", 2, [("y", 1, 1, 1.0), ("b", 2, 1, 0.4)]),
        ],
        include_decoy=False,
    )
    fasta = tmp_path / "sub.fasta"
    fasta.write_text(
        ">MYPROT_HUMAN\nMPEPTIDEKVALNEWK\n",
        encoding="utf-8",
    )
    op, of = tmp_path / "to_prec.parquet", tmp_path / "to_frag.parquet"
    run_worker_ok(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        tgt["prec"],
        "--predicted-fragments",
        tgt["frag"],
        "--out-precursors",
        op,
        "--out-fragments",
        of,
        "--min-emp-fragments",
        "2",
        "--empirical-only",
        "keep",
        "--fasta",
        fasta,
    )
    assert_library_load_invariants(op, of, require_both_labels=False, check_string_type=True)
    cols = read_columns(op)
    assert set(zip(cols["peptidoform"], cols["charge"])) == {
        ("PEPTIDEK", 2),
        ("PEPTIDEK", 3),
        ("VALNEWK", 2),
    }
    assert set(cols["protein"]) == {"MYPROT_HUMAN"}

    # --remap-cleavage-rule overrides --remap-enzyme cleanly.
    op2, of2 = tmp_path / "to2_prec.parquet", tmp_path / "to2_frag.parquet"
    run_worker_ok(
        "merge_libraries.py",
        "--empirical-precursors",
        ep,
        "--empirical-fragments",
        ef,
        "--predicted-precursors",
        tgt["prec"],
        "--predicted-fragments",
        tgt["frag"],
        "--out-precursors",
        op2,
        "--out-fragments",
        of2,
        "--min-emp-fragments",
        "2",
        "--empirical-only",
        "keep",
        "--fasta",
        fasta,
        "--remap-cleavage-rule",
        "K*,!KP",
    )
    assert_library_load_invariants(op2, of2, require_both_labels=False, check_string_type=True)
