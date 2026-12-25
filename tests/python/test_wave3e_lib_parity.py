"""Wave 3E parity and regression tests for PS-35..PS-40."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _lib_io as L  # noqa: E402
import import_diann_lib as IMP  # noqa: E402
import make_reverse_decoys as MRD  # noqa: E402
import predict_decoys as PRD  # noqa: E402
import remap_library as RL  # noqa: E402


def _diann_rows_for(
    peptides,
    *,
    include_im=False,
    include_proteins=True,
    frag_types=("b", "y"),
    ordinals=(1, 2),
    frag_charges=(1, 2),
    loss_type="noloss",
    decoy=0,
):
    rows = []
    for idx, (modseq, stripped, charge, pmz, rt, prot_id, prot_name, gene) in enumerate(peptides):
        for ftype in frag_types:
            for ord_k in ordinals:
                for fz in frag_charges:
                    row = {
                        "Modified.Sequence": modseq,
                        "Stripped.Sequence": stripped,
                        "Precursor.Charge": np.int32(charge),
                        "Precursor.Mz": float(pmz),
                        "RT": np.float32(rt),
                        "Product.Mz": float(150.0 + 37.5 * idx + 10.0 * ord_k + 0.5 * fz),
                        "Relative.Intensity": np.float32(0.25 + 0.1 * ord_k),
                        "Fragment.Type": ftype,
                        "Fragment.Series.Number": np.int32(ord_k),
                        "Fragment.Charge": np.int32(fz),
                        "Fragment.Loss.Type": loss_type,
                        "Decoy": np.int32(decoy),
                    }
                    if include_proteins:
                        row["Protein.Ids"] = prot_id
                        row["Protein.Names"] = prot_name
                        row["Genes"] = gene
                    if include_im:
                        row["IM"] = float(0.8 + 0.05 * idx) if idx % 2 == 0 else np.nan
                    rows.append(row)
    return rows


def _write_table_rgs(path, rows, rg_size):
    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, str(path), row_group_size=rg_size)
    return path


def _assert_monotonic_rgs(path):
    with pq.ParquetFile(str(path)) as pf:
        cid_idx = pf.schema_arrow.get_field_index("candidate_id")
        prev_max = None
        for i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(i)
            if rg.num_rows == 0:
                continue
            st = rg.column(cid_idx).statistics
            assert st is not None and st.has_min_max
            assert prev_max is None or int(prev_max) <= int(st.min)
            prev_max = int(st.max)
            cids = pf.read_row_group(i, columns=["candidate_id"]).column(0).to_numpy()
            if cids.size > 1:
                assert not np.any(cids[1:] < cids[:-1])


def _make_target_lib_for_mrd(prec_path, frag_path, targets, *, rg_size=10, unsorted_frag=False):
    """Build a valid target library whose fragment m/z match MRD's calculator exactly."""
    p_rows = []
    f_rows = []
    for cid, (pf_str, charge, pmz, prot) in enumerate(targets):
        toks = MRD.parse(pf_str)
        nt = MRD.nterm(pf_str)
        n_fr = 0
        for ion in ("b", "y"):
            for k in (1, 2):
                mz = MRD.frag_mz(toks, ion, k, 1, nt)
                f_rows.append({
                    "candidate_id": np.uint32(cid),
                    "mz": float(mz),
                    "predicted_intensity": np.float32(0.5 + 0.1 * k),
                    "name": f"{ion}{k}",
                    "ion_type": ion,
                    "ordinal": np.int32(k),
                    "frag_charge": np.int32(1),
                    "cardinality": np.int32(1),
                })
                n_fr += 1
        p_rows.append({
            "candidate_id": np.uint32(cid),
            "peptidoform_id": np.uint32(cid),
            "base_peptide_id": np.uint32(cid),
            "peptidoform": pf_str,
            "charge": np.int32(charge),
            "precursor_mz": float(pmz),
            "predicted_irt": np.float32(10.0 + cid),
            "label": "target",
            "protein": prot,
            "n_fragments": np.int32(n_fr),
        })
    if unsorted_frag:
        f_rows = list(reversed(f_rows))
    L.write_engine_parquet(pd.DataFrame(p_rows), prec_path)
    ftbl = pa.Table.from_pylist(f_rows, schema=L.FRAGMENT_SCHEMA)
    pq.write_table(ftbl, str(frag_path), row_group_size=rg_size)
    return prec_path, frag_path


# ---------------------------------------------------------------------------
# PS-35 + PS-37: import_diann_lib.py
# ---------------------------------------------------------------------------


def test_import_diann_filter_arrow_and_unkept_cache(monkeypatch, tmp_path):
    """Arrow pre-filter matches pandas 3 semantics for Decoy dtypes, Loss.Type (incl. None),
    mixed-case Fragment.Type (preserving raw case in `name` and lowercasing `ion_type`),
    `_UNKEPT_RE_CACHE` invalidation, UniMod:4 vs UniMod:44, and leading N-term UniMod:1."""
    for decoy_type in (pa.int32(), pa.uint8(), pa.bool_()):
        decoy_vals = [0, 1, 0, 0, 0, 0, 0, 0] if decoy_type != pa.bool_() else [False, True, False, False, False, False, False, False]
        tbl = pa.table({
            "Modified.Sequence": pa.array([
                "PEPTIDEK",
                "DECOYPK",
                "(UniMod:1)PEPTK",
                "AC(UniMod:4)K",
                "AC(UniMod:44)K",
                "LOSSHITK",
                "NULLOSSK",
                "ATYPEK",
            ], pa.string()),
            "Stripped.Sequence": pa.array([
                "PEPTIDEK", "DECOYPK", "PEPTK", "ACK", "ACK", "LOSSHITK", "NULLOSSK", "ATYPEK"
            ], pa.string()),
            "Precursor.Charge": pa.array([2] * 8, pa.int32()),
            "Fragment.Type": pa.array(["B", "b", "Y", "y", "b", "b", "y", "a"], pa.string()),
            "Fragment.Series.Number": pa.array([2, 2, 2, 2, 2, 2, 2, 2], pa.int32()),
            "Fragment.Charge": pa.array([1] * 8, pa.int32()),
            "Fragment.Loss.Type": pa.array(["NoLoss", "noloss", "", "none", "NAN", "H3PO4", None, "noloss"], pa.string()),
            "Decoy": pa.array(decoy_vals, decoy_type),
        })
        monkeypatch.setattr(IMP, "_KEPT_UNIMOD_IDS", ("1", "4"))
        n_term1 = {"seen": set(), "kept": set(), "dropped": {}}
        out1, sc1, uniq1, _, _ = IMP._filter_arrow_batch(tbl, False, n_term1)
        kept1 = [uniq1[i] for i in sc1]
        assert kept1 == ["PEPTIDEK", "(UniMod:1)PEPTK", "AC(UniMod:4)K"]
        assert n_term1["seen"] == {("(UniMod:1)PEPTK", 2)}
        assert n_term1["kept"] == {("(UniMod:1)PEPTK", 2)}
        assert n_term1["dropped"] == {"44": 1}

        # Change _KEPT_UNIMOD_IDS -> cache must invalidate immediately.
        monkeypatch.setattr(IMP, "_KEPT_UNIMOD_IDS", ("4", "44"))
        n_term2 = {"seen": set(), "kept": set(), "dropped": {}}
        out2, sc2, uniq2, _, _ = IMP._filter_arrow_batch(tbl, False, n_term2)
        kept2 = [uniq2[i] for i in sc2]
        assert kept2 == ["PEPTIDEK", "AC(UniMod:4)K", "AC(UniMod:44)K"]
        assert n_term2["seen"] == {("(UniMod:1)PEPTK", 2)}
        assert n_term2["kept"] == set()
        assert n_term2["dropped"] == {"1": 1}
        assert out1.num_rows == 3 and out2.num_rows == 3

    # End-to-end check: mixed-case Fragment.Type preserves "B2" in `name` while `ion_type` is "b".
    rows = _diann_rows_for(
        [("PEPTIDEK", "PEPTIDEK", 2, 500.0, 10.0, "P1", "A_HUMAN", "G1")],
        frag_types=("B", "Y"),
        ordinals=(2,),
        frag_charges=(1, 2),
    )
    inp = _write_table_rgs(tmp_path / "in.parquet", rows, rg_size=2)
    outp, outf = tmp_path / "p.parquet", tmp_path / "f.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(outp), str(outf)])
    IMP.main()
    ft = pq.read_table(outf)
    assert set(ft.column("name").to_pylist()) == {"B2", "B2^2", "Y2", "Y2^2"}
    assert set(ft.column("ion_type").to_pylist()) == {"b", "y"}

    # to_proforma fast path and UniMod:4 vs UniMod:44 + leading N-term.
    assert IMP.to_proforma("PEPTIDEK") == "PEPTIDEK"
    assert IMP.to_proforma("(UniMod:1)(UniMod:35)PEPK") == "[Acetyl]-[Oxidation]PEPK"
    assert IMP.to_proforma("C(UniMod:4)M(UniMod:35)K") == "C[Carbamidomethyl]M[Oxidation]K"
    assert IMP.to_proforma("(UniMod:999)AC(UniMod:999)K") == "(UniMod:999)AC(UniMod:999)K"


def test_import_diann_fragment_basic_sites_csr_parity(monkeypatch, tmp_path):
    """CSR `_fragment_basic_sites` matches scalar reference on empty, >100aa outlier, and
    clamped ordinals, and `--charge-by-basic-residues` works end-to-end."""
    assert IMP._fragment_basic_sites(pd.Series([], dtype=object), pd.Series([], dtype=object), pd.Series([], dtype=np.int32)).size == 0

    long_seq = "A" * 50 + "R" + "G" * 30 + "H" + "V" * 20 + "K" + "P" * 10  # 113 aa
    seqs = pd.Series([long_seq, long_seq, "RHK", "RHK", "AAA", "K" * 4])
    typs = pd.Series(["b", "y", "b", "y", "b", "y"])
    ks = pd.Series([60, 40, 2, 10, 5, 2], dtype=np.int32)
    got = IMP._fragment_basic_sites(seqs, typs, ks)
    exp = []
    for s, t, k in zip(seqs, typs, ks):
        k_c = min(int(k), len(s))
        sub = s[:k_c] if t == "b" else s[len(s) - k_c:]
        exp.append(sum(1 for ch in sub if ch in "RHK"))
    assert got.tolist() == exp

    rows = _diann_rows_for([
        ("AAAAK", "AAAAK", 2, 400.0, 5.0, "P1", "A_HUMAN", "G1"),  # 1 basic -> max prec z = 2
        ("AAAAA", "AAAAA", 3, 450.0, 6.0, "P2", "B_HUMAN", "G2"),  # 0 basic -> max prec z = 1 (dropped)
    ], frag_types=("b", "y"), ordinals=(1, 2), frag_charges=(1, 2))
    inp = _write_table_rgs(tmp_path / "basic.parquet", rows, rg_size=4)
    outp, outf = tmp_path / "p.parquet", tmp_path / "f.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(outp), str(outf), "--charge-by-basic-residues"])
    IMP.main()
    pt = pq.read_table(outp)
    ft = pq.read_table(outf)
    assert pt.column("peptidoform").to_pylist() == ["AAAAK"]
    # For AAAAK: b1=A (max z=1), b2=AA (max z=1), y1=K (max z=2), y2=AK (max z=2).
    assert sorted(ft.column("name").to_pylist()) == ["b1", "b2", "y1", "y1^2", "y2", "y2^2"]


def test_import_diann_trimmed_columns_and_direct_bucket_partition(monkeypatch, tmp_path):
    """Pass 1/2 read only required columns, direct partitioning runs when
    `n_frag_expected > SORT_TARGET_BUCKET_ROWS` without calling `sort_fragments_by_candidate`,
    and output matches reference row-for-row including 4D `predicted_im`."""
    peps = [
        ("PEPTIDEK", "PEPTIDEK", 2, 600.0, 15.0, "P1", "A_HUMAN", "GA"),
        ("ALVGRK", "ALVGRK", 2, 400.0, 10.0, "P2", "B_HUMAN", "GB"),
        ("M(UniMod:35)EPTK", "MEPTK", 2, 500.0, 12.0, "P3", "C_YEAST", "GC"),
        ("VGLPR", "VGLPR", 2, 450.0, 11.0, "P4", "D_ECOLI", "GD"),
    ]
    rows = _diann_rows_for(peps, include_im=True, ordinals=(1, 2, 3), frag_charges=(1, 2))
    inp = _write_table_rgs(tmp_path / "lib4d.parquet", rows, rg_size=5)

    # Reference run (small-table direct write + sort if needed).
    ref_p, ref_f = tmp_path / "ref_p.parquet", tmp_path / "ref_f.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(ref_p), str(ref_f)])
    IMP.main()

    # Spy on read_row_group columns and forbid sort_fragments_by_candidate under direct bucketing.
    col_calls = []
    real_pf = pq.ParquetFile

    class _SpyPF:
        def __init__(self, path, *args, **kwargs):
            self._inner = real_pf(path, *args, **kwargs)
            self._is_inp = str(path) == str(inp)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def read_row_group(self, i, columns=None, *args, **kwargs):
            if self._is_inp:
                col_calls.append((i, set(columns or ())))
            return self._inner.read_row_group(i, columns=columns, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", _SpyPF)
    monkeypatch.setattr(IMP, "SORT_TARGET_BUCKET_ROWS", 4)
    monkeypatch.setattr(
        IMP, "sort_fragments_by_candidate",
        lambda *a, **kw: pytest.fail("direct bucket partition must not call sort_fragments_by_candidate"),
    )

    out_p, out_f = tmp_path / "out_p.parquet", tmp_path / "out_f.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(out_p), str(out_f)])
    IMP.main()

    with real_pf(str(inp)) as _pf:
        n_rg = _pf.num_row_groups
    pass1_calls = col_calls[:n_rg]
    pass2_calls = col_calls[n_rg:]
    assert len(pass1_calls) == n_rg and len(pass2_calls) == n_rg
    for _, cols in pass1_calls:
        assert "Relative.Intensity" not in cols
        assert "Fragment.Series.Number" not in cols
        assert "Fragment.Charge" not in cols
    for _, cols in pass2_calls:
        for drop in ("Precursor.Mz", "RT", "IM", "Protein.Names", "Protein.Ids", "Genes", "Stripped.Sequence"):
            assert drop not in cols

    assert pq.read_table(out_p).equals(pq.read_table(ref_p))
    assert "predicted_im" in pq.read_schema(out_p).names
    assert pq.read_table(out_f).equals(pq.read_table(ref_f))
    _assert_monotonic_rgs(out_f)


def test_import_diann_inmemory_remap_fasta_matches_posthoc(monkeypatch, tmp_path):
    """In-memory `--remap-fasta` matches post-hoc `remap_files` for drop/keep, with/without
    `--annotations`, without protein columns, and across multi-RG split precursors, without
    re-reading `outp` afterwards."""
    fasta = tmp_path / "db.fasta"
    fasta.write_text(
        ">sp|P1|ONE_HUMAN Desc1 OS=Homo sapiens GN=G1\nGGPEPTIDEKGG\n"
        ">sp|P2|TWO_YEAST Desc2 OS=Saccharomyces cerevisiae GN=G2\nPEPTLDEK\n",
        encoding="utf-8",
    )
    peps = [
        ("PEPTIDEK", "PEPTIDEK", 2, 500.0, 10.0, "OLD1", "OLD_ONE", "OG1"),
        ("MISSINGK", "MISSINGK", 2, 420.0, 8.0, "OLD2", "OLD_TWO", "OG2"),
        ("PEPTIDEK", "PEPTIDEK", 2, 500.0, 10.0, "OLD1", "OLD_ONE", "OG1"),  # split across RG
    ]
    rows = _diann_rows_for(peps[:2], ordinals=(1, 2), frag_charges=(1,)) + _diann_rows_for(
        peps[2:], ordinals=(3,), frag_charges=(1,)
    )
    inp_prot = _write_table_rgs(tmp_path / "with_prot.parquet", rows, rg_size=4)
    rows_noprot = _diann_rows_for(peps[:2], include_proteins=False, ordinals=(1, 2), frag_charges=(1,))
    inp_noprot = _write_table_rgs(tmp_path / "no_prot.parquet", rows_noprot, rg_size=3)

    for unmapped in ("drop", "keep"):
        for src, tag in ((inp_prot, "prot"), (inp_noprot, "noprot")):
            # Reference: import without remap, then post-hoc remap_files.
            base_p, base_f = tmp_path / f"base_{unmapped}_{tag}_p.parquet", tmp_path / f"base_{unmapped}_{tag}_f.parquet"
            monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(src), str(base_p), str(base_f)])
            IMP.main()
            ref_p, ref_f = tmp_path / f"ref_{unmapped}_{tag}_p.parquet", tmp_path / f"ref_{unmapped}_{tag}_f.parquet"
            RL.remap_files(
                base_p, base_f, ref_p, ref_f, str(fasta),
                unmapped=unmapped, rule=RL.cleavage_rule("trypsin_p"), log=lambda *_: None,
            )

            # In-memory remap (forbid pd.read_parquet on outp).
            out_p, out_f = tmp_path / f"inmem_{unmapped}_{tag}_p.parquet", tmp_path / f"inmem_{unmapped}_{tag}_f.parquet"
            side = tmp_path / f"side_{unmapped}_{tag}.parquet"
            real_read_pq = pd.read_parquet

            def _guard_read_pq(path, *args, **kwargs):
                if os.path.abspath(str(path)) == os.path.abspath(str(out_p)):
                    raise AssertionError("in-memory --remap-fasta must not reload outp")
                return real_read_pq(path, *args, **kwargs)

            monkeypatch.setattr(pd, "read_parquet", _guard_read_pq)
            argv = [
                "import_diann_lib.py", str(src), str(out_p), str(out_f),
                "--remap-fasta", str(fasta), "--remap-unmapped", unmapped,
            ]
            if tag == "prot":
                argv += ["--annotations", str(side)]
            monkeypatch.setattr(sys, "argv", argv)
            IMP.main()
            monkeypatch.setattr(pd, "read_parquet", real_read_pq)

            assert pq.read_table(out_p).equals(pq.read_table(ref_p))
            assert pq.read_table(out_f).equals(pq.read_table(ref_f))
            if tag == "prot":
                ref_ann = L.annotation_table_from_precursors(pd.read_parquet(ref_p))
                got_side = L.read_protein_annotations(side)
                assert set(got_side) == set(ref_ann)
                for k, exp_row in ref_ann.items():
                    assert got_side[k]["description"] == ""
                    assert {c: got_side[k][c] for c in L.ANNOTATION_COLUMNS} == exp_row


def test_import_diann_pass2_missing_key_and_remap_drop_distinction(monkeypatch, tmp_path):
    """Unrecorded Pass-2 keys still raise RuntimeError even with --remap-fasta active."""
    peps = [
        ("PEPTIDEK", "PEPTIDEK", 2, 500.0, 10.0, "P1", "A_HUMAN", "G1"),
        ("MISSINGK", "MISSINGK", 2, 420.0, 8.0, "P2", "B_HUMAN", "G2"),
    ]
    rows = _diann_rows_for(peps, ordinals=(1,), frag_charges=(1,))
    inp = _write_table_rgs(tmp_path / "lib.parquet", rows, rg_size=4)
    fasta = tmp_path / "f.fasta"
    fasta.write_text(">P1\nPEPTIDEK\n", encoding="utf-8")

    # Normal remap drops MISSINGK silently.
    out_p, out_f = tmp_path / "p.parquet", tmp_path / "f.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(out_p), str(out_f), "--remap-fasta", str(fasta)])
    IMP.main()
    assert pq.read_table(out_p).column("peptidoform").to_pylist() == ["PEPTIDEK"]

    # Inject a bogus Pass-2 sequence that Pass 1 never recorded.
    real_filter = IMP._filter_arrow_batch
    calls = {"n": 0}

    def _corrupt_pass2(tbl, charge_by_basic, n_term=None):
        res = real_filter(tbl, charge_by_basic, n_term)
        calls["n"] += 1
        if calls["n"] == 2:
            return (res[0], res[1], ["GHOSTPEPK"] * len(res[2]), res[3], res[4])
        return res

    monkeypatch.setattr(IMP, "_filter_arrow_batch", _corrupt_pass2)
    with pytest.raises(RuntimeError, match="pass 2 met a precursor key"):
        monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(out_p), str(out_f), "--remap-fasta", str(fasta)])
        IMP.main()


def test_import_diann_closes_parquet_handle_on_pass1_error(monkeypatch, tmp_path):
    """`with pq.ParquetFile(inp)` closes `inp` when Pass 1 finds 0 surviving rows."""
    rows = _diann_rows_for(
        [("PEPTIDEK", "PEPTIDEK", 2, 500.0, 10.0, "P1", "A_HUMAN", "G1")],
        frag_types=("a",),
        ordinals=(1,),
        frag_charges=(1,),
    )
    inp = _write_table_rgs(tmp_path / "empty_pass1.parquet", rows, rg_size=2)
    closed = {"count": 0}
    real_pf = pq.ParquetFile

    class _TrackPF:
        def __init__(self, path, *args, **kwargs):
            self._inner = real_pf(path, *args, **kwargs)
            self._track = str(path) == str(inp)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if self._track:
                closed["count"] += 1
            self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(pq, "ParquetFile", _TrackPF)
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp), str(tmp_path / "p.parquet"), str(tmp_path / "f.parquet")])
    with pytest.raises(SystemExit, match="no target b/y fragment rows"):
        IMP.main()
    assert closed["count"] == 1


def test_import_diann_non_injective_and_high_charge_fallback(monkeypatch, tmp_path):
    """Both `Precursor.Charge >= 256` (`multi`) and non-injective `raw_modseq` (`pf_str`)
    fallbacks deduplicate and join accurately."""
    # (a) High charge >= 256.
    rows_hi = _diann_rows_for(
        [
            ("PEPTIDEK", "PEPTIDEK", 260, 500.0, 10.0, "P1", "A_HUMAN", "G1"),
            ("ALVGRK", "ALVGRK", 2, 400.0, 9.0, "P2", "B_HUMAN", "G2"),
        ],
        ordinals=(1,),
        frag_charges=(1,),
    ) + _diann_rows_for(
        [("PEPTIDEK", "PEPTIDEK", 260, 500.0, 10.0, "P1", "A_HUMAN", "G1")],
        ordinals=(2,),
        frag_charges=(1,),
    )
    inp_hi = _write_table_rgs(tmp_path / "hi.parquet", rows_hi, rg_size=4)
    p_hi, f_hi = tmp_path / "p_hi.parquet", tmp_path / "f_hi.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp_hi), str(p_hi), str(f_hi)])
    IMP.main()
    pt_hi = pq.read_table(p_hi)
    assert sorted(pt_hi.column("charge").to_pylist()) == [2, 260]
    nfr_hi = dict(zip(pt_hi.column("charge").to_pylist(), pt_hi.column("n_fragments").to_pylist()))
    assert nfr_hi[260] == 4 and pq.read_table(f_hi).num_rows == 6

    # (b) Non-injective raw_modseq: `(UniMod:1)PEPK` and `[Acetyl]-PEPK` both map to `[Acetyl]-PEPK`.
    rows_ni = _diann_rows_for(
        [
            ("(UniMod:1)PEPK", "PEPK", 2, 450.0, 10.0, "P1", "A_HUMAN", "G1"),
            ("[Acetyl]-PEPK", "PEPK", 2, 450.0, 10.0, "P1", "A_HUMAN", "G1"),
        ],
        ordinals=(1,),
        frag_charges=(1,),
    )
    inp_ni = _write_table_rgs(tmp_path / "ni.parquet", rows_ni, rg_size=2)
    p_ni, f_ni = tmp_path / "p_ni.parquet", tmp_path / "f_ni.parquet"
    monkeypatch.setattr(sys, "argv", ["import_diann_lib.py", str(inp_ni), str(p_ni), str(f_ni)])
    IMP.main()
    pt_ni = pq.read_table(p_ni)
    assert pt_ni.column("peptidoform").to_pylist() == ["[Acetyl]-PEPK"]
    assert pt_ni.column("n_fragments").to_pylist() == [4]
    assert pq.read_table(f_ni).num_rows == 4


# ---------------------------------------------------------------------------
# PS-36: remap_library.py
# ---------------------------------------------------------------------------


def _naive_cuts(rule, before, after):
    return (
        any(RL.CleavageRule._matches(p, before, after) for p in rule.cut)
        and not any(RL.CleavageRule._matches(p, before, after) for p in rule.never)
    )


def _naive_sites(rule, seq):
    out = [0] + [i for i in range(1, len(seq)) if _naive_cuts(rule, seq[i - 1], seq[i])]
    if out[-1] != len(seq):
        out.append(len(seq))
    return out


def test_cleavage_rule_27x27_and_regex_parity():
    """27x27 `cuts()` table and compiled lookahead regex `sites()` match naive reference
    across presets, edge-case rules, lookahead-at-end, and non-A-Z characters."""
    rules = list(RL.ENZYME_RULES.values()) + ["K*,!*K", "*D", "K*,!K*", "K*,R*,!*P,!*K"]
    chars = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ*-Xp\n")
    seqs = ["", "M", "K", "AK", "AKP", "KKR", "AKx", "AK\nD", "-D*K", "MKKPDRERPW"]
    for text in rules:
        r = RL.CleavageRule(text)
        if text == "K*,!K*":
            assert r._site_re is None
        for b in chars:
            for a in chars:
                assert r.cuts(b, a) == _naive_cuts(r, b, a), (text, b, a)
        for s in seqs:
            assert r.sites(s) == _naive_sites(r, s), (text, s)


def _naive_map_sequences(sequences, records, met_excision=True, rule=None):
    seqs = sorted({s for s in sequences if s})
    hits = {}
    for ri, (_, protein) in enumerate(records):
        p = L.il_key(protein)
        n = len(p)
        for s in seqs:
            k = L.il_key(s)
            for pos in range(0, max(0, n - len(k) + 1)):
                if not p.startswith(k, pos):
                    continue
                starts = pos == 0 or (met_excision and pos == 1 and protein[:1] == "M")
                if rule is not None:
                    end = pos + len(s)
                    if not (starts or _naive_cuts(rule, protein[pos - 1], protein[pos])):
                        continue
                    if end < n and not _naive_cuts(rule, protein[end - 1], protein[end]):
                        continue
                lst = hits.setdefault(s, [])
                if lst and lst[-1][0] == ri:
                    if starts and not lst[-1][1]:
                        lst[-1] = (ri, True)
                else:
                    lst.append((ri, starts))
    return hits


def test_map_sequences_exhaustive_parity():
    """`map_sequences` matches brute-force reference across enzymatic, small-length-set
    non-specific (`<=16`), and wide-span hybrid (`>16` with 4-mer + 7..25-mers)."""
    records = [
        ("p0", "M"),
        ("p1", "MPEPTIDEKKPEPTLDEK"),
        ("p2", "MMPEPTKAAKAAK"),
        ("p3", "GGAIKKLPAIKKLK"),
        ("p4", "G" * 2 + "ABCDEFGHIJKLMNO" + "P" * 10 + "QRSTUVWXYZ"),
    ]
    # Enzymatic & small-length sets (including I/L isomers, len-1 "M", met excision).
    seqs_small = ["M", "PEPTIDEK", "PEPTLDEK", "MPEPTK", "PEPTK", "AIKK", "ALKK", "NOHIT", ""]
    for rule_name in ("trypsin_p", "trypsin", "lys_n", None):
        rule = None if rule_name is None else RL.CleavageRule(RL.ENZYME_RULES[rule_name])
        for met in (True, False):
            got = RL.map_sequences(seqs_small, records, met_excision=met, rule=rule)
            exp = _naive_map_sequences(seqs_small, records, met_excision=met, rule=rule)
            assert got == exp, (rule_name, met)

    # Wide-span > 16 distinct lengths including short 4-mer alongside 7..25-mers.
    wide_seqs = ["AIKK", "ALKK", "G" * 2 + "ABCDEFG"] + [
        "ABCDEFGHIJKLMNO"[:L] for L in range(7, 16)
    ] + ["P" * L for L in range(1, 10)] + ["ABCDEFGHIJKLMNO" + "P" * L for L in range(1, 11)]
    for met in (True, False):
        got = RL.map_sequences(wide_seqs, records, met_excision=met, rule=None)
        exp = _naive_map_sequences(wide_seqs, records, met_excision=met, rule=None)
        assert got == exp, f"wide met={met}"


# ---------------------------------------------------------------------------
# PS-39: make_reverse_decoys.py
# ---------------------------------------------------------------------------


def test_make_reverse_decoys_streaming_sorted_tie_group_spanning_rg(monkeypatch, tmp_path):
    """Equal-`precursor_mz` tie group spanning 3 RGs + empty trailing RG streams sorted with
    zero calls to `sort_fragments_by_candidate`."""
    targets = [
        ("PEPTIDEK", 2, 400.0, "P1"),
        ("ALVGRK", 2, 500.0, "P2"),
        ("VGLPRK", 2, 500.0, "P3"),
        ("SLLTGR", 2, 500.0, "P4"),
        ("GAVFTK", 2, 500.0, "P5"),
        ("DEFGHK", 2, 600.0, "P6"),
    ]
    inp, inf = _make_target_lib_for_mrd(tmp_path / "ip.parquet", tmp_path / "if.parquet", targets, rg_size=5)
    # Append an empty trailing row group to inf.
    with pq.ParquetFile(inf) as pf:
        rgs = [pf.read_row_group(i) for i in range(pf.num_row_groups)]
    with pq.ParquetWriter(str(inf), L.FRAGMENT_SCHEMA, compression="snappy") as w:
        for r in rgs:
            w.write_table(r)
        w.write_table(rgs[0].slice(0, 0))

    outp, outf = tmp_path / "op.parquet", tmp_path / "of.parquet"
    monkeypatch.setattr(
        MRD, "sort_fragments_by_candidate",
        lambda *a, **kw: pytest.fail("streaming sorted path must not call sort_fragments_by_candidate"),
    )
    monkeypatch.setattr(sys, "argv", ["make_reverse_decoys.py", str(inp), str(inf), str(outp), str(outf)])
    MRD.main()

    _assert_monotonic_rgs(outf)
    pt = pq.read_table(outp)
    ft = pq.read_table(outf)
    assert pt.num_rows == 12
    assert ft.num_rows == 48
    assert ft.schema == L.FRAGMENT_SCHEMA
    # Reference sort check: per-candidate counts match n_fragments.
    cids = ft.column("candidate_id").to_numpy()
    assert list(cids) == sorted(cids)
    assert np.bincount(cids, minlength=12).tolist() == pt.column("n_fragments").to_pylist()


def test_make_reverse_decoys_fallback_on_unsorted_and_all_tied_cap(monkeypatch, tmp_path):
    """Unsorted `in_frag`, unsorted `precursor_mz`, and all-tied > `2 * WRITE_ROW_GROUP`
    all fall back cleanly to `sort_fragments_by_candidate`."""
    # (a) Unsorted in_frag.
    targets = [("PEPTIDEK", 2, 400.0, "P1"), ("ALVGRK", 2, 500.0, "P2"), ("VGLPRK", 2, 600.0, "P3")]
    inp_u, inf_u = _make_target_lib_for_mrd(tmp_path / "up.parquet", tmp_path / "uf.parquet", targets, rg_size=4, unsorted_frag=True)
    sort_calls = {"n": 0}
    real_sort = L.sort_fragments_by_candidate

    def _count_sort(*a, **kw):
        sort_calls["n"] += 1
        return real_sort(*a, **kw)

    monkeypatch.setattr(MRD, "sort_fragments_by_candidate", _count_sort)
    monkeypatch.setattr(sys, "argv", ["make_reverse_decoys.py", str(inp_u), str(inf_u), str(tmp_path / "oup.parquet"), str(tmp_path / "ouf.parquet")])
    MRD.main()
    assert sort_calls["n"] == 1
    _assert_monotonic_rgs(tmp_path / "ouf.parquet")

    # (b) Unsorted precursor_mz.
    targets_mz = [("PEPTIDEK", 2, 600.0, "P1"), ("ALVGRK", 2, 400.0, "P2"), ("VGLPRK", 2, 500.0, "P3")]
    inp_m, inf_m = _make_target_lib_for_mrd(tmp_path / "mp.parquet", tmp_path / "mf.parquet", targets_mz, rg_size=4)
    sort_calls["n"] = 0
    monkeypatch.setattr(sys, "argv", ["make_reverse_decoys.py", str(inp_m), str(inf_m), str(tmp_path / "omp.parquet"), str(tmp_path / "omf.parquet")])
    MRD.main()
    assert sort_calls["n"] == 1
    _assert_monotonic_rgs(tmp_path / "omf.parquet")

    # (c) Pathological all-tied > 2 * WRITE_ROW_GROUP.
    targets_t = [(f"PEP{aa}GRK", 2, 500.0, f"P{i}") for i, aa in enumerate(("A", "V", "G", "S"))]
    inp_t, inf_t = _make_target_lib_for_mrd(tmp_path / "tp.parquet", tmp_path / "tf.parquet", targets_t, rg_size=4)
    sort_calls["n"] = 0
    monkeypatch.setattr(MRD, "WRITE_ROW_GROUP", 4)  # cap = 8, total = 16 rows
    monkeypatch.setattr(sys, "argv", ["make_reverse_decoys.py", str(inp_t), str(inf_t), str(tmp_path / "otp.parquet"), str(tmp_path / "otf.parquet")])
    MRD.main()
    assert sort_calls["n"] == 1
    _assert_monotonic_rgs(tmp_path / "otf.parquet")


def test_make_reverse_decoys_closes_handle_on_abort(monkeypatch, tmp_path):
    """`with pq.ParquetFile(inf)` closes `inf` on abort."""
    targets = [("PEPTIDEK", 2, 500.0, "P1")]
    inp, inf = _make_target_lib_for_mrd(tmp_path / "ap.parquet", tmp_path / "af.parquet", targets)
    # Overwrite inf with 0 rows to trigger ABORT cleanly.
    pq.write_table(L.FRAGMENT_SCHEMA.empty_table(), str(inf))
    closed = {"count": 0}
    real_pf = pq.ParquetFile

    class _TrackPF:
        def __init__(self, path, *args, **kwargs):
            self._inner = real_pf(path, *args, **kwargs)
            self._track = str(path) == str(inf)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if self._track:
                closed["count"] += 1
            self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(pq, "ParquetFile", _TrackPF)
    monkeypatch.setattr(sys, "argv", ["make_reverse_decoys.py", str(inp), str(inf), str(tmp_path / "op.parquet"), str(tmp_path / "of.parquet")])
    with pytest.raises(SystemExit, match="ABORT:"):
        MRD.main()
    assert closed["count"] == 1


# ---------------------------------------------------------------------------
# PS-40: predict_decoys.py
# ---------------------------------------------------------------------------


def _make_merge_fixture(tmp_path, *, include_im=False, shared_decoy=False, invert_decoy=False, large_slice_pred=False):
    # Precursor order interleaves targets and decoys (0:T, 1:D, 2:T, 3:D, 4:T, 5:D).
    p_rows = [
        {"candidate_id": 0, "peptidoform_id": 0, "base_peptide_id": 0, "peptidoform": "PEPTK", "charge": 2, "precursor_mz": 400.0, "predicted_irt": 1.0, "label": "target", "protein": "P1", "n_fragments": 2},
        {"candidate_id": 1, "peptidoform_id": 0, "base_peptide_id": 0, "peptidoform": "DECOY_TPPEK", "charge": 2, "precursor_mz": 400.0, "predicted_irt": 1.0, "label": "decoy", "protein": "DECOY_P1", "n_fragments": 2},
        {"candidate_id": 2, "peptidoform_id": 1, "base_peptide_id": 1, "peptidoform": "ALVGK", "charge": 2, "precursor_mz": 500.0, "predicted_irt": 2.0, "label": "target", "protein": "P2", "n_fragments": 3},
        {"candidate_id": 3, "peptidoform_id": 1, "base_peptide_id": 1, "peptidoform": "DECOY_TPPEK" if shared_decoy else "DECOY_GVLTK", "charge": 2, "precursor_mz": 500.0, "predicted_irt": 2.0, "label": "decoy", "protein": "DECOY_P2", "n_fragments": 2},
        {"candidate_id": 4, "peptidoform_id": 2, "base_peptide_id": 2, "peptidoform": "DEFGK", "charge": 2, "precursor_mz": 600.0, "predicted_irt": 3.0, "label": "target", "protein": "P3", "n_fragments": 2},
        {"candidate_id": 5, "peptidoform_id": 2, "base_peptide_id": 2, "peptidoform": "DECOY_GFEDK", "charge": 2, "precursor_mz": 600.0, "predicted_irt": 3.0, "label": "decoy", "protein": "DECOY_P3", "n_fragments": 2},
    ]
    if include_im:
        for i, r in enumerate(p_rows):
            r["predicted_im"] = 0.8 + 0.1 * (i // 2)
    in_prec = tmp_path / "in_prec.parquet"
    L.write_engine_parquet(pd.DataFrame(p_rows), in_prec)

    # Candidate 2 (target) intentionally straddles RG 0 -> RG 1.
    f_rows = [
        (0, 100.0, 0.9, "b1", "b", 1, 1, 1),
        (0, 200.0, 0.8, "y1", "y", 1, 1, 1),
        (1, 101.0, 0.1, "b1", "b", 1, 1, 1),  # old decoy, replaced
        (2, 110.0, 0.7, "b1", "b", 1, 1, 1),  # RG 0
        (2, 120.0, 0.6, "b2", "b", 2, 1, 1),  # RG 1
        (2, 220.0, 0.5, "y1", "y", 1, 1, 1),  # RG 1
        (4, 130.0, 0.4, "b1", "b", 1, 1, 1),
        (4, 230.0, 0.3, "y1", "y", 1, 1, 1),
    ]
    in_frag = tmp_path / "in_frag.parquet"
    ftbl = pa.table({
        "candidate_id": pa.array([r[0] for r in f_rows], pa.uint32()),
        "mz": pa.array([r[1] for r in f_rows], pa.float64()),
        "predicted_intensity": pa.array([r[2] for r in f_rows], pa.float32()),
        "name": pa.array([r[3] for r in f_rows], pa.string()),
        "ion_type": pa.array([r[4] for r in f_rows], pa.string()),
        "ordinal": pa.array([r[5] for r in f_rows], pa.int32()),
        "frag_charge": pa.array([r[6] for r in f_rows], pa.int32()),
        "cardinality": pa.array([r[7] for r in f_rows], pa.int32()),
    }, schema=L.FRAGMENT_SCHEMA)
    pq.write_table(ftbl, str(in_frag), row_group_size=4)

    pred_p_rows = [
        {"candidate_id": 0, "peptidoform": "TPPEK", "charge": 2},
        {"candidate_id": 1, "peptidoform": "GVLTK", "charge": 2},
        {"candidate_id": 2, "peptidoform": "GFEDK", "charge": 2},
    ]
    pred_prec = tmp_path / "pred_prec.parquet"
    L.write_engine_parquet(pd.DataFrame(pred_p_rows), pred_prec)

    pred_f_rows = [
        (0, 300.0, 0.5, "b1", "b", 1, 1, 1),
        (0, 310.0, 0.6, "y1", "y", 1, 1, 1),
        (1, 320.0, 0.7, "b1", "b", 1, 1, 1),
        (1, 330.0, 0.8, "y1", "y", 1, 1, 1),
        (2, 340.0, 0.9, "b1", "b", 1, 1, 1),
        (2, 350.0, 1.0, "y1", "y", 1, 1, 1),
    ]
    if invert_decoy:
        pred_f_rows = [pred_f_rows[0], pred_f_rows[4], pred_f_rows[2], pred_f_rows[3], pred_f_rows[1], pred_f_rows[5]]
    pred_frag = tmp_path / "pred_frag.parquet"
    if large_slice_pred:
        # Sliced large_string columns and reordered fields.
        raw_names = pa.array(["PAD0", "PAD1"] + [r[3] for r in pred_f_rows], pa.large_string()).slice(2, len(pred_f_rows))
        raw_ions = pa.array(["pad", "pad"] + [r[4] for r in pred_f_rows], pa.large_string()).slice(2, len(pred_f_rows))
        pft = pa.table({
            "name": raw_names,
            "mz": pa.array([r[1] for r in pred_f_rows], pa.float64()),
            "candidate_id": pa.array([r[0] for r in pred_f_rows], pa.uint32()),
            "ion_type": raw_ions,
            "cardinality": pa.array([r[7] for r in pred_f_rows], pa.int32()),
            "frag_charge": pa.array([r[6] for r in pred_f_rows], pa.int32()),
            "ordinal": pa.array([r[5] for r in pred_f_rows], pa.int32()),
            "predicted_intensity": pa.array([r[2] for r in pred_f_rows], pa.float32()),
        })
        pq.write_table(pft, str(pred_frag), row_group_size=3)
    else:
        pft = pa.table({
            "candidate_id": pa.array([r[0] for r in pred_f_rows], pa.uint32()),
            "mz": pa.array([r[1] for r in pred_f_rows], pa.float64()),
            "predicted_intensity": pa.array([r[2] for r in pred_f_rows], pa.float32()),
            "name": pa.array([r[3] for r in pred_f_rows], pa.string()),
            "ion_type": pa.array([r[4] for r in pred_f_rows], pa.string()),
            "ordinal": pa.array([r[5] for r in pred_f_rows], pa.int32()),
            "frag_charge": pa.array([r[6] for r in pred_f_rows], pa.int32()),
            "cardinality": pa.array([r[7] for r in pred_f_rows], pa.int32()),
        }, schema=L.FRAGMENT_SCHEMA)
        pq.write_table(pft, str(pred_frag), row_group_size=3)

    return in_prec, in_frag, pred_prec, pred_frag


def test_predict_decoys_merge_2way_straddling_cids_and_no_bincount(monkeypatch, tmp_path):
    """Streaming 2-way merge handles target candidates straddling RG boundaries, never calls
    `np.bincount`, never calls `sort_fragments_by_candidate`, calls `narrow_table` only once
    (for `out_schema`), and preserves 4D `predicted_im`."""
    in_prec, in_frag, pred_prec, pred_frag = _make_merge_fixture(tmp_path, include_im=True)
    out_prec, out_frag = tmp_path / "out_prec.parquet", tmp_path / "out_frag.parquet"

    narrow_calls = {"n": 0}
    real_narrow = PRD.narrow_table

    def _spy_narrow(t):
        narrow_calls["n"] += 1
        return real_narrow(t)

    monkeypatch.setattr(PRD, "narrow_table", _spy_narrow)
    monkeypatch.setattr(np, "bincount", lambda *a, **kw: pytest.fail("merge must not call np.bincount"))
    monkeypatch.setattr(
        PRD, "sort_fragments_by_candidate",
        lambda *a, **kw: pytest.fail("2-way sorted merge must not call sort_fragments_by_candidate"),
    )

    PRD.merge(str(in_prec), str(in_frag), str(pred_prec), str(pred_frag), str(out_prec), str(out_frag))

    assert narrow_calls["n"] == 1
    _assert_monotonic_rgs(out_frag)
    pt = pq.read_table(out_prec)
    ft = pq.read_table(out_frag)
    assert pt.column("n_fragments").to_pylist() == [2, 2, 3, 2, 2, 2]
    assert pt.column("predicted_im").to_pylist() == pytest.approx([0.8, 0.8, 0.9, 0.9, 1.0, 1.0])
    cids = ft.column("candidate_id").to_pylist()
    assert cids == sorted(cids) and len(cids) == 13
    # Candidate 2 straddled RG0 -> RG1: verify exact relative fragment order preserved.
    c2_mz = [m for c, m in zip(cids, ft.column("mz").to_pylist()) if c == 2]
    assert c2_mz == [110.0, 120.0, 220.0]


def test_predict_decoys_merge_fallback_on_inversion_and_extra(monkeypatch, tmp_path):
    """Mid-stream inversion and shared decoy (`extra` non-empty) both fall back cleanly to
    `sort_fragments_by_candidate` with exact counts and closed Parquet handles."""
    real_sort = L.sort_fragments_by_candidate
    sort_calls = {"n": 0}

    def _count_sort(*a, **kw):
        sort_calls["n"] += 1
        return real_sort(*a, **kw)

    monkeypatch.setattr(PRD, "sort_fragments_by_candidate", _count_sort)

    # (a) Inversion.
    d_inv = tmp_path / "inv"
    d_inv.mkdir()
    in_p, in_f, pp, pf = _make_merge_fixture(d_inv, invert_decoy=True)
    op, of = d_inv / "op.parquet", d_inv / "of.parquet"
    PRD.merge(str(in_p), str(in_f), str(pp), str(pf), str(op), str(of))
    assert sort_calls["n"] == 1
    _assert_monotonic_rgs(of)
    assert pq.read_table(op).column("n_fragments").to_pylist() == [2, 2, 3, 2, 2, 2]

    # (b) Shared decoy sequence (extra non-empty).
    d_ext = tmp_path / "ext"
    d_ext.mkdir()
    in_p2, in_f2, pp2, pf2 = _make_merge_fixture(d_ext, shared_decoy=True)
    op2, of2 = d_ext / "op.parquet", d_ext / "of.parquet"
    sort_calls["n"] = 0
    PRD.merge(str(in_p2), str(in_f2), str(pp2), str(pf2), str(op2), str(of2))
    assert sort_calls["n"] == 1
    _assert_monotonic_rgs(of2)
    assert pq.read_table(op2).column("n_fragments").to_pylist() == [2, 2, 3, 2, 2, 2]
    ft2 = pq.read_table(of2)
    c1_mz = [m for c, m in zip(ft2.column("candidate_id").to_pylist(), ft2.column("mz").to_pylist()) if c == 1]
    c3_mz = [m for c, m in zip(ft2.column("candidate_id").to_pylist(), ft2.column("mz").to_pylist()) if c == 3]
    assert c1_mz == c3_mz == [300.0, 310.0]


def test_predict_decoys_merge_schema_mismatch_large_string_slice(tmp_path):
    """`pred_frag` with sliced `large_string` columns and reordered fields merges cleanly to
    `out_schema`."""
    in_p, in_f, pp, pf = _make_merge_fixture(tmp_path, large_slice_pred=True)
    op, of = tmp_path / "op.parquet", tmp_path / "of.parquet"
    PRD.merge(str(in_p), str(in_f), str(pp), str(pf), str(op), str(of))
    _assert_monotonic_rgs(of)
    ft = pq.read_table(of)
    assert ft.schema == L.FRAGMENT_SCHEMA
    assert ft.num_rows == 13
    assert pq.read_table(op).column("n_fragments").to_pylist() == [2, 2, 3, 2, 2, 2]
