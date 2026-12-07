"""Contract tests for `scripts/predict_decoys.py` (decoys with DIA-NN-predicted spectra).

DIA-NN is not available in CI, so the prediction is stood in for by a table in the
`import_diann_lib.py` output schema, written here. What is checked is the part MuMDIA owns:
which decoys are sent for prediction, that shift decoys are refused, and that the merge
keeps the library paired, index-valid, and made of the target fragments plus the
predicted decoy fragments.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import assert_library_load_invariants, read_columns, run_worker, run_worker_ok
from test_decoy_builders import _write_target_library

PRED_INTENSITY = 0.9


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    d = tmp_path_factory.mktemp("predict_decoys")
    tgt = _write_target_library(d)
    prec, frag = d / "rev_prec.parquet", d / "rev_frag.parquet"
    run_worker_ok("make_reverse_decoys.py", tgt["prec"], tgt["frag"], prec, frag)
    return {"rev": (prec, frag), "dir": d}


def _fake_prediction(rev_prec, directory, skip=()):
    """A stand-in for DIA-NN's prediction of the decoy sequences: one row per decoy
    (DECOY_ stripped, as import_diann_lib.py would write it), four fragments each at a
    recognisable intensity. Decoys whose sequence is in `skip` are left unpredicted."""
    prec = read_columns(rev_prec)
    rows = [(pf[6:], z) for pf, z, lab in zip(prec["peptidoform"], prec["charge"], prec["label"])
            if lab == "decoy" and pf[6:] not in skip]
    pp = pa.table({
        "candidate_id": pa.array(range(len(rows)), pa.uint32()),
        "peptidoform": pa.array([r[0] for r in rows], pa.string()),
        "charge": pa.array([r[1] for r in rows], pa.int32()),
    })
    n = 4
    frag = pa.table({
        "candidate_id": pa.array(np.repeat(np.arange(len(rows)), n), pa.uint32()),
        "mz": pa.array(np.tile(np.arange(n) * 100.0 + 200.0, len(rows)), pa.float64()),
        "predicted_intensity": pa.array([PRED_INTENSITY] * (n * len(rows)), pa.float32()),
        "name": pa.array([f"y{k + 1}" for k in range(n)] * len(rows), pa.string()),
        "ion_type": pa.array(["y"] * (n * len(rows)), pa.string()),
        "ordinal": pa.array(list(range(1, n + 1)) * len(rows), pa.int32()),
        "frag_charge": pa.array([1] * (n * len(rows)), pa.int32()),
        "cardinality": pa.array([1] * (n * len(rows)), pa.int32()),
    })
    p, f = directory / "pred_prec.parquet", directory / "pred_frag.parquet"
    pq.write_table(pp, str(p))
    pq.write_table(frag, str(f))
    return p, f, n


def test_shift_decoys_are_refused(libraries, tmp_path):
    """A decoy that carries its target's own sequence (a fragment-shift decoy) would be
    predicted as its target's spectrum."""
    prec, frag = libraries["rev"]
    t = pq.read_table(str(prec))
    rows = t.to_pydict()
    own = {(i, z): pf for i, z, pf, lab in zip(rows["peptidoform_id"], rows["charge"],
                                              rows["peptidoform"], rows["label"]) if lab == "target"}
    shifted = ["DECOY_" + own[(i, z)] if lab == "decoy" else pf for i, z, pf, lab in zip(
        rows["peptidoform_id"], rows["charge"], rows["peptidoform"], rows["label"])]
    prec = tmp_path / "shift_prec.parquet"
    pq.write_table(t.set_column(t.schema.get_field_index("peptidoform"), "peptidoform",
                                pa.array(shifted, pa.string())), str(prec))
    rc, _, err = run_worker("predict_decoys.py", "tsv", prec, frag, tmp_path / "x.tsv")
    assert rc != 0
    assert "own sequence" in err


def test_tsv_lists_every_decoy_once_in_dia_nn_notation(libraries, tmp_path):
    prec, frag = libraries["rev"]
    out = tmp_path / "decoys.tsv"
    run_worker_ok("predict_decoys.py", "tsv", prec, frag, out)
    lines = out.read_text().splitlines()
    header, body = lines[0].split("\t"), [line.split("\t") for line in lines[1:]]
    p = read_columns(prec)
    decoys = {(pf, z) for pf, z, lab in zip(p["peptidoform"], p["charge"], p["label"])
              if lab == "decoy"}
    assert len(body) == len(decoys)
    mods = [row[header.index("ModifiedPeptide")] for row in body]
    assert all(m.startswith("_") and m.endswith("_") and "DECOY_" not in m for m in mods)
    assert not any("[" in m and "UniMod:" not in m for m in mods)


def test_merge_keeps_targets_and_takes_the_predicted_decoy_fragments(libraries, tmp_path):
    prec, frag = libraries["rev"]
    p = read_columns(prec)
    decoy_seqs = sorted(pf[6:] for pf, lab in zip(p["peptidoform"], p["label"]) if lab == "decoy")
    skipped = decoy_seqs[0]
    pp, pf, n_pred = _fake_prediction(prec, tmp_path, skip={skipped})
    op, of = tmp_path / "lib_precursors.parquet", tmp_path / "lib_fragments.parquet"
    run_worker_ok("predict_decoys.py", "merge", prec, frag, pp, pf, op, of)

    out_prec, out_frag = assert_library_load_invariants(op, of, check_string_type=True)
    labels = out_prec.column("label").to_pylist()
    pforms = out_prec.column("peptidoform").to_pylist()
    pids = out_prec.column("peptidoform_id").to_pylist()
    # Paired: the unpredicted decoy is gone together with its target.
    assert labels.count("target") == labels.count("decoy")
    assert "DECOY_" + skipped not in pforms
    by_pid = {}
    for pid, lab in zip(pids, labels):
        by_pid.setdefault(pid, []).append(lab)
    assert all(sorted(v) == ["decoy", "target"] for v in by_pid.values())
    # Only the fragments are replaced: the decoy keeps its target's library 1/K0, null
    # included, as it keeps the iRT. A predicted decoy 1/K0 is not taken from the prediction.
    ims = out_prec.column("predicted_im").to_pylist()
    irts = out_prec.column("predicted_irt").to_pylist()
    pair = {}
    for pid, lab, im, irt in zip(pids, labels, ims, irts):
        pair.setdefault(pid, {})[lab] = (im, irt)
    assert all(v["decoy"] == v["target"] for v in pair.values())
    assert any(v["target"][0] is None for v in pair.values())
    assert any(v["target"][0] is not None for v in pair.values())

    cid = np.asarray(out_frag.column("candidate_id").to_pylist())
    inten = np.asarray(out_frag.column("predicted_intensity").to_pylist())
    is_decoy = np.asarray([lab == "decoy" for lab in labels])
    assert np.all(inten[is_decoy[cid]] == np.float32(PRED_INTENSITY))
    assert np.all(inten[~is_decoy[cid]] == np.float32(0.5))
    counts = np.bincount(cid, minlength=len(labels))
    assert np.all(counts[is_decoy] == n_pred)
    assert counts.tolist() == out_prec.column("n_fragments").to_pylist()
    assert np.all(np.diff(cid) >= 0), "fragments are not sorted by candidate_id"


def test_merge_keeps_the_annotation_columns_decoys_carrying_their_targets(tmp_path):
    """The merge keeps the input library's rows, so its protein annotation columns survive,
    each decoy with its target's values (#299); an input from before the columns existed
    gets them from the side table beside it."""
    from test_decoy_builders import (_assert_decoys_carry_their_targets_annotations,
                                     _with_annotation_columns)

    tgt = _with_annotation_columns(_write_target_library(tmp_path), tmp_path / "annotated")
    rev_p, rev_f = tmp_path / "rev_prec.parquet", tmp_path / "rev_frag.parquet"
    run_worker_ok("make_reverse_decoys.py", tgt["prec"], tgt["frag"], rev_p, rev_f)
    pp, pf, _ = _fake_prediction(rev_p, tmp_path)
    op, of = tmp_path / "out" / "lib_precursors.parquet", tmp_path / "out" / "lib_fragments.parquet"
    op.parent.mkdir()
    run_worker_ok("predict_decoys.py", "merge", rev_p, rev_f, pp, pf, op, of)
    assert_library_load_invariants(op, of, check_string_type=True)
    _assert_decoys_carry_their_targets_annotations(op)

    # The same library without the columns and with the side table beside it.
    import sys

    from conftest import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    from _lib_io import ANNOTATION_COLUMNS, annotation_table_from_precursors, write_protein_annotations

    old = tmp_path / "old"
    old.mkdir()
    t = pq.read_table(str(rev_p))
    write_protein_annotations(annotation_table_from_precursors(t.to_pandas()),
                              old / "protein_annotations.parquet")
    pq.write_table(t.drop(list(ANNOTATION_COLUMNS)), str(old / "rev_prec.parquet"))
    op2 = tmp_path / "out2" / "lib_precursors.parquet"
    op2.parent.mkdir()
    run_worker_ok("predict_decoys.py", "merge", old / "rev_prec.parquet", rev_f, pp, pf, op2,
                  op2.parent / "lib_fragments.parquet")
    _assert_decoys_carry_their_targets_annotations(op2)


def test_merge_normalises_mixed_legacy_v1_and_v2_to_compact_v2(libraries, tmp_path):
    """Legacy v1 targets (`f64` mz, `name`, `cardinality`) merged with compact v2 decoy
    predictions (`f32` mz, 6 cols) emit a compact v2 ZSTD + DELTA_BINARY_PACKED table."""
    prec, frag_v2 = libraries["rev"]
    # Build a legacy v1 copy of the input fragment table.
    t = pq.read_table(str(frag_v2))
    ions = t.column("ion_type").to_pylist()
    ords = t.column("ordinal").to_pylist()
    chgs = t.column("frag_charge").to_pylist()
    names = [f"{i}{o}^{c}" if c > 1 else f"{i}{o}" for i, o, c in zip(ions, ords, chgs)]
    frag_v1 = tmp_path / "rev_frag_v1.parquet"
    pq.write_table(
        pa.table({
            "candidate_id": t.column("candidate_id"),
            "mz": t.column("mz").cast(pa.float64()),
            "predicted_intensity": t.column("predicted_intensity"),
            "name": pa.array(names, pa.string()),
            "ion_type": t.column("ion_type"),
            "ordinal": t.column("ordinal"),
            "frag_charge": t.column("frag_charge"),
            "cardinality": pa.array([1] * t.num_rows, pa.int32()),
        }),
        str(frag_v1),
        compression="snappy",
    )
    # Build a v2 copy of the predicted decoy fragments.
    pp, pf_v1, _ = _fake_prediction(prec, tmp_path)
    pt = pq.read_table(str(pf_v1))
    pf_v2 = tmp_path / "pred_frag_v2.parquet"
    pq.write_table(
        pa.table({
            "candidate_id": pt.column("candidate_id"),
            "mz": pt.column("mz").cast(pa.float32()),
            "predicted_intensity": pt.column("predicted_intensity"),
            "ion_type": pt.column("ion_type"),
            "ordinal": pt.column("ordinal"),
            "frag_charge": pt.column("frag_charge"),
        }),
        str(pf_v2),
        compression="zstd",
    )
    out_p = tmp_path / "merged_prec.parquet"
    out_f = tmp_path / "merged_frag.parquet"
    run_worker_ok("predict_decoys.py", "merge", prec, frag_v1, pp, pf_v2, out_p, out_f)
    assert_library_load_invariants(out_p, out_f, require_both_labels=True, check_string_type=True)
    schema = pq.read_schema(str(out_f))
    assert schema.names == [
        "candidate_id", "mz", "predicted_intensity", "ion_type", "ordinal", "frag_charge",
    ]
    assert schema.field("mz").type == pa.float32()
    cid_meta = pq.read_metadata(str(out_f)).row_group(0).column(0)
    assert cid_meta.compression == "ZSTD"
    assert "DELTA_BINARY_PACKED" in cid_meta.encodings
    if "predicted_im" in pq.read_schema(str(out_p)).names:
        assert pq.read_schema(str(out_p)).field("predicted_im").type == pa.float32()
