"""The shared library writer: engine encoding for tables of any size and any chunk layout."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import _lib_io as L  # noqa: E402


def test_sliced_large_string_chunk_narrows_to_string_with_rebased_offsets():
    # A chunk that is a slice of a larger array keeps the parent's offsets; the cast to
    # `string` rejects such a slice once the parent's offsets pass 2 GiB. Re-basing is what
    # makes the cast see only the slice, so the offsets must start at zero afterwards.
    parent = pa.array([f"pep{i}" for i in range(1000)], pa.large_string())
    table = pa.table({"peptidoform": pa.chunked_array([parent.slice(600, 300)]), "x": pa.array(range(300))})
    narrowed = L.narrow_table(table)
    assert narrowed.schema.field("peptidoform").type == pa.string()
    chunk = narrowed.column("peptidoform").chunks[0]
    assert chunk.offset == 0
    assert chunk[0].as_py() == "pep600" and chunk[299].as_py() == "pep899"
    assert narrowed.column("x").to_pylist() == list(range(300))


def test_to_engine_table_slices_large_frames(monkeypatch):
    monkeypatch.setattr(L, "SLICE_ROWS", 100)
    df = pd.DataFrame({"peptidoform": [f"A{i}" for i in range(350)], "protein": [""] * 350, "mz": range(350)})
    table = L.to_engine_table(df)
    assert table.num_rows == 350
    assert table.schema.field("peptidoform").type == pa.string()
    assert table.column("peptidoform").num_chunks == 4
    assert table.column("peptidoform")[349].as_py() == "A349"
    assert table.column("mz").to_pylist() == list(range(350))


def test_to_engine_table_small_frame_is_one_chunk():
    df = pd.DataFrame({"peptidoform": ["PEPTIDEK"], "protein": ["P1"]})
    table = L.to_engine_table(df)
    assert table.num_rows == 1 and table.column("peptidoform").num_chunks == 1
    assert table.schema.field("protein").type == pa.string()


def test_sort_fragments_by_candidate_orders_rows_and_keeps_each_candidates_order(tmp_path):
    import numpy as np
    import pyarrow.parquet as pq

    # 500 fragments over 100 candidates, shuffled, written in row groups of 50 so several
    # groups span the whole id range before the sort.
    rng = np.random.default_rng(3)
    cid = np.repeat(np.arange(100, dtype=np.uint32), 5)
    order = rng.permutation(len(cid))
    cid = cid[order]
    seq = np.arange(len(cid), dtype=np.int64)[order]  # original row id, to check stability
    table = pa.table({"candidate_id": pa.array(cid, pa.uint32()), "mz": pa.array(seq.astype(float) * 0.5), "row": pa.array(seq)})
    p = tmp_path / "frag.parquet"
    pq.write_table(table, p, row_group_size=50)
    n = L.sort_fragments_by_candidate(p, buckets=7)
    assert n == 500
    out = pq.read_table(p)
    got = out.column("candidate_id").to_numpy()
    assert list(got) == sorted(got)
    # Stable within a candidate: rows keep their pre-sort relative order.
    rows = out.column("row").to_numpy()
    for c in range(100):
        r = rows[got == c]
        pre = seq[cid == c]
        assert list(r) == list(pre)
    assert out.schema == table.schema
    # Row-group statistics are monotonic, which is what the engine's range load keys on.
    pf = pq.ParquetFile(p)
    idx = pf.schema_arrow.get_field_index("candidate_id")
    mx = [pf.metadata.row_group(i).column(idx).statistics.max for i in range(pf.num_row_groups)]
    mn = [pf.metadata.row_group(i).column(idx).statistics.min for i in range(pf.num_row_groups)]
    assert all(mx[i] <= mn[i + 1] for i in range(len(mx) - 1))


def test_uniprot_fields_follows_the_engines_header_rule():
    """The importer and the engine (`protein_annotations::uniprot_fields`) split an
    identifier the same way: `db|ACCESSION|ENTRY_NAME`, prefixed or not, gives its two
    fields; anything else is its own accession."""
    from _lib_io import uniprot_fields

    assert uniprot_fields("sp|P02768|ALBU_HUMAN") == ("P02768", "ALBU_HUMAN")
    assert uniprot_fields("tr|A0A024R161|A0A024R161_HUMAN") == ("A0A024R161", "A0A024R161_HUMAN")
    assert uniprot_fields("CON_sp|P02769|ALBU_BOVIN") == ("P02769", "ALBU_BOVIN")
    assert uniprot_fields("CON__P13645") == ("CON__P13645", "")
    assert uniprot_fields(" P02768 ") == ("P02768", "")


def test_protein_annotations_round_trip_sorted_and_retire(tmp_path):
    """Rows ascend by key whatever order they are given in and read back as written;
    `retire_side_table` removes a side table beside an output library that is not the
    input's own."""
    from _lib_io import (annotations_path, read_protein_annotations, retire_side_table,
                         write_protein_annotations)

    a = tmp_path / "a"
    a.mkdir()
    path = annotations_path(a / "lib_precursors.parquet")
    n = write_protein_annotations({"B": {"protein_ids": "P2"}, "A": {"genes": "G1"}}, path)
    assert n == 2
    t = pq.read_table(path)
    assert t.column("protein").to_pylist() == ["A", "B"]
    rows = read_protein_annotations(path)
    assert rows["A"]["genes"] == "G1" and rows["B"]["protein_ids"] == "P2"
    assert rows["A"]["protein_ids"] == "" and rows["B"]["description"] == ""
    retire_side_table(a / "p.parquet", a / "q.parquet")
    assert os.path.isfile(path), "the input's own table stays"
    b = tmp_path / "b"
    b.mkdir()
    stale = annotations_path(b / "x.parquet")
    write_protein_annotations({"Z": {"genes": "GZ"}}, stale)
    retire_side_table(a / "lib_precursors.parquet", b / "x.parquet")
    assert not os.path.exists(stale)


def test_annotation_columns_are_cheap_categoricals_written_as_utf8(tmp_path):
    """`annotate_precursors` gives every row its protein's annotation, the engine's join
    (the key's row, else its members'), a decoy its target's; the columns are pandas
    Categoricals and land in the parquet as plain utf8, which the engine reads.
    `annotation_table_from_precursors` reads the same table back from the target rows."""
    import pandas as pd

    from _lib_io import (ANNOTATION_COLUMNS, annotate_precursors,
                         annotation_table_from_precursors, has_annotation_columns,
                         write_engine_parquet)

    table = {"A_HUMAN": {"protein_ids": "P1", "protein_names": "A_HUMAN", "genes": "GA"},
             "B_HUMAN": {"protein_ids": "P2", "protein_names": "B_HUMAN", "genes": ""}}
    df = pd.DataFrame({
        "candidate_id": np.arange(5, dtype=np.uint32),
        "label": ["target", "decoy", "target", "target", "target"],
        "protein": ["A_HUMAN", "DECOY_A_HUMAN", "A_HUMAN;B_HUMAN", "UNASSIGNED", "B_HUMAN"],
    })
    annotate_precursors(df, table)
    assert all(isinstance(df[c].dtype, pd.CategoricalDtype) for c in ANNOTATION_COLUMNS)
    got = list(zip(*(df[c].astype(str) for c in ANNOTATION_COLUMNS)))
    assert got == [("P1", "A_HUMAN", "GA"), ("P1", "A_HUMAN", "GA"),
                   ("P1;P2", "A_HUMAN;B_HUMAN", "GA"), ("", "", ""), ("P2", "B_HUMAN", "")]
    path = tmp_path / "lib_precursors.parquet"
    write_engine_parquet(df, path)
    schema = pq.read_schema(str(path))
    assert all(schema.field(c).type == pa.string() for c in ANNOTATION_COLUMNS)
    back = pd.read_parquet(path)
    assert has_annotation_columns(back.columns)
    assert annotation_table_from_precursors(back) == {
        "A_HUMAN": {"protein_ids": "P1", "protein_names": "A_HUMAN", "genes": "GA"},
        "A_HUMAN;B_HUMAN": {"protein_ids": "P1;P2", "protein_names": "A_HUMAN;B_HUMAN",
                            "genes": "GA"},
        "B_HUMAN": {"protein_ids": "P2", "protein_names": "B_HUMAN", "genes": ""},
    }
    with pytest.raises(SystemExit, match="written together"):
        has_annotation_columns(["protein", "genes"])
    assert not has_annotation_columns(["protein", "label"])


def test_fasta_headers_complete_what_a_table_leaves_empty(tmp_path):
    """`fasta_annotations` reads each header as `mumdia digest` does; `complete_from_fasta`
    fills only the empty fields of a key from the FASTA proteins its members or accessions
    name, by first word, accession or entry name."""
    from _lib_io import complete_from_fasta, fasta_annotations, fasta_index

    fasta = tmp_path / "p.fasta"
    fasta.write_text(
        ">sp|P02768|ALBU_HUMAN Serum albumin OS=Homo sapiens OX=9606 GN=ALB PE=1 SV=2\nK\n"
        ">CON_sp|P02769|ALBU_BOVIN Albumin OS=Bos taurus GN=ALB\nK\n"
        ">tr|Q00001|Q00001_HUMAN Uncharacterized OS=Homo sapiens GN=UNC1\nK\n"
        ">plain description words\nK\n", encoding="utf-8")
    rows = fasta_annotations(fasta)
    assert rows["sp|P02768|ALBU_HUMAN"] == {"protein_ids": "P02768", "protein_names":
                                            "ALBU_HUMAN", "genes": "ALB",
                                            "description": "Serum albumin"}
    assert rows["plain"]["protein_ids"] == "plain" and rows["plain"]["genes"] == ""
    index = fasta_index(rows)
    table = {
        # names given, no gene: the gene is filled, the names kept
        "ALBU_HUMAN": {"protein_ids": "P02768", "protein_names": "MY_NAME", "genes": ""},
        # nothing given: a contaminant id names its FASTA entry by accession
        "CON_sp|P02769|ALBU_BOVIN": {"protein_ids": "", "protein_names": "", "genes": ""},
    }
    keys = ["ALBU_HUMAN", "CON_sp|P02769|ALBU_BOVIN", "Q00001_HUMAN;ALBU_HUMAN", "NOPE"]
    assert complete_from_fasta(table, keys, rows, index) == 3
    assert table["ALBU_HUMAN"] == {"protein_ids": "P02768", "protein_names": "MY_NAME",
                                   "genes": "ALB"}
    assert table["CON_sp|P02769|ALBU_BOVIN"]["genes"] == "ALB"
    assert table["Q00001_HUMAN;ALBU_HUMAN"] == {"protein_ids": "Q00001;P02768",
                                                "protein_names": "Q00001_HUMAN;ALBU_HUMAN",
                                                "genes": "UNC1;ALB"}
    assert "NOPE" not in table


def test_rebased_is_zero_copy_when_offset_is_zero_and_copies_nonzero_slices():
    """`_rebased` returns `col` untouched when every chunk already has offset 0, and on a
    mixed chunked array keeps offset-0 chunks zero-copy while rebasing offset > 0 chunks."""
    clean = pa.chunked_array(
        [pa.array(["aa", "bb"], pa.large_string()), pa.array(["cc"], pa.large_string())],
        type=pa.large_string(),
    )
    assert L._rebased(clean) is clean

    parent = pa.array(["aa", "bb", "cc", "dd"], pa.large_string())
    mixed = pa.chunked_array([parent.slice(0, 2), parent.slice(2, 2)], type=pa.large_string())
    rebased = L._rebased(mixed)
    assert rebased.num_chunks == 2
    assert rebased.chunk(0).offset == 0
    assert rebased.chunk(0).buffers()[2].address == parent.buffers()[2].address
    assert rebased.chunk(1).offset == 0
    assert rebased.chunk(1).buffers()[2].address != parent.buffers()[2].address
    assert rebased.to_pylist() == ["aa", "bb", "cc", "dd"]


def test_write_engine_parquet_and_table_stream_row_groups_and_handle_leading_null_slices(
    monkeypatch, tmp_path
):
    """Streaming `write_engine_parquet` and `write_engine_table` write `WRITE_ROW_GROUP`
    groups, handle leading all-null object slices and 0-row inputs, and remain
    byte-identical to `to_engine_table` when `len(df) <= WRITE_ROW_GROUP`."""
    monkeypatch.setattr(L, "WRITE_ROW_GROUP", 100)

    # (a) 350-row DataFrame with pandas 3 str, Categorical, nullable float, and leading nulls.
    df = pd.DataFrame({
        "peptidoform": [f"P{i}" for i in range(350)],
        "protein": pd.Categorical([f"PROT{i % 5}" for i in range(350)]),
        "score": pd.array([None if i % 10 == 0 else float(i) * 0.5 for i in range(350)], dtype="Float64"),
        "note": pd.Series([None] * 150 + [f"n{i}" for i in range(200)], dtype="object"),
    })
    p_df = tmp_path / "stream_df.parquet"
    L.write_engine_parquet(df, p_df)
    with pq.ParquetFile(p_df) as pf:
        assert pf.num_row_groups == 4
        assert [pf.metadata.row_group(i).num_rows for i in range(4)] == [100, 100, 100, 50]
        assert pf.schema_arrow.field("peptidoform").type == pa.string()
        assert pf.schema_arrow.field("protein").type == pa.string()
        assert pf.schema_arrow.field("note").type == pa.string()
        assert pf.metadata.row_group(0).column(0).compression == "SNAPPY"
        back = pf.read()
    assert back.column("peptidoform").to_pylist() == [f"P{i}" for i in range(350)]
    assert back.column("protein").to_pylist() == [f"PROT{i % 5}" for i in range(350)]
    assert back.column("score").to_pylist() == [None if i % 10 == 0 else float(i) * 0.5 for i in range(350)]
    assert back.column("note").to_pylist() == [None] * 150 + [f"n{i}" for i in range(200)]

    # (b) 0-row DataFrame.
    df_empty = df.iloc[:0].copy()
    p_df_empty = tmp_path / "empty_df.parquet"
    L.write_engine_parquet(df_empty, p_df_empty)
    with pq.ParquetFile(p_df_empty) as pf:
        assert pf.metadata.num_rows == 0
        assert pf.schema_arrow == L.to_engine_table(df_empty).schema
        assert pf.schema_arrow.field("protein").type == pa.string()
        assert pf.schema_arrow.field("score").type == pa.float64()
        if df_empty["peptidoform"].dtype != object:
            assert pf.schema_arrow.field("peptidoform").type == pa.string()
    df_empty_str = pd.DataFrame({"s": pd.Series([], dtype="string")})
    p_df_empty_str = tmp_path / "empty_str_df.parquet"
    L.write_engine_parquet(df_empty_str, p_df_empty_str)
    with pq.ParquetFile(p_df_empty_str) as pf:
        assert pf.metadata.num_rows == 0
        assert pf.schema_arrow.field("s").type == pa.string()

    # (c) 350-row Arrow table with large_string, large_binary, large_list<large_string>,
    # dictionary<values=large_string>, plus a 0-row table.
    tbl = pa.table({
        "s": pa.array([f"s{i}" for i in range(350)], pa.large_string()),
        "b": pa.array([f"b{i}".encode() for i in range(350)], pa.large_binary()),
        "l": pa.array([[f"x{i}", f"y{i}"] for i in range(350)], pa.large_list(pa.large_string())),
        "d": pa.DictionaryArray.from_arrays(
            pa.array([i % 3 for i in range(350)], pa.int8()),
            pa.array(["A", "B", "C"], pa.large_string()),
        ),
    })
    p_tbl = tmp_path / "stream_tbl.parquet"
    L.write_engine_table(tbl, p_tbl)
    with pq.ParquetFile(p_tbl) as pf:
        assert pf.num_row_groups == 4
        assert [pf.metadata.row_group(i).num_rows for i in range(4)] == [100, 100, 100, 50]
        assert pf.schema_arrow.field("s").type == pa.string()
        assert pf.schema_arrow.field("b").type == pa.binary()
        assert pf.schema_arrow.field("l").type == pa.list_(pa.string())
        assert pf.schema_arrow.field("d").type == pa.string()
        assert pf.metadata.row_group(0).column(0).compression == "SNAPPY"
        back_t = pf.read()
    assert back_t.column("s").to_pylist() == [f"s{i}" for i in range(350)]
    assert back_t.column("b").to_pylist() == [f"b{i}".encode() for i in range(350)]
    assert back_t.column("l").to_pylist() == [[f"x{i}", f"y{i}"] for i in range(350)]
    assert back_t.column("d").to_pylist() == [["A", "B", "C"][i % 3] for i in range(350)]

    p_tbl_empty = tmp_path / "empty_tbl.parquet"
    L.write_engine_table(tbl.slice(0, 0), p_tbl_empty)
    with pq.ParquetFile(p_tbl_empty) as pf:
        assert pf.metadata.num_rows == 0
        assert pf.schema_arrow.field("s").type == pa.string()
        assert pf.schema_arrow.field("b").type == pa.binary()
        assert pf.schema_arrow.field("l").type == pa.list_(pa.string())
        assert pf.schema_arrow.field("d").type == pa.string()

    # (d) Byte-identity with whole-table write when len(df) <= WRITE_ROW_GROUP.
    df_small = df.iloc[160:240].reset_index(drop=True)
    p_stream = tmp_path / "small_stream.parquet"
    p_whole = tmp_path / "small_whole.parquet"
    L.write_engine_parquet(df_small, p_stream)
    pq.write_table(L.to_engine_table(df_small), str(p_whole), compression="snappy")
    assert p_stream.read_bytes() == p_whole.read_bytes()


def test_available_ram_bytes_and_pin_thread_env(monkeypatch, tmp_path):
    """`_linux_available_ram_bytes` intersects `MemAvailable` with cgroup v2/v1 limits,
    `available_ram_bytes` returns None or a positive int, and `pin_thread_env` overwrites
    all `THREAD_ENV_VARS`."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16000 kB\nMemAvailable:   10000 kB\n", encoding="utf-8")
    cg2 = tmp_path / "cg2"
    cg1 = tmp_path / "cg1"
    cg2.mkdir()
    cg1.mkdir()

    # cgroup v2 bounded below host MemAvailable.
    (cg2 / "memory.max").write_text(str(6_000_000), encoding="ascii")
    (cg2 / "memory.current").write_text(str(2_000_000), encoding="ascii")
    assert L._linux_available_ram_bytes(str(meminfo), str(cg2), str(cg1)) == 4_000_000

    # cgroup v2 "max" falls through to cgroup v1 bounded below host MemAvailable.
    (cg2 / "memory.max").write_text("max\n", encoding="ascii")
    (cg1 / "memory.limit_in_bytes").write_text(str(5_000_000), encoding="ascii")
    (cg1 / "memory.usage_in_bytes").write_text(str(1_500_000), encoding="ascii")
    assert L._linux_available_ram_bytes(str(meminfo), str(cg2), str(cg1)) == 3_500_000

    # cgroup v1 unbounded sentinel ignored -> host MemAvailable wins.
    (cg1 / "memory.limit_in_bytes").write_text(str(1 << 62), encoding="ascii")
    assert L._linux_available_ram_bytes(str(meminfo), str(cg2), str(cg1)) == 10_000 * 1024

    avail = L.available_ram_bytes()
    assert avail is None or (isinstance(avail, int) and avail > 0)

    for var in L.THREAD_ENV_VARS:
        monkeypatch.setenv(var, "128")
    assert L.pin_thread_env(3) == 3
    for var in L.THREAD_ENV_VARS:
        assert os.environ[var] == "3"


def test_sort_fragments_by_candidate_fast_path_skips_already_sorted_and_catches_disorder(
    monkeypatch, tmp_path
):
    """Already-sorted tables with valid RG stats skip rewriting without creating a temp dir;
    intra-RG disorder, missing stats, and 0-row tables are all handled accurately."""
    import tempfile

    # (a) Already-sorted 4-RG table -> untouched, zero mkdtemp call.
    cid_sorted = np.repeat(np.arange(20, dtype=np.uint32), 4)
    tbl_sorted = pa.table(
        {
            "candidate_id": pa.array(cid_sorted, pa.uint32()),
            "row": pa.array(np.arange(len(cid_sorted), dtype=np.int64)),
        }
    )
    p_sorted = tmp_path / "sorted.parquet"
    pq.write_table(tbl_sorted, p_sorted, row_group_size=20)
    orig_bytes = p_sorted.read_bytes()
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **kw: pytest.fail("fast path must not call mkdtemp")
    )
    assert L.sort_fragments_by_candidate(p_sorted, buckets=8) == len(cid_sorted)
    assert p_sorted.read_bytes() == orig_bytes
    monkeypatch.setattr(tempfile, "mkdtemp", real_mkdtemp)

    # (b) Monotonic RG min/max stats ([0..9], [10..19]) with intra-RG disorder in RG1.
    cid_dis = np.concatenate([np.arange(10, dtype=np.uint32), np.arange(19, 9, -1, dtype=np.uint32)])
    p_dis = tmp_path / "intra_rg_disorder.parquet"
    pq.write_table(
        pa.table({"candidate_id": pa.array(cid_dis, pa.uint32()), "row": pa.array(range(20))}),
        p_dis,
        row_group_size=10,
    )
    assert L.sort_fragments_by_candidate(p_dis, buckets=4) == 20
    assert pq.read_table(p_dis).column("candidate_id").to_pylist() == list(range(20))

    # (c) Sorted table written without statistics -> rewritten to restore valid RG stats.
    p_nostats = tmp_path / "nostats.parquet"
    pq.write_table(tbl_sorted, p_nostats, row_group_size=20, write_statistics=False)
    assert L.sort_fragments_by_candidate(p_nostats, buckets=4) == len(cid_sorted)
    with pq.ParquetFile(p_nostats) as pf:
        idx = pf.schema_arrow.get_field_index("candidate_id")
        for i in range(pf.num_row_groups):
            st = pf.metadata.row_group(i).column(idx).statistics
            assert st is not None and st.has_min_max and st.min is not None and st.max is not None

    # (d) 0-row table -> returns 0 cleanly.
    p_empty = tmp_path / "empty.parquet"
    pq.write_table(tbl_sorted.slice(0, 0), p_empty)
    assert L.sort_fragments_by_candidate(p_empty, buckets=4) == 0


def test_sort_fragments_by_candidate_bounded_writers_two_level_fanout_and_skew(
    monkeypatch, tmp_path
):
    """Hard writer cap holds under recursive two-level sub-partitioning on heavily skewed
    `candidate_id` values, hits the single-candidate fast path, preserves stability and
    schema, writes RGs <= `WRITE_ROW_GROUP`, and leaves no temp/tmp-* artifacts."""
    monkeypatch.setattr(L, "SORT_MAX_OPEN_WRITERS", 4)
    monkeypatch.setattr(L, "SORT_TARGET_BUCKET_ROWS", 40)
    monkeypatch.setattr(L, "SORT_TOTAL_BUFFER_ROWS", 80)
    monkeypatch.setattr(L, "WRITE_ROW_GROUP", 64)

    real_writer = pq.ParquetWriter
    tracker = {"open": 0, "max_open": 0}

    class _CountingWriter(real_writer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._counted_open = True
            tracker["open"] += 1
            tracker["max_open"] = max(tracker["max_open"], tracker["open"])

        def close(self):
            if getattr(self, "_counted_open", False):
                self._counted_open = False
                tracker["open"] -= 1
            return super().close()

    monkeypatch.setattr(pq, "ParquetWriter", _CountingWriter)

    rng = np.random.default_rng(11)
    # 600 rows total: 60 rows of candidate_id=7 (exceeds SORT_TARGET_BUCKET_ROWS=40 ->
    # hits single-candidate streaming fast path), 490 rows in [0..19], 50 rows up to 1_000_000.
    low_other = np.array([c for c in range(20) if c != 7], dtype=np.uint32)
    cid = np.concatenate(
        [
            np.full(60, 7, dtype=np.uint32),
            rng.choice(low_other, size=490, replace=True),
            rng.integers(50_000, 1_000_001, size=50, dtype=np.uint32),
        ]
    )
    perm = rng.permutation(len(cid))
    cid = cid[perm]
    seq = np.arange(len(cid), dtype=np.int64)[perm]
    table = pa.table(
        {
            "candidate_id": pa.array(cid, pa.uint32()),
            "mz": pa.array(seq.astype(np.float64) * 0.25, pa.float64()),
            "name": pa.array([f"n{i}" for i in seq], pa.string()),
            "ion_type": pa.array(["b" if i % 2 == 0 else "y" for i in seq], pa.string()),
            "row": pa.array(seq, pa.int64()),
        }
    )
    p = tmp_path / "skew.parquet"
    pq.write_table(table, p, row_group_size=50)

    assert L.sort_fragments_by_candidate(p, buckets=16) == 600
    assert tracker["max_open"] <= 4
    assert tracker["open"] == 0

    out = pq.read_table(p)
    assert out.schema == table.schema
    got = out.column("candidate_id").to_numpy()
    assert list(got) == sorted(got)
    rows = out.column("row").to_numpy()
    for c in np.unique(cid):
        assert list(rows[got == c]) == list(seq[cid == c])

    with pq.ParquetFile(p) as pf:
        idx = pf.schema_arrow.get_field_index("candidate_id")
        rgs = [pf.metadata.row_group(i) for i in range(pf.num_row_groups)]
        assert all(rg.num_rows <= 64 for rg in rgs)
        mx = [rg.column(idx).statistics.max for rg in rgs]
        mn = [rg.column(idx).statistics.min for rg in rgs]
        assert all(mx[i] <= mn[i + 1] for i in range(len(mx) - 1))

    assert not list(tmp_path.glob("sort_fragments_*"))
    assert not list(tmp_path.glob(f"{p.name}.tmp-*"))


def test_sort_fragments_by_candidate_closes_handles_and_cleans_up_on_error(
    monkeypatch, tmp_path
):
    """Injected failures mid-Pass-1 and mid-Pass-2 close all handles (Windows-safe rmtree),
    leave the original file bytes untouched, and remove all temp dirs and `.tmp-*` files."""
    rng = np.random.default_rng(5)
    cid = rng.integers(0, 50, size=300, dtype=np.uint32)
    p = tmp_path / "err.parquet"
    pq.write_table(
        pa.table({"candidate_id": pa.array(cid, pa.uint32()), "row": pa.array(range(300))}),
        p,
        row_group_size=50,
    )
    orig_bytes = p.read_bytes()

    # Mid-Pass-1 failure inside _flush_bucket_buffers.
    real_flush = L._flush_bucket_buffers
    monkeypatch.setattr(L, "SORT_TOTAL_BUFFER_ROWS", 100)
    calls = {"n": 0}

    def fail_pass1(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom in pass 1")
        return real_flush(*args, **kwargs)

    monkeypatch.setattr(L, "_flush_bucket_buffers", fail_pass1)
    with pytest.raises(RuntimeError, match="boom in pass 1"):
        L.sort_fragments_by_candidate(p, buckets=6)
    assert p.read_bytes() == orig_bytes
    assert not list(tmp_path.glob("sort_fragments_*"))
    assert not list(tmp_path.glob(f"{p.name}.tmp-*"))

    # Mid-Pass-2 failure inside _sort_and_stream_bucket.
    monkeypatch.setattr(L, "_flush_bucket_buffers", real_flush)
    real_stream = L._sort_and_stream_bucket
    calls["n"] = 0

    def fail_pass2(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom in pass 2")
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(L, "_sort_and_stream_bucket", fail_pass2)
    with pytest.raises(RuntimeError, match="boom in pass 2"):
        L.sort_fragments_by_candidate(p, buckets=6)
    assert p.read_bytes() == orig_bytes
    assert not list(tmp_path.glob("sort_fragments_*"))
    assert not list(tmp_path.glob(f"{p.name}.tmp-*"))


def test_sort_fragments_by_candidate_uses_single_pass_no_table_filter(monkeypatch, tmp_path):
    """Pass 1 performs a single O(N) partition without `t.filter(...)`, reading each input
    row group exactly once."""
    import ast
    import inspect

    for fn in (L.sort_fragments_by_candidate, L._partition_parquet):
        tree = ast.parse(inspect.getsource(fn))
        filter_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "filter"
        ]
        assert not filter_calls, f"{fn.__name__} must not call .filter()"

    rng = np.random.default_rng(19)
    cid = np.repeat(np.arange(80, dtype=np.uint32), 5)
    perm = rng.permutation(len(cid))
    cid = cid[perm]
    seq = np.arange(len(cid), dtype=np.int64)[perm]
    p = tmp_path / "single_pass.parquet"
    pq.write_table(
        pa.table({"candidate_id": pa.array(cid, pa.uint32()), "row": pa.array(seq)}),
        p,
        row_group_size=100,
    )

    real_pf = pq.ParquetFile
    rg_reads = {"count": 0}

    class _SpyParquetFile:
        def __init__(self, source, *args, **kwargs):
            self._inner = real_pf(source, *args, **kwargs)
            self._is_src = str(source) == str(p)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def read_row_group(self, i, columns=None, *args, **kwargs):
            if self._is_src:
                rg_reads["count"] += 1
            return self._inner.read_row_group(i, columns=columns, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", _SpyParquetFile)
    assert L.sort_fragments_by_candidate(p, buckets=8) == 400
    assert rg_reads["count"] == 4

    out = pq.read_table(p)
    got = out.column("candidate_id").to_numpy()
    assert list(got) == sorted(got)
    rows = out.column("row").to_numpy()
    for c in range(80):
        assert list(rows[got == c]) == list(seq[cid == c])


def test_sort_fragments_closes_bucket_file_handle_before_remove(monkeypatch, tmp_path):
    """Leaf `_sort_and_stream_bucket` uses `with pq.ParquetFile(bp)` (never `pq.read_table`)
    and exits the context manager before `os.remove(bp)` (Windows file-lock safety)."""
    bp = tmp_path / "bucket_0000.parquet"
    out_p = tmp_path / "out.parquet"
    tbl = pa.table({
        "candidate_id": pa.array([2, 0, 1, 2, 0], pa.uint32()),
        "row": pa.array([0, 1, 2, 3, 4], pa.int64()),
    })
    pq.write_table(tbl, bp)

    events = []
    real_pf = pq.ParquetFile
    real_remove = os.remove

    class _TrackingPF:
        def __init__(self, path, *args, **kwargs):
            self._inner = real_pf(path, *args, **kwargs)
            self._track = str(path) == str(bp)

        def __enter__(self):
            if self._track:
                events.append("enter")
            return self

        def __exit__(self, *exc):
            self._inner.close()
            if self._track:
                events.append("exit")

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _forbid_read_table(*args, **kwargs):
        raise AssertionError("pq.read_table must not be called in _sort_and_stream_bucket")

    def _track_remove(path):
        if str(path) == str(bp):
            events.append("remove")
        return real_remove(path)

    monkeypatch.setattr(pq, "ParquetFile", _TrackingPF)
    monkeypatch.setattr(pq, "read_table", _forbid_read_table)
    monkeypatch.setattr(os, "remove", _track_remove)

    with pq.ParquetWriter(str(out_p), tbl.schema, compression="snappy") as writer:
        written = L._sort_and_stream_bucket(
            str(bp), writer, tbl.schema, target_bucket_rows=100, work=str(tmp_path), depth=0
        )

    assert written == 5
    assert not bp.exists()
    # First enter/exit is _candidate_id_range; final enter/exit is leaf read immediately before remove.
    assert events[-3:] == ["enter", "exit", "remove"]
    with pq.ParquetFile(out_p) as _pf:
        assert _pf.read().column("candidate_id").to_pylist() == [0, 0, 1, 2, 2]


def _naive_annotate_precursors(df, table):
    out = df.copy()
    protein = out["protein"].astype(str)
    if "label" in out.columns:
        decoy = (out["label"].astype(str) == "decoy") & protein.str.startswith("DECOY_")
        if decoy.any():
            protein = protein.where(~decoy, protein.str.slice(6))
    codes, keys = pd.factorize(protein, sort=False)
    cells = [L.lookup_annotation(table, k) for k in keys]
    for j, c in enumerate(L.ANNOTATION_COLUMNS):
        values = np.array([cell[j] for cell in cells] or [""], dtype=object)
        cats, inverse = np.unique(values, return_inverse=True)
        out[c] = pd.Categorical.from_codes(inverse[codes], categories=list(cats))
    return out


def test_annotate_precursors_categorical_and_decoy_prefix_collision(tmp_path):
    """Categorical fast path matches naive string reference across decoys, shared proteins,
    UNASSIGNED, unused categories, rare target-vs-decoy `DECOY_` collisions, `int8 -> int16`
    widening past 128 proteins, and 0-row DataFrames."""
    # (a) Categorical protein/label with unused category and DECOY_ stripping.
    table = {
        "A_HUMAN": {"protein_ids": "P1", "protein_names": "A_HUMAN", "genes": "GA"},
        "B_HUMAN": {"protein_ids": "P2", "protein_names": "B_HUMAN", "genes": "GB"},
        "UNUSED_PROT": {"protein_ids": "PU", "protein_names": "UNUSED_PROT", "genes": "GU"},
    }
    df_cat = pd.DataFrame({
        "label": pd.Categorical(
            ["target", "decoy", "target", "target", "decoy"],
            categories=["target", "decoy", "unused_lab"],
        ),
        "protein": pd.Categorical(
            ["A_HUMAN", "DECOY_A_HUMAN", "A_HUMAN;B_HUMAN", "UNASSIGNED", "DECOY_B_HUMAN"],
            categories=["A_HUMAN", "DECOY_A_HUMAN", "A_HUMAN;B_HUMAN", "UNASSIGNED", "DECOY_B_HUMAN", "UNUSED_PROT"],
        ),
    })
    ref = _naive_annotate_precursors(df_cat, table)
    got = L.annotate_precursors(df_cat.copy(), table)
    for c in L.ANNOTATION_COLUMNS:
        assert isinstance(got[c].dtype, pd.CategoricalDtype)
        assert list(got[c].cat.categories) == list(ref[c].cat.categories)
        assert got[c].astype(str).tolist() == ref[c].astype(str).tolist()
    p_got = tmp_path / "got.parquet"
    p_ref = tmp_path / "ref.parquet"
    L.write_engine_parquet(got, p_got)
    L.write_engine_parquet(ref, p_ref)
    assert p_got.read_bytes() == p_ref.read_bytes()

    # (b) Rare collision: a target row itself starts with "DECOY_" alongside a decoy row sharing it.
    coll_table = {
        "DECOY_REAL": {"protein_ids": "P_TGT", "protein_names": "DECOY_REAL", "genes": "GT"},
        "REAL": {"protein_ids": "P_STRIP", "protein_names": "REAL", "genes": "GS"},
    }
    df_coll = pd.DataFrame({
        "label": pd.Categorical(["target", "decoy", "target"]),
        "protein": pd.Categorical(["DECOY_REAL", "DECOY_REAL", "REAL"]),
    })
    ref_coll = _naive_annotate_precursors(df_coll, coll_table)
    got_coll = L.annotate_precursors(df_coll.copy(), coll_table)
    for c in L.ANNOTATION_COLUMNS:
        assert list(got_coll[c].cat.categories) == list(ref_coll[c].cat.categories)
        assert got_coll[c].astype(str).tolist() == ref_coll[c].astype(str).tolist()
    assert got_coll["protein_ids"].astype(str).tolist() == ["P_TGT", "P_STRIP", "P_STRIP"]

    # (c) 126 distinct proteins (max int8 category count in pandas 3.0) with 3 collisions
    # forces int8 -> int16 widening (126 + 3 = 129 > 127) without overflow.
    prots_126 = [f"P{i:03d}" for i in range(123)] + ["DECOY_X", "DECOY_Y", "DECOY_Z"]
    wide_table = {p: {"protein_ids": f"ID_{p}", "protein_names": p, "genes": f"G_{p}"} for p in prots_126}
    for s in ("X", "Y", "Z"):
        wide_table[s] = {"protein_ids": f"ID_{s}", "protein_names": s, "genes": f"G_{s}"}
    df_wide = pd.DataFrame({
        "label": pd.Categorical(["target"] * 126 + ["decoy"] * 3),
        "protein": pd.Categorical(
            prots_126 + ["DECOY_X", "DECOY_Y", "DECOY_Z"], categories=prots_126
        ),
    })
    assert df_wide["protein"].cat.codes.dtype == np.int8
    ref_wide = _naive_annotate_precursors(df_wide, wide_table)
    got_wide = L.annotate_precursors(df_wide.copy(), wide_table)
    for c in L.ANNOTATION_COLUMNS:
        assert list(got_wide[c].cat.categories) == list(ref_wide[c].cat.categories)
        assert got_wide[c].astype(str).tolist() == ref_wide[c].astype(str).tolist()
    assert got_wide["protein_ids"].astype(str).tolist()[-6:] == [
        "ID_DECOY_X", "ID_DECOY_Y", "ID_DECOY_Z", "ID_X", "ID_Y", "ID_Z"
    ]

    # (d) 0-row DataFrame.
    df_empty = df_cat.iloc[:0].copy()
    got_empty = L.annotate_precursors(df_empty, table)
    for c in L.ANNOTATION_COLUMNS:
        assert isinstance(got_empty[c].dtype, pd.CategoricalDtype)
        assert len(got_empty[c]) == 0
        assert list(got_empty[c].cat.categories) == [""]


def test_annotation_table_from_precursors_categorical_dedup():
    """`drop_duplicates()` runs on compact Categoricals and matches naive string reference."""
    df = pd.DataFrame({
        "label": pd.Categorical(["target", "decoy", "target", "target", "target"]),
        "protein": pd.Categorical(["A", "A", "A", "EMPTY", "B"]),
        "protein_ids": pd.Categorical(["P1", "P_DEC", "P1", "", "P2;P3"]),
        "protein_names": pd.Categorical(["NA", "N_DEC", "NA", "", "NB"]),
        "genes": pd.Categorical(["GA", "G_DEC", "GA", "", ""]),
    })
    got = L.annotation_table_from_precursors(df)
    assert got == {
        "A": {"protein_ids": "P1", "protein_names": "NA", "genes": "GA"},
        "B": {"protein_ids": "P2;P3", "protein_names": "NB", "genes": ""},
    }
    # No target category present -> empty dict.
    df_no_tgt = df.copy()
    df_no_tgt["label"] = pd.Categorical(["decoy"] * len(df))
    assert L.annotation_table_from_precursors(df_no_tgt) == {}
