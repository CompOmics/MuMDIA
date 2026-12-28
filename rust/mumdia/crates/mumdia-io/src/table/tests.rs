use super::*;

/// `f64_widening` reads an f64 column exactly as `f64` does and an f32 column as its
/// values widened by `f64::from`, a null as NaN, through both readers; any other type
/// is refused as `f64` refuses it.
#[test]
fn the_widening_getter_reads_f64_as_stored_and_f32_widened() {
    let dir = std::env::temp_dir().join(format!("mumdia_widen_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("w.parquet").to_str().unwrap().to_string();
    let n = SCALAR_BATCH_ROWS + 7;
    // 0.1 and friends are not representable in f32, so a widened value is visibly the
    // f32's own value and not the f64 it was narrowed from.
    let f64s: Vec<f64> = (0..n).map(|i| i as f64 * 0.1 + 1e-9).collect();
    let f32s: Vec<f32> = f64s.iter().map(|&v| v as f32).collect();
    let mut w = TableWriter::new(&p).with_row_group_rows(5000);
    w.write_cols(vec![
        Col::F64("d".into(), f64s.clone()),
        Col::F32("s".into(), f32s.clone()),
        Col::OptF32(
            "os".into(),
            (0..n).map(|i| (i % 5 != 0).then_some(f32s[i])).collect(),
        ),
        Col::I32("i".into(), vec![1; n]),
    ])
    .unwrap();
    w.close().unwrap();
    let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let widened: Vec<f64> = f32s.iter().map(|&v| f64::from(v)).collect();
    let opt: Vec<f64> = (0..n)
        .map(|i| if i % 5 != 0 { widened[i] } else { f64::NAN })
        .collect();
    let tf = TableFile::open(&p).unwrap();
    let t = Table::read(&p).unwrap();
    assert_eq!(bits(tf.f64_widening("d").unwrap()), bits(f64s.clone()));
    assert_eq!(bits(t.f64_widening("d").unwrap()), bits(f64s));
    assert_eq!(bits(tf.f64_widening("s").unwrap()), bits(widened.clone()));
    assert_eq!(bits(t.f64_widening("s").unwrap()), bits(widened));
    assert_eq!(bits(tf.f64_widening("os").unwrap()), bits(opt.clone()));
    assert_eq!(bits(t.f64_widening("os").unwrap()), bits(opt));
    assert!(tf.f64("s").is_err(), "the strict getter still refuses f32");
    let e = format!("{:#}", tf.f64_widening("i").unwrap_err());
    assert!(e.contains("is not f64"), "{e}");
    assert!(t.f64_widening("i").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The row gathers are the whole-column getters indexed at the rows, across row-group
/// and batch boundaries; a NULL in a required column is refused with its absolute row
/// wherever it is, and an f64 NULL reads as NaN, as the getters do.
#[test]
fn the_row_gathers_are_the_getters_at_those_rows() {
    let dir = std::env::temp_dir().join(format!("mumdia_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("g.parquet").to_str().unwrap().to_string();
    let n = SCALAR_BATCH_ROWS * 2 + 11;
    let mut w = TableWriter::new(&p).with_row_group_rows(5000);
    w.write_cols(vec![
        Col::U32("u".into(), (0..n as u32).map(|i| i * 3).collect()),
        Col::I32("i".into(), (0..n as i32).map(|i| -i).collect()),
        Col::F64("f".into(), (0..n).map(|i| i as f64 * 0.5).collect()),
        Col::Str("s".into(), (0..n).map(|i| format!("r{i}")).collect()),
        Col::OptF64(
            "of".into(),
            (0..n).map(|i| (i % 7 != 0).then_some(i as f64)).collect(),
        ),
    ])
    .unwrap();
    w.close().unwrap();
    let t = TableFile::open(&p).unwrap();
    let rows: Vec<usize> = vec![
        0,
        1,
        4999,
        5000,
        SCALAR_BATCH_ROWS - 1,
        SCALAR_BATCH_ROWS,
        n - 1,
    ];
    let at = |v: Vec<u64>| rows.iter().map(|&r| v[r]).collect::<Vec<u64>>();
    assert_eq!(
        t.u32_rows("u", &rows).unwrap(),
        rows.iter()
            .map(|&r| t.u32("u").unwrap()[r])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        t.i32_rows("i", &rows).unwrap(),
        rows.iter()
            .map(|&r| t.i32("i").unwrap()[r])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        t.f64_rows("f", &rows)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        at(t.f64("f").unwrap().iter().map(|v| v.to_bits()).collect())
    );
    assert_eq!(
        t.f64_rows("of", &rows)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        at(t.f64("of").unwrap().iter().map(|v| v.to_bits()).collect()),
        "a NULL reads as NaN"
    );
    assert_eq!(
        t.str_rows("s", &rows).unwrap(),
        rows.iter()
            .map(|&r| t.str("s").unwrap()[r].clone())
            .collect::<Vec<_>>()
    );
    // The flat form holds the same values, in the same order, and an empty pick is the
    // single leading offset.
    let (off, txt) = t.str_flat_rows("s", &rows).unwrap();
    assert_eq!(off.len(), rows.len() + 1);
    assert_eq!(
        (0..rows.len())
            .map(|j| txt[off[j]..off[j + 1]].to_string())
            .collect::<Vec<_>>(),
        t.str_rows("s", &rows).unwrap()
    );
    assert_eq!(t.str_flat_rows("s", &[]).unwrap(), (vec![0], String::new()));
    assert!(t.u32_rows("u", &[]).unwrap().is_empty());
    // The folding visitor sees every value once, in order.
    let mut seen: Vec<u64> = Vec::new();
    t.visit_f64("of", |first, v| {
        assert_eq!(first, seen.len());
        seen.extend(v.iter().map(|x| x.to_bits()));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        seen,
        t.f64("of")
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    // Out of order, past the end, the wrong type.
    assert!(t.u32_rows("u", &[3, 2]).is_err());
    let e = t.u32_rows("u", &[n]).unwrap_err().to_string();
    assert!(e.contains("past the end"), "{e}");
    let e = t.i32_rows("u", &[0]).unwrap_err().to_string();
    assert!(e.contains("is not i32"), "{e}");
    let e = t.u32_rows("missing", &[0]).unwrap_err().to_string();
    assert!(e.contains("missing"), "{e}");

    // A NULL in a required column, far from any requested row, is refused with its
    // absolute row, as the whole-column getter refuses it.
    let q = dir.join("nulls.parquet").to_str().unwrap().to_string();
    let mut w = TableWriter::new(&q).with_row_group_rows(5000);
    let null_at = SCALAR_BATCH_ROWS + 3;
    w.write_cols(vec![Col::OptStr(
        "s".into(),
        (0..n)
            .map(|i| (i != null_at).then(|| format!("r{i}")))
            .collect(),
    )])
    .unwrap();
    w.close().unwrap();
    let t = TableFile::open(&q).unwrap();
    let whole = t.str("s").unwrap_err().to_string();
    let picked = t.str_rows("s", &[0]).unwrap_err().to_string();
    assert!(picked.contains(&format!("row {null_at}")), "{picked}");
    assert_eq!(picked, whole);
    assert_eq!(t.str_flat_rows("s", &[0]).unwrap_err().to_string(), whole);
    std::fs::remove_dir_all(&dir).ok();
}

/// `str_interned` is `str` plus a first-appearance map, read through the dictionary:
/// `values[ids[r]]` must be row `r`'s string for every row, the ids must be assigned in
/// first-appearance order, row groups and batch boundaries must not matter, and a NULL
/// must be refused with its absolute row, as `str` refuses it.
#[test]
fn a_null_or_out_of_range_dictionary_key_is_a_null_row_not_a_panic() {
    use arrow::array::{DictionaryArray, Int32Array};
    use arrow::buffer::{NullBuffer, ScalarBuffer};
    use arrow::datatypes::Int32Type;
    // Rows 1 and 2 are NULL, and their key slots hold what a NULL slot may hold: a
    // negative number and one past the dictionary's end.
    let keys = Int32Array::new(
        ScalarBuffer::from(vec![0, -1, 7, 1, 0]),
        Some(NullBuffer::from(vec![true, false, false, true, true])),
    );
    let values: ArrayRef = Arc::new(StringArray::from(vec!["y3", "b4"]));
    let col: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap());
    let view = StrBatch::of(&col).unwrap();
    let mut interner = StrInterner::new();
    interner.begin(&view);
    let ids: Vec<Option<u32>> = (0..5).map(|k| interner.row(&view, k)).collect();
    assert_eq!(ids, [Some(0), None, None, Some(1), Some(0)]);
    // A key that is no index, in a slot that claims to be valid, is refused as well.
    let bad = StrBatch::Dict {
        keys: &[-3, 9, 1],
        key_nulls: None,
        values: match &view {
            StrBatch::Dict { values, .. } => values,
            StrBatch::Plain(_) => unreachable!("built as a dictionary"),
        },
    };
    interner.begin(&bad);
    assert_eq!(
        (0..3).map(|k| interner.row(&bad, k)).collect::<Vec<_>>(),
        [None, None, Some(1)]
    );
}

#[test]
fn str_interned_is_str_through_a_first_appearance_dictionary() {
    let dir = std::env::temp_dir().join(format!("mumdia_str_interned_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("s.parquet").to_str().unwrap().to_string();
    let n = SCALAR_BATCH_ROWS + 7;
    let pool = ["P3", "P1", "", "P2", "UNASSIGNED"];
    let rows: Vec<String> = (0..n)
        .map(|i| pool[(i * 7 + i / 3) % 5].to_string())
        .collect();
    let mut w = TableWriter::new(&p).with_row_group_rows(1000);
    w.write_cols(vec![
        Col::Str("s".into(), rows.clone()),
        Col::U32("x".into(), (0..n as u32).collect()),
    ])
    .unwrap();
    w.close().unwrap();
    let t = TableFile::open(&p).unwrap();
    let (ids, values) = t.str_interned("s").unwrap();
    assert_eq!(ids.len(), n);
    let mut first: Vec<String> = Vec::new();
    for r in &rows {
        if !first.contains(r) {
            first.push(r.clone());
        }
    }
    assert_eq!(values, first, "ids are not in first-appearance order");
    for (r, id) in rows.iter().zip(&ids) {
        assert_eq!(&values[*id as usize], r);
    }
    assert_eq!(t.str("s").unwrap(), rows);
    // On a span, too: the interning sees only the span's rows.
    let sp = t.span(SCALAR_BATCH_ROWS - 3, 9).unwrap();
    let (sids, svals) = sp.str_interned("s").unwrap();
    let want: Vec<String> = rows[SCALAR_BATCH_ROWS - 3..SCALAR_BATCH_ROWS + 6].to_vec();
    let got: Vec<String> = sids.iter().map(|&i| svals[i as usize].clone()).collect();
    assert_eq!(got, want);
    // A non-string column is refused by type, as `str` refuses it.
    let err = t.str_interned("x").unwrap_err().to_string();
    assert!(err.contains("not utf8"), "{err}");
    assert!(t.str_interned("nope").is_err());

    // A NULL in the second batch is named by its absolute row.
    let q = dir.join("null.parquet").to_str().unwrap().to_string();
    let mut vals: Vec<Option<String>> = rows.iter().cloned().map(Some).collect();
    vals[SCALAR_BATCH_ROWS + 2] = None;
    write_table(&q, vec![Col::OptStr("s".into(), vals)]).unwrap();
    let err = TableFile::open(&q)
        .unwrap()
        .str_interned("s")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(&format!("NULL at row {}", SCALAR_BATCH_ROWS + 2)),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `LargeUtf8` column (pyarrow `large_string`) reads through every string getter
/// exactly as the same values written `Utf8`.
#[test]
fn large_utf8_columns_read_as_utf8() {
    use arrow::array::LargeStringArray;
    let dir = std::env::temp_dir().join(format!("mumdia_large_utf8_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("large.parquet").to_str().unwrap().to_string();
    let vals: Vec<Option<&str>> = vec![
        Some("PEPTIDE"),
        Some(""),
        Some("decoy"),
        None,
        Some("PEPTIDE"),
    ];
    let req: Vec<&str> = vals.iter().map(|v| v.unwrap_or("x")).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::LargeUtf8, false),
        Field::new("o", DataType::LargeUtf8, true),
        Field::new("id", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(LargeStringArray::from(req.clone())),
            Arc::new(LargeStringArray::from(vals.clone())),
            Arc::new(UInt32Array::from(vec![0u32, 1, 2, 3, 4])),
        ],
    )
    .unwrap();
    let mut w = ArrowWriter::try_new(std::fs::File::create(&p).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let want: Vec<String> = req.iter().map(|s| s.to_string()).collect();
    let t = TableFile::open(&p).unwrap();
    assert_eq!(t.schema.field(0).data_type(), &DataType::Utf8);
    assert_eq!(t.str("s").unwrap(), want);
    assert_eq!(
        t.str_eq("s", "PEPTIDE").unwrap(),
        [true, false, false, false, true]
    );
    let (ids, names) = t.str_interned("s").unwrap();
    let back: Vec<String> = ids.iter().map(|&i| names[i as usize].clone()).collect();
    assert_eq!(back, want);
    let opt = t.opt_str("o").unwrap();
    assert_eq!(
        opt,
        vals.iter()
            .map(|v| v.map(str::to_string))
            .collect::<Vec<_>>()
    );
    let (off, data) = t.str_flat("s").unwrap();
    assert_eq!(&data[off[2]..off[3]], "decoy");
    assert_eq!(t.str_rows("s", &[0, 2]).unwrap(), ["PEPTIDE", "decoy"]);
    assert_eq!(t.str_flat_rows("s", &[2]).unwrap().1, "decoy");
    assert_eq!(t.u32("id").unwrap(), [0, 1, 2, 3, 4]);
    // The whole-table reader and the offset-index reload take the same footer.
    assert_eq!(Table::read(&p).unwrap().str("s").unwrap(), want);
    assert_eq!(
        Table::read_cols(&p, &["s"]).unwrap().str("s").unwrap(),
        want
    );
    let indexed = t.load_offset_index().unwrap();
    assert_eq!(indexed.schema().field(0).data_type(), &DataType::Utf8);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write `n` rows (`id` u32 and a list column `v` of `id % 5 + 1` floats) with the given
/// row-group size, many small data pages, and the offset index on or off.
fn write_parts_fixture(path: &str, n: usize, row_group: usize, offset_index: bool) {
    use parquet::file::properties::EnabledStatistics;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new(
            "v",
            DataType::LargeList(Arc::new(Field::new_list_field(DataType::Float32, true))),
            false,
        ),
    ]));
    let mut lb = LargeListBuilder::new(Float32Builder::new());
    for i in 0..n {
        for k in 0..(i % 5 + 1) {
            lb.values().append_value(i as f32 + k as f32 * 0.25);
        }
        lb.append(true);
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from((0..n as u32).collect::<Vec<_>>())),
            Arc::new(lb.finish()),
        ],
    )
    .unwrap();
    let mut props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group))
        .set_data_page_row_count_limit(97)
        .set_write_batch_size(97);
    if !offset_index {
        props = props
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true);
    }
    let file = std::fs::File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(file, schema, Some(props.build())).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Every row of a part set, in order: the ids and the flattened list values.
fn read_parts(parts: &[TableFile]) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    for p in parts {
        assert_eq!(
            p.u32("id").unwrap().len(),
            p.nrows,
            "a part's nrows is its rows"
        );
        ids.extend(p.u32("id").unwrap());
        vals.extend(p.list_f32_flat("v").unwrap().1);
    }
    (ids, vals)
}

/// `row_parts` is a partition of the handle's rows, in order, whatever the layout: many
/// row groups (merged), one large row group with an offset index (split), one without
/// (kept whole), and a span handle (clipped to the span).
#[test]
fn row_parts_partition_the_rows_in_order_and_split_only_where_pages_can_be_skipped() {
    let dir = std::env::temp_dir().join(format!("mumdia_row_parts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = 20_000usize;
    let whole_ref = |p: &str| {
        let t = TableFile::open(p).unwrap();
        (t.u32("id").unwrap(), t.list_f32_flat("v").unwrap().1)
    };

    // Many row groups: parts are merged runs of whole groups.
    let many = dir.join("many.parquet").to_str().unwrap().to_string();
    write_parts_fixture(&many, n, 700, true);
    let t = TableFile::open(&many).unwrap();
    let parts = t.row_parts(6).unwrap();
    assert!(parts.len() > 1 && parts.len() <= 8, "{} parts", parts.len());
    assert_eq!(read_parts(&parts), whole_ref(&many));

    // One row group WITH an offset index: split inside the group.
    let one = dir.join("one.parquet").to_str().unwrap().to_string();
    write_parts_fixture(&one, n, n, true);
    let t = TableFile::open(&one).unwrap();
    let parts = t.row_parts(8).unwrap();
    assert_eq!(
        parts.len(),
        8,
        "an indexed group splits into the requested parts"
    );
    assert_eq!(read_parts(&parts), whole_ref(&one));

    // One row group WITHOUT an offset index: never split, one part.
    let flat = dir.join("flat.parquet").to_str().unwrap().to_string();
    write_parts_fixture(&flat, n, n, false);
    let t = TableFile::open(&flat).unwrap();
    let parts = t.row_parts(8).unwrap();
    assert_eq!(
        parts.len(),
        1,
        "no offset index, so no split inside the group"
    );
    assert_eq!(read_parts(&parts), whole_ref(&flat));

    // A span of each: the parts cover exactly the span's rows.
    for p in [&many, &one, &flat] {
        let t = TableFile::open(p).unwrap();
        let (a, len) = (1_234usize, 9_876usize);
        let sp = t.span(a, len).unwrap();
        let parts = sp.row_parts(5).unwrap();
        let (ids, vals) = read_parts(&parts);
        assert_eq!(ids, (a as u32..(a + len) as u32).collect::<Vec<_>>(), "{p}");
        assert_eq!(vals, sp.list_f32_flat("v").unwrap().1, "{p}");
    }
    // Degenerate requests.
    let t = TableFile::open(&one).unwrap();
    assert_eq!(t.row_parts(1).unwrap().len(), 1);
    assert_eq!(t.row_parts(0).unwrap().len(), 1);
    assert!(read_parts(&t.span(5, 0).unwrap().row_parts(4).unwrap())
        .0
        .is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Calling `row_parts` across many disjoint spans of an indexed file must parse and retain
/// at most one offset-indexed footer shared by `Arc`, never one copy per span (the OOM
/// mechanism triggered when `shadow::read_fragments` split thousands of `sub-library` spans).
#[test]
fn row_parts_shares_cached_offset_index_across_many_spans() {
    let dir = std::env::temp_dir().join(format!(
        "mumdia_row_parts_cache_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Indexed multi-RG file: each single-RG span is larger than `target`, triggering a split.
    let rg_rows = 2_000usize;
    let n_rgs = 12usize;
    let indexed_path = dir.join("indexed.parquet").to_str().unwrap().to_string();
    write_parts_fixture(&indexed_path, rg_rows * n_rgs, rg_rows, true);
    let t = TableFile::open(&indexed_path).unwrap();
    let mut all_parts = Vec::new();
    for g in (0..n_rgs).step_by(2) {
        let sp = t.span(g * rg_rows, rg_rows).unwrap();
        let parts = sp.row_parts(4).unwrap();
        assert_eq!(parts.len(), 4, "indexed row group {g} should split into 4");
        all_parts.extend(parts);
    }
    let shared_meta = all_parts[0].meta.metadata();
    for (i, p) in all_parts.iter().enumerate() {
        assert!(
            Arc::ptr_eq(p.meta.metadata(), shared_meta),
            "part {i} allocated a distinct ParquetMetaData instead of sharing the cached offset index"
        );
    }
    let with_idx = t.with_offset_index().unwrap();
    assert!(
        Arc::ptr_eq(with_idx.meta.metadata(), shared_meta),
        "with_offset_index should reuse the already-cached offset-indexed footer"
    );

    // Unindexed file: probing once caches `Absent` and keeps the original footer `Arc`.
    let flat_path = dir.join("flat.parquet").to_str().unwrap().to_string();
    write_parts_fixture(&flat_path, rg_rows * 4, rg_rows, false);
    let tf = TableFile::open(&flat_path).unwrap();
    for g in (0..4).step_by(2) {
        let sp = tf.span(g * rg_rows, rg_rows).unwrap();
        let parts = sp.row_parts(4).unwrap();
        assert_eq!(parts.len(), 1);
        assert!(Arc::ptr_eq(parts[0].meta.metadata(), tf.meta.metadata()));
    }
    let tf_idx = tf.with_offset_index().unwrap();
    assert!(Arc::ptr_eq(tf_idx.meta.metadata(), tf.meta.metadata()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_rows_reads_exactly_the_span_and_stats_describe_the_groups() {
    let dir = std::env::temp_dir().join(format!("mumdia_table_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("ten.parquet").to_str().unwrap().to_string();
    // Ten rows in row groups of three: 3, 3, 3, 1.
    let mut w = TableWriter::new(&p).with_row_group_rows(3);
    w.write_cols(vec![
        Col::U32("id".into(), (0..10).collect()),
        Col::F64("v".into(), (0..10).map(|i| i as f64 * 1.5).collect()),
    ])
    .unwrap();
    w.close().unwrap();

    let stats = TableFile::open(&p).unwrap().row_group_stats("v").unwrap();
    assert_eq!(
        stats.iter().map(|s| s.rows).collect::<Vec<_>>(),
        vec![3, 3, 3, 1]
    );
    assert_eq!((stats[1].min, stats[1].max), (Some(4.5), Some(7.5)));
    assert_eq!((stats[3].min, stats[3].max), (Some(13.5), Some(13.5)));
    assert!(RowGroupStats::sorted_by_column(&stats));
    let ids = TableFile::open(&p).unwrap().row_group_stats("id").unwrap();
    assert_eq!((ids[2].min, ids[2].max), (Some(6.0), Some(8.0)));

    // Rows 4..9 start inside the second group and end inside the third.
    let part = TableFile::open_rows(&p, 4, 5).unwrap();
    assert_eq!(part.nrows, 5);
    assert_eq!(part.u32("id").unwrap(), vec![4, 5, 6, 7, 8]);
    assert_eq!(part.f64("v").unwrap(), vec![6.0, 7.5, 9.0, 10.5, 12.0]);
    let mut seen = 0;
    part.for_each_batch(Some(&["id"]), 2, |b| {
        seen += b.num_rows();
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, 5);
    // A span that is exactly one whole group, an empty span, and one past the end.
    assert_eq!(
        TableFile::open_rows(&p, 3, 3).unwrap().u32("id").unwrap(),
        vec![3, 4, 5]
    );
    assert!(TableFile::open_rows(&p, 0, 0)
        .unwrap()
        .u32("id")
        .unwrap()
        .is_empty());
    assert!(TableFile::open_rows(&p, 8, 5).is_err());
    // A span whose end does not fit a usize is refused by name, not by an overflow.
    let e = TableFile::open(&p)
        .unwrap()
        .span(usize::MAX, 2)
        .err()
        .unwrap();
    assert!(e.to_string().contains("lies outside"), "{e}");
    // A handle that asked for the offset index does not read the footer for it again,
    // and neither do its spans; a plain handle and its spans have not asked.
    let plain = TableFile::open(&p).unwrap();
    assert!(!plain.offset_index_tried && !plain.span(0, 4).unwrap().offset_index_tried);
    let indexed = plain.with_offset_index().unwrap();
    assert!(indexed.offset_index_tried && indexed.span(0, 4).unwrap().offset_index_tried);
    assert_eq!(
        indexed.span(4, 5).unwrap().u32("id").unwrap(),
        vec![4, 5, 6, 7, 8]
    );
    // A column the file does not have is an error whatever the number of row groups:
    // on a table without rows the search of each group's columns never ran.
    assert!(plain.row_group_stats("nope").is_err());
    let empty = dir.join("empty.parquet").to_str().unwrap().to_string();
    write_table(&empty, vec![Col::U32("id".into(), Vec::new())]).unwrap();
    let t = TableFile::open(&empty).unwrap();
    assert!(t.row_group_stats("id").unwrap().iter().all(|s| s.rows == 0));
    assert!(t.row_group_stats("nope").is_err());
}

#[test]
fn row_group_rows_and_required_leaves_describe_the_footer() {
    // compete reuses a features file's bytes only when both hold (docs/11), so each is
    // pinned here on its own: the row-group sizes in file order, also through a span
    // handle, and REQUIRED leaves for plain columns but not for an optional one.
    let dir = std::env::temp_dir().join(format!("mumdia_table_footer_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let req = dir.join("required.parquet").to_str().unwrap().to_string();
    let mut w = TableWriter::new(&req).with_row_group_rows(4);
    w.write_cols(vec![
        Col::U32("id".into(), (0..10).collect()),
        Col::F64("v".into(), (0..10).map(|i| i as f64).collect()),
        Col::Str("s".into(), (0..10).map(|i| format!("s{i}")).collect()),
    ])
    .unwrap();
    w.close().unwrap();
    let t = TableFile::open(&req).unwrap();
    assert_eq!(t.row_group_rows(), vec![4, 4, 2]);
    assert_eq!(
        TableFile::open_rows(&req, 5, 2).unwrap().row_group_rows(),
        vec![4, 4, 2]
    );
    assert!(t.all_leaves_required());

    let opt = dir.join("optional.parquet").to_str().unwrap().to_string();
    write_table(
        &opt,
        vec![
            Col::U32("id".into(), vec![0, 1]),
            Col::OptF64("v".into(), vec![Some(1.0), Some(2.0)]),
        ],
    )
    .unwrap();
    let t = TableFile::open(&opt).unwrap();
    assert_eq!(t.row_group_rows(), vec![2]);
    assert!(!t.all_leaves_required());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn roundtrip_mixed_columns() {
    // Unique per process: a fixed name races when two `cargo test` runs share a
    // machine, which is the convention docs/14 states and four other test modules
    // already follow.
    let dir = std::env::temp_dir().join(format!("mumdia_table_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.parquet");
    let p = path.to_str().unwrap();
    let n = write_table(
        p,
        vec![
            Col::U32("id".into(), vec![1, 2, 3]),
            Col::F64("mz".into(), vec![100.0, 200.5, 300.25]),
            Col::Str("name".into(), vec!["a".into(), "b".into(), "c".into()]),
            Col::OptF64("cal".into(), vec![Some(1.0), None, Some(3.0)]),
            Col::ListF32("trace".into(), vec![vec![1.0, 2.0], vec![], vec![9.0]]),
            Col::LargeListF32("big".into(), vec![vec![5.0], vec![6.0, 7.0], vec![]]),
        ],
    )
    .unwrap();
    assert_eq!(n, 3);
    let t = Table::read(p).unwrap();
    assert_eq!(t.nrows, 3);
    assert_eq!(t.u32("id").unwrap(), vec![1, 2, 3]);
    assert_eq!(t.f64("mz").unwrap()[2], 300.25);
    assert_eq!(t.str("name").unwrap()[1], "b");
    assert_eq!(t.opt_f64("cal").unwrap(), vec![Some(1.0), None, Some(3.0)]);
    assert_eq!(t.list_f32("trace").unwrap()[0], vec![1.0, 2.0]);
    assert!(t.list_f32("trace").unwrap()[1].is_empty());
    // LargeListF32 (64-bit offsets) reads back through the same list_f32 path.
    assert_eq!(t.list_f32("big").unwrap()[1], vec![6.0, 7.0]);
    assert!(t.list_f32("big").unwrap()[2].is_empty());
}

#[test]
fn str_flat_rows_matches_str_rows_and_preserves_errors() {
    let dir = std::env::temp_dir().join(format!("mumdia_str_flat_rows_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("multi.parquet").to_str().unwrap().to_string();
    let n = SCALAR_BATCH_ROWS + 25;
    let vals: Vec<String> = (0..n)
        .map(|i| match i % 11 {
            0 => String::new(),
            3 => format!("π_{i}"),
            _ => format!("row_{i:06}"),
        })
        .collect();
    let mut w = TableWriter::new(&p).with_row_group_rows(5_000);
    w.write_cols(vec![
        Col::Str("s".into(), vals.clone()),
        Col::U32("id".into(), (0..n as u32).collect()),
    ])
    .unwrap();
    w.close().unwrap();

    let t = TableFile::open(&p).unwrap();
    let dense: Vec<usize> = (10..40).collect();
    let spanning = [
        0,
        5,
        SCALAR_BATCH_ROWS - 1,
        SCALAR_BATCH_ROWS,
        SCALAR_BATCH_ROWS + 12,
        n - 1,
    ];
    for rows in [&[][..], &[7][..], &dense[..], &spanning[..]] {
        let want = t.str_rows("s", rows).unwrap();
        let (off, data) = t.str_flat_rows("s", rows).unwrap();
        assert_eq!(off.len(), rows.len() + 1);
        for &o in &off {
            assert!(data.is_char_boundary(o), "offset {o}");
        }
        let got: Vec<&str> = (0..rows.len()).map(|j| &data[off[j]..off[j + 1]]).collect();
        let want_refs: Vec<&str> = want.iter().map(String::as_str).collect();
        assert_eq!(got, want_refs);
    }

    let sp = t.span(SCALAR_BATCH_ROWS - 5, 20).unwrap();
    let sp_rows = [0, 4, 5, 19];
    let (sp_off, sp_data) = sp.str_flat_rows("s", &sp_rows).unwrap();
    assert_eq!(
        (0..sp_rows.len())
            .map(|j| sp_data[sp_off[j]..sp_off[j + 1]].to_string())
            .collect::<Vec<_>>(),
        sp.str_rows("s", &sp_rows).unwrap()
    );

    // Out-of-order error takes precedence over missing column, matching `gather_rows`.
    let e = t.str_flat_rows("missing", &[3, 2]).unwrap_err().to_string();
    assert!(e.contains("must be strictly ascending"), "{e}");
    let e = t.str_flat_rows("missing", &[]).unwrap_err().to_string();
    assert!(e.contains("missing"), "{e}");
    let e = t.str_flat_rows("missing", &[0]).unwrap_err().to_string();
    assert!(e.contains("missing"), "{e}");
    let e = t.str_flat_rows("id", &[0]).unwrap_err().to_string();
    assert!(e.contains("is not utf8"), "{e}");
    let e = t.str_flat_rows("s", &[n]).unwrap_err().to_string();
    assert!(e.contains("past the end"), "{e}");

    // NULL in an unpicked row is refused with the exact same message as `TableFile::str`.
    let q = dir
        .join("null_unpicked.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let null_at = SCALAR_BATCH_ROWS + 7;
    let mut w = TableWriter::new(&q).with_row_group_rows(5_000);
    w.write_cols(vec![Col::OptStr(
        "s".into(),
        (0..n)
            .map(|i| (i != null_at).then(|| vals[i].clone()))
            .collect(),
    )])
    .unwrap();
    w.close().unwrap();
    let tq = TableFile::open(&q).unwrap();
    let whole = tq.str("s").unwrap_err().to_string();
    assert_eq!(tq.str_flat_rows("s", &[0]).unwrap_err().to_string(), whole);

    let _ = std::fs::remove_dir_all(&dir);
}
