use super::*;
use parquet::basic::Encoding;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_table_enc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// The encodings parquet recorded for one leaf of row group 0, by its dotted path.
fn encodings(path: &str, leaf: &str) -> Vec<Encoding> {
    with_leaf(path, leaf, |c| c.encodings().collect())
}

/// One leaf's compressed chunk size in row group 0. This, not the encoding name, is
/// what the rule is chosen on: a column that falls back part-way still reports
/// RLE_DICTIONARY for the pages written before the fallback.
fn leaf_bytes(path: &str, leaf: &str) -> i64 {
    with_leaf(path, leaf, |c| c.compressed_size())
}

fn with_leaf<T>(
    path: &str,
    leaf: &str,
    f: impl Fn(&parquet::file::metadata::ColumnChunkMetaData) -> T,
) -> T {
    let file = std::fs::File::open(path).unwrap();
    let b = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let rg = b.metadata().row_group(0);
    let c = (0..rg.num_columns())
        .map(|i| rg.column(i))
        .find(|c| c.column_descr().path().string() == leaf)
        .unwrap_or_else(|| panic!("no leaf '{leaf}' in {path}"));
    f(c)
}

/// The row-group cap the assertions below run at. The float rule only applies to a
/// CAPPED writer, so a test that wrote through the uncapped `write_table` would
/// compare the shipped properties against themselves and pass vacuously.
const TEST_ROW_GROUP: usize = 4_096;

/// Write `cols` with parquet-rs's own dictionary defaults: a dictionary on every column,
/// 1 MB limit. The pre-change baseline every assertion below is against. Its data pages
/// are cut the way a capped writer here cuts them ([`writer_props`], "PAGES"), so a
/// comparison against it isolates the dictionary rule.
fn write_with_parquet_defaults(path: &str, cols: Vec<Col>) {
    let (schema, batch) = cols_to_batch(path, cols).unwrap();
    let props = WriterProperties::builder()
        .set_compression(codec())
        .set_max_row_group_row_count(Some(TEST_ROW_GROUP))
        .set_data_page_row_count_limit(data_page_rows(TEST_ROW_GROUP))
        .build();
    let f = std::fs::File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Write `cols` with the SHIPPED properties at the same cap.
fn write_with_shipped_props(path: &str, cols: Vec<Col>) {
    let mut w = TableWriter::new(path).with_row_group_rows(TEST_ROW_GROUP);
    w.write_cols(cols).unwrap();
    w.close().unwrap();
}

fn mixed(n: usize) -> Vec<Col> {
    vec![
        // Near-unique floats: the case the dictionary can never pay for.
        Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.000_007).collect()),
        Col::F32("irt".into(), (0..n).map(|i| i as f32 * 0.5).collect()),
        Col::OptF64("cal".into(), (0..n).map(|i| Some(i as f64)).collect()),
        // Low-cardinality floats: the case a physical-type rule gets wrong. CLAUDE.md
        // records 10-11 constant columns among the 387 Extended features, plus
        // indicator and small-count features carried as f64.
        Col::F64("const_feat".into(), vec![0.5; n]),
        Col::F64(
            "indicator_feat".into(),
            (0..n).map(|i| (i % 2) as f64).collect(),
        ),
        // Run-length ints and a two-valued string: the cases it pays for handsomely.
        Col::I32(
            "candidate_id".into(),
            (0..n).map(|i| (i / 6) as i32).collect(),
        ),
        Col::U32(
            "charge".into(),
            (0..n).map(|i| (i % 3) as u32 + 1).collect(),
        ),
        Col::Str(
            "label".into(),
            (0..n)
                .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                .collect(),
        ),
        Col::ListF32(
            "trace".into(),
            (0..n).map(|i| vec![i as f32, i as f32 + 0.5]).collect(),
        ),
        Col::LargeListF32("big".into(), (0..n).map(|i| vec![i as f32 * 3.0]).collect()),
    ]
}

/// The rule, leaf by leaf, against parquet-rs's defaults on the same values:
/// high-cardinality float leaves shrink, low-cardinality float leaves are untouched
/// (this is the regression a `dictionary_enabled(false)` rule would cause), and no
/// non-float leaf moves by a single byte.
#[test]
fn the_float_limit_shrinks_high_cardinality_leaves_and_touches_nothing_else() {
    let n = 65_536;
    let p = tmp("limited.parquet");
    let q = tmp("defaults.parquet");
    write_with_shipped_props(&p, mixed(n));
    write_with_parquet_defaults(&q, mixed(n));

    // f32/f64, scalar, nullable and inside a List or a LargeList. Every one of these
    // has far more than the 2,048 distinct f64 the limit allows, so it falls back to
    // PLAIN after a short dictionary prefix and comes out materially smaller.
    for leaf in ["mz", "irt", "cal", "trace.list.item", "big.list.item"] {
        let (a, b) = (leaf_bytes(&p, leaf), leaf_bytes(&q, leaf));
        assert!(a < b, "{leaf}: {a} should be below the dictionary's {b}");
    }
    // The low-cardinality float leaves keep the dictionary they had. A rule keyed on
    // physical type rather than cardinality inflates these by 800-12,000%; see
    // `the_rejected_disable_rule_inflates_a_low_cardinality_float_column`.
    for leaf in ["const_feat", "indicator_feat"] {
        assert_eq!(
            leaf_bytes(&p, leaf),
            leaf_bytes(&q, leaf),
            "{leaf} should be byte-for-byte what the dictionary produced"
        );
        assert!(
            encodings(&p, leaf).contains(&Encoding::RLE_DICTIONARY),
            "{leaf} should still be dictionary encoded"
        );
    }
    // No non-float leaf is touched at all: the rule names float leaves only.
    // `candidate_id` is the fragment library's run of repeated values and `label` is
    // two-valued over 203M rows; a global limit would cost both (see
    // `bench_dictionary_rules_by_column_shape`).
    for leaf in ["candidate_id", "charge", "label"] {
        assert_eq!(
            leaf_bytes(&p, leaf),
            leaf_bytes(&q, leaf),
            "{leaf} must be identical to what the default properties wrote"
        );
        assert!(
            encodings(&p, leaf).contains(&Encoding::RLE_DICTIONARY),
            "{leaf} should still be dictionary encoded"
        );
    }
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// An UNCAPPED writer is byte-identical to what parquet-rs's own defaults produce, so
/// every artifact written through `write_table`, `write_batches` or
/// `BatchWriter::new` -- `psms_scored.parquet` among them -- is unchanged by this rule.
/// The limit is a fraction of the chunk, and for an uncapped chunk that fraction is
/// above parquet's own 1 MB, so [`float_dictionary_page_size_limit`] declines to set
/// it rather than RAISING it.
#[test]
fn an_uncapped_write_is_byte_identical_to_the_parquet_defaults() {
    let n = 65_536;
    let p = tmp("uncapped_shipped.parquet");
    let q = tmp("uncapped_defaults.parquet");
    write_table(&p, mixed(n)).unwrap();
    let (schema, batch) = cols_to_batch(&q, mixed(n)).unwrap();
    let props = WriterProperties::builder().set_compression(codec()).build();
    let f = std::fs::File::create(&q).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    assert_eq!(
        std::fs::read(&p).unwrap(),
        std::fs::read(&q).unwrap(),
        "an uncapped write must not move a byte"
    );
    assert!(float_dictionary_page_size_limit(None, 8).is_none());
    // And a chunk so large that half of it exceeds parquet's own 1 MB keeps the
    // default too, for the same reason.
    assert!(float_dictionary_page_size_limit(Some(1_048_576), 8).is_none());
    // The caps the engine actually uses do get a limit, and it tracks the leaf width.
    assert_eq!(
        float_dictionary_page_size_limit(Some(65_536), 8),
        Some(262_144)
    );
    assert_eq!(
        float_dictionary_page_size_limit(Some(65_536), 4),
        Some(131_072)
    );
    assert_eq!(
        float_dictionary_page_size_limit(Some(131_072), 8),
        Some(524_288)
    );
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// The page rule of [`writer_props`]: a capped writer cuts a scalar column's pages by
/// size, so a row group of a narrow column is one page where parquet's default cut it
/// every 20,000 rows, and the values are the ones the default layout holds.
#[test]
fn a_capped_writer_cuts_pages_by_size_not_every_20000_rows() {
    let n: usize = 3 * 65_536;
    let cols = || {
        vec![
            Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.000_7).collect()),
            Col::I32(
                "candidate_id".into(),
                (0..n).map(|i| i as i32 / 3).collect(),
            ),
        ]
    };
    let pages = |path: &str| -> Vec<usize> {
        let (_, meta) = splice_meta(path).unwrap();
        let oi =
            crate::table::offset_index_table(&meta).expect("the writers write an offset index");
        oi.iter()
            .flat_map(|rg| rg.iter().map(|c| c.page_locations().len()))
            .collect()
    };
    let p = tmp("page_rows.parquet");
    let q = tmp("page_rows_default.parquet");
    let mut w = TableWriter::new(&p).with_row_group_rows(65_536);
    w.write_cols(cols()).unwrap();
    w.close().unwrap();
    let (schema, batch) = cols_to_batch(&q, cols()).unwrap();
    let props = WriterProperties::builder()
        .set_compression(codec())
        .set_max_row_group_row_count(Some(65_536))
        .build();
    let f = std::fs::File::create(&q).unwrap();
    let mut dw = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    dw.write(&batch).unwrap();
    dw.close().unwrap();

    // Three row groups of two columns. 65,536 f64 are 512 KB and the indices of a
    // run-length id column far less, both under the 1 MB page size, so each chunk is one
    // page. (`mz` is near-unique, so the plan writes it PLAIN; unplanned, the dictionary
    // fallback would close the dictionary-encoded prefix as a second page.)
    assert_eq!(pages(&p), vec![1; 6]);
    assert!(pages(&q).iter().all(|&k| k >= 4), "{:?}", pages(&q));
    let (a, b) = (Table::read(&p).unwrap(), Table::read(&q).unwrap());
    assert_eq!(a.f64("mz").unwrap(), b.f64("mz").unwrap());
    assert_eq!(
        a.i32("candidate_id").unwrap(),
        b.i32("candidate_id").unwrap()
    );
    // An uncapped writer keeps parquet's 20,000-row pages.
    write_table(&p, cols()).unwrap();
    assert!(pages(&p).iter().all(|&k| k > 1), "{:?}", pages(&p));
    assert_eq!(data_page_rows(65_536), 65_536);
    assert_eq!(data_page_rows(1 << 20), MAX_DATA_PAGE_ROWS);
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// Write `cols` as a capped writer would WITHOUT the plan ([`writer_props`] at `cap`).
fn write_unplanned(path: &str, cols: Vec<Col>, cap: usize) {
    let (schema, batch) = cols_to_batch(path, cols).unwrap();
    let props = writer_props(&schema, Some(cap), None, &[]);
    let f = std::fs::File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Columns for the plan: near-unique scalars and lists, low-cardinality scalars, and a
/// list leaf of ~50 values a row that repeats (a chromatogram trace), whose dictionary
/// the unplanned rule cut at a row-sized limit.
fn planned_cols(n: usize) -> Vec<Col> {
    vec![
        Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.000_7).collect()),
        Col::F64("const_feat".into(), vec![0.5; n]),
        Col::F64("count".into(), (0..n).map(|i| (i % 20) as f64).collect()),
        // Scattered draws from 100,000 values: a dictionary's 17-bit indices beat four
        // PLAIN bytes that snappy cannot shorten. (A leaf whose rows repeat whole runs
        // of values, like the chromatogram `rt` axis, is the opposite case: snappy
        // shortens the PLAIN runs, and that leaf is written PLAIN by its writer.)
        Col::ListF32(
            "trace".into(),
            (0..n)
                .map(|i| {
                    (0..50u64)
                        .map(|j| ((i as u64 * 50 + j).wrapping_mul(2_654_435_761) % 100_000) as f32)
                        .collect()
                })
                .collect(),
        ),
        Col::LargeListF32(
            "big".into(),
            (0..n)
                .map(|i| vec![i as f32 * 3.0, i as f32 * 3.0 + 1.0])
                .collect(),
        ),
    ]
}

/// The plan of a capped writer (F2 of the 2026-09-25 survey): near-unique float leaves,
/// scalar or list, are written PLAIN from the first page; low-cardinality leaves keep
/// exactly the dictionary they had; a repeating list leaf keeps a dictionary sized from
/// its values, not its rows, and comes out smaller; every value is unchanged.
#[test]
fn the_plan_writes_near_unique_floats_plain_and_sizes_list_dictionaries_by_values() {
    let (n, cap) = (65_536usize, 65_536usize);
    let p = tmp("planned.parquet");
    let q = tmp("unplanned.parquet");
    let mut w = TableWriter::new(&p).with_row_group_rows(cap);
    w.write_cols(planned_cols(n)).unwrap();
    w.close().unwrap();
    write_unplanned(&q, planned_cols(n), cap);

    for leaf in ["mz", "big.list.item"] {
        assert!(
            !encodings(&p, leaf).contains(&Encoding::RLE_DICTIONARY),
            "{leaf} is near-unique and should have no dictionary"
        );
        assert!(encodings(&q, leaf).contains(&Encoding::RLE_DICTIONARY));
        assert!(
            leaf_bytes(&p, leaf) < leaf_bytes(&q, leaf),
            "{leaf}: {} against {}",
            leaf_bytes(&p, leaf),
            leaf_bytes(&q, leaf)
        );
    }
    for leaf in ["const_feat", "count"] {
        assert!(encodings(&p, leaf).contains(&Encoding::RLE_DICTIONARY));
        assert_eq!(leaf_bytes(&p, leaf), leaf_bytes(&q, leaf), "{leaf}");
    }
    // 100,000 distinct f32 are 400 KB of dictionary: under the 1 MB the plan leaves a
    // 50-values-a-row leaf, over the 128 KB the row-sized limit gave it.
    assert!(encodings(&p, "trace.list.item").contains(&Encoding::RLE_DICTIONARY));
    assert!(
        leaf_bytes(&p, "trace.list.item") < leaf_bytes(&q, "trace.list.item"),
        "trace: {} against {}",
        leaf_bytes(&p, "trace.list.item"),
        leaf_bytes(&q, "trace.list.item")
    );
    let (a, b) = (Table::read(&p).unwrap(), Table::read(&q).unwrap());
    assert_eq!(a.f64("mz").unwrap(), b.f64("mz").unwrap());
    assert_eq!(a.f64("count").unwrap(), b.f64("count").unwrap());
    assert_eq!(a.list_f32("trace").unwrap(), b.list_f32("trace").unwrap());
    assert_eq!(a.list_f32("big").unwrap(), b.list_f32("big").unwrap());
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// The plan is a function of the first rows, not of the chunks they arrive in: the same
/// rows split any way plan the same encodings, and scalar columns written in chunks that
/// are whole multiples of the encoder's 1,024-value mini-batch make the same file. (A list
/// leaf's page boundaries depend on the chunking with or without a plan;
/// `write_table_matches_one_batch_row_for_row_on_lists` has that.)
#[test]
fn the_plan_depends_on_the_rows_not_the_chunks() {
    let n = 65_536usize;
    let (schema, whole) = cols_to_batch("plan", planned_cols(n)).unwrap();
    let sample = plan_sample_rows(n);
    let one = EncodingPlan::of(&schema, std::slice::from_ref(&whole), sample);
    let mut pieces = Vec::new();
    let mut at = 0usize;
    for k in [0usize, 1, 999, 0, 4_096, 7, 30_000, 30_433] {
        pieces.push(whole.slice(at, k));
        at += k;
    }
    assert_eq!(at, n);
    assert_eq!(one, EncodingPlan::of(&schema, &pieces, sample));
    assert_eq!(one.leaves.len(), 5);
    assert!(one.leaf(&ColumnPath::from("mz")).unwrap().near_unique);
    let trace = ColumnPath::new(vec!["trace".into(), "list".into(), "item".into()]);
    assert_eq!(one.leaf(&trace).unwrap().values_per_row(), 50);

    let scalars = || -> Vec<Col> {
        planned_cols(n)
            .into_iter()
            .filter(|c| matches!(c, Col::F64(..)))
            .collect()
    };
    let p = tmp("plan_whole.parquet");
    let q = tmp("plan_chunked.parquet");
    let mut w = TableWriter::new(&p).with_row_group_rows(n);
    w.write_cols(scalars()).unwrap();
    w.close().unwrap();
    let mut w = TableWriter::new(&q).with_row_group_rows(n);
    let cols = scalars();
    for c in 0..8 {
        let (a, b) = (c * 8_192, (c + 1) * 8_192);
        w.write_cols(cols.iter().map(|col| slice_col(col, a, b)).collect())
            .unwrap();
    }
    w.close().unwrap();
    let (a, b) = (std::fs::read(&p).unwrap(), std::fs::read(&q).unwrap());
    assert!(a == b, "{} bytes against {}", a.len(), b.len());
    assert!(!encodings(&p, "mz").contains(&Encoding::RLE_DICTIONARY));
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// Rows `a..b` of one f64 column, for the chunking test.
fn slice_col(c: &Col, a: usize, b: usize) -> Col {
    match c {
        Col::F64(n, v) => Col::F64(n.clone(), v[a..b].to_vec()),
        _ => unreachable!("the chunking test writes f64 columns only"),
    }
}

/// A table too short for the sample to hold [`PLAN_MIN_VALUES`] values of a scalar leaf
/// plans nothing for it: its file is the unplanned writer's file byte for byte.
#[test]
fn a_sample_too_small_to_plan_leaves_the_unplanned_layout() {
    let cols = || {
        vec![
            Col::F64(
                "mz".into(),
                (0..3_000).map(|i| i as f64 * 1.000_7).collect(),
            ),
            Col::F32("irt".into(), (0..3_000).map(|i| i as f32 * 0.5).collect()),
        ]
    };
    let p = tmp("small_planned.parquet");
    let q = tmp("small_unplanned.parquet");
    let mut w = TableWriter::new(&p).with_row_group_rows(65_536);
    w.write_cols(cols()).unwrap();
    w.close().unwrap();
    write_unplanned(&q, cols(), 65_536);
    assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&q).unwrap());
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// A column named with [`WriteOptions::plain_column`] loses its dictionary on every leaf
/// whatever the plan says, the other columns keep what the plan gave them, the values
/// are unchanged, and a name that is not in the schema is refused when the writer opens.
#[test]
fn a_plain_column_is_written_without_a_dictionary() {
    let n = 20_000usize;
    let cols = || {
        vec![
            Col::U32(
                "candidate_id".into(),
                (0..n).map(|i| (i / 6) as u32).collect(),
            ),
            // One axis per candidate, repeated on each of its six fragment rows: the
            // shape of the chromatogram `rt` list.
            Col::LargeListF32(
                "rt".into(),
                (0..n)
                    .map(|i| (0..40).map(|j| ((i / 6) * 3 + j) as f32 * 0.9).collect())
                    .collect(),
            ),
            Col::LargeListF32(
                "intensity".into(),
                (0..n)
                    .map(|i| (0..40).map(|j| ((i * 13 + j) % 97) as f32).collect())
                    .collect(),
            ),
        ]
    };
    let p = tmp("plain_rt.parquet");
    let q = tmp("planned_rt.parquet");
    let mut w = TableWriter::new(&p)
        .with_row_group_rows(8_192)
        .with_plain_column("rt");
    w.write_cols(cols()).unwrap();
    w.close().unwrap();
    let mut w = TableWriter::new(&q).with_row_group_rows(8_192);
    w.write_cols(cols()).unwrap();
    w.close().unwrap();

    assert!(!encodings(&p, "rt.list.item").contains(&Encoding::RLE_DICTIONARY));
    assert!(encodings(&q, "rt.list.item").contains(&Encoding::RLE_DICTIONARY));
    for leaf in ["candidate_id", "intensity.list.item"] {
        assert_eq!(leaf_bytes(&p, leaf), leaf_bytes(&q, leaf), "{leaf}");
    }
    let (a, b) = (Table::read(&p).unwrap(), Table::read(&q).unwrap());
    assert_eq!(a.list_f32("rt").unwrap(), b.list_f32("rt").unwrap());
    assert_eq!(
        a.list_f32("intensity").unwrap(),
        b.list_f32("intensity").unwrap()
    );

    // Uncapped writers honour it too.
    let (schema, batch) = cols_to_batch(&p, cols()).unwrap();
    let mut bw =
        BatchWriter::with_options(&p, schema.clone(), WriteOptions::new().plain_column("rt"))
            .unwrap();
    bw.write(&batch).unwrap();
    bw.close().unwrap();
    assert!(!encodings(&p, "rt.list.item").contains(&Encoding::RLE_DICTIONARY));
    assert_eq!(
        Table::read(&p).unwrap().list_f32("rt").unwrap(),
        b.list_f32("rt").unwrap()
    );

    let mut w = TableWriter::new(&q).with_plain_column("retention");
    let err = w.write_cols(cols()).unwrap_err().to_string();
    assert!(err.contains("retention"), "{err}");
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// Why [`writer_props`] sets a per-column dictionary page size LIMIT on the float
/// leaves rather than disabling their dictionary. The disable was the first rule
/// written and it keys on physical type, but the discriminator is cardinality: a
/// constant f64 column costs two orders of magnitude more without its dictionary, and
/// the engine has 10-11 of them in every features table.
#[test]
fn the_rejected_disable_rule_inflates_a_low_cardinality_float_column() {
    let n = 65_536;
    let cols = || vec![Col::F64("const_feat".into(), vec![0.5; n])];
    let p = tmp("limit_rule.parquet");
    let q = tmp("disable_rule.parquet");
    write_with_shipped_props(&p, cols());

    let (schema, batch) = cols_to_batch(&q, cols()).unwrap();
    let mut b = WriterProperties::builder()
        .set_compression(codec())
        .set_max_row_group_row_count(Some(TEST_ROW_GROUP));
    for (leaf, _) in float_leaf_paths(&schema) {
        b = b.set_column_dictionary_enabled(leaf, false);
    }
    let f = std::fs::File::create(&q).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, Some(b.build())).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let (kept, disabled) = (leaf_bytes(&p, "const_feat"), leaf_bytes(&q, "const_feat"));
    assert!(
        disabled > kept * 10,
        "the disable rule should be the regression this one avoids: {disabled} vs {kept}"
    );
    assert_eq!(
        Table::read(&p).unwrap().f64("const_feat").unwrap(),
        Table::read(&q).unwrap().f64("const_feat").unwrap()
    );
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// The point of the setting: the same values, fewer bytes, and every reader still
/// decodes them. This fixture is 10 columns wide at a 4,096-row group, so the margin
/// is not the one a real artifact shows; the direction is what this pins.
#[test]
fn limiting_the_float_dictionary_keeps_the_values_and_shrinks_the_file() {
    let n = 65_536;
    let p = tmp("nodict.parquet");
    let q = tmp("withdict.parquet");
    write_with_shipped_props(&p, mixed(n));
    write_with_parquet_defaults(&q, mixed(n));

    let a = Table::read(&p).unwrap();
    let b = Table::read(&q).unwrap();
    assert_eq!(a.f64("mz").unwrap(), b.f64("mz").unwrap());
    assert_eq!(a.f32("irt").unwrap(), b.f32("irt").unwrap());
    assert_eq!(a.opt_f64("cal").unwrap(), b.opt_f64("cal").unwrap());
    assert_eq!(a.list_f32("trace").unwrap(), b.list_f32("trace").unwrap());
    assert_eq!(
        a.i32("candidate_id").unwrap(),
        b.i32("candidate_id").unwrap()
    );
    assert_eq!(a.str("label").unwrap(), b.str("label").unwrap());

    let (sa, sb) = (
        std::fs::metadata(&p).unwrap().len(),
        std::fs::metadata(&q).unwrap().len(),
    );
    assert!(
        sa < sb,
        "the float dictionary limit should be smaller: {sa} vs {sb}"
    );
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&q).ok();
}

/// Pins the OLD behaviour of the three decoders that gained a `null_count() == 0` fast
/// path: identical values with no nulls, and the identical error, naming the same row,
/// with one.
#[test]
fn the_decoder_fast_paths_agree_with_the_per_row_loops() {
    let flags: ArrayRef = Arc::new(BooleanArray::from(vec![true, false, true, true]));
    let mut out = Vec::new();
    push_bool(&mut out, &flags, "flag").unwrap();
    assert_eq!(out, vec![true, false, true, true]);
    let with_null: ArrayRef = Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)]));
    let mut out = Vec::new();
    let e = push_bool(&mut out, &with_null, "flag")
        .unwrap_err()
        .to_string();
    assert!(e.contains("'flag'") && e.contains("row 1"), "{e}");

    let names: ArrayRef = Arc::new(StringArray::from(vec!["target", "decoy", "target"]));
    let mut out = Vec::new();
    push_str_eq(&mut out, &names, "label", "target").unwrap();
    assert_eq!(out, vec![true, false, true]);
    let with_null: ArrayRef =
        Arc::new(StringArray::from(vec![Some("target"), Some("decoy"), None]));
    let mut out = Vec::new();
    let e = push_str_eq(&mut out, &with_null, "label", "target")
        .unwrap_err()
        .to_string();
    assert!(e.contains("'label'") && e.contains("row 2"), "{e}");

    let cal: ArrayRef = Arc::new(Float64Array::from(vec![1.5, -0.0, f64::NAN]));
    let mut out = Vec::new();
    push_opt_f64(&mut out, &cal, "cal").unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0], Some(1.5));
    // -0.0 and NaN survive the fast path bit for bit.
    assert_eq!(out[1].unwrap().to_bits(), (-0.0f64).to_bits());
    assert!(out[2].unwrap().is_nan());
    let cal: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.0), None, Some(3.0)]));
    let mut out = Vec::new();
    push_opt_f64(&mut out, &cal, "cal").unwrap();
    assert_eq!(out, vec![Some(1.0), None, Some(3.0)]);
}

/// The same three decoders on SLICED arrays, which is what [`BatchReader`] can hand
/// them. The fast paths read `a.values()`, so they are only correct if Arrow has
/// already offset-sliced the value buffer; the slow paths index with `value(k)`, which
/// applies the offset itself. Every window is checked both ways, including windows
/// that exclude the null so `null_count()` flips to 0 and the arm changes.
#[test]
fn the_decoder_fast_paths_agree_with_the_per_row_loops_on_sliced_arrays() {
    let flags = BooleanArray::from(vec![
        Some(true),
        Some(false),
        None,
        Some(true),
        Some(true),
        Some(false),
    ]);
    let names = StringArray::from(vec![
        Some("target"),
        Some("decoy"),
        None,
        Some("target"),
        Some("target"),
        Some("decoy"),
    ]);
    let cal = Float64Array::from(vec![
        Some(1.5),
        Some(-0.0),
        None,
        Some(f64::NAN),
        Some(3.0),
        Some(-2.5),
    ]);
    for (off, len) in [(0, 6), (0, 2), (1, 2), (2, 3), (3, 3), (4, 2), (5, 1)] {
        let window = format!("[{off}..{}]", off + len);

        let col: ArrayRef = Arc::new(flags.slice(off, len));
        let a = col.as_any().downcast_ref::<BooleanArray>().unwrap();
        let mut fast = Vec::new();
        let got = push_bool(&mut fast, &col, "flag");
        match (0..a.len()).find(|&k| a.is_null(k)) {
            Some(k) => assert!(
                got.unwrap_err().to_string().contains(&format!("row {k}")),
                "bool {window}"
            ),
            None => {
                let slow: Vec<bool> = (0..a.len()).map(|k| a.value(k)).collect();
                assert_eq!(fast, slow, "bool {window}");
            }
        }

        let col: ArrayRef = Arc::new(names.slice(off, len));
        let a = col.as_any().downcast_ref::<StringArray>().unwrap();
        let mut fast = Vec::new();
        let got = push_str_eq(&mut fast, &col, "label", "target");
        match (0..a.len()).find(|&k| a.is_null(k)) {
            Some(k) => assert!(
                got.unwrap_err().to_string().contains(&format!("row {k}")),
                "str {window}"
            ),
            None => {
                let slow: Vec<bool> = (0..a.len()).map(|k| a.value(k) == "target").collect();
                assert_eq!(fast, slow, "str {window}");
            }
        }

        let col: ArrayRef = Arc::new(cal.slice(off, len));
        let a = col.as_any().downcast_ref::<Float64Array>().unwrap();
        let mut fast = Vec::new();
        push_opt_f64(&mut fast, &col, "cal").unwrap();
        let slow: Vec<Option<f64>> = (0..a.len())
            .map(|k| (!a.is_null(k)).then(|| a.value(k)))
            .collect();
        let bits = |v: &[Option<f64>]| {
            v.iter()
                .map(|x| x.map(f64::to_bits))
                .collect::<Vec<Option<u64>>>()
        };
        assert_eq!(bits(&fast), bits(&slow), "f64 {window}");
    }
}

fn list_with_a_null() -> ListArray {
    let mut b = ListBuilder::new(Float32Builder::new());
    b.values().append_slice(&[1.0, 2.0, 3.0]);
    b.append(true);
    b.append(false); // a null row
    b.values().append_slice(&[]);
    b.append(true); // an empty row
    b.values().append_slice(&[9.5, -0.0, f32::NAN]);
    b.append(true);
    b.finish()
}

/// Pins the OLD per-row path: whatever `ListArray::value(k)` yielded, including for a
/// null row, an empty row and a SLICED array whose offsets no longer start at 0, is
/// what the resolved-once view must yield.
#[test]
fn the_list_view_matches_the_per_row_arrayref_path() {
    fn old_row(a: &ListArray, k: usize) -> Vec<f32> {
        if a.is_null(k) {
            return Vec::new();
        }
        a.value(k)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .values()
            .to_vec()
    }
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (label, arr) in [
        ("whole", list_with_a_null()),
        ("sliced", list_with_a_null().slice(1, 3)),
    ] {
        let col: ArrayRef = Arc::new(arr.clone());
        let v = ListF32::of(&col, "trace").unwrap();
        assert_eq!(v.len(), arr.len(), "{label}");
        let mut flat = Vec::new();
        for k in 0..arr.len() {
            let old = old_row(&arr, k);
            assert_eq!(
                bits(v.row_slice(k, "trace").unwrap()),
                bits(&old),
                "{label} {k}"
            );
            assert_eq!(bits(&v.row(k, "trace").unwrap()), bits(&old), "{label} {k}");
            let n = v.append_row(k, &mut flat, "trace").unwrap();
            assert_eq!(n, old.len(), "{label} {k}");
        }
        let total: usize = (0..arr.len()).map(|k| old_row(&arr, k).len()).sum();
        assert_eq!(flat.len(), total, "{label}");
    }
}

/// The same for `LargeList` (64-bit offsets), which is what the chromatogram columns
/// actually are on a real run.
#[test]
fn the_list_view_handles_large_list_offsets() {
    let mut b = LargeListBuilder::new(Float32Builder::new());
    b.values().append_slice(&[4.0, 5.0]);
    b.append(true);
    b.append(false);
    b.values().append_slice(&[6.0]);
    b.append(true);
    let arr = b.finish();
    let col: ArrayRef = Arc::new(arr);
    let v = ListF32::of(&col, "trace").unwrap();
    assert_eq!(v.row(0, "trace").unwrap(), vec![4.0, 5.0]);
    assert_eq!(v.row(1, "trace").unwrap(), Vec::<f32>::new());
    assert_eq!(v.row(2, "trace").unwrap(), vec![6.0]);
}

/// A non-f32 list is still refused, only now at [`ListF32::of`] rather than at the
/// first row. The last case is the one behaviour change in the list rework, pinned
/// deliberately: an EMPTY list column of the wrong inner type used to decode as no
/// rows, because the old per-row loop never reached the downcast, and is now the same
/// error the non-empty one gives. See the note on [`ListF32`].
#[test]
fn a_non_f32_list_is_refused() {
    let mut b = ListBuilder::new(arrow::array::Float64Builder::new());
    b.values().append_slice(&[1.0]);
    b.append(true);
    let col: ArrayRef = Arc::new(b.finish());
    let e = ListF32::of(&col, "trace").err().unwrap().to_string();
    assert!(e.contains("'trace'") && e.contains("not f32"), "{e}");

    let col: ArrayRef = Arc::new(Float32Array::from(vec![1.0f32]));
    let e = ListF32::of(&col, "trace").err().unwrap().to_string();
    assert!(e.contains("is not a list"), "{e}");

    let empty: ArrayRef = Arc::new(ListBuilder::new(arrow::array::Float64Builder::new()).finish());
    assert_eq!(empty.len(), 0);
    let e = ListF32::of(&empty, "trace").err().unwrap().to_string();
    assert!(e.contains("'trace'") && e.contains("not f32"), "{e}");
    // A zero-row column of the RIGHT type is still fine, which is the case the engine
    // can actually produce.
    let empty: ArrayRef = Arc::new(ListBuilder::new(Float32Builder::new()).finish());
    assert_eq!(ListF32::of(&empty, "trace").unwrap().len(), 0);
}

/// A dense list leaf above [`PLAN_LIST_MAX_VALUES`] caps distinctness sampling with
/// chunk-invariant rational-stride indexing while preserving exact `values_per_row()` and
/// handling inner null items.
#[test]
fn a_dense_list_leaf_caps_sampling_while_keeping_values_per_row_and_chunk_invariance() {
    let rows = 64usize;
    let per_row = 2_500usize;
    let total = rows * per_row;
    assert!(total > PLAN_LIST_MAX_VALUES);

    let cols = vec![
        Col::LargeListF32(
            "uniq".into(),
            (0..rows)
                .map(|r| (0..per_row).map(|j| (r * per_row + j) as f32).collect())
                .collect(),
        ),
        Col::ListF32(
            "rep".into(),
            (0..rows)
                .map(|r| {
                    (0..per_row)
                        .map(|j| ((r * per_row + j) % 1_000) as f32)
                        .collect()
                })
                .collect(),
        ),
    ];
    let (schema, whole) = cols_to_batch("dense_list", cols).unwrap();
    let mut pieces = Vec::new();
    let mut at = 0usize;
    for k in [0usize, 1, 13, 0, 29, 21] {
        pieces.push(whole.slice(at, k));
        at += k;
    }
    assert_eq!(at, rows);

    let plan_whole = EncodingPlan::of(&schema, std::slice::from_ref(&whole), rows);
    let plan_pieces = EncodingPlan::of(&schema, &pieces, rows);
    assert_eq!(plan_whole, plan_pieces);

    let uniq_path = ColumnPath::new(vec!["uniq".into(), "list".into(), "item".into()]);
    let rep_path = ColumnPath::new(vec!["rep".into(), "list".into(), "item".into()]);
    let uniq_leaf = plan_whole.leaf(&uniq_path).unwrap();
    let rep_leaf = plan_whole.leaf(&rep_path).unwrap();
    assert_eq!(uniq_leaf.values, total);
    assert_eq!(rep_leaf.values, total);
    assert_eq!(uniq_leaf.values_per_row(), per_row);
    assert_eq!(rep_leaf.values_per_row(), per_row);
    assert!(uniq_leaf.near_unique);
    assert!(!rep_leaf.near_unique);

    for idx in [0usize, 1] {
        let (n_whole, b_whole) = sample_float_bits(std::slice::from_ref(&whole), idx).unwrap();
        let (n_pieces, b_pieces) = sample_float_bits(&pieces, idx).unwrap();
        assert_eq!(n_whole, total);
        assert_eq!(n_pieces, total);
        assert_eq!(b_whole.len(), PLAN_LIST_MAX_VALUES);
        assert_eq!(b_whole, b_pieces);
    }

    // Inner null items inside a `LargeListArray` exceeding `PLAN_LIST_MAX_VALUES` slots:
    // `total_non_null` excludes nulls and sampling agrees across whole vs sliced batches.
    let null_per_row = 1_200usize;
    assert!(rows * null_per_row > PLAN_LIST_MAX_VALUES);
    let mut b = LargeListBuilder::new(Float32Builder::new());
    let mut expected_non_null = 0usize;
    for r in 0..rows {
        for j in 0..null_per_row {
            let slot = r * null_per_row + j;
            if slot.is_multiple_of(5) {
                b.values().append_null();
            } else {
                b.values().append_value((slot % 2_000) as f32);
                expected_non_null += 1;
            }
        }
        b.append(true);
    }
    let null_arr: ArrayRef = Arc::new(b.finish());
    let null_schema = Arc::new(Schema::new(vec![Field::new(
        "with_nulls",
        null_arr.data_type().clone(),
        true,
    )]));
    let null_whole = RecordBatch::try_new(null_schema, vec![null_arr]).unwrap();
    let mut null_pieces = Vec::new();
    let mut at = 0usize;
    for k in [0usize, 1, 13, 0, 29, 21] {
        null_pieces.push(null_whole.slice(at, k));
        at += k;
    }
    assert_eq!(at, rows);
    let (n_whole, b_whole) = sample_float_bits(std::slice::from_ref(&null_whole), 0).unwrap();
    let (n_pieces, b_pieces) = sample_float_bits(&null_pieces, 0).unwrap();
    assert_eq!(n_whole, expected_non_null);
    assert_eq!(n_pieces, expected_non_null);
    assert_eq!(b_whole, b_pieces);
    assert!(b_whole.len() < PLAN_LIST_MAX_VALUES);
}

#[test]
fn encoding_plan_matches_across_plain_external_rayon_and_codec_pool() {
    let n = 4_096usize;
    let (schema, batch) = cols_to_batch("pool_plan", planned_cols(n)).unwrap();
    let sample = plan_sample_rows(n);

    let plain = EncodingPlan::of(&schema, std::slice::from_ref(&batch), sample);

    let ext_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let from_ext =
        ext_pool.install(|| EncodingPlan::of(&schema, std::slice::from_ref(&batch), sample));
    assert_eq!(plain, from_ext);

    let codec = codec_pool();
    if let Some(turn) = crate::codec::claim(&codec) {
        let schema_c = Arc::clone(&schema);
        let batch_c = batch.clone();
        let from_codec =
            turn.run(move || EncodingPlan::of(&schema_c, std::slice::from_ref(&batch_c), sample));
        assert_eq!(plain, from_codec);
    };
}
