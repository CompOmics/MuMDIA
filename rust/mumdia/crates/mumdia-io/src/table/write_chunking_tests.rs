use super::*;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_table_chunk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// Scalars and a string column: one value per row per column, so the parquet encoder
/// sees the same 1,024-value mini-batches whether the rows arrive in one batch or in
/// chunks that are multiples of 1,024.
fn scalar_cols(n: usize) -> Vec<Col> {
    vec![
        Col::U32("id".into(), (0..n as u32).collect()),
        Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.5 - 3.0).collect()),
        Col::F32("irt".into(), (0..n).map(|i| (i % 977) as f32).collect()),
        Col::Bool("flag".into(), (0..n).map(|i| i % 3 == 0).collect()),
        Col::Str(
            "label".into(),
            (0..n)
                .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                .collect(),
        ),
        Col::OptF64(
            "cal".into(),
            (0..n)
                .map(|i| (i % 5 != 2).then_some(i as f64 * 0.25))
                .collect(),
        ),
    ]
}

fn list_cols(n: usize) -> Vec<Col> {
    vec![
        Col::U32("id".into(), (0..n as u32).collect()),
        Col::ListF32(
            "trace".into(),
            (0..n)
                .map(|i| (0..(i % 7)).map(|k| k as f32 + i as f32).collect())
                .collect(),
        ),
        Col::LargeListF32(
            "rt".into(),
            (0..n)
                .map(|i| (0..(i % 5)).map(|k| k as f32 * 0.5).collect())
                .collect(),
        ),
    ]
}

/// Rows `r` of a table mixing every shape whose framing the chunk sequence can move:
/// scalars, strings, a partly-null column, entirely-null columns and list columns.
/// Values depend only on the global row index, so any split of `0..n` concatenates to
/// the same table.
fn mixed_cols(r: std::ops::Range<usize>) -> Vec<Col> {
    let rows = || r.clone();
    vec![
        Col::U32("id".into(), rows().map(|i| i as u32).collect()),
        Col::F64("mz".into(), rows().map(|i| i as f64 * 1.5 - 3.0).collect()),
        Col::Str(
            "label".into(),
            rows()
                .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                .collect(),
        ),
        Col::OptF64(
            "cal".into(),
            rows().map(|i| (i % 5 != 2).then_some(i as f64)).collect(),
        ),
        Col::OptF64("im_pred_cal".into(), rows().map(|_| None).collect()),
        Col::OptF64("im_lo".into(), rows().map(|_| None).collect()),
        Col::LargeListF32(
            "rt".into(),
            rows()
                .map(|i| (0..(i % 5)).map(|k| k as f32 * 0.5).collect())
                .collect(),
        ),
    ]
}

/// The streamed writer hands the writer exactly the chunks `write_table` cuts, so the
/// file is the `write_table` file byte for byte, at every size that exercises a
/// boundary: empty, one row, exactly one chunk, one past it, and several chunks with a
/// short last one. The all-null columns are the ones a different chunk sequence would
/// re-frame, so they are what makes this more than a row comparison.
#[test]
fn write_table_chunked_writes_the_write_table_file() {
    let c = WRITE_TABLE_CHUNK_ROWS;
    for n in [0usize, 1, c, c + 1, 3 * c + 7] {
        let whole = tmp(&format!("chunked_ref_{n}.parquet"));
        let streamed = tmp(&format!("chunked_new_{n}.parquet"));
        assert_eq!(write_table(&whole, mixed_cols(0..n)).unwrap(), n as u64);
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
        let w = write_table_chunked_hashed(&streamed, n, |r| {
            ranges.push(r.clone());
            Ok(mixed_cols(r))
        })
        .unwrap();
        assert_eq!(w.rows, n as u64);
        assert_eq!(
            std::fs::read(&streamed).unwrap(),
            std::fs::read(&whole).unwrap(),
            "{n} rows: the streamed file differs from write_table's"
        );
        // Hashed while written, the hash is the file's hash.
        assert_eq!(w.content_hash, crate::hash::blake3_file(&streamed).unwrap());
        // The ranges tile 0..n in WRITE_TABLE_CHUNK_ROWS steps, one empty range when
        // the table is empty.
        assert_eq!(ranges.first().map(|r| r.start), Some(0));
        assert_eq!(ranges.last().map(|r| r.end), Some(n));
        assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
        assert!(ranges.iter().all(|r| r.len() <= c));
        assert_eq!(ranges.len(), n.div_ceil(c).max(1));
        std::fs::remove_file(&whole).ok();
        std::fs::remove_file(&streamed).ok();
    }
}

/// A chunk that does not hold the rows it was asked for is refused, not written.
#[test]
fn write_table_chunked_refuses_a_short_chunk() {
    let p = tmp("chunked_short.parquet");
    let err = write_table_chunked_hashed(&p, 10, |r| Ok(mixed_cols(r.start..r.end - 1)))
        .unwrap_err()
        .to_string();
    assert!(err.contains("expected 10"), "{err}");
    assert!(!std::path::Path::new(&p).exists());
}

/// The pre-change write path, verbatim: validate, build ONE record batch for the whole
/// table, write it with the same Snappy properties.
fn write_one_batch(path: &str, cols: Vec<Col>) {
    let (schema, batch) = cols_to_batch(path, cols).unwrap();
    write_batches(path, schema, &[batch]).unwrap();
}

/// `write_table` now encodes in 65,536-row chunks. On scalar columns that must produce
/// the same FILE, not merely the same values: the chunk size divides the writer's
/// 1,048,576-row row group, so the row groups fall where they fell, and it is a
/// multiple of the 1,024-value write batch, so the pages do too.
#[test]
fn write_table_matches_one_batch_byte_for_byte_on_scalars() {
    let n = 3 * WRITE_TABLE_CHUNK_ROWS + 7; // several chunks and a short last one
    let chunked = tmp("scalars_chunked.parquet");
    let once = tmp("scalars_once.parquet");
    assert_eq!(write_table(&chunked, scalar_cols(n)).unwrap(), n as u64);
    write_one_batch(&once, scalar_cols(n));
    assert_eq!(
        std::fs::read(&chunked).unwrap(),
        std::fs::read(&once).unwrap(),
        "chunked write_table must produce the same parquet file as the single-batch write"
    );
    // And the row groups are the writer's default, not one per chunk.
    let meta = TableFile::open(&chunked).unwrap();
    assert_eq!(
        meta.row_group_stats("id").unwrap().len(),
        1,
        "{n} rows is one 1,048,576-row row group, chunked or not"
    );
    assert_eq!(meta.nrows, n);
    std::fs::remove_file(&chunked).ok();
    std::fs::remove_file(&once).ok();
}

/// An entirely NULL optional column, which is what every real run writes: `apex_im` on
/// `psms_extracted` and the three ion-mobility columns on `run_windows` have exactly one
/// push site each and it pushes `None`.
///
/// Here the chunked write is NOT byte-identical to the single-batch write, and this test
/// pins that rather than hiding it. An all-null column's definition levels are RLE-run
/// encoded, which changes the size the writer takes its internal mini-batches in, so a
/// row-chunk boundary no longer coincides with a mini-batch boundary and one page header
/// lands elsewhere: measured on parquet 59.3.0, 2,287,903 bytes against 2,287,919 at
/// 196,615 rows, a 16-byte difference in page framing. The ROWS are identical, which is
/// the contract this layer makes. The consequence to know about is that
/// `psms_extracted.parquet` and `run_windows.parquet` have different content hashes from
/// the ones a pre-chunking build wrote, exactly as the row-group caps elsewhere do.
#[test]
fn an_entirely_null_column_keeps_its_rows_but_not_its_page_framing() {
    let n = 3 * WRITE_TABLE_CHUNK_ROWS + 7;
    let cols = |n: usize| -> Vec<Col> {
        vec![
            Col::U32("id".into(), (0..n as u32).collect()),
            Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.5 - 3.0).collect()),
            Col::OptF64("apex_im".into(), vec![None; n]),
            Col::OptF32("im_lower".into(), vec![None; n]),
            Col::OptI32("im_bin".into(), vec![None; n]),
            Col::OptStr("note".into(), vec![None; n]),
        ]
    };
    // Its own directory: another test in this module wipes the shared one with
    // `remove_dir_all` while these run in parallel threads.
    let dir = std::env::temp_dir().join(format!("mumdia_allnull_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let chunked = p("allnull_chunked.parquet");
    let once = p("allnull_once.parquet");
    assert_eq!(write_table(&chunked, cols(n)).unwrap(), n as u64);
    write_one_batch(&once, cols(n));
    let (a, b) = (Table::read(&chunked).unwrap(), Table::read(&once).unwrap());
    assert_eq!(a.schema, b.schema);
    assert_eq!(a.nrows, n);
    assert_eq!(a.u32("id").unwrap(), b.u32("id").unwrap());
    assert_eq!(a.f64("mz").unwrap(), b.f64("mz").unwrap());
    assert_eq!(a.opt_f64("apex_im").unwrap(), b.opt_f64("apex_im").unwrap());
    assert!(
        a.opt_f64("apex_im").unwrap().iter().all(|v| v.is_none()),
        "the fixture's point is that the column is entirely null"
    );
    let (ta, tb) = (
        TableFile::open(&chunked).unwrap(),
        TableFile::open(&once).unwrap(),
    );
    assert_eq!(
        ta.row_group_stats("id").unwrap().len(),
        tb.row_group_stats("id").unwrap().len(),
        "the row groups fall in the same places whichever way the table was written"
    );
    std::fs::remove_file(&chunked).ok();
    std::fs::remove_file(&once).ok();
}

/// Past the writer's 1,048,576-row row-group maximum the chunked write must still put
/// the group boundaries where the single-batch write puts them: the 65,536-row chunk
/// divides that maximum, so a row group closes on the same row either way. Nothing
/// tested that before -- the other chunking tests are all under one row group -- and it
/// is the property the whole chunk-size choice rests on.
#[test]
fn the_row_groups_fall_in_the_same_places_past_the_row_group_maximum() {
    let n = 1_048_576 + 7;
    let dir = std::env::temp_dir().join(format!("mumdia_bigrg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |x: &str| dir.join(x).to_str().unwrap().to_string();
    let cols = |n: usize| -> Vec<Col> {
        vec![
            Col::U32("id".into(), (0..n as u32).collect()),
            Col::F64("mz".into(), (0..n).map(|i| i as f64 * 0.5).collect()),
        ]
    };
    let (chunked, once) = (p("big_chunked.parquet"), p("big_once.parquet"));
    write_table(&chunked, cols(n)).unwrap();
    write_one_batch(&once, cols(n));
    let a = TableFile::open(&chunked)
        .unwrap()
        .row_group_stats("id")
        .unwrap();
    let b = TableFile::open(&once)
        .unwrap()
        .row_group_stats("id")
        .unwrap();
    let rows_a: Vec<usize> = a.iter().map(|g| g.rows).collect();
    let rows_b: Vec<usize> = b.iter().map(|g| g.rows).collect();
    assert_eq!(
        rows_a, rows_b,
        "row groups moved: {rows_a:?} against {rows_b:?}"
    );
    assert_eq!(rows_a, vec![1_048_576, 7]);
    assert_eq!(
        std::fs::read(&chunked).unwrap(),
        std::fs::read(&once).unwrap(),
        "and the file is still byte-identical across a row-group boundary"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// List columns hold a variable number of leaf values per row, so a row-chunk boundary
/// need not fall on a 1,024-level mini-batch boundary and the data pages could in
/// principle be cut elsewhere. The contract there is the rows: same order, same values,
/// same row groups. (Measured on parquet 59.3.0 the files came out byte-identical here
/// too, at 0-6 and at 0-136 values per row, but that is the encoder's business, not a
/// promise this layer makes.)
#[test]
fn write_table_matches_one_batch_row_for_row_on_lists() {
    let n = WRITE_TABLE_CHUNK_ROWS + 1_234;
    let chunked = tmp("lists_chunked.parquet");
    let once = tmp("lists_once.parquet");
    write_table(&chunked, list_cols(n)).unwrap();
    write_one_batch(&once, list_cols(n));
    let (a, b) = (Table::read(&chunked).unwrap(), Table::read(&once).unwrap());
    assert_eq!(a.schema, b.schema);
    assert_eq!(a.nrows, n);
    assert_eq!(a.u32("id").unwrap(), b.u32("id").unwrap());
    assert_eq!(a.list_f32("trace").unwrap(), b.list_f32("trace").unwrap());
    assert_eq!(a.list_f32("rt").unwrap(), b.list_f32("rt").unwrap());
    assert_eq!(
        TableFile::open(&chunked)
            .unwrap()
            .row_group_stats("id")
            .unwrap()
            .len(),
        TableFile::open(&once)
            .unwrap()
            .row_group_stats("id")
            .unwrap()
            .len()
    );
    std::fs::remove_file(&chunked).ok();
    std::fs::remove_file(&once).ok();
}

/// A table shorter than one chunk, and an empty one: both must still be the file the
/// single-batch path wrote, including the schema of a zero-row artifact.
#[test]
fn write_table_matches_one_batch_when_short_or_empty() {
    for n in [0usize, 1, 1_000] {
        let chunked = tmp(&format!("short_chunked_{n}.parquet"));
        let once = tmp(&format!("short_once_{n}.parquet"));
        assert_eq!(write_table(&chunked, scalar_cols(n)).unwrap(), n as u64);
        write_one_batch(&once, scalar_cols(n));
        assert_eq!(
            std::fs::read(&chunked).unwrap(),
            std::fs::read(&once).unwrap(),
            "{n} rows"
        );
        let t = Table::read(&chunked).unwrap();
        assert_eq!(t.nrows, n);
        assert_eq!(
            t.column_names().len(),
            6,
            "a zero-row table keeps its columns"
        );
        std::fs::remove_file(&chunked).ok();
        std::fs::remove_file(&once).ok();
    }
}

/// The validation is of the whole column set, before any chunk is encoded: a length
/// mismatch past the first chunk must still be refused, with the same message, and
/// must not leave a partial file behind.
#[test]
fn write_table_validates_the_whole_column_set_before_writing() {
    let p = tmp("rejected.parquet");
    let n = WRITE_TABLE_CHUNK_ROWS + 10;
    let mut cols = scalar_cols(n);
    cols.push(Col::I32("short".into(), vec![1, 2, 3]));
    let err = write_table(&p, cols).unwrap_err().to_string();
    assert!(err.contains("'short'") && err.contains("expected"), "{err}");
    assert!(
        !std::path::Path::new(&p).exists(),
        "a refused write must not publish a file"
    );
    let dup = write_table(
        &p,
        vec![
            Col::U32("id".into(), vec![1]),
            Col::U32("id".into(), vec![2]),
        ],
    )
    .unwrap_err()
    .to_string();
    assert!(dup.contains("duplicate column 'id'"), "{dup}");
    assert!(write_table(&p, vec![])
        .unwrap_err()
        .to_string()
        .contains("no columns"));
}

fn flat_from_nested(name: &str, rows: &[Vec<f32>]) -> Col {
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(0i64);
    let mut values = Vec::new();
    for row in rows {
        values.extend_from_slice(row);
        offsets.push(values.len() as i64);
    }
    Col::LargeListF32Flat(name.into(), offsets, values)
}

#[test]
fn large_list_f32_flat_writes_identical_bytes_to_large_list_f32() {
    let dir = std::env::temp_dir().join(format!("mumdia_flat_list_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = |name: &str| dir.join(name).to_str().unwrap().to_string();

    let make_rows = |n: usize| -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| (0..(i % 7)).map(|k| i as f32 * 0.25 + k as f32).collect())
            .collect()
    };

    for n in [0usize, 1, WRITE_TABLE_CHUNK_ROWS + 17] {
        let rows = make_rows(n);
        let a = p(&format!("nested_{n}.parquet"));
        let b = p(&format!("flat_{n}.parquet"));
        let wa = write_table_hashed(
            &a,
            vec![
                Col::U32("id".into(), (0..n as u32).collect()),
                Col::LargeListF32("vals".into(), rows.clone()),
            ],
        )
        .unwrap();
        let wb = write_table_hashed(
            &b,
            vec![
                Col::U32("id".into(), (0..n as u32).collect()),
                flat_from_nested("vals", &rows),
            ],
        )
        .unwrap();
        assert_eq!(wa.rows, wb.rows);
        assert_eq!(wa.content_hash, wb.content_hash, "n={n}");
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "n={n}"
        );
    }

    let n = 64 * 6 + 17;
    let rows = make_rows(n);
    let a = p("rg_nested.parquet");
    let b = p("rg_flat.parquet");
    let mut wa = TableWriter::new(&a)
        .with_row_group_rows(64)
        .with_row_groups_in_flight(4)
        .with_content_hash();
    let mut wb = TableWriter::new(&b)
        .with_row_group_rows(64)
        .with_row_groups_in_flight(4)
        .with_content_hash();
    for start in (0..n).step_by(64) {
        let end = (start + 64).min(n);
        let ids: Vec<u32> = (start as u32..end as u32).collect();
        wa.write_cols(vec![
            Col::U32("id".into(), ids.clone()),
            Col::LargeListF32("vals".into(), rows[start..end].to_vec()),
        ])
        .unwrap();
        wb.write_cols(vec![
            Col::U32("id".into(), ids),
            flat_from_nested("vals", &rows[start..end]),
        ])
        .unwrap();
    }
    let wa = wa.close_hashed().unwrap();
    let wb = wb.close_hashed().unwrap();
    assert_eq!(wa.rows, wb.rows);
    assert_eq!(wa.content_hash, wb.content_hash);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn large_list_f32_flat_rejects_malformed_offsets() {
    let dir = std::env::temp_dir().join(format!("mumdia_flat_bad_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.parquet");
    let ps = p.to_str().unwrap();

    let cases = [
        ("empty offsets", vec![], vec![]),
        ("non-zero start", vec![1, 2], vec![1.0]),
        ("non-monotonic", vec![0, 2, 1], vec![1.0, 2.0]),
        ("short values", vec![0, 2], vec![1.0]),
        ("extra values", vec![0, 2], vec![1.0, 2.0, 3.0]),
    ];
    for (label, offsets, values) in cases {
        let res = write_table(ps, vec![Col::LargeListF32Flat("x".into(), offsets, values)]);
        assert!(res.is_err(), "{label} should be rejected");
        assert!(!p.exists(), "{label} must not publish a file");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
