use super::*;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_table_stream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

fn mixed_cols(n: usize) -> Vec<Col> {
    let f = |i: usize| i as f64 * 1.5 - 3.0;
    vec![
        Col::U32("id".into(), (0..n as u32).collect()),
        Col::I32("z".into(), (0..n).map(|i| i as i32 - 2).collect()),
        Col::I64(
            "big".into(),
            (0..n).map(|i| i as i64 * 1_000_000_007).collect(),
        ),
        Col::F64("mz".into(), (0..n).map(f).collect()),
        Col::F32("irt".into(), (0..n).map(|i| f(i) as f32).collect()),
        Col::Bool("flag".into(), (0..n).map(|i| i % 3 == 0).collect()),
        Col::Str(
            "name".into(),
            (0..n)
                .map(|i| {
                    if i % 4 == 1 {
                        String::new()
                    } else {
                        format!("y{i}^2")
                    }
                })
                .collect(),
        ),
        Col::OptF64(
            "cal".into(),
            (0..n)
                .map(|i| if i % 5 == 2 { None } else { Some(f(i)) })
                .collect(),
        ),
        Col::OptStr(
            "note".into(),
            (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        None
                    } else {
                        Some(format!("n{i}"))
                    }
                })
                .collect(),
        ),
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

fn collect(t: &TableFile, cols: Option<&[&str]>, bs: usize, o: &ScanOptions) -> Vec<RecordBatch> {
    let r = t.scan(cols, bs, o).unwrap();
    let schema = r.schema();
    let out: Vec<RecordBatch> = r.map(|b| b.unwrap()).collect();
    for b in &out {
        assert_eq!(
            b.schema(),
            schema,
            "every batch carries the reader's schema"
        );
    }
    out
}

/// Parallel decode (R2): the column groups' batches joined column-wise are the single
/// reader's batches exactly, schema included, over several row groups, list and
/// nullable columns, projections, row spans that trim both ends, batch sizes that
/// straddle row groups and more groups than columns.
#[test]
fn parallel_decode_yields_the_single_readers_batches() {
    let p = tmp("decode.parquet");
    let n = 12_345;
    let mut w = TableWriter::new(&p).with_row_group_rows(2_000);
    w.write_cols(mixed_cols(n)).unwrap();
    w.close().unwrap();
    let whole = TableFile::open(&p).unwrap();
    let handles = [
        TableFile::open(&p).unwrap(),
        whole.span(1_999, 4_002).unwrap(),
        whole.span(7_000, 1).unwrap(),
    ];
    let projections: [Option<&[&str]>; 4] = [
        None,
        Some(&["mz", "trace", "name", "rt"]),
        Some(&["id", "irt"]),
        Some(&["note"]),
    ];
    for t in &handles {
        for cols in projections {
            for bs in [500usize, 2_000, 4_096] {
                let one = ScanOptions::default().with_decode_threads(1);
                let want = collect(t, cols, bs, &one);
                for k in [2usize, 3, 64] {
                    let o = ScanOptions::default().with_decode_threads(k);
                    let got = collect(t, cols, bs, &o);
                    assert!(
                        got == want,
                        "{cols:?} batch {bs} with {k} groups on {} rows",
                        t.nrows
                    );
                }
            }
        }
    }
    // More than one group is really used, and never more than there are columns.
    let r = whole
        .scan(None, 1_000, &ScanOptions::default().with_decode_threads(4))
        .unwrap();
    assert_eq!(r.decode_groups(), 4);
    let r = whole
        .scan(
            Some(&["id", "mz"]),
            1_000,
            &ScanOptions::default().with_decode_threads(8),
        )
        .unwrap();
    assert_eq!(r.decode_groups(), 2);
    // Automatic mode keeps one reader for a file this small.
    assert_eq!(
        whole
            .scan(None, 1_000, &ScanOptions::default())
            .unwrap()
            .decode_groups(),
        1
    );
    assert_eq!(
        automatic_decode_groups(|| 1 << 40),
        crate::codec::codec_threads()
    );
    assert_eq!(automatic_decode_groups(|| 1), 1);
    // From an external rayon pool decode dispatches via `Claim::run` and automatic mode
    // stays parallel; from inside the codec pool itself it stays on the single reader.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let want = collect(
        &whole,
        None,
        700,
        &ScanOptions::default().with_decode_threads(1),
    );
    pool.install(|| {
        let got = collect(
            &whole,
            None,
            700,
            &ScanOptions::default().with_decode_threads(3),
        );
        assert!(got == want);
        assert_eq!(
            automatic_decode_groups(|| 1 << 40),
            crate::codec::codec_threads()
        );
    });
    let codec = crate::codec::CodecPool::new(2).unwrap();
    codec.pool.install(|| {
        let got = collect(
            &whole,
            None,
            700,
            &ScanOptions::default().with_decode_threads(3),
        );
        assert!(got == want);
        assert_eq!(
            whole
                .scan(None, 700, &ScanOptions::default())
                .unwrap()
                .decode_groups(),
            1
        );
        assert_eq!(automatic_decode_groups(|| 1 << 40), 1);
    });
    std::fs::remove_file(&p).ok();
}

/// The contiguous column groups cover every projected root once, in file order, and
/// balance by bytes: the list columns, which carry most of the data, do not share a
/// group when there are enough groups.
#[test]
fn column_groups_partition_the_projection_by_bytes() {
    let p = tmp("groups.parquet");
    write_table(&p, mixed_cols(20_000)).unwrap();
    let t = TableFile::open(&p).unwrap();
    let spec = t.read_spec(None, 1_000).unwrap();
    for k in 1..=12 {
        let groups = spec.column_groups(k);
        assert!(groups.len() <= k && !groups.is_empty());
        let flat: Vec<usize> = groups.iter().flatten().copied().collect();
        assert_eq!(
            flat,
            (0..t.schema.fields().len()).collect::<Vec<_>>(),
            "k {k}"
        );
        assert!(groups.iter().all(|g| !g.is_empty()));
    }
    assert_eq!(spec.column_groups(64).len(), t.schema.fields().len());
    let spec = t.read_spec(Some(&["rt", "id"]), 1_000).unwrap();
    assert_eq!(spec.column_groups(8), vec![vec![0], vec![10]]);
    std::fs::remove_file(&p).ok();
}

/// `TableFile` getters must decode exactly what `Table` getters decode, including the
/// null policy (NaN for floats, an error for required columns, None through the Opt*
/// readers) and both list encodings, across batch boundaries.
#[test]
fn table_file_matches_table() {
    let p = tmp("mixed.parquet");
    let n = 10_000; // several 4096-row list batches
    write_table(&p, mixed_cols(n)).unwrap();
    let t = Table::read(&p).unwrap();
    let f = TableFile::open(&p).unwrap();
    assert_eq!(f.nrows, n);
    assert_eq!(f.nrows, t.nrows);
    assert_eq!(f.column_names(), t.column_names());
    assert!(f.has_column("mz") && !f.has_column("nope"));
    assert_eq!(f.u32("id").unwrap(), t.u32("id").unwrap());
    assert_eq!(f.i32("z").unwrap(), t.i32("z").unwrap());
    assert_eq!(f.i64("big").unwrap(), t.i64("big").unwrap());
    assert_eq!(f.f64("mz").unwrap(), t.f64("mz").unwrap());
    assert_eq!(f.f32("irt").unwrap(), t.f32("irt").unwrap());
    assert_eq!(f.bool("flag").unwrap(), t.bool("flag").unwrap());
    assert_eq!(f.str("name").unwrap(), t.str("name").unwrap());
    // A NULL in a column read through the plain string getter is refused on both
    // paths, with the column named: `note` is nullable and has no Opt* reader yet.
    for e in [f.str("note").unwrap_err(), t.str("note").unwrap_err()] {
        let msg = e.to_string();
        assert!(msg.contains("'note'") && msg.contains("NULL"), "{msg}");
    }
    assert_eq!(f.opt_f64("cal").unwrap(), t.opt_f64("cal").unwrap());
    // Nullable f64 through the plain getter: nulls are NaN on both paths.
    let (a, b) = (f.f64("cal").unwrap(), t.f64("cal").unwrap());
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(a[2].is_nan());
    assert_eq!(f.list_f32("trace").unwrap(), t.list_f32("trace").unwrap());
    assert_eq!(f.list_f32("rt").unwrap(), t.list_f32("rt").unwrap());
    // Flat layout is the same data.
    let rows = t.list_f32("trace").unwrap();
    let (off, val) = f.list_f32_flat("trace").unwrap();
    assert_eq!(off.len(), n + 1);
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(&val[off[r]..off[r + 1]], row.as_slice());
    }
    // Missing column: same error wording as Table.
    assert_eq!(
        f.f64("nope").unwrap_err().to_string(),
        t.f64("nope").unwrap_err().to_string()
    );
    // Wrong type: same error wording as Table.
    assert_eq!(
        f.f64("id").unwrap_err().to_string(),
        t.f64("id").unwrap_err().to_string()
    );
    std::fs::remove_file(&p).ok();
}

#[test]
fn batches_project_in_file_order_and_reject_unknown_columns() {
    let p = tmp("proj.parquet");
    write_table(&p, mixed_cols(100)).unwrap();
    let f = TableFile::open(&p).unwrap();
    // Requested out of file order; delivered in file order (id before mz before trace).
    let r = f.batches(Some(&["trace", "id", "mz"]), 30).unwrap();
    assert_eq!(
        r.schema()
            .fields()
            .iter()
            .map(|x| x.name().clone())
            .collect::<Vec<_>>(),
        vec!["id", "mz", "trace"]
    );
    let mut rows = 0;
    let mut nb = 0;
    for b in r {
        let b = b.unwrap();
        assert_eq!(b.num_columns(), 3);
        assert!(b.num_rows() <= 30);
        rows += b.num_rows();
        nb += 1;
    }
    assert_eq!(rows, 100);
    assert_eq!(nb, 4);
    assert!(f.batches(Some(&["id", "missing"]), 30).is_err());
    // for_each_batch sees the same rows.
    let mut seen = 0;
    f.for_each_batch(None, 64, |b| {
        seen += b.num_rows();
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, 100);
    std::fs::remove_file(&p).ok();
}

fn slice_cols(cols: Vec<Col>, a: usize, b: usize) -> Vec<Col> {
    cols.into_iter()
        .map(|c| match c {
            Col::U32(nm, v) => Col::U32(nm, v[a..b].to_vec()),
            Col::I32(nm, v) => Col::I32(nm, v[a..b].to_vec()),
            Col::I64(nm, v) => Col::I64(nm, v[a..b].to_vec()),
            Col::F64(nm, v) => Col::F64(nm, v[a..b].to_vec()),
            Col::F32(nm, v) => Col::F32(nm, v[a..b].to_vec()),
            Col::Bool(nm, v) => Col::Bool(nm, v[a..b].to_vec()),
            Col::Str(nm, v) => Col::Str(nm, v[a..b].to_vec()),
            Col::OptF64(nm, v) => Col::OptF64(nm, v[a..b].to_vec()),
            Col::OptF32(nm, v) => Col::OptF32(nm, v[a..b].to_vec()),
            Col::OptI32(nm, v) => Col::OptI32(nm, v[a..b].to_vec()),
            Col::OptStr(nm, v) => Col::OptStr(nm, v[a..b].to_vec()),
            Col::ListF32(nm, v) => Col::ListF32(nm, v[a..b].to_vec()),
            Col::ListF64(nm, v) => Col::ListF64(nm, v[a..b].to_vec()),
            Col::LargeListF32(nm, v) => Col::LargeListF32(nm, v[a..b].to_vec()),
            Col::LargeListF32Flat(nm, offsets, values) => {
                let base = offsets[a];
                let v_start = base as usize;
                let v_end = offsets[b] as usize;
                Col::LargeListF32Flat(
                    nm,
                    offsets[a..=b].iter().map(|&o| o - base).collect(),
                    values[v_start..v_end].to_vec(),
                )
            }
        })
        .collect()
}

/// Chunked writes must read back identical to one `write_table` call.
#[test]
fn table_writer_chunks_match_write_table() {
    let p_once = tmp("once.parquet");
    let p_chunk = tmp("chunk.parquet");
    let n = 9_000;
    write_table(&p_once, mixed_cols(n)).unwrap();
    let mut w = TableWriter::new(&p_chunk).with_row_group_rows(1_000);
    // Slice the same columns into uneven chunks, including empty ones.
    let bounds = [0usize, 0, 1, 2_500, 2_500, 7_777, n];
    for k in 0..bounds.len() - 1 {
        w.write_cols(slice_cols(mixed_cols(n), bounds[k], bounds[k + 1]))
            .unwrap();
    }
    assert_eq!(w.rows(), n as u64);
    assert_eq!(w.close().unwrap(), n as u64);
    let once = Table::read(&p_once).unwrap();
    let chunk = Table::read(&p_chunk).unwrap();
    assert_eq!(once.schema, chunk.schema);
    assert_eq!(once.nrows, chunk.nrows);
    let n_row_groups = |path: &str| {
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
            .unwrap()
            .metadata()
            .num_row_groups()
    };
    assert_eq!(n_row_groups(&p_once), 1);
    assert_eq!(
        n_row_groups(&p_chunk),
        9,
        "1,000-row groups over 9,000 rows"
    );
    let a = arrow::compute::concat_batches(&once.schema, &once.batches).unwrap();
    let b = arrow::compute::concat_batches(&chunk.schema, &chunk.batches).unwrap();
    for (i, name) in once.column_names().iter().enumerate() {
        assert_eq!(a.column(i), b.column(i), "column {name} differs");
    }
    std::fs::remove_file(&p_once).ok();
    std::fs::remove_file(&p_chunk).ok();
}

#[test]
fn table_writer_rejects_schema_drift_and_empty_close() {
    let p = tmp("drift.parquet");
    let mut w = TableWriter::new(&p);
    w.write_cols(vec![Col::U32("id".into(), vec![1, 2])])
        .unwrap();
    // Different type for the same name.
    assert!(w.write_cols(vec![Col::I32("id".into(), vec![3])]).is_err());
    // Extra column.
    assert!(w
        .write_cols(vec![
            Col::U32("id".into(), vec![3]),
            Col::F64("x".into(), vec![1.0])
        ])
        .is_err());
    assert_eq!(w.close().unwrap(), 2);
    assert!(TableWriter::new(&tmp("never.parquet")).close().is_err());
    std::fs::remove_file(&p).ok();
}

/// A span taken from an open handle must be the table `open_rows` opens, column for
/// column, and must be the matching slice of the whole table. That equality is what
/// lets a grouped search take every band from one handle and parse the footer once
/// instead of once per band per stage.
#[test]
fn span_of_an_open_handle_matches_open_rows() {
    let p = tmp("spans.parquet");
    let n = 10_000;
    let mut w = TableWriter::new(&p).with_row_group_rows(1_000);
    w.write_cols(mixed_cols(n)).unwrap();
    w.close().unwrap();

    let whole = TableFile::open(&p).unwrap();
    let all_id = whole.u32("id").unwrap();
    let all_name = whole.str("name").unwrap();
    let all_trace = whole.list_f32("trace").unwrap();
    // Empty, whole-file, inside one row group, across several, and the last row.
    for (first, len) in [(0, 0), (0, n), (999, 1), (1_500, 3_000), (n - 1, 1)] {
        let a = whole.span(first, len).unwrap();
        let b = TableFile::open_rows(&p, first, len).unwrap();
        assert_eq!(a.nrows, len);
        assert_eq!(b.nrows, len);
        assert_eq!(a.u32("id").unwrap(), b.u32("id").unwrap(), "{first}+{len}");
        assert_eq!(a.f64("mz").unwrap(), b.f64("mz").unwrap());
        assert_eq!(a.str("name").unwrap(), b.str("name").unwrap());
        assert_eq!(a.list_f32("trace").unwrap(), b.list_f32("trace").unwrap());
        // ... and the same rows as the whole table's slice.
        assert_eq!(a.u32("id").unwrap(), all_id[first..first + len]);
        assert_eq!(a.str("name").unwrap(), all_name[first..first + len]);
        assert_eq!(a.list_f32("trace").unwrap(), all_trace[first..first + len]);
    }
    // Out of range is refused with the same message as open_rows.
    let msg = |r: Result<TableFile>| r.err().expect("must be refused").to_string();
    assert_eq!(
        msg(whole.span(n - 1, 2)),
        msg(TableFile::open_rows(&p, n - 1, 2))
    );
    // Spans do not nest: a span's rows would otherwise mean two different things.
    let part = whole.span(10, 20).unwrap();
    let err = msg(part.span(0, 1));
    assert!(err.contains("already a row span"), "{err}");
    // Statistics are the whole file's on either handle, which is how a caller plans
    // a span from them.
    assert_eq!(
        part.row_group_stats("id").unwrap(),
        whole.row_group_stats("id").unwrap()
    );
    assert_eq!(whole.row_group_stats("id").unwrap().len(), 10);
    std::fs::remove_file(&p).ok();
}

/// The handle carries its parsed footer across getters, spans and batch readers. If
/// anything in that plumbing went wrong it would show up as a wrong row count or a
/// wrong column, so read every getter twice from one handle and once through a span.
#[test]
fn one_handle_serves_repeated_reads() {
    let p = tmp("reuse.parquet");
    let n = 3_000;
    write_table(&p, mixed_cols(n)).unwrap();
    let f = TableFile::open(&p).unwrap();
    for _ in 0..3 {
        assert_eq!(f.u32("id").unwrap().len(), n);
        assert_eq!(f.f64("mz").unwrap().len(), n);
        assert_eq!(f.str("name").unwrap().len(), n);
        assert_eq!(f.list_f32("trace").unwrap().len(), n);
        let mut seen = 0;
        f.for_each_batch(Some(&["id", "mz"]), 512, |b| {
            seen += b.num_rows();
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, n);
    }
    assert_eq!(f.span(100, 50).unwrap().u32("id").unwrap()[0], 100);
    std::fs::remove_file(&p).ok();
}

/// `str_eq` must be `str` plus a comparison, error for error: it is offered as a
/// drop-in for a caller that only asks whether a two-valued column equals a value.
#[test]
fn str_eq_is_the_string_comparison_without_the_strings() {
    let p = tmp("labels.parquet");
    let n: usize = 5_000;
    write_table(
        &p,
        vec![
            Col::U32("id".into(), (0..n as u32).collect()),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| {
                        match i % 3 {
                            0 => "target",
                            1 => "decoy",
                            _ => "target_x",
                        }
                        .to_string()
                    })
                    .collect(),
            ),
            Col::OptStr(
                "note".into(),
                (0..n)
                    .map(|i| (i % 7 != 4).then(|| format!("n{i}")))
                    .collect(),
            ),
        ],
    )
    .unwrap();
    let t = Table::read(&p).unwrap();
    let f = TableFile::open(&p).unwrap();
    let want: Vec<bool> = t
        .str("label")
        .unwrap()
        .iter()
        .map(|s| s == "target")
        .collect();
    assert_eq!(want.iter().filter(|b| **b).count(), n.div_ceil(3));
    assert_eq!(t.str_eq("label", "target").unwrap(), want);
    assert_eq!(f.str_eq("label", "target").unwrap(), want);
    // A prefix is not a match, and a value the column does not hold matches nothing.
    assert!(f.str_eq("label", "targe").unwrap().iter().all(|b| !b));
    assert!(f.str_eq("label", "TARGET").unwrap().iter().all(|b| !b));
    // A span reads its own rows only: rows 10..16, where 10 % 3 == 1 is the decoy.
    assert_eq!(
        f.span(10, 6).unwrap().str_eq("label", "decoy").unwrap(),
        vec![true, false, false, true, false, false]
    );
    // A NULL is refused exactly as `str` refuses it, and so are a missing column and
    // the wrong type -- same wording on both read paths.
    for (a, b) in [
        (f.str_eq("note", "n0"), f.str("note")),
        (f.str_eq("nope", "x"), f.str("nope")),
        (f.str_eq("id", "x"), f.str("id")),
    ] {
        assert_eq!(
            a.unwrap_err().to_string(),
            b.unwrap_err().to_string(),
            "str_eq must fail exactly as str does"
        );
    }
    assert_eq!(
        t.str_eq("note", "n0").unwrap_err().to_string(),
        f.str_eq("note", "n0").unwrap_err().to_string()
    );
    std::fs::remove_file(&p).ok();
}

/// `str_flat` must rebuild exactly what `str` returns, row for row, including empty
/// values and multi-byte ones, and refuse a NULL the same way.
#[test]
fn str_flat_rebuilds_the_string_column() {
    let p = tmp("flat_str.parquet");
    let n = 10_000; // several SCALAR_BATCH_ROWS-independent batches of rows
    write_table(&p, mixed_cols(n)).unwrap();
    let f = TableFile::open(&p).unwrap();
    let rows = f.str("name").unwrap();
    let (off, data) = f.str_flat("name").unwrap();
    assert_eq!(off.len(), n + 1);
    assert_eq!(off[0], 0);
    assert_eq!(*off.last().unwrap(), data.len());
    for (r, want) in rows.iter().enumerate() {
        assert_eq!(&data[off[r]..off[r + 1]], want, "row {r}");
    }
    // A span reads its own rows only, and a NULL is refused as `str` refuses it.
    let part = f.span(3, 4).unwrap();
    let (o, d) = part.str_flat("name").unwrap();
    assert_eq!(o.len(), 5);
    assert_eq!(&d[o[0]..o[1]], &rows[3]);
    assert_eq!(
        f.str_flat("note").unwrap_err().to_string(),
        f.str("note").unwrap_err().to_string()
    );
    assert_eq!(
        f.str_flat("id").unwrap_err().to_string(),
        f.str("id").unwrap_err().to_string()
    );
    // Multi-byte values: the offsets are byte offsets, and every one of them must land
    // on a char boundary or the slicing panics.
    let u = tmp("flat_unicode.parquet");
    write_table(
        &u,
        vec![Col::Str(
            "s".into(),
            vec![
                String::new(),
                "\u{03bc}\u{00b2}".into(),
                "plain".into(),
                "\u{1f9ea}\u{00e9}".into(),
            ],
        )],
    )
    .unwrap();
    let tu = TableFile::open(&u).unwrap();
    let want = tu.str("s").unwrap();
    let (o, d) = tu.str_flat("s").unwrap();
    for (r, w) in want.iter().enumerate() {
        assert_eq!(&d[o[r]..o[r + 1]], w, "row {r}");
    }
    // An empty table still returns the leading offset.
    let e = tmp("flat_empty.parquet");
    write_table(&e, vec![Col::Str("s".into(), vec![])]).unwrap();
    let (o, d) = TableFile::open(&e).unwrap().str_flat("s").unwrap();
    assert_eq!((o, d.as_str()), (vec![0], ""));
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&u).ok();
    std::fs::remove_file(&e).ok();
}

/// A grouped search hands band handles to worker threads. Holding the parsed footer on
/// the handle must not have taken that away.
#[test]
fn table_handles_stay_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TableFile>();
    assert_send_sync::<Table>();
    // A reader is moved to the thread that drains it, not shared.
    fn assert_send<T: Send>() {}
    assert_send::<BatchReader>();
}

#[test]
fn require_no_nulls_names_the_column_and_the_absolute_row() {
    let a = arrow::array::Float64Array::from(vec![Some(1.0), None, Some(3.0)]);
    let err = require_no_nulls(&a, "mz", "lib.parquet", 1000).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("'mz'") && msg.contains("row 1001"), "{msg}");
    let ok = arrow::array::Float64Array::from(vec![Some(1.0), Some(2.0)]);
    assert!(require_no_nulls(&ok, "mz", "lib.parquet", 0).is_ok());
}

#[test]
fn scan_dict_with_decode_threads_one_keeps_single_decode_group() {
    let p = tmp("scan_dict_threads.parquet");
    let n = 6_000;
    let mut w = TableWriter::new(&p).with_row_group_rows(2_000);
    w.write_cols(mixed_cols(n)).unwrap();
    w.close().unwrap();

    let f = TableFile::open(&p).unwrap();
    let want = f.str("name").unwrap();

    let read_names = |r: BatchReader| -> Vec<String> {
        let mut got = Vec::with_capacity(n);
        for b in r {
            let b = b.unwrap();
            let name_idx = b.schema().index_of("name").unwrap();
            match StrBatch::of(b.column(name_idx)).unwrap() {
                StrBatch::Plain(a) => {
                    for k in 0..a.len() {
                        got.push(a.value(k).to_string());
                    }
                }
                StrBatch::Dict {
                    keys,
                    key_nulls,
                    values,
                } => {
                    assert!(key_nulls.is_none());
                    for &key in keys {
                        got.push(values.value(key as usize).to_string());
                    }
                }
            }
        }
        got
    };

    let one = ScanOptions::default().with_decode_threads(1);
    let r1 = f
        .scan_dict(Some(&["id", "mz", "name"]), 1_500, &["name"], &one)
        .unwrap();
    assert_eq!(r1.decode_groups(), 1);
    assert_eq!(
        r1.schema().field_with_name("name").unwrap().data_type(),
        &dict_utf8_type()
    );
    assert_eq!(read_names(r1), want);

    let two = ScanOptions::default().with_decode_threads(2);
    let r2 = f
        .scan_dict(Some(&["id", "mz", "name"]), 1_500, &["name"], &two)
        .unwrap();
    assert_eq!(r2.decode_groups(), 2);
    assert_eq!(
        r2.schema().field_with_name("name").unwrap().data_type(),
        &dict_utf8_type()
    );
    assert_eq!(read_names(r2), want);

    std::fs::remove_file(&p).ok();
}

#[test]
fn utf8_uncompressed_bytes_hint_covers_whole_span_plain_and_dict() {
    let p = tmp("utf8_hint.parquet");
    let n = 2_000usize;
    let plain_vals: Vec<String> = (0..n).map(|i| format!("row_{i:06}_payload")).collect();
    let dict_vals: Vec<String> = (0..n)
        .map(|i| if i % 2 == 0 { "alpha_val" } else { "beta_val" }.to_string())
        .collect();
    let mut w = TableWriter::new(&p)
        .with_row_group_rows(1_000)
        .with_plain_column("plain_s");
    w.write_cols(vec![
        Col::Str("plain_s".into(), plain_vals.clone()),
        Col::Str("dict_s".into(), dict_vals.clone()),
        Col::U32("id".into(), (0..n as u32).collect()),
    ])
    .unwrap();
    w.close().unwrap();

    let f = TableFile::open(&p).unwrap();
    let meta = f.meta.metadata();
    assert_eq!(meta.num_row_groups(), 2);
    assert!(meta
        .row_group(0)
        .column(0)
        .dictionary_page_offset()
        .is_none());
    assert!(meta
        .row_group(1)
        .column(0)
        .dictionary_page_offset()
        .is_none());
    assert!(meta
        .row_group(0)
        .column(1)
        .dictionary_page_offset()
        .is_some());
    assert!(meta
        .row_group(1)
        .column(1)
        .dictionary_page_offset()
        .is_some());

    let plain_expected: usize = (0..meta.num_row_groups())
        .map(|g| {
            let rg = meta.row_group(g);
            let raw = rg.column(0).uncompressed_size().max(0) as u64;
            let rg_rows = rg.num_rows().max(0) as u64;
            raw.saturating_sub(rg_rows * 4) as usize
        })
        .sum();
    let plain_hint = f.utf8_uncompressed_bytes_hint("plain_s").unwrap();
    assert_eq!(plain_hint, plain_expected);
    let total_plain_bytes: usize = plain_vals.iter().map(String::len).sum();
    assert!(
        plain_hint >= total_plain_bytes && plain_hint < total_plain_bytes + 1_024,
        "hint {plain_hint} vs actual {total_plain_bytes}"
    );

    let dict_expected: usize = (0..meta.num_row_groups())
        .map(|g| meta.row_group(g).column(1).uncompressed_size().max(0) as usize)
        .sum();
    let dict_hint = f.utf8_uncompressed_bytes_hint("dict_s").unwrap();
    assert_eq!(dict_hint, dict_expected);
    assert!(dict_hint > 0);

    let rg0_raw = meta.row_group(0).column(0).uncompressed_size().max(0) as u64;
    let rg0_plain = rg0_raw.saturating_sub(1_000 * 4);
    assert_eq!(
        f.span(0, 1_000)
            .unwrap()
            .utf8_uncompressed_bytes_hint("plain_s")
            .unwrap(),
        rg0_plain as usize
    );
    assert_eq!(
        f.span(100, 500)
            .unwrap()
            .utf8_uncompressed_bytes_hint("plain_s")
            .unwrap(),
        ((u128::from(rg0_plain) * 500) / 1_000) as usize
    );
    assert_eq!(
        f.span(500, 1_000)
            .unwrap()
            .utf8_uncompressed_bytes_hint("plain_s")
            .unwrap(),
        ((plain_expected as u128 * 1_000) / 2_000) as usize
    );
    assert_eq!(
        f.span(50, 0)
            .unwrap()
            .utf8_uncompressed_bytes_hint("plain_s")
            .unwrap(),
        0
    );
    assert_eq!(f.utf8_uncompressed_bytes_hint("id").unwrap(), 0);
    assert!(f.utf8_uncompressed_bytes_hint("nope").is_err());

    let (po, pd) = f.str_flat("plain_s").unwrap();
    assert_eq!(po.len(), n + 1);
    assert_eq!(&pd[po[0]..po[1]], &plain_vals[0]);
    assert_eq!(&pd[po[n - 1]..po[n]], &plain_vals[n - 1]);
    let (d_off, d_data) = f.str_flat("dict_s").unwrap();
    assert_eq!(d_off.len(), n + 1);
    assert_eq!(&d_data[d_off[0]..d_off[1]], &dict_vals[0]);
    assert_eq!(&d_data[d_off[n - 1]..d_off[n]], &dict_vals[n - 1]);

    std::fs::remove_file(&p).ok();
}

#[test]
fn column_proven_non_null_checks_required_and_rg_null_stats() {
    let p = tmp("non_null_stats.parquet");
    let n = 300usize;
    let mut w = TableWriter::new(&p).with_row_group_rows(100);
    w.write_cols(vec![
        Col::Str("req".into(), (0..n).map(|i| format!("r{i}")).collect()),
        Col::OptStr(
            "opt_clean".into(),
            (0..n).map(|i| Some(format!("c{i}"))).collect(),
        ),
        Col::OptStr(
            "opt_mixed".into(),
            (0..n)
                .map(|i| {
                    if i == 150 {
                        None
                    } else {
                        Some(format!("m{i}"))
                    }
                })
                .collect(),
        ),
    ])
    .unwrap();
    w.close().unwrap();

    let f = TableFile::open(&p).unwrap();
    assert!(f.column_proven_non_null("req").unwrap());
    assert!(f.column_proven_non_null("opt_clean").unwrap());
    assert!(!f.column_proven_non_null("opt_mixed").unwrap());
    assert!(!f.column_proven_non_null("absent").unwrap());

    // Row groups 0 and 2 have null_count == 0; row group 1 has null_count == 1.
    assert!(f
        .span(0, 100)
        .unwrap()
        .column_proven_non_null("opt_mixed")
        .unwrap());
    assert!(f
        .span(200, 100)
        .unwrap()
        .column_proven_non_null("opt_mixed")
        .unwrap());
    assert!(!f
        .span(100, 10)
        .unwrap()
        .column_proven_non_null("opt_mixed")
        .unwrap());
    assert!(!f
        .span(50, 100)
        .unwrap()
        .column_proven_non_null("opt_mixed")
        .unwrap());
    assert!(f
        .span(0, 0)
        .unwrap()
        .column_proven_non_null("opt_mixed")
        .unwrap());
    assert!(!f
        .span(0, 0)
        .unwrap()
        .column_proven_non_null("absent")
        .unwrap());

    // Empty table: existing columns are non-null, absent columns return false.
    let e = tmp("non_null_empty.parquet");
    write_table(
        &e,
        vec![
            Col::Str("req".into(), vec![]),
            Col::OptStr("opt".into(), vec![]),
        ],
    )
    .unwrap();
    let fe = TableFile::open(&e).unwrap();
    assert!(fe.column_proven_non_null("req").unwrap());
    assert!(fe.column_proven_non_null("opt").unwrap());
    assert!(!fe.column_proven_non_null("absent").unwrap());

    // Without statistics, only schema-REQUIRED columns (max_def_level == 0) are proven non-null.
    let ns = tmp("non_null_no_stats.parquet");
    let (schema, batch) = cols_to_batch(
        &ns,
        vec![
            Col::Str("req".into(), vec!["a".into(), "b".into()]),
            Col::OptStr("opt_clean".into(), vec![Some("a".into()), Some("b".into())]),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
        .build();
    let mut aw =
        ArrowWriter::try_new(std::fs::File::create(&ns).unwrap(), schema, Some(props)).unwrap();
    aw.write(&batch).unwrap();
    aw.close().unwrap();
    let fns = TableFile::open(&ns).unwrap();
    assert!(fns.column_proven_non_null("req").unwrap());
    assert!(!fns.column_proven_non_null("opt_clean").unwrap());

    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&e).ok();
    std::fs::remove_file(&ns).ok();
}

#[test]
fn str_flat_dict_and_plain_match_str_and_respect_shrink_gate() {
    let p = tmp("str_flat_dict_plain_shrink.parquet");
    let n = 2_000usize;
    let plain_vals: Vec<String> = (0..n)
        .map(|i| {
            if i % 17 == 0 {
                String::new()
            } else {
                format!("PEPTIDE_é_µ_{i:05}")
            }
        })
        .collect();
    let dict_pool = ["alpha_val", "beta_val", "γ_mod", ""];
    let dict_vals: Vec<String> = (0..n)
        .map(|i| dict_pool[i % dict_pool.len()].to_string())
        .collect();
    let skew_vals: Vec<String> = (0..n)
        .map(|i| {
            if i < 1_000 {
                "a".to_string()
            } else {
                "Z".repeat(50)
            }
        })
        .collect();
    let mut w = TableWriter::new(&p)
        .with_row_group_rows(1_000)
        .with_plain_column("plain_s");
    w.write_cols(vec![
        Col::Str("plain_s".into(), plain_vals),
        Col::Str("dict_s".into(), dict_vals),
        Col::Str("skew_s".into(), skew_vals),
    ])
    .unwrap();
    w.close().unwrap();

    let f = TableFile::open(&p).unwrap();
    let check_handle = |h: &TableFile| {
        for col in ["plain_s", "dict_s", "skew_s"] {
            let want = h.str(col).unwrap();
            let (off, data) = h.str_flat(col).unwrap();
            assert_eq!(off.len(), want.len() + 1, "{col}");
            for &o in &off {
                assert!(data.is_char_boundary(o), "{col} offset {o}");
            }
            let got: Vec<&str> = (0..want.len()).map(|i| &data[off[i]..off[i + 1]]).collect();
            let want_refs: Vec<&str> = want.iter().map(String::as_str).collect();
            assert_eq!(got, want_refs, "{col}");
        }
    };
    check_handle(&f);
    check_handle(&f.span(0, 1_000).unwrap());
    check_handle(&f.span(1_000, 1_000).unwrap());
    check_handle(&f.span(250, 1_100).unwrap());
    check_handle(&f.span(50, 0).unwrap());

    let mib = 1usize << 20;
    assert!(!should_shrink_flat(0, 0));
    assert!(!should_shrink_flat(0, mib));
    assert!(should_shrink_flat(0, mib + 1));
    assert!(!should_shrink_flat(31 * mib, 32 * mib));
    assert!(!should_shrink_flat(30 * mib, 32 * mib));
    assert!(should_shrink_flat(29 * mib, 32 * mib));
    assert!(!should_shrink_flat(100, 50));

    std::fs::remove_file(&p).ok();
}

#[test]
fn list_f32_values_hint_and_flat_fast_path_match_row_decode() {
    use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};

    let p = tmp("list_f32_hint_and_flat.parquet");
    let n = 200usize;
    let rows: Vec<Option<Vec<f32>>> = (0..n)
        .map(|i| match i % 7 {
            0 => None,
            1 => Some(vec![]),
            _ => Some(vec![
                if i % 3 == 0 { -0.0f32 } else { i as f32 * 0.25 },
                f32::MIN_POSITIVE,
                1.25f32,
            ]),
        })
        .collect();
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let mut small_offs = Vec::with_capacity(n + 1);
    let mut large_offs = Vec::with_capacity(n + 1);
    let mut vals = Vec::new();
    let mut valid = Vec::with_capacity(n);
    small_offs.push(0i32);
    large_offs.push(0i64);
    for r in &rows {
        match r {
            Some(v) => {
                vals.extend_from_slice(v);
                valid.push(true);
            }
            None => valid.push(false),
        }
        small_offs.push(vals.len() as i32);
        large_offs.push(vals.len() as i64);
    }
    let val_arr: ArrayRef = Arc::new(Float32Array::from(vals));
    let nulls = NullBuffer::from(valid);
    let small_arr: ArrayRef = Arc::new(ListArray::new(
        item_field.clone(),
        OffsetBuffer::new(ScalarBuffer::from(small_offs)),
        val_arr.clone(),
        Some(nulls.clone()),
    ));
    let large_arr: ArrayRef = Arc::new(LargeListArray::new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(large_offs)),
        val_arr,
        Some(nulls),
    ));
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "small_l",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            true,
        ),
        Field::new(
            "large_l",
            DataType::LargeList(Arc::new(Field::new("item", DataType::Float32, true))),
            true,
        ),
        Field::new("id", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            small_arr,
            large_arr,
            Arc::new(UInt32Array::from((0..n as u32).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .build();
    let mut aw =
        ArrowWriter::try_new(std::fs::File::create(&p).unwrap(), schema, Some(props)).unwrap();
    aw.write(&batch).unwrap();
    aw.close().unwrap();

    let count_elems = |range: std::ops::Range<usize>| -> usize {
        rows[range]
            .iter()
            .filter_map(|r| r.as_ref())
            .map(Vec::len)
            .sum()
    };
    let f = TableFile::open(&p).unwrap();
    assert_eq!(f.meta.metadata().num_row_groups(), 2);
    for col in ["small_l", "large_l"] {
        assert_eq!(
            f.list_f32_values_hint(col).unwrap(),
            count_elems(0..n),
            "{col}"
        );
        assert_eq!(
            f.span(0, 100).unwrap().list_f32_values_hint(col).unwrap(),
            count_elems(0..100),
            "{col} rg0"
        );
        assert_eq!(
            f.span(100, 100).unwrap().list_f32_values_hint(col).unwrap(),
            count_elems(100..200),
            "{col} rg1"
        );
        assert_eq!(
            f.span(50, 0).unwrap().list_f32_values_hint(col).unwrap(),
            0,
            "{col} empty span"
        );
        for h in [
            f.span(0, n).unwrap(),
            f.span(0, 100).unwrap(),
            f.span(40, 120).unwrap(),
            f.span(50, 0).unwrap(),
        ] {
            let want = h.list_f32(col).unwrap();
            let (off, flat) = h.list_f32_flat(col).unwrap();
            assert_eq!(off.len(), want.len() + 1, "{col}");
            for (i, w) in want.iter().enumerate() {
                let got_bits: Vec<u32> = flat[off[i]..off[i + 1]]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                let want_bits: Vec<u32> = w.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got_bits, want_bits, "{col} row {i}");
            }
        }
    }
    assert_eq!(f.list_f32_values_hint("id").unwrap(), 0);
    assert!(f.list_f32_values_hint("missing").is_err());

    // Sliced non-null List and LargeList (first_lo > 0) plus outer-null fallback with a
    // non-empty physical slot hidden behind the null row.
    let f32_field = Arc::new(Field::new("item", DataType::Float32, true));
    let sliced_small: ArrayRef = Arc::new(
        ListArray::new(
            f32_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 3, 5, 5, 6])),
            Arc::new(Float32Array::from(vec![
                10.0f32, 11.0, 20.0, 30.0, 31.0, 40.0,
            ])),
            None,
        )
        .slice(1, 3),
    );
    let mut off = Vec::new();
    let mut out = Vec::new();
    push_list_f32_flat(&mut off, &mut out, &sliced_small, "s").unwrap();
    assert_eq!(off, vec![0, 1, 3, 3]);
    assert_eq!(out, vec![20.0f32, 30.0, 31.0]);

    let sliced_large: ArrayRef = Arc::new(
        LargeListArray::new(
            f32_field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 1, 3, 4])),
            Arc::new(Float32Array::from(vec![1.0f32, 2.0, 3.0, 4.0])),
            None,
        )
        .slice(1, 2),
    );
    let mut loff = Vec::new();
    let mut lout = Vec::new();
    push_list_f32_flat(&mut loff, &mut lout, &sliced_large, "l").unwrap();
    assert_eq!(loff, vec![0, 2, 3]);
    assert_eq!(lout, vec![2.0f32, 3.0, 4.0]);

    let null_with_payload: ArrayRef = Arc::new(ListArray::new(
        f32_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 3, 5])),
        Arc::new(Float32Array::from(vec![1.0f32, 2.0, 99.0, 3.0, 4.0])),
        Some(NullBuffer::from(vec![true, false, true])),
    ));
    let mut noff = Vec::new();
    let mut nout = Vec::new();
    push_list_f32_flat(&mut noff, &mut nout, &null_with_payload, "n").unwrap();
    assert_eq!(noff, vec![0, 2, 2, 4]);
    assert_eq!(nout, vec![1.0f32, 2.0, 3.0, 4.0]);

    let not_list: ArrayRef = Arc::new(UInt32Array::from(vec![1u32, 2]));
    let err = push_list_f32_flat(&mut Vec::new(), &mut Vec::new(), &not_list, "bad")
        .unwrap_err()
        .to_string();
    assert!(err.contains("is not a list"), "{err}");

    let i32_list: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2])),
        Arc::new(Int32Array::from(vec![1i32, 2])),
        None,
    ));
    let err = push_list_f32_flat(&mut Vec::new(), &mut Vec::new(), &i32_list, "bad_inner")
        .unwrap_err()
        .to_string();
    assert!(err.contains("inner is not f32"), "{err}");

    std::fs::remove_file(&p).ok();
}

#[test]
fn push_str_flat_handles_sliced_and_null_batches() {
    let base: ArrayRef = Arc::new(StringArray::from(vec![
        "skip_me", "héllo", "", "αβ", "tail",
    ]));
    let sliced = base.slice(1, 3);
    let mut offsets = vec![0usize, 3];
    let mut data = String::from("pre");
    push_str_flat(&mut offsets, &mut data, &sliced, "col").unwrap();
    let want = ["pre", "héllo", "", "αβ"];
    assert_eq!(offsets.len(), want.len() + 1);
    for (i, w) in want.iter().enumerate() {
        assert_eq!(&data[offsets[i]..offsets[i + 1]], *w);
    }

    let with_null: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some("c")]));
    let mut o2 = vec![0usize, 1, 2];
    let mut d2 = String::from("xy");
    let err = push_str_flat(&mut o2, &mut d2, &with_null, "col")
        .unwrap_err()
        .to_string();
    assert_eq!(err, reject_null("col", 3).to_string());
}
