use super::*;
use crate::hash::blake3_file;

fn dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "mumdia_hash_on_write_{}_{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cols(n: usize) -> Vec<Col> {
    vec![
        Col::U32("id".into(), (0..n as u32).collect()),
        Col::F64("mz".into(), (0..n).map(|i| i as f64 * 1.000_7).collect()),
        Col::Str(
            "label".into(),
            (0..n)
                .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                .collect(),
        ),
        Col::OptF32(
            "im".into(),
            (0..n).map(|i| (i % 4 != 1).then_some(i as f32)).collect(),
        ),
        Col::ListF32(
            "trace".into(),
            (0..n)
                .map(|i| (0..(i % 9)).map(|k| (i * k) as f32).collect())
                .collect(),
        ),
        Col::LargeListF32(
            "rt".into(),
            (0..n)
                .map(|i| (0..(i % 5)).map(|k| k as f32 * 0.25).collect())
                .collect(),
        ),
    ]
}

fn check(path: &str, w: &Written, rows: usize) {
    assert_eq!(w.rows, rows as u64, "{path}");
    assert_eq!(w.content_hash, blake3_file(path).unwrap(), "{path}");
}

#[test]
fn write_table_and_table_writer_digests_are_the_file_digests() {
    let d = dir("table");
    // Empty (schema only), one row, a sub-chunk table, and several 65,536-row chunks.
    for n in [0usize, 1, 1_000, 2 * WRITE_TABLE_CHUNK_ROWS + 17] {
        let hashed = d
            .join(format!("hashed_{n}.parquet"))
            .to_string_lossy()
            .to_string();
        let plain = d
            .join(format!("plain_{n}.parquet"))
            .to_string_lossy()
            .to_string();
        let w = write_table_hashed(&hashed, cols(n)).unwrap();
        check(&hashed, &w, n);
        write_table(&plain, cols(n)).unwrap();
        assert_eq!(
            std::fs::read(&hashed).unwrap(),
            std::fs::read(&plain).unwrap(),
            "hashing must not change the file ({n} rows)"
        );
    }
    // Many row groups through a capped TableWriter, fed in uneven chunks.
    let p = d.join("capped.parquet").to_string_lossy().to_string();
    let mut w = TableWriter::new(&p)
        .with_row_group_rows(1_000)
        .with_content_hash();
    let n = 7_777;
    let mut rows = 0;
    for (a, b) in [
        (0usize, 10usize),
        (10, 3_000),
        (3_000, 3_000),
        (3_000, 7_777),
    ] {
        let all = cols(n);
        w.write_cols(all.into_iter().map(|c| slice_col(c, a, b)).collect())
            .unwrap();
        rows += b - a;
    }
    let written = w.close_hashed().unwrap();
    check(&p, &written, rows);
    assert_eq!(TableFile::open(&p).unwrap().row_group_rows().len(), 8);
    let _ = std::fs::remove_dir_all(&d);
}

fn slice_col(c: Col, a: usize, b: usize) -> Col {
    match c {
        Col::U32(n, v) => Col::U32(n, v[a..b].to_vec()),
        Col::F64(n, v) => Col::F64(n, v[a..b].to_vec()),
        Col::Str(n, v) => Col::Str(n, v[a..b].to_vec()),
        Col::OptF32(n, v) => Col::OptF32(n, v[a..b].to_vec()),
        Col::ListF32(n, v) => Col::ListF32(n, v[a..b].to_vec()),
        Col::LargeListF32(n, v) => Col::LargeListF32(n, v[a..b].to_vec()),
        _ => unreachable!("not in the fixture"),
    }
}

#[test]
fn batch_writer_and_splice_digests_are_the_file_digests() {
    let d = dir("batch");
    let (schema, batch) = cols_to_batch("fixture", cols(5_000)).unwrap();
    let p = |x: &str| d.join(x).to_string_lossy().to_string();

    // BatchWriter: no batch at all, one batch, and one batch split into many row groups.
    for (name, batches, cap) in [
        ("bw_empty", vec![], Some(100)),
        ("bw_one", vec![batch.clone()], None),
        (
            "bw_many",
            vec![batch.clone(), batch.slice(0, 1_234)],
            Some(700),
        ),
    ] {
        let path = p(&format!("{name}.parquet"));
        let mut opts = WriteOptions::new().content_hash();
        if let Some(c) = cap {
            opts = opts.row_group_rows(c);
        }
        let mut w = BatchWriter::with_options(&path, schema.clone(), opts).unwrap();
        let mut rows = 0;
        for b in &batches {
            w.write(b).unwrap();
            rows += b.num_rows();
        }
        check(&path, &w.close_hashed().unwrap(), rows);
    }

    // SpliceWriter over two capped sources, hashed and not.
    let a = p("src_a.parquet");
    let b = p("src_b.parquet");
    let mut w = TableWriter::new(&a).with_row_group_rows(1_500);
    w.write_cols(cols(4_000)).unwrap();
    w.close().unwrap();
    let mut w = TableWriter::new(&b).with_row_group_rows(1_500);
    w.write_cols(cols(2_000)).unwrap();
    w.close().unwrap();
    let spliced = p("spliced.parquet");
    let mut s = SpliceWriter::create_hashed(&spliced, &a).unwrap();
    s.append_row_groups(&a, |_| true).unwrap();
    s.append_row_groups(&b, |k| k == 1).unwrap();
    let written = s.close_hashed().unwrap();
    check(&spliced, &written, 4_000 + 500);
    let unhashed = p("spliced_plain.parquet");
    let mut s = SpliceWriter::create(&unhashed, &a).unwrap();
    s.append_row_groups(&a, |_| true).unwrap();
    s.append_row_groups(&b, |k| k == 1).unwrap();
    s.close().unwrap();
    assert_eq!(
        std::fs::read(&spliced).unwrap(),
        std::fs::read(&unhashed).unwrap()
    );
    // An empty splice (footer only) is hashed too.
    let empty = p("spliced_empty.parquet");
    let s = SpliceWriter::create_hashed(&empty, &a).unwrap();
    check(&empty, &s.close_hashed().unwrap(), 0);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn splice_refusal_names_the_column_whose_width_differs() {
    let d = dir("splice_width");
    let p = |x: &str| d.join(x).to_string_lossy().to_string();
    let table = |path: &str, wide: bool| {
        let (dt, x): (DataType, ArrayRef) = if wide {
            (
                DataType::Float64,
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
            )
        } else {
            (
                DataType::Float32,
                Arc::new(Float32Array::from(vec![1.0, 2.0])),
            )
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("f", dt, false),
        ]));
        let cid: ArrayRef = Arc::new(UInt32Array::from(vec![0u32, 1]));
        let b = RecordBatch::try_new(schema.clone(), vec![cid, x]).unwrap();
        write_batches(path, schema, &[b]).unwrap();
    };
    let (old, new) = (p("v3.parquet"), p("v4.parquet"));
    table(&old, true);
    table(&new, false);
    let mut s = SpliceWriter::create(&p("pooled.parquet"), &old).unwrap();
    s.append_row_groups(&old, |_| true).unwrap();
    let e = s.append_row_groups(&new, |_| true).unwrap_err().to_string();
    assert!(
        e.contains("column \"f\" is FLOAT here and DOUBLE in the table"),
        "{e}"
    );
    assert!(e.contains("same engine version"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn close_hashed_refuses_a_writer_that_was_not_asked_to_hash() {
    let d = dir("refuse");
    let p = d.join("x.parquet").to_string_lossy().to_string();
    let mut w = TableWriter::new(&p);
    w.write_cols(cols(3)).unwrap();
    let e = w.close_hashed().unwrap_err().to_string();
    assert!(e.contains("content_hash"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn sink_always_buffers_writes_whether_hashing_is_on_or_off() {
    use std::io::Write;
    let d = dir("sink_buf");
    let p_off = d.join("off.bin");
    let p_on = d.join("on.bin");

    let mut s_off = Sink::create(&p_off, false).unwrap();
    let mut s_on = Sink::create(&p_on, true).unwrap();
    assert_eq!(s_off.0.capacity(), SINK_BUFFER_BYTES);
    assert_eq!(s_on.0.capacity(), SINK_BUFFER_BYTES);

    let chunk = [0x5au8; 17];
    for _ in 0..2_000 {
        s_off.write_all(&chunk).unwrap();
        s_on.write_all(&chunk).unwrap();
    }
    assert!(s_off.finish().unwrap().is_none());
    let digest = s_on.finish().unwrap().unwrap();
    assert_eq!(digest, blake3_file(p_on.to_str().unwrap()).unwrap());
    assert_eq!(
        std::fs::read(&p_off).unwrap(),
        std::fs::read(&p_on).unwrap()
    );
    let _ = std::fs::remove_dir_all(&d);
}
