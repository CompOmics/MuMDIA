use super::*;

/// A per-process scratch path; tests in this module run concurrently.
fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_psms_stream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// One accepted row whose every column varies with `i`, with nulls in the MS1 columns.
fn row(i: usize) -> CandOut {
    let f = i as f64;
    CandOut {
        cid: i as u32,
        peak_rank: (i % 3) as u8,
        apex_rt: 100.0 + f * 0.25,
        apex_int: 1.0 + (i % 97) as f32,
        n_match: (i % 7) as i32,
        corun: (i % 5) as i32,
        npred: 6,
        calrt: if i.is_multiple_of(11) {
            f64::NAN
        } else {
            f * 0.5
        },
        win_lo: 0.0,
        win_hi: 0.0,
        mz: 400.0 + (i % 1000) as f64 * 0.01,
        contested: (i % 4) as f64 * 0.25,
        contested_count_frac: (i % 3) as f64 / 3.0,
        apportioned_frac: (i % 2) as f64,
        z: 2 + (i % 2) as i32,
        label: if i.is_multiple_of(2) {
            "target"
        } else {
            "decoy"
        }
        .to_string(),
        base: (i / 2) as u32,
        pform: format!("PEPT{}IDEK", i % 50),
        prot: format!("P{}", i % 13),
        irt: (i % 200) as f32 * 0.1,
        ms1_m1: i.is_multiple_of(3).then_some(f),
        ms1_mono: (!i.is_multiple_of(5)).then_some(f * 2.0),
        ms1_i1: None,
        ms1_i2: (i % 7 == 1).then_some(-f),
        ms1_mono_ppm: None,
        gate_apex: (i % 10) as f32 * 0.1,
        gate_peak_spectral: 0.5,
        gate_coelution: -0.25,
        gate_spectral_entropy: (i % 9) as f32,
        gate_window_mean: 0.0,
        deconv_explained: 0.0,
        deconv_active: 1.0,
        deconv_share: 0.5,
        deconv_collin: 0.125,
        deconv_shadow: 0.0,
        im: ApexIm {
            apex_im: i.is_multiple_of(4).then_some(0.8 + f * 1e-4),
            apex_im_mad: (i % 3 == 1).then_some(f * 1e-5),
            ms1_apex_im: (!i.is_multiple_of(6)).then_some(0.9 - f * 1e-5),
            im_pred_cal: (!i.is_multiple_of(13)).then_some(1.0 + f * 1e-6),
        },
        q1f: None,
        chrom: Vec::new(),
        chrom_q1: Vec::new(),
        chrom_q1_class: Vec::new(),
        peaks: Vec::new(),
    }
}

/// The streamed table is the `write_table` file: at 0 rows (the one empty chunk), one
/// row, exactly one chunk (whose last chunk `push` wrote, so `finish` writes no tail),
/// one past it, and two chunks plus a short tail. The unstreamed arm is `write_table`
/// over the whole table, which is how the table was written before it was streamed.
/// Every optional column group is covered by the second configuration, and the 1/K0
/// columns of v4 by the 4D cases (`has_im`), which store them per row. A 3D table has
/// main's v2 column set, its `apex_im` null whatever the rows carry.
#[test]
fn the_streamed_psms_table_is_the_write_table_file() {
    let c = WRITE_TABLE_CHUNK_ROWS;
    let wide = ExtractConfig {
        emit_contested_features: true,
        emit_gate_diagnostics: true,
        emit_demix_features: true,
        ..ExtractConfig::default()
    };
    let cases: [(&str, &ExtractConfig, usize, bool); 10] = [
        ("default", &ExtractConfig::default(), 0, false),
        ("default", &ExtractConfig::default(), 1, false),
        ("default", &ExtractConfig::default(), c, false),
        ("default", &ExtractConfig::default(), c + 1, false),
        ("default", &ExtractConfig::default(), 2 * c + 3, false),
        ("wide", &wide, 0, false),
        ("wide", &wide, c + 1, false),
        ("im", &ExtractConfig::default(), 0, true),
        ("im", &ExtractConfig::default(), 2 * c + 3, true),
        ("wide_im", &wide, c + 1, true),
    ];
    for (tag, cfg, n, has_im) in cases {
        let streamed = scratch(&format!("streamed_{tag}_{n}.parquet"));
        let whole = scratch(&format!("whole_{tag}_{n}.parquet"));
        let (mut s, mut w) = (
            PsmStream::new(&streamed, true, 7, has_im),
            PsmStream::new(&whole, false, 7, has_im),
        );
        for i in 0..n {
            s.push(row(i), cfg).unwrap();
            w.push(row(i), cfg).unwrap();
            // Streamed, a full chunk leaves nothing pending; whole, nothing is written.
            assert_eq!(s.rows.len(), (i + 1) % c, "{tag} {n}: pending rows");
            assert_eq!(w.rows.len(), i + 1);
        }
        let (s_written, _) = s.finish(cfg).unwrap();
        let (w_written, _) = w.finish(cfg).unwrap();
        assert_eq!(s_written.rows, n as u64, "{tag} {n}");
        assert_eq!(w_written.rows, n as u64, "{tag} {n}");
        assert_eq!(
            std::fs::read(&streamed).unwrap(),
            std::fs::read(&whole).unwrap(),
            "{tag}, {n} rows: streamed psms_extracted differs from write_table's"
        );
        // The hash taken while writing is the hash of the published file.
        assert_eq!(
            s_written.content_hash,
            mumdia_io::hash::blake3_file(&streamed).unwrap(),
            "{tag} {n}: streamed hash"
        );
        assert_eq!(s_written.content_hash, w_written.content_hash, "{tag} {n}");
        let t = TableFile::open(&streamed).unwrap();
        assert_eq!(t.nrows, n);
        if n > 0 {
            // The global offset is applied to every chunk, not only the first.
            assert_eq!(t.u32("candidate_id").unwrap()[n - 1], (n - 1) as u32 + 7);
        }
        // The 1/K0 columns: v4 reads back row for row; v2 is main's column set with
        // its one null `apex_im`.
        let names = t.column_names();
        let im_names = ["apex_im_mad", "ms1_apex_im", "im_pred_cal"];
        let ims: Vec<ApexIm> = (0..n).map(|i| row(i).im).collect();
        if has_im {
            assert_eq!(psms_schema(&streamed).unwrap(), ("psms_extracted", 4));
            assert_eq!(
                &names[3..7],
                ["apex_im", "apex_im_mad", "ms1_apex_im", "im_pred_cal"]
            );
            for (name, f) in [
                (
                    "apex_im",
                    (|a: &ApexIm| a.apex_im) as fn(&ApexIm) -> Option<f64>,
                ),
                ("apex_im_mad", |a: &ApexIm| a.apex_im_mad),
                ("ms1_apex_im", |a: &ApexIm| a.ms1_apex_im),
                ("im_pred_cal", |a: &ApexIm| a.im_pred_cal),
            ] {
                let want: Vec<Option<f64>> = ims.iter().map(f).collect();
                assert_eq!(t.opt_f64(name).unwrap(), want, "{tag} {n} {name}");
            }
        } else {
            assert_eq!(psms_schema(&streamed).unwrap(), ("psms_extracted", 2));
            assert_eq!(names[3], "apex_im");
            assert!(t.opt_f64("apex_im").unwrap().iter().all(Option::is_none));
            assert!(im_names.iter().all(|c| !names.iter().any(|x| x == c)));
        }
    }
}

/// A chunk that cannot be written is an error from the push that fills it, not before
/// and not later, and nothing is published at the path.
#[test]
fn a_failed_chunk_write_is_the_error_of_the_push_that_filled_it() {
    // The parent of the output is a FILE, so the writer cannot create its temp file.
    let parent = scratch("not_a_directory");
    std::fs::write(&parent, b"a file").unwrap();
    let out = format!("{parent}/psms_extracted.parquet");
    let cfg = ExtractConfig::default();
    let mut s = PsmStream::new(&out, true, 0, false);
    for i in 0..WRITE_TABLE_CHUNK_ROWS - 1 {
        s.push(row(i), &cfg).unwrap();
    }
    assert!(
        s.push(row(0), &cfg).is_err(),
        "the full chunk's write must fail"
    );
    drop(s);
    assert!(!std::path::Path::new(&out).exists());
}

/// Temp files a writer left next to `path` (`AtomicPath` names them `<path>.tmp-*`).
fn leftovers(path: &str) -> Vec<String> {
    let p = std::path::Path::new(path);
    let stem = format!("{}.tmp-", p.file_name().unwrap().to_str().unwrap());
    std::fs::read_dir(p.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_str().unwrap().to_string())
        .filter(|n| n.starts_with(&stem))
        .collect()
}

/// After a failed psms_extracted write the chromatogram table the writer thread was
/// fed is not published: the call returns that error, the chromatograms table already
/// at the path is untouched and no temp file is left. Without a failure it is published.
#[test]
fn a_failed_psms_write_leaves_the_previous_chromatograms_in_place() {
    let path = scratch("chromatograms.parquet");
    let table = |v: Vec<u32>| vec![Col::U32("candidate_id".into(), v)];
    write_table(&path, table(vec![1, 2, 3])).unwrap();
    let before = std::fs::read(&path).unwrap();

    let mut w = TableWriter::new(&path).with_content_hash();
    w.write_cols(table(vec![9])).unwrap();
    let err =
        close_chromatograms(w, Err::<(), _>(anyhow::anyhow!("psms write failed"))).unwrap_err();
    assert!(err.to_string().contains("psms write failed"), "{err}");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "replaced after a failure"
    );
    assert!(leftovers(&path).is_empty(), "{:?}", leftovers(&path));

    let mut w = TableWriter::new(&path).with_content_hash();
    w.write_cols(table(vec![9])).unwrap();
    let ((), published) = close_chromatograms(w, Ok(())).unwrap();
    assert_eq!(published.rows, 1);
    assert_eq!(
        published.content_hash,
        mumdia_io::hash::blake3_file(&path).unwrap()
    );
    assert_eq!(
        TableFile::open(&path).unwrap().u32("candidate_id").unwrap(),
        vec![9]
    );
    assert!(leftovers(&path).is_empty());
}
