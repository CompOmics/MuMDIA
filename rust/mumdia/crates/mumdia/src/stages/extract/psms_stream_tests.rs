use super::*;
use mumdia_io::table::write_table;

/// A per-process scratch path; tests in this module run concurrently.
fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_psms_stream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// Synthetic library matching the metadata previously duplicated on each `CandOut`.
fn test_lib(n: usize) -> crate::index::Library {
    let cands = (0..n)
        .map(|i| crate::index::Candidate {
            candidate_id: i as u32,
            base_peptide_id: (i / 2) as u32,
            peptidoform: format!("PEPT{}IDEK", i % 50),
            charge: 2 + (i % 2) as i32,
            precursor_mz: 400.0 + (i % 1000) as f64 * 0.01,
            predicted_irt: (i % 200) as f32 * 0.1,
            is_decoy: !i.is_multiple_of(2),
            protein: format!("P{}", i % 13),
            frag_start: 0,
            n_frag: 0,
        })
        .collect();
    crate::index::Library::from_candidates(cands, Vec::new(), Vec::new(), Vec::new(), Vec::new())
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
        contested: (i % 4) as f64 * 0.25,
        contested_count_frac: (i % 3) as f64 / 3.0,
        apportioned_frac: (i % 2) as f64,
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
        chrom_axis: Vec::new(),
        chrom: Vec::new(),
        chrom_q1_axis: Vec::new(),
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
        let lib = test_lib(n);
        let streamed = scratch(&format!("streamed_{tag}_{n}.parquet"));
        let whole = scratch(&format!("whole_{tag}_{n}.parquet"));
        let (mut s, mut w) = (
            PsmStream::new(&streamed, true, 7, has_im, true),
            PsmStream::new(&whole, false, 7, has_im, true),
        );
        for i in 0..n {
            s.push(row(i), &lib, cfg).unwrap();
            w.push(row(i), &lib, cfg).unwrap();
            // Streamed, a full chunk leaves nothing pending; whole, nothing is written.
            assert_eq!(s.rows.len(), (i + 1) % c, "{tag} {n}: pending rows");
            assert_eq!(w.rows.len(), i + 1);
        }
        let (s_written, _) = s.finish(&lib, cfg).unwrap();
        let (w_written, _) = w.finish(&lib, cfg).unwrap();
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
    let lib = test_lib(WRITE_TABLE_CHUNK_ROWS);
    let mut s = PsmStream::new(&out, true, 0, false, true);
    for i in 0..WRITE_TABLE_CHUNK_ROWS - 1 {
        s.push(row(i), &lib, &cfg).unwrap();
    }
    assert!(
        s.push(row(0), &lib, &cfg).is_err(),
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

#[test]
fn ei07_async_psm_writer_and_parallel_v2_pretrim_are_byte_identical() {
    // 1. Bounded row-group flight budget applies across all modes.
    let expected_cif = (4 / crate::sched::chains_in_flight().max(1)).max(1);
    assert_eq!(chrom_in_flight(1), expected_cif);
    assert_eq!(chrom_in_flight(64), 1);

    // 2. Async OS-thread PSM writer matches synchronous PsmStream byte-for-byte.
    let c = WRITE_TABLE_CHUNK_ROWS;
    let cfg = ExtractConfig {
        emit_contested_features: true,
        emit_gate_diagnostics: true,
        ..ExtractConfig::default()
    };
    for &n in &[0usize, 1, c, c + 5] {
        let lib = test_lib(n);
        let sync_path = scratch(&format!("ei07_sync_{n}.parquet"));
        let async_path = scratch(&format!("ei07_async_{n}.parquet"));
        let mut sync_psms = PsmStream::new(&sync_path, true, 7, true, true);
        for i in 0..n {
            sync_psms.push(row(i), &lib, &cfg).unwrap();
        }
        let (sync_w, _) = sync_psms.finish(&lib, &cfg).unwrap();

        let async_w = std::thread::scope(|sc| {
            let (ptx, prx) = std::sync::mpsc::sync_channel::<RecordBatch>(2);
            let psm_path = async_path.as_str();
            let h = sc.spawn(move || -> Result<BatchWriter> {
                let mut w: Option<BatchWriter> = None;
                for batch in prx {
                    let writer = match w.as_mut() {
                        Some(existing) => existing,
                        None => {
                            let opened = BatchWriter::with_options(
                                psm_path,
                                batch.schema(),
                                psm_write_options(true),
                            )?;
                            w.insert(opened)
                        }
                    };
                    if batch.num_rows() > 0 {
                        writer.write(&batch)?;
                    }
                }
                Ok(w.expect("at least one batch"))
            });
            let mut rows = PsmRows {
                has_im: true,
                next_cap: WRITE_TABLE_CHUNK_ROWS,
                ..PsmRows::default()
            };
            let mut sent_any = false;
            for i in 0..n {
                rows.push(row(i), &cfg);
                if rows.len() == WRITE_TABLE_CHUNK_ROWS {
                    ptx.send(
                        rows.take_batch(7, &lib, &cfg, WRITE_TABLE_CHUNK_ROWS)
                            .unwrap(),
                    )
                    .unwrap();
                    sent_any = true;
                }
            }
            if rows.len() > 0 || !sent_any {
                ptx.send(rows.take_batch(7, &lib, &cfg, 0).unwrap())
                    .unwrap();
            }
            drop(ptx);
            h.join().unwrap().unwrap().close_hashed()
        })
        .unwrap();
        assert_eq!(sync_w.rows, async_w.rows);
        assert_eq!(sync_w.content_hash, async_w.content_hash);
        assert_eq!(
            std::fs::read(&sync_path).unwrap(),
            std::fs::read(&async_path).unwrap(),
            "n={n}: async PSM writer bytes differ from sync PsmStream"
        );
    }

    // 3. PeakStream: no file at 0 peaks, exact output past chunk boundary, cleanup on abort.
    let pk_empty = scratch("ei07_peaks_empty.parquet");
    let _ = std::fs::remove_file(&pk_empty);
    assert!(PeakStream::new(pk_empty.clone(), 10)
        .finish()
        .unwrap()
        .is_none());
    assert!(!std::path::Path::new(&pk_empty).exists());

    let pk_full = scratch("ei07_peaks_full.parquet");
    let total_peaks = WRITE_TABLE_CHUNK_ROWS + 3;
    let mut ps = PeakStream::new(pk_full.clone(), 10);
    for i in 0..total_peaks {
        ps.push(
            i as u32,
            &((i % 3) as u8, 100.0 + i as f64, 99.0, 101.0, 5.0, 12.5),
        )
        .unwrap();
    }
    assert_eq!(ps.finish().unwrap(), Some(total_peaks as u64));
    let tf = TableFile::open(&pk_full).unwrap();
    let cids = tf.u32("candidate_id").unwrap();
    assert_eq!(cids.len(), total_peaks);
    assert_eq!(cids[0], 10);
    assert_eq!(cids[total_peaks - 1], 10 + (total_peaks as u32 - 1));

    let pk_abort = scratch("ei07_peaks_abort.parquet");
    let _ = std::fs::remove_file(&pk_abort);
    {
        let mut ps_abort = PeakStream::new(pk_abort.clone(), 0);
        for i in 0..WRITE_TABLE_CHUNK_ROWS {
            ps_abort
                .push(i as u32, &(0, 1.0, 0.5, 1.5, 2.0, 3.0))
                .unwrap();
        }
        // Dropped unclosed without calling finish().
    }
    assert!(!std::path::Path::new(&pk_abort).exists());
    assert!(
        leftovers(&pk_abort).is_empty(),
        "{:?}",
        leftovers(&pk_abort)
    );

    // 4. V2 pre-trimmed trace + encode_pretrimmed_axis matches Encoder::encode_im bit-for-bit.
    let mut ref_enc = crate::chromatograms::Encoder::new(3);
    let mut new_enc = crate::chromatograms::Encoder::new(3);
    let neg_zero = f32::from_bits(0x8000_0000);
    let full_ints = vec![1.0f32, 2.0, 3.0];
    let full_ptr = full_ints.as_ptr();
    type TrimCase = (u32, Vec<f32>, Vec<f32>, Vec<f32>, bool);
    let cases: Vec<TrimCase> = vec![
        // Row 0 (rg 0): unobserved empty
        (0, vec![], vec![], vec![], false),
        // Row 1 (rg 0): all +0.0 skeleton
        (
            0,
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![0.8, 0.9, 1.0],
            false,
        ),
        // Row 2 (rg 0): sparse with -0.0 and NaN (must be preserved, not treated as +0.0)
        (
            0,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, neg_zero, 0.0, f32::NAN, 0.0],
            vec![0.1, 0.2, 0.3, 0.4, 0.5],
            false,
        ),
        // Row 3 (rg 1 boundary reset!): same cid and same axis must re-emit axis
        (
            0,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 4.0, 5.0, 0.0, 0.0],
            vec![0.6, 0.7, 0.8, 0.9, 1.0],
            false,
        ),
        // Row 4 (rg 1): same cid and same axis must omit axis
        (
            0,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 7.0, 0.0, 0.0, 0.0],
            vec![1.1, 1.2, 1.3, 1.4, 1.5],
            false,
        ),
        // Row 5 (rg 1): full non-zero trace is zero-copy
        (
            1,
            vec![10.0, 20.0, 30.0],
            full_ints,
            vec![0.5, 0.6, 0.7],
            true,
        ),
    ];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for (idx, (cid, rt, ints, ims, check_ptr)) in cases.into_iter().enumerate() {
        let ref_row = ref_enc
            .encode_im(cid, rt.clone(), ints.clone(), Some(ims.clone()))
            .unwrap();
        let (t_int, t_im, t_off, t_len) = trim_trace_v2(ints, ims, true);
        if check_ptr {
            assert_eq!(
                t_int.as_ptr(),
                full_ptr,
                "full non-zero trace should be zero-copy"
            );
        }
        let new_rt = new_enc.encode_pretrimmed_axis(cid, &rt, t_len).unwrap();
        assert_eq!(bits(&new_rt), bits(&ref_row.rt), "case {idx} rt bits");
        assert_eq!(
            bits(&t_int),
            bits(&ref_row.intensity),
            "case {idx} intensity bits"
        );
        assert_eq!(bits(&t_im), bits(&ref_row.im), "case {idx} im bits");
        assert_eq!(t_off, ref_row.trace_offset, "case {idx} trace_offset");
        assert_eq!(t_len, ref_row.trace_len, "case {idx} trace_len");
    }
}

#[test]
fn ei16_frag_name_chrom_trace_q1t_pretrim_and_presized_chunk_match_v1_and_v2() {
    use crate::index::{Candidate, Library};
    let lib = Library::from_candidates(
        vec![Candidate {
            candidate_id: 0,
            base_peptide_id: 0,
            peptidoform: "PEPTIDEK".to_string(),
            charge: 2,
            precursor_mz: 500.0,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P1".to_string(),
            frag_start: 0,
            n_frag: 3,
        }],
        vec![300.0, 400.0, 500.0],
        vec![1.0, 0.5, 0.25],
        vec![0, 1, 2],
        vec!["y1".to_string(), "y2".to_string(), "b3".to_string()],
    );
    assert_eq!(FragName::Lib(0).as_str(&lib), "y1");
    assert_eq!(FragName::Lib(2).as_str(&lib), "b3");
    assert_eq!(FragName::Ms1Mono.as_str(&lib), "ms1_mono");
    assert_eq!(FragName::Ms1Iso1.as_str(&lib), "ms1_iso1");
    assert_eq!(FragName::Ms1Iso2.as_str(&lib), "ms1_iso2");

    let grid_axis = vec![10.0f32, 11.0, 12.0, 13.0, 14.0];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for rg in [1usize, 3] {
        for with_im in [false, true] {
            for is_v2 in [false, true] {
                let mut ch = ChromChunk::with_capacity(6, is_v2, with_im, false);
                let mut enc = crate::chromatograms::Encoder::new(rg);
                let mut ref_enc = crate::chromatograms::Encoder::new(rg);
                let rows = vec![
                    // Unobserved fragment
                    (
                        0u32,
                        ChromRow {
                            name: FragName::Lib(0),
                            frag_mz: 300.0,
                            frag_obs_mz: 300.0,
                            predicted_intensity: 1.0,
                            trace: ChromTrace::Empty {
                                uses_shared_axis: false,
                                trace_len: 0,
                            },
                        },
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    ),
                    // Skeleton / all +0.0 grid row
                    (
                        0u32,
                        ChromRow {
                            name: FragName::Lib(1),
                            frag_mz: 400.0,
                            frag_obs_mz: 400.0,
                            predicted_intensity: 0.5,
                            trace: ChromTrace::Empty {
                                uses_shared_axis: true,
                                trace_len: 5,
                            },
                        },
                        grid_axis.clone(),
                        vec![0.0; 5],
                        if with_im { vec![0.0; 5] } else { Vec::new() },
                    ),
                    // Trimmed grid row with -0.0 and NaN edge semantics
                    (
                        0u32,
                        ChromRow {
                            name: FragName::Ms1Mono,
                            frag_mz: 500.0,
                            frag_obs_mz: 500.0,
                            predicted_intensity: 0.0,
                            trace: if is_v2 {
                                ChromTrace::Grid {
                                    intensity: vec![-0.0, 2.0, f32::NAN],
                                    im: if with_im {
                                        vec![0.0, 0.9, 0.0]
                                    } else {
                                        Vec::new()
                                    },
                                    trace_offset: 1,
                                    trace_len: 5,
                                }
                            } else {
                                ChromTrace::Grid {
                                    intensity: vec![0.0, -0.0, 2.0, f32::NAN, 0.0],
                                    im: if with_im {
                                        vec![0.0, 0.0, 0.9, 0.0, 0.0]
                                    } else {
                                        Vec::new()
                                    },
                                    trace_offset: 0,
                                    trace_len: 5,
                                }
                            },
                        },
                        grid_axis.clone(),
                        vec![0.0, -0.0, 2.0, f32::NAN, 0.0],
                        if with_im {
                            vec![0.0, 0.0, 0.9, 0.0, 0.0]
                        } else {
                            Vec::new()
                        },
                    ),
                    // Sparse row
                    (
                        1u32,
                        ChromRow {
                            name: FragName::Lib(2),
                            frag_mz: 500.0,
                            frag_obs_mz: 500.1,
                            predicted_intensity: 0.25,
                            trace: if is_v2 {
                                ChromTrace::Sparse(Box::new(SparseTrace {
                                    own_rt: vec![20.0, 22.0, 24.0],
                                    intensity: vec![4.0],
                                    im: if with_im { vec![0.8] } else { Vec::new() },
                                    trace_offset: 1,
                                    trace_len: 3,
                                }))
                            } else {
                                ChromTrace::Sparse(Box::new(SparseTrace {
                                    own_rt: vec![20.0, 22.0, 24.0],
                                    intensity: vec![0.0, 4.0, 0.0],
                                    im: if with_im {
                                        vec![0.0, 0.8, 0.0]
                                    } else {
                                        Vec::new()
                                    },
                                    trace_offset: 0,
                                    trace_len: 3,
                                }))
                            },
                        },
                        vec![20.0, 22.0, 24.0],
                        vec![0.0, 4.0, 0.0],
                        if with_im {
                            vec![0.0, 0.8, 0.0]
                        } else {
                            Vec::new()
                        },
                    ),
                    // Sparse skeleton row (zero-alloc on V2)
                    (
                        1u32,
                        ChromRow {
                            name: FragName::Ms1Iso1,
                            frag_mz: 500.5,
                            frag_obs_mz: 500.5,
                            predicted_intensity: 0.0,
                            trace: if is_v2 {
                                ChromTrace::Sparse(Box::new(SparseTrace {
                                    own_rt: vec![21.0, 23.0],
                                    intensity: Vec::new(),
                                    im: Vec::new(),
                                    trace_offset: 0,
                                    trace_len: 2,
                                }))
                            } else {
                                ChromTrace::Sparse(Box::new(SparseTrace {
                                    own_rt: vec![21.0, 23.0],
                                    intensity: vec![0.0, 0.0],
                                    im: if with_im { vec![0.0, 0.0] } else { Vec::new() },
                                    trace_offset: 0,
                                    trace_len: 2,
                                }))
                            },
                        },
                        vec![21.0, 23.0],
                        vec![0.0, 0.0],
                        if with_im { vec![0.0, 0.0] } else { Vec::new() },
                    ),
                    // V2 q1t pretrimmed axis check (same cid as row 4, different axis)
                    (
                        1u32,
                        ChromRow {
                            name: FragName::Ms1Iso2,
                            frag_mz: 501.0,
                            frag_obs_mz: 501.0,
                            predicted_intensity: 0.0,
                            trace: if is_v2 {
                                ChromTrace::Grid {
                                    intensity: vec![7.0, 8.0],
                                    im: if with_im { vec![0.0, 0.0] } else { Vec::new() },
                                    trace_offset: 1,
                                    trace_len: 5,
                                }
                            } else {
                                ChromTrace::Grid {
                                    intensity: vec![0.0, 7.0, 8.0, 0.0, 0.0],
                                    im: if with_im { vec![0.0; 5] } else { Vec::new() },
                                    trace_offset: 0,
                                    trace_len: 5,
                                }
                            },
                        },
                        grid_axis.clone(),
                        vec![0.0, 7.0, 8.0, 0.0, 0.0],
                        if with_im { vec![0.0; 5] } else { Vec::new() },
                    ),
                ];
                let mut want_rt = Vec::new();
                let mut want_int = Vec::new();
                let mut want_im = Vec::new();
                let mut want_off = Vec::new();
                let mut want_len = Vec::new();
                for (cid, row, full_rt, full_int, full_im) in rows {
                    push_chrom_row(
                        &mut ch.rows,
                        &mut enc,
                        cid,
                        &grid_axis,
                        row,
                        &lib,
                        is_v2,
                        with_im,
                    )
                    .unwrap();
                    if is_v2 {
                        let e = ref_enc
                            .encode_im(cid, full_rt, full_int, with_im.then_some(full_im))
                            .unwrap();
                        want_rt.push(e.rt);
                        want_int.push(e.intensity);
                        want_off.push(e.trace_offset);
                        want_len.push(e.trace_len);
                        if with_im {
                            want_im.push(e.im);
                        }
                    } else {
                        want_rt.push(full_rt);
                        want_int.push(full_int);
                        if with_im {
                            want_im.push(full_im);
                        }
                    }
                }
                assert_eq!(ch.rows.cid, vec![0, 0, 0, 1, 1, 1]);
                assert_eq!(
                    ch.rows.name,
                    vec!["y1", "y2", "ms1_mono", "b3", "ms1_iso1", "ms1_iso2"]
                );
                assert_eq!(ch.rows.rt.len(), want_rt.len());
                for i in 0..want_rt.len() {
                    assert_eq!(
                        bits(&ch.rows.rt[i]),
                        bits(&want_rt[i]),
                        "rg={rg} im={with_im} v2={is_v2} row={i} rt"
                    );
                    assert_eq!(
                        bits(&ch.rows.intensity[i]),
                        bits(&want_int[i]),
                        "rg={rg} im={with_im} v2={is_v2} row={i} int"
                    );
                    if with_im {
                        assert_eq!(
                            bits(&ch.rows.im[i]),
                            bits(&want_im[i]),
                            "rg={rg} im={with_im} v2={is_v2} row={i} im"
                        );
                    }
                }
                if is_v2 {
                    assert_eq!(ch.rows.trace_offset, want_off);
                    assert_eq!(ch.rows.trace_len, want_len);
                } else {
                    assert!(ch.rows.trace_offset.is_empty());
                    assert!(ch.rows.trace_len.is_empty());
                }
                // `ChromChunk::with_capacity` also preserves exact capacities for q1_class chunks.
                let chq = ChromChunk::with_capacity(4, is_v2, false, true);
                assert!(chq.rows.q1_class.capacity() >= 4);
                assert!(chq.rows.im.is_empty());
            }
        }
    }
}

fn q1_row_for(i: usize) -> q1frag::Q1fRow {
    let f = i as f64;
    q1frag::Q1fRow {
        summary: q1frag::Summary {
            n_present: (i % 5) as f64,
            n_belong: (i % 4) as f64,
            n_interfered: (i % 3) as f64,
            belong_share: f * 0.01,
            interfered_share: f * 0.02,
            offset_median: -f * 0.001,
            offset_mad: f * 0.002,
            corr2d: 0.5 + (i % 7) as f64 * 0.05,
            fit_resid: 0.1 + (i % 5) as f64 * 0.01,
            centre: 500.0 + f * 0.1,
            width: 1.5,
        },
        class: vec![0.0, 1.0, (i % 3) as f32],
        offset: vec![0.1, f32::NAN, i as f32 * 0.01],
        resid: vec![0.2, 0.3, -0.1],
        corr2d: vec![0.9, 0.5, (i % 10) as f32 * 0.1],
        moved_s: (i % 6) as f64 * 0.25,
        apex_shift_cycles: (i % 3) as f64 - 1.0,
        q1p: (0..8).map(|k| f + k as f64 * 0.1).collect(),
        q1m: (0..12).map(|k| f * 0.5 + k as f64).collect(),
        q1d: [f, f + 1.0, f + 2.0, f + 3.0, f + 4.0],
    }
}

#[test]
fn ei17_psm_batch_writer_q1_full_schema_and_rg_cap() {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let cfg = ExtractConfig {
        emit_contested_features: true,
        emit_gate_diagnostics: true,
        emit_rt_window: true,
        emit_ms1_mass_error: true,
        emit_demix_features: true,
        q1_fragments: mumdia_core::config::ZtSwitch::On,
        q1_repick: true,
        q1_precursor: true,
        q1_multiscale: true,
        q1_dec_features: true,
        ..ExtractConfig::default()
    };
    let make_row = |i: usize| {
        let mut r = row(i);
        r.q1f = Some(q1_row_for(i));
        r
    };
    let c = WRITE_TABLE_CHUNK_ROWS;
    for has_im in [false, true] {
        for &offset in &[0u32, 7u32] {
            for &n in &[0usize, 1, c, PSM_ROW_GROUP_ROWS + 5] {
                let lib = test_lib(n);
                let sp = scratch(&format!("ei17_s_{has_im}_{offset}_{n}.parquet"));
                let up = scratch(&format!("ei17_u_{has_im}_{offset}_{n}.parquet"));
                let mut s = PsmStream::new(&sp, true, offset, has_im, true);
                let mut u = PsmStream::new(&up, false, offset, has_im, true);
                for i in 0..n {
                    s.push(make_row(i), &lib, &cfg).unwrap();
                    u.push(make_row(i), &lib, &cfg).unwrap();
                }
                let (sw, _) = s.finish(&lib, &cfg).unwrap();
                let (uw, _) = u.finish(&lib, &cfg).unwrap();
                assert_eq!(sw.rows, n as u64);
                assert_eq!(uw.rows, n as u64);
                assert_eq!(sw.content_hash, uw.content_hash);
                assert_eq!(
                    std::fs::read(&sp).unwrap(),
                    std::fs::read(&up).unwrap(),
                    "has_im={has_im} offset={offset} n={n}: streamed != unstreamed"
                );
                let tf = TableFile::open(&sp).unwrap();
                assert_eq!(tf.nrows, n);
                let want_rgs = if n == 0 {
                    0
                } else {
                    n.div_ceil(PSM_ROW_GROUP_ROWS)
                };
                assert_eq!(tf.row_group_rows().len(), want_rgs);
                if n > 0 {
                    let cids = tf.u32("candidate_id").unwrap();
                    assert_eq!(cids[0], offset);
                    assert_eq!(cids[n - 1], (n - 1) as u32 + offset);
                    assert_eq!(
                        tf.list_f32("q1f_frag_class").unwrap()[n - 1],
                        q1_row_for(n - 1).class
                    );
                    let offs = tf.list_f32("q1f_frag_offset").unwrap()[n - 1].clone();
                    assert!(offs[1].is_nan());
                    assert_eq!(offs[0].to_bits(), 0.1f32.to_bits());
                    assert_eq!(
                        tf.f64("q1p_n_iso").unwrap()[n - 1].to_bits(),
                        q1_row_for(n - 1).q1p[0].to_bits()
                    );
                    assert_eq!(
                        tf.f64("q1m11_corr_prec").unwrap()[n - 1].to_bits(),
                        q1_row_for(n - 1).q1m[11].to_bits()
                    );
                    assert_eq!(
                        tf.f64("q1d_apex_share").unwrap()[n - 1].to_bits(),
                        q1_row_for(n - 1).q1d[4].to_bits()
                    );
                }
                if has_im && offset == 7 && n == 1 {
                    // Compare Arrow schema field-for-field against TableWriter/Col output.
                    let rp = scratch("ei17_ref_schema.parquet");
                    let mut ref_cols = vec![
                        Col::U32("candidate_id".into(), vec![7]),
                        Col::I32("peak_rank".into(), vec![0]),
                        Col::F64("apex_rt".into(), vec![100.0]),
                        Col::OptF64("apex_im".into(), vec![Some(0.8)]),
                        Col::OptF64("apex_im_mad".into(), vec![None]),
                        Col::OptF64("ms1_apex_im".into(), vec![None]),
                        Col::OptF64("im_pred_cal".into(), vec![None]),
                        Col::F32("apex_intensity".into(), vec![1.0]),
                        Col::I32("n_matched_fragments".into(), vec![0]),
                        Col::I32("n_predicted_fragments".into(), vec![6]),
                        Col::I32("coelution_run".into(), vec![0]),
                        Col::F64("rt_pred_cal".into(), vec![0.0]),
                        Col::F64("precursor_mz".into(), vec![400.0]),
                        Col::I32("charge".into(), vec![2]),
                        Col::Str("label".into(), vec!["target".into()]),
                        Col::U32("base_peptide_id".into(), vec![0]),
                        Col::Str("peptidoform".into(), vec!["PEPT0IDEK".into()]),
                        Col::Str("protein".into(), vec!["P0".into()]),
                        Col::F32("predicted_irt".into(), vec![0.0]),
                        Col::F64("contested_frac".into(), vec![0.0]),
                        Col::OptF64("ms1_isom1".into(), vec![Some(0.0)]),
                        Col::OptF64("ms1_mono".into(), vec![None]),
                        Col::OptF64("ms1_iso1".into(), vec![None]),
                        Col::OptF64("ms1_iso2".into(), vec![None]),
                        Col::F64("contested_count_frac".into(), vec![0.0]),
                        Col::F64("apportioned_frac".into(), vec![0.0]),
                        Col::F32("gate_apex".into(), vec![0.0]),
                        Col::F32("gate_peak_spectral".into(), vec![0.5]),
                        Col::F32("gate_coelution".into(), vec![-0.25]),
                        Col::F32("gate_spectral_entropy".into(), vec![0.0]),
                        Col::F32("gate_window_mean".into(), vec![0.0]),
                        Col::F64("rt_lo".into(), vec![0.0]),
                        Col::F64("rt_hi".into(), vec![0.0]),
                        Col::OptF64("ms1_mono_ppm".into(), vec![None]),
                        Col::F32("deconv_explained_frac".into(), vec![0.0]),
                        Col::F32("deconv_active".into(), vec![1.0]),
                        Col::F32("deconv_share".into(), vec![0.5]),
                        Col::F32("deconv_max_collinearity".into(), vec![0.125]),
                        Col::F32("shadow_kept_frac".into(), vec![0.0]),
                    ];
                    for name in [
                        "q1f_n_present",
                        "q1f_n_belong",
                        "q1f_n_interfered",
                        "q1f_belong_share",
                        "q1f_interfered_share",
                        "q1f_offset_median",
                        "q1f_offset_mad",
                        "q1f_corr2d",
                        "q1f_fit_resid",
                        "q1f_centre",
                        "q1f_width",
                        "q1f_apex_shift_cycles",
                        "q1f_apex_moved_s",
                    ] {
                        ref_cols.push(Col::F64(name.into(), vec![0.0]));
                    }
                    for name in [
                        "q1f_frag_class",
                        "q1f_frag_offset",
                        "q1f_frag_resid",
                        "q1f_frag_corr2d",
                    ] {
                        ref_cols.push(Col::ListF32(name.into(), vec![vec![0.0]]));
                    }
                    for &name in crate::stages::q1score::Q1P_COLUMNS {
                        ref_cols.push(Col::F64(name.into(), vec![0.0]));
                    }
                    for name in crate::stages::q1score::q1m_columns(true) {
                        ref_cols.push(Col::F64(name.into(), vec![0.0]));
                    }
                    for &name in crate::stages::q1dec::Q1D_COLUMNS {
                        ref_cols.push(Col::F64(name.into(), vec![0.0]));
                    }
                    write_table(&rp, ref_cols).unwrap();
                    let s_new =
                        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&sp).unwrap())
                            .unwrap()
                            .schema()
                            .clone();
                    let s_ref =
                        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&rp).unwrap())
                            .unwrap()
                            .schema()
                            .clone();
                    assert_eq!(s_new.fields(), s_ref.fields());
                }
            }
        }
    }
    // Verify hash_outputs == false writes valid file with empty content_hash.
    let nohash = scratch("ei17_nohash.parquet");
    let lib1 = test_lib(2);
    let mut s = PsmStream::new(&nohash, true, 0, false, false);
    s.push(row(0), &lib1, &ExtractConfig::default()).unwrap();
    let (w, _) = s.finish(&lib1, &ExtractConfig::default()).unwrap();
    assert_eq!(w.rows, 1);
    assert!(w.content_hash.is_empty());
    assert_eq!(TableFile::open(&nohash).unwrap().nrows, 1);
}

#[test]
fn ei26_cached_enumerate_peaks_matches_independent_calls() {
    let profiles: &[&[usize]] = &[
        &[],
        &[0, 0, 0, 0],
        &[0, 2, 5, 2, 0, 3, 6, 3, 0, 4, 4, 0, 1, 3, 1, 0],
        &[5, 2, 5, 2, 5, 2, 5, 2, 5],
        &[1, 3, 3, 1, 0, 2, 6, 2, 0, 4, 5, 4, 0],
    ];
    let mut cache = crate::peaks::PeakCache::default();
    let mut scratch = crate::peaks::PeakScratch::default();
    let mut count_prof = Vec::new();
    let mut max_cap = 0usize;
    for (pi, counts) in profiles.iter().enumerate() {
        let prof_f32: Vec<f32> = counts.iter().map(|&n| n as f32).collect();
        for &k_max in &[0usize, 2, 5, 7] {
            cache.clear();
            assert!(cache.k().is_none());
            assert_eq!(cache.capacity(), max_cap, "clear() must retain capacity");
            let mut ready = false;
            for &k_need in &[1usize, 2, 3, 5, 7] {
                let got = ensure_count_peaks(
                    &mut cache,
                    &mut scratch,
                    &mut count_prof,
                    &mut ready,
                    counts,
                    k_need,
                    k_max,
                );
                let want = crate::peaks::enumerate_peaks(&prof_f32, k_need, 1.0 / 3.0, 0.1);
                assert_eq!(
                    got.len(),
                    want.len(),
                    "profile={pi} k_max={k_max} k_need={k_need}"
                );
                for (a, b) in got.iter().zip(&want) {
                    assert_eq!(a.apex_idx, b.apex_idx);
                    assert_eq!(a.start_idx, b.start_idx);
                    assert_eq!(a.end_idx, b.end_idx);
                    assert_eq!(a.apex_intensity.to_bits(), b.apex_intensity.to_bits());
                    assert_eq!(a.area.to_bits(), b.area.to_bits());
                    assert_eq!(a.rank, b.rank);
                }
                max_cap = max_cap.max(cache.capacity());
            }
        }
    }
    assert!(max_cap > 0);
}

/// A library past the resident limit writes the table a resident one writes: the whole
/// library, a band by row span and a band by its own file, streamed over several chunks and
/// not, with empty proteins and with an id repeated for its promoted peaks.
#[test]
fn library_columns_read_again_write_the_resident_library_s_table() {
    use crate::index::{drop_writer_cols, Library};
    use mumdia_io::table::TableWriter;

    let n = 150_000usize;
    let write = |path: &str, rows: std::ops::Range<usize>, bad: Option<usize>| {
        let mut w = TableWriter::new(path).with_row_group_rows(40_000);
        let s = |f: &dyn Fn(usize) -> String| rows.clone().map(f).collect::<Vec<_>>();
        w.write_cols(vec![
            Col::U32("candidate_id".into(), (0..rows.len() as u32).collect()),
            Col::U32("peptidoform_id".into(), (0..rows.len() as u32).collect()),
            Col::U32(
                "base_peptide_id".into(),
                rows.clone().map(|i| i as u32 / 2).collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                s(&|i| match bad {
                    Some(b) if b == i => " ".into(),
                    _ => format!("PEP{i}TIDEK"),
                }),
            ),
            Col::I32(
                "charge".into(),
                rows.clone().map(|i| 2 + i as i32 % 2).collect(),
            ),
            Col::F64(
                "precursor_mz".into(),
                rows.clone().map(|i| 400.0 + i as f64 * 1e-3).collect(),
            ),
            Col::F32(
                "predicted_irt".into(),
                rows.clone().map(|i| i as f32 * 0.1).collect(),
            ),
            Col::Str(
                "label".into(),
                s(&|i| if i % 2 == 0 { "target" } else { "decoy" }.into()),
            ),
            Col::Str(
                "protein".into(),
                s(&|i| match i % 35 {
                    0 | 5 => String::new(),
                    7 => "  ".into(),
                    _ => format!("P{}", i % 1000),
                }),
            ),
        ])
        .unwrap();
        w.close().unwrap();
    };
    let (first, len) = (50_001usize, 70_000usize);
    let (prec, band, bad, frag) = (
        scratch("reread_prec.parquet"),
        scratch("reread_band.parquet"),
        scratch("reread_bad.parquet"),
        scratch("reread_frag.parquet"),
    );
    write(&prec, 0..n, None);
    write(&band, first..first + len, None);
    write(&bad, 0..n, Some(77_777));
    write_table(
        &frag,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::F64("mz".into(), vec![200.0; n]),
            Col::F32("predicted_intensity".into(), vec![1.0; n]),
            Col::Str("name".into(), vec!["y1".into(); n]),
        ],
    )
    .unwrap();

    let cfg = ExtractConfig::default();
    for (arm, prec, offset, span, len) in [
        ("whole", &prec, None, None, n),
        ("span", &prec, None, Some((first, len)), len),
        ("band", &band, Some(first as u32), None, len),
    ] {
        let load = || Library::load_for_extract(prec, &frag, offset, span, 1, false).unwrap();
        let (kept, dropped) = (load(), drop_writer_cols(load));
        assert!(kept.writer_cursor().unwrap().is_none(), "{arm}");
        assert!(
            dropped.resident_bytes() + 12 * len < kept.resident_bytes(),
            "{arm}: the reported size counts columns that are not held"
        );
        let cids: Vec<u32> = (0..len as u32)
            .filter(|c| c % 3 != 1 || *c == len as u32 - 1)
            .flat_map(|c| std::iter::repeat_n(c, 1 + usize::from(c % 9 == 0)))
            .collect();
        for streamed in [true, false] {
            let write_psms = |lib: &Library, tag: &str| {
                let out = scratch(&format!("reread_{arm}_{streamed}_{tag}.parquet"));
                let mut s = PsmStream::new(&out, streamed, lib.global_offset, false, true);
                for (i, &cid) in cids.iter().enumerate() {
                    s.push(CandOut { cid, ..row(i) }, lib, &cfg).unwrap();
                }
                s.finish(lib, &cfg).unwrap();
                out
            };
            let (a, b) = (write_psms(&kept, "kept"), write_psms(&dropped, "dropped"));
            assert!(
                std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap(),
                "{arm} streamed={streamed}"
            );
            let proteins = TableFile::open(&b).unwrap().str("protein").unwrap();
            let empty = cids
                .iter()
                .filter(|&&c| {
                    matches!(
                        (c as usize + if len == n { 0 } else { first }) % 35,
                        0 | 5 | 7
                    )
                })
                .count();
            assert_eq!(
                proteins.iter().filter(|p| *p == "UNASSIGNED").count(),
                empty,
                "{arm}"
            );
        }
        let mut cursor = dropped.writer_cursor().unwrap().unwrap();
        cursor.cand(&dropped, len as u32 - 1).unwrap();
        let back = cursor.cand(&dropped, 3).unwrap_err().to_string();
        assert!(back.contains("ascending"), "{back}");
        assert!(cursor.cand(&dropped, len as u32 + 1).is_err(), "{arm}");
    }

    let refused = || {
        Library::load_for_extract(&bad, &frag, None, None, 1, false)
            .err()
            .unwrap()
            .to_string()
    };
    assert_eq!(refused(), drop_writer_cols(refused));
    assert!(refused().contains("row 77777"), "{}", refused());
}
