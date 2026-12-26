use super::*;
use mumdia_io::table::{write_table, Col};

/// `run_windows` v2 (`rt_im_train.run_windows_f32`) reads back as v1 widened: the same
/// rows, each bound within float32 rounding of the f64 it was written from.
#[test]
fn a_float32_run_windows_table_reads_like_the_float64_one() {
    let dir = std::env::temp_dir().join(format!("mumdia_rw_f32_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (cal, lo, hi) = (
        vec![123.456789_f64, 2400.5, f64::NAN],
        vec![100.25_f64, 2380.125, f64::NEG_INFINITY],
        vec![146.75_f64, 2420.0625, f64::INFINITY],
    );
    let im = vec![Some(0.912345_f64), None, Some(1.25)];
    let write = |path: &str, f32: bool| {
        let cols = if f32 {
            let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
            let o = |v: &[Option<f64>]| v.iter().map(|x| x.map(|y| y as f32)).collect();
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 2]),
                Col::F32("rt_pred_cal".into(), f(&cal)),
                Col::F32("rt_lo".into(), f(&lo)),
                Col::F32("rt_hi".into(), f(&hi)),
                Col::OptF32("im_pred_cal".into(), o(&im)),
                Col::OptF32("im_lo".into(), o(&im)),
                Col::OptF32("im_hi".into(), o(&im)),
            ]
        } else {
            vec![
                Col::U32("candidate_id".into(), vec![0, 1, 2]),
                Col::F64("rt_pred_cal".into(), cal.clone()),
                Col::F64("rt_lo".into(), lo.clone()),
                Col::F64("rt_hi".into(), hi.clone()),
                Col::OptF64("im_pred_cal".into(), im.clone()),
                Col::OptF64("im_lo".into(), im.clone()),
                Col::OptF64("im_hi".into(), im.clone()),
            ]
        };
        write_table(path, cols).unwrap();
    };
    let (p64, p32) = (
        dir.join("w64.parquet").to_string_lossy().into_owned(),
        dir.join("w32.parquet").to_string_lossy().into_owned(),
    );
    write(&p64, false);
    write(&p32, true);
    let (a, b) = (
        read_run_windows(&p64, 3).unwrap(),
        read_run_windows(&p32, 3).unwrap(),
    );
    for i in 0..3 {
        let (a_lo, a_hi) = a.rt_bounds(i);
        let (b_lo, b_hi) = b.rt_bounds(i);
        for (x, y) in [(a_lo, b_lo), (a_hi, b_hi), (a.rt_cal[i], b.rt_cal[i])] {
            assert!(
                (x.is_nan() && y.is_nan()) || x == y || ((x - y) / x).abs() < 1e-7,
                "{x} {y}"
            );
        }
        assert_eq!(a.im_bounds(i), b.im_bounds(i));
    }
    assert_eq!(a.im_cal(1), None);
    assert_eq!(b.im_cal(1), None);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn ei18_streaming_read_run_windows_matches_rt_and_im_edge_cases() {
    let dir = std::env::temp_dir().join(format!("mumdia_ei18_rw_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |name: &str| dir.join(name).to_string_lossy().into_owned();

    // 1. Multi-batch 3D file (> WRITE_TABLE_CHUNK_ROWS rows) without IM columns.
    let n = WRITE_TABLE_CHUNK_ROWS + 17;
    let cids: Vec<u32> = (0..n as u32).collect();
    let cal: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
    let lo: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 5.0).collect();
    let hi: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 5.0).collect();
    let p3d = p("mb_3d.parquet");
    write_table(
        &p3d,
        vec![
            Col::U32("candidate_id".into(), cids.clone()),
            Col::F64("rt_pred_cal".into(), cal.clone()),
            Col::F64("rt_lo".into(), lo.clone()),
            Col::F64("rt_hi".into(), hi.clone()),
        ],
    )
    .unwrap();
    let w3d = read_run_windows(&p3d, n).unwrap();
    assert!(!w3d.has_im());
    assert!(w3d.im_cal.is_none());
    assert_eq!(w3d.rt_bounds(0), (lo[0], hi[0]));
    assert_eq!(w3d.rt_bounds(n - 1), (lo[n - 1], hi[n - 1]));

    // 2. All-null IM columns stay 3D (!has_im(), im_cal.is_none()).
    let p_null_im = p("all_null_im.parquet");
    write_table(
        &p_null_im,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("rt_pred_cal".into(), vec![10.0, 20.0]),
            Col::F64("rt_lo".into(), vec![5.0, 15.0]),
            Col::F64("rt_hi".into(), vec![15.0, 25.0]),
            Col::OptF64("im_lo".into(), vec![None, None]),
            Col::OptF64("im_hi".into(), vec![None, None]),
            Col::OptF64("im_pred_cal".into(), vec![None, None]),
        ],
    )
    .unwrap();
    let w_null = read_run_windows(&p_null_im, 2).unwrap();
    assert!(!w_null.has_im());
    assert!(w_null.im_cal.is_none());

    // 3. Multi-batch 4D f64 and f32, repeated cid clears im_pred_cal to None,
    //    out-of-range cid with non-null IM still triggers has_im().
    let p_oor = p("oor_im.parquet");
    write_table(
        &p_oor,
        vec![
            Col::U32("candidate_id".into(), vec![99]),
            Col::F64("rt_pred_cal".into(), vec![1.0]),
            Col::F64("rt_lo".into(), vec![0.0]),
            Col::F64("rt_hi".into(), vec![2.0]),
            Col::OptF64("im_lo".into(), vec![Some(0.8)]),
            Col::OptF64("im_hi".into(), vec![Some(1.1)]),
            Col::OptF64("im_pred_cal".into(), vec![None]),
        ],
    )
    .unwrap();
    let w_oor = read_run_windows(&p_oor, 3).unwrap();
    assert!(w_oor.has_im());
    assert!(w_oor.im_cal.is_some());
    assert_eq!(w_oor.im_bounds(0), Some((f32::NEG_INFINITY, f32::INFINITY)));

    let p_clear = p("clear_im_pred.parquet");
    write_table(
        &p_clear,
        vec![
            Col::U32("candidate_id".into(), vec![1, 1]),
            Col::F64("rt_pred_cal".into(), vec![10.0, 12.0]),
            Col::F64("rt_lo".into(), vec![5.0, 6.0]),
            Col::F64("rt_hi".into(), vec![15.0, 16.0]),
            Col::OptF64("im_lo".into(), vec![Some(0.7), Some(0.8)]),
            Col::OptF64("im_hi".into(), vec![Some(1.2), Some(1.3)]),
            Col::OptF64("im_pred_cal".into(), vec![Some(0.95), None]),
        ],
    )
    .unwrap();
    let w_clear = read_run_windows(&p_clear, 2).unwrap();
    assert!(w_clear.has_im());
    assert_eq!(w_clear.im_cal(1), None);
    assert_eq!(w_clear.im_bounds(1), Some((0.8, 1.3)));

    let mut cids_4d = cids.clone();
    cids_4d[n - 1] = 0;
    let mut im_lo_4d = vec![Some(0.7f32); n];
    let mut im_hi_4d = vec![Some(1.2f32); n];
    let mut im_cal_4d = vec![Some(0.9f32); n];
    im_lo_4d[n - 1] = Some(0.8);
    im_hi_4d[n - 1] = Some(1.1);
    im_cal_4d[n - 1] = None;
    let p_4d_f32 = p("mb_4d_f32.parquet");
    write_table(
        &p_4d_f32,
        vec![
            Col::U32("candidate_id".into(), cids_4d.clone()),
            Col::F32(
                "rt_pred_cal".into(),
                cal.iter().map(|&v| v as f32).collect(),
            ),
            Col::F32("rt_lo".into(), lo.iter().map(|&v| v as f32).collect()),
            Col::F32("rt_hi".into(), hi.iter().map(|&v| v as f32).collect()),
            Col::OptF32("im_lo".into(), im_lo_4d),
            Col::OptF32("im_hi".into(), im_hi_4d),
            Col::OptF32("im_pred_cal".into(), im_cal_4d),
        ],
    )
    .unwrap();
    let w_4d_f32 = read_run_windows(&p_4d_f32, n).unwrap();
    assert!(w_4d_f32.has_im());
    assert_eq!(w_4d_f32.im_bounds(0), Some((0.8, 1.1)));
    assert_eq!(w_4d_f32.im_cal(0), None);
    assert_eq!(w_4d_f32.im_bounds(10), Some((0.7, 1.2)));

    // 4. NaN RT and NaN IM errors in batch 2 report the exact global row index (> 65_536).
    let mut lo_nan = lo.clone();
    lo_nan[n - 2] = f64::NAN;
    let p_nan_rt = p("nan_rt.parquet");
    write_table(
        &p_nan_rt,
        vec![
            Col::U32("candidate_id".into(), cids.clone()),
            Col::F64("rt_pred_cal".into(), cal.clone()),
            Col::F64("rt_lo".into(), lo_nan),
            Col::F64("rt_hi".into(), hi.clone()),
        ],
    )
    .unwrap();
    let err_rt = read_run_windows(&p_nan_rt, n).unwrap_err().to_string();
    assert!(
        err_rt.contains(&format!("row {}", n - 2)) && err_rt.contains("NaN RT bound"),
        "{err_rt}"
    );

    let mut im_hi_nan = vec![Some(1.2f64); n];
    im_hi_nan[n - 1] = Some(f64::NAN);
    let p_nan_im = p("nan_im.parquet");
    write_table(
        &p_nan_im,
        vec![
            Col::U32("candidate_id".into(), cids),
            Col::F64("rt_pred_cal".into(), cal),
            Col::F64("rt_lo".into(), lo),
            Col::F64("rt_hi".into(), hi),
            Col::OptF64("im_lo".into(), vec![Some(0.7); n]),
            Col::OptF64("im_hi".into(), im_hi_nan),
            Col::OptF64("im_pred_cal".into(), vec![Some(0.9); n]),
        ],
    )
    .unwrap();
    let err_im = read_run_windows(&p_nan_im, n).unwrap_err().to_string();
    assert!(
        err_im.contains(&format!("row {}", n - 1)) && err_im.contains("NaN 1/K0 bound"),
        "{err_im}"
    );

    // 5. NULL candidate_id is rejected cleanly.
    let p_null_cid = p("null_cid.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, true),
        Field::new("rt_pred_cal", DataType::Float64, false),
        Field::new("rt_lo", DataType::Float64, false),
        Field::new("rt_hi", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![Some(0u32), None])),
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
            Arc::new(Float64Array::from(vec![0.0, 1.0])),
            Arc::new(Float64Array::from(vec![2.0, 3.0])),
        ],
    )
    .unwrap();
    let mut bw = BatchWriter::new(&p_null_cid, schema).unwrap();
    bw.write(&batch).unwrap();
    bw.close().unwrap();
    let err_cid = read_run_windows(&p_null_cid, 2).unwrap_err().to_string();
    assert!(err_cid.contains("NULL candidate_id"), "{err_cid}");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn ei18_guard_classify_matches_admits_and_pads_exhaustively() {
    let rt_pairs: &[(f64, f64)] = &[
        (10.0, 20.0),
        (f64::NEG_INFINITY, 20.0),
        (10.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
    ];
    let im_pairs: &[(f32, f32)] = &[
        (0.8, 1.2),
        (f32::NEG_INFINITY, 1.2),
        (0.8, f32::INFINITY),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    let rts = [
        -100.0,
        5.0,
        9.0,
        10.0,
        15.0,
        20.0,
        21.0,
        100.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ];
    let pims = [
        None,
        Some(0.5f32),
        Some(0.8),
        Some(1.0),
        Some(1.2),
        Some(1.5),
        Some(f32::NEG_INFINITY),
        Some(f32::INFINITY),
        Some(f32::NAN),
    ];
    let d3 = RtWindows::from_d3(
        vec![f64::NAN; rt_pairs.len()],
        rt_pairs.iter().map(|&(l, h)| [l, h]).collect(),
    );
    let mut d4_bounds = Vec::new();
    for &(rlo, rhi) in rt_pairs {
        for &(ilo, ihi) in im_pairs {
            d4_bounds.push(Bounds4D {
                rt_lo: rlo,
                rt_hi: rhi,
                im_lo: ilo,
                im_hi: ihi,
            });
        }
    }
    let d4 = RtWindows::from_d4(vec![f64::NAN; d4_bounds.len()], d4_bounds, None);
    let mut mask = CandMask::new(d4.len());
    for c in (0..d4.len()).step_by(2) {
        mask.insert(c as u32);
    }

    for win in [&d3, &d4] {
        for pad in [0.0, 1.5] {
            let guard = Guard {
                win,
                im_gate: win.has_im(),
                pad,
            };
            for c in 0..win.len() {
                for &rt in &rts {
                    for &pim in &pims {
                        let inside = guard.admits(c, rt, pim);
                        let padded = guard.pads(c, rt, pim);
                        let want = if inside {
                            WindowHit::Inside
                        } else if padded {
                            WindowHit::Pad
                        } else {
                            WindowHit::Reject
                        };
                        assert_eq!(
                            guard.classify(c, rt, pim),
                            want,
                            "has_im={} pad={pad} c={c} rt={rt} pim={pim:?}",
                            win.has_im()
                        );
                        assert_eq!(
                            guard.claims(Some(&mask), c as u32, rt, pim),
                            mask.contains(c as u32) && inside
                        );
                        assert_eq!(guard.claims(None, c as u32, rt, pim), inside);
                    }
                }
            }
        }
    }
}
