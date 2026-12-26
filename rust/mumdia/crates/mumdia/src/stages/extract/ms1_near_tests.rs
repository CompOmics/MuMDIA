use super::ms1_near;
use crate::spectra::Ms1Scan;

#[test]
fn a_mono_missing_from_the_nearest_scan_is_read_from_its_neighbours() {
    let scan = |i: u32, ints: f32| Ms1Scan {
        scan_index: i,
        rt_seconds: i as f64,
        mz: vec![500.0, 600.001],
        intensity: vec![10.0, ints],
        im: None,
    };
    // mono at 600.0 present in scans 0 and 2 (within 5 ppm), absent in scan 1
    let mut s1 = scan(1, 0.0);
    s1.mz = vec![500.0];
    s1.intensity = vec![10.0];
    let scans = vec![scan(0, 300.0), s1, scan(2, 700.0)];
    assert_eq!(ms1_near(&scans, 1, 0, 600.0, 5.0), 0.0);
    assert_eq!(ms1_near(&scans, 1, 1, 600.0, 5.0), 700.0);
    // the window is clipped at both ends
    assert_eq!(ms1_near(&scans, 0, 1, 600.0, 5.0), 300.0);
    assert_eq!(ms1_near(&scans, 2, 5, 600.0, 5.0), 700.0);
}

/// `ms1_xic` is `ms1_near` at every point, bit for bit, whatever the points' order,
/// repeats and half-width.
#[test]
fn an_ms1_xic_is_ms1_near_at_each_point() {
    use super::ms1_xic;
    let scans: Vec<Ms1Scan> = (0..9u32)
        .map(|i| Ms1Scan {
            scan_index: i,
            rt_seconds: i as f64,
            mz: vec![500.0, 600.001, 600.002],
            intensity: vec![10.0, ((i * 7) % 5) as f32 * 100.0, 0.5 + i as f32],
            im: None,
        })
        .collect();
    for js in [vec![], vec![4], vec![0, 1, 2, 3, 8], vec![6, 2, 2, 7, 0]] {
        for half in [0, 1, 2, 20] {
            let want: Vec<u32> = js
                .iter()
                .map(|&j| ms1_near(&scans, j, half, 600.0, 5.0).to_bits())
                .collect();
            let got: Vec<u32> = ms1_xic(&scans, &js, half, 600.0, 5.0)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got, want, "js {js:?} half {half}");
        }
    }
}

/// The default windows in flight halve on library-fallback RT windows and nowhere else,
/// never below one; an explicit `extract.windows_in_flight` is kept as given.
#[test]
fn windows_in_flight_halve_on_library_fallback_windows_only() {
    use super::{groups_in_flight, ExtractConfig};
    let d = ExtractConfig::default();
    let set = ExtractConfig {
        windows_in_flight: Some(3),
        ..ExtractConfig::default()
    };
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    pool(16).install(|| {
        assert_eq!(groups_in_flight(&d, true, false), 4);
        assert_eq!(groups_in_flight(&d, true, true), 2);
        assert_eq!(groups_in_flight(&d, false, false), 16);
        assert_eq!(groups_in_flight(&d, false, true), 8);
        assert_eq!(groups_in_flight(&set, true, true), 3);
        assert_eq!(groups_in_flight(&set, false, false), 3);
    });
    pool(1).install(|| {
        assert_eq!(groups_in_flight(&d, true, true), 1);
        assert_eq!(groups_in_flight(&d, false, true), 1);
    });
}

/// The diaPASEF gate is on by default on 1/K0 spectra only, an explicit setting wins
/// (0 turns it off), and it never applies outside the window-mean gate.
#[test]
fn the_support_gate_defaults_on_for_ion_mobility_spectra_only() {
    use super::{support_gate_min, ExtractConfig, GateMode, DEFAULT_GATE_SUPPORT_MIN_IM};
    let mut cfg = ExtractConfig::default();
    assert_eq!(support_gate_min(&cfg, true), DEFAULT_GATE_SUPPORT_MIN_IM);
    assert_eq!(support_gate_min(&cfg, false), 0.0);
    cfg.gate_support_min = Some(0.0);
    assert_eq!(support_gate_min(&cfg, true), 0.0);
    cfg.gate_support_min = Some(1.215);
    assert_eq!(support_gate_min(&cfg, false), 1.215);
    cfg.gate_mode = GateMode::ApexPearson;
    assert_eq!(support_gate_min(&cfg, true), 0.0);
}

#[test]
fn ei12_ms1_mz_dir_and_joint_queries_match_reference_bit_for_bit() {
    use super::{
        ms1_near_view, ms1_near_with_ppm, ms1_xic_3_into, nearest_index, nearest_indices_monotonic,
        sum_near, sum_near_4_dir, sum_near_with_ppm, Ms1MzDir, ISOTOPE_SPACING,
    };
    let mut state = 0x12e1_12e1_u64;
    let mut next = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 32
    };
    // Empty scan set.
    let empty: Vec<Ms1Scan> = Vec::new();
    let empty_dir = Ms1MzDir::build(&empty);
    assert_eq!(empty_dir.n_bins, 0);
    let mut js_empty = vec![9];
    nearest_indices_monotonic(&[], &[1.0, 2.0], &mut js_empty);
    assert!(js_empty.is_empty());

    // Mixed scan shapes: empty, 1-peak, 50-peak Orbitrap-like, 5000-peak timsTOF-like,
    // exact 4-Da edges, peaks beyond base_mz + 512 * 4.0, and special f32 intensities.
    let specials = [0.0f32, -0.0, -2.5, f32::NAN, 12.5, 100.0];
    let mut scans: Vec<Ms1Scan> = Vec::new();
    // Scan 0: empty
    scans.push(Ms1Scan {
        scan_index: 0,
        rt_seconds: 10.0,
        mz: Vec::new(),
        intensity: Vec::new(),
        im: None,
    });
    // Scan 1: 1-peak
    scans.push(Ms1Scan {
        scan_index: 1,
        rt_seconds: 11.0,
        mz: vec![400.0],
        intensity: vec![50.0],
        im: None,
    });
    // Scans 2..10: 50-peak Orbitrap-like + exact 4-Da edges + far peak > base + 2048 Da
    for s in 2..10u32 {
        let mut mz: Vec<f32> = Vec::with_capacity(56);
        let mut inten: Vec<f32> = Vec::with_capacity(56);
        for k in 0..50usize {
            let m = 400.0 + k as f32 * 0.5 + (next() % 100) as f32 * 1e-4;
            mz.push(m);
            let it = if k % 7 == 0 {
                specials[(next() as usize) % specials.len()]
            } else {
                (next() % 500) as f32
            };
            inten.push(it);
        }
        for edge in [400.0f32, 404.0, 408.0, 500.0, 500.5017, 2600.0] {
            mz.push(edge);
            inten.push(100.0);
        }
        let mut pairs: Vec<(f32, f32)> = mz.into_iter().zip(inten).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mz, intensity): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        scans.push(Ms1Scan {
            scan_index: s,
            rt_seconds: 10.0 + s as f64,
            mz,
            intensity,
            im: None,
        });
    }
    // Scan 10: 5,000-peak timsTOF-like dense frame
    {
        let mut pairs: Vec<(f32, f32)> = (0..5000)
            .map(|k| {
                let m = 400.0 + k as f32 * 0.05;
                let it = if k % 9 == 0 {
                    specials[(next() as usize) % specials.len()]
                } else {
                    1.0 + (next() % 200) as f32
                };
                (m, it)
            })
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mz, intensity): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        scans.push(Ms1Scan {
            scan_index: 10,
            rt_seconds: 20.0,
            mz,
            intensity,
            im: None,
        });
    }

    let dir = Ms1MzDir::build(&scans);
    assert!(dir.n_bins > 0);
    // Verify `Ms1MzDir::lower_bound` == `partition_point` across edges and far m/z values.
    for (si, sc) in scans.iter().enumerate() {
        for &probe in &[
            100.0f64,
            399.999,
            400.0,
            403.9999,
            404.0,
            404.0001,
            500.0,
            2448.0,
            2600.0,
            3000.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            let want = sc.mz.partition_point(|&m| (m as f64) < probe);
            let got = dir.lower_bound(si, &sc.mz, probe);
            assert_eq!(got, want, "si={si} probe={probe}");
        }
    }

    // Verify `sum_near` == `sum_near_with_ppm.0` and `sum_near_4_dir` matches reference
    // including huge overlapping `tol_ppm = 10_000.0` and `charge <= 0`.
    let ms1_rts: Vec<f64> = scans.iter().map(|s| s.rt_seconds).collect();
    for &pm in &[400.0f64, 404.0, 500.0, 500.5, 2600.0, f64::NAN] {
        for &charge in &[-1i32, 0, 1, 2, 3] {
            for &tol in &[5.0f64, 20.0, 10_000.0] {
                for &emit_ppm in &[false, true] {
                    let sp = ISOTOPE_SPACING / charge as f64;
                    let targets = [pm - sp, pm, pm + sp, pm + 2.0 * sp];
                    for (si, sc) in scans.iter().enumerate() {
                        assert_eq!(
                            sum_near(&sc.mz, &sc.intensity, pm, tol).to_bits(),
                            sum_near_with_ppm(&sc.mz, &sc.intensity, pm, tol)
                                .0
                                .to_bits(),
                            "sum_near si={si} pm={pm} tol={tol}"
                        );
                        let (got, got_ppm) =
                            sum_near_4_dir(&dir, si, &sc.mz, &sc.intensity, targets, tol, emit_ppm);
                        for (m, &t) in targets.iter().enumerate() {
                            let (w, wp) = sum_near_with_ppm(&sc.mz, &sc.intensity, t, tol);
                            assert_eq!(
                                got[m].to_bits(),
                                w.to_bits(),
                                "si={si} m={m} pm={pm} z={charge} tol={tol}"
                            );
                            if m == 1 && emit_ppm {
                                assert_eq!(
                                    got_ppm.map(f64::to_bits),
                                    wp.map(f64::to_bits),
                                    "ppm si={si} pm={pm} z={charge} tol={tol}"
                                );
                            }
                        }
                        if !emit_ppm {
                            assert!(got_ppm.is_none());
                        }
                    }
                }
            }
        }
    }

    // Verify `nearest_indices_monotonic` == per-point `nearest_index` (sorted, repeated, unsorted).
    let mut js_buf = Vec::new();
    for rts in [
        vec![],
        vec![5.0, 10.0, 10.0, 10.5, 11.5, 12.0, 19.5, 25.0],
        vec![15.0, 10.0, 10.0, 20.0, 9.0, 14.25],
    ] {
        nearest_indices_monotonic(&ms1_rts, &rts, &mut js_buf);
        let want: Vec<usize> = rts.iter().map(|&r| nearest_index(&ms1_rts, r)).collect();
        assert_eq!(js_buf, want, "rts={rts:?}");
    }

    // Verify `ms1_xic_3_into` across ring/memo halves, sorted/repeated/unsorted js, partial masks.
    let targets3 = [500.0f64, 500.5017, 501.0034];
    let mut memo = Vec::new();
    let mut bufs: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for js in [
        vec![],
        vec![5],
        vec![0, 0, 1, 2, 2, 2, 9, 10],
        vec![10, 2, 2, 7, 0, 5],
    ] {
        for half in [0usize, 1, 2, 7, 8, 20] {
            for mask in [0b000u8, 0b001, 0b101, 0b110, 0b111] {
                ms1_xic_3_into(
                    &scans, &dir, &js, half, targets3, 15.0, mask, &mut memo, &mut bufs,
                );
                for (m, &t) in targets3.iter().enumerate() {
                    if (mask & (1 << m)) == 0 {
                        assert!(bufs[m].is_empty(), "inactive channel m={m} mask={mask}");
                    } else {
                        let want: Vec<u32> = js
                            .iter()
                            .map(|&j| ms1_near_view(&scans, j, half, t, 15.0).to_bits())
                            .collect();
                        let got: Vec<u32> = bufs[m].iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "js={js:?} half={half} mask={mask} m={m}");
                    }
                }
            }
        }
    }
    // Verify equal-sum scan tie-break for `ms1_near_with_ppm` vs `sum_near_4_dir` loop.
    let pm = 500.0;
    let (ws, wp) = ms1_near_with_ppm(&scans, 4, 2, pm, 20.0);
    let mut best1 = 0.0f32;
    let mut best_ppm = None;
    for k in super::ms1_neighbours(4, 2, scans.len()) {
        let (s, p) = sum_near_4_dir(
            &dir,
            k,
            &scans[k].mz,
            &scans[k].intensity,
            [pm - 0.5, pm, pm + 0.5, pm + 1.0],
            20.0,
            true,
        );
        if s[1] > best1 {
            best1 = s[1];
            best_ppm = p;
        }
    }
    assert_eq!(best1.to_bits(), ws.to_bits());
    assert_eq!(best_ppm.map(f64::to_bits), wp.map(f64::to_bits));
}

#[test]
fn ei12_defer_ms1_at_respects_ms1_rescue_and_reuses_mono_ppm() {
    use super::{
        eval_candidate_into, ms1_near_view, ms1_near_with_ppm, CandOut, CandScratch, ExtractConfig,
        ExtractEvalCtx, GateMode, GridSlots, Guard, Hit, Ms1MzDir, Ms1Store, RtScanIndex,
        ISOTOPE_SPACING,
    };
    use crate::index::{Candidate, Library};
    use crate::masscal::MassOffset;
    use crate::stages::rt_im_train::RtWindows;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    let pm = 401.0f64; // ~800 Da at z=2 -> averagine i1/mono ≈ 0.44 -> 500/1000 = 0.50 passes
    let charge = 2i32;
    let sp = ISOTOPE_SPACING / charge as f64;
    let lib = Library::from_candidates(
        vec![Candidate {
            candidate_id: 0,
            base_peptide_id: 0,
            peptidoform: "PEPTIDEK".to_string(),
            charge,
            precursor_mz: pm,
            predicted_irt: 0.0,
            is_decoy: false,
            protein: "P1".to_string(),
            frag_start: 0,
            n_frag: 4,
        }],
        vec![300.0, 400.0, 500.0, 600.0],
        vec![100.0, 80.0, 60.0, 40.0],
        vec![0, 1, 2, 3],
        vec!["y1".into(), "y2".into(), "y3".into(), "y4".into()],
    );
    let win_iso = IsolationWindow {
        target_mz: pm,
        lower_mz: 390.0,
        upper_mz: 420.0,
        im_lower: None,
        im_upper: None,
    };
    let ms2: Vec<Ms2Scan> = (101..=108u32)
        .map(|rt| Ms2Scan {
            scan_index: rt - 101,
            rt_seconds: rt as f64,
            window: win_iso,
            peaks: vec![Peak {
                mz: 300.0,
                intensity: 1.0,
            }],
            im: None,
        })
        .collect();
    let ms1: Vec<Ms1Scan> = vec![
        Ms1Scan {
            scan_index: 0,
            rt_seconds: 102.0,
            mz: vec![
                (pm - sp) as f32,
                (pm + 0.001) as f32,
                (pm + sp) as f32,
                (pm + 2.0 * sp) as f32,
            ],
            intensity: vec![10.0, 1000.0, 500.0, 120.0],
            im: None,
        },
        Ms1Scan {
            scan_index: 1,
            rt_seconds: 107.0,
            mz: vec![
                (pm - sp) as f32,
                (pm - 0.002) as f32,
                (pm + sp) as f32,
                (pm + 2.0 * sp) as f32,
            ],
            intensity: vec![5.0, 2000.0, 900.0, 250.0],
            im: None,
        },
    ];
    let ms1_rts: Vec<f64> = ms1.iter().map(|s| s.rt_seconds).collect();
    let ms1_store = Ms1Store::Slice(&ms1);
    let ms1_dir = Ms1MzDir::build(&ms1_store);
    let rt_win = RtWindows::from_d3(vec![105.0], vec![[90.0, 120.0]]);
    let guard = Guard {
        win: &rt_win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let windows = vec![(390.0, 420.0, (101..=108).map(|t| t as f64).collect())];
    let window_im = vec![None];
    let contested = HashMap::new();
    let rt_scan = RtScanIndex::Empty;

    let run_case = |mut hits: Vec<Hit>,
                    ms1_rescue: bool,
                    emit_ms1_mass_error: bool,
                    gate_min_score_peaks: usize|
     -> (Vec<CandOut>, u64) {
        let cfg = ExtractConfig {
            gate_mode: GateMode::WindowMean,
            gate_min_score: 0.6,
            gate_rt_weight: 0.2,
            gate_min_score_peaks,
            ms1_rescue,
            emit_ms1_mass_error,
            ms1_scan_halfwidth: 0,
            prec_tol_ppm: Some(20.0),
            presence_min_matched: 2,
            presence_min_fragments: 2,
            presence_min_coelution: 1,
            min_coelution_run: 1,
            min_matched_fraction: 0.1,
            apex_count_window: 1,
            ..ExtractConfig::default()
        };
        let q1t_failed = AtomicU64::new(0);
        let skel = AtomicU64::new(0);
        let smoved = AtomicU64::new(0);
        let gmoved = AtomicU64::new(0);
        let ctx = ExtractEvalCtx {
            cfg: &cfg,
            retrace_skeleton: None,
            lib: &lib,
            win: &rt_win,
            guard,
            mass_off: &mass_off,
            frag_tol: 20.0,
            has_im: false,
            chrom_im: false,
            is_v2: true,
            support_min: 0.0,
            trace_pad_s: 0.0,
            scan_window: 1,
            ms1_scans: &ms1_store,
            ms1_dir: &ms1_dir,
            ms1_rts: &ms1_rts,
            rt_scan: &rt_scan,
            windows: &windows,
            window_im: &window_im,
            window_max_width: 30.0,
            grid_slots: GridSlots::All,
            grid_slots_on: false,
            q1f_ctx: None,
            q1t: false,
            q1t_failed: &q1t_failed,
            q1_dec_ctx: None,
            frag_dict_charge: &[],
            frag_dict_has_over_u8: false,
            contested: &contested,
            skeleton_rows: &skel,
            support_moved: &smoved,
            gate_score_moved: &gmoved,
        };
        let mut sc = CandScratch::default();
        let mut out = Vec::new();
        eval_candidate_into(&ctx, &ms2, 0, &mut hits, &mut sc, &mut out);
        (out, gmoved.load(Relaxed))
    };

    let mk = |scan: u32, frag: u16, inten: f32| Hit {
        scan,
        frag,
        inten,
        obs_mz: 300.0 + frag as f32 * 100.0,
        im: 0,
    };
    // Chimeric failing peak at 102s (scan 1) only.
    let fail_only = vec![
        mk(0, 0, 0.1),
        mk(0, 1, 0.1),
        mk(0, 3, 500.0),
        mk(1, 0, 0.1),
        mk(1, 1, 0.1),
        mk(1, 2, 0.1),
        mk(1, 3, 1000.0),
        mk(2, 0, 0.1),
        mk(2, 1, 0.1),
        mk(2, 3, 500.0),
    ];
    assert!(run_case(fail_only.clone(), false, false, 1).0.is_empty());
    assert!(run_case(fail_only.clone(), false, true, 1).0.is_empty());
    for emit_ppm in [false, true] {
        let (out, gm) = run_case(fail_only.clone(), true, emit_ppm, 1);
        assert_eq!(gm, 0);
        assert_eq!(out.len(), 1);
        let r = &out[0];
        assert_eq!(r.apex_rt.to_bits(), 102.0f64.to_bits());
        assert_eq!(
            r.ms1_mono.unwrap().to_bits(),
            (ms1_near_view(&ms1, 0, 0, pm, 20.0) as f64).to_bits()
        );
        let want_ppm = emit_ppm
            .then(|| ms1_near_with_ppm(&ms1, 0, 0, pm, 20.0).1)
            .flatten();
        assert_eq!(r.ms1_mono_ppm.map(f64::to_bits), want_ppm.map(f64::to_bits));
    }

    // Failing peak 1 at 102s + clean peak 2 at 107s (scan 6): rescued to 107s without ms1_rescue.
    let mut two_peaks = fail_only;
    two_peaks.extend([
        mk(5, 0, 50.0),
        mk(5, 1, 40.0),
        mk(6, 0, 100.0),
        mk(6, 1, 80.0),
        mk(6, 2, 60.0),
        mk(7, 0, 50.0),
        mk(7, 1, 40.0),
    ]);
    let (rescued, gm) = run_case(two_peaks.clone(), false, true, 3);
    assert_eq!(gm, 1);
    assert_eq!(rescued.len(), 1);
    let rr = &rescued[0];
    assert_eq!(rr.apex_rt.to_bits(), 107.0f64.to_bits());
    assert_eq!(
        rr.ms1_mono.unwrap().to_bits(),
        (ms1_near_view(&ms1, 1, 0, pm, 20.0) as f64).to_bits()
    );
    assert_eq!(
        rr.ms1_mono_ppm.map(f64::to_bits),
        ms1_near_with_ppm(&ms1, 1, 0, pm, 20.0).1.map(f64::to_bits)
    );

    // Passing peak at 107s directly: ms1_rescue = false and true match bit-for-bit.
    let pass_only = vec![
        mk(5, 0, 50.0),
        mk(5, 1, 40.0),
        mk(6, 0, 100.0),
        mk(6, 1, 80.0),
        mk(6, 2, 60.0),
        mk(7, 0, 50.0),
        mk(7, 1, 40.0),
    ];
    let (a, _) = run_case(pass_only.clone(), false, true, 1);
    let (b, _) = run_case(pass_only, true, true, 1);
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);
    assert_eq!(a[0].apex_rt.to_bits(), b[0].apex_rt.to_bits());
    assert_eq!(a[0].ms1_m1.map(f64::to_bits), b[0].ms1_m1.map(f64::to_bits));
    assert_eq!(
        a[0].ms1_mono.map(f64::to_bits),
        b[0].ms1_mono.map(f64::to_bits)
    );
    assert_eq!(a[0].ms1_i1.map(f64::to_bits), b[0].ms1_i1.map(f64::to_bits));
    assert_eq!(a[0].ms1_i2.map(f64::to_bits), b[0].ms1_i2.map(f64::to_bits));
    assert_eq!(
        a[0].ms1_mono_ppm.map(f64::to_bits),
        b[0].ms1_mono_ppm.map(f64::to_bits)
    );
}
