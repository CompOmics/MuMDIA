use super::*;

/// [`pick_apex`] on unsmoothed counts (`apex_count_window` 1), within `tol` of the
/// largest count, without an RT prior.
fn apex(counts: &[usize], tol: usize, sig: &[f32], refine: Option<usize>) -> Option<usize> {
    let smoothed: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let thresh = (smoothed.iter().copied().fold(0.0, f64::max) - tol as f64).max(0.0);
    pick_apex(counts, &smoothed, thresh, |i| sig[i], |_| 1.0, refine)
}

#[test]
fn the_count_picks_the_apex_and_intensity_breaks_its_ties() {
    // Equal counts: the signature intensity.
    assert_eq!(apex(&[3, 3, 3], 0, &[10.0, 50.0, 20.0], None), Some(1));
    // One fragment more outweighs any intensity.
    assert_eq!(apex(&[3, 4], 1, &[1e3, 1.0], None), Some(1));
    // Below the count tolerance a scan does not qualify, however bright.
    assert_eq!(apex(&[2, 4, 4], 1, &[1e6, 5.0, 6.0], None), Some(2));
    // Saturated f32: 6 + 5e6/(5e6 + 1) and 6 + 1e7/(1e7 + 1) both round to 7, so the
    // earlier scan wins at half the intensity. Pinned as it is: an f64 score would pick
    // the later one, and that change waits for its own measurement.
    assert_eq!(apex(&[6, 6], 0, &[5e6, 1e7], None), Some(0));
    // No qualifying scan.
    assert_eq!(apex(&[0, 0], 0, &[0.0, 0.0], None), None);
    // The RT prior decides between equal counts and intensities.
    let prior = [0.2f32, 0.9, 0.5];
    assert_eq!(
        pick_apex(&[3; 3], &[3.0; 3], 3.0, |_| 10.0, |i| prior[i], None),
        Some(1)
    );
}

#[test]
fn intensity_picks_the_scan_inside_the_count_region() {
    // Counts within 1 of the maximum 4 form the region 1-4 (reach 0). The count's apex
    // is 2; the region's most intense scan, 1, takes it.
    let counts = [0, 3, 4, 4, 3, 0];
    assert_eq!(
        apex(&counts, 1, &[0.0, 9.0, 2.0, 1.0, 0.0, 0.0], None),
        Some(2)
    );
    assert_eq!(
        apex(&counts, 1, &[0.0, 9.0, 2.0, 1.0, 0.0, 0.0], Some(0)),
        Some(1)
    );
    // No signature fragment seen in the region: the count's apex stands (the region's
    // first scan used to take it).
    assert_eq!(apex(&counts, 1, &[0.0; 6], Some(0)), Some(2));
}

#[test]
fn the_window_sums_the_apex_and_two_grid_scans_either_side() {
    // Hits at 100, 103 and 106 s on a 1 s acquisition grid: the scans between were
    // acquired and saw nothing, and they still count towards the +-2.
    let groups = ScanGroups::from_rows(&[
        (100.0, &[(0, 1.0), (1, 0.0)]),
        (103.0, &[(0, 1.0), (1, 10.0)]),
        (106.0, &[(0, 1.0), (1, 0.0)]),
    ]);
    let grid: Vec<f64> = (0..7).map(|k| 100.0 + k as f64).collect();
    assert_eq!(window_summed(&groups, &grid, 103.0, 2), vec![1.0, 10.0]);
    // An apex between grid scans takes the nearer one (102: 100-104) ...
    assert_eq!(window_summed(&groups, &grid, 101.6, 2), vec![2.0, 10.0]);
    // ... and at the edge of the grid the window is clipped (100-102).
    assert_eq!(window_summed(&groups, &grid, 100.0, 2), vec![1.0, 0.0]);
    // Without a grid, the apex group alone.
    assert_eq!(window_summed(&groups, &[], 106.0, 2), vec![1.0, 0.0]);
}

#[test]
fn the_gaussian_filter_is_bounded_by_the_profile_and_unchanged_within_it() {
    // The filter as it stood, with the whole kernel.
    fn whole_kernel(counts: &[usize], sigma: f64) -> Vec<f64> {
        let radius = (sigma * 3.0).ceil() as usize;
        let kernel: Vec<f64> = (0..=2 * radius)
            .map(|k| {
                let d = k as f64 - radius as f64;
                (-0.5 * (d / sigma).powi(2)).exp()
            })
            .collect();
        (0..counts.len())
            .map(|i| {
                let mut acc = 0.0;
                for (k, &wt) in kernel.iter().enumerate() {
                    let idx = i as isize + k as isize - radius as isize;
                    if idx >= 0 && (idx as usize) < counts.len() {
                        acc += counts[idx as usize] as f64 * wt;
                    }
                }
                acc
            })
            .collect()
    }
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let counts: Vec<usize> = (0..23).map(|i| (i * 7 + 3) % 11).collect();
    // Narrower than the profile, as wide, and far wider (radius 3, 30, 300 and 3000
    // against 23 scans): the same bits.
    for sigma in [0.4, 1.0, 2.5, 10.0, 100.0, 1000.0] {
        for n in [0usize, 1, 2, 23] {
            assert_eq!(
                bits(gaussian_smoothed(&counts[..n], sigma)),
                bits(whole_kernel(&counts[..n], sigma)),
                "sigma {sigma}, {n} scans"
            );
        }
    }
    // A sigma no kernel could be allocated for: every tap that lands has a weight of 1
    // to within rounding, so every scan reads the profile's total.
    for sigma in [1e8, 1e18, f64::MAX] {
        let got = gaussian_smoothed(&counts, sigma);
        let total = counts.iter().sum::<usize>() as f64;
        assert!(
            got.iter().all(|v| (v - total).abs() < 1e-6),
            "sigma {sigma}: {got:?}"
        );
    }
}

#[test]
fn no_ms1_scan_has_no_neighbours() {
    assert_eq!(ms1_neighbours(0, 1, 0).count(), 0);
    assert_eq!(ms1_neighbours(5, 0, 0).count(), 0);
    assert_eq!(ms1_neighbours(0, 1, 3), 0..=1);
    assert_eq!(ms1_neighbours(2, 1, 3), 1..=2);
    assert_eq!(ms1_near(&[], 0, 1, 500.0, 10.0), 0.0);
}

#[test]
fn the_window_mean_score() {
    let pred = [1.0, 0.5, 0.25];
    let score = |obs: &[f64], apex_rt: f64, cal: f64| {
        window_mean_score(obs, &pred, apex_rt, cal, 80.0, 140.0, 0.2)
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
    // The prediction itself, at the calibrated RT: all three terms are 1.
    assert!(close(score(&pred, 100.0, 100.0), 1.0));
    // The RT term: the apex error over the half-width on its side, capped at 1, and
    // none without a finite window.
    assert!(close(score(&pred, 95.0, 100.0), 1.0 - 0.2 * 0.25));
    assert!(close(score(&pred, 120.0, 100.0), 1.0 - 0.2 * 0.5));
    assert!(close(score(&pred, 200.0, 100.0), 1.0 - 0.2));
    assert!(close(score(&pred, 200.0, f64::NAN), 1.0));
    // A non-finite apex has no RT error to weigh either; the score stays a number.
    assert!(close(score(&pred, f64::NAN, 100.0), 1.0));
    assert!(close(score(&pred, f64::INFINITY, 100.0), 1.0));
    // One fragment seen: the mean of its entropy similarity, coverage 1/1.75 and the
    // cosine of the square roots, 1/sqrt(1.75).
    let obs = [1.0, 0.0, 0.0];
    let ent = crate::stages::features::entropy::spectral_entropy_similarity_sqrt(&obs, &pred);
    let want = (ent + 1.0 / 1.75 + 1.0 / 1.75f64.sqrt()) / 3.0;
    assert!(close(score(&obs, 100.0, 100.0), want));
    // Nothing seen.
    assert_eq!(score(&[0.0; 3], 100.0, 100.0), 0.0);
}

#[test]
fn ms1_averagine_band_scales_with_neutral_mass() {
    // Light ~800 Da peptide (m/z 401, z=2): expected i1/mono ≈ 0.44 -> 0.45 ok, 1.4 rejected.
    assert!(ms1_has_support(Some(1000.0), Some(450.0), 401.0, 2));
    assert!(!ms1_has_support(Some(1000.0), Some(1400.0), 401.0, 2));

    // Heavy ~3000 Da peptide (m/z 1001, z=3): expected i1/mono ≈ 1.66 -> 1.8 ok (old 1.5 ceiling rejected), 0.2 rejected.
    assert!(ms1_has_support(Some(1000.0), Some(1800.0), 1001.0, 3));
    assert!(!ms1_has_support(Some(1000.0), Some(200.0), 1001.0, 3));

    // Missing or zero mono/i1 never rescues.
    assert!(!ms1_has_support(None, Some(500.0), 500.0, 2));
    assert!(!ms1_has_support(Some(0.0), Some(500.0), 500.0, 2));
}

#[test]
fn gate_min_score_peaks_rescues_candidate_at_second_count_peak() {
    // Peak 1 (RT 102s, count 4): chimeric spectrum completely orthogonal/mismatched vs pred [100, 100, 100, 0].
    // Wait: make pred [100.0, 80.0, 60.0, 40.0]:
    // Peak 1 (RT 101-103s): sees all 4 fragments (count 4 at 102s) with intensities [0.1, 0.1, 0.1, 1000.0] -> fails WindowMean 0.6.
    // Zero-count valley at RT 104-105s.
    // Peak 2 (RT 106-108s): sees 3 fragments [0, 1, 2] with exact predicted ratios [100.0, 80.0, 60.0] -> passes WindowMean 0.6.
    let groups = ScanGroups::from_rows(&[
        (101.0, &[(0, 0.1), (1, 0.1), (3, 500.0)]),
        (102.0, &[(0, 0.1), (1, 0.1), (2, 0.1), (3, 1000.0)]),
        (103.0, &[(0, 0.1), (1, 0.1), (3, 500.0)]),
        (104.0, &[]),
        (105.0, &[]),
        (106.0, &[(0, 50.0), (1, 40.0)]),
        (107.0, &[(0, 100.0), (1, 80.0), (2, 60.0)]),
        (108.0, &[(0, 50.0), (1, 40.0)]),
    ]);
    let counts = [3usize, 4, 3, 0, 0, 2, 3, 2];
    let grid: Vec<f64> = (101..=108).map(|t| t as f64).collect();
    let pred = [100.0, 80.0, 60.0, 40.0];

    let wm1 = window_mean_score(
        &window_summed(&groups, &grid, 102.0, 4),
        &pred,
        102.0,
        105.0,
        90.0,
        120.0,
        0.2,
    );
    assert!(
        wm1 < 0.6,
        "chimeric peak 1 must fail gate_min_score=0.6: {wm1}"
    );

    assert_eq!(
        rescue_gate_min_score_peak(
            &groups,
            &grid,
            &counts,
            &pred,
            102.0,
            105.0,
            90.0,
            120.0,
            GateMode::WindowMean,
            0.6,
            0.2,
            1,
        ),
        None
    );

    let rescued = rescue_gate_min_score_peak(
        &groups,
        &grid,
        &counts,
        &pred,
        102.0,
        105.0,
        90.0,
        120.0,
        GateMode::WindowMean,
        0.6,
        0.2,
        3,
    );
    let (gi, sc) = rescued.expect("K=3 must rescue clean peak 2");
    assert!(
        (groups.rt(gi) - 107.0).abs() < 1e-9,
        "moved rt={}",
        groups.rt(gi)
    );
    assert!(sc >= 0.6, "rescued score={sc}");
}

#[test]
fn ei15_fused_window_mean_and_topk_sig_match_reference_bit_for_bit() {
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use std::borrow::Cow;

    let mut state = 0x9e37_79b9_u64;
    let mut next = move || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let specials = [
        0.0f32,
        -0.0,
        -4.0,
        f32::NAN,
        f32::INFINITY,
        1e-6,
        12.5,
        100.0,
    ];
    let mut sp_spill = Vec::new();
    let mut ln_spill = Vec::new();
    let mut so_spill = Vec::new();
    let mut ord_spill = Vec::new();
    let mut sig_out = Vec::new();

    // Check `window_mean_score_fast` against independent reference implementation across
    // stack (`<= 32`) and spilled (`33`, `80`) sizes, including zeros, -0.0, NaN, +inf.
    fn ref_window_mean(
        summed: &[f64],
        pred: &[f64],
        apex_rt: f64,
        rt_cal: f64,
        rt_lo: f64,
        rt_hi: f64,
        rt_weight: f64,
    ) -> f64 {
        if summed.iter().all(|&v| v <= 0.0) {
            return 0.0;
        }
        let ent = crate::stages::features::entropy::spectral_entropy_similarity_sqrt(summed, pred);
        let psum: f64 = pred.iter().map(|x| x.max(0.0)).sum();
        let cov = if psum > 0.0 {
            summed
                .iter()
                .zip(pred)
                .filter(|(o, _)| **o > 0.0)
                .map(|(_, p)| p.max(0.0))
                .sum::<f64>()
                / psum
        } else {
            0.0
        };
        let so: Vec<f64> = summed.iter().map(|x| x.max(0.0).sqrt()).collect();
        let sp: Vec<f64> = pred.iter().map(|x| x.max(0.0).sqrt()).collect();
        let cos = crate::stats::cosine(&so, &sp);
        let mean = (fin0(ent) + fin0(cov) + fin0(cos)) / 3.0;
        let rtw = if apex_rt.is_finite()
            && rt_cal.is_finite()
            && rt_lo.is_finite()
            && rt_hi.is_finite()
        {
            let err = apex_rt - rt_cal;
            let side = if err < 0.0 {
                rt_cal - rt_lo
            } else {
                rt_hi - rt_cal
            };
            if side > 0.0 {
                (err.abs() / side).min(1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        mean - rt_weight * rtw
    }

    for &n in &[0usize, 1, 3, 12, 32, 33, 80] {
        for case in 0..25 {
            let pred_f32: Vec<f32> = (0..n)
                .map(|_| {
                    if next() % 5 == 0 {
                        specials[(next() as usize) % specials.len()]
                    } else {
                        (next() % 500) as f32 * 0.25
                    }
                })
                .collect();
            let pred_f64: Vec<f64> = pred_f32.iter().map(|&x| x as f64).collect();
            let obs: Vec<f64> = (0..n)
                .map(|_| {
                    if case == 0 {
                        f64::NAN
                    } else if next() % 5 == 0 {
                        specials[(next() as usize) % specials.len()] as f64
                    } else {
                        (next() % 500) as f64 * 0.25
                    }
                })
                .collect();
            let ps = PredWindowStats::from_f32(&pred_f32, &mut sp_spill, &mut ln_spill);
            let got = window_mean_score_fast(
                &obs,
                |k| pred_f32[k] as f64,
                &ps,
                &sp_spill,
                &ln_spill,
                &mut so_spill,
                102.0,
                105.0,
                90.0,
                120.0,
                0.2,
            );
            let want = ref_window_mean(&obs, &pred_f64, 102.0, 105.0, 90.0, 120.0, 0.2);
            assert_eq!(got.to_bits(), want.to_bits(), "n={n} case={case}");
            // Verify `top_k_sig` == stable sort `ord[..k]`.
            for &k in &[1usize, 3, 8, 12] {
                let mut ord: Vec<usize> = (0..n).collect();
                ord.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f32(pred_f32[a], pred_f32[b]));
                let want_sig: Vec<u16> = ord.into_iter().take(k).map(|o| o as u16).collect();
                top_k_sig(&pred_f32, k, &mut ord_spill, &mut sig_out);
                assert_eq!(sig_out, want_sig, "top_k_sig n={n} k={k} case={case}");
            }
        }
    }

    // Verify `window_summed_into` (aligned grid O(1), sparse fallback, `< 1e-9` adjacent points).
    let groups = ScanGroups::from_rows(&[
        (100.0, &[(0, 1.0), (1, 2.0)]),
        (100.0 + 5e-10, &[(0, 4.0), (1, 8.0)]),
        (101.0, &[(0, 16.0), (1, 32.0)]),
        (102.0, &[(0, 64.0), (1, 128.0)]),
        (103.0, &[(0, 256.0), (1, 512.0)]),
    ]);
    let grid: Vec<f64> = (0..groups.len()).map(|i| groups.rt(i)).collect();
    let mut got_s = vec![0.0f64; 2];
    for (gi, &rt) in grid.iter().enumerate() {
        window_summed_into(&groups, &grid, rt, Some(gi), &mut got_s);
        let want_s = window_summed(&groups, &grid, rt, 2);
        assert_eq!(
            got_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "aligned gi={gi}"
        );
    }
    window_summed_into(&groups, &grid[..3], 101.0, Some(2), &mut got_s);
    assert_eq!(got_s, window_summed(&groups, &grid[..3], 101.0, 2));

    // Early return on PeakSpectral / Coelution / Combined.
    let counts = vec![3usize; groups.len()];
    let pred = [1.0f64, 1.0];
    for mode in [
        GateMode::PeakSpectral,
        GateMode::Coelution,
        GateMode::Combined,
    ] {
        assert_eq!(
            rescue_gate_min_score_peak(
                &groups, &grid, &counts, &pred, 100.0, 100.0, 90.0, 120.0, mode, 0.99, 0.2, 5,
            ),
            None
        );
    }

    // `RtScanIndex` (`Sorted` & `Unsorted`, `-0.0` vs `+0.0`, multi-window same-RT) == HashMap.
    let w_lo = IsolationWindow {
        target_mz: 400.0,
        lower_mz: 390.0,
        upper_mz: 410.0,
        im_lower: None,
        im_upper: None,
    };
    let w_hi = IsolationWindow {
        target_mz: 600.0,
        lower_mz: 590.0,
        upper_mz: 610.0,
        im_lower: None,
        im_upper: None,
    };
    let mk_scan = |si: u32, rt: f64, window: IsolationWindow| Ms2Scan {
        scan_index: si,
        rt_seconds: rt,
        window,
        peaks: vec![Peak {
            mz: 300.0,
            intensity: 1.0,
        }],
        im: None,
    };
    let sorted_scans = vec![
        mk_scan(0, -0.0, w_lo),
        mk_scan(1, 0.0, w_hi),
        mk_scan(2, 10.0, w_lo),
        mk_scan(3, 10.0, w_hi),
    ];
    let unsorted_scans = vec![
        mk_scan(0, 10.0, w_lo),
        mk_scan(1, 0.0, w_hi),
        mk_scan(2, -0.0, w_lo),
        mk_scan(3, 10.0, w_hi),
    ];
    for sc in [&sorted_scans, &unsorted_scans] {
        let mut map: std::collections::HashMap<u64, Vec<u32>> = std::collections::HashMap::new();
        for (si, s) in sc.iter().enumerate() {
            map.entry(s.rt_seconds.to_bits())
                .or_default()
                .push(si as u32);
        }
        let ix = RtScanIndex::from_rts(Cow::Owned(sc.iter().map(|s| s.rt_seconds).collect()));
        for &rt in &[-0.0f64, 0.0, 10.0, 20.0] {
            for &pm in &[400.0f64, 600.0, 800.0] {
                let want = map.get(&rt.to_bits()).and_then(|v| {
                    v.iter()
                        .copied()
                        .find(|&s| {
                            let w = &sc[s as usize].window;
                            w.lower_mz <= pm && pm <= w.upper_mz
                        })
                        .map(|s| s as usize)
                });
                assert_eq!(demix_apex_scan(sc.as_slice(), &ix, rt, pm), want);
            }
        }
    }
}

#[test]
fn ei15_support_im_short_circuit_matches_eager() {
    let support_im = |base: f64,
                      apex_im: Option<f64>,
                      pred: Option<f64>,
                      mad: Option<f64>,
                      ms1_im: Option<f64>| {
        let abs_diff = |a: Option<f64>, b: Option<f64>, missing: f64| match (a, b) {
            (Some(a), Some(b)) if (a - b).is_finite() => (a - b).abs(),
            _ => missing,
        };
        base - GATE_IM_ERR_WEIGHT * abs_diff(apex_im, pred, GATE_IM_ERR_MISSING)
            - GATE_IM_MAD_WEIGHT * mad.filter(|v| v.is_finite()).unwrap_or(GATE_IM_MAD_MISSING)
            - GATE_IM_MS1_ERR_WEIGHT * abs_diff(ms1_im, apex_im, GATE_IM_MS1_ERR_MISSING)
    };
    let below = |score: f64, min: f64| {
        !matches!(
            score.partial_cmp(&min),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        )
    };
    let min = DEFAULT_GATE_SUPPORT_MIN_IM;
    for &base in &[
        0.0,
        0.5,
        0.8449,
        0.845,
        0.9,
        1.5,
        f64::NAN,
        f64::NEG_INFINITY,
    ] {
        for &aim in &[None, Some(0.9), Some(f64::NAN)] {
            for &pred in &[None, Some(0.91), Some(f64::INFINITY)] {
                for &mad in &[None, Some(0.0), Some(0.02), Some(f64::NAN)] {
                    for &mim in &[None, Some(0.92), Some(f64::NAN)] {
                        let eager = below(support_im(base, aim, pred, mad, mim), min);
                        let short = if below(base, min) {
                            true
                        } else {
                            below(support_im(base, aim, pred, mad, mim), min)
                        };
                        assert_eq!(
                            short, eager,
                            "base={base} aim={aim:?} pred={pred:?} mad={mad:?} mim={mim:?}"
                        );
                    }
                }
            }
        }
    }
}
