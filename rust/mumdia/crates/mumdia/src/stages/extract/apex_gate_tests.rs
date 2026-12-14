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
