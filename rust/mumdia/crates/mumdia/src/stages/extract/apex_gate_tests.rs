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
    // One fragment seen: the mean of its entropy similarity, coverage 1/1.75 and the
    // cosine of the square roots, 1/sqrt(1.75).
    let obs = [1.0, 0.0, 0.0];
    let ent = crate::stages::features::entropy::spectral_entropy_similarity_sqrt(&obs, &pred);
    let want = (ent + 1.0 / 1.75 + 1.0 / 1.75f64.sqrt()) / 3.0;
    assert!(close(score(&obs, 100.0, 100.0), want));
    // Nothing seen.
    assert_eq!(score(&[0.0; 3], 100.0, 100.0), 0.0);
}
