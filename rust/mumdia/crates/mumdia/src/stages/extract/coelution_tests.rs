use super::{coelution_gate_score, peak_spectral_score, ScanGroups};

fn g(rows: &[(f64, &[(u16, f32)])]) -> ScanGroups {
    ScanGroups::from_rows(rows)
}

#[test]
fn coeluting_fragments_score_high() {
    // frags 0,1,2 all peak together at group index 2
    let groups = g(&[
        (0.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
        (1.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
        (2.0, &[(0, 9.0), (1, 8.0), (2, 5.0)]),
        (3.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
        (4.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
    ]);
    let s = coelution_gate_score(&groups, &[0, 1, 2], &[0, 1], &[10.0, 8.0, 5.0]);
    assert!(s > 0.95, "co-eluting fragments should score high, got {s}");
}

#[test]
fn non_coeluting_interferent_drops_the_score() {
    // frags 0,1 co-elute; frag 2 (a strong-predicted interferent) sits off-peak
    let groups = g(&[
        (0.0, &[(0, 1.0), (1, 1.0), (2, 9.0)]),
        (1.0, &[(0, 4.0), (1, 3.0), (2, 0.0)]),
        (2.0, &[(0, 9.0), (1, 8.0), (2, 0.0)]),
        (3.0, &[(0, 4.0), (1, 3.0), (2, 0.0)]),
        (4.0, &[(0, 1.0), (1, 1.0), (2, 0.0)]),
    ]);
    let s = coelution_gate_score(&groups, &[0, 1, 2], &[0, 1], &[10.0, 8.0, 9.0]);
    assert!(
        s < 0.8,
        "a strong non-co-eluting interferent should lower the score, got {s}"
    );
}

#[test]
fn too_few_scans_does_not_reject() {
    let groups = g(&[(0.0, &[(0, 5.0)]), (1.0, &[(0, 9.0)])]);
    assert_eq!(coelution_gate_score(&groups, &[0], &[0], &[10.0]), 1.0);
}

#[test]
fn peak_spectral_high_when_integrated_pattern_matches() {
    // observed peak-summed spectrum (9:8:5 at apex, tails scale) matches predicted
    let groups = g(&[
        (0.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
        (1.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
        (2.0, &[(0, 9.0), (1, 8.0), (2, 5.0)]),
        (3.0, &[(0, 4.0), (1, 3.0), (2, 2.0)]),
        (4.0, &[(0, 1.0), (1, 1.0), (2, 1.0)]),
    ]);
    let s = peak_spectral_score(&groups, &[0, 1], &[19.0, 16.0, 11.0]);
    assert!(s > 0.99, "integrated pattern matches predicted, got {s}");
}

#[test]
fn peak_spectral_recovers_fragment_absent_at_apex_scan() {
    // A real strong-predicted fragment (2) is momentarily unsampled at the apex
    // scan (DIA scan gap) but present across the rest of the peak. The single-scan
    // apex Pearson would see obs=0 for it and collapse; integrating over the peak
    // recovers its true contribution and matches the predicted 19:16:16.
    let groups = g(&[
        (0.0, &[(0, 1.0), (1, 1.0), (2, 2.0)]),
        (1.0, &[(0, 4.0), (1, 3.0), (2, 6.0)]),
        (2.0, &[(0, 9.0), (1, 8.0), (2, 0.0)]), // frag 2 unsampled at apex scan
        (3.0, &[(0, 4.0), (1, 3.0), (2, 6.0)]),
        (4.0, &[(0, 1.0), (1, 1.0), (2, 2.0)]),
    ]);
    let s = peak_spectral_score(&groups, &[0, 1], &[19.0, 16.0, 16.0]);
    assert!(
        s > 0.99,
        "peak integration should recover the off-apex fragment, got {s}"
    );
}
