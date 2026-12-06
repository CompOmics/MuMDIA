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
