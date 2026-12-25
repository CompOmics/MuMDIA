use super::*;

#[test]
fn the_ceiling_is_judged_on_the_f32_matrix_before_allocation() {
    // 1,000,000 PSMs x 387 features: 1.548 GB as f32. The old estimate
    // (8 bytes + a 24-byte spine per PSM) was 3.12 GB, so a 2 GiB ceiling used to
    // refuse a matrix that fits with room to spare.
    let bytes = feature_matrix_bytes(1_000_000, 387).unwrap();
    assert_eq!(bytes, 1_548_000_000);
    use MemoryBudget::{Auto, Gib, Off};
    let gib = |g: u64| move || Some(g << 30);
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Gib(2.0), || None), None);
    assert_eq!(
        matrix_ceiling_exceeded(bytes, 1.0, Gib(1.0), || None),
        Some((1.0, false))
    );
    // "auto": refused only past the available headroom, never unread.
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Auto, gib(2)), None);
    assert_eq!(
        matrix_ceiling_exceeded(bytes, 1.0, Auto, gib(1)),
        Some((1.0, true))
    );
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Auto, || None), None);
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Off, gib(1)), None);
    // 0 disables an explicit ceiling, while "auto" with 0 available bytes refuses any
    // non-empty matrix; an overflowing product is refused rather than wrapped.
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Gib(0.0), gib(1)), None);
    assert_eq!(
        matrix_ceiling_exceeded(bytes, 1.0, Auto, || Some(0)),
        Some((0.0, true))
    );
    assert_eq!(matrix_ceiling_exceeded(0, 1.0, Auto, || Some(0)), None);
    assert_eq!(feature_matrix_bytes(usize::MAX, 2), None);
}

#[test]
fn available_headroom_does_not_double_count_resident_memory() {
    let reading = crate::sched::MemoryReading {
        peak: 20 << 30,
        resident: 12 << 30,
        available: 8 << 30,
        cgroup_limited: true,
    };
    // Live reading (Linux): `m.available` already excludes `m.resident`.
    assert_eq!(
        available_matrix_headroom(Some(reading), || Some(64 << 30), 4 << 30),
        Some(8 << 30)
    );
    // Fallback (Windows / macOS): subtract Pass 1's already-resident metadata.
    assert_eq!(
        available_matrix_headroom(None, || Some(16 << 30), 3 << 30),
        Some(13 << 30)
    );
    assert_eq!(
        available_matrix_headroom(None, || Some(2 << 30), 5 << 30),
        Some(0)
    );
    assert_eq!(available_matrix_headroom(None, || None, 1 << 30), None);
}

#[test]
fn peak_multipliers_cover_native_tda_and_entrapment_under_auto_ceiling() {
    use MemoryBudget::{Auto, Gib};
    // 1,000,000 x 387 f32 = 1.4417 GiB.
    let bytes = feature_matrix_bytes(1_000_000, 387).unwrap();
    let gib = |g: u64| move || Some(g << 30);

    // native_tda: 1.0x (operates in place with zero standardised `xtr` copy).
    assert_eq!(native_tda_peak_multiplier(2), 1.0);
    assert_eq!(native_tda_peak_multiplier(3), 1.0);
    assert_eq!(native_tda_peak_multiplier(5), 1.0);

    let native_cfg = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        folds: 3,
        ..Default::default()
    };
    let native_mult = matrix_peak_multiplier(&native_cfg, false);
    assert_eq!(native_mult, 1.0);
    // 1.4417 * 1.0 = 1.4417 GiB > 1 GiB available -> refused under Auto, fits in 2 GiB,
    // while explicit Gib(2.0) also allows it.
    assert_eq!(
        matrix_ceiling_exceeded(bytes, native_mult, Auto, gib(1)),
        Some((1.0, true))
    );
    assert_eq!(
        matrix_ceiling_exceeded(bytes, native_mult, Auto, gib(2)),
        None
    );
    assert_eq!(
        matrix_ceiling_exceeded(bytes, native_mult, Gib(2.0), gib(1)),
        None
    );

    // Entrapment with Python + matched entrapment rows -> 1.0x (streams 65k-row chunks via
    // BatchWriter and drops FeatureMatrix before spawning Python; strict skips FeatureMatrix).
    let ent_gbm = RescoreConfig {
        classifier: RescorerKind::Entrapment,
        entrapment_marker: Some("_HUMAN".to_string()),
        python: Some("python".to_string()),
        folds: 3,
        ..Default::default()
    };
    assert_eq!(matrix_peak_multiplier(&ent_gbm, true), 1.0);
    // 1.4417 * 1.0 = 1.4417 GiB > 1 GiB available, fits in 2 GiB.
    assert_eq!(
        matrix_ceiling_exceeded(bytes, 1.0, Auto, gib(1)),
        Some((1.0, true))
    );
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0, Auto, gib(2)), None);

    // Entrapment without Python -> native linear entrapment -> 1.0x.
    let ent_native = RescoreConfig {
        python: None,
        ..ent_gbm.clone()
    };
    assert_eq!(matrix_peak_multiplier(&ent_native, true), 1.0);

    // Entrapment with no matched rows: strict bails (1.0x), non-strict falls back to native (1.0x).
    assert_eq!(matrix_peak_multiplier(&ent_gbm, false), 1.0);
    let ent_nonstrict = RescoreConfig {
        strict: false,
        ..ent_gbm
    };
    assert_eq!(matrix_peak_multiplier(&ent_nonstrict, false), 1.0);

    // Mokapot / NnTorch when !stream_to_handoff:
    let sidecar_nonstrict = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: false,
        python: Some("python".to_string()),
        folds: 3,
        ..Default::default()
    };
    assert_eq!(matrix_peak_multiplier(&sidecar_nonstrict, false), 1.0);
    let sidecar_nopy_nonstrict = RescoreConfig {
        python: None,
        ..sidecar_nonstrict
    };
    assert_eq!(matrix_peak_multiplier(&sidecar_nopy_nonstrict, false), 1.0);
}
