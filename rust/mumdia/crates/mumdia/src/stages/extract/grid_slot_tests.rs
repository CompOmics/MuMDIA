use super::{im_matched_slots, two_slot_share, GridWindow, TWO_SLOT_MIN_SHARE};

/// Two slots of one m/z range at 1/K0 0.5-0.75 and 1.25-1.75 (a diaPASEF layout that
/// splits a range over two frames; bounds exact in f32), plus a slot without 1/K0 bounds.
const SLOTS: [Option<(f32, f32)>; 3] = [Some((0.5, 0.75)), Some((1.25, 1.75)), None];

#[test]
fn keeps_the_slots_the_1k0_interval_overlaps() {
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 0.6, 0.7), vec![0]);
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 1.5, 1.5), vec![1]);
    // A window over both slots keeps both, in their order.
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 0.7, 1.3), vec![0, 1]);
}

#[test]
fn falls_back_to_the_nearest_slot() {
    // Between the slots, nearer the first; exactly between them, both stay.
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 0.875, 0.875), vec![0]);
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 1.0, 1.0), vec![0, 1]);
    // Above every slot.
    assert_eq!(im_matched_slots(&[0, 1], &SLOTS, 1.875, 2.0), vec![1]);
}

#[test]
fn a_slot_without_bounds_always_stays() {
    assert_eq!(im_matched_slots(&[0, 1, 2], &SLOTS, 0.6, 0.7), vec![0, 2]);
    assert_eq!(im_matched_slots(&[2], &SLOTS, 0.6, 0.7), vec![2]);
    assert!(im_matched_slots(&[], &SLOTS, 0.6, 0.7).is_empty());
}

/// Ten 25-m/z windows from 400 m/z, each overlapping the next by `overlap`, `slots` times.
fn scheme(overlap: f64, slots: usize) -> Vec<GridWindow> {
    (0..10)
        .flat_map(|k| {
            let lo = 400.0 + 25.0 * k as f64;
            vec![(lo, lo + 25.0 + overlap, Vec::new()); slots]
        })
        .collect()
}

#[test]
fn only_a_two_slot_method_reaches_the_automatic_threshold() {
    assert_eq!(two_slot_share(&[]), 0.0);
    assert_eq!(two_slot_share(&scheme(0.0, 1)), 0.0);
    assert!(two_slot_share(&scheme(1.0, 1)) < 0.05);
    assert_eq!(two_slot_share(&scheme(0.0, 2)), 1.0);
    assert!(two_slot_share(&scheme(1.0, 2)) >= TWO_SLOT_MIN_SHARE);
}
