use super::{FragSet, FRAG_SET_BITS};

/// The bitmask replaces "collect every hit's ordinal, sort, dedup", so it has to
/// produce that vector, and its length, for any input.
#[test]
fn reproduces_sort_and_dedup() {
    for &case in &[
        &[][..],
        &[0][..],
        &[7, 7, 7][..],
        &[5, 1, 9, 1, 63, 64, 0, 9][..],
        &[511, 510, 0, 1, 64, 65, 128, FRAG_SET_BITS as u16 - 1][..],
    ] {
        let mut set = FragSet::default();
        for &f in case {
            set.insert(f);
        }
        let mut reference: Vec<u16> = case.to_vec();
        reference.sort_unstable();
        reference.dedup();
        assert_eq!(set.len(), reference.len(), "{case:?}");
        assert_eq!(set.to_vec(), reference, "{case:?}");
        for f in 0..600u16 {
            assert_eq!(set.contains(f), reference.contains(&f), "{case:?} frag {f}");
        }
    }
}

/// Ordinals past the inline mask spill to a sorted vector rather than panicking, and
/// the two halves still read back as one ascending set.
#[test]
fn ordinals_past_the_mask_spill_in_order() {
    let case: Vec<u16> = vec![900, 3, 512, 900, 1200, 511, 512];
    let mut set = FragSet::default();
    for &f in &case {
        set.insert(f);
    }
    let mut reference = case.clone();
    reference.sort_unstable();
    reference.dedup();
    assert_eq!(set.to_vec(), reference);
    assert_eq!(set.len(), reference.len());
    assert!(set.contains(1200) && set.contains(3) && !set.contains(4));
}
