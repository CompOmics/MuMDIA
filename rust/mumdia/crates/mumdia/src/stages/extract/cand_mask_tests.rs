use super::CandMask;

/// The allowlist bitset must answer exactly what the `HashSet<u32>` answered for every
/// id the probe can produce, which is every id in `0..ncand`.
#[test]
fn answers_the_same_as_the_hash_set() {
    let n = 1000usize;
    let ids: Vec<u32> = vec![0, 1, 63, 64, 65, 127, 128, 500, 999, 500];
    let reference: std::collections::HashSet<u32> = ids.iter().copied().collect();
    let mut mask = CandMask::new(n);
    for &c in &ids {
        mask.insert(c);
    }
    assert_eq!(
        mask.len(),
        reference.len(),
        "duplicates must not be counted"
    );
    for c in 0..n as u32 {
        assert_eq!(mask.contains(c), reference.contains(&c), "id {c}");
    }
}

/// An id past the library's candidate count cannot be asked about by the probe, so it
/// must not panic and must not be stored.
#[test]
fn ids_outside_the_library_are_absent() {
    let mut mask = CandMask::new(64);
    mask.insert(5);
    mask.insert(64);
    mask.insert(u32::MAX);
    assert_eq!(mask.len(), 1);
    assert!(mask.contains(5));
    assert!(!mask.contains(64) && !mask.contains(u32::MAX));
}

/// An empty library gives an empty mask rather than an out-of-bounds write.
#[test]
fn an_empty_library_gives_an_empty_mask() {
    let mut mask = CandMask::new(0);
    mask.insert(0);
    assert_eq!(mask.len(), 0);
    assert!(!mask.contains(0));
}
