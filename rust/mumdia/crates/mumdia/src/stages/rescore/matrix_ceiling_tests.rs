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
    assert_eq!(matrix_ceiling_exceeded(bytes, Gib(2.0), || None), None);
    assert_eq!(
        matrix_ceiling_exceeded(bytes, Gib(1.0), || None),
        Some((1.0, false))
    );
    // "auto": refused only past the memory the process can count on, never unread.
    assert_eq!(matrix_ceiling_exceeded(bytes, Auto, gib(2)), None);
    assert_eq!(
        matrix_ceiling_exceeded(bytes, Auto, gib(1)),
        Some((1.0, true))
    );
    assert_eq!(matrix_ceiling_exceeded(bytes, Auto, || None), None);
    assert_eq!(matrix_ceiling_exceeded(bytes, Off, gib(1)), None);
    // 0 disables the ceiling; an overflowing product is refused rather than wrapped.
    assert_eq!(matrix_ceiling_exceeded(bytes, Gib(0.0), gib(1)), None);
    assert_eq!(feature_matrix_bytes(usize::MAX, 2), None);
}
