use super::*;

#[test]
fn the_ceiling_is_judged_on_the_f32_matrix_before_allocation() {
    // 1,000,000 PSMs x 387 features: 1.548 GB as f32. The old estimate
    // (8 bytes + a 24-byte spine per PSM) was 3.12 GB, so a 2 GiB ceiling used to
    // refuse a matrix that fits with room to spare.
    let bytes = feature_matrix_bytes(1_000_000, 387).unwrap();
    assert_eq!(bytes, 1_548_000_000);
    assert_eq!(matrix_ceiling_exceeded(bytes, 2.0), None);
    assert_eq!(matrix_ceiling_exceeded(bytes, 1.0), Some(1.0));
    // 0 disables the ceiling; an overflowing product is refused rather than wrapped.
    assert_eq!(matrix_ceiling_exceeded(bytes, 0.0), None);
    assert_eq!(feature_matrix_bytes(usize::MAX, 2), None);
}
