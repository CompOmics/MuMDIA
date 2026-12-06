use super::MassOffset;

#[test]
fn scalar_and_grid_interpolation() {
    // Scalar offset: constant factor regardless of m/z.
    let s = MassOffset {
        scalar_ppm: 5.0,
        grid_mz: vec![],
        grid_ppm: vec![],
    };
    assert!((s.factor_at(500.0) - (1.0 + 5e-6)).abs() < 1e-12);
    // Grid: linear interpolation between points, clamped past the ends.
    let g = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: vec![200.0, 400.0, 600.0],
        grid_ppm: vec![2.0, 4.0, 0.0],
    };
    assert!((g.factor_at(300.0) - (1.0 + 3e-6)).abs() < 1e-12); // 200->400: 2->4, mid = 3
    assert!((g.factor_at(400.0) - (1.0 + 4e-6)).abs() < 1e-12); // exact grid point
    assert!((g.factor_at(100.0) - (1.0 + 2e-6)).abs() < 1e-12); // clamp low
    assert!((g.factor_at(900.0) - 1.0).abs() < 1e-12); // clamp high (ppm 0)
}
