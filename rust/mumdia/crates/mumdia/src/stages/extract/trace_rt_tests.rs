use super::trace_rt;

/// Under a trace pad, a point outside the window never rounds into the f32 window the
/// features stage cuts back to, and a point inside always does; without a pad every point
/// is its plain f32 value.
#[test]
fn pad_points_stay_outside_the_f32_window() {
    let (lo, hi) = (658.011151_f64, 667.565473_f64);
    let span = |v: f32| crate::chromatograms::window_span(&[v], lo, hi).len() == 1;
    // just outside each bound, within f32 rounding of it
    for t in [lo - 1e-9, hi + 1e-9] {
        assert!(t as f32 == lo as f32 || t as f32 == hi as f32, "{t}");
        assert!(
            !span(trace_rt(t, lo, hi, true)),
            "pad point {t} read as inside"
        );
        assert!(
            span(trace_rt(t, lo, hi, false)),
            "unpadded value of {t} changed"
        );
        assert!((trace_rt(t, lo, hi, true) as f64 - t).abs() < 2e-4);
    }
    // bounds that are exact f32 values, with points a few microseconds outside
    let (lo2, hi2) = (658.0_f64, 667.5_f64);
    for t in [lo2 - 4e-6, hi2 + 4e-6] {
        assert!(t as f32 == lo2 as f32 || t as f32 == hi2 as f32, "{t}");
        let v = trace_rt(t, lo2, hi2, true);
        assert!(
            crate::chromatograms::window_span(&[v], lo2, hi2).is_empty(),
            "{t}"
        );
    }
    // inside, at and near the bounds, and well outside
    for t in [lo, lo + 1e-9, 662.0, hi - 1e-9, hi] {
        assert!(span(trace_rt(t, lo, hi, true)), "in-window point {t} cut");
        assert_eq!(trace_rt(t, lo, hi, true), t as f32);
    }
    for t in [lo - 1.6, hi + 1.6] {
        assert_eq!(trace_rt(t, lo, hi, true), t as f32);
    }
    // unbounded windows
    assert_eq!(trace_rt(5.0, f64::NEG_INFINITY, f64::INFINITY, true), 5.0);
}
