//! RT calibration models (docs/08_rt_im_train.md): a LOESS local-linear smoother
//! with a least-squares linear fallback. Maps predicted iRT (arbitrary units) to
//! observed RT (seconds) for this run.

use rayon::prelude::*;

/// Ordinary least-squares line y = slope*x + intercept.
pub fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if n < 2.0 {
        // Degenerate: constant map to the mean observed value.
        let mean = if ys.is_empty() {
            0.0
        } else {
            ys.iter().sum::<f64>() / ys.len() as f64
        };
        return (0.0, mean);
    }
    let sx: f64 = xs.iter().sum();
    let sy: f64 = ys.iter().sum();
    let sxx: f64 = xs.iter().map(|x| x * x).sum();
    let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| x * y).sum();
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return (0.0, sy / n);
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    (slope, intercept)
}

/// Which anchors lie inside the x-domain fences `[Q1 - 3 IQR, Q3 + 3 IQR]` of `xs`, the
/// anchors' predicted iRT (`rt_im_train.anchor_x_filter`).
///
/// A few anchors with an absurd predicted iRT stretch the LOESS grid, which spans the
/// smallest to the largest x, until the whole gradient sits in one or two grid cells, and
/// the curve inside the gradient becomes a straight line between them (a multi-head refit
/// on 58k anchors produced 11 at |iRT| up to 3.7e5 s and moved the curve by 51 s). Robust
/// reweighting does not help: it reweights residuals, not the grid's x range
/// ([`Loess::fit_robust`]). The quartile fences break down only when a quarter of the
/// anchors on one side are outliers, where fixed percentiles such as p0.5 and p99.5 break
/// down at 0.5% contamination per side. Fewer than four anchors, a non-finite quartile or
/// an IQR of zero keep every anchor; a non-finite x is never kept.
pub fn x_domain_inliers(xs: &[f64]) -> Vec<bool> {
    // "Every anchor" is every FINITE one: the two early returns kept a NaN or infinite x,
    // against the last sentence above, and the LOESS grid was then fitted on it.
    let finite = || xs.iter().map(|x| x.is_finite()).collect();
    let n = xs.len();
    if n < 4 {
        return finite();
    }
    let (q1, q3) = (percentile(xs, 0.25), percentile(xs, 0.75));
    let iqr = q3 - q1;
    if !(q1.is_finite() && q3.is_finite() && iqr > 0.0) {
        return finite();
    }
    let (lo, hi) = (q1 - 3.0 * iqr, q3 + 3.0 * iqr);
    xs.iter().map(|x| (lo..=hi).contains(x)).collect()
}

/// A LOESS smoother evaluated on a precomputed grid for fast bulk application.
///
/// Outside the training range the smoother continues the local fit at the nearest
/// boundary: the value at the boundary grid point and the slope of the local line
/// fitted there. It used to switch to the global least-squares line the moment `x`
/// left the grid, and the two models need not agree at the boundary: on
/// `y = 200 + 10 x^2` over `x in [0, 9.9]` (span 0.3) the prediction jumped from
/// 193.4 at `x = 1e-6` to 38.3 at `x = 0`, and from 1173.5 to 1018.4 at the top,
/// discontinuities of about 155 s in retention-time units that misplaced
/// gradient-edge peptides relative to a narrow extraction window (docs/29 #10).
pub struct Loess {
    grid_x: Vec<f64>,
    grid_y: Vec<f64>,
    /// Extrapolation slope below the first and above the last grid point; the boundary
    /// grid VALUE plus this slope keeps `predict` continuous at both ends.
    ///
    /// The secant of the fitted curve over its end decile, not the pointwise local slope
    /// at the boundary. The pointwise slope comes from the one place where the tricubic
    /// window is one-sided and the anchors are sparsest, so it is the noisiest number the
    /// fit produces, unbounded, and free to be negative: on 55 anchors with 120 s of
    /// scatter it ranged 6.9 to 28.4 against a global slope near 24, and a peptidoform
    /// one iRT decade outside the anchors landed 1077 s from where the previous global
    /// line put it, against an `w_rt` near 180 s (docs/31 F7). A negative slope inverts
    /// the iRT-to-RT map, which the global line it replaced could not do. The secant
    /// averages the same curve over many grid points, and the clamp below keeps the
    /// result monotone and within a factor of the global least-squares slope.
    lo_slope: f64,
    hi_slope: f64,
}

impl Loess {
    /// Fit a LOESS model. `span` is the fraction of points in each local fit.
    /// `grid_n` is the number of grid points for later interpolation.
    pub fn fit(xs: &[f64], ys: &[f64], span: f64, grid_n: usize) -> Loess {
        Loess::fit_robust(xs, ys, span, grid_n, 0)
    }

    /// [`Loess::fit`] with `iters` robustness iterations (Cleveland 1979): after each fit
    /// every anchor is reweighted by the bisquare of its residual over six median absolute
    /// residuals, so a few gross outliers (false anchors) cannot pull the curve. 0 is
    /// exactly [`Loess::fit`].
    pub fn fit_robust(xs: &[f64], ys: &[f64], span: f64, grid_n: usize, iters: usize) -> Loess {
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
        let sx: Vec<f64> = idx.iter().map(|&i| xs[i]).collect();
        Self::fit_robust_presorted(xs, ys, &idx, &sx, span, grid_n, iters)
    }

    /// [`Loess::fit_robust`] reusing precomputed `idx` (stable sort order of `xs` by
    /// `total_cmp`) and `sx` (`idx.iter().map(|&i| xs[i])`). `linear_fit(xs, ys)` still runs
    /// in original `xs`/`ys` order so every floating-point sum is bit-identical.
    pub(crate) fn fit_robust_presorted(
        xs: &[f64],
        ys: &[f64],
        idx: &[usize],
        sx: &[f64],
        span: f64,
        grid_n: usize,
        iters: usize,
    ) -> Loess {
        debug_assert_eq!(idx.len(), xs.len());
        debug_assert_eq!(sx.len(), xs.len());
        let (slope, intercept) = linear_fit(xs, ys);
        let sy: Vec<f64> = idx.iter().map(|&i| ys[i]).collect();
        let n = sx.len();
        let gn = grid_n.max(2);
        if n < 4 {
            // too few points: grid is just the linear line
            let (lo, hi) = (
                sx.first().cloned().unwrap_or(0.0),
                sx.last().cloned().unwrap_or(1.0),
            );
            let grid_x: Vec<f64> = (0..gn)
                .map(|k| lo + (hi - lo) * k as f64 / (gn - 1) as f64)
                .collect();
            let grid_y: Vec<f64> = grid_x.iter().map(|&x| slope * x + intercept).collect();
            return Loess {
                grid_x,
                grid_y,
                lo_slope: slope,
                hi_slope: slope,
            };
        }
        let k = ((span * n as f64).ceil() as usize).clamp(3, n);
        let mut rw = vec![1.0f64; n];
        // Contiguous runs sharing identical `sx[i].to_bits()` (including -0.0 vs +0.0)
        // produce bit-identical `local_linear_w` fits, so evaluate each run once.
        let uniq_starts: Vec<usize> = if iters > 0 {
            let mut u = Vec::with_capacity(n + 1);
            for i in 0..n {
                if i == 0 || sx[i].to_bits() != sx[i - 1].to_bits() {
                    u.push(i);
                }
            }
            u.push(n);
            u
        } else {
            Vec::new()
        };
        let mut resid = if iters > 0 {
            vec![0.0f64; n]
        } else {
            Vec::new()
        };
        for _ in 0..iters {
            let n_uniq = uniq_starts.len() - 1;
            let yhats: Vec<f64> = (0..n_uniq)
                .into_par_iter()
                .map(|u| {
                    let a = uniq_starts[u];
                    local_linear_w(sx, &sy, Some(&rw), sx[a], k, slope, intercept)
                })
                .collect();
            for (u, &yhat) in yhats.iter().enumerate() {
                let a = uniq_starts[u];
                let b = uniq_starts[u + 1];
                for q in a..b {
                    resid[q] = sy[q] - yhat;
                }
            }
            let abs: Vec<f64> = resid.iter().map(|r| r.abs()).collect();
            let s = percentile(&abs, 0.5);
            if !(s.is_finite() && s > 0.0) {
                break;
            }
            for (w, r) in rw.iter_mut().zip(&resid) {
                let u = r / (6.0 * s);
                *w = if u.abs() < 1.0 {
                    (1.0 - u * u).powi(2)
                } else {
                    0.0
                };
            }
        }
        // No weights at all without iterations: the plain fit.
        let rw = (iters > 0).then_some(&rw[..]);
        let (lo, hi) = (sx[0], sx[n - 1]);
        let grid_x: Vec<f64> = (0..gn)
            .map(|g| lo + (hi - lo) * g as f64 / (gn - 1) as f64)
            .collect();
        let grid_y: Vec<f64> = grid_x
            .par_iter()
            .map(|&x| local_linear_w(sx, &sy, rw, x, k, slope, intercept))
            .collect();
        let (lo_slope, hi_slope) = boundary_slopes(&grid_x, &grid_y, slope);
        Loess {
            grid_x,
            grid_y,
            lo_slope,
            hi_slope,
        }
    }

    /// Predict at x by linear interpolation over the grid. Outside the training range
    /// the local fit at the nearest boundary is continued (its value there and its
    /// slope), so the prediction is continuous across the boundary; see the type's
    /// documentation for what the previous global-line switch did.
    pub fn predict(&self, x: f64) -> f64 {
        // NaN in, NaN out. With x = NaN both boundary comparisons are false and
        // `partition_point` returns 0, so the interpolation below indexed `grid_x[-1]`:
        // a panic in debug and an out-of-bounds read in release, reachable from one
        // library row whose `predicted_irt` is null, because the parquet reader maps a
        // null f32 to NaN (docs/31 F4). Callers treat a NaN prediction as "no
        // calibration for this row", which is the documented recall-safe sentinel.
        if !x.is_finite() {
            return f64::NAN;
        }
        let g = &self.grid_x;
        if x <= g[0] {
            return self.grid_y[0] + self.lo_slope * (x - g[0]);
        }
        let last = g.len() - 1;
        if x >= g[last] {
            return self.grid_y[last] + self.hi_slope * (x - g[last]);
        }
        let j = g.partition_point(|&gx| gx < x);
        // Between the first and the last grid point there is a cell, unless the grid is not
        // ordered numbers (one fitted on a NaN x compares false both ways above): then
        // `j` is 0 or the grid's length, and `g[j - 1]` or `g[j]` was out of bounds.
        if j == 0 || j > last {
            return f64::NAN;
        }
        let (x0, x1) = (g[j - 1], g[j]);
        let (y0, y1) = (self.grid_y[j - 1], self.grid_y[j]);
        if (x1 - x0).abs() < 1e-12 {
            return y0;
        }
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }
}

/// Extrapolation slopes for the two ends of a fitted grid.
///
/// Each is the secant of the fitted curve over its end decile, clamped to be
/// non-negative (an inverted iRT-to-RT map is never right) and, when the global
/// least-squares slope is positive, to at most four times it. Both guards exist because
/// this number multiplies a distance that has no bound: it is applied to queries outside
/// the anchor range entirely. See the field documentation on [`Loess`].
fn boundary_slopes(grid_x: &[f64], grid_y: &[f64], global_slope: f64) -> (f64, f64) {
    let n = grid_x.len();
    if n < 2 {
        return (global_slope, global_slope);
    }
    let step = (n / 10).max(1).min(n - 1);
    let secant = |a: usize, b: usize| {
        let dx = grid_x[b] - grid_x[a];
        if dx.abs() < 1e-12 {
            global_slope
        } else {
            (grid_y[b] - grid_y[a]) / dx
        }
    };
    let cap = if global_slope.is_finite() && global_slope > 0.0 {
        4.0 * global_slope
    } else {
        f64::INFINITY
    };
    let clamp = |v: f64| {
        if !v.is_finite() {
            return if global_slope.is_finite() {
                global_slope.max(0.0)
            } else {
                0.0
            };
        }
        v.clamp(0.0, cap)
    };
    (clamp(secant(0, step)), clamp(secant(n - 1 - step, n - 1)))
}

/// Weighted local linear regression at `x0` over the `k` nearest points (tricubic
/// weights, times an optional per-point robustness weight; `None` is exactly the
/// unweighted fit): the fitted value at `x0`. Falls back to the global line if degenerate.
fn local_linear_w(
    sx: &[f64],
    sy: &[f64],
    rw: Option<&[f64]>,
    x0: f64,
    k: usize,
    slope: f64,
    intercept: f64,
) -> f64 {
    let n = sx.len();
    let k = k.min(n);
    // Find window of `k` nearest points: O(log k) binary search when all x values are
    // finite and sorted by `total_cmp`; verbatim greedy fallback for non-finite inputs.
    let (lo, hi) = if x0.is_finite() && !sx.is_empty() && sx[0].is_finite() && sx[n - 1].is_finite()
    {
        let p = sx.partition_point(|&x| x < x0);
        let left_min = k.saturating_sub(n - p);
        let left_max = k.min(p);
        let mut l_lo = left_min;
        let mut l_hi = left_max;
        while l_lo < l_hi {
            let mid = l_lo + (l_hi - l_lo) / 2;
            // `mid < left_max <= p` => `p - 1 - mid` in `0..p`.
            // `mid >= left_min >= k - (n - p)` => `p + k - 1 - mid < n`.
            let d_left = x0 - sx[p - 1 - mid];
            let d_right = sx[p + (k - 1 - mid)] - x0;
            if d_left <= d_right {
                l_lo = mid + 1;
            } else {
                l_hi = mid;
            }
        }
        (p - l_lo, p + (k - l_lo))
    } else {
        let mut lo = sx.partition_point(|&x| x < x0);
        let mut hi = lo;
        let mut count = 0;
        while count < k && (lo > 0 || hi < n) {
            let take_left = if hi >= n {
                true
            } else if lo == 0 {
                false
            } else {
                (x0 - sx[lo - 1]) <= (sx[hi] - x0)
            };
            if take_left {
                lo -= 1;
            } else {
                hi += 1;
            }
            count += 1;
        }
        (lo, hi)
    };
    let dmax = ((x0 - sx[lo]).abs())
        .max((sx[hi - 1] - x0).abs())
        .max(1e-12);
    let (mut sw, mut swx, mut swy, mut swxx, mut swxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    match rw {
        Some(r) => {
            for i in lo..hi {
                let d = (sx[i] - x0).abs() / dmax;
                let w = if d < 1.0 {
                    let t = 1.0 - d * d * d;
                    t * t * t
                } else {
                    0.0
                } * r[i];
                sw += w;
                swx += w * sx[i];
                swy += w * sy[i];
                swxx += w * sx[i] * sx[i];
                swxy += w * sx[i] * sy[i];
            }
        }
        None => {
            for i in lo..hi {
                let d = (sx[i] - x0).abs() / dmax;
                let w = if d < 1.0 {
                    let t = 1.0 - d * d * d;
                    t * t * t
                } else {
                    0.0
                };
                sw += w;
                swx += w * sx[i];
                swy += w * sy[i];
                swxx += w * sx[i] * sx[i];
                swxy += w * sx[i] * sy[i];
            }
        }
    }
    let denom = sw * swxx - swx * swx;
    if sw < 1e-12 || denom.abs() < 1e-12 {
        return slope * x0 + intercept;
    }
    let b = (sw * swxy - swx * swy) / denom;
    let a = (swy - b * swx) / sw;
    a + b * x0
}

/// The robust standard deviation of a normal sample per unit of its median absolute
/// deviation.
pub const MAD_TO_SIGMA: f64 = 1.4826;

/// The p-th percentile (0..1) of the values (a copy is sorted).
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let rank = (p.clamp(0.0, 1.0) * (v.len() as f64 - 1.0)).round() as usize;
    v[rank]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_recovers_line() {
        let xs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 3.0 * x + 5.0).collect();
        let (s, b) = linear_fit(&xs, &ys);
        assert!((s - 3.0).abs() < 1e-6 && (b - 5.0).abs() < 1e-6);
    }

    #[test]
    fn loess_tracks_nonlinear() {
        let xs: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x * x).collect();
        let lo = Loess::fit(&xs, &ys, 0.3, 50);
        // near x=5, y should be ~25
        assert!((lo.predict(5.0) - 25.0).abs() < 2.0, "{}", lo.predict(5.0));
    }

    #[test]
    fn loess_is_continuous_at_both_training_boundaries() {
        // The docs/29 #10 reproduction: a curved map whose global line disagrees with
        // the local fit at both ends. The old predictor jumped by about 155 at each
        // boundary; the continued local fit must not.
        let xs: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 200.0 + 10.0 * x * x).collect();
        let lo = Loess::fit(&xs, &ys, 0.3, 50);
        let eps = 1e-6;
        let (a0, a1) = (lo.predict(0.0), lo.predict(eps));
        assert!((a0 - a1).abs() < 1e-3, "lower boundary jump: {a0} vs {a1}");
        let (b0, b1) = (lo.predict(9.9), lo.predict(9.9 - eps));
        assert!((b0 - b1).abs() < 1e-3, "upper boundary jump: {b0} vs {b1}");
        // Extrapolation follows the LOCAL slope, not the global line's (99 here): the
        // curve is nearly flat at the low end and steep (about 200) at the high end.
        let low_step = lo.predict(0.0) - lo.predict(-1.0);
        assert!(
            (0.0..50.0).contains(&low_step),
            "low-end extrapolation should be nearly flat, got a step of {low_step}"
        );
        let high_step = lo.predict(10.9) - lo.predict(9.9);
        assert!(
            high_step > 120.0,
            "high-end extrapolation should follow the steep local slope, got {high_step}"
        );
        // Far from the data the extrapolation is a line through the boundary value.
        assert!(
            (lo.predict(-2.0) - (lo.predict(0.0) - 2.0 * low_step)).abs() < 1e-9,
            "extrapolation must be linear in x"
        );
    }

    #[test]
    fn a_nan_query_returns_nan_instead_of_indexing_out_of_bounds() {
        // docs/31 F4: one library row with a null predicted_irt reaches this as NaN.
        let xs: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        let lo = Loess::fit(&xs, &ys, 0.3, 20);
        assert!(lo.predict(f64::NAN).is_nan());
        assert!(lo.predict(f64::INFINITY).is_nan());
        assert!(lo.predict(f64::NEG_INFINITY).is_nan());
        // A degenerate fit takes the linear path and must not panic either.
        let tiny = Loess::fit(&[1.0, 2.0], &[1.0, 2.0], 0.5, 2);
        assert!(tiny.predict(f64::NAN).is_nan());
    }

    #[test]
    fn boundary_extrapolation_stays_monotone_and_bounded_under_noise() {
        // docs/31 F7: the pointwise boundary slope came from the sparsest, most one-sided
        // local window in the fit. On noisy anchors it was free to be negative (inverting
        // the iRT-to-RT map) or several times the global slope, and it multiplies a
        // distance that is unbounded because it applies outside the anchor range.
        // Deterministic pseudo-noise so the assertion is reproducible.
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut noise = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 1.0) * 120.0
        };
        let xs: Vec<f64> = (0..55).map(|i| i as f64 * 2.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 500.0 + 24.0 * x + noise()).collect();
        let lo = Loess::fit(&xs, &ys, 0.3, 200);
        let (slope, intercept) = linear_fit(&xs, &ys);
        for s in [lo.lo_slope, lo.hi_slope] {
            assert!(s >= 0.0, "an inverted extrapolation slope: {s}");
            assert!(
                s <= 4.0 * slope,
                "an unbounded extrapolation slope: {s} vs {slope}"
            );
        }
        // Monotone outside the range, and continuous at both ends.
        let x0 = xs[0];
        let xn = xs[xs.len() - 1];
        assert!(lo.predict(x0 - 30.0) <= lo.predict(x0));
        assert!(lo.predict(xn + 30.0) >= lo.predict(xn));
        assert!((lo.predict(x0) - lo.predict(x0 + 1e-6)).abs() < 1.0);
        assert!((lo.predict(xn) - lo.predict(xn - 1e-6)).abs() < 1.0);
        // And the error one decade outside the anchors stays within a search window.
        let far = lo.predict(x0 - 30.0);
        let linear = slope * (x0 - 30.0) + intercept;
        assert!(
            (far - linear).abs() < 600.0,
            "extrapolation {far} is implausibly far from the global line {linear}"
        );
    }

    #[test]
    fn percentile_basic() {
        let v: Vec<f64> = (0..=100).map(|i| i as f64).collect();
        assert!((percentile(&v, 0.95) - 95.0).abs() < 1.0);
    }

    #[test]
    fn robust_loess_ignores_a_few_gross_outliers() {
        // y = 2x + noise in [-1, 1] on 200 points, with five points 80 above the line in
        // the middle (noise-free data would give a zero median residual, which stops the
        // reweighting by design)
        let xs: Vec<f64> = (0..200).map(|i| i as f64).collect();
        let mut ys: Vec<f64> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| 2.0 * x + ((i * 37 % 21) as f64 - 10.0) / 10.0)
            .collect();
        for i in [95, 97, 99, 101, 103] {
            ys[i] += 80.0;
        }
        let plain = Loess::fit(&xs, &ys, 0.3, 200);
        let robust = Loess::fit_robust(&xs, &ys, 0.3, 200, 2);
        assert!((plain.predict(100.0) - 200.0).abs() > 3.0);
        assert!((robust.predict(100.0) - 200.0).abs() < 0.5);
    }

    /// 2000 anchors on a curved 2000-3500 s gradient (a straight line survives any grid)
    /// and three whose predicted iRT is absurd, as a multi-head refit produced on a HYE
    /// diaPASEF run.
    fn extreme_x_fixture() -> (Vec<f64>, Vec<f64>) {
        let mut xs: Vec<f64> = (0..2000).map(|i| 2000.0 + 0.75 * i as f64).collect();
        let mut ys: Vec<f64> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| curved(*x) + ((i * 7919) % 11) as f64 - 5.0)
            .collect();
        xs.extend([-170_000.0, 375_000.0, 90_000.0]);
        ys.extend([2500.0, 3400.0, 3000.0]);
        (xs, ys)
    }

    fn curved(x: f64) -> f64 {
        2000.0 + (x - 2000.0).powi(2) / 1500.0
    }

    #[test]
    fn the_x_domain_fences_drop_extreme_x_anchors_that_break_the_grid() {
        let (xs, ys) = extreme_x_fixture();
        // The plain fit is distorted inside the gradient by the grid stretch.
        let plain = Loess::fit(&xs, &ys, 0.3, 200);
        assert!((plain.predict(2750.0) - curved(2750.0)).abs() > 20.0);
        let keep = x_domain_inliers(&xs);
        assert_eq!(keep.iter().filter(|k| !**k).count(), 3);
        assert!(keep[..2000].iter().all(|k| *k));
        let (kx, ky): (Vec<f64>, Vec<f64>) = xs
            .iter()
            .zip(&ys)
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|((x, y), _)| (*x, *y))
            .unzip();
        // The filtered fit is the fit on the clean anchors, and close to the curve.
        let filtered = Loess::fit(&kx, &ky, 0.3, 200);
        let clean = Loess::fit(&xs[..2000], &ys[..2000], 0.3, 200);
        assert_eq!(
            filtered.predict(2750.0).to_bits(),
            clean.predict(2750.0).to_bits()
        );
        assert!((filtered.predict(2750.0) - curved(2750.0)).abs() < 15.0);
        // Clean anchors are all kept.
        assert!(x_domain_inliers(&xs[..2000]).iter().all(|k| *k));
        // Degenerate inputs keep everything.
        assert_eq!(x_domain_inliers(&[1.0, 2.0, 1e9]), vec![true; 3]);
        assert_eq!(x_domain_inliers(&[5.0; 10]), vec![true; 10]);
        // A non-finite x is never kept, in the two cases that keep every anchor as well.
        assert_eq!(
            x_domain_inliers(&[1.0, f64::NAN, f64::INFINITY]),
            vec![true, false, false]
        );
        assert_eq!(
            x_domain_inliers(&[5.0, 5.0, f64::NEG_INFINITY, 5.0, 5.0, f64::NAN, 5.0]),
            vec![true, true, false, true, true, false, true]
        );
        // And a grid fitted on a NaN has no cell to interpolate in: NaN, not a panic.
        let l = Loess::fit(&[f64::NAN, 1.0, 2.0], &[1.0, 2.0, 3.0], 0.5, 10);
        assert!(l.predict(1.5).is_nan());
        let l = Loess::fit(
            &[1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            0.5,
            10,
        );
        assert!(l.predict(3.0).is_nan());
    }

    /// Why the filter is not a robustness iteration: bisquare weights act on residuals, and
    /// the grid still spans the absurd x, so the same fixture fitted with `fit_robust` stays
    /// as distorted inside the gradient as the plain fit.
    #[test]
    fn bisquare_weights_do_not_stop_the_grid_stretch() {
        let (xs, ys) = extreme_x_fixture();
        for iters in [1, 2, 4] {
            let robust = Loess::fit_robust(&xs, &ys, 0.3, 200, iters);
            assert!(
                (robust.predict(2750.0) - curved(2750.0)).abs() > 20.0,
                "{iters} iterations: {}",
                robust.predict(2750.0)
            );
        }
    }

    /// 5% of the anchors far out on each side, where p0.5 / p99.5 fences have long broken
    /// down, is still removed; the quartile fences break down only at a quarter per side.
    #[test]
    fn the_quartile_fences_tolerate_contamination_that_breaks_fixed_percentiles() {
        let mut xs: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        xs.extend((0..50).map(|i| -1e6 - i as f64));
        xs.extend((0..50).map(|i| 1e6 + i as f64));
        let keep = x_domain_inliers(&xs);
        assert!(keep[..1000].iter().all(|k| *k));
        assert!(keep[1000..].iter().all(|k| !*k));
    }

    /// Verbatim greedy reference matching the pre-optimization `local_linear_w` window search.
    fn local_linear_w_greedy_ref(
        sx: &[f64],
        sy: &[f64],
        rw: Option<&[f64]>,
        x0: f64,
        k: usize,
        slope: f64,
        intercept: f64,
    ) -> f64 {
        let n = sx.len();
        let mut lo = sx.partition_point(|&x| x < x0);
        let mut hi = lo;
        let mut count = 0;
        while count < k && (lo > 0 || hi < n) {
            let take_left = if hi >= n {
                true
            } else if lo == 0 {
                false
            } else {
                (x0 - sx[lo - 1]) <= (sx[hi] - x0)
            };
            if take_left {
                lo -= 1;
            } else {
                hi += 1;
            }
            count += 1;
        }
        let dmax = ((x0 - sx[lo]).abs())
            .max((sx[hi - 1] - x0).abs())
            .max(1e-12);
        let (mut sw, mut swx, mut swy, mut swxx, mut swxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in lo..hi {
            let d = (sx[i] - x0).abs() / dmax;
            let w = if d < 1.0 {
                let t = 1.0 - d * d * d;
                t * t * t
            } else {
                0.0
            };
            let w = match rw {
                Some(r) => w * r[i],
                None => w,
            };
            sw += w;
            swx += w * sx[i];
            swy += w * sy[i];
            swxx += w * sx[i] * sx[i];
            swxy += w * sx[i] * sy[i];
        }
        let denom = sw * swxx - swx * swx;
        if sw < 1e-12 || denom.abs() < 1e-12 {
            return slope * x0 + intercept;
        }
        let b = (sw * swxy - swx * swy) / denom;
        let a = (swy - b * swx) / sw;
        a + b * x0
    }

    /// Reference `Loess::fit_robust` without duplicate-`x` deduplication.
    fn fit_robust_no_dedup_ref(
        xs: &[f64],
        ys: &[f64],
        span: f64,
        grid_n: usize,
        iters: usize,
    ) -> Loess {
        let (slope, intercept) = linear_fit(xs, ys);
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
        let sx: Vec<f64> = idx.iter().map(|&i| xs[i]).collect();
        let sy: Vec<f64> = idx.iter().map(|&i| ys[i]).collect();
        let n = sx.len();
        let gn = grid_n.max(2);
        if n < 4 {
            let (lo, hi) = (
                sx.first().cloned().unwrap_or(0.0),
                sx.last().cloned().unwrap_or(1.0),
            );
            let grid_x: Vec<f64> = (0..gn)
                .map(|k| lo + (hi - lo) * k as f64 / (gn - 1) as f64)
                .collect();
            let grid_y: Vec<f64> = grid_x.iter().map(|&x| slope * x + intercept).collect();
            return Loess {
                grid_x,
                grid_y,
                lo_slope: slope,
                hi_slope: slope,
            };
        }
        let k = ((span * n as f64).ceil() as usize).clamp(3, n);
        let mut rw = vec![1.0f64; n];
        for _ in 0..iters {
            let resid: Vec<f64> = (0..n)
                .map(|i| {
                    sy[i]
                        - local_linear_w_greedy_ref(&sx, &sy, Some(&rw), sx[i], k, slope, intercept)
                })
                .collect();
            let abs: Vec<f64> = resid.iter().map(|r| r.abs()).collect();
            let s = percentile(&abs, 0.5);
            if !(s.is_finite() && s > 0.0) {
                break;
            }
            for (w, r) in rw.iter_mut().zip(&resid) {
                let u = r / (6.0 * s);
                *w = if u.abs() < 1.0 {
                    (1.0 - u * u).powi(2)
                } else {
                    0.0
                };
            }
        }
        let rw = (iters > 0).then_some(&rw[..]);
        let (lo, hi) = (sx[0], sx[n - 1]);
        let grid_x: Vec<f64> = (0..gn)
            .map(|g| lo + (hi - lo) * g as f64 / (gn - 1) as f64)
            .collect();
        let grid_y: Vec<f64> = grid_x
            .iter()
            .map(|&x| local_linear_w_greedy_ref(&sx, &sy, rw, x, k, slope, intercept))
            .collect();
        let (lo_slope, hi_slope) = boundary_slopes(&grid_x, &grid_y, slope);
        Loess {
            grid_x,
            grid_y,
            lo_slope,
            hi_slope,
        }
    }

    #[test]
    fn local_linear_w_binary_search_and_dedup_match_greedy_reference_bits() {
        // Explicit edge cases: p == 0, p == n, k == n, duplicates, equidistant ties, -0.0/+0.0, NaN.
        let cases: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = vec![
            (
                vec![0.0, 1.0, 2.0, 3.0, 4.0],
                vec![1.0, 2.5, 1.5, 4.0, 3.5],
                vec![-5.0, 0.0, 1.5, 2.0, 3.0, 4.0, 10.0, f64::NAN],
            ),
            (
                vec![1.0, 1.0, 3.0, 3.0, 5.0, 5.0],
                vec![2.0, 4.0, 1.0, 6.0, 3.0, 5.0],
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            (
                vec![-1.0, -0.0, 0.0, 0.0, 1.0],
                vec![1.0, 2.0, 3.0, 4.0, 5.0],
                vec![-1.0, -0.0, 0.0, 0.5, 1.0],
            ),
            (
                vec![0.0, 1.0, 2.0, f64::INFINITY, f64::NAN],
                vec![1.0, 2.0, 3.0, 4.0, 5.0],
                vec![0.0, 1.0, 2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
            ),
        ];
        for (ci, (sx, sy, queries)) in cases.iter().enumerate() {
            let rw: Vec<f64> = (0..sx.len())
                .map(|i| 0.25 + 0.15 * (i % 5) as f64)
                .collect();
            let (slope, intercept) = linear_fit(sx, sy);
            for k in [1usize, 2, 3, sx.len()] {
                let k = k.min(sx.len());
                for &x0 in queries {
                    for weights in [None, Some(rw.as_slice())] {
                        let got = local_linear_w(sx, sy, weights, x0, k, slope, intercept);
                        let want =
                            local_linear_w_greedy_ref(sx, sy, weights, x0, k, slope, intercept);
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "case={ci} k={k} x0={x0:?} weighted={}",
                            weights.is_some()
                        );
                    }
                }
            }
        }

        // 50 deterministic randomized arrays.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..50usize {
            let n = 4 + (next_u64() as usize % 37);
            let mut sx: Vec<f64> = (0..n)
                .map(|_| {
                    let b = (next_u64() % 11) as f64;
                    if next_u64() % 7 == 0 {
                        b
                    } else {
                        b + (next_u64() % 100) as f64 * 0.01
                    }
                })
                .collect();
            sx.sort_by(|a, b| a.total_cmp(b));
            let sy: Vec<f64> = (0..n)
                .map(|_| (next_u64() % 1000) as f64 * 0.1 - 50.0)
                .collect();
            let rw: Vec<f64> = (0..n).map(|_| (next_u64() % 100) as f64 * 0.01).collect();
            let (slope, intercept) = linear_fit(&sx, &sy);
            let k = 1 + (next_u64() as usize % n);
            for qi in 0..12usize {
                let x0 = match qi {
                    0 => sx[0] - 1.5,
                    1 => sx[n - 1] + 1.5,
                    2 => sx[qi % n],
                    _ => (next_u64() % 1300) as f64 * 0.01 - 1.0,
                };
                for weights in [None, Some(rw.as_slice())] {
                    let got = local_linear_w(&sx, &sy, weights, x0, k, slope, intercept);
                    let want =
                        local_linear_w_greedy_ref(&sx, &sy, weights, x0, k, slope, intercept);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "trial={trial} qi={qi} k={k} x0={x0}"
                    );
                }
            }
        }

        // Duplicate-`sx.to_bits()` dedup (including -0.0/+0.0 and gross outliers).
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for group in 0..25usize {
            let x = if group == 12 {
                -0.0
            } else {
                group as f64 * 2.0
            };
            for rep in 0..6usize {
                xs.push(if group == 12 && rep >= 3 { 0.0 } else { x });
                let mut y = 10.0 + 1.5 * x + ((group * 17 + rep * 7) % 11) as f64 * 0.2;
                if group == 10 && rep == 2 || group == 18 && rep == 5 {
                    y += 90.0;
                }
                ys.push(y);
            }
        }
        // Unsorted input order exercises `linear_fit` on original order and `idx` permutation.
        xs.reverse();
        ys.reverse();
        for iters in [0usize, 1, 2, 3] {
            let got = Loess::fit_robust(&xs, &ys, 0.3, 50, iters);
            let want = fit_robust_no_dedup_ref(&xs, &ys, 0.3, 50, iters);
            assert_eq!(got.grid_x.len(), want.grid_x.len());
            for (g, w) in got.grid_x.iter().zip(&want.grid_x) {
                assert_eq!(g.to_bits(), w.to_bits(), "grid_x iters={iters}");
            }
            for (g, w) in got.grid_y.iter().zip(&want.grid_y) {
                assert_eq!(g.to_bits(), w.to_bits(), "grid_y iters={iters}");
            }
            assert_eq!(got.lo_slope.to_bits(), want.lo_slope.to_bits());
            assert_eq!(got.hi_slope.to_bits(), want.hi_slope.to_bits());
        }
    }
}
