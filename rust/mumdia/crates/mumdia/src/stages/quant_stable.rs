//! Stable-set cross-run normalisation (`quant.normalisation = "stable_set"`,
//! docs/12_quant_lfq_align_mbr_report_audit.md, "Cross-run normalisation").
//!
//! The estimator, on `y`, the log2 quantity of an ion (one `(peptidoform, charge)`) in a run:
//!
//! 1. Deviations. The reference of an ion in run `j` is the median over the OTHER runs of
//!    `y - s_r(rt)`, with `s_r` the current shift of run `r` at the ion's apex in that run,
//!    when the ion is quantified in at least `max(2, ceil(R / 2)) - 1` other runs. The
//!    deviation is `y_j` minus that reference, so a run never enters its own reference.
//! 2. A first pass fits every run's shift on the deviations of every ion (step 4).
//! 3. Three passes then select a stable set first. Complete ions (quantified in every run
//!    that has at least 200 quantified ions, so a blank or failed run, which step 4 never
//!    fits, does not decide which ions are complete) give the profile
//!    `D = (y - s) - mean over runs`. The most abundant half (by mean
//!    `y`), less the 5% with the largest `|D|`, gives the principal components of the run
//!    space; every composition effect of a design with `G` sample groups lies in a
//!    `G - 1`-dimensional subspace. Its dimension `k` is the number of eigenvalues above 3
//!    times their median (at least 1, at most `R - 2`), or `quant.normalisation_rank`. In
//!    that subspace a mean shift from the coordinate median (Gaussian kernel of bandwidth
//!    `sigma`, the per-element residual SD outside the subspace, cut at 4 bandwidths, 200
//!    steps) finds the largest population; the stable ions are the complete ions within
//!    `2 sigma` of it. A pass that finds fewer than 200 stable ions fits nothing and keeps
//!    the curves of the pass before it ([`StableFit::kept_earlier_curves`]).
//! 4. Per run, on the fit ions: at least 200 or the run is not shifted. The global shift
//!    is the median deviation; the curve is the median deviation of each of
//!    `min(20, n / 200)` equal-count retention-time bins at the bins' median retention
//!    time, smoothed 1/4, 1/2, 1/4 (edge bins repeat) when there are 3 or more, and
//!    interpolated linearly, constant beyond the outer bins (fewer than 2 bins: the global
//!    shift). A row without a retention time takes the global shift.
//! 5. The fitted runs' global shifts are centred on their mean.
//!
//! It reads no condition or species label; the automatic `k` needs neither, a fixed `k`
//! is the number of sample groups less one. Arithmetic follows the prototype it was
//! confirmed with (numpy's median, linear quantile and `interp`); the principal axes come
//! from a Jacobi eigendecomposition of the cross-product matrix, which agrees with the
//! prototype's SVD to rounding. Determinism: ions are indexed in a fixed order, every sort
//! has explicit tie-breakers, every reduction runs in one thread.

use super::quant_pattern::{median, quantile_sorted};

/// Passes after the first, each with a fresh stable set.
pub const ITERATIONS: usize = 3;
/// Equal-count retention-time bins per run, at most.
pub const RT_BINS: usize = 20;
/// Fit ions a run, and each bin, needs.
pub const MIN_IONS: usize = 200;
/// The share of the complete ions, by abundance from the top, that set the subspace.
const PCA_FRACTION: f64 = 0.5;
/// The profiles above this quantile of their norm are left out of the subspace fit.
const PCA_TRIM_QUANTILE: f64 = 0.95;
/// An eigenvalue above this multiple of their median counts toward the automatic `k`.
const RANK_FACTOR: f64 = 3.0;
/// The stable set is within this many `sigma` of the largest population.
const STABLE_Z: f64 = 2.0;
const MEAN_SHIFT_MAX_ITER: usize = 200;
const MEAN_SHIFT_TOL: f64 = 1e-9;
/// The kernel is cut where the squared scaled distance reaches this.
const KERNEL_CUTOFF_SQ: f64 = 16.0;

/// One run's shift curve, in log2 units: `quantity_normalised = quantity / 2^shift`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    /// The bins' median retention times, ascending; empty for a single shift.
    pub knot_rt: Vec<f64>,
    /// The smoothed bin shifts at `knot_rt`.
    pub knot_shift: Vec<f64>,
    /// The bin medians before smoothing.
    pub knot_median: Vec<f64>,
    /// Per bin: its lowest and highest retention time and its ions.
    pub knot_lo: Vec<f64>,
    pub knot_hi: Vec<f64>,
    pub knot_n: Vec<usize>,
    /// The shift of a row without a retention time, and of every row without knots.
    pub global: f64,
    /// Fit ions of the last pass, and whether the run was fitted (at least [`MIN_IONS`]).
    pub n_fit: usize,
    pub fitted: bool,
}

impl Curve {
    /// The shift at retention time `rt`, as numpy's `interp` evaluates it.
    pub fn at(&self, rt: Option<f64>) -> f64 {
        let Some(t) = rt.filter(|t| t.is_finite()) else {
            return self.global;
        };
        if self.knot_rt.is_empty() {
            return self.global;
        }
        np_interp(t, &self.knot_rt, &self.knot_shift)
    }
}

/// numpy's `interp(x, xp, fp)` for finite `x` and non-empty ascending `xp`.
fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if !r.is_nan() {
        return r;
    }
    let r = slope * (x - xp[j + 1]) + fp[j + 1];
    if r.is_nan() && fp[j] == fp[j + 1] {
        fp[j]
    } else {
        r
    }
}

/// What one pass's stable-set selection found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StableInfo {
    pub k: usize,
    pub eigenvalues: Vec<f64>,
    pub sigma: f64,
    pub n_complete: usize,
    pub n_stable: usize,
}

/// The fit: one curve per run and the stable-set selection of each pass after the first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StableFit {
    pub curves: Vec<Curve>,
    pub passes: Vec<StableInfo>,
    /// A pass after the first found fewer than [`MIN_IONS`] stable ions, too few to fit any
    /// run, and the curves of the pass before it were kept.
    pub kept_earlier_curves: bool,
}

/// The ions-by-runs layout the fit reads: `y[i * runs + j]` the log2 quantity of ion `i` in
/// run `j` (NaN when not quantified) and `rt` its apex retention time there (NaN when
/// unknown).
pub struct Matrix<'a> {
    pub y: &'a [f64],
    pub rt: &'a [f64],
    pub n_ions: usize,
    pub runs: usize,
}

/// The current shift of every (ion, run).
fn shift_matrix(m: &Matrix, curves: &[Curve]) -> Vec<f64> {
    let mut s = vec![0.0f64; m.y.len()];
    for i in 0..m.n_ions {
        for (j, c) in curves.iter().enumerate() {
            let rt = m.rt[i * m.runs + j];
            s[i * m.runs + j] = c.at(rt.is_finite().then_some(rt));
        }
    }
    s
}

/// Leave-one-out deviations and references.
fn deviations(m: &Matrix, s: &[f64], need: usize) -> (Vec<f64>, Vec<f64>) {
    let r = m.runs;
    let mut dev = vec![f64::NAN; m.y.len()];
    let mut ab = vec![f64::NAN; m.y.len()];
    let mut buf: Vec<f64> = Vec::with_capacity(r);
    for i in 0..m.n_ions {
        for j in 0..r {
            let y = m.y[i * r + j];
            if !y.is_finite() {
                continue;
            }
            buf.clear();
            for jj in 0..r {
                if jj != j {
                    let z = m.y[i * r + jj] - s[i * r + jj];
                    if z.is_finite() {
                        buf.push(z);
                    }
                }
            }
            if buf.is_empty() || buf.len() + 1 < need {
                continue;
            }
            let reference = median(&mut buf);
            dev[i * r + j] = y - reference;
            ab[i * r + j] = reference;
        }
    }
    (dev, ab)
}

/// Jacobi eigendecomposition of the symmetric `n x n` matrix `a` (row-major): eigenvalues
/// descending, with their unit eigenvectors as the columns of the returned row-major
/// matrix.
fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    for _ in 0..100 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off.sqrt() <= 1e-15 * total.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - sn * akq;
                    a[k * n + q] = sn * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - sn * aqk;
                    a[q * n + k] = sn * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - sn * vkq;
                    v[k * n + q] = sn * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[y * n + y].total_cmp(&a[x * n + x]).then(x.cmp(&y)));
    let vals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vecs = vec![0.0f64; n * n];
    for (c, &i) in order.iter().enumerate() {
        for k in 0..n {
            vecs[k * n + c] = v[k * n + i];
        }
    }
    (vals, vecs)
}

/// The stable set of one pass (a mask over ions), and what selected it.
///
/// Selected among the runs that can be fitted at all, those with at least [`MIN_IONS`]
/// quantified ions: a complete ion is one quantified in every such run. A run that cannot be
/// fitted (a blank, a failed injection) used to decide completeness too, so one of them in
/// an experiment left no complete ion, no stable set, and every run of the experiment
/// without a shift. With every run fittable this is the selection it always was.
fn stable_set(m: &Matrix, s: &[f64], rank: Option<usize>) -> (Vec<bool>, StableInfo) {
    let r = m.runs;
    let live: Vec<usize> = (0..r)
        .filter(|&j| {
            (0..m.n_ions)
                .filter(|&i| m.y[i * r + j].is_finite())
                .count()
                >= MIN_IONS
        })
        .collect();
    if live.len() == r {
        return stable_set_of(m, s, rank);
    }
    let rl = live.len();
    let pick = |v: &[f64]| -> Vec<f64> {
        (0..m.n_ions)
            .flat_map(|i| live.iter().map(move |&j| v[i * r + j]))
            .collect()
    };
    let (y, sl) = (pick(m.y), pick(s));
    let sub = Matrix {
        y: &y,
        // Not read by the selection.
        rt: &[],
        n_ions: m.n_ions,
        runs: rl,
    };
    // A fixed rank was checked against every run; it still has to leave a residual
    // dimension among the ones left.
    stable_set_of(&sub, &sl, rank.map(|k| k.min(rl.saturating_sub(2))))
}

/// [`stable_set`] over every run of `m`.
fn stable_set_of(m: &Matrix, s: &[f64], rank: Option<usize>) -> (Vec<bool>, StableInfo) {
    let r = m.runs;
    let mut stable = vec![false; m.n_ions];
    let complete: Vec<usize> = (0..m.n_ions)
        .filter(|&i| (0..r).all(|j| m.y[i * r + j].is_finite()))
        .collect();
    let nc = complete.len();
    let mut info = StableInfo {
        n_complete: nc,
        ..StableInfo::default()
    };
    // Profiles: (y - s) less the ion's mean over runs.
    let mut d = vec![0.0f64; nc * r];
    let mut ab = vec![0.0f64; nc];
    for (ci, &i) in complete.iter().enumerate() {
        let mut zs = 0.0f64;
        let mut ys = 0.0f64;
        for j in 0..r {
            zs += m.y[i * r + j] - s[i * r + j];
            ys += m.y[i * r + j];
        }
        let zm = zs / r as f64;
        for j in 0..r {
            d[ci * r + j] = (m.y[i * r + j] - s[i * r + j]) - zm;
        }
        ab[ci] = ys / r as f64;
    }
    // The most abundant half (ties in ion order).
    let n_top = ((nc as f64 * PCA_FRACTION).ceil() as usize).min(nc);
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by(|&a, &b| ab[b].total_cmp(&ab[a]).then(a.cmp(&b)));
    let top: Vec<usize> = order[..n_top].to_vec();
    let norm = |ci: usize| -> f64 {
        let mut q = 0.0f64;
        for j in 0..r {
            q += d[ci * r + j] * d[ci * r + j];
        }
        q.sqrt()
    };
    let nrm: Vec<f64> = top.iter().map(|&ci| norm(ci)).collect();
    if nrm.len() < 2 || r < 2 {
        return (stable, info);
    }
    let mut sorted = nrm.clone();
    sorted.sort_by(f64::total_cmp);
    let cut = quantile_sorted(&sorted, PCA_TRIM_QUANTILE);
    let fit: Vec<usize> = top
        .iter()
        .zip(&nrm)
        .filter(|(_, &q)| q <= cut)
        .map(|(&ci, _)| ci)
        .collect();
    let nf = fit.len();
    if nf < 2 {
        return (stable, info);
    }
    let mut mean = vec![0.0f64; r];
    for &ci in &fit {
        for j in 0..r {
            mean[j] += d[ci * r + j];
        }
    }
    for x in mean.iter_mut() {
        *x /= nf as f64;
    }
    let mut cross = vec![0.0f64; r * r];
    for &ci in &fit {
        for a in 0..r {
            let xa = d[ci * r + a] - mean[a];
            for b in a..r {
                cross[a * r + b] += xa * (d[ci * r + b] - mean[b]);
            }
        }
    }
    for a in 0..r {
        for b in 0..a {
            cross[a * r + b] = cross[b * r + a];
        }
    }
    let (vals, vecs) = symmetric_eigen(&cross, r);
    // A cross-product matrix has no negative eigenvalue; rounding gives a zero one a sign.
    // With a negative median, 3 times the median lies BELOW it, every eigenvalue counted as
    // above, and the automatic rank came out as large as it can be.
    let lam: Vec<f64> = vals[..r - 1]
        .iter()
        .map(|v| (v / nf as f64).max(0.0))
        .collect();
    let k = match rank {
        Some(k) => k,
        None => {
            let mut l = lam.clone();
            let med = median(&mut l);
            let above = lam.iter().filter(|&&v| v > RANK_FACTOR * med).count();
            above.max(1).min(r.saturating_sub(2))
        }
    };
    info.k = k;
    info.eigenvalues = lam;
    // Coordinates in the subspace and the residual outside it.
    let mut t = vec![0.0f64; nc * k];
    let mut resid2 = vec![0.0f64; nc];
    for ci in 0..nc {
        for c in 0..k {
            let mut acc = 0.0f64;
            for j in 0..r {
                acc += d[ci * r + j] * vecs[j * r + c];
            }
            t[ci * k + c] = acc;
        }
        let mut q = 0.0f64;
        for j in 0..r {
            let mut proj = 0.0f64;
            for c in 0..k {
                proj += t[ci * k + c] * vecs[j * r + c];
            }
            let e = d[ci * r + j] - proj;
            q += e * e;
        }
        resid2[ci] = q;
    }
    let mut rt2: Vec<f64> = top.iter().map(|&ci| resid2[ci]).collect();
    let dof = (r as f64 - 1.0 - k as f64).max(1.0);
    let sigma = (median(&mut rt2) / dof).sqrt();
    info.sigma = sigma;
    // The largest population: a mean shift from the coordinate median of the top ions.
    let mut x: Vec<f64> = (0..k)
        .map(|c| {
            let mut col: Vec<f64> = top.iter().map(|&ci| t[ci * k + c]).collect();
            median(&mut col)
        })
        .collect();
    let h2 = sigma * sigma;
    // Without a residual spread (runs that agree exactly) the kernel has no width: every
    // scaled distance is 0 / 0 or infinite, and the shift would be a division by a zero
    // weight. The coordinate median stands.
    if k > 0 && h2 > 0.0 && h2.is_finite() {
        for _ in 0..MEAN_SHIFT_MAX_ITER {
            let mut sw = 0.0f64;
            let mut swx = vec![0.0f64; k];
            for &ci in &top {
                let mut dd = 0.0f64;
                for c in 0..k {
                    let e = t[ci * k + c] - x[c];
                    dd += e * e;
                }
                let dd = dd / h2;
                let w = if dd < KERNEL_CUTOFF_SQ {
                    (-0.5 * dd).exp()
                } else {
                    0.0
                };
                sw += w;
                for c in 0..k {
                    swx[c] += w * t[ci * k + c];
                }
            }
            // No ion within the kernel's cut of `x` (two populations each further than that
            // from the median between them): `x` stays where it is rather than become 0 / 0,
            // which made no ion stable and no run shifted.
            if sw <= 0.0 {
                break;
            }
            let next: Vec<f64> = swx.iter().map(|v| v / sw).collect();
            let step = next
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, |m, v| if v > m || v.is_nan() { v } else { m });
            x = next;
            if step < MEAN_SHIFT_TOL {
                break;
            }
        }
    }
    let lim = STABLE_Z * sigma;
    for (ci, &i) in complete.iter().enumerate() {
        let mut q = 0.0f64;
        for c in 0..k {
            let e = t[ci * k + c] - x[c];
            q += e * e;
        }
        if q.sqrt() <= lim {
            stable[i] = true;
        }
    }
    info.n_stable = stable.iter().filter(|&&b| b).count();
    (stable, info)
}

/// One run's curve from its fit ions: `(deviation, retention time, reference)`.
fn fit_run(pts: &[(f64, f64, f64)]) -> Curve {
    let n_all = pts.len();
    if n_all < MIN_IONS {
        return Curve {
            n_fit: n_all,
            ..Curve::default()
        };
    }
    let mut all: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let global = median(&mut all);
    let mut timed: Vec<(f64, f64, f64)> = pts.iter().copied().filter(|p| p.1.is_finite()).collect();
    timed.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then(a.0.total_cmp(&b.0))
            .then(a.2.total_cmp(&b.2))
    });
    let n = timed.len();
    let bins = RT_BINS.min(n / MIN_IONS).max(1);
    let mut c = Curve {
        global,
        n_fit: n_all,
        fitted: true,
        ..Curve::default()
    };
    if bins < 2 {
        return c;
    }
    for b in 0..bins {
        let slice = &timed[b * n / bins..(b + 1) * n / bins];
        let mut rts: Vec<f64> = slice.iter().map(|p| p.1).collect();
        let mut devs: Vec<f64> = slice.iter().map(|p| p.0).collect();
        c.knot_lo.push(rts[0]);
        c.knot_hi.push(rts[rts.len() - 1]);
        c.knot_n.push(slice.len());
        c.knot_rt.push(median(&mut rts));
        c.knot_median.push(median(&mut devs));
    }
    let km = c.knot_median.clone();
    c.knot_shift = if bins >= 3 {
        (0..bins)
            .map(|b| {
                let prev = km[b.saturating_sub(1)];
                let next = km[(b + 1).min(bins - 1)];
                0.25 * prev + 0.5 * km[b] + 0.25 * next
            })
            .collect()
    } else {
        km
    };
    c
}

/// The number of runs an ion must be quantified in to enter the estimate, its own run
/// included.
pub fn min_runs(n_runs: usize) -> usize {
    n_runs.div_ceil(2).max(2)
}

/// Fit every run's curve. Fewer than two runs give zero shifts. `rank` fixes the subspace
/// dimension (`quant.normalisation_rank`); it must leave a residual dimension
/// (`rank <= runs - 2`), which the caller checks.
pub fn fit(m: &Matrix, rank: Option<usize>) -> StableFit {
    let r = m.runs;
    let mut curves: Vec<Curve> = vec![Curve::default(); r];
    let mut passes: Vec<StableInfo> = Vec::new();
    if r < 2 {
        return StableFit {
            curves,
            passes,
            kept_earlier_curves: false,
        };
    }
    let need = min_runs(r);
    let mut kept_earlier_curves = false;
    for pass in 0..=ITERATIONS {
        let s = shift_matrix(m, &curves);
        let (dev, ab) = deviations(m, &s, need);
        let stable = if pass > 0 {
            let (st, info) = stable_set(m, &s, rank);
            let fits = info.n_stable >= MIN_IONS;
            passes.push(info);
            // A stable set under `MIN_IONS` fits no run: every curve would go back to no
            // shift, undoing the pass before. Those curves stay instead.
            if !fits {
                kept_earlier_curves = true;
                continue;
            }
            Some(st)
        } else {
            None
        };
        let mut next: Vec<Curve> = (0..r)
            .map(|j| {
                let pts: Vec<(f64, f64, f64)> = (0..m.n_ions)
                    .filter(|&i| {
                        dev[i * r + j].is_finite() && stable.as_ref().is_none_or(|st| st[i])
                    })
                    .map(|i| (dev[i * r + j], m.rt[i * r + j], ab[i * r + j]))
                    .collect();
                fit_run(&pts)
            })
            .collect();
        let gl: Vec<f64> = next.iter().filter(|c| c.fitted).map(|c| c.global).collect();
        if !gl.is_empty() {
            let cc = gl.iter().sum::<f64>() / gl.len() as f64;
            for c in next.iter_mut().filter(|c| c.fitted) {
                c.global -= cc;
                for v in c.knot_shift.iter_mut() {
                    *v -= cc;
                }
                for v in c.knot_median.iter_mut() {
                    *v -= cc;
                }
            }
        }
        curves = next;
    }
    StableFit {
        curves,
        passes,
        kept_earlier_curves,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_follows_numpy() {
        let xp = [1.0, 2.0, 4.0];
        let fp = [0.0, 1.0, -1.0];
        assert_eq!(np_interp(0.0, &xp, &fp), 0.0);
        assert_eq!(np_interp(1.0, &xp, &fp), 0.0);
        assert_eq!(np_interp(1.5, &xp, &fp), 0.5);
        assert_eq!(np_interp(2.0, &xp, &fp), 1.0);
        assert_eq!(np_interp(3.0, &xp, &fp), 0.0);
        assert_eq!(np_interp(4.0, &xp, &fp), -1.0);
        assert_eq!(np_interp(9.0, &xp, &fp), -1.0);
        assert_eq!(np_interp(5.0, &[5.0], &[2.0]), 2.0);
    }

    #[test]
    fn jacobi_recovers_a_known_spectrum() {
        // diag(3, 1) rotated by 30 degrees.
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let a = [
            3.0 * c * c + s * s,
            (3.0 - 1.0) * c * s,
            (3.0 - 1.0) * c * s,
            3.0 * s * s + c * c,
        ];
        let (vals, vecs) = symmetric_eigen(&a, 2);
        assert!((vals[0] - 3.0).abs() < 1e-14 && (vals[1] - 1.0).abs() < 1e-14);
        assert!((vecs[0].abs() - c).abs() < 1e-14 && (vecs[2].abs() - s).abs() < 1e-14);
    }

    /// A deterministic pseudo-normal deviate (sum of 12 uniforms) from a 64-bit LCG.
    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
        }
    }

    /// `n_ions` ions in `loads.len()` runs, run `j` loaded `2^loads[j]` times, with `noise`
    /// log2 units of scatter; `(y, rt)` in the fit's layout.
    fn runs(n_ions: usize, loads: &[f64], noise: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let r = loads.len();
        let mut rng = Rng(seed);
        let (mut y, mut rt) = (vec![0.0; n_ions * r], vec![0.0; n_ions * r]);
        for i in 0..n_ions {
            let base = 15.0 + 5.0 * rng.uniform();
            for j in 0..r {
                y[i * r + j] = base + loads[j] + noise * rng.normal();
                rt[i * r + j] = i as f64;
            }
        }
        (y, rt)
    }

    fn fit_of(y: &[f64], rt: &[f64], n_ions: usize, r: usize) -> StableFit {
        fit(
            &Matrix {
                y,
                rt,
                n_ions,
                runs: r,
            },
            None,
        )
    }

    /// One blank run among five loaded differently: the five keep the shifts they had
    /// without it. With the blank deciding which ions are complete there was no stable set,
    /// and every run of the experiment lost its shift.
    #[test]
    fn a_blank_run_does_not_take_the_shifts_of_the_others() {
        const N: usize = 1500;
        let loads = [0.0, 0.5, -0.5, 1.0, -1.0];
        let (y5, rt5) = runs(N, &loads, 0.03, 7);
        let five = fit_of(&y5, &rt5, N, 5);
        assert!(!five.kept_earlier_curves);
        // The same five and a sixth run without a quantity, then one with fifty.
        for in_blank in [0usize, 50] {
            let (mut y6, mut rt6) = (vec![f64::NAN; N * 6], vec![f64::NAN; N * 6]);
            for i in 0..N {
                y6[i * 6..i * 6 + 5].copy_from_slice(&y5[i * 5..i * 5 + 5]);
                rt6[i * 6..i * 6 + 5].copy_from_slice(&rt5[i * 5..i * 5 + 5]);
                if i < in_blank {
                    (y6[i * 6 + 5], rt6[i * 6 + 5]) = (12.0, i as f64);
                }
            }
            let six = fit_of(&y6, &rt6, N, 6);
            assert!(!six.kept_earlier_curves, "{in_blank} ions in the blank");
            for (j, load) in loads.iter().enumerate() {
                let c = &six.curves[j];
                assert!(c.fitted, "run {j}, {in_blank} ions in the blank");
                assert!((c.global - load).abs() < 0.02, "run {j}: {}", c.global);
            }
            assert!(!six.curves[5].fitted && six.curves[5].global == 0.0);
            let last = six.passes.last().unwrap();
            assert!(last.n_complete >= N - in_blank && last.n_stable >= MIN_IONS);
        }
        // Without a blank the selection is over every run, as it always was.
        let again = fit_of(&y5, &rt5, N, 5);
        assert_eq!(again, five);
    }

    /// Too few stable ions to fit a run (here: too few complete ones) keeps the first
    /// pass's shifts instead of removing every run's.
    #[test]
    fn too_few_stable_ions_keep_the_curves_of_the_pass_before() {
        const N: usize = 1200;
        let loads = [0.0, 0.8, -0.8, 0.3];
        let (mut y, rt) = runs(N, &loads, 0.03, 3);
        // Every ion but the first 150 misses one of the runs, in turn: each run still has
        // far more than 200 quantified ions, and only 150 ions are complete.
        for i in 150..N {
            y[i * 4 + i % 4] = f64::NAN;
        }
        let f = fit_of(&y, &rt, N, 4);
        assert!(f.kept_earlier_curves);
        assert_eq!(f.passes.len(), ITERATIONS);
        assert!(f.passes.iter().all(|p| p.n_complete == 150));
        // Every run keeps a shift, in the order of the loads (0.8 > 0.3 > 0 > -0.8).
        let g: Vec<f64> = f.curves.iter().map(|c| c.global).collect();
        assert!(f.curves.iter().all(|c| c.fitted), "{g:?}");
        assert!(g[1] > g[3] && g[3] > g[0] && g[0] > g[2], "{g:?}");
        assert!(g[1] - g[2] > 1.2, "{g:?}");
    }

    /// Runs that agree exactly but for their load have no residual spread: the kernel has
    /// no width, and its weights used to be a division by zero that left no ion stable and
    /// every run without a shift.
    #[test]
    fn runs_without_noise_get_their_shifts() {
        const N: usize = 800;
        let loads = [0.0, 1.0, -1.0, 0.25];
        let (y, rt) = runs(N, &loads, 0.0, 11);
        let f = fit_of(&y, &rt, N, 4);
        let g: Vec<f64> = f.curves.iter().map(|c| c.global).collect();
        for c in &f.curves {
            assert!(c.fitted && c.global.is_finite(), "{g:?}");
            assert!(c.knot_shift.iter().all(|v| v.is_finite()));
        }
        // The run loaded most has the largest shift and the one loaded least the smallest.
        assert!(
            g[1] > g[0] && g[1] > g[3] && g[2] < g[0] && g[2] < g[3],
            "{g:?}"
        );
        for p in &f.passes {
            assert!(p.sigma.is_finite() && p.eigenvalues.iter().all(|v| *v >= 0.0));
        }
    }

    /// Two populations each beyond the kernel's cut of the median between them: the mean
    /// shift finds no ion and stays, instead of dividing by a zero weight.
    #[test]
    fn a_mean_shift_without_an_ion_in_reach_stays_finite() {
        const N: usize = 1000;
        let r = 4;
        let mut rng = Rng(5);
        let (mut y, mut rt) = (vec![0.0; N * r], vec![0.0; N * r]);
        for i in 0..N {
            let base = 15.0 + 5.0 * rng.uniform();
            // Half the ions twofold up in the last two runs, half twofold down.
            let effect = if i % 2 == 0 { 1.0 } else { -1.0 };
            for j in 0..r {
                let e = if j >= 2 { effect } else { 0.0 };
                y[i * r + j] = base + e + 0.01 * rng.normal();
                rt[i * r + j] = i as f64;
            }
        }
        let f = fit_of(&y, &rt, N, r);
        for c in &f.curves {
            assert!(c.global.is_finite());
            assert!(c.knot_shift.iter().all(|v| v.is_finite()));
        }
        assert!(f.passes.iter().all(|p| p.sigma.is_finite()));
    }

    /// The automatic rank counts the eigenvalues above three times their median. A zero
    /// eigenvalue that rounding left negative made that threshold lie below the median.
    #[test]
    fn the_automatic_rank_ignores_the_sign_of_a_zero_eigenvalue() {
        const N: usize = 900;
        let r = 6;
        let mut rng = Rng(21);
        let (mut y, mut rt) = (vec![0.0; N * r], vec![0.0; N * r]);
        for i in 0..N {
            let base = 15.0 + 5.0 * rng.uniform();
            // One composition effect (the last three runs), no other variation at all: one
            // eigenvalue above zero, the others zero to rounding.
            let effect = 0.4 * rng.normal();
            for j in 0..r {
                y[i * r + j] = base + if j >= 3 { effect } else { 0.0 };
                rt[i * r + j] = i as f64;
            }
        }
        let f = fit_of(&y, &rt, N, r);
        for p in &f.passes {
            assert!(
                p.eigenvalues.iter().all(|v| *v >= 0.0),
                "{:?}",
                p.eigenvalues
            );
            assert_eq!(p.k, 1, "{:?}", p.eigenvalues);
        }
    }
}
