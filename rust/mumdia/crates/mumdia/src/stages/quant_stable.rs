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
//! from a Householder tridiagonalization and implicit QL eigendecomposition of the cross-product matrix, which agrees with the
//! prototype's SVD to rounding. Determinism: ions are indexed in a fixed order, every sort
//! has explicit tie-breakers, independent per-ion and per-run passes collect in fixed
//! index order, and every cross-ion reduction runs in one thread.

use std::cmp::Ordering;

use rayon::prelude::*;

use super::quant_pattern::median_in_place_or;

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

/// Compact O(1)-in-R summary of one ion's leave-one-out medians across all runs.
/// Produces bit-identical `y - reference` deviations to `ion_deviations` for every run `j`,
/// including duplicates, signed zeros (`-0.0` vs `+0.0`), and degenerate finite `y_j` with
/// non-finite `y_j - s_j`.
#[derive(Clone, Copy)]
enum IonLoo {
    None,
    OnlyNonFinite {
        full_ref: f64,
    },
    Even {
        lo: f64,
        hi: f64,
        full_ref: f64,
        need_loo: bool,
        need_full: bool,
    },
    Odd {
        mid: f64,
        med_lt: f64,
        med_eq: f64,
        med_gt: f64,
        need_loo: bool,
        need_full: bool,
    },
}

impl IonLoo {
    /// Partition collected finite `z = y - s` values (`vals`) into the ion's LOO summary.
    fn from_vals(vals: &mut [f64], any_nonfinite_z: bool, need: usize) -> IonLoo {
        let k = vals.len();
        if k == 0 {
            return IonLoo::None;
        }
        // For a run `j` with finite `z_j = y_j - s_j`, excluding `j` leaves `k - 1` values,
        // which passes `!buf.is_empty() && buf.len() + 1 >= need` iff `k >= need.max(2)`.
        // For the degenerate case `y_j.is_finite() && !z_j.is_finite()`, `z_j` was not in
        // `vals`, so excluding `j` leaves all `k` values, passing iff `k + 1 >= need`.
        let need_loo = k >= need.max(2);
        let need_full = any_nonfinite_z && k + 1 >= need;
        if !need_loo && !need_full {
            return IonLoo::None;
        }
        if k == 1 {
            return IonLoo::OnlyNonFinite { full_ref: vals[0] };
        }
        let h = k / 2;
        if k.is_multiple_of(2) {
            let (left, hi_ref, _) = vals.select_nth_unstable_by(h, f64::total_cmp);
            let hi = *hi_ref;
            let lo = left
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .expect("k >= 2 implies h >= 1 so left is non-empty");
            let full_ref = if need_full { (lo + hi) / 2.0 } else { f64::NAN };
            IonLoo::Even {
                lo,
                hi,
                full_ref,
                need_loo,
                need_full,
            }
        } else {
            let (left, mid_ref, right) = vals.select_nth_unstable_by(h, f64::total_cmp);
            let mid = *mid_ref;
            let lo = left
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .expect("odd k >= 3 implies h >= 1 so left is non-empty");
            let hi = right
                .iter()
                .copied()
                .min_by(f64::total_cmp)
                .expect("odd k >= 3 implies right has length h >= 1");
            IonLoo::Odd {
                mid,
                med_lt: (mid + hi) / 2.0,
                med_eq: (lo + hi) / 2.0,
                med_gt: (lo + mid) / 2.0,
                need_loo,
                need_full,
            }
        }
    }

    /// Compute the LOO summary for one ion row given optional shift curves (`None` on pass 0,
    /// where every shift is `0.0`).
    fn from_row(
        y_row: &[f64],
        rt_row: &[f64],
        curves: Option<&[Curve]>,
        need: usize,
        vals: &mut Vec<f64>,
    ) -> IonLoo {
        vals.clear();
        let mut any_nonfinite_z = false;
        match curves {
            None => {
                for &y in y_row {
                    if y.is_finite() {
                        let z = y - 0.0;
                        if z.is_finite() {
                            vals.push(z);
                        } else {
                            any_nonfinite_z = true;
                        }
                    }
                }
            }
            Some(cs) => {
                for ((&y, &rt), c) in y_row.iter().zip(rt_row).zip(cs) {
                    if y.is_finite() {
                        let s = c.at(rt.is_finite().then_some(rt));
                        let z = y - s;
                        if z.is_finite() {
                            vals.push(z);
                        } else {
                            any_nonfinite_z = true;
                        }
                    }
                }
            }
        }
        IonLoo::from_vals(vals, any_nonfinite_z, need)
    }

    /// Evaluate this ion's deviation for one run with finite `y` and `z = y - s`.
    #[inline]
    fn deviation(self, y: f64, z: f64) -> Option<f64> {
        match self {
            IonLoo::None => None,
            IonLoo::OnlyNonFinite { full_ref } => (!z.is_finite()).then_some(y - full_ref),
            IonLoo::Even {
                lo,
                hi,
                full_ref,
                need_loo,
                need_full,
            } => {
                if z.is_finite() {
                    need_loo.then(|| {
                        let reference = if z.total_cmp(&lo).is_le() { hi } else { lo };
                        y - reference
                    })
                } else {
                    need_full.then_some(y - full_ref)
                }
            }
            IonLoo::Odd {
                mid,
                med_lt,
                med_eq,
                med_gt,
                need_loo,
                need_full,
            } => {
                if z.is_finite() {
                    need_loo.then(|| {
                        let reference = match z.total_cmp(&mid) {
                            Ordering::Less => med_lt,
                            Ordering::Equal => med_eq,
                            Ordering::Greater => med_gt,
                        };
                        y - reference
                    })
                } else {
                    need_full.then_some(y - mid)
                }
            }
        }
    }
}

/// Count finite observations per run in a single cache-friendly row-major pass and return
/// `(run_counts, live_run_indices)`.
fn live_runs_and_counts(m: &Matrix) -> (Vec<usize>, Vec<usize>) {
    let r = m.runs;
    let mut counts = vec![0usize; r];
    if r == 0 || m.n_ions == 0 {
        return (counts, Vec::new());
    }
    for row in m.y[..m.n_ions * r].chunks_exact(r) {
        for (c, &v) in counts.iter_mut().zip(row) {
            if v.is_finite() {
                *c += 1;
            }
        }
    }
    let live = counts
        .iter()
        .enumerate()
        .filter_map(|(j, &c)| (c >= MIN_IONS).then_some(j))
        .collect();
    (counts, live)
}

/// Ions quantified in every run of `live`, in ascending ion order.
/// When `live` is empty, every ion vacuously satisfies `all`, matching `stable_set_of` on `rl == 0`.
fn complete_ions(m: &Matrix, live: &[usize]) -> Vec<usize> {
    let r = m.runs;
    (0..m.n_ions)
        .filter(|&i| {
            let row = &m.y[i * r..(i + 1) * r];
            live.iter().all(|&j| row[j].is_finite())
        })
        .collect()
}

/// Exact O(n) linear quantile matching `quantile_sorted` bit-for-bit after sorting by
/// `f64::total_cmp`.
fn quantile_in_place(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    let virt = (n as f64 - 1.0) * q;
    if virt >= (n - 1) as f64 {
        return v
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("non-empty slice");
    }
    if virt < 0.0 {
        return v
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .expect("non-empty slice");
    }
    let prev = virt.floor();
    let gamma = virt - prev;
    let i = prev as usize;
    let (_, &mut a, right) = v.select_nth_unstable_by(i, f64::total_cmp);
    let j = (i + 1).min(n - 1);
    if j == i {
        return a;
    }
    let b = right
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .expect("non-empty right slice");
    let diff = b - a;
    if gamma >= 0.5 {
        b - diff * (1.0 - gamma)
    } else {
        a + diff * gamma
    }
}

/// Householder tridiagonalization (`tred2`) + implicit Wilkinson-shifted QL (`tql2`)
/// eigendecomposition of the symmetric `n x n` matrix `a` (row-major): returns
/// `(vals_desc, vecs_rows)` where `vecs_rows[c * n + j]` is entry `j` of eigenvector `c`.
fn symmetric_eigen_rows(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0]], vec![1.0]);
    }
    let mut z = a.to_vec();
    let mut e = vec![0.0f64; n];
    let mut h_vec = vec![0.0f64; n];

    // Step 1: Householder tridiagonalization (unit-stride over lower triangle of `z`).
    for i in (1..n).rev() {
        let l = i - 1;
        if l == 0 {
            e[1] = z[n];
            continue;
        }
        let mut scale = 0.0f64;
        for &val in &z[i * n..i * n + l + 1] {
            scale += val.abs();
        }
        if scale == 0.0 {
            e[i] = z[i * n + l];
            continue;
        }
        let mut h = 0.0f64;
        for val in &mut z[i * n..i * n + l + 1] {
            *val /= scale;
            h += *val * *val;
        }
        let f = z[i * n + l];
        let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
        e[i] = scale * g;
        h -= f * g;
        z[i * n + l] = f - g;
        h_vec[i] = h;

        e[..=l].fill(0.0);
        for j in 0..=l {
            let uj = z[i * n + j];
            let z_row = &z[j * n..j * n + j];
            let u_prefix = &z[i * n..i * n + j];
            let mut g_acc = 0.0f64;
            for ((&zjk, &uk), ek) in z_row.iter().zip(u_prefix).zip(&mut e[..j]) {
                g_acc += zjk * uk;
                *ek += zjk * uj;
            }
            e[j] += g_acc + z[j * n + j] * uj;
        }
        let mut f_dot = 0.0f64;
        for (ej, &uj) in e[..=l].iter_mut().zip(&z[i * n..i * n + l + 1]) {
            *ej /= h;
            f_dot += *ej * uj;
        }
        let hh = f_dot / (h + h);
        for (ej, &uj) in e[..=l].iter_mut().zip(&z[i * n..i * n + l + 1]) {
            *ej -= hh * uj;
        }
        let (z_sub, z_tail) = z.split_at_mut(i * n);
        let u = &z_tail[..=l];
        for j in 0..=l {
            let uj = u[j];
            let qj = e[j];
            let z_row = &mut z_sub[j * n..j * n + j + 1];
            for ((zjk, &uk), &qk) in z_row.iter_mut().zip(&u[..=j]).zip(&e[..=j]) {
                *zjk -= uj * qk + qj * uk;
            }
        }
    }

    let mut d = vec![0.0f64; n];
    for (i, d_slot) in d.iter_mut().enumerate() {
        *d_slot = z[i * n + i];
    }

    // Accumulate Q directly into transposed `qt` (`qt[col * n + row] = Q[row, col]`).
    let mut qt = vec![0.0f64; n * n];
    for i in 0..n {
        qt[i * n + i] = 1.0;
    }
    for i in 1..n {
        let hi = h_vec[i];
        if hi != 0.0 {
            let u = &z[i * n..i * n + i];
            for j in 0..i {
                let qj = &mut qt[j * n..j * n + i];
                let mut g = 0.0f64;
                for (&uk, &qk) in u.iter().zip(qj.iter()) {
                    g += uk * qk;
                }
                g /= hi;
                for (qk, &uk) in qj.iter_mut().zip(u) {
                    *qk -= g * uk;
                }
            }
        }
    }

    // Step 2: implicit Wilkinson-shifted QL iteration (`tql2`) on `(d, e)`.
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    let mut f = 0.0f64;
    let mut tst1 = 0.0f64;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m + 1 < n && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0usize;
            while e[l].abs() > eps * tst1 {
                iter += 1;
                if iter > 60 {
                    break;
                }
                let g = d[l];
                let p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let h = g - d[l];
                for dk in &mut d[l + 2..n] {
                    *dk -= h;
                }
                f += h;

                let mut p = d[m];
                let mut c = 1.0f64;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    let h = c * p;
                    let r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    if r == 0.0 {
                        c = 1.0;
                        s = 0.0;
                    } else {
                        s = e[i] / r;
                        c = p / r;
                    }
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);

                    let (left, right) = qt.split_at_mut((i + 1) * n);
                    let row_i = &mut left[i * n..(i + 1) * n];
                    let row_ip1 = &mut right[..n];
                    for (a_val, b_val) in row_i.iter_mut().zip(row_ip1.iter_mut()) {
                        let a = *a_val;
                        let b = *b_val;
                        *b_val = s * a + c * b;
                        *a_val = c * a - s * b;
                    }
                }
                let p = if s2 == 0.0 {
                    0.0
                } else {
                    -s * s2 * c3 * el1 * (e[l] / dl1)
                };
                e[l] = s * p;
                d[l] = c * p;
            }
        }
        d[l] += f;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| d[y].total_cmp(&d[x]).then(x.cmp(&y)));
    let vals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut vecs_rows = vec![0.0f64; n * n];
    for (c, &i) in order.iter().enumerate() {
        vecs_rows[c * n..(c + 1) * n].copy_from_slice(&qt[i * n..(i + 1) * n]);
    }
    (vals, vecs_rows)
}

/// Eigendecomposition of the symmetric `n x n` matrix `a` (row-major): eigenvalues
/// descending, with their unit eigenvectors as the columns of the returned row-major
/// matrix.
#[cfg(test)]
fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let (vals, vecs_rows) = symmetric_eigen_rows(a, n);
    let mut vecs = vec![0.0f64; n * n];
    for c in 0..n {
        for j in 0..n {
            vecs[j * n + c] = vecs_rows[c * n + j];
        }
    }
    (vals, vecs)
}

/// The stable set of one pass (a mask over ions), and what selected it.
///
/// Evaluates `curves[j].at(rt)` on-the-fly over `complete` ions and `live` runs only, avoiding
/// allocating a full `n_ions * runs` shift matrix or copying sub-matrices for blank runs.
/// Selected among the runs that can be fitted at all, those with at least [`MIN_IONS`]
/// quantified ions (`live`): a complete ion is one quantified in every such run.
fn stable_set_with_curves(
    m: &Matrix,
    curves: &[Curve],
    live: &[usize],
    complete: &[usize],
    rank: Option<usize>,
) -> (Vec<bool>, StableInfo) {
    let r = m.runs;
    let rl = live.len();
    let nc = complete.len();
    let mut stable = vec![false; m.n_ions];
    let mut info = StableInfo {
        n_complete: nc,
        ..StableInfo::default()
    };
    // The most abundant half (ties in ion order); check early before allocating `d` or `ab`.
    let n_top = ((nc as f64 * PCA_FRACTION).ceil() as usize).min(nc);
    if n_top < 2 || rl < 2 {
        return (stable, info);
    }
    // A fixed rank was checked against every run; it still has to leave a residual
    // dimension among the ones left.
    let effective_rank = if rl == r {
        rank
    } else {
        rank.map(|k| k.min(rl.saturating_sub(2)))
    };
    // Profiles: (y - s) less the ion's mean over live runs.
    let mut d = vec![0.0f64; nc * rl];
    let mut ab = vec![0.0f64; nc];
    d.par_chunks_exact_mut(rl)
        .zip(ab.par_iter_mut())
        .zip(complete.par_iter())
        .for_each(|((d_row, ab_slot), &i)| {
            let y_row = &m.y[i * r..(i + 1) * r];
            let rt_row = &m.rt[i * r..(i + 1) * r];
            let mut zs = 0.0f64;
            let mut ys = 0.0f64;
            for (lj, &j) in live.iter().enumerate() {
                let yv = y_row[j];
                let rt = rt_row[j];
                let sv = curves[j].at(rt.is_finite().then_some(rt));
                let z = yv - sv;
                d_row[lj] = z;
                zs += z;
                ys += yv;
            }
            let zm = zs / rl as f64;
            for v in d_row.iter_mut() {
                *v -= zm;
            }
            *ab_slot = ys / rl as f64;
        });
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by(|&a, &b| ab[b].total_cmp(&ab[a]).then(a.cmp(&b)));
    let top: Vec<usize> = order[..n_top].to_vec();
    let nrm: Vec<f64> = top
        .par_iter()
        .map(|&ci| {
            let row = &d[ci * rl..(ci + 1) * rl];
            let mut q = 0.0f64;
            for &v in row {
                q += v * v;
            }
            q.sqrt()
        })
        .collect();
    if nrm.len() < 2 || rl < 2 {
        return (stable, info);
    }
    let mut sorted = nrm.clone();
    let cut = quantile_in_place(&mut sorted, PCA_TRIM_QUANTILE);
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
    let mut mean = vec![0.0f64; rl];
    for &ci in &fit {
        let row = &d[ci * rl..(ci + 1) * rl];
        for (m_slot, &v) in mean.iter_mut().zip(row) {
            *m_slot += v;
        }
    }
    for x in mean.iter_mut() {
        *x /= nf as f64;
    }
    const SLAB_IONS: usize = 128;
    let mut cross = vec![0.0f64; rl * rl];
    let mut slab = vec![0.0f64; SLAB_IONS.min(nf) * rl];
    for fit_chunk in fit.chunks(SLAB_IONS) {
        let slab_len = fit_chunk.len();
        let slab_active = &mut slab[..slab_len * rl];
        if slab_len * rl >= 65_536 {
            slab_active
                .par_chunks_exact_mut(rl)
                .zip(fit_chunk.par_iter())
                .for_each(|(s_row, &ci)| {
                    let d_row = &d[ci * rl..(ci + 1) * rl];
                    for ((dst, &dv), &mv) in s_row.iter_mut().zip(d_row).zip(&mean) {
                        *dst = dv - mv;
                    }
                });
        } else {
            for (s_row, &ci) in slab_active.chunks_exact_mut(rl).zip(fit_chunk) {
                let d_row = &d[ci * rl..(ci + 1) * rl];
                for ((dst, &dv), &mv) in s_row.iter_mut().zip(d_row).zip(&mean) {
                    *dst = dv - mv;
                }
            }
        }
        if rl >= 16 && slab_len.saturating_mul(rl).saturating_mul(rl) >= 200_000 {
            cross
                .par_chunks_exact_mut(rl)
                .enumerate()
                .for_each(|(a, row_a)| {
                    for s_row in slab_active.chunks_exact(rl) {
                        let xa = s_row[a];
                        for (acc, &xb) in row_a[a..rl].iter_mut().zip(&s_row[a..rl]) {
                            *acc += xa * xb;
                        }
                    }
                });
        } else {
            for (a, row_a) in cross.chunks_exact_mut(rl).enumerate() {
                for s_row in slab_active.chunks_exact(rl) {
                    let xa = s_row[a];
                    for (acc, &xb) in row_a[a..rl].iter_mut().zip(&s_row[a..rl]) {
                        *acc += xa * xb;
                    }
                }
            }
        }
    }
    for a in 0..rl {
        for b in 0..a {
            cross[a * rl + b] = cross[b * rl + a];
        }
    }
    let (vals, vecs_rows) = symmetric_eigen_rows(&cross, rl);
    // A cross-product matrix has no negative eigenvalue; rounding gives a zero one a sign.
    // With a negative median, 3 times the median lies BELOW it, every eigenvalue counted as
    // above, and the automatic rank came out as large as it can be.
    let lam: Vec<f64> = vals[..rl - 1]
        .iter()
        .map(|v| (v / nf as f64).max(0.0))
        .collect();
    let k = match effective_rank {
        Some(k) => k,
        None => {
            let mut l = lam.clone();
            let med = median_in_place_or(&mut l, f64::NAN);
            // Rounding dust on a zero eigenvalue (<= 1e-12 of the leading eigenvalue)
            // must not count as a signal dimension when the median is also rounding dust.
            let floor = lam.first().copied().unwrap_or(0.0) * 1e-12;
            let thresh = (RANK_FACTOR * med).max(floor);
            let above = lam.iter().filter(|&&v| v > thresh).count();
            above.max(1).min(rl.saturating_sub(2))
        }
    };
    info.k = k;
    info.eigenvalues = lam;
    // Coordinates in the subspace and the residual outside it (top ions only).
    let mut t = vec![0.0f64; nc * k];
    let u_k = &vecs_rows[..k * rl];
    let mut u_k_col = vec![0.0f64; rl * k];
    if k > 0 {
        for c in 0..k {
            let u_row = &u_k[c * rl..(c + 1) * rl];
            for (j, &uv) in u_row.iter().enumerate() {
                u_k_col[j * k + c] = uv;
            }
        }
        t.par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(ci, t_row)| {
                let d_row = &d[ci * rl..(ci + 1) * rl];
                for (c, t_slot) in t_row.iter_mut().enumerate() {
                    let u_row = &u_k[c * rl..(c + 1) * rl];
                    let mut acc = 0.0f64;
                    for (&dv, &uv) in d_row.iter().zip(u_row) {
                        acc += dv * uv;
                    }
                    *t_slot = acc;
                }
            });
    }
    let mut rt2: Vec<f64> = top
        .par_iter()
        .map(|&ci| {
            let d_row = &d[ci * rl..(ci + 1) * rl];
            let t_row = &t[ci * k..(ci + 1) * k];
            let mut q = 0.0f64;
            for (j, &dv) in d_row.iter().enumerate() {
                let u_col_row = &u_k_col[j * k..(j + 1) * k];
                let mut proj = 0.0f64;
                for (&tv, &uv) in t_row.iter().zip(u_col_row) {
                    proj += tv * uv;
                }
                let e = dv - proj;
                q += e * e;
            }
            q
        })
        .collect();
    let dof = (rl as f64 - 1.0 - k as f64).max(1.0);
    let sigma = (median_in_place_or(&mut rt2, f64::NAN) / dof).sqrt();
    info.sigma = sigma;
    // The largest population: a mean shift from the coordinate median of the top ions.
    let mut t_top = vec![0.0f64; top.len() * k];
    let mut x = vec![0.0f64; k];
    if k > 0 {
        for (ti, &ci) in top.iter().enumerate() {
            t_top[ti * k..(ti + 1) * k].copy_from_slice(&t[ci * k..(ci + 1) * k]);
        }
        let mut col = vec![0.0f64; top.len()];
        for (c, x_slot) in x.iter_mut().enumerate() {
            for (dst, t_row) in col.iter_mut().zip(t_top.chunks_exact(k)) {
                *dst = t_row[c];
            }
            *x_slot = median_in_place_or(&mut col, f64::NAN);
        }
        let h2 = sigma * sigma;
        // Without a residual spread (runs that agree exactly) the kernel has no width: every
        // scaled distance is 0 / 0 or infinite, and the shift would be a division by a zero
        // weight. The coordinate median stands.
        if h2 > 0.0 && h2.is_finite() {
            let cutoff_dd = KERNEL_CUTOFF_SQ * h2;
            let mut swx = vec![0.0f64; k];
            let mut next = vec![0.0f64; k];
            for _ in 0..MEAN_SHIFT_MAX_ITER {
                let mut sw = 0.0f64;
                swx.fill(0.0);
                for t_row in t_top.chunks_exact(k) {
                    let mut dd = 0.0f64;
                    for (&tv, &xv) in t_row.iter().zip(&x) {
                        let e = tv - xv;
                        dd += e * e;
                    }
                    if dd >= cutoff_dd || dd.is_nan() {
                        continue;
                    }
                    let dd_scaled = dd / h2;
                    if dd_scaled < KERNEL_CUTOFF_SQ {
                        let w = (-0.5 * dd_scaled).exp();
                        sw += w;
                        for (acc, &tv) in swx.iter_mut().zip(t_row) {
                            *acc += w * tv;
                        }
                    }
                }
                // No ion within the kernel's cut of `x` (two populations each further than that
                // from the median between them): `x` stays where it is rather than become 0 / 0,
                // which made no ion stable and no run shifted.
                if sw <= 0.0 {
                    break;
                }
                let mut step = 0.0f64;
                for ((n_slot, &swx_v), &xv) in next.iter_mut().zip(&swx).zip(&x) {
                    let nv = swx_v / sw;
                    *n_slot = nv;
                    let v = (nv - xv).abs();
                    if v > step || v.is_nan() {
                        step = v;
                    }
                }
                std::mem::swap(&mut x, &mut next);
                if step < MEAN_SHIFT_TOL {
                    break;
                }
            }
        }
    }
    drop(t_top);
    let lim = STABLE_Z * sigma;
    for (ci, &i) in complete.iter().enumerate() {
        let t_row = &t[ci * k..(ci + 1) * k];
        let mut q = 0.0f64;
        for (&tv, &xv) in t_row.iter().zip(&x) {
            let e = tv - xv;
            q += e * e;
        }
        if q.sqrt() <= lim {
            stable[i] = true;
        }
    }
    info.n_stable = stable.iter().filter(|&&b| b).count();
    (stable, info)
}

/// One run's curve from its fit ions: `(deviation, retention time)`.
fn fit_run(pts: &[(f64, f64)]) -> Curve {
    let n_all = pts.len();
    if n_all < MIN_IONS {
        return Curve {
            n_fit: n_all,
            ..Curve::default()
        };
    }
    let mut all: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let global = median_in_place_or(&mut all, f64::NAN);
    let mut timed: Vec<(f64, f64)> = pts.iter().copied().filter(|p| p.1.is_finite()).collect();
    timed.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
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
    let mut devs: Vec<f64> = Vec::with_capacity(n / bins + 1);
    for b in 0..bins {
        let slice = &timed[b * n / bins..(b + 1) * n / bins];
        let sn = slice.len();
        let mid = sn / 2;
        let knot_rt = if sn % 2 == 1 {
            slice[mid].1
        } else {
            (slice[mid - 1].1 + slice[mid].1) / 2.0
        };
        devs.clear();
        devs.extend(slice.iter().map(|p| p.0));
        c.knot_lo.push(slice[0].1);
        c.knot_hi.push(slice[sn - 1].1);
        c.knot_n.push(sn);
        c.knot_rt.push(knot_rt);
        c.knot_median.push(median_in_place_or(&mut devs, f64::NAN));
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
    let (run_counts, live) = live_runs_and_counts(m);
    let complete = complete_ions(m, &live);
    let need = min_runs(r);
    let mut kept_earlier_curves = false;
    for pass in 0..=ITERATIONS {
        let stable = if pass > 0 {
            let (st, info) = stable_set_with_curves(m, &curves, &live, &complete, rank);
            let fits = info.n_stable >= MIN_IONS;
            // A stable set under `MIN_IONS` fits no run: every curve would go back to no
            // shift, undoing the pass before. Those curves stay instead, and because
            // `curves` do not change, every remaining pass would compute the identical
            // `StableInfo`; record it and break out early.
            if !fits {
                kept_earlier_curves = true;
                for _ in pass..ITERATIONS {
                    passes.push(info.clone());
                }
                passes.push(info);
                break;
            }
            passes.push(info);
            Some(st)
        } else {
            None
        };
        // Compute compact per-ion LOO summaries in parallel (0 full `s` or `dev` matrices).
        let curves_opt = (pass > 0).then_some(curves.as_slice());
        let active: Vec<(usize, IonLoo)> = (0..m.n_ions)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(r),
                |vals, i| {
                    if stable.as_ref().is_some_and(|st| !st[i]) {
                        return None;
                    }
                    let y_row = &m.y[i * r..(i + 1) * r];
                    let rt_row = &m.rt[i * r..(i + 1) * r];
                    let summary = IonLoo::from_row(y_row, rt_row, curves_opt, need, vals);
                    (!matches!(summary, IonLoo::None)).then_some((i, summary))
                },
            )
            .flatten()
            .collect();
        // Fit each run in parallel, evaluating `curves[j].at(rt)` inline on active ions only.
        let mut next: Vec<Curve> = (0..r)
            .into_par_iter()
            .map(|j| {
                let mut pts: Vec<(f64, f64)> = Vec::with_capacity(run_counts[j].min(active.len()));
                let curve_j = curves_opt.map(|cs| &cs[j]);
                for &(i, summary) in &active {
                    let y = m.y[i * r + j];
                    if !y.is_finite() {
                        continue;
                    }
                    let rt = m.rt[i * r + j];
                    let s = match curve_j {
                        Some(c) => c.at(rt.is_finite().then_some(rt)),
                        None => 0.0,
                    };
                    if let Some(d) = summary.deviation(y, y - s) {
                        if d.is_finite() {
                            pts.push((d, rt));
                        }
                    }
                }
                fit_run(&pts)
            })
            .collect();
        drop(active);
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
    use super::super::quant_pattern::{median, quantile_sorted};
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

    fn reference_shift_matrix(m: &Matrix, curves: &[Curve]) -> Vec<f64> {
        let mut s = vec![0.0f64; m.y.len()];
        for i in 0..m.n_ions {
            for (j, c) in curves.iter().enumerate() {
                let rt = m.rt[i * m.runs + j];
                s[i * m.runs + j] = c.at(rt.is_finite().then_some(rt));
            }
        }
        s
    }

    fn reference_deviations(m: &Matrix, s: &[f64], need: usize) -> (Vec<f64>, Vec<f64>) {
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

    fn reference_fit_run(pts: &[(f64, f64, f64)]) -> Curve {
        let n_all = pts.len();
        if n_all < MIN_IONS {
            return Curve {
                n_fit: n_all,
                ..Curve::default()
            };
        }
        let mut all: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let global = median(&mut all);
        let mut timed: Vec<(f64, f64, f64)> =
            pts.iter().copied().filter(|p| p.1.is_finite()).collect();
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

    fn deviations(m: &Matrix, s: &[f64], need: usize, mask: Option<&[bool]>) -> Vec<f64> {
        let r = m.runs;
        let mut dev = vec![f64::NAN; m.y.len()];
        if r == 0 || m.n_ions == 0 {
            return dev;
        }
        dev[..m.n_ions * r]
            .par_chunks_exact_mut(r)
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(r),
                |vals, (i, dev_row)| {
                    if mask.is_some_and(|st| !st[i]) {
                        return;
                    }
                    let y_row = &m.y[i * r..(i + 1) * r];
                    let s_row = &s[i * r..(i + 1) * r];
                    vals.clear();
                    let mut any_nonfinite_z = false;
                    for (&y, &sv) in y_row.iter().zip(s_row) {
                        if y.is_finite() {
                            let z = y - sv;
                            if z.is_finite() {
                                vals.push(z);
                            } else {
                                any_nonfinite_z = true;
                            }
                        }
                    }
                    let summary = IonLoo::from_vals(vals, any_nonfinite_z, need);
                    for ((&y, &sv), d) in y_row.iter().zip(s_row).zip(dev_row.iter_mut()) {
                        if y.is_finite() {
                            if let Some(v) = summary.deviation(y, y - sv) {
                                *d = v;
                            }
                        }
                    }
                },
            );
        dev
    }

    fn reference_stable_set(m: &Matrix, s: &[f64], rank: Option<usize>) -> (Vec<bool>, StableInfo) {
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
            return reference_stable_set_of(m, s, rank);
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
            rt: &[],
            n_ions: m.n_ions,
            runs: rl,
        };
        reference_stable_set_of(&sub, &sl, rank.map(|k| k.min(rl.saturating_sub(2))))
    }

    fn reference_stable_set_of(
        m: &Matrix,
        s: &[f64],
        rank: Option<usize>,
    ) -> (Vec<bool>, StableInfo) {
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
        let mut x: Vec<f64> = (0..k)
            .map(|c| {
                let mut col: Vec<f64> = top.iter().map(|&ci| t[ci * k + c]).collect();
                median(&mut col)
            })
            .collect();
        let h2 = sigma * sigma;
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

    fn reference_fit(m: &Matrix, rank: Option<usize>) -> StableFit {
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
            let s = reference_shift_matrix(m, &curves);
            let (dev, ab) = reference_deviations(m, &s, need);
            let stable = if pass > 0 {
                let (st, info) = reference_stable_set(m, &s, rank);
                let fits = info.n_stable >= MIN_IONS;
                passes.push(info);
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
                    reference_fit_run(&pts)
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

    fn assert_f64_slice_bit_eq(got: &[f64], want: &[f64], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
        for (idx, (&a, &b)) in got.iter().zip(want).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx} idx {idx}: got {a:?} ({:#018x}) != want {b:?} ({:#018x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    fn assert_stable_fit_bit_eq(got: &StableFit, want: &StableFit, ctx: &str) {
        assert_eq!(
            got.kept_earlier_curves, want.kept_earlier_curves,
            "{ctx}: kept_earlier_curves"
        );
        assert_eq!(got.curves.len(), want.curves.len(), "{ctx}: curves.len");
        for (j, (gc, wc)) in got.curves.iter().zip(&want.curves).enumerate() {
            assert_eq!(gc.fitted, wc.fitted, "{ctx} run {j}: fitted");
            assert_eq!(gc.n_fit, wc.n_fit, "{ctx} run {j}: n_fit");
            assert_eq!(
                gc.global.to_bits(),
                wc.global.to_bits(),
                "{ctx} run {j}: global"
            );
            assert_eq!(gc.knot_n, wc.knot_n, "{ctx} run {j}: knot_n");
            assert_f64_slice_bit_eq(&gc.knot_rt, &wc.knot_rt, &format!("{ctx} run {j} knot_rt"));
            assert_f64_slice_bit_eq(
                &gc.knot_shift,
                &wc.knot_shift,
                &format!("{ctx} run {j} knot_shift"),
            );
            assert_f64_slice_bit_eq(
                &gc.knot_median,
                &wc.knot_median,
                &format!("{ctx} run {j} knot_median"),
            );
            assert_f64_slice_bit_eq(&gc.knot_lo, &wc.knot_lo, &format!("{ctx} run {j} knot_lo"));
            assert_f64_slice_bit_eq(&gc.knot_hi, &wc.knot_hi, &format!("{ctx} run {j} knot_hi"));
        }
        assert_eq!(got.passes.len(), want.passes.len(), "{ctx}: passes.len");
        for (p, (gp, wp)) in got.passes.iter().zip(&want.passes).enumerate() {
            assert_eq!(gp.k, wp.k, "{ctx} pass {p}: k");
            assert_eq!(gp.n_complete, wp.n_complete, "{ctx} pass {p}: n_complete");
            assert_eq!(gp.n_stable, wp.n_stable, "{ctx} pass {p}: n_stable");
            assert_f64_slice_bit_eq(
                &gp.eigenvalues,
                &wp.eigenvalues,
                &format!("{ctx} pass {p} eigenvalues"),
            );
            if !(gp.sigma.is_nan() && wp.sigma.is_nan()) {
                assert_eq!(
                    gp.sigma.to_bits(),
                    wp.sigma.to_bits(),
                    "{ctx} pass {p}: sigma"
                );
            }
        }
    }

    #[test]
    fn deviations_are_bit_identical_to_the_reference() {
        let mut rng = Rng(0x51A8_1E5E_ED12_3456);
        let levels = [-1.5f64, 0.0, 2.5];
        let signed_zeros = [-0.0f64, 0.0];
        let nonfinite = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

        for &r in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31] {
            if r == 0 {
                let empty = Matrix {
                    y: &[],
                    rt: &[],
                    n_ions: 0,
                    runs: 0,
                };
                assert!(deviations(&empty, &[], 0, None).is_empty());
                let zero_runs = Matrix {
                    y: &[],
                    rt: &[],
                    n_ions: 3,
                    runs: 0,
                };
                assert!(deviations(&zero_runs, &[], 2, Some(&[true, false, true])).is_empty());
                continue;
            }

            let mut y = Vec::new();
            let mut s = Vec::new();
            let mut push_row = |y_row: &[f64], s_row: &[f64]| {
                y.extend_from_slice(y_row);
                s.extend_from_slice(s_row);
            };
            let mut yr = vec![f64::NAN; r];
            let mut sr = vec![0.0f64; r];

            // Random densities: 0.0, 0.25, 0.5, 0.8, 1.0.
            for &density in &[0.0f64, 0.25, 0.5, 0.8, 1.0] {
                for _ in 0..8 {
                    for j in 0..r {
                        yr[j] = if rng.uniform() < density {
                            15.0 + 5.0 * rng.normal()
                        } else {
                            f64::NAN
                        };
                        sr[j] = 0.5 * rng.normal();
                    }
                    push_row(&yr, &sr);
                }
            }

            // Heavy duplicates across 3 discrete levels (exercises lo==mid, mid==hi,
            // lo==mid==hi, and lo==hi).
            for _ in 0..16 {
                for j in 0..r {
                    yr[j] = if rng.uniform() < 0.85 {
                        levels[(rng.uniform() * 3.0) as usize % 3]
                    } else {
                        f64::NAN
                    };
                    sr[j] = 0.0;
                }
                push_row(&yr, &sr);
            }
            // All-equal rows.
            for &lv in &levels {
                yr.fill(lv);
                sr.fill(0.0);
                push_row(&yr, &sr);
            }

            // Mixed signed zeros (`-0.0` vs `+0.0`) with even and odd finite counts.
            for neg_count in 0..=r {
                for (j, slot) in yr.iter_mut().enumerate() {
                    *slot = signed_zeros[usize::from(j >= neg_count)];
                }
                sr.fill(0.0);
                push_row(&yr, &sr);
                if r >= 2 {
                    yr[r - 1] = f64::NAN;
                    push_row(&yr, &sr);
                }
            }

            // Degenerate non-finite `s_row[j]` (`NaN`/`Inf`/`-Inf`) with finite `y_row[j]`,
            // including explicit `k == 1` rows (paired with `need <= 2`).
            for &nf in &nonfinite {
                yr.fill(10.0);
                sr.fill(0.0);
                sr[0] = nf;
                push_row(&yr, &sr);

                if r >= 2 {
                    yr.fill(f64::NAN);
                    sr.fill(0.0);
                    yr[0] = 12.0;
                    sr[0] = nf;
                    yr[1] = 10.0;
                    sr[1] = 0.5;
                    push_row(&yr, &sr);
                }
                if r >= 3 {
                    yr.fill(f64::NAN);
                    sr.fill(0.0);
                    yr[0] = 12.0;
                    sr[0] = nf;
                    yr[1] = 10.0;
                    yr[2] = 11.0;
                    push_row(&yr, &sr);
                }
                if r >= 4 {
                    yr.fill(f64::NAN);
                    sr.fill(0.0);
                    yr[0] = 12.0;
                    sr[0] = nf;
                    yr[1] = -0.0;
                    yr[2] = 0.0;
                    yr[3] = 1.0;
                    push_row(&yr, &sr);
                }
            }

            // Overflowing `y - s` with finite `y` and finite `s`.
            if r >= 2 {
                yr.fill(1.0);
                sr.fill(0.0);
                yr[0] = f64::MAX;
                sr[0] = -f64::MAX;
                push_row(&yr, &sr);
            }

            let n_ions = y.len() / r;
            let m = Matrix {
                y: &y,
                rt: &[],
                n_ions,
                runs: r,
            };
            let mask: Vec<bool> = (0..n_ions).map(|i| i % 3 != 1).collect();

            for &need in &[0usize, 1, 2, min_runs(r), r, r + 1] {
                let want = reference_deviations(&m, &s, need).0;
                let got_all = deviations(&m, &s, need, None);
                assert_f64_slice_bit_eq(&got_all, &want, &format!("r={r} need={need} mask=None"));
                let got_masked = deviations(&m, &s, need, Some(&mask));
                for (i, &keep) in mask.iter().enumerate() {
                    let g_row = &got_masked[i * r..(i + 1) * r];
                    if keep {
                        assert_f64_slice_bit_eq(
                            g_row,
                            &want[i * r..(i + 1) * r],
                            &format!("r={r} need={need} ion={i} kept"),
                        );
                    } else {
                        assert!(
                            g_row.iter().all(|v| v.is_nan()),
                            "r={r} need={need} ion={i} masked out row should be all NaN"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fit_is_bit_identical_to_the_reference_without_ab() {
        // (a) Multi-species case with intentional `(rt, dev)` ties having distinct `ab`.
        let mut rng = Rng(0xA11_71E5);
        let (n_a, r_a) = (1000usize, 5usize);
        let loads_a = [0.0, 0.5, -0.5, 0.75, -0.25];
        let (mut y_a, mut rt_a) = (vec![0.0; n_a * r_a], vec![0.0; n_a * r_a]);
        for pair in 0..(n_a / 2) {
            let base = (16.0 + 4.0 * rng.uniform()) * 1024.0;
            let base = base.round() / 1024.0;
            let species_shift = if pair.is_multiple_of(5) { 1.0 } else { 0.0 };
            let rt = (pair / 2) as f64;
            for j in 0..r_a {
                let noise = (0.03 * rng.normal() * 1024.0).round() / 1024.0;
                let s = if j >= 3 { species_shift } else { 0.0 };
                let v = base + loads_a[j] + s + noise;
                let i0 = 2 * pair;
                let i1 = i0 + 1;
                y_a[i0 * r_a + j] = v;
                // Exact +4.0 shift gives identical `y - ref` deviation with distinct `ab`.
                y_a[i1 * r_a + j] = v + 4.0;
                rt_a[i0 * r_a + j] = rt;
                rt_a[i1 * r_a + j] = rt;
            }
        }

        // (b) Blank run alongside 5 loaded runs.
        const N_B: usize = 900;
        let (y5, rt5) = runs(N_B, &[0.0, 0.5, -0.5, 1.0, -1.0], 0.03, 7);
        let (mut y_b, mut rt_b) = (vec![f64::NAN; N_B * 6], vec![f64::NAN; N_B * 6]);
        for i in 0..N_B {
            y_b[i * 6..i * 6 + 5].copy_from_slice(&y5[i * 5..i * 5 + 5]);
            rt_b[i * 6..i * 6 + 5].copy_from_slice(&rt5[i * 5..i * 5 + 5]);
        }

        // (c) `!fits` early-break case (<200 complete ions).
        const N_C: usize = 800;
        let (mut y_c, rt_c) = runs(N_C, &[0.0, 0.8, -0.8, 0.3], 0.03, 3);
        for i in 150..N_C {
            y_c[i * 4 + i % 4] = f64::NAN;
        }

        // (d) Zero-noise case.
        const N_D: usize = 800;
        let (y_d, rt_d) = runs(N_D, &[0.0, 1.0, -1.0, 0.25], 0.0, 11);

        let cases = [
            ("multi_species_ties", &y_a, &rt_a, n_a, r_a, false),
            ("blank_run", &y_b, &rt_b, N_B, 6, false),
            ("too_few_stable", &y_c, &rt_c, N_C, 4, true),
            ("zero_noise", &y_d, &rt_d, N_D, 4, false),
        ];
        for (name, y, rt, n_ions, r, expect_kept) in cases {
            let m = Matrix {
                y,
                rt,
                n_ions,
                runs: r,
            };
            for rank in [None, Some(1)] {
                let got = fit(&m, rank);
                let want = reference_fit(&m, rank);
                assert_stable_fit_bit_eq(&got, &want, &format!("{name} rank={rank:?}"));
                assert_eq!(got.kept_earlier_curves, expect_kept, "{name} rank={rank:?}");
                assert_eq!(got.passes.len(), ITERATIONS, "{name} rank={rank:?}");
            }
        }
    }

    #[test]
    fn ion_loo_and_streaming_stable_set_are_bit_identical_on_blank_sparse_and_degenerate_cases() {
        assert!(
            std::mem::size_of::<IonLoo>() <= 48,
            "IonLoo grew to {} bytes",
            std::mem::size_of::<IonLoo>()
        );

        // 1. Multiple blank runs (2 blanks + 5 loaded runs) with rank=Some(4) (clamped to rl-2=3)
        //    and rank=None.
        const N1: usize = 900;
        let (y5, rt5) = runs(N1, &[0.0, 0.4, -0.4, 0.8, -0.6], 0.04, 101);
        let (mut y1, mut rt1) = (vec![f64::NAN; N1 * 7], vec![f64::NAN; N1 * 7]);
        for i in 0..N1 {
            y1[i * 7..i * 7 + 5].copy_from_slice(&y5[i * 5..i * 5 + 5]);
            rt1[i * 7..i * 7 + 5].copy_from_slice(&rt5[i * 5..i * 5 + 5]);
            if i < 40 {
                // Blank run 5 has only 40 ions (< MIN_IONS).
                y1[i * 7 + 5] = 14.0 + (i as f64) * 0.01;
                rt1[i * 7 + 5] = i as f64;
            }
        }
        let m1 = Matrix {
            y: &y1,
            rt: &rt1,
            n_ions: N1,
            runs: 7,
        };
        for rank in [None, Some(4)] {
            let got = fit(&m1, rank);
            let want = reference_fit(&m1, rank);
            assert_stable_fit_bit_eq(&got, &want, &format!("two_blanks rank={rank:?}"));
            assert!(!got.kept_earlier_curves);
            assert_eq!(got.passes.last().unwrap().k, rank.map_or(1, |k| k.min(3)));
        }

        // 2. All-blank runs (live.is_empty(), rl == 0) and single live run (rl == 1).
        let (mut y_all_blank, mut rt_all_blank) =
            (vec![f64::NAN; 100 * 4], vec![f64::NAN; 100 * 4]);
        for i in 0usize..100 {
            for j in 0usize..4 {
                if (i + j).is_multiple_of(2) {
                    y_all_blank[i * 4 + j] = 15.0 + (i as f64) * 0.02 + (j as f64) * 0.1;
                    rt_all_blank[i * 4 + j] = i as f64;
                }
            }
        }
        let m_all_blank = Matrix {
            y: &y_all_blank,
            rt: &rt_all_blank,
            n_ions: 100,
            runs: 4,
        };
        assert_stable_fit_bit_eq(
            &fit(&m_all_blank, None),
            &reference_fit(&m_all_blank, None),
            "all_blank",
        );

        let (mut y_one_live, mut rt_one_live) = (vec![f64::NAN; 250 * 4], vec![f64::NAN; 250 * 4]);
        for i in 0..250 {
            y_one_live[i * 4] = 16.0 + (i as f64) * 0.01;
            rt_one_live[i * 4] = i as f64;
            if i < 50 {
                y_one_live[i * 4 + 1] = 16.5 + (i as f64) * 0.01;
                rt_one_live[i * 4 + 1] = i as f64;
            }
        }
        let m_one_live = Matrix {
            y: &y_one_live,
            rt: &rt_one_live,
            n_ions: 250,
            runs: 4,
        };
        assert_stable_fit_bit_eq(
            &fit(&m_one_live, None),
            &reference_fit(&m_one_live, None),
            "one_live_run",
        );

        // 3. Sparse cohort where ~70% of ions fail `need` (exercises active-ion compaction).
        const N3: usize = 1200;
        let r3 = 6usize;
        let (mut y3, mut rt3) = runs(N3, &[0.0, 0.3, -0.3, 0.6, -0.6, 0.1], 0.03, 303);
        let mut rng = Rng(0x5A95_E001);
        for i in 0..N3 {
            if i >= 360 {
                // Keep only 1 or 2 runs (< min_runs(6) = 3).
                let keep_a = i % r3;
                let keep_b = (i + 2) % r3;
                for j in 0..r3 {
                    if j != keep_a && j != keep_b {
                        y3[i * r3 + j] = f64::NAN;
                    }
                }
            } else if rng.uniform() < 0.05 {
                rt3[i * r3 + (i % r3)] = f64::NAN;
            }
        }
        let m3 = Matrix {
            y: &y3,
            rt: &rt3,
            n_ions: N3,
            runs: r3,
        };
        for rank in [None, Some(2)] {
            assert_stable_fit_bit_eq(
                &fit(&m3, rank),
                &reference_fit(&m3, rank),
                &format!("sparse_70pct rank={rank:?}"),
            );
        }

        // 4. Mixed NaN retention times, signed zeros, and empty n_ions == 0 matrix.
        const N4: usize = 600;
        let r4 = 4usize;
        let mut y4 = vec![0.0f64; N4 * r4];
        let mut rt4 = vec![0.0f64; N4 * r4];
        for i in 0..N4 {
            for j in 0..r4 {
                y4[i * r4 + j] = if i < 200 {
                    if (i + j).is_multiple_of(2) {
                        -0.0
                    } else {
                        0.0
                    }
                } else {
                    15.0 + (i % 50) as f64 * 0.1 + [0.0, 0.2, -0.2, 0.5][j]
                };
                rt4[i * r4 + j] = if (i + j).is_multiple_of(7) {
                    f64::NAN
                } else {
                    (i % 40) as f64
                };
            }
        }
        let m4 = Matrix {
            y: &y4,
            rt: &rt4,
            n_ions: N4,
            runs: r4,
        };
        assert_stable_fit_bit_eq(
            &fit(&m4, None),
            &reference_fit(&m4, None),
            "mixed_nan_rt_signed_zeros",
        );

        let empty = Matrix {
            y: &[],
            rt: &[],
            n_ions: 0,
            runs: 4,
        };
        assert_stable_fit_bit_eq(
            &fit(&empty, None),
            &reference_fit(&empty, None),
            "empty_ions",
        );
    }

    /// Verbatim pre-QS-3 cyclic Jacobi eigendecomposition for parity testing.
    fn reference_jacobi_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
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

    fn check_eigen_case(label: &str, a: &[f64], n: usize, rel_scale_tol: bool) {
        let (vals, vecs) = symmetric_eigen(a, n);
        let (vals_r, vecs_rows) = symmetric_eigen_rows(a, n);
        let (jvals, _) = reference_jacobi_eigen(a, n);
        assert_eq!(vals.len(), n, "{label}: vals.len");
        assert_eq!(vals_r.len(), n, "{label}: vals_r.len");
        assert_eq!(vecs.len(), n * n, "{label}: vecs.len");
        assert_eq!(vecs_rows.len(), n * n, "{label}: vecs_rows.len");
        for i in 0..n {
            assert_eq!(vals[i].to_bits(), vals_r[i].to_bits(), "{label}: val {i}");
        }
        for j in 0..n {
            for c in 0..n {
                assert_eq!(
                    vecs[j * n + c].to_bits(),
                    vecs_rows[c * n + j].to_bits(),
                    "{label}: transpose ({j},{c})"
                );
            }
        }
        for i in 1..n {
            assert!(
                vals[i - 1].total_cmp(&vals[i]).is_ge(),
                "{label}: not descending at {i}: {} < {}",
                vals[i - 1],
                vals[i]
            );
        }
        let frob = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let tol = if rel_scale_tol && frob > 0.0 {
            1e-12 * frob
        } else {
            1e-12 * frob.max(1.0)
        };
        for i in 0..n {
            let diff = (vals[i] - jvals[i]).abs();
            assert!(
                diff <= tol,
                "{label}: eig[{i}] got={} jacobi={} diff={diff} tol={tol}",
                vals[i],
                jvals[i]
            );
        }
        // ||A V - V diag(vals)||_F <= tol
        let mut res_sq = 0.0f64;
        for c in 0..n {
            for i in 0..n {
                let mut av = 0.0f64;
                for k in 0..n {
                    av += a[i * n + k] * vecs[k * n + c];
                }
                let diff = av - vals[c] * vecs[i * n + c];
                res_sq += diff * diff;
            }
        }
        let res_f = res_sq.sqrt();
        assert!(res_f <= tol, "{label}: residual {res_f} > tol {tol}");
        // ||V^T V - I||_F <= 1e-12
        let mut orth_sq = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0f64;
                for k in 0..n {
                    dot += vecs[k * n + i] * vecs[k * n + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                let diff = dot - want;
                orth_sq += diff * diff;
            }
        }
        let orth_f = orth_sq.sqrt();
        assert!(orth_f <= 1e-12, "{label}: orthogonality {orth_f} > 1e-12");
    }

    #[test]
    fn symmetric_eigen_matches_jacobi_reference_and_orthogonality() {
        let mut rng = Rng(0xE16E_47E5_1234_5678);
        for &n in &[0usize, 1, 2, 3, 4, 5, 8, 16, 48, 96] {
            // 1. Zero matrix.
            check_eigen_case(&format!("zero_n{n}"), &vec![0.0; n * n], n, false);
            if n == 0 {
                continue;
            }
            // 2. Identity.
            let mut eye = vec![0.0f64; n * n];
            for i in 0..n {
                eye[i * n + i] = 1.0;
            }
            check_eigen_case(&format!("id_n{n}"), &eye, n, false);
            // 3. Diagonal with mixed signs and duplicates.
            let mut diag = vec![0.0f64; n * n];
            for i in 0..n {
                diag[i * n + i] = [-3.0, 0.0, 2.5, 2.5, 7.0][i % 5];
            }
            check_eigen_case(&format!("diag_n{n}"), &diag, n, false);
            // 4. Random symmetric indefinite.
            let mut sym = vec![0.0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let v = rng.uniform() * 4.0 - 2.0;
                    sym[i * n + j] = v;
                    sym[j * n + i] = v;
                }
            }
            check_eigen_case(&format!("indef_n{n}"), &sym, n, false);
            // 5. Random symmetric PSD and rank-deficient centered `cross`-like matrix.
            let r_cols = n.max(1);
            let mut b = vec![0.0f64; n * r_cols];
            for val in &mut b {
                *val = rng.normal();
            }
            let mut psd = vec![0.0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let mut s = 0.0f64;
                    for k in 0..r_cols {
                        s += b[i * r_cols + k] * b[j * r_cols + k];
                    }
                    psd[i * n + j] = s;
                    psd[j * n + i] = s;
                }
            }
            check_eigen_case(&format!("psd_n{n}"), &psd, n, false);
            // Double-center rows and columns so sum of every row/col is 0 (exact zero eig).
            let row_mean: Vec<f64> = (0..n)
                .map(|i| psd[i * n..(i + 1) * n].iter().sum::<f64>() / n as f64)
                .collect();
            let grand = row_mean.iter().sum::<f64>() / n as f64;
            let mut centered = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    centered[i * n + j] = psd[i * n + j] - row_mean[i] - row_mean[j] + grand;
                }
            }
            check_eigen_case(&format!("zero_rowsum_n{n}"), &centered, n, false);
            // 6. Rank-1 outer product.
            let u: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
            let mut r1 = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    r1[i * n + j] = u[i] * u[j];
                }
            }
            check_eigen_case(&format!("rank1_n{n}"), &r1, n, false);
            // 7. Dense clustered/repeated eigenvalues via Householder similarity.
            if n >= 2 {
                let mut unorm2 = 0.0f64;
                for &x in &u {
                    unorm2 += x * x;
                }
                let h_mat = |x: &[f64]| -> Vec<f64> {
                    let mut h = vec![0.0f64; n * n];
                    for i in 0..n {
                        for j in 0..n {
                            let base = if i == j { 1.0 } else { 0.0 };
                            h[i * n + j] = base - 2.0 * x[i] * x[j] / unorm2;
                        }
                    }
                    h
                };
                let h = h_mat(&u);
                let spec: Vec<f64> = (0..n).map(|i| [1.0, 1.0, 2.0, 2.0, 10.0][i % 5]).collect();
                let mut clust = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in i..n {
                        let mut s = 0.0f64;
                        for k in 0..n {
                            s += h[i * n + k] * spec[k] * h[j * n + k];
                        }
                        clust[i * n + j] = s;
                        clust[j * n + i] = s;
                    }
                }
                check_eigen_case(&format!("clustered_n{n}"), &clust, n, false);
            }
            // 8. Wilkinson tridiagonal matrix.
            if n >= 2 {
                let mut wilk = vec![0.0f64; n * n];
                let mid = (n - 1) as f64 / 2.0;
                for i in 0..n {
                    wilk[i * n + i] = (i as f64 - mid).abs();
                    if i + 1 < n {
                        wilk[i * n + i + 1] = 1.0;
                        wilk[(i + 1) * n + i] = 1.0;
                    }
                }
                check_eigen_case(&format!("wilkinson_n{n}"), &wilk, n, false);
            }
            // 9. Extreme scales (1e-100 and 1e100).
            if n <= 16 {
                for &sc in &[1e-100f64, 1e100f64] {
                    let scaled: Vec<f64> = sym.iter().map(|&x| x * sc).collect();
                    check_eigen_case(&format!("scale_{sc:e}_n{n}"), &scaled, n, true);
                }
            }
        }
    }

    fn reference_stable_set_jacobi(
        m: &Matrix,
        s: &[f64],
        rank: Option<usize>,
    ) -> (Vec<bool>, StableInfo) {
        let r = m.runs;
        let live: Vec<usize> = (0..r)
            .filter(|&j| {
                (0..m.n_ions)
                    .filter(|&i| m.y[i * r + j].is_finite())
                    .count()
                    >= MIN_IONS
            })
            .collect();
        let rl = live.len();
        let (sub_y, sub_s, eff_rank) = if rl == r {
            (m.y.to_vec(), s.to_vec(), rank)
        } else {
            let pick = |v: &[f64]| -> Vec<f64> {
                (0..m.n_ions)
                    .flat_map(|i| live.iter().map(move |&j| v[i * r + j]))
                    .collect()
            };
            (
                pick(m.y),
                pick(s),
                rank.map(|k| k.min(rl.saturating_sub(2))),
            )
        };
        let mut stable = vec![false; m.n_ions];
        let complete: Vec<usize> = (0..m.n_ions)
            .filter(|&i| (0..rl).all(|j| sub_y[i * rl + j].is_finite()))
            .collect();
        let nc = complete.len();
        let mut info = StableInfo {
            n_complete: nc,
            ..StableInfo::default()
        };
        let mut d = vec![0.0f64; nc * rl];
        let mut ab = vec![0.0f64; nc];
        for (ci, &i) in complete.iter().enumerate() {
            let mut zs = 0.0f64;
            let mut ys = 0.0f64;
            for j in 0..rl {
                zs += sub_y[i * rl + j] - sub_s[i * rl + j];
                ys += sub_y[i * rl + j];
            }
            let zm = zs / rl as f64;
            for j in 0..rl {
                d[ci * rl + j] = (sub_y[i * rl + j] - sub_s[i * rl + j]) - zm;
            }
            ab[ci] = ys / rl as f64;
        }
        let n_top = ((nc as f64 * PCA_FRACTION).ceil() as usize).min(nc);
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by(|&a, &b| ab[b].total_cmp(&ab[a]).then(a.cmp(&b)));
        let top: Vec<usize> = order[..n_top].to_vec();
        let nrm: Vec<f64> = top
            .iter()
            .map(|&ci| {
                (0..rl)
                    .map(|j| d[ci * rl + j] * d[ci * rl + j])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        if nrm.len() < 2 || rl < 2 {
            return (stable, info);
        }
        let mut sorted = nrm.clone();
        sorted.sort_by(f64::total_cmp);
        let cut = quantile_sorted(&sorted, PCA_TRIM_QUANTILE);
        let fit_idx: Vec<usize> = top
            .iter()
            .zip(&nrm)
            .filter(|(_, &q)| q <= cut)
            .map(|(&ci, _)| ci)
            .collect();
        let nf = fit_idx.len();
        if nf < 2 {
            return (stable, info);
        }
        let mut mean = vec![0.0f64; rl];
        for &ci in &fit_idx {
            for j in 0..rl {
                mean[j] += d[ci * rl + j];
            }
        }
        for x in mean.iter_mut() {
            *x /= nf as f64;
        }
        let mut cross = vec![0.0f64; rl * rl];
        for &ci in &fit_idx {
            for a in 0..rl {
                let xa = d[ci * rl + a] - mean[a];
                for b in a..rl {
                    cross[a * rl + b] += xa * (d[ci * rl + b] - mean[b]);
                }
            }
        }
        for a in 0..rl {
            for b in 0..a {
                cross[a * rl + b] = cross[b * rl + a];
            }
        }
        let (vals, vecs) = reference_jacobi_eigen(&cross, rl);
        let lam: Vec<f64> = vals[..rl - 1]
            .iter()
            .map(|v| (v / nf as f64).max(0.0))
            .collect();
        let k = match eff_rank {
            Some(k) => k,
            None => {
                let mut l = lam.clone();
                let med = median(&mut l);
                let above = lam.iter().filter(|&&v| v > RANK_FACTOR * med).count();
                above.max(1).min(rl.saturating_sub(2))
            }
        };
        info.k = k;
        info.eigenvalues = lam;
        let mut t = vec![0.0f64; nc * k];
        let mut resid2 = vec![0.0f64; nc];
        for ci in 0..nc {
            for c in 0..k {
                let mut acc = 0.0f64;
                for j in 0..rl {
                    acc += d[ci * rl + j] * vecs[j * rl + c];
                }
                t[ci * k + c] = acc;
            }
            let mut q = 0.0f64;
            for j in 0..rl {
                let mut proj = 0.0f64;
                for c in 0..k {
                    proj += t[ci * k + c] * vecs[j * rl + c];
                }
                let e = d[ci * rl + j] - proj;
                q += e * e;
            }
            resid2[ci] = q;
        }
        let mut rt2: Vec<f64> = top.iter().map(|&ci| resid2[ci]).collect();
        let dof = (rl as f64 - 1.0 - k as f64).max(1.0);
        let sigma = (median(&mut rt2) / dof).sqrt();
        info.sigma = sigma;
        let mut x: Vec<f64> = (0..k)
            .map(|c| {
                let mut col: Vec<f64> = top.iter().map(|&ci| t[ci * k + c]).collect();
                median(&mut col)
            })
            .collect();
        let h2 = sigma * sigma;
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
                if sw <= 0.0 {
                    break;
                }
                let next: Vec<f64> = swx.iter().map(|v| v / sw).collect();
                let step = next
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, |mx, v| if v > mx || v.is_nan() { v } else { mx });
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

    fn reference_fit_jacobi(m: &Matrix, rank: Option<usize>) -> StableFit {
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
            let s = reference_shift_matrix(m, &curves);
            let (dev, ab) = reference_deviations(m, &s, need);
            let stable = if pass > 0 {
                let (st, info) = reference_stable_set_jacobi(m, &s, rank);
                let fits = info.n_stable >= MIN_IONS;
                passes.push(info);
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
                    reference_fit_run(&pts)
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

    fn multi_species_matrix(n_ions: usize, r: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng(seed);
        let (mut y, mut rt) = (vec![0.0f64; n_ions * r], vec![0.0f64; n_ions * r]);
        let half = r / 2;
        for i in 0..n_ions {
            let base = 15.0 + 5.0 * rng.uniform();
            let effect = if i % 4 == 0 { 1.0 * rng.normal() } else { 0.0 };
            for j in 0..r {
                let load = ((j % 5) as f64 - 2.0) * 0.25;
                let sp = if j >= half { effect } else { 0.0 };
                y[i * r + j] = base + load + sp + 0.03 * rng.normal();
                rt[i * r + j] = (i % 300) as f64 + 0.1 * (j as f64);
            }
        }
        (y, rt)
    }

    #[test]
    fn fit_with_householder_ql_matches_jacobi_fit_within_1e12() {
        let assert_close_fit = |got: &StableFit, want: &StableFit, ctx: &str| {
            assert_eq!(
                got.kept_earlier_curves, want.kept_earlier_curves,
                "{ctx}: kept"
            );
            assert_eq!(got.passes.len(), want.passes.len(), "{ctx}: passes.len");
            for (p, (gp, wp)) in got.passes.iter().zip(&want.passes).enumerate() {
                assert_eq!(gp.k, wp.k, "{ctx} pass {p}: k");
                assert_eq!(gp.n_complete, wp.n_complete, "{ctx} pass {p}: n_complete");
                assert_eq!(
                    gp.eigenvalues.len(),
                    wp.eigenvalues.len(),
                    "{ctx} pass {p}: eig.len"
                );
                let eig_scale = wp
                    .eigenvalues
                    .iter()
                    .copied()
                    .fold(1.0f64, |m, v| m.max(v.abs()));
                for (ei, (&ge, &we)) in gp.eigenvalues.iter().zip(&wp.eigenvalues).enumerate() {
                    assert!(
                        (ge - we).abs() <= 1e-12 * eig_scale,
                        "{ctx} pass {p} eig[{ei}]: {ge} vs {we}"
                    );
                }
                assert!(
                    (gp.sigma - wp.sigma).abs() <= 1e-12 * wp.sigma.abs().max(1.0),
                    "{ctx} pass {p}: sigma {} vs {}",
                    gp.sigma,
                    wp.sigma
                );
            }
            assert_eq!(got.curves.len(), want.curves.len(), "{ctx}: curves.len");
            for (j, (gc, wc)) in got.curves.iter().zip(&want.curves).enumerate() {
                assert_eq!(gc.fitted, wc.fitted, "{ctx} run {j}: fitted");
                assert!(
                    (gc.global - wc.global).abs() <= 1e-12 * wc.global.abs().max(1.0),
                    "{ctx} run {j}: global {} vs {}",
                    gc.global,
                    wc.global
                );
                assert_eq!(
                    gc.knot_shift.len(),
                    wc.knot_shift.len(),
                    "{ctx} run {j}: knots"
                );
                for (b, (&gs, &ws)) in gc.knot_shift.iter().zip(&wc.knot_shift).enumerate() {
                    assert!(
                        (gs - ws).abs() <= 1e-12 * ws.abs().max(1.0),
                        "{ctx} run {j} knot {b}: {gs} vs {ws}"
                    );
                }
            }
        };

        for &(n_ions, r, seed) in &[(600usize, 5usize, 17u64), (600, 16, 29), (600, 32, 43)] {
            let (y, rt) = multi_species_matrix(n_ions, r, seed);
            let m = Matrix {
                y: &y,
                rt: &rt,
                n_ions,
                runs: r,
            };
            for rank in [None, Some(2)] {
                let got = fit(&m, rank);
                let want = reference_fit_jacobi(&m, rank);
                assert_close_fit(&got, &want, &format!("ms_r{r}_rank{rank:?}"));
            }
        }

        // Blank run alongside 5 loaded runs.
        const NB: usize = 600;
        let (y5, rt5) = multi_species_matrix(NB, 5, 53);
        let (mut yb, mut rtb) = (vec![f64::NAN; NB * 6], vec![f64::NAN; NB * 6]);
        for i in 0..NB {
            yb[i * 6..i * 6 + 5].copy_from_slice(&y5[i * 5..i * 5 + 5]);
            rtb[i * 6..i * 6 + 5].copy_from_slice(&rt5[i * 5..i * 5 + 5]);
        }
        let mb = Matrix {
            y: &yb,
            rt: &rtb,
            n_ions: NB,
            runs: 6,
        };
        assert_close_fit(
            &fit(&mb, None),
            &reference_fit_jacobi(&mb, None),
            "blank_run",
        );

        // `rl == 2` exercises the `k == 0` guard directly (both `r == 2` and 3 blank runs).
        let (y2, rt2) = runs(500, &[0.0, 0.7], 0.03, 61);
        let m2 = Matrix {
            y: &y2,
            rt: &rt2,
            n_ions: 500,
            runs: 2,
        };
        for rank in [None, Some(0)] {
            let got = fit(&m2, rank);
            assert!(got.passes.iter().all(|p| p.k == 0));
            assert_close_fit(
                &got,
                &reference_fit_jacobi(&m2, rank),
                &format!("rl2_rank{rank:?}"),
            );
        }
        let (mut y2b, mut rt2b) = (vec![f64::NAN; 500 * 5], vec![f64::NAN; 500 * 5]);
        for i in 0..500 {
            y2b[i * 5..i * 5 + 2].copy_from_slice(&y2[i * 2..i * 2 + 2]);
            rt2b[i * 5..i * 5 + 2].copy_from_slice(&rt2[i * 2..i * 2 + 2]);
        }
        let m2b = Matrix {
            y: &y2b,
            rt: &rt2b,
            n_ions: 500,
            runs: 5,
        };
        let got_2b = fit(&m2b, None);
        assert!(got_2b.passes.iter().all(|p| p.k == 0));
        assert_close_fit(
            &got_2b,
            &reference_fit_jacobi(&m2b, None),
            "rl2_with_blanks",
        );

        // Slab-straddling `nc = 600` (`nf ~ 285 > 2 * 128`), `r = 20`.
        let (y20, rt20) = multi_species_matrix(600, 20, 71);
        let m20 = Matrix {
            y: &y20,
            rt: &rt20,
            n_ions: 600,
            runs: 20,
        };
        assert_close_fit(
            &fit(&m20, None),
            &reference_fit_jacobi(&m20, None),
            "slab_r20",
        );
    }

    #[test]
    fn fit_run_and_cross_multi_slab_bit_identical_to_reference() {
        // `nc = 600` -> `n_top = 300`, `nf ~ 285 > 2 * SLAB_IONS (128)`, and `r = 42` satisfies
        // `rl >= 16 && 128 * 42 * 42 = 225_792 >= 200_000` so parallel slabbed `cross` runs.
        let (y, rt) = multi_species_matrix(600, 42, 0xC055_42A1);
        let m = Matrix {
            y: &y,
            rt: &rt,
            n_ions: 600,
            runs: 42,
        };
        assert_stable_fit_bit_eq(
            &fit(&m, None),
            &reference_fit(&m, None),
            "multi_slab_r42_auto",
        );
        assert_stable_fit_bit_eq(
            &fit(&m, Some(3)),
            &reference_fit(&m, Some(3)),
            "multi_slab_r42_k3",
        );

        let (y2, rt2) = runs(500, &[0.0, 0.7], 0.03, 0x2222);
        let m2 = Matrix {
            y: &y2,
            rt: &rt2,
            n_ions: 500,
            runs: 2,
        };
        assert_stable_fit_bit_eq(&fit(&m2, None), &reference_fit(&m2, None), "rl2_k0_bit_eq");
    }
}
