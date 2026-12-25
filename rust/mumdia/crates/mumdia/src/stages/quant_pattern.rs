//! The profile-centred window (`quant.window_centre = "profile"`) and the pattern-fit
//! fragment rules (`quant.fragment_selection = "pattern_fit"` / `"pattern_profile"`),
//! docs/12_quant_lfq_align_mbr_report_audit.md, "Profile-centred window and pattern fit".
//!
//! Profile-centred window. Per candidate and run, the raw traces of the 6 fragments with
//! the highest library intensity (ties in row order; a fragment without a trace adds
//! nothing) are summed sample by sample around the sample `k` nearest the identification
//! apex. The window centre is `k + s`, where `s` in `0, -1, +1, -2, +2` (in that order)
//! maximises the sum over the 3-sample block centred on `k + s`; a later `s` must beat
//! the best so far by a relative 1e-9, so ties go to the smaller shift. Every fragment of
//! the candidate is then integrated over the fixed window around that one centre.
//!
//! Pattern fit. Per candidate, `p[f] = predicted_intensity^1.5` is the fallback library
//! pattern (replaced by the 5-parameter label-free instrument transfer curve when
//! `quant.pattern_frag_cal` is enabled), the same in every run. The fragment set `S` is the
//! 12 fragments with the largest `p` (`p > 0`) among those observed in at least one run of
//! the experiment, the same set in every run; `scale` is the sum of `p` over the 3 largest of
//! them. Window samples `x[f, t]` (the `2h + 1` samples around the centre,
//! `h = fixed_scan_halfwidth`) are modelled as `mu = p[f] g[t]`, a rank-1 fragment x time
//! model with a free elution profile `g`, with the noise variance
//! `phi_cell mu + (0.5 mu)^2 + phi_cell^2`, `phi_cell = phi / dt`. Seven passes of
//! `g[t] = sum_f W x / sum_f W p` with Huber weights (`1.25` standard deviations) on the
//! standardised residuals. `pattern_profile` reports `scale x` the trapezoid of `g`.
//! `pattern_fit` winsorises every cell at `mu + 1.25 sd`, integrates the winsorised traces,
//! and fits those areas to the pattern the same way (`c = sum w a / sum w p`, variance
//! `phi mu + (0.5 mu)^2 + phi^2`, seven passes); it reports `c x scale`.
//!
//! `phi` is one dispersion per experiment ([`dispersion_label_free`]): per candidate in at
//! least 3 runs, each run's fragment areas are divided by the run's share of the
//! candidate's total area, and per fragment the variance over the runs of those
//! normalised areas, corrected for the degree of freedom the scale took, is divided by
//! their mean. `phi` is the median of that ratio over the cells whose mean lies between
//! the 20th and 60th percentile of the means. It reads no condition or species label.
//! `dt` is the median sample spacing within `2h` samples of every window centre.
//!
//! Arithmetic follows the prototype it was confirmed with: trapezoid weights in f64 from
//! the f32 retention times, sums in fragment order, numpy's linear quantile and median.
//! Determinism: every reduction runs in one thread over a fixed order, and every map is
//! ordered.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use mumdia_io::table::TableFile;

/// Extract `(is_y_ion, is_charge_2)` flags from a fragment name (e.g., `y7^2`, `b5`, `y4_2`).
#[inline]
pub fn frag_flags(name: &str) -> (bool, bool) {
    let is_y = name.starts_with('y');
    let is_z2 = name.contains("^2") || name.contains("_2") || name.contains("+2");
    (is_y, is_z2)
}

fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v < 1e-12 || !max_v.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        let piv_row = a[col];
        for r in (col + 1)..N {
            let f = a[r][col] / diag;
            a[r][col] = 0.0;
            for (dst, &src) in a[r][(col + 1)..].iter_mut().zip(&piv_row[(col + 1)..]) {
                *dst -= f * src;
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; N];
    for r in (0..N).rev() {
        let mut s = b[r];
        for c in (r + 1)..N {
            s -= a[r][c] * x[c];
        }
        let v = s / a[r][r];
        if !v.is_finite() {
            return None;
        }
        x[r] = v;
    }
    Some(x)
}

/// One fragment observation for [`fit_global_frag_cal`]: `(area, pred, mz, is_y, is_z2)`.
pub type FragCalObs = (f64, f64, f64, bool, bool);

/// Normalized m/z clamp (`m = (mz - 600) / 500`, corresponding to `200..=1350 m/z`) for
/// the quadratic m/z term in [`fit_global_frag_cal`] and [`PatternFit::calibrated_pred`],
/// preventing quadratic extrapolation blow-up on heavy fragments (`m/z > 1350`).
const FRAG_CAL_MZ_CLAMP: (f64, f64) = (-0.8, 1.5);

/// Fit the label-free 5-parameter global instrument fragment transfer curve:
/// `ln(area) ~ beta[0]*ln(pred) + beta[1]*m + beta[2]*m^2 + beta[3]*is_y + beta[4]*is_z2`
/// (`m = clamp((mz - 600) / 500, -0.8, 1.5)`, i.e. `200..=1350 m/z`), within-candidate centred
/// and outlier-trimmed at `|d - med| < 1.5`.
///
/// Input: per-candidate slice of `(area, pred, mz, is_y, is_z2)`. Returns `None` when fewer
/// than 100 candidates or 500 trimmed fragments are available.
pub fn fit_global_frag_cal(by_cand: &[Vec<FragCalObs>]) -> Option<([f64; 5], usize, usize)> {
    let mut xtx = [[0.0f64; 5]; 5];
    let mut xty = [0.0f64; 5];
    let mut n_cands = 0usize;
    let mut n_frags = 0usize;
    let mut d0_buf: Vec<f64> = Vec::with_capacity(24);
    let mut kept: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(24);
    for list in by_cand {
        if list.len() < 5 {
            continue;
        }
        d0_buf.clear();
        for &(a, p, mz, _, _) in list {
            if a > 0.0 && a.is_finite() && p > 0.0 && p.is_finite() && mz.is_finite() {
                d0_buf.push(a.ln() - p.ln());
            }
        }
        if d0_buf.len() < 5 {
            continue;
        }
        let med = median(&mut d0_buf);
        kept.clear();
        for &(a, p, mz, iy, iz2) in list {
            if a > 0.0 && a.is_finite() && p > 0.0 && p.is_finite() && mz.is_finite() {
                let la = a.ln();
                let lp = p.ln();
                if (la - lp - med).abs() < 1.5 {
                    let m = ((mz - 600.0) / 500.0).clamp(FRAG_CAL_MZ_CLAMP.0, FRAG_CAL_MZ_CLAMP.1);
                    kept.push((
                        la,
                        lp,
                        m,
                        m * m,
                        if iy { 1.0 } else { 0.0 },
                        if iz2 { 1.0 } else { 0.0 },
                    ));
                }
            }
        }
        if kept.len() < 5 {
            continue;
        }
        let k = kept.len() as f64;
        let (mut ma, mut mp, mut mm, mut mm2, mut my, mut mz2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for &(a, p, m, m2, y, z2) in &kept {
            ma += a;
            mp += p;
            mm += m;
            mm2 += m2;
            my += y;
            mz2 += z2;
        }
        ma /= k;
        mp /= k;
        mm /= k;
        mm2 /= k;
        my /= k;
        mz2 /= k;
        for &(a, p, m, m2, y, z2) in &kept {
            let yv = a - ma;
            let xv = [p - mp, m - mm, m2 - mm2, y - my, z2 - mz2];
            for r in 0..5 {
                xty[r] += xv[r] * yv;
                for c in 0..5 {
                    xtx[r][c] += xv[r] * xv[c];
                }
            }
        }
        n_cands += 1;
        n_frags += kept.len();
    }
    if n_cands < 100 || n_frags < 500 {
        return None;
    }
    let ridge = 1e-3 * (n_frags as f64);
    let mut a5 = xtx;
    for (r, row) in a5.iter_mut().enumerate().skip(1) {
        row[r] += ridge;
    }
    a5[0][0] += 1e-6 * (n_frags as f64);
    let sol = solve_linear(a5, xty)?;
    let beta = [
        sol[0].clamp(0.75, 1.35),
        sol[1].clamp(-1.0, 1.0),
        sol[2].clamp(-1.0, 1.0),
        sol[3].clamp(-1.0, 1.0),
        sol[4].clamp(-1.0, 1.0),
    ];
    Some((beta, n_cands, n_frags))
}

/// Fast non-cryptographic hasher for internal integer-keyed maps (`u32`, `u64`, `(u32, u32)`).
/// Uses a SplitMix64 avalanche finalizer so packed keys like `((cid as u64) << 16) | fid`
/// mix high candidate bits into BOTH the low bucket-index bits and the high 7-bit H2 tag
/// of hashbrown (plain multiplicative FxHash leaves the low 16 bits dependent only on `fid`!).
#[derive(Default)]
pub(crate) struct FastIntHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl std::hash::Hasher for FastIntHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(FX_K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(FX_K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(FX_K);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(FX_K);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(FX_K);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // SplitMix64 bijective finalizer: full avalanche in ~3 cycles.
        let mut h = self.0;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }
}

pub(crate) type FastMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastIntHasher>>;
pub(crate) type FastSet<K> =
    std::collections::HashSet<K, std::hash::BuildHasherDefault<FastIntHasher>>;

/// Fragments whose summed trace places the profile-centred window.
pub const PROFILE_FRAGMENTS: usize = 6;
/// The profile-centred window moves by at most this many samples.
pub const PROFILE_SEARCH: usize = 2;
/// Samples either side of the block centre that the block sums (a 3-sample block).
const PROFILE_BLOCK_HALF: usize = 1;
/// Samples either side of `k` the summed profile spans.
pub const PROFILE_SPAN: usize = PROFILE_SEARCH + PROFILE_BLOCK_HALF;
/// Relative margin a later shift must beat the best block by.
const PROFILE_TIE: f64 = 1e-9;
/// Scale-invariant intensity compression exponent for `quant.profile_centre_scaled`.
pub const PROFILE_SHIFT_POWER: f64 = 0.25;

/// Fragments of the pattern set `S`.
pub const PATTERN_FRAGMENTS: usize = 12;
/// Fragments whose pattern values set the quantity's scale.
pub const PATTERN_SCALE_FRAGMENTS: usize = 3;
/// Exponent of the library intensity in the pattern (fallback when `frag_cal` is unset).
pub const PATTERN_GAMMA: f64 = 1.5;
/// Relative pattern error in the noise variance.
pub const PATTERN_KAPPA: f64 = 0.5;
/// Huber threshold, in standard deviations of the excess.
pub const PATTERN_HUBER: f64 = 1.25;
/// Reweighting passes (each fit is evaluated once more after the last).
pub const PATTERN_ITERATIONS: usize = 6;
/// The cells whose mean lies between these quantiles of the means estimate `phi`.
const DISPERSION_QUANTILES: (f64, f64) = (0.2, 0.6);
/// A candidate needs this many runs, and this many fragments with a positive area sum, for
/// its cells to estimate `phi`.
pub const DISPERSION_MIN_RUNS: usize = 3;
const DISPERSION_MIN_FRAGMENTS: usize = 3;
/// Floor of the fixed cross-run co-elution fragment weight (`fl + (1 - fl) * clamp(pc, 0, 1)`).
pub const ELUTION_CORR_FLOOR: f64 = 0.35;
/// Floor added to the symmetrised flat-top pooled elution profile before raising to `alpha`.
pub const ELUTION_KERNEL_EPS: f64 = 0.05;
/// Exponent of the symmetrised flat-top cross-run elution kernel (`quant.pattern_elution_kernel`).
pub const ELUTION_FLATTOP_ALPHA: f64 = 0.35;
/// Damping factor for two-sided edge-baseline subtraction (`quant.pattern_edge_baseline`).
pub const ELUTION_EDGE_LAMBDA: f64 = 0.30;
/// Scale-free Level-1 relative noise floor used in pass 1 before `phi` is estimated.
const PASS1_SCALEFREE_FLOOR: f64 = 0.02;
/// Bayesian first-pass/MBR power-gate exponent for `quant.quant_confidence`: cells recovered
/// only in the second pass (no first-pass identification in that run) raise their pure-quant
/// confidence to this power, preserving clean MBR recoveries while suppressing noisy ones.
pub const MBR_CONFIDENCE_GAMMA: f64 = 1.60;
/// Two-sided Huber iterations for the empirical-template sandwich RSE in `quant.quant_confidence`.
const CONF_HUBER_ITERS: usize = 5;
/// Lower clamp before taking logarithms in the geometric-mean confidence score and aggregation.
const CONF_LOG_FLOOR: f64 = 1e-4;
/// Term weights of `quant.quant_confidence` (sum = 8.5).
const CONF_W_ID: f64 = 0.7;
const CONF_W_COEL: f64 = 1.0;
const CONF_W_RSE: f64 = 1.5;
const CONF_W_CSQ: f64 = 1.5;
const CONF_W_PROF: f64 = 0.8;
const CONF_W_PROM: f64 = 0.7;
const CONF_W_FLANK: f64 = 0.6;
const CONF_W_COEL_DROP: f64 = 0.5;
const CONF_W_HWHM: f64 = 0.5;
const CONF_W_NEFF: f64 = 0.7;
const CONF_TOTAL_WEIGHT: f64 = CONF_W_ID
    + CONF_W_COEL
    + CONF_W_RSE
    + CONF_W_CSQ
    + CONF_W_PROF
    + CONF_W_PROM
    + CONF_W_FLANK
    + CONF_W_COEL_DROP
    + CONF_W_HWHM
    + CONF_W_NEFF;

/// What the cross-run step fits for the pattern rules: the experiment's dispersion, the
/// median sample spacing, and per candidate the fragments observed in at least one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PatternFit {
    /// Area-level dispersion `phi` of `Var = phi x mean`.
    pub phi: f64,
    /// Median spacing (s) of the window samples, which turns `phi` into the sample-level
    /// `phi / dt`.
    pub dt: f64,
    /// Candidate -> names of its fragments observed (with a trace) in at least one run.
    pub observed: BTreeMap<u32, BTreeSet<String>>,
    /// Cells that estimated `phi`, and the cells eligible before the quantile cut.
    pub n_cells: usize,
    pub n_cells_eligible: usize,
    /// `quant.trace_tol_min_snr`: per candidate, its first-pass window areas in every run it
    /// was exported from (fragment id into `names`, area). Empty without the rule.
    pub areas: BTreeMap<u32, Vec<Vec<(u32, f64)>>>,
    /// Fragment names by the ids of `areas`.
    pub names: Vec<String>,
    /// `quant.pattern_coelution_weight` / `quant.quant_confidence`: `sqrt(area)`-weighted
    /// cross-run co-elution correlation per candidate and fragment name. Empty when unused.
    pub pc_bar: BTreeMap<u32, BTreeMap<String, f64>>,
    /// `quant.pattern_elution_kernel` / `quant.pattern_edge_baseline`: peak-normalised
    /// cross-run pooled elution profile per candidate (`sqrt(area)` run weights). Empty when
    /// unused.
    pub gbar: BTreeMap<u32, Vec<f64>>,
    /// `quant.quant_confidence`: per candidate, `(sum_r sqrt(A_r), frag -> sum_r sqrt(A_r) * a_{r,f} / A_r)`
    /// over pass-1 `pattern_area`s for exact leave-one-out empirical fragment templates.
    /// Empty when `quant.quant_confidence` is off.
    pub t_sum: BTreeMap<u32, (f64, BTreeMap<String, f64>)>,
    /// `quant.quant_confidence`: unnormalised `sum_r sqrt(g_area_r) * g_norm_r[t]` per
    /// candidate for exact leave-one-out elution-profile cosine. Empty when off.
    pub gbar_sum: BTreeMap<u32, Vec<f64>>,
    /// `quant.quant_confidence`: cross-run median `peak_hwhm` per candidate (candidates seen
    /// with finite positive HWHM in at least 2 runs). Empty when off.
    pub med_hwhm: BTreeMap<u32, f64>,
    /// `quant.pattern_frag_cal`: label-free 5-parameter global instrument fragment transfer
    /// curve `[gamma, b_mz, b_mz2, b_y, b_z2]`. `None` when disabled or too few candidates.
    pub frag_cal: Option<[f64; 5]>,
}

impl PatternFit {
    /// Transform raw library `pred` intensities with `self.frag_cal` so `pattern_intensity()`
    /// recovers `exp(beta[0]*ln(pred) + beta[1]*m + beta[2]*m^2 + beta[3]*is_y + beta[4]*is_z2)`.
    pub fn calibrated_pred(&self, pred: &[f32], mz: &[f32], names: &[&str]) -> Option<Vec<f32>> {
        let beta = self.frag_cal?;
        let inv_g = 1.0 / PATTERN_GAMMA;
        let n = pred.len();
        let mut lns = vec![f64::NEG_INFINITY; n];
        let mut mx = f64::NEG_INFINITY;
        for f in 0..n {
            let p = pred[f] as f64;
            if !(p > 0.0 && p.is_finite()) {
                continue;
            }
            let mzv = mz.get(f).copied().unwrap_or(600.0) as f64;
            let m = if mzv.is_finite() {
                ((mzv - 600.0) / 500.0).clamp(FRAG_CAL_MZ_CLAMP.0, FRAG_CAL_MZ_CLAMP.1)
            } else {
                0.0
            };
            let (iy, iz2) = names.get(f).map_or((false, false), |s| frag_flags(s));
            let lp = beta[0] * p.ln()
                + beta[1] * m
                + beta[2] * m * m
                + beta[3] * if iy { 1.0 } else { 0.0 }
                + beta[4] * if iz2 { 1.0 } else { 0.0 };
            if lp.is_finite() {
                lns[f] = lp;
                if lp > mx {
                    mx = lp;
                }
            }
        }
        if !mx.is_finite() {
            return None;
        }
        Some(
            lns.into_iter()
                .map(|lp| {
                    if lp.is_finite() {
                        (((lp - mx) * inv_g).exp() as f32).max(1e-30)
                    } else {
                        0.0
                    }
                })
                .collect(),
        )
    }
    /// The sample-level dispersion of the first level.
    pub fn phi_cell(&self) -> f64 {
        self.phi / self.dt
    }

    /// `quant.trace_tol_min_snr`: the median over the runs of `log2(quantity / phi)` of one
    /// candidate, the quantity being the second level of the pattern fit on its first-pass
    /// window areas (not winsorised). `frags` are its fragments `(name, library intensity)`
    /// in slot order. `None` without a quantity in any run.
    pub fn snr_med(&self, cid: u32, frags: &[(&str, f32)]) -> Option<f64> {
        let runs = self.areas.get(&cid)?;
        let seen = self.observed.get(&cid);
        let pred: Vec<f32> = frags.iter().map(|f| f.1).collect();
        let p = pattern_intensity(&pred);
        let ok: Vec<bool> = (0..p.len())
            .map(|f| p[f] > 0.0 && seen.is_some_and(|s| s.contains(frags[f].0)))
            .collect();
        let sel = top_mask(&p, &ok, PATTERN_FRAGMENTS);
        let top = top_mask(&p, &ok, PATTERN_SCALE_FRAGMENTS);
        let scale: f64 = (0..p.len()).filter(|&f| top[f]).map(|f| p[f]).sum();
        let pp: Vec<f64> = (0..p.len())
            .map(|f| if sel[f] { p[f] } else { 0.0 })
            .collect();
        let mut snr: Vec<f64> = runs
            .iter()
            .filter_map(|run| {
                let a: Vec<f64> = frags
                    .iter()
                    .map(|(n, _)| {
                        run.iter()
                            .find(|(id, _)| self.names[*id as usize] == *n)
                            .map_or(0.0, |&(_, v)| if v.is_finite() { v } else { 0.0 })
                    })
                    .collect();
                // One-sided whatever `quant.huber_two_sided`: the threshold was chosen on it.
                let q = fit_areas(&a, &pp, &sel, self.phi, 1.0, false) * scale;
                (q.is_finite() && q > 0.0).then(|| (q / self.phi).log2())
            })
            .collect();
        (!snr.is_empty()).then(|| median(&mut snr))
    }
}

pub use crate::stats::median;

/// numpy's `quantile(..., method = "linear")` of a sorted, non-empty slice.
pub fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    let n = v.len();
    let virt = (n as f64 - 1.0) * q;
    if virt >= (n - 1) as f64 {
        return v[n - 1];
    }
    if virt < 0.0 {
        return v[0];
    }
    let prev = virt.floor();
    let gamma = virt - prev;
    let i = prev as usize;
    let (a, b) = (v[i], v[(i + 1).min(n - 1)]);
    let diff = b - a;
    if gamma >= 0.5 {
        b - diff * (1.0 - gamma)
    } else {
        a + diff * gamma
    }
}

/// The slots of the `n` largest finite library intensities (descending, ties in slot
/// order), returned in slot order.
pub fn top_predicted_slots(preds: &[f32], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..preds.len()).filter(|&i| preds[i].is_finite()).collect();
    order.sort_by(|&a, &b| preds[b].total_cmp(&preds[a]).then(a.cmp(&b)));
    order.truncate(n);
    order.sort_unstable();
    order
}

/// The shift of the profile-centred window from the summed profile `p`, where `p[j]` is
/// the summed intensity at sample `k + j - PROFILE_SPAN` (0 outside the trace).
pub fn profile_shift(p: &[f64; 2 * PROFILE_SPAN + 1]) -> isize {
    let mut best = -1.0f64;
    let mut shift = 0isize;
    for s in [0isize, -1, 1, -2, 2] {
        let c = (s + PROFILE_SPAN as isize) as usize;
        // numpy sums the 3-sample block as a + (b + c).
        let v = p[c - 1] + (p[c] + p[c + 1]);
        if v > best * (1.0 + PROFILE_TIE) {
            best = v;
            shift = s;
        }
    }
    shift
}

/// Trapezoid weights of window samples at retention times `rt` (NaN outside the trace):
/// half of each adjacent spacing, f64; a window with one sample weighs it 1.
pub fn trapezoid_weights(rt: &[f64]) -> Vec<f64> {
    let n = rt.len();
    let mut w = vec![0.0f64; n];
    let finite: Vec<bool> = rt.iter().map(|r| r.is_finite()).collect();
    for c in 0..n.saturating_sub(1) {
        let dt = if finite[c] && finite[c + 1] {
            rt[c + 1] - rt[c]
        } else {
            0.0
        };
        w[c] += 0.5 * dt;
        w[c + 1] += 0.5 * dt;
    }
    if finite.iter().filter(|&&f| f).count() == 1 {
        for (wi, &f) in w.iter_mut().zip(&finite) {
            *wi = if f { 1.0 } else { 0.0 };
        }
    }
    w
}

/// `sum_t x[t] w[t]`, in sample order.
pub fn weighted_area(x: &[f64], w: &[f64]) -> f64 {
    let mut a = 0.0f64;
    for (xi, wi) in x.iter().zip(w) {
        a += xi * wi;
    }
    a
}

/// The `k` slots with the largest `p` among `ok` ones (ties in slot order), largest first.
fn top_order(p: &[f64], ok: &[bool], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..p.len()).filter(|&i| ok[i]).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

/// The `k` slots with the largest `p` among `ok` ones (ties in slot order), as a mask.
fn top_mask(p: &[f64], ok: &[bool], k: usize) -> Vec<bool> {
    let mut m = vec![false; p.len()];
    for i in top_order(p, ok, k) {
        m[i] = true;
    }
    m
}

/// The library intensity the pattern rules weigh each slot by: `pred ^ PATTERN_GAMMA`, a
/// NaN intensity counting as 0.
fn pattern_intensity(pred: &[f32]) -> Vec<f64> {
    pred.iter()
        .map(|&v| {
            let v = v as f64;
            let v = if v.is_nan() { 0.0 } else { v };
            v.powf(PATTERN_GAMMA)
        })
        .collect()
}

/// The slots [`pattern_quantity`] fits (its set `S`), largest library intensity first: the
/// [`PATTERN_FRAGMENTS`] eligible slots with a positive library intensity. The fragment
/// account of quant reads it to say which fragments a pattern quantity came from.
pub fn pattern_fragments(pred: &[f32], eligible: &[bool]) -> Vec<usize> {
    let p = pattern_intensity(pred);
    let ok: Vec<bool> = (0..p.len()).map(|f| p[f] > 0.0 && eligible[f]).collect();
    top_order(&p, &ok, PATTERN_FRAGMENTS)
}

/// Symmetric Huber weight (`PATTERN_HUBER`) on the standardised residual `(x - mu) / sqrt(var)`.
/// Under `two_sided = false`, only positive excess (`x > mu`) is down-weighted.
fn huber_weight(x: f64, mu: f64, var: f64, two_sided: bool) -> f64 {
    let r = (x - mu) / var.sqrt();
    if r.is_nan() {
        return 1.0;
    }
    let ra = if two_sided { r.abs() } else { r.max(0.0) };
    if ra > PATTERN_HUBER {
        PATTERN_HUBER / ra.max(1e-300)
    } else {
        1.0
    }
}

/// `floor` scales the constant term: 1 is the fit's own variance, below 1 the
/// signal-to-noise rule's weak precursors (`quant.trace_tol_min_snr`).
fn noise_var(mu: f64, phi: f64, floor: f64) -> f64 {
    let km = PATTERN_KAPPA * mu;
    let fp = floor * phi;
    phi * mu + km * km + fp * fp
}

/// The second level of the pattern fit: the areas `a` of the fitted slots `fit` against the
/// pattern `pp`, with Huber weights on the excess (`c = sum w a / sum w p`), on either side
/// with `two_sided`, optionally modulated by fixed per-fragment weights `base_w`.
fn fit_areas_weighted(
    a: &[f64],
    pp: &[f64],
    fit: &[bool],
    base_w: &[f64],
    phi: f64,
    floor: f64,
    two_sided: bool,
) -> f64 {
    let nf = a.len();
    let mut wf: Vec<f64> = fit.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
    let mut c = f64::NAN;
    for it in 0..=PATTERN_ITERATIONS {
        let (mut sp, mut sa) = (0.0f64, 0.0f64);
        for f in 0..nf {
            let bw = base_w.get(f).copied().unwrap_or(1.0);
            let w = wf[f] * bw;
            sp += w * pp[f];
            sa += w * a[f];
        }
        c = if sp > 0.0 { sa / sp } else { f64::NAN };
        if it == PATTERN_ITERATIONS {
            break;
        }
        let cc = if c.is_nan() { 0.0 } else { c };
        for f in 0..nf {
            wf[f] = if fit[f] {
                let mu = cc * pp[f];
                huber_weight(a[f], mu, noise_var(mu, phi, floor), two_sided)
            } else {
                0.0
            };
        }
    }
    c
}

fn fit_areas(a: &[f64], pp: &[f64], fit: &[bool], phi: f64, floor: f64, two_sided: bool) -> f64 {
    fit_areas_weighted(a, pp, fit, &[], phi, floor, two_sided)
}

/// Weighted centred Pearson correlation of two slices of equal length under non-negative weights.
fn weighted_pearson(x: &[f64], g: &[f64], tw: &[f64]) -> f64 {
    let tw_sum: f64 = tw.iter().sum();
    if tw_sum <= 0.0 {
        return 0.0;
    }
    let x_bar = weighted_area(x, tw) / tw_sum;
    let g_bar = weighted_area(g, tw) / tw_sum;
    let (mut num, mut vx, mut vg) = (0.0f64, 0.0f64, 0.0f64);
    for ((&xi, &gi), &wi) in x.iter().zip(g).zip(tw) {
        let dx = xi - x_bar;
        let dg = gi - g_bar;
        num += wi * dx * dg;
        vx += wi * dx * dx;
        vg += wi * dg * dg;
    }
    if vx > 0.0 && vg > 0.0 {
        num / (vx * vg).sqrt()
    } else {
        0.0
    }
}

/// Pass-1 scale-free Level-1 summary exported before `phi` is known.
pub struct Pass1ElutionSummary {
    /// Peak-normalised pass-1 elution profile (length `nt`).
    pub g_norm: Vec<f32>,
    /// Trapezoid area of the unnormalised pass-1 elution profile `g`.
    pub g_area: f64,
    /// Total winsorised fragment area over the top-10 fitted fragments in this run.
    pub run_weight: f64,
    /// Weighted Pearson correlation of each slot's winsorised trace with `g` (`NaN` if zero/masked).
    pub corr: Vec<f64>,
}

/// Scale-free Level-1 summary computed during pass 1 (needs no `phi`).
pub fn pass1_elution_summary(
    x: &[f64],
    rt: &[f64],
    pred: &[f32],
    masked: &[bool],
) -> Pass1ElutionSummary {
    let nt = rt.len();
    let nf = pred.len();
    let p = pattern_intensity(pred);
    let ok: Vec<bool> = (0..nf)
        .map(|f| p[f] > 0.0 && !masked.get(f).copied().unwrap_or(false))
        .collect();
    let sel = top_mask(&p, &ok, PATTERN_FRAGMENTS);
    if !sel.iter().any(|&s| s) || nt == 0 {
        return Pass1ElutionSummary {
            g_norm: vec![0.0; nt],
            g_area: 0.0,
            run_weight: 0.0,
            corr: vec![f64::NAN; nf],
        };
    }
    let pp: Vec<f64> = (0..nf).map(|f| if sel[f] { p[f] } else { 0.0 }).collect();
    let tm: Vec<bool> = rt.iter().map(|r| r.is_finite()).collect();
    let tw = trapezoid_weights(rt);

    let mut xmax = 0.0f64;
    for f in 0..nf {
        if !sel[f] {
            continue;
        }
        for t in 0..nt {
            if tm[t] {
                let v = x[f * nt + t];
                if v.is_finite() && v > xmax {
                    xmax = v;
                }
            }
        }
    }
    let fl_sf = (xmax * PASS1_SCALEFREE_FLOOR).max(1e-12);
    let fl2 = fl_sf * fl_sf;

    let mut w = vec![0.0f64; nf * nt];
    for f in 0..nf {
        for t in 0..nt {
            if sel[f] && tm[t] {
                w[f * nt + t] = 1.0;
            }
        }
    }
    let mut g = vec![0.0f64; nt];
    for it in 0..=PATTERN_ITERATIONS {
        for t in 0..nt {
            let (mut den, mut num) = (0.0f64, 0.0f64);
            for f in 0..nf {
                den += w[f * nt + t] * pp[f];
                num += w[f * nt + t] * x[f * nt + t];
            }
            g[t] = if den > 0.0 { num / den } else { 0.0 };
        }
        if it == PATTERN_ITERATIONS {
            break;
        }
        for f in 0..nf {
            for t in 0..nt {
                let i = f * nt + t;
                w[i] = if sel[f] && tm[t] {
                    let mu = pp[f] * g[t];
                    let km = PATTERN_KAPPA * mu;
                    huber_weight(x[i], mu, km * km + fl2, true)
                } else {
                    0.0
                };
            }
        }
    }

    let g_area = weighted_area(&g, &tw);
    let g_max = g.iter().copied().fold(0.0f64, f64::max);
    let g_norm: Vec<f32> = if g_max > 0.0 {
        g.iter().map(|&v| (v / g_max) as f32).collect()
    } else {
        vec![0.0; nt]
    };

    let mut run_weight = 0.0f64;
    let mut corr = vec![f64::NAN; nf];
    let mut row = vec![0.0f64; nt];
    for f in 0..nf {
        if masked.get(f).copied().unwrap_or(false) {
            continue;
        }
        let mut s_pos = 0.0f64;
        for t in 0..nt {
            let xi = x[f * nt + t];
            let v = if sel[f] && tm[t] {
                let mu = pp[f] * g[t];
                let km = PATTERN_KAPPA * mu;
                xi.min(mu + PATTERN_HUBER * (km * km + fl2).sqrt())
            } else {
                xi
            };
            row[t] = v;
            s_pos += v;
        }
        if sel[f] {
            run_weight += weighted_area(&row, &tw);
        }
        if s_pos > 0.0 {
            corr[f] = weighted_pearson(&row, &g, &tw);
        }
    }
    Pass1ElutionSummary {
        g_norm,
        g_area,
        run_weight,
        corr,
    }
}

/// Cross-run elution kernel, two-sided edge-baseline subtraction, and fixed co-elution weights
/// applied in pass 2 of `pattern_fit`.
pub struct ElutionKernel<'a> {
    /// Peak-normalised cross-run pooled elution profile of length `nt` (`None`: uniform kernel).
    pub gbar: Option<&'a [f64]>,
    /// Fixed per-slot co-elution weights in `[0, 1]`; empty means all 1.
    pub frag_weight: &'a [f64],
    /// Whether to apply the flat-top time kernel (`quant.pattern_elution_kernel = flat_top`).
    pub apply_kernel: bool,
    /// Exponent applied to `(flattop_core_profile(symmetrise_profile(gbar)) + ELUTION_KERNEL_EPS)`.
    pub alpha: f64,
    /// Two-sided edge-baseline damping factor in `[0, 1]` (`0.0`: off).
    pub edge_lambda: f64,
}

/// Symmetrise a pooled elution profile around the window centre and re-normalise to peak 1.
pub fn symmetrise_profile(g: &[f64]) -> Vec<f64> {
    let n = g.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f64; n];
    for t in 0..n {
        out[t] = 0.5 * (g[t].max(0.0) + g[n - 1 - t].max(0.0));
    }
    let mx = out.iter().copied().fold(0.0f64, f64::max);
    if mx > 0.0 {
        for v in &mut out {
            *v /= mx;
        }
    }
    out
}

/// Nyquist-safe flat-top core profile: symmetrised `gbar` with the 3-scan core (`mid-1..=mid+1`)
/// set to `1.0`, eliminating discrete sampling-phase aliasing while attenuating outer flanks.
pub fn flattop_core_profile(g_sym: &[f64]) -> Vec<f64> {
    let mut out = g_sym.to_vec();
    let n = out.len();
    if n >= 3 {
        let mid = n / 2;
        out[mid - 1] = 1.0;
        out[mid] = 1.0;
        out[mid + 1] = 1.0;
    }
    out
}

/// One candidate in one run, ready for the pattern rules.
pub struct PatternInput<'a> {
    /// Window samples, row-major `[slot][t]`, `t` over the `2h + 1` window samples; 0 for a
    /// fragment without a trace and outside the trace.
    pub x: &'a [f64],
    /// Retention times of the window samples, NaN outside the trace.
    pub rt: &'a [f64],
    /// Library intensity per slot.
    pub pred: &'a [f32],
    /// Whether the slot's fragment was observed in at least one run of the experiment.
    pub eligible: &'a [bool],
    /// `quant.q1_fragments`: slots left out of this run's fit (fragments that do not belong
    /// to the precursor here). They stay in the set `S` and in the scale, which are the
    /// experiment's, and take no part in either level. Empty: none.
    pub masked: &'a [bool],
}

/// A pattern rule's quantity, the fragments of `S`, and the status.
pub type PatternQuantity = (Option<f64>, usize, &'static str);

/// The quantity of one candidate in one run under `pattern_fit` (`profile = false`) or
/// `pattern_profile` (`profile = true`). `floor` scales the constant term of the noise
/// variance (1: the fit's own; below 1 the signal-to-noise rule's weak precursors);
/// `two_sided` is `quant.huber_two_sided`.
pub fn pattern_quantity(
    inp: &PatternInput,
    phi: f64,
    phi_cell: f64,
    profile: bool,
    floor: f64,
    two_sided: bool,
) -> PatternQuantity {
    pattern_quantity_with_kernel(inp, phi, phi_cell, profile, floor, two_sided, None)
}

/// [`pattern_quantity`] with optional fixed per-fragment co-elution weights in Level 2
/// (`quant.pattern_coelution_weight`). Empty `frag_weight` is bit-identical to [`pattern_quantity`].
pub fn pattern_quantity_weighted(
    inp: &PatternInput,
    phi: f64,
    phi_cell: f64,
    profile: bool,
    floor: f64,
    two_sided: bool,
    frag_weight: &[f64],
) -> PatternQuantity {
    if frag_weight.is_empty() {
        return pattern_quantity_with_kernel(inp, phi, phi_cell, profile, floor, two_sided, None);
    }
    let k = ElutionKernel {
        gbar: None,
        frag_weight,
        apply_kernel: false,
        alpha: ELUTION_FLATTOP_ALPHA,
        edge_lambda: 0.0,
    };
    pattern_quantity_with_kernel(inp, phi, phi_cell, profile, floor, two_sided, Some(&k))
}

/// [`pattern_quantity`] with an optional symmetrised flat-top elution kernel and fixed
/// per-fragment co-elution weights. `kernel = None` is bit-identical to [`pattern_quantity`].
pub fn pattern_quantity_with_kernel(
    inp: &PatternInput,
    phi: f64,
    phi_cell: f64,
    profile: bool,
    floor: f64,
    two_sided: bool,
    kernel: Option<&ElutionKernel<'_>>,
) -> PatternQuantity {
    let nt = inp.rt.len();
    let nf = inp.pred.len();
    debug_assert_eq!(inp.x.len(), nf * nt);
    let p = pattern_intensity(inp.pred);
    let ok: Vec<bool> = (0..nf).map(|f| p[f] > 0.0 && inp.eligible[f]).collect();
    let sel = top_mask(&p, &ok, PATTERN_FRAGMENTS);
    let n_sel = sel.iter().filter(|&&s| s).count();
    if n_sel == 0 {
        return (None, 0, "no_pattern_fragments");
    }
    let mut scale = 0.0f64;
    for (f, &on) in top_mask(&p, &ok, PATTERN_SCALE_FRAGMENTS)
        .iter()
        .enumerate()
    {
        if on {
            scale += p[f];
        }
    }
    let pp: Vec<f64> = (0..nf).map(|f| if sel[f] { p[f] } else { 0.0 }).collect();
    let tm: Vec<bool> = inp.rt.iter().map(|r| r.is_finite()).collect();
    let tw = trapezoid_weights(inp.rt);
    // The slots this run fits: `S` less the masked ones (all of `S` without a mask).
    let fit: Vec<bool> = (0..nf)
        .map(|f| sel[f] && !inp.masked.get(f).copied().unwrap_or(false))
        .collect();
    if !fit.iter().any(|&b| b) {
        return (None, n_sel, "no_belonging_pattern_fragments");
    }
    // Level 1: the rank-1 cell model.
    let mut w = vec![0.0f64; nf * nt];
    for f in 0..nf {
        for t in 0..nt {
            if fit[f] && tm[t] {
                w[f * nt + t] = 1.0;
            }
        }
    }
    let mut g = vec![0.0f64; nt];
    for it in 0..=PATTERN_ITERATIONS {
        for t in 0..nt {
            let (mut den, mut num) = (0.0f64, 0.0f64);
            for f in 0..nf {
                den += w[f * nt + t] * pp[f];
                num += w[f * nt + t] * inp.x[f * nt + t];
            }
            g[t] = if den > 0.0 { num / den } else { 0.0 };
        }
        if it == PATTERN_ITERATIONS {
            break;
        }
        for f in 0..nf {
            for t in 0..nt {
                let i = f * nt + t;
                w[i] = if fit[f] && tm[t] {
                    let mu = pp[f] * g[t];
                    huber_weight(inp.x[i], mu, noise_var(mu, phi_cell, floor), two_sided)
                } else {
                    0.0
                };
            }
        }
    }
    let finish = |v: f64| -> PatternQuantity {
        let q = v * scale;
        if q.is_finite() && q > 0.0 {
            (Some(q), n_sel, "quantified")
        } else {
            (None, n_sel, "nonpositive_pattern_fit")
        }
    };
    if profile {
        return finish(weighted_area(&g, &tw));
    }
    // Optional cross-run symmetrised flat-top elution kernel, edge-baseline subtraction, and
    // fixed fragment weights.
    let (tw_eff, g_edge_sym, edge_lambda, frag_w): (Vec<f64>, Option<f64>, f64, &[f64]) =
        match kernel {
            Some(k) => {
                let gbar_ok = k
                    .gbar
                    .filter(|gb| gb.len() == nt && gb.iter().any(|&v| v > 0.0));
                match gbar_ok {
                    Some(gb) => {
                        let g_sym = symmetrise_profile(gb);
                        let tw_k = if k.apply_kernel {
                            let g_ft = flattop_core_profile(&g_sym);
                            let kern: Vec<f64> = g_ft
                                .iter()
                                .map(|&v| (v.max(0.0) + ELUTION_KERNEL_EPS).powf(k.alpha))
                                .collect();
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for (&kv, &gv) in kern.iter().zip(&g_ft) {
                                let gp = gv.max(1e-6);
                                num += kv * gp;
                                den += gp;
                            }
                            let mean_k = (num / den.max(1e-6)).max(1e-6);
                            tw.iter()
                                .zip(&kern)
                                .map(|(&w, &kv)| w * (kv / mean_k))
                                .collect()
                        } else {
                            tw.clone()
                        };
                        (tw_k, Some(g_sym[0]), k.edge_lambda, k.frag_weight)
                    }
                    None => (tw.clone(), None, k.edge_lambda, k.frag_weight),
                }
            }
            None => (tw, None, 0.0, &[]),
        };
    // Winsorise every cell of S at the model plus one standard deviation, and integrate.
    let mut a = vec![0.0f64; nf];
    let mut row = vec![0.0f64; nt];
    for f in 0..nf {
        for t in 0..nt {
            let xi = inp.x[f * nt + t];
            row[t] = if fit[f] && tm[t] {
                let mu = pp[f] * g[t];
                xi.min(mu + PATTERN_HUBER * noise_var(mu, phi_cell, floor).sqrt())
            } else {
                xi
            };
        }
        if fit[f] {
            if edge_lambda > 0.0 && nt >= 3 {
                if let Some(g_edge) = g_edge_sym {
                    let x_edge = row[0].min(row[nt - 1]);
                    let x_peak = row.iter().copied().fold(0.0f64, f64::max);
                    let b_hat = edge_lambda * (x_edge - g_edge * x_peak).max(0.0);
                    if b_hat > 0.0 {
                        for v in &mut row {
                            *v = (*v - b_hat).max(0.0);
                        }
                    }
                }
            }
            a[f] = weighted_area(&row, &tw_eff);
        } else {
            a[f] = 0.0;
        }
    }
    // Level 2: the areas against the pattern.
    finish(fit_areas_weighted(
        &a, &pp, &fit, frag_w, phi, floor, two_sided,
    ))
}

/// One accepted candidate in one run, for [`dispersion_label_free`]: its fragment areas,
/// keyed by fragment, in slot order.
pub struct CandidateRun {
    pub cid: u32,
    pub areas: Vec<(u32, f64)>,
}

/// The label-free dispersion `phi` over every run (`runs[r]` the candidates of run `r`),
/// with the number of cells that estimated it and the number eligible. `None` when no
/// candidate has enough runs and fragments, or when `phi` is not positive (runs that do not
/// vary, where the noise model has no scale).
pub fn dispersion_label_free(runs: &[Vec<CandidateRun>]) -> Option<(f64, usize, usize)> {
    // `quant.q1_fragments` exports the fragments it left out of a run with a NaN area: such a
    // (candidate, fragment) cell is left out of the candidate in every run, totals included,
    // so a run is normalised over the fragments every run measured. Without one the runs are
    // read as they are.
    let bad: BTreeSet<(u32, u32)> = runs
        .iter()
        .flatten()
        .flat_map(|cr| {
            cr.areas
                .iter()
                .filter(|(_, a)| !a.is_finite())
                .map(move |&(f, _)| (cr.cid, f))
        })
        .collect();
    if !bad.is_empty() {
        let kept: Vec<Vec<CandidateRun>> = runs
            .iter()
            .map(|run| {
                run.iter()
                    .map(|cr| CandidateRun {
                        cid: cr.cid,
                        areas: cr
                            .areas
                            .iter()
                            .copied()
                            .filter(|&(f, _)| !bad.contains(&(cr.cid, f)))
                            .collect(),
                    })
                    .collect()
            })
            .collect();
        return dispersion_finite(&kept);
    }
    dispersion_finite(runs)
}

/// [`dispersion_label_free`] of runs whose every area is finite.
fn dispersion_finite(runs: &[Vec<CandidateRun>]) -> Option<(f64, usize, usize)> {
    // Per candidate: (runs, sum of the run totals), in run order.
    let mut per_cand: BTreeMap<u32, (usize, f64)> = BTreeMap::new();
    for run in runs {
        for cr in run {
            let tot = cr.areas.iter().fold(0.0f64, |s, &(_, a)| s + a);
            let e = per_cand.entry(cr.cid).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += tot;
        }
    }
    // (candidate, fragment) -> (sum, sum of squares) of the run-normalised areas.
    let mut cells: BTreeMap<(u32, u32), (f64, f64)> = BTreeMap::new();
    for run in runs {
        for cr in run {
            let (nr, sum_tot) = per_cand[&cr.cid];
            let mt = sum_tot / nr.max(1) as f64;
            let tot = cr.areas.iter().fold(0.0f64, |s, &(_, a)| s + a);
            let f = if tot > 0.0 { mt / tot } else { 0.0 };
            for &(frag, a) in &cr.areas {
                let an = a * f;
                let e = cells.entry((cr.cid, frag)).or_insert((0.0, 0.0));
                e.0 += an;
                e.1 += an * an;
            }
        }
    }
    let mut npos: BTreeMap<u32, usize> = BTreeMap::new();
    for (&(c, _), &(s1, _)) in &cells {
        if s1 > 0.0 {
            *npos.entry(c).or_default() += 1;
        }
    }
    let mut mm: Vec<f64> = Vec::new();
    let mut vv: Vec<f64> = Vec::new();
    for (&(c, _), &(s1, s2)) in &cells {
        let nr = per_cand[&c].0;
        let np = npos.get(&c).copied().unwrap_or(0);
        if nr < DISPERSION_MIN_RUNS || s1 <= 0.0 || np < DISPERSION_MIN_FRAGMENTS {
            continue;
        }
        let nrf = nr as f64;
        let m = s1 / nrf;
        let v = (s2 / nrf - m * m) * (nrf / (nrf - 1.0).max(1.0));
        let npf = np as f64;
        let v = v * (npf / (npf - 1.0).max(1.0));
        mm.push(m);
        vv.push(v);
    }
    if mm.is_empty() {
        return None;
    }
    let mut sorted = mm.clone();
    sorted.sort_by(f64::total_cmp);
    let ql = quantile_sorted(&sorted, DISPERSION_QUANTILES.0);
    let qh = quantile_sorted(&sorted, DISPERSION_QUANTILES.1);
    let mut ratio: Vec<f64> = mm
        .iter()
        .zip(&vv)
        .filter(|(&m, _)| m >= ql && m <= qh)
        .map(|(&m, &v)| v / m)
        .collect();
    let n_used = ratio.len();
    let phi = median(&mut ratio);
    (phi.is_finite() && phi > 0.0).then_some((phi, n_used, mm.len()))
}

/// Fit the pattern rules over the first-pass `fragment_quant` tables of every run (the
/// cross-run export with the pattern columns, v6), in run order. `None` when `phi` cannot
/// be estimated (fewer than [`DISPERSION_MIN_RUNS`] runs, no candidate in that many, or runs
/// that do not vary). `keep_areas` keeps every candidate's areas for
/// [`PatternFit::snr_med`] (`quant.trace_tol_min_snr`).
pub fn fit_pattern(fragment_tables: &[String], keep_areas: bool) -> Result<Option<PatternFit>> {
    fit_pattern_with_elution(fragment_tables, keep_areas, false, false)
}

/// [`fit_pattern`] with optional pooling of pass-1 co-elution correlations
/// (`quant.pattern_coelution_weight`).
pub fn fit_pattern_with_coelution(
    fragment_tables: &[String],
    keep_areas: bool,
    read_coelution: bool,
) -> Result<Option<PatternFit>> {
    fit_pattern_with_elution(fragment_tables, keep_areas, read_coelution, false)
}

/// [`fit_pattern`] with optional pooling of pass-1 co-elution correlations (`read_coelution`)
/// and pass-1 elution profiles (`read_profile`), each weighted across runs by `sqrt(area)`.
pub fn fit_pattern_with_elution(
    fragment_tables: &[String],
    keep_areas: bool,
    read_coelution: bool,
    read_profile: bool,
) -> Result<Option<PatternFit>> {
    fit_pattern_with_options(
        fragment_tables,
        keep_areas,
        read_coelution,
        read_profile,
        false,
        false,
    )
}

/// [`fit_pattern_with_elution`] with optional cross-run pooling for `quant.quant_confidence`
/// (`read_confidence`: empirical fragment area sums `t_sum`, unnormalised pooled elution
/// profile sums `gbar_sum`, and cross-run median `peak_hwhm`) and optional global label-free
/// instrument fragment transfer calibration (`read_frag_cal`: `quant.pattern_frag_cal`).
pub fn fit_pattern_with_options(
    fragment_tables: &[String],
    keep_areas: bool,
    read_coelution: bool,
    read_profile: bool,
    read_confidence: bool,
    read_frag_cal: bool,
) -> Result<Option<PatternFit>> {
    let want_coel = read_coelution || read_confidence;
    let want_prof = read_profile || read_confidence;
    let mut names: BTreeMap<String, u32> = BTreeMap::new();
    let mut runs: Vec<Vec<CandidateRun>> = Vec::with_capacity(fragment_tables.len());
    let mut observed: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    let mut spacings: Vec<f64> = Vec::new();
    let mut pc_acc: BTreeMap<u32, BTreeMap<String, (f64, f64)>> = BTreeMap::new();
    let mut g_acc: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut t_acc: BTreeMap<u32, (f64, BTreeMap<String, f64>)> = BTreeMap::new();
    let mut hwhm_acc: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    // (cid -> fname -> (sum_area, pred, mz)) for label-free global fragment transfer calibration
    let mut calib_acc: BTreeMap<u32, BTreeMap<String, (f64, f64, f64)>> = BTreeMap::new();
    for path in fragment_tables {
        let t = TableFile::open(path)?;
        let need = |col: &str| -> anyhow::Error {
            anyhow::anyhow!(
                "the pattern fit reads `{col}` from {path}: pass the first-pass tables of the \
                 cross-run export under quant.fragment_selection = pattern_fit or \
                 pattern_profile (fragment_quant v6, quant --export-cross-run)"
            )
        };
        let cid = t.u32("candidate_id")?;
        let name = t.str("fragment_name")?;
        let area = t.f64("pattern_area").map_err(|_| need("pattern_area"))?;
        let obs = t.bool("observed").map_err(|_| need("observed"))?;
        let (off, vals) = t
            .list_f32_flat("window_rt")
            .map_err(|_| need("window_rt"))?;
        let coel_cols = if want_coel {
            let rw = t
                .f64("elution_run_weight")
                .map_err(|_| need("elution_run_weight"))?;
            let ec = t.f64("elution_corr").map_err(|_| need("elution_corr"))?;
            Some((rw, ec))
        } else {
            None
        };
        let prof_cols = if want_prof {
            let ep = t
                .list_f32_flat("elution_profile")
                .map_err(|_| need("elution_profile"))?;
            let ga = t
                .f64("elution_g_area")
                .map_err(|_| need("elution_g_area"))?;
            Some((ep, ga))
        } else {
            None
        };
        let hwhm_col = if read_confidence && t.has_column("peak_hwhm") {
            Some(t.f64("peak_hwhm")?)
        } else {
            None
        };
        let calib_cols =
            if read_frag_cal && t.has_column("predicted_intensity") && t.has_column("frag_mz") {
                Some((t.f32("predicted_intensity")?, t.f32("frag_mz")?))
            } else {
                None
            };
        // One block per candidate: a candidate's rows are contiguous, and a repeated
        // candidate (a second scored row of it) is read once.
        let mut run: Vec<CandidateRun> = Vec::new();
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut i = 0usize;
        while i < t.nrows {
            let c = cid[i];
            let mut j = i;
            while j < t.nrows && cid[j] == c {
                j += 1;
            }
            if seen.insert(c) {
                let mut areas: Vec<(u32, f64)> = Vec::with_capacity(j - i);
                let mut frags: BTreeSet<u32> = BTreeSet::new();
                let mut uniq_pos: Vec<(usize, f64)> = Vec::new();
                let mut sum_a = 0.0f64;
                for r in i..j {
                    let next = names.len() as u32;
                    let id = *names.entry(name[r].clone()).or_insert(next);
                    if !frags.insert(id) {
                        continue;
                    }
                    areas.push((id, area[r]));
                    if obs[r] {
                        observed.entry(c).or_default().insert(name[r].clone());
                    }
                    if read_confidence && area[r].is_finite() && area[r] > 0.0 {
                        sum_a += area[r];
                        uniq_pos.push((r, area[r]));
                    }
                    if let Some((cp, cmz)) = &calib_cols {
                        if obs[r] && area[r].is_finite() && area[r] > 0.0 {
                            let pv = cp[r] as f64;
                            let mv = cmz[r] as f64;
                            if pv > 0.0 && pv.is_finite() && mv.is_finite() {
                                let cmap = calib_acc.entry(c).or_default();
                                cmap.entry(name[r].clone())
                                    .and_modify(|e| e.0 += area[r])
                                    .or_insert((area[r], pv, mv));
                            }
                        }
                    }
                }
                observed.entry(c).or_default();
                if read_confidence && sum_a > 0.0 {
                    let rw = sum_a.sqrt();
                    let entry = t_acc.entry(c).or_default();
                    entry.0 += rw;
                    for (r, a_pos) in uniq_pos {
                        *entry.1.entry(name[r].clone()).or_insert(0.0) += rw * (a_pos / sum_a);
                    }
                }
                if let Some(hc) = &hwhm_col {
                    let h = hc[i];
                    if h.is_finite() && h > 0.0 {
                        hwhm_acc.entry(c).or_default().push(h);
                    }
                }
                let rt = &vals[off[i]..off[i + 1]];
                for w in rt.windows(2) {
                    spacings.push(w[1] as f64 - w[0] as f64);
                }
                if let Some((rw, ec)) = &coel_cols {
                    let run_w = rw[i];
                    if run_w.is_finite() && run_w > 0.0 {
                        let w = run_w.sqrt();
                        let cmap = pc_acc.entry(c).or_default();
                        for r in i..j {
                            let cv = ec[r];
                            if cv.is_finite() {
                                let e = cmap.entry(name[r].clone()).or_insert((0.0, 0.0));
                                e.0 += w * cv;
                                e.1 += w;
                            }
                        }
                    }
                }
                if let Some(((ep_off, ep_vals), ga)) = &prof_cols {
                    let g_area = ga[i];
                    let ep = &ep_vals[ep_off[i]..ep_off[i + 1]];
                    if g_area.is_finite() && g_area > 0.0 && !ep.is_empty() {
                        let gw = g_area.sqrt();
                        let acc = g_acc.entry(c).or_insert_with(|| vec![0.0; ep.len()]);
                        if acc.len() == ep.len() {
                            for (a_t, &v_t) in acc.iter_mut().zip(ep) {
                                if v_t.is_finite() {
                                    *a_t += gw * (v_t as f64);
                                }
                            }
                        }
                    }
                }
                run.push(CandidateRun { cid: c, areas });
            }
            i = j;
        }
        runs.push(run);
    }
    let dt = median(&mut spacings);
    let Some((phi, n_cells, n_cells_eligible)) = dispersion_label_free(&runs) else {
        return Ok(None);
    };
    if !(dt.is_finite() && dt > 0.0) {
        return Ok(None);
    }
    let mut areas: BTreeMap<u32, Vec<Vec<(u32, f64)>>> = BTreeMap::new();
    let mut ids: Vec<String> = Vec::new();
    if keep_areas {
        for run in runs {
            for cr in run {
                areas.entry(cr.cid).or_default().push(cr.areas);
            }
        }
        ids = vec![String::new(); names.len()];
        for (n, i) in names {
            ids[i as usize] = n;
        }
    }
    let mut pc_bar: BTreeMap<u32, BTreeMap<String, f64>> = BTreeMap::new();
    for (c, m) in pc_acc {
        let mut out_m = BTreeMap::new();
        for (nm, (num, den)) in m {
            if den > 0.0 {
                out_m.insert(nm, num / den);
            }
        }
        if !out_m.is_empty() {
            pc_bar.insert(c, out_m);
        }
    }
    let gbar_sum: BTreeMap<u32, Vec<f64>> = if read_confidence {
        g_acc.clone()
    } else {
        BTreeMap::new()
    };
    let mut gbar: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    if read_profile {
        for (c, mut v) in g_acc {
            let mx = v.iter().copied().fold(0.0f64, f64::max);
            if mx > 0.0 {
                for x in &mut v {
                    *x /= mx;
                }
                gbar.insert(c, v);
            }
        }
    }
    let mut med_hwhm: BTreeMap<u32, f64> = BTreeMap::new();
    for (c, mut vals) in hwhm_acc {
        if vals.len() >= 2 {
            let m = median(&mut vals);
            if m.is_finite() && m > 0.0 {
                med_hwhm.insert(c, m);
            }
        }
    }
    let frag_cal = if read_frag_cal && !calib_acc.is_empty() {
        let grouped: Vec<Vec<FragCalObs>> = calib_acc
            .into_values()
            .filter(|m| m.len() >= 5)
            .map(|m| {
                m.into_iter()
                    .map(|(nm, (a, p, mz))| {
                        let (iy, iz2) = frag_flags(&nm);
                        (a, p, mz, iy, iz2)
                    })
                    .collect()
            })
            .collect();
        match fit_global_frag_cal(&grouped) {
            Some((beta, nc, nf)) => {
                tracing::info!(
                    n_cands = nc,
                    n_frags = nf,
                    gamma = format!("{:.4}", beta[0]),
                    b_mz = format!("{:+.4}", beta[1]),
                    b_mz2 = format!("{:+.4}", beta[2]),
                    b_y = format!("{:+.4}", beta[3]),
                    b_z2 = format!("{:+.4}", beta[4]),
                    "quant: fitted label-free global fragment transfer model"
                );
                Some(beta)
            }
            None => None,
        }
    } else {
        None
    };
    Ok(Some(PatternFit {
        phi,
        dt,
        observed,
        n_cells,
        n_cells_eligible,
        areas,
        names: ids,
        pc_bar,
        gbar,
        t_sum: t_acc,
        gbar_sum,
        med_hwhm,
        frag_cal,
    }))
}

/// Inputs for computing the candidate-level terms of `quant.quant_confidence` for one
/// candidate in one run.
pub struct QuantConfidenceInput<'a> {
    pub cid: u32,
    /// Window samples, row-major `[slot][t]`, matching [`PatternInput::x`].
    pub x: &'a [f64],
    /// Window retention times (length `nt`), `NaN` outside the trace.
    pub rt: &'a [f64],
    /// Library intensity per slot.
    pub pred: &'a [f32],
    /// Fragment name per slot.
    pub names: &'a [&'a str],
    /// Whether each slot's fragment was observed in at least one run of the experiment.
    pub eligible: &'a [bool],
    /// Optional `quant.q1_fragments` mask (empty: none).
    pub masked: &'a [bool],
    /// Per-slot flank mean outside the integration window (`NaN` when unavailable).
    pub flank_mean: &'a [f64],
    /// Half-width at half-maximum of the candidate's summed trace (`NaN` when unavailable).
    pub hwhm: f64,
    /// Fitted cross-run pattern model.
    pub fit: &'a PatternFit,
}

/// Square-root cosine similarity (Hellinger affinity) of two non-negative slices in `[0, 1]`.
pub fn cos_sqrt(u: &[f64], v: &[f64]) -> f64 {
    let (mut num, mut su, mut sv) = (0.0f64, 0.0f64, 0.0f64);
    for (&ui, &vi) in u.iter().zip(v) {
        let a = ui.max(0.0);
        let b = vi.max(0.0);
        su += a;
        sv += b;
        num += (a * b).sqrt();
    }
    let den = (su * sv).sqrt();
    if den > 1e-12 {
        (num / den).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Two-sided Huber IRLS on fragment areas `a` against template `t` with co-elution weights
/// `fw` and dispersion `phi`, returning `(emp_rse, n_eff)`.
fn fit_huber_confidence(a: &[f64], t: &[f64], fw: &[f64], phi: f64) -> (f64, f64) {
    let nf = a.len();
    let valid: Vec<bool> = (0..nf).map(|f| t[f] > 0.0).collect();
    let mut w: Vec<f64> = valid.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
    let mut c = 0.0f64;
    for it in 0..=CONF_HUBER_ITERS {
        let (mut den, mut num) = (0.0f64, 0.0f64);
        for f in 0..nf {
            if !valid[f] {
                continue;
            }
            let wf = w[f] * fw[f];
            den += wf * t[f];
            num += wf * a[f];
        }
        c = if den > 0.0 { num / den } else { 0.0 };
        if it == CONF_HUBER_ITERS {
            break;
        }
        for f in 0..nf {
            if !valid[f] {
                w[f] = 0.0;
                continue;
            }
            let mu = c * t[f];
            let var = noise_var(mu, phi, 1.0).max(1e-30);
            let z = ((a[f] - mu) / var.sqrt()).abs();
            w[f] = if z <= PATTERN_HUBER {
                1.0
            } else {
                PATTERN_HUBER / z.max(1e-30)
            };
        }
    }
    let (mut den, mut ss, mut sum_wp, mut sum_wp2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for f in 0..nf {
        if !valid[f] {
            continue;
        }
        let wf = w[f] * fw[f];
        let wp = wf * t[f];
        let resid = a[f] - c * t[f];
        den += wp;
        ss += wf * wf * resid * resid;
        sum_wp += wp;
        sum_wp2 += wp * wp;
    }
    let emp_rse = if den > 1e-30 && c > 1e-30 {
        (ss.max(0.0).sqrt() / (den * c)).clamp(0.0, 5.0)
    } else {
        1.0
    };
    let n_eff = if sum_wp2 > 1e-30 {
        ((sum_wp * sum_wp) / sum_wp2).clamp(0.1, PATTERN_FRAGMENTS as f64)
    } else {
        1.0
    };
    (emp_rse, n_eff)
}

/// Compute the weighted log-sum of the 9 candidate-level pure-quantification terms of
/// `quant.quant_confidence`. Combine with [`finalize_quant_confidence`] using the row's
/// identification `run_psm_q` and optional first-pass provenance.
pub fn candidate_quant_confidence_log_sum(inp: &QuantConfidenceInput<'_>) -> Option<f64> {
    let nt = inp.rt.len();
    let nf = inp.pred.len();
    if nt == 0 || nf == 0 {
        return None;
    }
    let p = pattern_intensity(inp.pred);
    let ok: Vec<bool> = (0..nf).map(|f| p[f] > 0.0 && inp.eligible[f]).collect();
    let sel = top_mask(&p, &ok, PATTERN_FRAGMENTS);
    let fit_mask: Vec<bool> = (0..nf)
        .map(|f| sel[f] && !inp.masked.get(f).copied().unwrap_or(false))
        .collect();
    if !fit_mask.iter().any(|&b| b) {
        return None;
    }
    let tw = trapezoid_weights(inp.rt);
    let mut a_p1 = vec![0.0f64; nf];
    let mut sum_a_all = 0.0f64;
    let mut sum_a_fit = 0.0f64;
    let mut sum_p_fit = 0.0f64;
    for f in 0..nf {
        let masked = inp.masked.get(f).copied().unwrap_or(false);
        let a = if masked {
            0.0
        } else {
            weighted_area(&inp.x[f * nt..(f + 1) * nt], &tw).max(0.0)
        };
        a_p1[f] = a;
        sum_a_all += a;
        if fit_mask[f] {
            sum_a_fit += a;
            sum_p_fit += p[f];
        }
    }
    if sum_p_fit <= 0.0 {
        return None;
    }
    let es = pass1_elution_summary(inp.x, inp.rt, inp.pred, inp.masked);
    let pc_map = inp.fit.pc_bar.get(&inp.cid);
    let fw: Vec<f64> = (0..nf)
        .map(|f| match pc_map {
            Some(m) => {
                ELUTION_CORR_FLOOR
                    + (1.0 - ELUTION_CORR_FLOOR)
                        * m.get(inp.names[f]).copied().unwrap_or(0.0).clamp(0.0, 1.0)
            }
            None => 1.0,
        })
        .collect();

    // Leave-one-out empirical fragment area template T_loo on the fitted slots.
    let mut t_loo = vec![0.0f64; nf];
    let mut has_loo = false;
    if let Some((tot_rw, tot_wa)) = inp.fit.t_sum.get(&inp.cid) {
        let rw_cur = if sum_a_all > 0.0 {
            sum_a_all.sqrt()
        } else {
            0.0
        };
        let loo_rw = (tot_rw - rw_cur).max(0.0);
        if loo_rw > 1e-12 {
            let mut sum_loo = 0.0f64;
            for f in 0..nf {
                if !fit_mask[f] {
                    continue;
                }
                let wa_cur = if sum_a_all > 0.0 {
                    rw_cur * (a_p1[f] / sum_a_all)
                } else {
                    0.0
                };
                let v = (tot_wa.get(inp.names[f]).copied().unwrap_or(0.0) - wa_cur).max(0.0);
                t_loo[f] = v;
                sum_loo += v;
            }
            if sum_loo > 1e-12 {
                for v in &mut t_loo {
                    *v /= sum_loo;
                }
                has_loo = true;
            }
        }
    }

    // 2. Fragment co-elution (predicted-intensity weighted).
    let q_coel_all: f64 = (0..nf)
        .filter(|&f| fit_mask[f])
        .map(|f| {
            let ec = es.corr.get(f).copied().unwrap_or(0.0);
            let ec = if ec.is_finite() {
                ec.clamp(0.0, 1.0)
            } else {
                0.0
            };
            p[f] * ec
        })
        .sum::<f64>()
        / sum_p_fit;
    let c_coel = q_coel_all.clamp(0.01, 1.0);

    // 3 & 10. Two-sided Huber empirical sandwich RSE and effective fragment count n_eff.
    let t_hub: Vec<f64> = (0..nf)
        .map(|f| {
            if !fit_mask[f] {
                0.0
            } else if has_loo {
                t_loo[f] * sum_p_fit
            } else {
                p[f]
            }
        })
        .collect();
    let (emp_rse, n_eff) = fit_huber_confidence(&a_p1, &t_hub, &fw, inp.fit.phi);
    let rse_scale = if has_loo { 0.15 } else { 0.25 };
    let c_rse = 1.0 / (1.0 + emp_rse / rse_scale);
    let c_neff = n_eff / (n_eff + 1.5);

    // 4. Co-elution-weighted square-root spectral cosine.
    let (u_csq, v_csq): (Vec<f64>, Vec<f64>) = if has_loo {
        (
            (0..nf)
                .map(|f| {
                    if fit_mask[f] && sum_a_fit > 0.0 {
                        (a_p1[f] / sum_a_fit) * fw[f]
                    } else {
                        0.0
                    }
                })
                .collect(),
            (0..nf)
                .map(|f| if fit_mask[f] { t_loo[f] * fw[f] } else { 0.0 })
                .collect(),
        )
    } else {
        (
            (0..nf)
                .map(|f| if fit_mask[f] { a_p1[f] * fw[f] } else { 0.0 })
                .collect(),
            (0..nf)
                .map(|f| {
                    if fit_mask[f] {
                        let pv = inp.pred[f] as f64;
                        let pv = if pv.is_finite() { pv.max(0.0) } else { 0.0 };
                        pv * fw[f]
                    } else {
                        0.0
                    }
                })
                .collect(),
        )
    };
    let c_csq = cos_sqrt(&u_csq, &v_csq).clamp(0.01, 1.0);

    // 5. Leave-one-out elution-profile cosine.
    let p_norm_sq: f64 = es
        .g_norm
        .iter()
        .map(|&v| {
            let x = (v as f64).max(0.0);
            x * x
        })
        .sum();
    let c_prof = if let Some(gsum) = inp.fit.gbar_sum.get(&inp.cid).filter(|g| g.len() == nt) {
        let gw_cur = if es.g_area.is_finite() && es.g_area > 0.0 {
            es.g_area.sqrt()
        } else {
            0.0
        };
        let (mut dot, mut loo_sq) = (0.0f64, 0.0f64);
        for (&g_t, &s_t) in es.g_norm.iter().zip(gsum) {
            let p_t = (g_t as f64).max(0.0);
            let l_t = (s_t - gw_cur * p_t).max(0.0);
            dot += p_t * l_t;
            loo_sq += l_t * l_t;
        }
        if loo_sq > 1e-24 && p_norm_sq > 1e-24 {
            (dot / (loo_sq * p_norm_sq).sqrt()).clamp(0.01, 1.0)
        } else if loo_sq <= 1e-24 {
            1.0
        } else {
            0.01
        }
    } else {
        1.0
    };

    // 6. Peak prominence (1 - min edge of peak-normalised elution profile).
    let g_max = es.g_norm.iter().copied().fold(0.0f32, f32::max);
    let c_prom = if g_max > 0.0 {
        let edge = (es.g_norm[0] as f64)
            .min(es.g_norm[nt - 1] as f64)
            .clamp(0.0, 1.0);
        (1.0 - edge).clamp(0.05, 1.0)
    } else {
        0.05
    };

    // 7. Flank contamination relative to peak intensity + dispersion floor.
    let sum_fl: f64 = (0..nf)
        .filter(|&f| fit_mask[f])
        .map(|f| {
            let v = inp.flank_mean.get(f).copied().unwrap_or(0.0);
            if v.is_finite() && v > 0.0 {
                v
            } else {
                0.0
            }
        })
        .sum();
    let flank_den = (sum_a_fit / inp.fit.dt + inp.fit.phi_cell()).max(1e-12);
    let flank_ratio = (sum_fl / flank_den).clamp(0.0, 10.0);
    let c_flank = 1.0 / (1.0 + flank_ratio / 0.20);

    // 8. Co-elution drop relative to cross-run consensus co-elution.
    let c_coel_drop = if let Some(m) = pc_map {
        let coel_xrun: f64 = (0..nf)
            .filter(|&f| fit_mask[f])
            .map(|f| p[f] * m.get(inp.names[f]).copied().unwrap_or(0.0).clamp(0.0, 1.0))
            .sum::<f64>()
            / sum_p_fit;
        let drop = (coel_xrun - q_coel_all).clamp(0.0, 1.0);
        1.0 / (1.0 + drop / 0.15)
    } else {
        1.0
    };

    // 9. Peak HWHM deviation relative to cross-run median HWHM.
    let c_hwhm = match inp.fit.med_hwhm.get(&inp.cid).copied() {
        Some(mh) if mh.is_finite() && mh > 0.0 && inp.hwhm.is_finite() && inp.hwhm > 0.0 => {
            let dev = (inp.hwhm.max(0.1) / mh.max(0.1))
                .log2()
                .abs()
                .clamp(0.0, 5.0);
            1.0 / (1.0 + dev / 0.50)
        }
        _ => 1.0,
    };

    let terms = [
        (c_coel, CONF_W_COEL),
        (c_rse, CONF_W_RSE),
        (c_csq, CONF_W_CSQ),
        (c_prof, CONF_W_PROF),
        (c_prom, CONF_W_PROM),
        (c_flank, CONF_W_FLANK),
        (c_coel_drop, CONF_W_COEL_DROP),
        (c_hwhm, CONF_W_HWHM),
        (c_neff, CONF_W_NEFF),
    ];
    let log_sum: f64 = terms
        .iter()
        .map(|&(v, w)| w * v.clamp(CONF_LOG_FLOOR, 1.0).ln())
        .sum();
    Some(log_sum)
}

/// Combine the 9-term candidate log-sum with the row's identification `run_psm_q` and apply
/// the Bayesian first-pass/MBR power gate (`c^MBR_CONFIDENCE_GAMMA` when `is_first_pass ==
/// Some(false)`).
pub fn finalize_quant_confidence(
    cand_log_sum: f64,
    run_psm_q: f64,
    is_first_pass: Option<bool>,
) -> f64 {
    let q = if run_psm_q.is_finite() {
        run_psm_q.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let c_id = 1.0 / (1.0 + q / 0.001);
    let total_log = cand_log_sum + CONF_W_ID * c_id.clamp(CONF_LOG_FLOOR, 1.0).ln();
    let c_quant = (total_log / CONF_TOTAL_WEIGHT)
        .exp()
        .clamp(CONF_LOG_FLOOR, 1.0);
    match is_first_pass {
        Some(false) => c_quant.powf(MBR_CONFIDENCE_GAMMA),
        Some(true) | None => c_quant,
    }
}

/// Condition-blind precursor-level aggregation of per-run `quant_confidence` values:
/// geometric mean of the lowest `max(1, floor(n / 2))` finite confidences (`botH_gmean`).
/// Flags precursors where any condition or subset of runs has degraded quantification
/// without reading any condition label.
pub fn aggregate_precursor_confidence(values: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let k = (finite.len() / 2).max(1);
    let mean_log: f64 = finite[..k]
        .iter()
        .map(|&v| v.clamp(CONF_LOG_FLOOR, 1.0).ln())
        .sum::<f64>()
        / k as f64;
    Some(mean_log.exp().clamp(CONF_LOG_FLOOR, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_quantile() {
        let v = [1.0, 2.0, 4.0, 8.0, 16.0];
        // numpy.quantile([1, 2, 4, 8, 16], [0, 0.2, 0.6, 0.95, 1])
        assert_eq!(quantile_sorted(&v, 0.0), 1.0);
        assert_eq!(quantile_sorted(&v, 0.2), 1.8);
        assert!((quantile_sorted(&v, 0.6) - 5.6).abs() < 1e-15);
        assert!((quantile_sorted(&v, 0.95) - 14.4).abs() < 1e-12);
        assert_eq!(quantile_sorted(&v, 1.0), 16.0);
        assert_eq!(quantile_sorted(&[7.0], 0.3), 7.0);
    }

    #[test]
    fn the_profile_shift_prefers_the_smaller_shift_on_a_tie() {
        // Flat: no shift.
        assert_eq!(profile_shift(&[1.0; 7]), 0);
        // All zero: no shift.
        assert_eq!(profile_shift(&[0.0; 7]), 0);
        // Peak one sample to the right of k.
        assert_eq!(profile_shift(&[0.0, 0.0, 1.0, 2.0, 5.0, 2.0, 0.0]), 1);
        // Peak two to the left.
        assert_eq!(profile_shift(&[3.0, 9.0, 3.0, 1.0, 0.0, 0.0, 0.0]), -2);
        // -2 and +2 tie: -2 is tried first and +2 does not beat it.
        assert_eq!(profile_shift(&[9.0, 9.0, 9.0, 0.0, 9.0, 9.0, 9.0]), -2);
        // A symmetric profile around k keeps k.
        assert_eq!(profile_shift(&[0.0, 1.0, 4.0, 1.0, 4.0, 1.0, 0.0]), 0);
        // A gain inside the 1e-9 margin does not move the window.
        let mut p = [1.0; 7];
        p[5] = 1.0 + 1e-12;
        assert_eq!(profile_shift(&p), 0);
    }

    #[test]
    fn top_predicted_slots_ranks_by_intensity_and_returns_slot_order() {
        let preds = [1.0, 5.0, f32::NAN, 5.0, 3.0, 0.5, 2.0, 4.0];
        assert_eq!(top_predicted_slots(&preds, 3), vec![1, 3, 7]);
        assert_eq!(top_predicted_slots(&preds, 6), vec![0, 1, 3, 4, 6, 7]);
        assert_eq!(top_predicted_slots(&preds[..2], 6), vec![0, 1]);
    }

    /// Runs that do not vary give no dispersion, and the rules fall back; one run that
    /// differs gives a positive one; two runs give none.
    #[test]
    fn the_dispersion_needs_three_runs_that_vary() {
        let cand = |scale: f64| CandidateRun {
            cid: 1,
            areas: vec![(0, 100.0 * scale), (1, 50.0), (2, 25.0), (3, 10.0)],
        };
        let same: Vec<Vec<CandidateRun>> = (0..3).map(|_| vec![cand(1.0)]).collect();
        assert!(dispersion_label_free(&same).is_none());
        let vary: Vec<Vec<CandidateRun>> = [1.0, 1.2, 0.9].iter().map(|&k| vec![cand(k)]).collect();
        let (phi, used, eligible) = dispersion_label_free(&vary).unwrap();
        assert!(
            phi > 0.0 && used >= 1 && eligible == 4,
            "{phi} {used} {eligible}"
        );
        assert!(dispersion_label_free(&vary[..2]).is_none());
    }

    /// A NaN area (a fragment `quant.q1_fragments` left out of one run) leaves its cell out
    /// of the candidate in every run: the dispersion is that of the other fragments.
    #[test]
    fn a_nan_cell_is_left_out_of_its_candidate_in_every_run() {
        let cand = |scale: f64, f3: f64| CandidateRun {
            cid: 1,
            areas: vec![(0, 100.0 * scale), (1, 50.0), (2, 25.0), (3, f3)],
        };
        let three = |scale: f64| CandidateRun {
            cid: 1,
            areas: vec![(0, 100.0 * scale), (1, 50.0), (2, 25.0)],
        };
        let with_nan: Vec<Vec<CandidateRun>> = [(1.0, 10.0), (1.2, f64::NAN), (0.9, 10.0)]
            .iter()
            .map(|&(k, f3)| vec![cand(k, f3)])
            .collect();
        let without: Vec<Vec<CandidateRun>> =
            [1.0, 1.2, 0.9].iter().map(|&k| vec![three(k)]).collect();
        assert_eq!(
            dispersion_label_free(&with_nan),
            dispersion_label_free(&without)
        );
    }

    fn pattern_case(masked: &[bool]) -> PatternQuantity {
        // Four fragments, a Gaussian elution over five samples, fragment 3 interfered.
        let rt = [10.0, 11.0, 12.0, 13.0, 14.0];
        let pred = [1.0f32, 0.8, 0.6, 0.5];
        let g = [0.2, 0.7, 1.0, 0.7, 0.2];
        let mut x = Vec::new();
        for (f, &pv) in pred.iter().enumerate() {
            for (t, &gt) in g.iter().enumerate() {
                let mut v = 100.0 * (pv as f64).powf(PATTERN_GAMMA) * gt;
                if f == 3 {
                    v += 400.0 * if t == 2 { 1.0 } else { 0.5 };
                }
                x.push(v);
            }
        }
        let eligible = [true; 4];
        pattern_quantity(
            &PatternInput {
                x: &x,
                rt: &rt,
                pred: &pred,
                eligible: &eligible,
                masked,
            },
            5.0,
            5.0,
            false,
            1.0,
            false,
        )
    }

    /// The signal-to-noise rule: `snr_med` is the median over the runs of log2(fit / phi),
    /// the fit being the second level on the stored areas; a candidate without areas has
    /// none; a lower floor changes a noisy fit and leaves a clean one.
    #[test]
    fn snr_med_is_the_median_log2_quantity_over_phi() {
        let names: Vec<String> = ["y3", "y4", "y5"].iter().map(|s| s.to_string()).collect();
        let pred = [("y3", 1.0f32), ("y4", 0.5), ("y5", 0.25)];
        let p = |v: f32| (v as f64).powf(PATTERN_GAMMA);
        let run = |k: f64| vec![(0u32, k * p(1.0)), (1, k * p(0.5)), (2, k * p(0.25))];
        let fit = PatternFit {
            phi: 10.0,
            dt: 1.0,
            observed: [(7u32, names.iter().cloned().collect())]
                .into_iter()
                .collect(),
            areas: [(7u32, vec![run(80.0), run(160.0), run(320.0)])]
                .into_iter()
                .collect(),
            names,
            ..Default::default()
        };
        let scale = p(1.0) + p(0.5) + p(0.25);
        let want = (160.0 * scale / 10.0f64).log2();
        let got = fit.snr_med(7, &pred).unwrap();
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert_eq!(fit.snr_med(8, &pred), None);
        // On areas that match the pattern exactly, no weight changes, whatever the floor.
        let pp: Vec<f64> = pred.iter().map(|f| p(f.1)).collect();
        let a: Vec<f64> = pp.iter().map(|v| 3.0 * v).collect();
        let on = [true; 3];
        assert_eq!(
            fit_areas(&a, &pp, &on, 10.0, 1.0, false),
            fit_areas(&a, &pp, &on, 10.0, 0.5, false)
        );
        // An interfered fragment near the noise level: the lower floor down-weights it more.
        let b = [3.0 * pp[0], 3.0 * pp[1], 3.0 * pp[2] + 40.0];
        let (full, low) = (
            fit_areas(&b, &pp, &on, 10.0, 1.0, false),
            fit_areas(&b, &pp, &on, 10.0, 0.5, false),
        );
        assert!(low < full, "{low} {full}");
    }

    /// `quant.huber_two_sided`: a fragment below the pattern is down-weighted as one above it
    /// is, so the quantity of a candidate that lost one fragment rises towards the others';
    /// on clean data the two rules agree.
    #[test]
    fn the_two_sided_huber_down_weights_a_fragment_below_the_pattern() {
        let rt = [10.0, 11.0, 12.0, 13.0, 14.0];
        let pred = [1.0f32, 0.8, 0.6, 0.5];
        let g = [0.2, 0.7, 1.0, 0.7, 0.2];
        let q = |lost: bool, two_sided: bool| {
            let mut x = Vec::new();
            for (f, &pv) in pred.iter().enumerate() {
                for &gt in &g {
                    // Fragment 0 lost nine tenths of its signal.
                    let k = if lost && f == 0 { 100.0 } else { 1000.0 };
                    x.push(k * (pv as f64).powf(PATTERN_GAMMA) * gt);
                }
            }
            pattern_quantity(
                &PatternInput {
                    x: &x,
                    rt: &rt,
                    pred: &pred,
                    eligible: &[true; 4],
                    masked: &[],
                },
                5.0,
                5.0,
                false,
                1.0,
                two_sided,
            )
            .0
            .unwrap()
        };
        let (one, two) = (q(true, false), q(true, true));
        assert!(two > one, "{two} {one}");
        let clean = q(false, false);
        assert!((q(false, true) - clean).abs() <= 1e-9 * clean);
        assert!(two < clean);
    }

    /// No mask is the fit as it was; a masked slot takes no part in the fit but stays in the
    /// set and the scale; every slot masked gives no quantity.
    #[test]
    fn a_masked_slot_leaves_the_fit_and_keeps_the_set() {
        let none = pattern_case(&[]);
        assert_eq!(pattern_case(&[false; 4]), none);
        let m = pattern_case(&[false, false, false, true]);
        assert_eq!(m.1, none.1);
        assert_eq!(m.2, "quantified");
        // The masked fit sees only the clean fragments: their quantity is the clean one,
        // 100 x the pattern scale x the trapezoid of g.
        let p = |v: f32| (v as f64).powf(PATTERN_GAMMA);
        let scale = p(1.0) + p(0.8) + p(0.6);
        let want = 100.0
            * scale
            * weighted_area(
                &[0.2, 0.7, 1.0, 0.7, 0.2],
                &trapezoid_weights(&[10.0, 11.0, 12.0, 13.0, 14.0]),
            );
        assert!(
            (m.0.unwrap() - want).abs() < 1e-9 * want,
            "{:?} vs {want}",
            m.0
        );
        assert_eq!(
            pattern_case(&[true; 4]),
            (None, 4, "no_belonging_pattern_fragments")
        );
    }

    #[test]
    fn trapezoid_weights_match_the_trapezoid_rule() {
        let w = trapezoid_weights(&[f64::NAN, 10.0, 11.0, 13.0, f64::NAN]);
        assert_eq!(w, vec![0.0, 0.5, 1.5, 1.0, 0.0]);
        let x = [0.0, 2.0, 4.0, 2.0, 0.0];
        // (2 + 4) / 2 * 1 + (4 + 2) / 2 * 2 = 9
        assert_eq!(weighted_area(&x, &w), 9.0);
        assert_eq!(
            trapezoid_weights(&[f64::NAN, 5.0, f64::NAN]),
            vec![0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn scaled_profile_shift_resists_single_fragment_interference_and_is_scale_invariant() {
        // Five clean fragments peak at the centre (j=3); one weak fragment carries a 50x spike at j=5.
        let preds = [1.0f64, 0.8, 0.7, 0.6, 0.5, 0.2];
        let clean = [0.0, 0.0, 0.3, 1.0, 0.3, 0.0, 0.0];
        let mut raw_prof = [0.0f64; 2 * PROFILE_SPAN + 1];
        let mut scaled_prof = [0.0f64; 2 * PROFILE_SPAN + 1];
        let mut scaled_100x = [0.0f64; 2 * PROFILE_SPAN + 1];
        for (f, &p) in preds.iter().enumerate() {
            for j in 0..7 {
                let mut v = 100.0 * p * clean[j];
                if f == 5 && j == 5 {
                    v += 5_000.0;
                }
                raw_prof[j] += v;
                scaled_prof[j] += p.sqrt() * v.powf(PROFILE_SHIFT_POWER);
                scaled_100x[j] += p.sqrt() * (100.0 * v).powf(PROFILE_SHIFT_POWER);
            }
        }
        assert_eq!(profile_shift(&raw_prof), 1);
        assert_eq!(profile_shift(&scaled_prof), 0);
        assert_eq!(profile_shift(&scaled_100x), 0);
    }

    #[test]
    fn pass1_elution_summary_is_scale_invariant_and_coelution_weight_rejects_flat_fragment() {
        let g = [0.0, 0.05, 0.4, 1.0, 0.4, 0.05, 0.0];
        let rt = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let pred = [1.0f32, 0.8, 0.6, 0.4];
        let p = pattern_intensity(&pred);
        let mut x1 = Vec::new();
        let mut x100 = Vec::new();
        // Fragment 3 carries a late-eluting interferer that does not co-elute with g.
        let bad = [0.0, 0.0, 0.0, 2.0, 12.0, 18.0, 18.0];
        for (f, &pf) in p.iter().enumerate() {
            for (t, &gt) in g.iter().enumerate() {
                let v = if f == 3 { bad[t] } else { 100.0 * pf * gt };
                x1.push(v);
                x100.push(100.0 * v);
            }
        }
        let s1 = pass1_elution_summary(&x1, &rt, &pred, &[]);
        let s2 = pass1_elution_summary(&x100, &rt, &pred, &[]);
        for (a, b) in s1.g_norm.iter().zip(&s2.g_norm) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!((s2.g_area / s1.g_area - 100.0).abs() < 1e-6);
        assert!((s2.run_weight / s1.run_weight - 100.0).abs() < 1e-6);
        for (a, b) in s1.corr.iter().zip(&s2.corr) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        assert!(s1.corr[0] > 0.99 && s1.corr[1] > 0.99 && s1.corr[2] > 0.99);
        assert!(s1.corr[3] < 0.2, "interfered fragment corr: {}", s1.corr[3]);

        // Empty weights are bit-identical to pattern_quantity; co-elution weights pull the
        // quantity closer to the true clean value.
        let elig = [true; 4];
        let inp = PatternInput {
            x: &x1,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let a = pattern_quantity(&inp, 10.0, 2.0, false, 1.0, true);
        let b = pattern_quantity_weighted(&inp, 10.0, 2.0, false, 1.0, true, &[]);
        assert_eq!(a.0.map(f64::to_bits), b.0.map(f64::to_bits));

        let fw: Vec<f64> = s1
            .corr
            .iter()
            .map(|&c| ELUTION_CORR_FLOOR + (1.0 - ELUTION_CORR_FLOOR) * c.clamp(0.0, 1.0))
            .collect();
        let q_unw = a.0.unwrap();
        let q_w = pattern_quantity_weighted(&inp, 10.0, 2.0, false, 1.0, true, &fw)
            .0
            .unwrap();
        let q_true = 100.0 * (p[0] + p[1] + p[2]) * weighted_area(&g, &trapezoid_weights(&rt));
        assert!(
            (q_w - q_true).abs() < (q_unw - q_true).abs(),
            "expected weighted {q_w} closer to {q_true} than {q_unw}"
        );
    }

    #[test]
    fn flattop_elution_kernel_is_phase_invariant_and_attenuates_flank_interference() {
        let g_asym = [0.0, 0.02, 0.4, 1.0, 0.1, 0.0, 0.0];
        let g_sym = symmetrise_profile(&g_asym);
        for t in 0..7 {
            assert!((g_sym[t] - g_sym[6 - t]).abs() < 1e-12);
        }
        let g_ft = flattop_core_profile(&g_sym);
        assert_eq!((g_ft[2], g_ft[3], g_ft[4]), (1.0, 1.0, 1.0));
        assert!(g_ft[0] < 0.05 && g_ft[6] < 0.05);

        // Nyquist phase invariance: a narrow 1-scan peak at t=2, t=3, or t=4 yields the exact
        // same flat-top weighted quantity.
        let pred = [1.0f32, 0.8, 0.6];
        let rt = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0];
        let p = pattern_intensity(&pred);
        let elig = [true; 3];
        let ek = ElutionKernel {
            gbar: Some(&g_asym),
            frag_weight: &[],
            apply_kernel: true,
            alpha: ELUTION_FLATTOP_ALPHA,
            edge_lambda: 0.0,
        };
        let mut qs = Vec::new();
        for apex in [2usize, 3, 4] {
            let mut x = vec![0.0f64; 3 * 7];
            for (f, &pf) in p.iter().enumerate() {
                x[f * 7 + apex] = 1000.0 * pf;
            }
            let inp = PatternInput {
                x: &x,
                rt: &rt,
                pred: &pred,
                eligible: &elig,
                masked: &[],
            };
            qs.push(
                pattern_quantity_with_kernel(&inp, 10.0, 2.0, false, 1.0, true, Some(&ek))
                    .0
                    .unwrap(),
            );
        }
        assert!((qs[0] - qs[1]).abs() < 1e-9 * qs[1], "t=2 vs t=3: {qs:?}");
        assert!((qs[2] - qs[1]).abs() < 1e-9 * qs[1], "t=4 vs t=3: {qs:?}");

        // Flank interference at t=0 and t=6 is strongly suppressed relative to uniform trapezoid.
        let g_peak = [0.0, 0.05, 0.4, 1.0, 0.4, 0.05, 0.0];
        let mut x_clean = Vec::new();
        let mut x_flank = Vec::new();
        for &pf in &p {
            for (t, &gt) in g_peak.iter().enumerate() {
                let c = 100.0 * pf * gt;
                x_clean.push(c);
                x_flank.push(c + if t == 0 || t == 6 { 40.0 * pf } else { 0.0 });
            }
        }
        let inp_clean = PatternInput {
            x: &x_clean,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let inp_flank = PatternInput {
            x: &x_flank,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let q_raw_c = pattern_quantity(&inp_clean, 10.0, 2.0, false, 1.0, true)
            .0
            .unwrap();
        let q_raw_f = pattern_quantity(&inp_flank, 10.0, 2.0, false, 1.0, true)
            .0
            .unwrap();
        let ek2 = ElutionKernel {
            gbar: Some(&g_peak),
            frag_weight: &[],
            apply_kernel: true,
            alpha: ELUTION_FLATTOP_ALPHA,
            edge_lambda: 0.0,
        };
        let q_ft_c =
            pattern_quantity_with_kernel(&inp_clean, 10.0, 2.0, false, 1.0, true, Some(&ek2))
                .0
                .unwrap();
        let q_ft_f =
            pattern_quantity_with_kernel(&inp_flank, 10.0, 2.0, false, 1.0, true, Some(&ek2))
                .0
                .unwrap();
        let err_raw = (q_raw_f / q_raw_c).ln().abs();
        let err_ft = (q_ft_f / q_ft_c).ln().abs();
        assert!(
            err_ft < 0.5 * err_raw,
            "expected flat-top flank error {err_ft} << raw {err_raw}"
        );
    }

    #[test]
    fn edge_baseline_removes_constant_background_without_clipping_wide_peaks() {
        let rt = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let pred = [1.0f32, 0.8, 0.6, 0.4];
        let p = pattern_intensity(&pred);
        let elig = [true; 4];

        // 1. Narrow peak + constant additive background on all fragments.
        let g_narrow = [0.0, 0.05, 0.4, 1.0, 0.4, 0.05, 0.0];
        let x_clean: Vec<f64> = p
            .iter()
            .flat_map(|&pf| g_narrow.iter().map(move |&gt| 100.0 * pf * gt))
            .collect();
        let x_dirty: Vec<f64> = x_clean.iter().map(|&v| v + 30.0).collect();
        let inp_c = PatternInput {
            x: &x_clean,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let inp_d = PatternInput {
            x: &x_dirty,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let ek_no = ElutionKernel {
            gbar: Some(&g_narrow),
            frag_weight: &[],
            apply_kernel: true,
            alpha: ELUTION_FLATTOP_ALPHA,
            edge_lambda: 0.0,
        };
        let ek_yes = ElutionKernel {
            edge_lambda: ELUTION_EDGE_LAMBDA,
            ..ek_no
        };
        let q_no_c =
            pattern_quantity_with_kernel(&inp_c, 10.0, 2.0, false, 1.0, true, Some(&ek_no))
                .0
                .unwrap();
        let q_no_d =
            pattern_quantity_with_kernel(&inp_d, 10.0, 2.0, false, 1.0, true, Some(&ek_no))
                .0
                .unwrap();
        let q_yes_c =
            pattern_quantity_with_kernel(&inp_c, 10.0, 2.0, false, 1.0, true, Some(&ek_yes))
                .0
                .unwrap();
        let q_yes_d =
            pattern_quantity_with_kernel(&inp_d, 10.0, 2.0, false, 1.0, true, Some(&ek_yes))
                .0
                .unwrap();
        assert!((q_yes_c - q_no_c).abs() < 1e-9 * q_no_c);
        assert!((q_yes_d / q_yes_c).ln().abs() < (q_no_d / q_no_c).ln().abs());

        // 2. Wide peak with genuine non-zero edges (g[0] = g[6] = 0.45): clean trace is untouched.
        let g_wide = [0.45, 0.65, 0.90, 1.0, 0.90, 0.65, 0.45];
        let x_wide: Vec<f64> = p
            .iter()
            .flat_map(|&pf| g_wide.iter().map(move |&gt| 100.0 * pf * gt))
            .collect();
        let inp_w = PatternInput {
            x: &x_wide,
            rt: &rt,
            pred: &pred,
            eligible: &elig,
            masked: &[],
        };
        let ek_w_no = ElutionKernel {
            gbar: Some(&g_wide),
            frag_weight: &[],
            apply_kernel: true,
            alpha: ELUTION_FLATTOP_ALPHA,
            edge_lambda: 0.0,
        };
        let ek_w_yes = ElutionKernel {
            edge_lambda: ELUTION_EDGE_LAMBDA,
            ..ek_w_no
        };
        let qw0 = pattern_quantity_with_kernel(&inp_w, 10.0, 2.0, false, 1.0, true, Some(&ek_w_no))
            .0
            .unwrap();
        let qw1 =
            pattern_quantity_with_kernel(&inp_w, 10.0, 2.0, false, 1.0, true, Some(&ek_w_yes))
                .0
                .unwrap();
        assert!(
            (qw1 - qw0).abs() < 1e-9 * qw0,
            "wide peak clipped: {qw0} vs {qw1}"
        );
    }

    #[test]
    fn quant_confidence_rewards_clean_peaks_penalises_interference_and_gates_mbr() {
        let rt = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let pred = [1.0f32, 0.85, 0.7, 0.55, 0.4, 0.3];
        let names = ["f0", "f1", "f2", "f3", "f4", "f5"];
        let p = pattern_intensity(&pred);
        let elig = [true; 6];
        let g = [0.02, 0.15, 0.65, 1.0, 0.65, 0.15, 0.02];

        // Clean peak x across 6 fragments.
        let x_clean: Vec<f64> = p
            .iter()
            .flat_map(|&pf| g.iter().map(move |&gt| 200.0 * pf * gt))
            .collect();
        let tw = trapezoid_weights(&rt);
        let a_clean: Vec<f64> = (0..6)
            .map(|f| weighted_area(&x_clean[f * 7..(f + 1) * 7], &tw))
            .collect();
        let sum_a: f64 = a_clean.iter().sum();
        let rw = sum_a.sqrt();
        let es_clean = pass1_elution_summary(&x_clean, &rt, &pred, &[]);
        let gw = es_clean.g_area.sqrt();

        // Build a 4-run consensus PatternFit where the other 3 runs look like clean peak.
        let mut fit = PatternFit {
            phi: 15.0,
            dt: 1.0,
            ..Default::default()
        };
        let mut t_map = BTreeMap::new();
        let mut pc_map = BTreeMap::new();
        for (f, &nm) in names.iter().enumerate() {
            t_map.insert(nm.to_string(), 4.0 * rw * (a_clean[f] / sum_a));
            pc_map.insert(nm.to_string(), 0.99);
        }
        fit.t_sum.insert(1, (4.0 * rw, t_map));
        fit.pc_bar.insert(1, pc_map);
        fit.gbar_sum.insert(
            1,
            es_clean
                .g_norm
                .iter()
                .map(|&v| 4.0 * gw * (v as f64))
                .collect(),
        );
        fit.med_hwhm.insert(1, 1.5);

        let clean_flank = [0.5; 6];
        let ls_clean = candidate_quant_confidence_log_sum(&QuantConfidenceInput {
            cid: 1,
            x: &x_clean,
            rt: &rt,
            pred: &pred,
            names: &names,
            eligible: &elig,
            masked: &[],
            flank_mean: &clean_flank,
            hwhm: 1.5,
            fit: &fit,
        })
        .unwrap();
        let c_clean_fp = finalize_quant_confidence(ls_clean, 0.0001, Some(true));
        let c_clean_mbr = finalize_quant_confidence(ls_clean, 0.0001, Some(false));
        assert!(c_clean_fp > 0.85, "clean first-pass too low: {c_clean_fp}");
        assert!(
            (c_clean_mbr - c_clean_fp.powf(MBR_CONFIDENCE_GAMMA)).abs() < 1e-12,
            "exact Bayesian MBR power gate"
        );
        // High run_psm_q lowers confidence.
        let c_weak_id = finalize_quant_confidence(ls_clean, 0.01, Some(true));
        assert!(c_weak_id < c_clean_fp, "{c_weak_id} vs {c_clean_fp}");

        // Interfered fragments 1 and 2 with an off-centre interfering peak.
        let mut x_intf = x_clean.clone();
        let g_intf = [0.9, 1.0, 0.5, 0.1, 0.0, 0.0, 0.0];
        for f in [1usize, 2] {
            for t in 0..7 {
                x_intf[f * 7 + t] += 500.0 * g_intf[t];
            }
        }
        let ls_intf = candidate_quant_confidence_log_sum(&QuantConfidenceInput {
            cid: 1,
            x: &x_intf,
            rt: &rt,
            pred: &pred,
            names: &names,
            eligible: &elig,
            masked: &[],
            flank_mean: &clean_flank,
            hwhm: 1.5,
            fit: &fit,
        })
        .unwrap();
        let c_intf_fp = finalize_quant_confidence(ls_intf, 0.0001, Some(true));
        let c_intf_mbr = finalize_quant_confidence(ls_intf, 0.0001, Some(false));
        assert!(
            c_intf_fp < c_clean_fp - 0.10,
            "interference not penalised: {c_intf_fp} vs {c_clean_fp}"
        );
        // Clean MBR still outranks interfered first-pass if clean is very high, and noisy MBR
        // drops sharply relative to clean MBR.
        assert!(c_clean_mbr - c_intf_mbr > c_clean_fp - c_intf_fp);

        // Flat / elevated baseline + high flank contamination + distorted HWHM.
        let x_flat: Vec<f64> = x_clean.iter().map(|&v| v + 120.0).collect();
        let dirty_flank = [120.0; 6];
        let ls_flat = candidate_quant_confidence_log_sum(&QuantConfidenceInput {
            cid: 1,
            x: &x_flat,
            rt: &rt,
            pred: &pred,
            names: &names,
            eligible: &elig,
            masked: &[],
            flank_mean: &dirty_flank,
            hwhm: 4.5,
            fit: &fit,
        })
        .unwrap();
        let c_flat = finalize_quant_confidence(ls_flat, 0.0001, Some(true));
        assert!(
            c_flat < c_clean_fp - 0.15,
            "flat/flank/hwhm not penalised: {c_flat} vs {c_clean_fp}"
        );

        // Exact LOO subtraction: a candidate seen only in THIS run subtracts itself out
        // cleanly and falls back to the predicted pattern without self-leakage.
        let mut single_fit = PatternFit {
            phi: 15.0,
            dt: 1.0,
            ..Default::default()
        };
        let mut t1 = BTreeMap::new();
        for (f, &nm) in names.iter().enumerate() {
            t1.insert(nm.to_string(), rw * (a_clean[f] / sum_a));
        }
        single_fit.t_sum.insert(1, (rw, t1));
        single_fit.gbar_sum.insert(
            1,
            es_clean.g_norm.iter().map(|&v| gw * (v as f64)).collect(),
        );
        let ls_self_only = candidate_quant_confidence_log_sum(&QuantConfidenceInput {
            cid: 1,
            x: &x_clean,
            rt: &rt,
            pred: &pred,
            names: &names,
            eligible: &elig,
            masked: &[],
            flank_mean: &clean_flank,
            hwhm: 1.5,
            fit: &single_fit,
        })
        .unwrap();
        let ls_empty_fit = candidate_quant_confidence_log_sum(&QuantConfidenceInput {
            cid: 1,
            x: &x_clean,
            rt: &rt,
            pred: &pred,
            names: &names,
            eligible: &elig,
            masked: &[],
            flank_mean: &clean_flank,
            hwhm: 1.5,
            fit: &PatternFit {
                phi: 15.0,
                dt: 1.0,
                ..Default::default()
            },
        })
        .unwrap();
        assert!(
            (ls_self_only - ls_empty_fit).abs() < 1e-12,
            "single-run LOO leaked self: {ls_self_only} vs {ls_empty_fit}"
        );

        // Condition-blind botH_gmean precursor aggregation.
        let agg = aggregate_precursor_confidence(&[0.95, 0.20, f64::NAN, 0.90, 0.10, 0.92, 0.15])
            .unwrap();
        let want = (0.10f64 * 0.15 * 0.20).cbrt();
        assert!((agg - want).abs() < 1e-12, "{agg} vs {want}");
        assert_eq!(aggregate_precursor_confidence(&[f64::NAN]), None);
        assert_eq!(aggregate_precursor_confidence(&[]), None);
        let single = aggregate_precursor_confidence(&[0.73]).unwrap();
        assert!((single - 0.73).abs() < 1e-12);
    }

    #[test]
    fn global_frag_cal_recovers_instrument_transfer_and_skips_tiny_pools() {
        // Below 100 candidates -> None.
        let tiny = vec![vec![(10.0, 1.0, 500.0, true, false); 6]; 20];
        assert!(fit_global_frag_cal(&tiny).is_none());

        // Synthetic 150 candidates with known global transfer beta + per-candidate abundance
        // and one outlier fragment on every fifth candidate.
        let truth = [1.12f64, 0.25, -0.18, 0.30, -0.45];
        let mut by_cand = Vec::with_capacity(150);
        for c in 0..150usize {
            let log_scale = 8.0 + 0.02 * (c as f64);
            let mut frags = Vec::with_capacity(7);
            for f in 0..7usize {
                let pred = 0.05 + 0.15 * (((c + f * 3) % 7) as f64 + 1.0);
                let mz = 250.0 + 180.0 * (f as f64) + 7.0 * ((c % 5) as f64);
                let is_y = (f + c) % 2 == 0;
                let is_z2 = f == 5 || (f == 6 && c % 3 == 0);
                let m = (mz - 600.0) / 500.0;
                let mut ln_a = log_scale
                    + truth[0] * pred.ln()
                    + truth[1] * m
                    + truth[2] * m * m
                    + truth[3] * if is_y { 1.0 } else { 0.0 }
                    + truth[4] * if is_z2 { 1.0 } else { 0.0 };
                // Inject one big outlier on candidate % 5 == 0, fragment 0 (trimmed by |d-med|<1.5).
                if c % 5 == 0 && f == 0 {
                    ln_a += 4.0;
                }
                frags.push((ln_a.exp(), pred, mz, is_y, is_z2));
            }
            by_cand.push(frags);
        }
        let (beta, n_cands, n_frags) = fit_global_frag_cal(&by_cand).unwrap();
        assert_eq!(n_cands, 150);
        assert!(n_frags >= 950);
        for (i, (&got, &want)) in beta.iter().zip(&truth).enumerate() {
            assert!(
                (got - want).abs() < 0.03,
                "beta[{i}] got={got:.4} want={want:.4}"
            );
        }

        // calibrated_pred transforms raw pred so pattern_intensity() matches exp(beta . x) up to
        // a per-candidate multiplicative constant.
        let fit = PatternFit {
            frag_cal: Some(truth),
            ..Default::default()
        };
        let pred = [0.8f32, 0.4, 0.3, 0.2];
        let mz = [400.0f32, 700.0, 900.0, 500.0];
        let names = ["y5", "b4", "y8^2", "b6_2"];
        let cal = fit.calibrated_pred(&pred, &mz, &names).unwrap();
        let pat = pattern_intensity(&cal);
        let expected: Vec<f64> = (0..4)
            .map(|f| {
                let m = (mz[f] as f64 - 600.0) / 500.0;
                let (iy, iz2) = frag_flags(names[f]);
                (truth[0] * (pred[f] as f64).ln()
                    + truth[1] * m
                    + truth[2] * m * m
                    + truth[3] * if iy { 1.0 } else { 0.0 }
                    + truth[4] * if iz2 { 1.0 } else { 0.0 })
                .exp()
            })
            .collect();
        let ratio0 = pat[0] / expected[0];
        for f in 1..4 {
            let r = pat[f] / expected[f];
            assert!(
                (r / ratio0 - 1.0).abs() < 1e-5,
                "slot {f} ratio mismatch: {r} vs {ratio0}"
            );
        }

        // Fragments beyond [200, 1350] m/z are clamped to the boundary so the quadratic term
        // cannot blow up on heavy or ultra-light fragments.
        let extreme_pred = [0.5f32, 0.5, 0.5, 0.5];
        let extreme_mz = [1350.0f32, 1900.0, 200.0, 100.0];
        let extreme_names = ["y9", "y9", "b2", "b2"];
        let extreme_cal = fit
            .calibrated_pred(&extreme_pred, &extreme_mz, &extreme_names)
            .unwrap();
        assert!((extreme_cal[0] - extreme_cal[1]).abs() < 1e-6);
        assert!((extreme_cal[2] - extreme_cal[3]).abs() < 1e-6);
    }
}
