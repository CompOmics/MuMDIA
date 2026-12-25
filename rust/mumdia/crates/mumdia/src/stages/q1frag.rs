//! Per-fragment Q1 decisions of scanning-quadrupole spectra (`extract.q1_fragments`).
//!
//! In a SCIEX ZT Scan DIA run the quadrupole sweeps the precursor range once a cycle in steps
//! far smaller than its window, so the fragments of a precursor show up in a run of
//! consecutive steps of every cycle, centred where the calibrated window
//! (`rt_im_train.q1_calibrate`, [`crate::stages::q1cal`]) transmits the precursor's isotope
//! envelope. A fragment m/z that another precursor shares shows up centred where THAT
//! precursor is. This module reads, for one candidate, every library fragment's matched
//! intensity in each step of a patch around the precursor over the cycles around its apex,
//! keeps every step apart (summing the steps of a cycle lost 13.7% of the
//! identifications, docs/09_extract.md, section 10), and decides per fragment.
//!
//! **The patch.** Steps whose target lies within the calibrated window's reach (`h + e/2`)
//! of the precursor's expected Q1 centre, plus [`MARGIN_STEPS`] either side; the cycles
//! [`PATCH_CYCLES`] either side of the apex cycle (inside the candidate's RT window in
//! extract). A cell holds the intensity of the nearest peak within the fragment tolerance of
//! the offset-corrected fragment m/z in that cycle's scan of that step, the rule of the seed
//! and of the Q1 calibration.
//!
//! **The expected profile** of a fragment over the step targets is the transmission (a
//! trapezoid of half-width `h` and edge width `e`, centred `delta` above each target) summed
//! over the precursor's isotopes, weighted by the Poisson-averagine abundance times the
//! chance `(1 - f)^i` that the fragment stays monoisotopic (`isotope_weights`); its centre
//! in target units is `pm + sp * mean isotope - delta`. A shift `mu` (in steps) moves it.
//!
//! **The decision** ([`decide`]), in two rounds. A fragment is present when at least
//! [`MIN_CELLS`] of its cells within the window's reach of its expected centre are coherent:
//! they hold signal and so does a neighbouring step of the same cycle. The quadrupole
//! transmits a precursor through several consecutive steps, and a random match stands
//! alone: ZT Scan spectra hold about 1,550 peaks each, so a 20 ppm window finds a peak by
//! chance in roughly 2% of the cells, and a count of cells with signal would call nearly
//! every fragment present. The consensus elution over the round's set (each fragment
//! normalised to its own total) gives the 2D apex cycle, and the fragments' Q1 profiles are
//! their patches summed over the [`PROFILE_CYCLES`] cycles either side of it, every step
//! apart. One centre `mu` and one width (a scale of `h` and `e`, round 2 only) shared by the
//! set are fitted by least squares of the normalised profiles against the expected ones with
//! a scale (the fragment's height) and a floor each, on a grid of [`MU_STEP`] steps refined
//! by a parabola; each fragment's own centre comes from the same table at the shared width,
//! its residual is `1 - R^2` under the shared fit, and its 2D correlation is the Pearson
//! correlation over the whole patch of its cells with the elution of the set's other
//! fragments times its expected transmission at the shared centre. A present fragment
//! belongs when its own centre lies within the offset tolerance of the shared centre (the
//! shared centre clamped to within the centre tolerance of the expected one, so a candidate
//! whose fragments all sit elsewhere has none that belong) and its 2D correlation reaches the
//! correlation floor; otherwise it is interfered. Round 1 fits over every present fragment,
//! round 2 over the ones round 1 says belong (when at least two do).
//!
//! **The tolerances** are learned from the confident seed PSMs ([`learn`]): their fragments'
//! offsets from the shared centre, their shared centres and their 2D correlations, as the
//! median plus [`TOL_SIGMAS`] robust standard deviations (1.4826 MAD) and the
//! [`CORR_QUANTILE`] quantile of the correlation among the fragments within the offset
//! tolerance (with guards for a degenerate anchor set: [`MIN_OFFSET_TOL`],
//! [`MIN_CENTRE_TOL`], [`MAX_CORR_MIN`]); learned once without tolerances (one round over
//! every present fragment), then again from the two-round decisions under the first
//! tolerances.
//!
//! Deterministic: every sum runs in fragment, cycle and step order, ties keep the first.

use anyhow::{bail, Context, Result};
use mumdia_core::config::{interp_held, Q1FragModel, Q1FragTolerances, Q1OffsetTerm};
use mumdia_core::constants::{AVERAGINE_LAMBDA_PER_DA, ISOTOPE_SPACING, PROTON};
use rayon::prelude::*;
use serde_json::json;

use crate::calibrate::percentile;
use crate::spectra::{Ms2View, ScanPeaks};
use crate::stats::mad;

/// Cycles read either side of the apex cycle.
pub const PATCH_CYCLES: u32 = 3;
/// Cycles either side of the 2D apex the Q1 profiles sum.
pub const PROFILE_CYCLES: usize = 2;
/// Steps read beyond the calibrated window's reach, either side.
pub const MARGIN_STEPS: f64 = 2.0;
/// Fewest coherent cells (with signal, and signal in a neighbouring step of the same cycle)
/// within the window's reach a present fragment has.
pub const MIN_CELLS: usize = 3;
/// Isotopes of the precursor envelope (as `stages::q1cal`).
pub const ISOTOPES: usize = 6;
/// The centre grid: `-MU_MAX..=MU_MAX` steps by `MU_STEP`.
pub const MU_MAX: f64 = 6.0;
pub const MU_STEP: f64 = 0.25;
/// Grid points per step and on each side of 0.
const MU_Q: usize = 4;
const MU_K: usize = 24;
pub(crate) const MU_N: usize = 2 * MU_K + 1;
/// The width scales round 2 fits (of `h` and `e` together).
pub const WIDTHS: [f64; 3] = [0.85, 1.0, 1.2];
/// The tolerance rule: median plus this many robust standard deviations.
pub const TOL_SIGMAS: f64 = 3.0;
/// The correlation floor: this quantile of the 2D correlation of the anchors' fragments
/// within the offset tolerance.
pub const CORR_QUANTILE: f64 = 0.05;
/// Guards of the learned tolerances against a degenerate anchor set (too few, or too clean
/// to have a spread): the offset and centre tolerances are at least half a step (the
/// calibrated profiles' residual SD on ZT Scan is 0.23 steps), and the correlation floor is
/// at most 0.8.
pub const MIN_OFFSET_TOL: f64 = 0.5;
pub const MIN_CENTRE_TOL: f64 = 0.5;
pub const MAX_CORR_MIN: f64 = 0.8;
/// How far (in steps) a patch's targets may lie from an even spacing for [`decide`] to read
/// its expected profiles from the evenly spaced table: a twelfth of a centre-grid point, far
/// above the 1e-4 m/z the targets are keyed at and far below a missing step.
const UNIFORM_STEP_TOL: f64 = 0.02;
const ONE_WIDTH_IDX: usize = 1;
const ALL_WIDTHS: [usize; WIDTHS.len()] = [0, 1, 2];
const _: () = assert!(WIDTHS[ONE_WIDTH_IDX] == 1.0);

/// Sentinel in `Patch::peak_idx` indicating no matched peak in that cell.
pub const NO_PEAK: u32 = u32::MAX;

/// The fragment classes of `q1f_frag_class`.
pub const ABSENT: u8 = 0;
pub const BELONGS: u8 = 1;
pub const INTERFERED: u8 = 2;

const _: () = assert!(MU_K == (MU_MAX as usize) * MU_Q && MU_Q == (1.0 / MU_STEP) as usize);

/// The share of a precursor ion at distance `x` from a window's centre that it transmits:
/// whole within `h - e/2`, nothing beyond `h + e/2`, linear in between.
pub(crate) fn transmission(x: f64, h: f64, e: f64) -> f64 {
    let ax = x.abs();
    if e <= 0.0 {
        return if ax <= h { 1.0 } else { 0.0 };
    }
    ((h + 0.5 * e - ax) / e).clamp(0.0, 1.0)
}

/// The neutral mass of an ion of m/z `mz` and charge `z`.
fn neutral(mz: f64, z: i32) -> f64 {
    (mz - PROTON) * z as f64
}

/// Stack-allocated Poisson-averagine abundances for `M+0 .. M+(ISOTOPES-1)`, matching
/// `mumdia_core::constants::averagine_isotopes(mass, ISOTOPES)` bit-for-bit.
fn averagine_isotopes_arr(mass: f64) -> [f64; ISOTOPES] {
    let lambda = (AVERAGINE_LAMBDA_PER_DA * mass).max(0.0);
    let mut v = [0.0f64; ISOTOPES];
    let mut t = (-lambda).exp();
    for (k, dst) in v.iter_mut().enumerate() {
        if k > 0 {
            t *= lambda / k as f64;
        }
        *dst = t;
    }
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        for x in &mut v {
            *x /= s;
        }
    }
    v
}

/// Conditional fragment isotope weights from an already-computed precursor envelope.
fn isotope_weights_from_pre(
    pre: &[f64; ISOTOPES],
    m_neutral: f64,
    fmz: f64,
    fz: i32,
) -> [f64; ISOTOPES] {
    // A precursor without a mass (m/z at or below a proton, a charge of 0) or a fragment
    // without a finite one has no share: the whole envelope, rather than NaN weights.
    let frac = neutral(fmz, fz) / m_neutral;
    let frac = if m_neutral > 0.0 && frac.is_finite() {
        frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut w = *pre;
    let mut keep = 1.0;
    for x in w.iter_mut() {
        *x *= keep;
        keep *= 1.0 - frac;
    }
    let s: f64 = w.iter().sum();
    if s > 0.0 {
        for x in w.iter_mut() {
            *x /= s;
        }
    }
    w
}

/// Stack-allocated [`isotope_weights`].
pub(crate) fn isotope_weights_arr(pm: f64, z: i32, fmz: f64, fz: i32) -> [f64; ISOTOPES] {
    let m = neutral(pm, z);
    let pre = averagine_isotopes_arr(m);
    isotope_weights_from_pre(&pre, m, fmz, fz)
}

/// The precursor isotopes' weights for a fragment: Poisson-averagine abundance times the
/// chance `(1 - f)^i` that the fragment stays monoisotopic, `f` its share of the precursor
/// mass, normalised.
pub(crate) fn isotope_weights(pm: f64, z: i32, fmz: f64, fz: i32) -> Vec<f64> {
    isotope_weights_arr(pm, z, fmz, fz).to_vec()
}

/// Sum of squares of `y / sum(y)` against `s E + b` with the per-profile scale `s >= 0` and
/// floor `b >= 0` that fit best.
pub(crate) fn profile_sse(y: &[f64], e: &[f64]) -> f64 {
    let tot: f64 = y.iter().sum();
    let n = y.len() as f64;
    let (mut see, mut se, mut sey, mut sy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&yk, &ek) in y.iter().zip(e) {
        let yn = yk / tot;
        see += ek * ek;
        se += ek;
        sey += ek * yn;
        sy += yn;
        syy += yn * yn;
    }
    sse_of(n, see, se, sey, sy, syy)
}

/// [`profile_sse`] from its sums: the non-negative least squares of two unknowns. Where the
/// unconstrained fit leaves the non-negative orthant (an expected profile that runs against
/// the observed one wants a negative scale) or the two regressors are collinear (a constant
/// expected profile), the best fit lies on a boundary, the scale alone or the floor alone,
/// and the smaller of the two is it. Never negative: the expansion of a near-perfect fit
/// cancels to within rounding of 0 on either side.
#[inline]
pub(crate) fn sse_of(n: f64, see: f64, se: f64, sey: f64, sy: f64, syy: f64) -> f64 {
    // sum (yn - s e - b)^2, expanded.
    let at = |s: f64, b: f64| {
        (syy + s * s * see + b * b * n - 2.0 * s * sey - 2.0 * b * sy + 2.0 * s * b * se).max(0.0)
    };
    let det = see * n - se * se;
    if det.abs() > 1e-12 {
        let s = (sey * n - se * sy) / det;
        let b = (see * sy - se * sey) / det;
        if s >= 0.0 && b >= 0.0 {
            return at(s, b);
        }
    }
    let scale = at(if see > 0.0 { (sey / see).max(0.0) } else { 0.0 }, 0.0);
    let floor = at(0.0, if n > 0.0 { (sy / n).max(0.0) } else { 0.0 });
    scale.min(floor)
}

/// Below this total sum of squares a normalised profile is flat: its `1 - R^2` is 0, not the
/// ratio of two rounding errors.
const SST_EPS: f64 = 1e-12;

/// The total sum of squares of the normalised profile `yn` about its mean. Centred, so a
/// flat profile gives the rounding of 0 rather than of `sum(yn^2) - sum(yn)^2 / n`.
pub(crate) fn sst_of(yn: &[f64]) -> f64 {
    if yn.is_empty() {
        return 0.0;
    }
    let mean = yn.iter().sum::<f64>() / yn.len() as f64;
    yn.iter().map(|v| (v - mean) * (v - mean)).sum()
}

/// `1 - R^2` from a profile's SSE and SST, clamped to [0, 1]; 0 for a flat profile.
pub(crate) fn resid_ratio(sse: f64, sst: f64) -> f64 {
    if sst > SST_EPS {
        (sse / sst).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The window-centre offset (m/z) of the model at precursor m/z `pm`, fragment m/z `fmz`
/// and retention time `rt`; `fmz = None` leaves the fragment term out (its terms are
/// centred on the profiles, so that is the term's mean).
pub(crate) fn offset_mz(m: &Q1FragModel, pm: f64, fmz: Option<f64>, rt: f64) -> f64 {
    m.offset_terms
        .iter()
        .map(|t| match t.var.as_str() {
            "precursor_mz" => interp_held(&t.grid, &t.offset_mz, pm),
            "fragment_mz" => fmz.map_or(0.0, |f| interp_held(&t.grid, &t.offset_mz, f)),
            "rt" => interp_held(&t.grid, &t.offset_mz, rt),
            _ => 0.0,
        })
        .sum()
}

/// Pre-evaluated non-fragment offset terms preserving exact term-order summation.
enum OffsetCache<'a> {
    Const(f64),
    Terms {
        terms: &'a [Q1OffsetTerm],
        pre: [f64; 4],
    },
    Slow {
        m: &'a Q1FragModel,
        pm: f64,
        rt: f64,
    },
}

impl<'a> OffsetCache<'a> {
    fn new(m: &'a Q1FragModel, pm: f64, rt: f64) -> (f64, Self) {
        let has_frag = m.offset_terms.iter().any(|t| t.var == "fragment_mz");
        if !has_frag {
            let base = offset_mz(m, pm, None, rt);
            (base, OffsetCache::Const(base))
        } else if m.offset_terms.len() <= 4 {
            let mut pre = [0.0f64; 4];
            let mut base = 0.0f64;
            for (i, t) in m.offset_terms.iter().enumerate() {
                let v = match t.var.as_str() {
                    "precursor_mz" => interp_held(&t.grid, &t.offset_mz, pm),
                    "rt" => interp_held(&t.grid, &t.offset_mz, rt),
                    _ => 0.0,
                };
                pre[i] = v;
                base += v;
            }
            (
                base,
                OffsetCache::Terms {
                    terms: &m.offset_terms,
                    pre,
                },
            )
        } else {
            let base = offset_mz(m, pm, None, rt);
            (base, OffsetCache::Slow { m, pm, rt })
        }
    }

    #[inline]
    fn at_frag(&self, fmz: f64) -> f64 {
        match *self {
            OffsetCache::Const(base) => base,
            OffsetCache::Terms { terms, pre } => {
                let mut sum = 0.0f64;
                for (i, t) in terms.iter().enumerate() {
                    let v = if t.var == "fragment_mz" {
                        interp_held(&t.grid, &t.offset_mz, fmz)
                    } else {
                        pre[i]
                    };
                    sum += v;
                }
                sum
            }
            OffsetCache::Slow { m, pm, rt } => offset_mz(m, pm, Some(fmz), rt),
        }
    }
}

/// How far from a window's centre it still transmits anything (m/z): `h + e/2`.
pub(crate) fn reach_mz(m: &Q1FragModel) -> f64 {
    m.half_width_mz + 0.5 * m.edge_width_mz
}

/// The model of a `q1_calibration` block of `cal.json`. `with_tolerances` requires the
/// decision tolerances (`fragment_decision.tolerances`), which extract needs and the
/// calibration's own learning pass does not have yet.
pub fn model_from_calibration(
    block: &serde_json::Value,
    with_tolerances: bool,
) -> Result<Q1FragModel> {
    let status = block["status"].as_str().unwrap_or("missing");
    // "nominal": too few profiles to fit, the nominal window (`q1cal::nominal`).
    if status != "fitted" && status != "nominal" {
        bail!(
            "the Q1 calibration has status \"{status}\" (anchors {}, profiles {}), so there is \
             no calibrated Q1 window to decide with; unset extract.q1_fragments for this run",
            block["anchors"],
            block["profiles"]
        );
    }
    let num = |v: &serde_json::Value, what: &str| -> Result<f64> {
        v.as_f64()
            .filter(|x| x.is_finite())
            .with_context(|| format!("q1_calibration: {what} is not a finite number"))
    };
    let step_mz = num(&block["sweep"]["step_mz"], "sweep.step_mz")?;
    let half_width_mz = num(&block["half_width_mz"], "half_width_mz")?;
    let edge_width_mz = num(&block["edge_width_mz"], "edge_width_mz")?;
    if !(step_mz > 0.0 && half_width_mz > 0.0 && edge_width_mz >= 0.0) {
        bail!(
            "q1_calibration: step {step_mz}, half-width {half_width_mz} and edge \
             {edge_width_mz} m/z are not a window"
        );
    }
    let mut offset_terms = Vec::new();
    if let Some(terms) = block["offset"]["terms"].as_object() {
        // In the fit's order, the precursor term first.
        for var in ["precursor_mz", "fragment_mz", "rt"] {
            let Some(t) = terms.get(var) else { continue };
            let vec = |k: &str| -> Result<Vec<f64>> {
                t[k].as_array()
                    .with_context(|| format!("q1_calibration: offset term {var} has no {k}"))?
                    .iter()
                    .map(|x| num(x, k))
                    .collect()
            };
            let (grid, offset) = (vec("grid")?, vec("offset_mz")?);
            if grid.len() != offset.len() || grid.windows(2).any(|w| w[1] < w[0]) {
                bail!("q1_calibration: offset term {var} has a malformed grid");
            }
            offset_terms.push(Q1OffsetTerm {
                var: var.to_string(),
                grid,
                offset_mz: offset,
            });
        }
        if let Some(other) = terms
            .keys()
            .find(|k| !["precursor_mz", "fragment_mz", "rt"].contains(&k.as_str()))
        {
            bail!("q1_calibration: unknown offset term {other}");
        }
    }
    let tolerances = if with_tolerances {
        let t = &block["fragment_decision"]["tolerances"];
        if t.is_null() {
            bail!(
                "the Q1 calibration has no fragment decision tolerances: \
                 rt_im_train.q1_calibrate learns them only when extract.q1_fragments is on"
            );
        }
        Q1FragTolerances {
            offset_steps: num(&t["offset_steps"], "tolerances.offset_steps")?,
            centre_steps: num(&t["centre_steps"], "tolerances.centre_steps")?,
            corr2d_min: num(&t["corr2d_min"], "tolerances.corr2d_min")?,
        }
    } else {
        Q1FragTolerances::default()
    };
    Ok(Q1FragModel {
        step_mz,
        half_width_mz,
        edge_width_mz,
        offset_terms,
        tolerances,
    })
}

/// The decision model of a run: `q1_calibration` of its `cal.json`, with the tolerances.
pub fn read_model(cal_json: &str) -> Result<Q1FragModel> {
    read_model_opts(cal_json, true)
}

/// The ZT Scan keys of `cfg` in extract's configuration `ext`, for `mumdia run` and `mumdia
/// extract` alike: the calibrated model (with the decision tolerances under
/// `extract.q1_fragments`) and the Q1-deconvolution tolerance from the run's `cal_json` when
/// the decision or the deconvolved evidence reads them, the re-pick (`retrace.q1_repick`), and
/// the feature families whose evidence extract computes (these two by
/// [`ExtractConfig::set_search_keys`](mumdia_core::config::ExtractConfig::set_search_keys)).
pub fn configure_extract(
    cfg: &mumdia_core::config::Config,
    cal_json: Option<&str>,
    ext: &mut mumdia_core::config::ExtractConfig,
) -> Result<()> {
    let decision = cfg.extract.q1_fragments.on();
    let q1_dec = cfg.features.q1_deconvolved.on();
    if decision || q1_dec {
        let cal = cal_json.context(
            "extract.q1_fragments and features.q1_deconvolved need the run's cal.json with its \
             Q1 calibration: pass --q1-cal",
        )?;
        ext.q1_model = Some(read_model_opts(cal, decision)?);
        if q1_dec {
            ext.q1_dec_tol_steps = Some(read_deconvolution_tol(cal)?);
        }
    }
    ext.set_search_keys(cfg);
    Ok(())
}

/// [`read_model`], with the decision tolerances only when `decision` (`extract.q1_fragments`;
/// `features.q1_deconvolved` alone needs the window and its offsets, not them).
pub fn read_model_opts(cal_json: &str, decision: bool) -> Result<Q1FragModel> {
    let cal: serde_json::Value = mumdia_io::json::read_json(cal_json)
        .with_context(|| format!("extract.q1_fragments: reading {cal_json}"))?;
    let block = &cal["q1_calibration"];
    if block.is_null() {
        bail!(
            "extract.q1_fragments / features.q1_deconvolved: {cal_json} has no q1_calibration; \
             it is written by rt_im_train.q1_calibrate"
        );
    }
    model_from_calibration(block, decision)
        .with_context(|| format!("extract.q1_fragments: {cal_json}"))
}

/// The tolerance (steps) of the Q1-deconvolved evidence the Q1 calibration learned
/// (`q1_calibration.deconvolution.tol_steps` of `cal.json`, `features.q1_deconvolved`).
pub fn read_deconvolution_tol(cal_json: &str) -> Result<f64> {
    let cal: serde_json::Value = mumdia_io::json::read_json(cal_json)
        .with_context(|| format!("features.q1_deconvolved: reading {cal_json}"))?;
    let block = &cal["q1_calibration"];
    if !matches!(block["status"].as_str(), Some("fitted" | "nominal")) {
        bail!(
            "features.q1_deconvolved: the Q1 calibration of {cal_json} has status {}, so there \
             is no calibrated window to place the peaks with; unset features.q1_deconvolved for \
             this run",
            block["status"]
        );
    }
    block["deconvolution"]["tol_steps"]
        .as_f64()
        .filter(|t| t.is_finite() && *t > 0.0)
        .with_context(|| {
            format!(
                "features.q1_deconvolved: {cal_json} has no q1_calibration.deconvolution \
                 tolerance: rt_im_train.q1_calibrate learns it only when \
                 features.q1_deconvolved is on"
            )
        })
}

/// The charge of a fragment named like `y7` or `b3^2` (1 without a suffix).
pub(crate) fn frag_charge_of(name: &str) -> i32 {
    name.split_once('^')
        .and_then(|(_, c)| c.parse::<i32>().ok())
        .filter(|&c| c >= 1)
        .unwrap_or(1)
}

/// The steps of a sweep: its distinct window targets at 1e-4 m/z, ascending (a step is the
/// rank of its target, as spectra_ms2 v3 records it on a regular sweep).
pub(crate) fn step_key(target: f64) -> i64 {
    (target * 1e4).round() as i64
}

/// A run's Q1 sweep as a grid: cycle x step -> the stage's scan (spectra_ms2 v3).
pub struct Q1Grid {
    pub n_cycles: usize,
    pub n_steps: usize,
    /// Step targets (m/z), ascending.
    pub target: Vec<f64>,
    /// `cell[c * n_steps + s]`: the scan (index into the stage's slice), `u32::MAX` where the
    /// cycle has no scan of that step.
    cell: Vec<u32>,
    /// Per scan of the stage, its cycle (`u32::MAX` outside the sweep).
    pub scan_cycle: Vec<u32>,
}

impl Q1Grid {
    /// The grid of `scans` from the cycles spectra_ms2 v3 recorded (`q1_cycle` by
    /// `scan_index`). A scan's step is the rank of its target among the sweep's targets, as
    /// `q1cal` reads it, not the recorded `q1_step`: that is the position in the cycle, which
    /// shifts after a spectrum convert dropped (a non-finite scan time), and the missing scan
    /// is then an empty cell. Refused when a scan is not in the record or when one cycle holds
    /// a step twice.
    pub fn build<'a>(
        scans: impl Into<Ms2View<'a>>,
        sweep: &crate::spectra::Q1SweepCols,
    ) -> Result<Q1Grid> {
        let scans = scans.into();
        let n_scans = scans.len();
        let mut keys: Vec<i64> = (0..n_scans)
            .map(|si| step_key(scans.window(si).target_mz))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let target: Vec<f64> = keys.iter().map(|&k| k as f64 / 1e4).collect();
        let n_steps = keys.len();
        let mut rec: Vec<(u32, u32)> = (0..sweep.scan_index.len())
            .map(|i| (sweep.scan_index[i], sweep.cycle[i]))
            .collect();
        rec.sort_unstable();
        let mut scan_cycle = vec![u32::MAX; n_scans];
        let mut scan_step = vec![u32::MAX; n_scans];
        let mut n_cycles = 0usize;
        for si in 0..n_scans {
            let scan_idx = scans.scan_index(si);
            let j = rec.partition_point(|r| r.0 < scan_idx);
            let Some(&(idx, c)) = rec.get(j).filter(|r| r.0 == scan_idx) else {
                bail!(
                    "extract.q1_fragments: scan {} is not in the sweep spectra_ms2 recorded",
                    scan_idx
                );
            };
            debug_assert_eq!(idx, scan_idx);
            // A scan recorded outside the sweep keeps `u32::MAX` and no cell.
            if c == u32::MAX {
                continue;
            }
            let st = keys.partition_point(|&k| k < step_key(scans.window(si).target_mz)) as u32;
            scan_cycle[si] = c;
            scan_step[si] = st;
            n_cycles = n_cycles.max(c as usize + 1);
        }
        // The grid is dense over the recorded cycle ids, which convert numbers from 0 without
        // gaps, so an id cannot reach the count of recorded scans; one that does is not a
        // sweep convert wrote, and its table would not fit in memory.
        if n_cycles > sweep.cycle.len() {
            bail!(
                "extract.q1_fragments: the recorded Q1 cycles run to {} over {} scans, so \
                 q1_cycle is not the contiguous count convert writes: convert the run again",
                n_cycles - 1,
                sweep.cycle.len()
            );
        }
        let mut cell = vec![u32::MAX; n_cycles * n_steps];
        for si in 0..n_scans {
            if scan_cycle[si] == u32::MAX {
                continue;
            }
            let k = scan_cycle[si] as usize * n_steps + scan_step[si] as usize;
            if cell[k] != u32::MAX {
                bail!(
                    "extract.q1_fragments: cycle {} holds step {} twice (scans {} and {})",
                    scan_cycle[si],
                    scan_step[si],
                    scans.scan_index(cell[k] as usize),
                    scans.scan_index(si)
                );
            }
            cell[k] = si as u32;
        }
        Ok(Q1Grid {
            n_cycles,
            n_steps,
            target,
            cell,
            scan_cycle,
        })
    }

    /// The scan of step `s` in cycle `c`.
    pub fn scan(&self, c: u32, s: u32) -> Option<usize> {
        if c as usize >= self.n_cycles || s as usize >= self.n_steps {
            return None;
        }
        let v = self.cell[c as usize * self.n_steps + s as usize];
        (v != u32::MAX).then_some(v as usize)
    }

    /// The steps whose target lies within `reach` of `x`, as `(first, count)`.
    pub fn steps_within(&self, x: f64, reach: f64) -> (u32, usize) {
        let a = self.target.partition_point(|&t| t < x - reach);
        let b = self.target.partition_point(|&t| t <= x + reach);
        (a as u32, b.saturating_sub(a))
    }

    /// The step whose target is nearest `x` (the lower on a tie).
    pub fn nearest_step(&self, x: f64) -> u32 {
        let j = self.target.partition_point(|&t| t < x);
        if j == 0 {
            return 0;
        }
        if j >= self.target.len() {
            return (self.target.len() - 1) as u32;
        }
        if (x - self.target[j - 1]) <= (self.target[j] - x) {
            (j - 1) as u32
        } else {
            j as u32
        }
    }

    /// Payload bytes held by the grid (`target`, `cell`, `scan_cycle`), for extract's memory
    /// budget (`extract::loaded_bytes`).
    pub fn bytes(&self) -> usize {
        use crate::memlog::bytes_of;
        bytes_of(&self.target) + bytes_of(&self.cell) + bytes_of(&self.scan_cycle)
    }
}

/// One library fragment as the decision reads it.
#[derive(Clone, Debug)]
pub struct FragQ1 {
    /// The m/z matched in the spectra (the library m/z times the mass-offset factor).
    pub target_mz: f64,
    /// Predicted intensity (negative values count as 0).
    pub pred: f64,
    /// The isotope weights and their mean index.
    w: [f64; ISOTOPES],
    pub(crate) ibar: f64,
    /// The expected Q1 centre, in target units (m/z of the step targets).
    pub centre: f64,
}

/// One candidate as the decision reads it.
#[derive(Clone, Debug)]
pub struct CandQ1 {
    /// Isotope spacing of the precursor (m/z).
    pub(crate) sp: f64,
    /// The precursor-level expected Q1 centre (target units), where the patch is centred.
    pub centre: f64,
    pub frags: Vec<FragQ1>,
}

#[inline]
fn sp_offsets(sp: f64, ibar: f64) -> [f64; ISOTOPES] {
    let mut out = [0.0f64; ISOTOPES];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = sp * (i as f64 - ibar);
    }
    out
}

#[inline]
fn eval_transmitted_trapezoid(
    w: &[f64; ISOTOPES],
    sp_off: &[f64; ISOTOPES],
    u: f64,
    he: f64,
    e: f64,
) -> f64 {
    let mut sum = 0.0f64;
    for (&wi, &so) in w.iter().zip(sp_off) {
        let tr = ((he - (so - u).abs()) / e).clamp(0.0, 1.0);
        sum += wi * tr;
    }
    sum
}

#[inline]
fn eval_transmitted_boxcar(w: &[f64; ISOTOPES], sp_off: &[f64; ISOTOPES], u: f64, h: f64) -> f64 {
    let mut sum = 0.0f64;
    for (&wi, &so) in w.iter().zip(sp_off) {
        let tr = if (so - u).abs() <= h { 1.0 } else { 0.0 };
        sum += wi * tr;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn fill_cand_generic(
    out: &mut CandQ1,
    m: &Q1FragModel,
    pm: f64,
    z: i32,
    rt: f64,
    nf: usize,
    get: impl Fn(usize) -> (f64, i32, f64),
    factor: impl Fn(f64) -> f64,
) {
    let z = z.max(1);
    let sp = ISOTOPE_SPACING / z as f64;
    let m_neutral = neutral(pm, z);
    let pre = averagine_isotopes_arr(m_neutral);
    let ipre: f64 = pre.iter().enumerate().map(|(i, w)| i as f64 * w).sum();
    let (base_off, off_cache) = OffsetCache::new(m, pm, rt);
    out.sp = sp;
    out.centre = pm + sp * ipre - base_off;
    out.frags.clear();
    out.frags.reserve(nf);
    for i in 0..nf {
        let (fmz, fz, p) = get(i);
        let w = isotope_weights_from_pre(&pre, m_neutral, fmz, fz.max(1));
        let ibar: f64 = w.iter().enumerate().map(|(k, x)| k as f64 * x).sum();
        let centre = pm + sp * ibar - off_cache.at_frag(fmz);
        out.frags.push(FragQ1 {
            target_mz: fmz * factor(fmz),
            pred: p.max(0.0),
            w,
            ibar,
            centre,
        });
    }
}

impl CandQ1 {
    /// A candidate of precursor m/z `pm` and charge `z` with its apex at `rt`, and its
    /// library fragments (`frag_mz`, `frag_z`, `pred`); `factor(mz)` is the mass-offset
    /// factor the spectra are matched with.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m: &Q1FragModel,
        pm: f64,
        z: i32,
        rt: f64,
        frag_mz: &[f64],
        frag_z: &[i32],
        pred: &[f64],
        factor: &dyn Fn(f64) -> f64,
    ) -> CandQ1 {
        let mut cand = CandQ1 {
            sp: 0.0,
            centre: 0.0,
            frags: Vec::with_capacity(frag_mz.len()),
        };
        fill_cand_generic(
            &mut cand,
            m,
            pm,
            z,
            rt,
            frag_mz.len(),
            |i| (frag_mz[i], frag_z[i], pred[i]),
            factor,
        );
        cand
    }

    /// Construct a [`CandQ1`] directly from `f32`/`u8` fragment arrays without intermediate
    /// widening allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn new_from_charges(
        m: &Q1FragModel,
        pm: f64,
        z: i32,
        rt: f64,
        frag_mz: &[f32],
        frag_z: &[u8],
        pred: &[f32],
        factor: impl Fn(f64) -> f64,
    ) -> CandQ1 {
        let mut cand = CandQ1 {
            sp: 0.0,
            centre: 0.0,
            frags: Vec::with_capacity(frag_mz.len()),
        };
        cand.fill_from_charges(m, pm, z, rt, frag_mz, frag_z, pred, factor);
        cand
    }

    /// Refill `self` from `f32`/`u8` fragment arrays, reusing `self.frags` capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_from_charges(
        &mut self,
        m: &Q1FragModel,
        pm: f64,
        z: i32,
        rt: f64,
        frag_mz: &[f32],
        frag_z: &[u8],
        pred: &[f32],
        factor: impl Fn(f64) -> f64,
    ) {
        fill_cand_generic(
            self,
            m,
            pm,
            z,
            rt,
            frag_mz.len(),
            |i| (frag_mz[i] as f64, (frag_z[i] as i32).max(1), pred[i] as f64),
            factor,
        );
    }

    /// The unfragmented precursor as the decision reads it (`features.q1_precursor`): its
    /// first `n_iso` isotopes M0, M+1, ... as fragments of their own, each matched at its own
    /// m/z (`pm + k sp`, times the mass-offset factor) and transmitted at its own Q1 position
    /// (a precursor isotope in an MS2 spectrum is one ion, so its expected profile is one
    /// window centred on it, not the isotope envelope a fragment inherits), with its
    /// Poisson-averagine abundance as the prediction. The candidate-level centre is the
    /// fragments' ([`CandQ1::new`]), so a patch read for it covers the same steps.
    pub fn precursor(
        m: &Q1FragModel,
        pm: f64,
        z: i32,
        rt: f64,
        n_iso: usize,
        factor: &dyn Fn(f64) -> f64,
    ) -> CandQ1 {
        let z = z.max(1);
        let sp = ISOTOPE_SPACING / z as f64;
        let pre = averagine_isotopes_arr(neutral(pm, z));
        let ipre: f64 = pre.iter().enumerate().map(|(i, w)| i as f64 * w).sum();
        let (base_off, off_cache) = OffsetCache::new(m, pm, rt);
        let centre = pm + sp * ipre - base_off;
        let frags = (0..n_iso.min(ISOTOPES))
            .map(|k| {
                let mz = pm + sp * k as f64;
                let mut w = [0.0f64; ISOTOPES];
                w[k] = 1.0;
                FragQ1 {
                    target_mz: mz * factor(mz),
                    pred: pre[k],
                    w,
                    ibar: k as f64,
                    centre: mz - off_cache.at_frag(mz),
                }
            })
            .collect();
        CandQ1 { sp, centre, frags }
    }

    /// The expected profile value of fragment `f` at target `t`, shifted by `mu` steps of
    /// `step` m/z, at width scale `omega`.
    pub(crate) fn expected_at(
        &self,
        m: &Q1FragModel,
        f: usize,
        t: f64,
        mu: f64,
        step: f64,
        omega: f64,
    ) -> f64 {
        let u = t - self.frags[f].centre - mu * step;
        let (h, e) = (omega * m.half_width_mz, omega * m.edge_width_mz);
        self.transmitted(f, u, h, e)
    }

    /// The transmission of fragment `f`, summed over its isotope weights, at `u` m/z from its
    /// centre through a window of half-width `h` and edge `e`.
    fn transmitted(&self, f: usize, u: f64, h: f64, e: f64) -> f64 {
        let fr = &self.frags[f];
        fr.w.iter()
            .enumerate()
            .map(|(i, wi)| wi * transmission(self.sp * (i as f64 - fr.ibar) - u, h, e))
            .sum()
    }

    /// [`CandQ1::expected_at`] at the model's own step: the transmission weight
    /// `quant.q1_fragments` gives fragment `f` in the step of target `t`, at the row's fitted
    /// centre `mu` (steps) and width scale `omega`.
    pub(crate) fn expected(&self, m: &Q1FragModel, f: usize, t: f64, mu: f64, omega: f64) -> f64 {
        self.expected_at(m, f, t, mu, m.step_mz, omega)
    }
}

/// A candidate's RT x step patch: `y[(f * cycles + c) * ns + s]`.
#[derive(Clone, Debug, Default)]
pub struct Patch {
    /// The cycles read, ascending.
    pub cycles: Vec<u32>,
    /// First step, and the targets of the steps read.
    pub s0: u32,
    pub t: Vec<f64>,
    pub nf: usize,
    y: Vec<f32>,
    /// Matched peak index per cell (`NO_PEAK` when unmatched); empty unless recorded.
    peak_idx: Vec<u32>,
}

impl Patch {
    /// An empty patch of `nf` fragments.
    pub fn new(cycles: Vec<u32>, s0: u32, t: Vec<f64>, nf: usize) -> Patch {
        let n = nf * cycles.len() * t.len();
        Patch {
            cycles,
            s0,
            t,
            nf,
            y: vec![0.0; n],
            peak_idx: Vec::new(),
        }
    }

    pub fn ns(&self) -> usize {
        self.t.len()
    }

    #[inline]
    fn idx(&self, f: usize, ci: usize, si: usize) -> usize {
        (f * self.cycles.len() + ci) * self.t.len() + si
    }

    #[inline]
    fn frag_slice(&self, f: usize) -> &[f32] {
        let stride = self.cycles.len() * self.t.len();
        &self.y[f * stride..(f + 1) * stride]
    }

    #[inline]
    pub fn get(&self, f: usize, ci: usize, si: usize) -> f64 {
        self.y[self.idx(f, ci, si)] as f64
    }

    #[inline]
    pub fn set(&mut self, f: usize, ci: usize, si: usize, v: f32) {
        let k = self.idx(f, ci, si);
        self.y[k] = v;
    }

    /// Whether per-cell matched peak indices were recorded for this patch.
    pub fn has_peak_indices(&self) -> bool {
        !self.peak_idx.is_empty()
    }

    /// Borrow this patch as [`super::q1dec::PatchMatches`] when peak indices are recorded.
    pub fn as_patch_matches(&self) -> Option<super::q1dec::PatchMatches<'_>> {
        (!self.peak_idx.is_empty()).then_some(super::q1dec::PatchMatches {
            cycles: &self.cycles,
            s0: self.s0,
            ns: self.t.len(),
            nf: self.nf,
            y: &self.y,
            peak_idx: &self.peak_idx,
        })
    }

    /// Matched peak index for `(f, ci, si)`, or `None` if unrecorded or unmatched.
    pub fn peak_index(&self, f: usize, ci: usize, si: usize) -> Option<usize> {
        if self.peak_idx.is_empty() {
            return None;
        }
        let p = self.peak_idx[self.idx(f, ci, si)];
        (p != NO_PEAK).then_some(p as usize)
    }

    /// Set intensity and matched peak index (`NO_PEAK` for unmatched) for `(f, ci, si)`.
    pub fn set_with_peak(&mut self, f: usize, ci: usize, si: usize, v: f32, peak: u32) {
        let k = self.idx(f, ci, si);
        self.y[k] = v;
        if self.peak_idx.is_empty() {
            self.peak_idx.resize(self.y.len(), NO_PEAK);
        }
        self.peak_idx[k] = peak;
    }

    /// Position of `cycle` in `self.cycles` (ascending), if present.
    pub fn cycle_index(&self, cycle: u32) -> Option<usize> {
        self.cycles.binary_search(&cycle).ok()
    }

    /// Position of `step` in `self.s0 .. self.s0 + self.ns()`, if present.
    pub fn step_index(&self, step: u32) -> Option<usize> {
        let off = step.checked_sub(self.s0)? as usize;
        (off < self.t.len()).then_some(off)
    }

    fn reset_from_slices(
        &mut self,
        cycles: &[u32],
        s0: u32,
        t: &[f64],
        nf: usize,
        record_indices: bool,
    ) {
        self.cycles.clear();
        self.cycles.extend_from_slice(cycles);
        self.s0 = s0;
        self.t.clear();
        self.t.extend_from_slice(t);
        self.nf = nf;
        let n = nf * self.cycles.len() * self.t.len();
        self.y.clear();
        self.y.resize(n, 0.0);
        self.peak_idx.clear();
        if record_indices {
            self.peak_idx.resize(n, NO_PEAK);
        }
    }

    /// The step spacing of the patch (m/z): its targets' span over its steps, or `fallback`
    /// for a patch of one step.
    pub(crate) fn step(&self, fallback: f64) -> f64 {
        let n = self.t.len();
        if n >= 2 && self.t[n - 1] > self.t[0] {
            (self.t[n - 1] - self.t[0]) / (n - 1) as f64
        } else {
            fallback
        }
    }
}

fn new_for_read(cycles: Vec<u32>, s0: u32, t: Vec<f64>, nf: usize, record_indices: bool) -> Patch {
    let n = nf * cycles.len() * t.len();
    Patch {
        cycles,
        s0,
        t,
        nf,
        y: vec![0.0; n],
        peak_idx: if record_indices {
            vec![NO_PEAK; n]
        } else {
            Vec::new()
        },
    }
}

fn fill_patch_cells(
    grid: &Q1Grid,
    scans: Ms2View<'_>,
    cand: &CandQ1,
    tol_ppm: f64,
    record_indices: bool,
    patch: &mut Patch,
) {
    let nc = patch.cycles.len();
    let ns = patch.t.len();
    if patch.nf == 0 || nc == 0 || ns == 0 {
        return;
    }
    let s0 = patch.s0;
    let stride = nc * ns;
    for ci in 0..nc {
        let c = patch.cycles[ci];
        for si in 0..ns {
            let Some(scan) = grid.scan(c, s0 + si as u32) else {
                continue;
            };
            let cell_off = ci * ns + si;
            match scans.peaks(scan) {
                ScanPeaks::AoS(peaks) => {
                    for (f, fr) in cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                        {
                            let k = f * stride + cell_off;
                            patch.y[k] = peaks[j].intensity;
                            if record_indices {
                                patch.peak_idx[k] = j as u32;
                            }
                        }
                    }
                }
                ScanPeaks::SoA { mz, intensity } => {
                    for (f, fr) in cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm) {
                            let k = f * stride + cell_off;
                            patch.y[k] = intensity[j];
                            if record_indices {
                                patch.peak_idx[k] = j as u32;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The patch steps of `cand` on `grid`: within the window's reach plus [`MARGIN_STEPS`] of
/// its expected centre.
pub fn patch_steps(grid: &Q1Grid, m: &Q1FragModel, cand: &CandQ1) -> (u32, usize) {
    grid.steps_within(cand.centre, reach_mz(m) + MARGIN_STEPS * m.step_mz)
}

/// Read `cand`'s patch from the stage's scans over `cycles` and the steps `s0 .. s0 + ns`.
pub fn read_patch<'a>(
    grid: &Q1Grid,
    scans: impl Into<Ms2View<'a>>,
    cand: &CandQ1,
    cycles: Vec<u32>,
    s0: u32,
    ns: usize,
    tol_ppm: f64,
) -> Patch {
    let t = grid.target[s0 as usize..s0 as usize + ns].to_vec();
    let mut p = new_for_read(cycles, s0, t, cand.frags.len(), false);
    fill_patch_cells(grid, scans.into(), cand, tol_ppm, false, &mut p);
    p
}

/// Like [`read_patch`], also recording matched peak indices (`NO_PEAK` when unmatched).
pub fn read_patch_with_indices<'a>(
    grid: &Q1Grid,
    scans: impl Into<Ms2View<'a>>,
    cand: &CandQ1,
    cycles: Vec<u32>,
    s0: u32,
    ns: usize,
    tol_ppm: f64,
) -> Patch {
    let t = grid.target[s0 as usize..s0 as usize + ns].to_vec();
    let mut p = new_for_read(cycles, s0, t, cand.frags.len(), true);
    fill_patch_cells(grid, scans.into(), cand, tol_ppm, true, &mut p);
    p
}

/// Read `cand`'s patch into `patch`, reusing its internal buffers.
#[allow(clippy::too_many_arguments)]
pub fn read_patch_into<'a>(
    grid: &Q1Grid,
    scans: impl Into<Ms2View<'a>>,
    cand: &CandQ1,
    cycles: &[u32],
    s0: u32,
    ns: usize,
    tol_ppm: f64,
    record_indices: bool,
    patch: &mut Patch,
) {
    let t = &grid.target[s0 as usize..s0 as usize + ns];
    patch.reset_from_slices(cycles, s0, t, cand.frags.len(), record_indices);
    fill_patch_cells(grid, scans.into(), cand, tol_ppm, record_indices, patch);
}

/// Read `cand`'s patch and optionally its precursor patch `prec` in a single scan pass.
#[allow(clippy::too_many_arguments)]
pub fn read_patch_with_precursor<'a>(
    grid: &Q1Grid,
    scans: impl Into<Ms2View<'a>>,
    cand: &CandQ1,
    prec: Option<&CandQ1>,
    cycles: Vec<u32>,
    s0: u32,
    ns: usize,
    tol_ppm: f64,
    record_indices: bool,
) -> (Patch, Option<Patch>) {
    let scans = scans.into();
    let t = grid.target[s0 as usize..s0 as usize + ns].to_vec();
    let nc = cycles.len();
    let mut p_prec = prec.map(|pc| {
        new_for_read(
            cycles.clone(),
            s0,
            t.clone(),
            pc.frags.len(),
            record_indices,
        )
    });
    let mut p = new_for_read(cycles, s0, t, cand.frags.len(), record_indices);
    let prec_nf = p_prec.as_ref().map_or(0, |pp| pp.nf);
    if (p.nf == 0 && prec_nf == 0) || nc == 0 || ns == 0 {
        return (p, p_prec);
    }
    let stride = nc * ns;
    for ci in 0..nc {
        let c = p.cycles[ci];
        for si in 0..ns {
            let Some(scan) = grid.scan(c, s0 + si as u32) else {
                continue;
            };
            let cell_off = ci * ns + si;
            match scans.peaks(scan) {
                ScanPeaks::AoS(peaks) => {
                    for (f, fr) in cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                        {
                            let k = f * stride + cell_off;
                            p.y[k] = peaks[j].intensity;
                            if record_indices {
                                p.peak_idx[k] = j as u32;
                            }
                        }
                    }
                    if let (Some(pc), Some(pp)) = (prec, p_prec.as_mut()) {
                        for (f, fr) in pc.frags.iter().enumerate() {
                            if let Some(j) =
                                crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                            {
                                let k = f * stride + cell_off;
                                pp.y[k] = peaks[j].intensity;
                                if record_indices {
                                    pp.peak_idx[k] = j as u32;
                                }
                            }
                        }
                    }
                }
                ScanPeaks::SoA { mz, intensity } => {
                    for (f, fr) in cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm) {
                            let k = f * stride + cell_off;
                            p.y[k] = intensity[j];
                            if record_indices {
                                p.peak_idx[k] = j as u32;
                            }
                        }
                    }
                    if let (Some(pc), Some(pp)) = (prec, p_prec.as_mut()) {
                        for (f, fr) in pc.frags.iter().enumerate() {
                            if let Some(j) = crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm) {
                                let k = f * stride + cell_off;
                                pp.y[k] = intensity[j];
                                if record_indices {
                                    pp.peak_idx[k] = j as u32;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (p, p_prec)
}

/// Per-candidate cycle cache avoiding redundant scan lookups across re-picks.
/// Callers must call [`PatchCache::clear`] when switching to a different candidate.
#[derive(Clone, Debug, Default)]
pub struct PatchCache {
    s0: u32,
    ns: usize,
    nf: usize,
    record_indices: bool,
    cached_cycles: Vec<u32>,
    y_pool: Vec<f32>,
    idx_pool: Vec<u32>,
}

impl PatchCache {
    /// Drop cached cycles while retaining heap capacity.
    pub fn clear(&mut self) {
        self.cached_cycles.clear();
        self.y_pool.clear();
        self.idx_pool.clear();
    }

    /// Replace the cached cycles with the transposed contents of `patch`.
    pub fn seed_from_patch(&mut self, patch: &Patch) {
        self.clear();
        let ns = patch.ns();
        let nf = patch.nf;
        let nc = patch.cycles.len();
        let record_indices = patch.has_peak_indices();
        self.s0 = patch.s0;
        self.ns = ns;
        self.nf = nf;
        self.record_indices = record_indices;
        if nf == 0 || nc == 0 || ns == 0 {
            return;
        }
        let slot_stride = nf * ns;
        let patch_stride = nc * ns;
        self.cached_cycles.reserve(nc);
        self.y_pool.reserve(nc * slot_stride);
        if record_indices {
            self.idx_pool.reserve(nc * slot_stride);
        }
        for (ci, &c) in patch.cycles.iter().enumerate() {
            if self.cached_cycles.contains(&c) {
                continue;
            }
            self.cached_cycles.push(c);
            let base = self.y_pool.len();
            self.y_pool.resize(base + slot_stride, 0.0);
            if record_indices {
                self.idx_pool.resize(base + slot_stride, NO_PEAK);
            }
            for f in 0..nf {
                let src_off = f * patch_stride + ci * ns;
                let dst_off = base + f * ns;
                self.y_pool[dst_off..dst_off + ns].copy_from_slice(&patch.y[src_off..src_off + ns]);
                if record_indices {
                    self.idx_pool[dst_off..dst_off + ns]
                        .copy_from_slice(&patch.peak_idx[src_off..src_off + ns]);
                }
            }
        }
    }

    /// Populate `patch` from cached cycles, reading any uncached cycle once into the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn read_patch_into<'a>(
        &mut self,
        grid: &Q1Grid,
        scans: impl Into<Ms2View<'a>>,
        cand: &CandQ1,
        cycles: &[u32],
        s0: u32,
        ns: usize,
        tol_ppm: f64,
        record_indices: bool,
        patch: &mut Patch,
    ) {
        let scans = scans.into();
        let nf = cand.frags.len();
        if (self.s0, self.ns, self.nf, self.record_indices) != (s0, ns, nf, record_indices) {
            self.clear();
            self.s0 = s0;
            self.ns = ns;
            self.nf = nf;
            self.record_indices = record_indices;
        }
        let t = &grid.target[s0 as usize..s0 as usize + ns];
        patch.reset_from_slices(cycles, s0, t, nf, record_indices);
        let nc = cycles.len();
        if nf == 0 || nc == 0 || ns == 0 {
            return;
        }
        let slot_stride = nf * ns;
        let patch_stride = nc * ns;
        for (ci, &c) in cycles.iter().enumerate() {
            let slot = match self.cached_cycles.iter().position(|&cc| cc == c) {
                Some(s) => s,
                None => {
                    let s = self.cached_cycles.len();
                    self.cached_cycles.push(c);
                    let base = self.y_pool.len();
                    self.y_pool.resize(base + slot_stride, 0.0);
                    if record_indices {
                        self.idx_pool.resize(base + slot_stride, NO_PEAK);
                    }
                    for si in 0..ns {
                        let Some(scan) = grid.scan(c, s0 + si as u32) else {
                            continue;
                        };
                        match scans.peaks(scan) {
                            ScanPeaks::AoS(peaks) => {
                                for (f, fr) in cand.frags.iter().enumerate() {
                                    if let Some(j) =
                                        crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                                    {
                                        let k = base + f * ns + si;
                                        self.y_pool[k] = peaks[j].intensity;
                                        if record_indices {
                                            self.idx_pool[k] = j as u32;
                                        }
                                    }
                                }
                            }
                            ScanPeaks::SoA { mz, intensity } => {
                                for (f, fr) in cand.frags.iter().enumerate() {
                                    if let Some(j) =
                                        crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm)
                                    {
                                        let k = base + f * ns + si;
                                        self.y_pool[k] = intensity[j];
                                        if record_indices {
                                            self.idx_pool[k] = j as u32;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    s
                }
            };
            let pool_base = slot * slot_stride;
            for f in 0..nf {
                let src_off = pool_base + f * ns;
                let dst_off = f * patch_stride + ci * ns;
                patch.y[dst_off..dst_off + ns].copy_from_slice(&self.y_pool[src_off..src_off + ns]);
                if record_indices {
                    patch.peak_idx[dst_off..dst_off + ns]
                        .copy_from_slice(&self.idx_pool[src_off..src_off + ns]);
                }
            }
        }
    }
}

/// One patch request for [`read_patches_scan_major`].
pub struct PatchRequest<'a> {
    pub cand: &'a CandQ1,
    pub prec: Option<&'a CandQ1>,
    pub cycles: Vec<u32>,
    pub s0: u32,
    pub ns: usize,
}

#[derive(Clone, Copy)]
struct ScanPosting {
    scan_idx: u32,
    req_idx: u32,
    ci: u32,
    si: u32,
}

/// Read a batch of patches (and optional precursor patches) sorted by scan index so each
/// scan's peak slice is probed in contiguous runs.
pub fn read_patches_scan_major<'a>(
    grid: &Q1Grid,
    scans: impl Into<Ms2View<'a>>,
    requests: &[PatchRequest<'_>],
    tol_ppm: f64,
    record_indices: bool,
) -> Vec<(Patch, Option<Patch>)> {
    let scans = scans.into();
    let mut out = Vec::with_capacity(requests.len());
    let mut postings = Vec::new();
    for (req_idx, req) in requests.iter().enumerate() {
        let t = grid.target[req.s0 as usize..req.s0 as usize + req.ns].to_vec();
        let nc = req.cycles.len();
        let ns = req.ns;
        let p_prec = req.prec.map(|pc| {
            new_for_read(
                req.cycles.clone(),
                req.s0,
                t.clone(),
                pc.frags.len(),
                record_indices,
            )
        });
        let p = new_for_read(
            req.cycles.clone(),
            req.s0,
            t,
            req.cand.frags.len(),
            record_indices,
        );
        let prec_nf = p_prec.as_ref().map_or(0, |pp| pp.nf);
        if (p.nf > 0 || prec_nf > 0) && nc > 0 && ns > 0 {
            for (ci, &c) in req.cycles.iter().enumerate() {
                for si in 0..ns {
                    if let Some(scan_idx) = grid.scan(c, req.s0 + si as u32) {
                        postings.push(ScanPosting {
                            scan_idx: scan_idx as u32,
                            req_idx: req_idx as u32,
                            ci: ci as u32,
                            si: si as u32,
                        });
                    }
                }
            }
        }
        out.push((p, p_prec));
    }
    postings.sort_unstable_by_key(|p| (p.scan_idx, p.req_idx, p.ci, p.si));
    let mut pos = 0usize;
    while pos < postings.len() {
        let scan_idx = postings[pos].scan_idx;
        match scans.peaks(scan_idx as usize) {
            ScanPeaks::AoS(peaks) => {
                while pos < postings.len() && postings[pos].scan_idx == scan_idx {
                    let post = postings[pos];
                    let req_idx = post.req_idx as usize;
                    let req = &requests[req_idx];
                    let (p, p_prec) = &mut out[req_idx];
                    let nc = p.cycles.len();
                    let ns = req.ns;
                    let stride = nc * ns;
                    let cell_off = post.ci as usize * ns + post.si as usize;
                    for (f, fr) in req.cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                        {
                            let k = f * stride + cell_off;
                            p.y[k] = peaks[j].intensity;
                            if record_indices {
                                p.peak_idx[k] = j as u32;
                            }
                        }
                    }
                    if let (Some(pc), Some(pp)) = (req.prec, p_prec.as_mut()) {
                        for (f, fr) in pc.frags.iter().enumerate() {
                            if let Some(j) =
                                crate::spectra::nearest_peak(peaks, fr.target_mz, tol_ppm)
                            {
                                let k = f * stride + cell_off;
                                pp.y[k] = peaks[j].intensity;
                                if record_indices {
                                    pp.peak_idx[k] = j as u32;
                                }
                            }
                        }
                    }
                    pos += 1;
                }
            }
            ScanPeaks::SoA { mz, intensity } => {
                while pos < postings.len() && postings[pos].scan_idx == scan_idx {
                    let post = postings[pos];
                    let req_idx = post.req_idx as usize;
                    let req = &requests[req_idx];
                    let (p, p_prec) = &mut out[req_idx];
                    let nc = p.cycles.len();
                    let ns = req.ns;
                    let stride = nc * ns;
                    let cell_off = post.ci as usize * ns + post.si as usize;
                    for (f, fr) in req.cand.frags.iter().enumerate() {
                        if let Some(j) = crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm) {
                            let k = f * stride + cell_off;
                            p.y[k] = intensity[j];
                            if record_indices {
                                p.peak_idx[k] = j as u32;
                            }
                        }
                    }
                    if let (Some(pc), Some(pp)) = (req.prec, p_prec.as_mut()) {
                        for (f, fr) in pc.frags.iter().enumerate() {
                            if let Some(j) = crate::spectra::nearest_mz(mz, fr.target_mz, tol_ppm) {
                                let k = f * stride + cell_off;
                                pp.y[k] = intensity[j];
                                if record_indices {
                                    pp.peak_idx[k] = j as u32;
                                }
                            }
                        }
                    }
                    pos += 1;
                }
            }
        }
    }
    out
}

/// The decision of one candidate ([`decide`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decision {
    /// Per library fragment: [`ABSENT`], [`BELONGS`] or [`INTERFERED`].
    pub class: Vec<u8>,
    /// Its own Q1 centre against its expected one (steps); NaN without a Q1 profile.
    pub offset: Vec<f64>,
    /// `1 - R^2` of its profile under the shared fit; NaN without a Q1 profile.
    pub resid: Vec<f64>,
    /// Its 2D correlation; NaN for an absent fragment.
    pub corr2d: Vec<f64>,
    /// Its observed intensity over the patch.
    pub tot: Vec<f64>,
    /// Whether it has a Q1 profile at the 2D apex.
    pub has_q: Vec<bool>,
    /// Whether it was in the final round's fitted set.
    pub in_set: Vec<bool>,
    /// The shared centre (steps, against the expected one) and width scale; 0 and 1 without
    /// a fit.
    pub centre: f64,
    pub width: f64,
    pub has_fit: bool,
    /// The 2D apex: an index into the patch's cycles.
    pub apex_ci: usize,
    /// The patch's step spacing (m/z).
    pub step: f64,
}

/// The per-candidate summary of a [`Decision`]: the `q1f_*` columns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Summary {
    pub n_present: f64,
    pub n_belong: f64,
    pub n_interfered: f64,
    /// Predicted-intensity share of the fragments that belong.
    pub belong_share: f64,
    /// Observed-intensity share of the interfered fragments among the present ones.
    pub interfered_share: f64,
    /// Median and median absolute deviation of the fragments' own Q1 centres (steps).
    pub offset_median: f64,
    pub offset_mad: f64,
    /// Mean 2D correlation of the fragments that belong.
    pub corr2d: f64,
    /// Mean `1 - R^2` of the fitted set under the shared fit; 1 without a fit.
    pub fit_resid: f64,
    pub centre: f64,
    pub width: f64,
}

/// The median of `v` ([`crate::stats::median`], of a copy); 0 when empty.
fn median(v: &[f64]) -> f64 {
    crate::stats::median_or(&mut v.to_vec(), 0.0)
}

impl Decision {
    /// The summary, with each fragment's predicted intensity `pred`.
    pub fn summary(&self, cand: &CandQ1) -> Summary {
        let n = self.class.len();
        let mut n_absent = 0usize;
        let mut n_belong = 0usize;
        let mut n_interfered = 0usize;
        // Initialize accumulators to `-0.0` to match `Iterator::sum::<f64>()` identity.
        let mut pb = -0.0f64;
        let mut otot = -0.0f64;
        let mut oi = -0.0f64;
        let mut corr_sum = -0.0f64;
        let mut corr_n = 0usize;
        let mut res_sum = -0.0f64;
        let mut res_n = 0usize;
        let mut offs_stack = [0.0f64; 64];
        let mut offs_heap = Vec::new();
        let mut offs_n = 0usize;
        if n > 64 {
            offs_heap.reserve(n);
        }
        for f in 0..n {
            let c = self.class[f];
            if c == ABSENT {
                n_absent += 1;
            } else {
                otot += self.tot[f];
                if c == BELONGS {
                    n_belong += 1;
                    pb += cand.frags[f].pred;
                    corr_sum += self.corr2d[f];
                    corr_n += 1;
                } else if c == INTERFERED {
                    n_interfered += 1;
                    oi += self.tot[f];
                }
            }
            if self.has_q[f] {
                let off = self.offset[f];
                if n <= 64 {
                    offs_stack[offs_n] = off;
                } else {
                    offs_heap.push(off);
                }
                offs_n += 1;
            }
            if self.in_set[f] && self.has_q[f] {
                res_sum += self.resid[f];
                res_n += 1;
            }
        }
        let ptot: f64 = cand.frags.iter().map(|f| f.pred).sum();
        let offs = if n <= 64 {
            &mut offs_stack[..offs_n]
        } else {
            offs_heap.as_mut_slice()
        };
        let offset_median = crate::stats::median_or(offs, 0.0);
        for x in offs.iter_mut() {
            *x = (*x - offset_median).abs();
        }
        let offset_mad = crate::stats::median_or(offs, 0.0);
        Summary {
            n_present: n as f64 - n_absent as f64,
            n_belong: n_belong as f64,
            n_interfered: n_interfered as f64,
            belong_share: if ptot > 0.0 { pb / ptot } else { 0.0 },
            interfered_share: if otot > 0.0 { oi / otot } else { 0.0 },
            offset_median,
            offset_mad,
            corr2d: if corr_n == 0 {
                0.0
            } else {
                corr_sum / corr_n as f64
            },
            fit_resid: if res_n == 0 {
                1.0
            } else {
                res_sum / res_n as f64
            },
            centre: self.centre,
            width: self.width,
        }
    }

    fn set_empty(&mut self, n: usize) {
        self.class.clear();
        self.class.resize(n, ABSENT);
        self.offset.clear();
        self.offset.resize(n, f64::NAN);
        self.resid.clear();
        self.resid.resize(n, f64::NAN);
        self.corr2d.clear();
        self.corr2d.resize(n, f64::NAN);
        self.tot.clear();
        self.tot.resize(n, 0.0);
        self.has_q.clear();
        self.has_q.resize(n, false);
        self.in_set.clear();
        self.in_set.resize(n, false);
        self.centre = 0.0;
        self.width = 1.0;
        self.has_fit = false;
        self.apex_ci = 0;
        self.step = 0.0;
    }

    /// A decision for `n` fragments without any signal read: every fragment absent.
    pub fn empty(n: usize) -> Decision {
        Decision {
            class: vec![ABSENT; n],
            offset: vec![f64::NAN; n],
            resid: vec![f64::NAN; n],
            corr2d: vec![f64::NAN; n],
            tot: vec![0.0; n],
            has_q: vec![false; n],
            in_set: vec![false; n],
            centre: 0.0,
            width: 1.0,
            has_fit: false,
            apex_ci: 0,
            step: 0.0,
        }
    }
}

/// The parabola through the grid values around the minimum at `k`, as a refined grid
/// position (in grid units, within half a point of `k`); `k` itself at the grid's ends or
/// on a flat stretch.
pub(crate) fn refine(v: &[f64], k: usize) -> f64 {
    if k == 0 || k + 1 >= v.len() {
        return k as f64;
    }
    let (a, b, c) = (v[k - 1], v[k], v[k + 1]);
    let den = a - 2.0 * b + c;
    if den.is_nan() || den <= 0.0 || !den.is_finite() {
        return k as f64;
    }
    k as f64 + (0.5 * (a - c) / den).clamp(-0.5, 0.5)
}

/// The grid value `k` of the centre grid, in steps.
#[inline]
pub(crate) fn mu_of(k: f64) -> f64 {
    -MU_MAX + k * MU_STEP
}

/// Per fragment of `cand` on its patch `p`: its observed total over the patch, and whether
/// it is present: at least [`MIN_CELLS`] coherent cells inside the calibrated window's reach
/// of its expected centre, cells with signal whose neighbouring step in the same cycle has
/// signal too. The quadrupole transmits a precursor through several consecutive steps, and a
/// random match stands alone (a 20 ppm window finds a peak by chance in roughly 2% of the
/// cells of ZT Scan spectra, so most fragments have a few).
pub(crate) fn presence(p: &Patch, cand: &CandQ1, m: &Q1FragModel) -> (Vec<f64>, Vec<bool>) {
    let (nf, nc, ns) = (p.nf, p.cycles.len(), p.ns());
    let reach = reach_mz(m);
    let mut tot = vec![0.0f64; nf];
    let mut coherent = vec![0usize; nf];
    for f in 0..nf {
        let centre = cand.frags[f].centre;
        for ci in 0..nc {
            for si in 0..ns {
                let v = p.get(f, ci, si);
                if v <= 0.0 {
                    continue;
                }
                tot[f] += v;
                let near = (si > 0 && p.get(f, ci, si - 1) > 0.0)
                    || (si + 1 < ns && p.get(f, ci, si + 1) > 0.0);
                if near && (p.t[si] - centre).abs() <= reach {
                    coherent[f] += 1;
                }
            }
        }
    }
    let present = coherent.iter().map(|&c| c >= MIN_CELLS).collect();
    (tot, present)
}

/// Reusable-buffer version of [`profiles`]: fills `out` with `p.nf * p.ns()` summed values.
pub(crate) fn profiles_into(p: &Patch, apex_ci: usize, out: &mut Vec<f64>) {
    let (nc, ns) = (p.cycles.len(), p.ns());
    out.clear();
    out.resize(p.nf * ns, 0.0);
    if nc == 0 || ns == 0 {
        return;
    }
    let apex_ci = apex_ci.min(nc - 1);
    let lo = apex_ci.saturating_sub(PROFILE_CYCLES);
    let hi = (apex_ci + PROFILE_CYCLES).min(nc - 1);
    for f in 0..p.nf {
        let row = &mut out[f * ns..(f + 1) * ns];
        for (si, dst) in row.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for ci in lo..=hi {
                s += p.get(f, ci, si);
            }
            *dst = s;
        }
    }
}

/// Each fragment's Q1 profile on `p` at the patch cycle `apex_ci`, flattened row-major
/// (`p.nf * p.ns()`, fragment `f` at `f * ns .. (f + 1) * ns`): its cells summed over the
/// [`PROFILE_CYCLES`] cycles either side, every step apart (what [`decide`] fits).
pub(crate) fn profiles(p: &Patch, apex_ci: usize) -> Vec<f64> {
    let mut out = Vec::new();
    profiles_into(p, apex_ci, &mut out);
    out
}

/// Reusable per-candidate transmission tables and precomputed `(se, see)` sums.
/// Callers must call [`CandTables::clear`] when switching to a different candidate or model.
#[derive(Clone, Debug)]
pub(crate) struct CandTables {
    s0: u32,
    nf: usize,
    ns: usize,
    step_bits: u64,
    uniform: bool,
    t: Vec<f64>,
    nj: usize,
    delta: Vec<f64>,
    mu_step: [f64; MU_N],
    ready: Vec<bool>,
    tab: Vec<f64>,
    se: Vec<f64>,
    see: Vec<f64>,
    valid: bool,
}

impl Default for CandTables {
    fn default() -> Self {
        Self {
            s0: 0,
            nf: 0,
            ns: 0,
            step_bits: 0,
            uniform: false,
            t: Vec::new(),
            nj: 0,
            delta: Vec::new(),
            mu_step: [0.0; MU_N],
            ready: Vec::new(),
            tab: Vec::new(),
            se: Vec::new(),
            see: Vec::new(),
            valid: false,
        }
    }
}

impl CandTables {
    /// Invalidate cached entries while retaining heap capacity.
    pub(crate) fn clear(&mut self) {
        self.valid = false;
    }

    fn prepare(&mut self, p: &Patch, step: f64, uniform: bool) {
        let nf = p.nf;
        let ns = p.ns();
        let step_bits = step.to_bits();
        let same_t = self.t.len() == ns
            && self
                .t
                .iter()
                .zip(&p.t)
                .all(|(&a, &b)| a.to_bits() == b.to_bits());
        if self.valid
            && self.s0 == p.s0
            && self.nf == nf
            && self.ns == ns
            && self.step_bits == step_bits
            && self.uniform == uniform
            && same_t
        {
            return;
        }
        self.s0 = p.s0;
        self.nf = nf;
        self.ns = ns;
        self.step_bits = step_bits;
        self.uniform = uniform;
        self.t.clear();
        self.t.extend_from_slice(&p.t);
        let nw = WIDTHS.len();
        let nj = if uniform {
            MU_Q * (ns - 1) + 2 * MU_K + 1
        } else {
            ns * MU_N
        };
        self.nj = nj;
        if uniform {
            self.delta.resize(nj, 0.0);
            for (j, dst) in self.delta.iter_mut().enumerate() {
                *dst = step * (j as f64 - MU_K as f64) / MU_Q as f64;
            }
        } else {
            self.delta.clear();
            for (k, dst) in self.mu_step.iter_mut().enumerate() {
                *dst = mu_of(k as f64) * step;
            }
        }
        self.ready.clear();
        self.ready.resize(nf * nw, false);
        self.tab.resize(nf * nw * nj, 0.0);
        self.se.resize(nf * nw * MU_N, 0.0);
        self.see.resize(nf * nw * MU_N, 0.0);
        self.valid = true;
    }

    fn ensure(&mut self, cand: &CandQ1, m: &Q1FragModel, f: usize, wi: usize) {
        let nw = WIDTHS.len();
        let slot = f * nw + wi;
        if self.ready[slot] {
            return;
        }
        let nj = self.nj;
        let ns = self.ns;
        let omega = WIDTHS[wi];
        let h = omega * m.half_width_mz;
        let e = omega * m.edge_width_mz;
        let he = h + 0.5 * e;
        let is_boxcar = e <= 0.0;
        let fr = &cand.frags[f];
        let sp_off = sp_offsets(cand.sp, fr.ibar);
        let tab_slice = &mut self.tab[slot * nj..(slot + 1) * nj];
        let se_slice = &mut self.se[slot * MU_N..(slot + 1) * MU_N];
        let see_slice = &mut self.see[slot * MU_N..(slot + 1) * MU_N];
        se_slice.fill(0.0);
        see_slice.fill(0.0);
        if self.uniform {
            let base = self.t[0] - fr.centre;
            // Reversed layout: tab_rev[r] = tab[nj - 1 - r], so for fixed si and k in 0..MU_N,
            // j = MU_Q * si + 2 * MU_K - k sits contiguously at r = MU_Q * (ns - 1 - si) + k.
            let delta = &self.delta;
            if is_boxcar {
                for (r, dst) in tab_slice.iter_mut().enumerate() {
                    let j = nj - 1 - r;
                    *dst = eval_transmitted_boxcar(&fr.w, &sp_off, base + delta[j], h);
                }
            } else {
                for (r, dst) in tab_slice.iter_mut().enumerate() {
                    let j = nj - 1 - r;
                    *dst = eval_transmitted_trapezoid(&fr.w, &sp_off, base + delta[j], he, e);
                }
            }
            for si in 0..ns {
                let off = MU_Q * (ns - 1 - si);
                let e_row = &tab_slice[off..off + MU_N];
                for ((se_k, see_k), &ev) in se_slice.iter_mut().zip(see_slice.iter_mut()).zip(e_row)
                {
                    *se_k += ev;
                    *see_k += ev * ev;
                }
            }
        } else {
            let mu_step = &self.mu_step;
            let fc = fr.centre;
            for (si, &ts) in self.t.iter().enumerate() {
                let dt = ts - fc;
                let e_row = &mut tab_slice[si * MU_N..(si + 1) * MU_N];
                if is_boxcar {
                    for ((dst, &ms), (se_k, see_k)) in e_row
                        .iter_mut()
                        .zip(mu_step)
                        .zip(se_slice.iter_mut().zip(see_slice.iter_mut()))
                    {
                        let ev = eval_transmitted_boxcar(&fr.w, &sp_off, dt - ms, h);
                        *dst = ev;
                        *se_k += ev;
                        *see_k += ev * ev;
                    }
                } else {
                    for ((dst, &ms), (se_k, see_k)) in e_row
                        .iter_mut()
                        .zip(mu_step)
                        .zip(se_slice.iter_mut().zip(see_slice.iter_mut()))
                    {
                        let ev = eval_transmitted_trapezoid(&fr.w, &sp_off, dt - ms, he, e);
                        *dst = ev;
                        *se_k += ev;
                        *see_k += ev * ev;
                    }
                }
            }
        }
        self.ready[slot] = true;
    }
}

/// Reusable workspace for [`decide_into`] and [`decide_with_scratch`].
#[derive(Clone, Debug)]
pub(crate) struct DecideScratch {
    tot: Vec<f64>,
    coherent: Vec<usize>,
    present: Vec<bool>,
    elution: Vec<f64>,
    g: Vec<f64>,
    q: Vec<f64>,
    has_q: Vec<bool>,
    yn: Vec<f64>,
    sy: Vec<f64>,
    syy: Vec<f64>,
    sst: Vec<f64>,
    sse: Vec<f64>,
    totals: [[f64; MU_N]; WIDTHS.len()],
    e_buf: Vec<f64>,
    other_buf: Vec<f64>,
    mu_f: Vec<f64>,
    resid: Vec<f64>,
    corr2d: Vec<f64>,
    c1: Vec<u8>,
    set2: Vec<bool>,
}

impl Default for DecideScratch {
    fn default() -> Self {
        Self {
            tot: Vec::new(),
            coherent: Vec::new(),
            present: Vec::new(),
            elution: Vec::new(),
            g: Vec::new(),
            q: Vec::new(),
            has_q: Vec::new(),
            yn: Vec::new(),
            sy: Vec::new(),
            syy: Vec::new(),
            sst: Vec::new(),
            sse: Vec::new(),
            totals: [[0.0; MU_N]; WIDTHS.len()],
            e_buf: Vec::new(),
            other_buf: Vec::new(),
            mu_f: Vec::new(),
            resid: Vec::new(),
            corr2d: Vec::new(),
            c1: Vec::new(),
            set2: Vec::new(),
        }
    }
}

impl DecideScratch {
    fn prepare(&mut self, nf: usize, nc: usize, ns: usize) {
        let nw = WIDTHS.len();
        self.tot.resize(nf, 0.0);
        self.coherent.resize(nf, 0);
        self.present.resize(nf, false);
        self.elution.resize(nf * nc, 0.0);
        self.g.resize(nc, 0.0);
        self.q.resize(nf * ns, 0.0);
        self.has_q.resize(nf, false);
        self.yn.resize(nf * ns, 0.0);
        self.sy.resize(nf, 0.0);
        self.syy.resize(nf, 0.0);
        self.sst.resize(nf, 0.0);
        self.sse.resize(nf * nw * MU_N, 0.0);
        self.e_buf.resize(ns, 0.0);
        self.other_buf.resize(nc, 0.0);
        self.mu_f.resize(nf, f64::NAN);
        self.resid.resize(nf, f64::NAN);
        self.corr2d.resize(nf, f64::NAN);
        self.c1.resize(nf, ABSENT);
        self.set2.resize(nf, false);
    }
}

fn compute_sse_row(
    tables: &CandTables,
    f: usize,
    wi: usize,
    yn: &[f64],
    sy: f64,
    syy: f64,
    out: &mut [f64],
) {
    let nw = WIDTHS.len();
    let slot = f * nw + wi;
    let ns = yn.len();
    let n = ns as f64;
    let mut sey = [0.0f64; MU_N];
    let tab_base = slot * tables.nj;
    let tab = &tables.tab[tab_base..tab_base + tables.nj];
    if tables.uniform {
        for (si, &y) in yn.iter().enumerate() {
            let off = MU_Q * (ns - 1 - si);
            let e_row = &tab[off..off + MU_N];
            for (sey_k, &ev) in sey.iter_mut().zip(e_row) {
                *sey_k += ev * y;
            }
        }
    } else {
        for (si, &y) in yn.iter().enumerate() {
            let off = si * MU_N;
            let e_row = &tab[off..off + MU_N];
            for (sey_k, &ev) in sey.iter_mut().zip(e_row) {
                *sey_k += ev * y;
            }
        }
    }
    let se_slice = &tables.se[slot * MU_N..(slot + 1) * MU_N];
    let see_slice = &tables.see[slot * MU_N..(slot + 1) * MU_N];
    for (dst, ((&see, &se), &sey_k)) in out.iter_mut().zip(see_slice.iter().zip(se_slice).zip(&sey))
    {
        *dst = sse_of(n, see, se, sey_k, sy, syy);
    }
}

fn compute_consensus_apex(
    set: &[bool],
    nf: usize,
    nc: usize,
    start_ci: usize,
    elution: &[f64],
    g: &mut [f64],
) -> usize {
    g.fill(0.0);
    for (f, &in_set) in set.iter().enumerate().take(nf) {
        if in_set {
            let el_row = &elution[f * nc..(f + 1) * nc];
            for (gd, &ev) in g.iter_mut().zip(el_row) {
                *gd += ev;
            }
        }
    }
    let mut apex_ci = start_ci.min(nc - 1);
    let mut best = 0.0f64;
    for (ci, &v) in g.iter().enumerate() {
        if v > best {
            best = v;
            apex_ci = ci;
        }
    }
    apex_ci
}

fn compute_profiles_and_norms(p: &Patch, apex_ci: usize, scratch: &mut DecideScratch) {
    let nf = p.nf;
    let nc = p.cycles.len();
    let ns = p.ns();
    let lo = apex_ci.saturating_sub(PROFILE_CYCLES);
    let hi = (apex_ci + PROFILE_CYCLES).min(nc - 1);
    for f in 0..nf {
        let q_row = &mut scratch.q[f * ns..(f + 1) * ns];
        let fslice = p.frag_slice(f);
        let mut n_pos = 0usize;
        let mut qt = 0.0f64;
        for (si, q_dst) in q_row.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for ci in lo..=hi {
                s += fslice[ci * ns + si] as f64;
            }
            *q_dst = s;
            if s > 0.0 {
                n_pos += 1;
            }
            qt += s;
        }
        let hq = scratch.present[f] && n_pos >= 2;
        scratch.has_q[f] = hq;
        if !hq {
            scratch.sst[f] = 0.0;
            continue;
        }
        let yn_row = &mut scratch.yn[f * ns..(f + 1) * ns];
        let mut sy = 0.0f64;
        let mut syy = 0.0f64;
        for (yn_dst, &qv) in yn_row.iter_mut().zip(q_row.iter()) {
            let v = qv / qt;
            *yn_dst = v;
            sy += v;
            syy += v * v;
        }
        scratch.sy[f] = sy;
        scratch.syy[f] = syy;
        scratch.sst[f] = sst_of(yn_row);
    }
}

fn fit_widths(
    nf: usize,
    set: &[bool],
    has_q: &[bool],
    sse: &[f64],
    widths: &[usize],
    reuse_one: bool,
    totals: &mut [[f64; MU_N]; WIDTHS.len()],
) -> (usize, f64, bool) {
    let nw = WIDTHS.len();
    let mut fit: Option<(usize, usize, f64)> = None;
    for &wi in widths {
        if reuse_one && wi == ONE_WIDTH_IDX {
            for (k, &v) in totals[wi].iter().enumerate() {
                if fit.is_none_or(|(_, _, b)| v < b) {
                    fit = Some((wi, k, v));
                }
            }
            continue;
        }
        let tsum = &mut totals[wi];
        tsum.fill(0.0);
        let mut any = false;
        for f in 0..nf {
            if set[f] && has_q[f] {
                any = true;
                let row = &sse[(f * nw + wi) * MU_N..(f * nw + wi + 1) * MU_N];
                for (t, &s) in tsum.iter_mut().zip(row) {
                    *t += s;
                }
            }
        }
        if !any {
            continue;
        }
        for (k, &v) in tsum.iter().enumerate() {
            if fit.is_none_or(|(_, _, b)| v < b) {
                fit = Some((wi, k, v));
            }
        }
    }
    match fit {
        Some((wi, k, _)) => (wi, mu_of(refine(&totals[wi], k)), true),
        None => (ONE_WIDTH_IDX, 0.0, false),
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_resid_and_corr2d(
    p: &Patch,
    cand: &CandQ1,
    m: &Q1FragModel,
    use_set2: bool,
    step: f64,
    centre: f64,
    wi: usize,
    scratch: &mut DecideScratch,
) {
    let nf = p.nf;
    let nc = p.cycles.len();
    let ns = p.ns();
    let nw = WIDTHS.len();
    let n_cells = nc * ns;
    let n_cells_f = n_cells as f64;
    let ns_f = ns as f64;
    let omega = WIDTHS[wi];
    let h = omega * m.half_width_mz;
    let e_w = omega * m.edge_width_mz;
    let he = h + 0.5 * e_w;
    let is_boxcar = e_w <= 0.0;
    let mu_step = centre * step;
    scratch.mu_f.fill(f64::NAN);
    scratch.resid.fill(f64::NAN);
    scratch.corr2d.fill(f64::NAN);
    for f in 0..nf {
        if !scratch.present[f] {
            continue;
        }
        let fr = &cand.frags[f];
        let sp_off = sp_offsets(cand.sp, fr.ibar);
        let fc = fr.centre;
        if is_boxcar {
            for (dst, &ts) in scratch.e_buf[..ns].iter_mut().zip(&p.t) {
                *dst = eval_transmitted_boxcar(&fr.w, &sp_off, (ts - fc) - mu_step, h);
            }
        } else {
            for (dst, &ts) in scratch.e_buf[..ns].iter_mut().zip(&p.t) {
                *dst = eval_transmitted_trapezoid(&fr.w, &sp_off, (ts - fc) - mu_step, he, e_w);
            }
        }
        let e_buf = &scratch.e_buf[..ns];
        if scratch.has_q[f] {
            let sse_row = &scratch.sse[(f * nw + wi) * MU_N..(f * nw + wi + 1) * MU_N];
            let mut kb = 0usize;
            for k in 1..MU_N {
                if sse_row[k] < sse_row[kb] {
                    kb = k;
                }
            }
            scratch.mu_f[f] = mu_of(refine(sse_row, kb));
            let (mut see, mut se, mut sey) = (0.0f64, 0.0f64, 0.0f64);
            let yn_row = &scratch.yn[f * ns..(f + 1) * ns];
            for (&ynk, &ek) in yn_row.iter().zip(e_buf) {
                see += ek * ek;
                se += ek;
                sey += ek * ynk;
            }
            let fit_sse = sse_of(ns_f, see, se, sey, scratch.sy[f], scratch.syy[f]);
            scratch.resid[f] = resid_ratio(fit_sse, scratch.sst[f]);
        }
        let in_set = if use_set2 {
            scratch.set2[f]
        } else {
            scratch.present[f]
        };
        let el_row = &scratch.elution[f * nc..(f + 1) * nc];
        let mut any_pos = false;
        for (ci, dst) in scratch.other_buf[..nc].iter_mut().enumerate() {
            let own = if in_set { el_row[ci] } else { 0.0 };
            let v = (scratch.g[ci] - own).max(0.0);
            *dst = v;
            if v > 0.0 {
                any_pos = true;
            }
        }
        if !any_pos {
            for (ci, dst) in scratch.other_buf[..nc].iter_mut().enumerate() {
                let mut s = 0.0f64;
                for o in 0..nf {
                    if o != f && scratch.present[o] {
                        s += scratch.elution[o * nc + ci];
                    }
                }
                *dst = s;
            }
        }
        if n_cells < 2 {
            scratch.corr2d[f] = 0.0;
            continue;
        }
        let fslice = p.frag_slice(f);
        let other = &scratch.other_buf[..nc];
        // Two-pass scalar Pearson in exact (ci, si) order matching stats::pearson.
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        for (ci, &o) in other.iter().enumerate() {
            let row = &fslice[ci * ns..(ci + 1) * ns];
            for (&obs32, &ev) in row.iter().zip(e_buf) {
                sum_a += obs32 as f64;
                sum_b += o * ev;
            }
        }
        let ma = sum_a / n_cells_f;
        let mb = sum_b / n_cells_f;
        let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
        for (ci, &o) in other.iter().enumerate() {
            let row = &fslice[ci * ns..(ci + 1) * ns];
            for (&obs32, &ev) in row.iter().zip(e_buf) {
                let da = obs32 as f64 - ma;
                let db = o * ev - mb;
                cov += da * db;
                va += da * da;
                vb += db * db;
            }
        }
        scratch.corr2d[f] = if va <= 0.0 || vb <= 0.0 {
            0.0
        } else {
            cov / (va.sqrt() * vb.sqrt())
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_into(
    nf: usize,
    present: &[bool],
    has_q: &[bool],
    mu_f: &[f64],
    corr2d: &[f64],
    centre: f64,
    tol: &Q1FragTolerances,
    out: &mut [u8],
) {
    let refc = centre.clamp(-tol.centre_steps, tol.centre_steps);
    for f in 0..nf {
        out[f] = if !present[f] {
            ABSENT
        } else if has_q[f]
            && (mu_f[f] - refc).abs() <= tol.offset_steps
            && corr2d[f] >= tol.corr2d_min
        {
            BELONGS
        } else {
            INTERFERED
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn write_decision(
    out: &mut Decision,
    class: &[u8],
    in_set: &[bool],
    scratch: &DecideScratch,
    centre: f64,
    width: f64,
    has_fit: bool,
    apex_ci: usize,
    step: f64,
) {
    out.class.clear();
    out.class.extend_from_slice(class);
    out.offset.clear();
    out.offset.extend_from_slice(&scratch.mu_f);
    out.resid.clear();
    out.resid.extend_from_slice(&scratch.resid);
    out.corr2d.clear();
    out.corr2d.extend_from_slice(&scratch.corr2d);
    out.tot.clear();
    out.tot.extend_from_slice(&scratch.tot);
    out.has_q.clear();
    out.has_q.extend_from_slice(&scratch.has_q);
    out.in_set.clear();
    out.in_set.extend_from_slice(in_set);
    out.centre = centre;
    out.width = width;
    out.has_fit = has_fit;
    out.apex_ci = apex_ci;
    out.step = step;
}

/// Zero-allocation steady-state [`decide`] writing into `out` and reusing `scratch` and `tables`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_into(
    p: &Patch,
    cand: &CandQ1,
    m: &Q1FragModel,
    tol: Option<&Q1FragTolerances>,
    start_ci: usize,
    scratch: &mut DecideScratch,
    tables: &mut CandTables,
    out: &mut Decision,
) {
    let nf = p.nf;
    let nc = p.cycles.len();
    let ns = p.ns();
    if nf == 0 || nc == 0 || ns == 0 {
        out.set_empty(nf);
        return;
    }
    let nw = WIDTHS.len();
    let step = p.step(m.step_mz);
    let uniform =
        p.t.iter()
            .enumerate()
            .all(|(si, &t)| (t - (p.t[0] + step * si as f64)).abs() <= UNIFORM_STEP_TOL * step);
    scratch.prepare(nf, nc, ns);
    tables.prepare(p, step, uniform);

    // Fused presence + elution pass.
    let reach = reach_mz(m);
    for f in 0..nf {
        let centre = cand.frags[f].centre;
        let fslice = p.frag_slice(f);
        let mut tot_f = 0.0f64;
        let mut coh_f = 0usize;
        let el_row = &mut scratch.elution[f * nc..(f + 1) * nc];
        for (ci, el_dst) in el_row.iter_mut().enumerate() {
            let row = &fslice[ci * ns..(ci + 1) * ns];
            let mut cyc_sum = 0.0f64;
            for (si, &val32) in row.iter().enumerate() {
                let v = val32 as f64;
                cyc_sum += v;
                if v <= 0.0 {
                    continue;
                }
                tot_f += v;
                let near = (si > 0 && row[si - 1] as f64 > 0.0)
                    || (si + 1 < ns && row[si + 1] as f64 > 0.0);
                if near && (p.t[si] - centre).abs() <= reach {
                    coh_f += 1;
                }
            }
            *el_dst = cyc_sum;
        }
        scratch.tot[f] = tot_f;
        scratch.coherent[f] = coh_f;
        scratch.present[f] = coh_f >= MIN_CELLS;
        if tot_f > 0.0 {
            for el_dst in el_row.iter_mut() {
                *el_dst /= tot_f;
            }
        } else {
            el_row.fill(0.0);
        }
    }

    // Round 1 over `present` at width 1.0.
    let r1_apex_ci = compute_consensus_apex(
        &scratch.present,
        nf,
        nc,
        start_ci,
        &scratch.elution,
        &mut scratch.g,
    );
    compute_profiles_and_norms(p, r1_apex_ci, scratch);
    for f in 0..nf {
        if !scratch.has_q[f] {
            continue;
        }
        tables.ensure(cand, m, f, ONE_WIDTH_IDX);
        let out_off = (f * nw + ONE_WIDTH_IDX) * MU_N;
        compute_sse_row(
            tables,
            f,
            ONE_WIDTH_IDX,
            &scratch.yn[f * ns..(f + 1) * ns],
            scratch.sy[f],
            scratch.syy[f],
            &mut scratch.sse[out_off..out_off + MU_N],
        );
    }
    let (r1_wi, r1_centre, r1_has_fit) = fit_widths(
        nf,
        &scratch.present,
        &scratch.has_q,
        &scratch.sse,
        &[ONE_WIDTH_IDX],
        false,
        &mut scratch.totals,
    );
    fill_resid_and_corr2d(p, cand, m, false, step, r1_centre, r1_wi, scratch);

    let Some(t) = tol else {
        for f in 0..nf {
            scratch.c1[f] = if scratch.present[f] { BELONGS } else { ABSENT };
        }
        write_decision(
            out,
            &scratch.c1,
            &scratch.present,
            scratch,
            r1_centre,
            WIDTHS[r1_wi],
            r1_has_fit,
            r1_apex_ci,
            step,
        );
        return;
    };

    classify_into(
        nf,
        &scratch.present,
        &scratch.has_q,
        &scratch.mu_f,
        &scratch.corr2d,
        r1_centre,
        t,
        &mut scratch.c1,
    );
    if !r1_has_fit {
        write_decision(
            out,
            &scratch.c1,
            &scratch.present,
            scratch,
            r1_centre,
            WIDTHS[r1_wi],
            false,
            r1_apex_ci,
            step,
        );
        return;
    }

    let mut n_belong = 0usize;
    for f in 0..nf {
        let is_b = scratch.c1[f] == BELONGS;
        if is_b {
            n_belong += 1;
        }
        scratch.set2[f] = is_b;
    }
    let same_set = if n_belong >= 2 {
        let mut all_same = true;
        for f in 0..nf {
            if scratch.set2[f] != scratch.present[f] {
                all_same = false;
                break;
            }
        }
        all_same
    } else {
        scratch.set2.copy_from_slice(&scratch.present);
        true
    };

    let r2_apex_ci = if same_set {
        r1_apex_ci
    } else {
        compute_consensus_apex(
            &scratch.set2,
            nf,
            nc,
            start_ci,
            &scratch.elution,
            &mut scratch.g,
        )
    };
    let same_apex = r2_apex_ci == r1_apex_ci;
    if !same_apex {
        compute_profiles_and_norms(p, r2_apex_ci, scratch);
    }
    for f in 0..nf {
        if !scratch.has_q[f] {
            continue;
        }
        let yn_row = &scratch.yn[f * ns..(f + 1) * ns];
        let sy = scratch.sy[f];
        let syy = scratch.syy[f];
        for &wi in &ALL_WIDTHS {
            if same_apex && wi == ONE_WIDTH_IDX {
                continue;
            }
            tables.ensure(cand, m, f, wi);
            let out_off = (f * nw + wi) * MU_N;
            compute_sse_row(
                tables,
                f,
                wi,
                yn_row,
                sy,
                syy,
                &mut scratch.sse[out_off..out_off + MU_N],
            );
        }
    }
    let (r2_wi, r2_centre, r2_has_fit) = fit_widths(
        nf,
        &scratch.set2,
        &scratch.has_q,
        &scratch.sse,
        &ALL_WIDTHS,
        same_set,
        &mut scratch.totals,
    );
    if same_set && r2_wi == ONE_WIDTH_IDX && r2_centre.to_bits() == r1_centre.to_bits() {
        write_decision(
            out,
            &scratch.c1,
            &scratch.set2,
            scratch,
            r2_centre,
            WIDTHS[r2_wi],
            r2_has_fit,
            r2_apex_ci,
            step,
        );
        return;
    }
    fill_resid_and_corr2d(p, cand, m, true, step, r2_centre, r2_wi, scratch);
    classify_into(
        nf,
        &scratch.present,
        &scratch.has_q,
        &scratch.mu_f,
        &scratch.corr2d,
        r2_centre,
        t,
        &mut scratch.c1,
    );
    write_decision(
        out,
        &scratch.c1,
        &scratch.set2,
        scratch,
        r2_centre,
        WIDTHS[r2_wi],
        r2_has_fit,
        r2_apex_ci,
        step,
    );
}

/// [`decide`] reusing caller-owned `scratch` buffers and per-candidate `tables`.
pub(crate) fn decide_with_scratch(
    p: &Patch,
    cand: &CandQ1,
    m: &Q1FragModel,
    tol: Option<&Q1FragTolerances>,
    start_ci: usize,
    scratch: &mut DecideScratch,
    tables: &mut CandTables,
) -> Decision {
    let mut out = Decision::default();
    decide_into(p, cand, m, tol, start_ci, scratch, tables, &mut out);
    out
}

/// The decision of `cand` on its patch `p` under the model `m`: with tolerances, the two
/// rounds and the classes; without (the learning pass), one round over every present
/// fragment, which then all count as belonging. `start_ci` is the patch cycle of the
/// candidate's apex, the 2D apex when the fragments carry no signal to find one.
pub fn decide(
    p: &Patch,
    cand: &CandQ1,
    m: &Q1FragModel,
    tol: Option<&Q1FragTolerances>,
    start_ci: usize,
) -> Decision {
    let mut scratch = DecideScratch::default();
    let mut tables = CandTables::default();
    decide_with_scratch(p, cand, m, tol, start_ci, &mut scratch, &mut tables)
}

/// One row's decision as psms_extracted v6 writes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Q1fRow {
    pub summary: Summary,
    /// Per library fragment, in the library's order: the class code, its own centre
    /// (steps, against its expected one), its residual and its 2D correlation (NaN where
    /// [`Decision`] has none).
    pub class: Vec<f32>,
    pub offset: Vec<f32>,
    pub resid: Vec<f32>,
    pub corr2d: Vec<f32>,
    /// `retrace.q1_repick`: how far the apex moved (s); 0 unmoved.
    pub moved_s: f64,
    /// The 2D apex cycle minus the cycle of the apex scan.
    pub apex_shift_cycles: f64,
    /// `features.q1_precursor`: the row's `q1p_*` values ([`super::q1score::Q1P_COLUMNS`]);
    /// empty with the key off.
    pub q1p: Vec<f64>,
    /// `features.q1_multiscale`: the row's `q1m*` values ([`super::q1score::q1m_columns`]);
    /// empty with the key off.
    pub q1m: Vec<f64>,
    /// `features.q1_deconvolved`: the row's `q1d_*` values ([`super::q1dec::Q1D_COLUMNS`]);
    /// all zero with the key off.
    pub q1d: [f64; 5],
}

impl Q1fRow {
    /// The row of decision `d` on `patch`, whose apex scan is in cycle `apex_cycle`.
    pub fn of(d: &Decision, cand: &CandQ1, patch: &Patch, apex_cycle: u32) -> Q1fRow {
        let f32s = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let c2d = patch.cycles.get(d.apex_ci).copied().unwrap_or(apex_cycle);
        Q1fRow {
            summary: d.summary(cand),
            class: d.class.iter().map(|&c| c as f32).collect(),
            offset: f32s(&d.offset),
            resid: f32s(&d.resid),
            corr2d: f32s(&d.corr2d),
            moved_s: 0.0,
            apex_shift_cycles: c2d as f64 - apex_cycle as f64,
            ..Q1fRow::default()
        }
    }

    /// The row of a candidate of `n` fragments whose apex is not in the sweep.
    pub fn empty(n: usize, cand: &CandQ1) -> Q1fRow {
        let d = Decision::empty(n);
        Q1fRow {
            summary: d.summary(cand),
            class: vec![ABSENT as f32; n],
            offset: vec![f32::NAN; n],
            resid: vec![f32::NAN; n],
            corr2d: vec![f32::NAN; n],
            moved_s: 0.0,
            apex_shift_cycles: 0.0,
            ..Q1fRow::default()
        }
    }
}

/// What extract decides with: the run's grid and model, its scans and the fragment
/// tolerance (ppm).
pub struct DecideAt<'a> {
    pub grid: &'a Q1Grid,
    pub model: &'a Q1FragModel,
    pub scans: Ms2View<'a>,
    pub tol_ppm: f64,
}

/// Step in `s0 .. s0 + ns` nearest `mid` (lower step on a tie) that has a scan in cycle `c`.
fn nearest_step_scan(g: &Q1Grid, c: u32, s0: u32, ns: usize, mid: u32) -> Option<usize> {
    if ns == 0 {
        return None;
    }
    let s_hi = s0 + ns as u32 - 1;
    if mid < s0 {
        return (s0..=s_hi).find_map(|s| g.scan(c, s));
    }
    if mid > s_hi {
        return (s0..=s_hi).rev().find_map(|s| g.scan(c, s));
    }
    if let Some(scan) = g.scan(c, mid) {
        return Some(scan);
    }
    let left_max = mid - s0;
    let right_max = s_hi - mid;
    let max_d = left_max.max(right_max);
    for d in 1..=max_d {
        if let Some(scan) = (d <= left_max).then(|| g.scan(c, mid - d)).flatten() {
            return Some(scan);
        }
        if let Some(scan) = (d <= right_max).then(|| g.scan(c, mid + d)).flatten() {
            return Some(scan);
        }
    }
    None
}

impl<'a> DecideAt<'a> {
    /// Build a decision context over either `&[Ms2Scan]` or `&Ms2Run`.
    pub fn new(
        grid: &'a Q1Grid,
        model: &'a Q1FragModel,
        scans: impl Into<Ms2View<'a>>,
        tol_ppm: f64,
    ) -> Self {
        Self {
            grid,
            model,
            scans: scans.into(),
            tol_ppm,
        }
    }

    /// The sweep cycle of `scan_idx`, or `None` when out of range or outside the sweep.
    #[inline]
    pub fn cycle_of_scan(&self, scan_idx: usize) -> Option<u32> {
        let c = *self.grid.scan_cycle.get(scan_idx)?;
        (c != u32::MAX).then_some(c)
    }

    /// Populate `cycles` with the patch cycles around `c0` whose nearest step scan in
    /// `s0 .. s0 + ns` lies inside `[lo, hi]` (`c0` always kept), returning `c0`'s index.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn patch_cycles_into(
        &self,
        c0: u32,
        s0: u32,
        ns: usize,
        mid: u32,
        lo: f64,
        hi: f64,
        cycles: &mut Vec<u32>,
    ) -> Option<usize> {
        let g = self.grid;
        let first = c0.saturating_sub(PATCH_CYCLES);
        let last = c0
            .saturating_add(PATCH_CYCLES)
            .min(g.n_cycles.saturating_sub(1) as u32);
        cycles.clear();
        cycles.reserve(2 * PATCH_CYCLES as usize + 1);
        let mut start_ci = None;
        for c in first..=last {
            let keep = c == c0
                || nearest_step_scan(g, c, s0, ns, mid).is_some_and(|s| {
                    // A scan without a retention time is in no window; a bound that
                    // is not a number is no bound, as extract reads it.
                    let r = self.scans.rt(s);
                    !(r.is_nan() || r < lo || r > hi)
                });
            if keep {
                if c == c0 {
                    start_ci = Some(cycles.len());
                }
                cycles.push(c);
            }
        }
        start_ci
    }

    /// Like [`DecideAt::at_with_scratch`], writing into caller-owned `patch_out` and `dec_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at_into(
        &self,
        cand: &CandQ1,
        apex_scan: usize,
        lo: f64,
        hi: f64,
        scratch: &mut DecideScratch,
        tables: &mut CandTables,
        cache: Option<&mut PatchCache>,
        record_indices: bool,
        patch_out: &mut Patch,
        dec_out: &mut Decision,
    ) -> Option<()> {
        let g = self.grid;
        let c0 = self.cycle_of_scan(apex_scan)?;
        let (s0, ns) = patch_steps(g, self.model, cand);
        if ns == 0 {
            return None;
        }
        let mid = g.nearest_step(cand.centre);
        let mut cycles = Vec::with_capacity(2 * PATCH_CYCLES as usize + 1);
        let start_ci = self.patch_cycles_into(c0, s0, ns, mid, lo, hi, &mut cycles)?;
        match cache {
            Some(c) => {
                c.read_patch_into(
                    g,
                    self.scans,
                    cand,
                    &cycles,
                    s0,
                    ns,
                    self.tol_ppm,
                    record_indices,
                    patch_out,
                );
            }
            None => {
                read_patch_into(
                    g,
                    self.scans,
                    cand,
                    &cycles,
                    s0,
                    ns,
                    self.tol_ppm,
                    record_indices,
                    patch_out,
                );
            }
        }
        decide_into(
            patch_out,
            cand,
            self.model,
            Some(&self.model.tolerances),
            start_ci,
            scratch,
            tables,
            dec_out,
        );
        Some(())
    }

    /// Like [`DecideAt::at`], reusing scratch buffers, per-candidate tables, and an
    /// optional [`PatchCache`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at_with_scratch(
        &self,
        cand: &CandQ1,
        apex_scan: usize,
        lo: f64,
        hi: f64,
        scratch: &mut DecideScratch,
        tables: &mut CandTables,
        cache: Option<&mut PatchCache>,
        record_indices: bool,
    ) -> Option<(Patch, Decision)> {
        let mut patch = Patch::default();
        let mut dec = Decision::default();
        self.at_into(
            cand,
            apex_scan,
            lo,
            hi,
            scratch,
            tables,
            cache,
            record_indices,
            &mut patch,
            &mut dec,
        )?;
        Some((patch, dec))
    }

    /// The decision of `cand` with its apex at scan `apex_scan`: the patch over the cycles
    /// [`PATCH_CYCLES`] either side of the scan's cycle whose scan at the patch's middle step
    /// (the patch step nearest it that the cycle has, where convert dropped that spectrum)
    /// lies inside `[lo, hi]` (the candidate's RT window; the apex cycle always), and its
    /// [`decide`] under the model's tolerances. `None` when the scan is not in the sweep or
    /// the patch has no step.
    pub fn at(
        &self,
        cand: &CandQ1,
        apex_scan: usize,
        lo: f64,
        hi: f64,
    ) -> Option<(Patch, Decision)> {
        let mut scratch = DecideScratch::default();
        let mut tables = CandTables::default();
        self.at_with_scratch(
            cand,
            apex_scan,
            lo,
            hi,
            &mut scratch,
            &mut tables,
            None,
            false,
        )
    }

    /// The scan of the 2D apex of `d` on `patch`: in the 2D apex cycle, the step nearest the
    /// fitted Q1 centre whose window as read covers the precursor m/z `pm` (searched outward
    /// up to three steps), which is a scan of the candidate's own extraction grid.
    pub fn apex_scan(&self, cand: &CandQ1, patch: &Patch, d: &Decision, pm: f64) -> Option<usize> {
        let g = self.grid;
        let c = *patch.cycles.get(d.apex_ci)?;
        let x = cand.centre + d.centre * d.step;
        let n = g.nearest_step(x) as i64;
        for k in [0i64, -1, 1, -2, 2, -3, 3] {
            let s = n + k;
            if s < 0 {
                continue;
            }
            if let Some(si) = g.scan(c, s as u32) {
                let w = self.scans.window(si);
                if w.lower_mz <= pm && pm <= w.upper_mz {
                    return Some(si);
                }
            }
        }
        None
    }
}

/// The joint score `retrace.q1_repick` compares peaks by: the cosine of the square-rooted
/// intensities of the fragments that belong (summed over the profile cycles around the 2D
/// apex, every other fragment 0) against the square-rooted predictions, times `ln(1 + I)`
/// with `I` their prediction-weighted mean intensity.
pub fn repick_score(p: &Patch, d: &Decision, cand: &CandQ1) -> f64 {
    let nc = p.cycles.len();
    if nc == 0 {
        return 0.0;
    }
    let lo = d.apex_ci.saturating_sub(PROFILE_CYCLES);
    let hi = (d.apex_ci + PROFILE_CYCLES).min(nc - 1);
    let (mut dot, mut nq, mut np, mut wi, mut ws) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (f, fr) in cand.frags.iter().enumerate() {
        let qf: f64 = if d.class[f] == BELONGS {
            (lo..=hi)
                .map(|ci| (0..p.ns()).map(|si| p.get(f, ci, si)).sum::<f64>())
                .sum()
        } else {
            0.0
        };
        dot += fr.pred.sqrt() * qf.sqrt();
        nq += qf;
        np += fr.pred;
        wi += fr.pred * qf;
        ws += fr.pred;
    }
    if nq <= 0.0 || np <= 0.0 || ws <= 0.0 {
        return 0.0;
    }
    dot / (np.sqrt() * nq.sqrt()) * (1.0 + wi / ws).ln()
}

/// What [`learn`] collects from one pass over the anchors' decisions: each fragment's
/// offset from its shared centre (fragments with a Q1 profile), each anchor's shared centre
/// (anchors with a fit), and per present fragment with a profile its offset and 2D
/// correlation.
#[derive(Default)]
struct Pass {
    d: Vec<f64>,
    centre: Vec<f64>,
    corr: Vec<(f64, f64)>,
    present: usize,
    belong: usize,
    interfered: usize,
    fragments: usize,
}

fn collect(ds: &[Decision]) -> Pass {
    let mut p = Pass::default();
    for d in ds {
        if d.has_fit {
            p.centre.push(d.centre);
        }
        for f in 0..d.class.len() {
            p.fragments += 1;
            match d.class[f] {
                BELONGS => p.belong += 1,
                INTERFERED => p.interfered += 1,
                _ => {}
            }
            if d.class[f] != ABSENT {
                p.present += 1;
            }
            if d.has_q[f] {
                let x = d.offset[f] - d.centre;
                p.d.push(x);
                if d.corr2d[f].is_finite() {
                    p.corr.push((x, d.corr2d[f]));
                }
            }
        }
    }
    p
}

/// The robust standard deviation of `v` (1.4826 MAD).
fn robust_sd(v: &[f64]) -> f64 {
    crate::calibrate::MAD_TO_SIGMA * mad(v)
}

/// The tolerances of one pass ([`learn`]'s rule).
fn tolerances_of(p: &Pass) -> Q1FragTolerances {
    let (md, sd) = (median(&p.d), robust_sd(&p.d));
    let offset_steps = (md.abs() + TOL_SIGMAS * sd).max(MIN_OFFSET_TOL);
    let (mc, sc) = (median(&p.centre), robust_sd(&p.centre));
    let centre_steps = (mc.abs() + TOL_SIGMAS * sc).max(MIN_CENTRE_TOL);
    let within: Vec<f64> = p
        .corr
        .iter()
        .filter(|(x, _)| (x - md).abs() <= offset_steps)
        .map(|&(_, c)| c)
        .collect();
    let corr2d_min = if within.is_empty() {
        0.0
    } else {
        percentile(&within, CORR_QUANTILE).clamp(-1.0, MAX_CORR_MIN)
    };
    Q1FragTolerances {
        offset_steps,
        centre_steps,
        corr2d_min,
    }
}

/// Quantiles of `v` for the report.
fn dist(v: &[f64]) -> serde_json::Value {
    if v.is_empty() {
        return json!({"n": 0});
    }
    json!({
        "n": v.len(),
        "median": median(v),
        "sd": robust_sd(v),
        "p05": percentile(v, 0.05),
        "p25": percentile(v, 0.25),
        "p75": percentile(v, 0.75),
        "p95": percentile(v, 0.95),
    })
}

fn pass_json(p: &Pass) -> serde_json::Value {
    let corr: Vec<f64> = p.corr.iter().map(|&(_, c)| c).collect();
    let share = |n: usize| n as f64 / p.fragments.max(1) as f64;
    json!({
        "fragments": p.fragments,
        "present_share": share(p.present),
        "belong_share": share(p.belong),
        "interfered_share": share(p.interfered),
        "offset_from_shared_steps": dist(&p.d),
        "shared_centre_steps": dist(&p.centre),
        "corr2d": dist(&corr),
    })
}

/// One anchor of [`learn`]: its candidate, its patch and the patch cycle of its seed scan.
pub struct LearnAnchor {
    pub cand: CandQ1,
    pub patch: Patch,
    pub start_ci: usize,
}

/// Learn the decision tolerances from the confident seed PSMs' patches, and the
/// `fragment_decision` block of `cal.json`.
pub fn learn(anchors: &[LearnAnchor], m: &Q1FragModel) -> (Q1FragTolerances, serde_json::Value) {
    let run = |tol: Option<&Q1FragTolerances>| -> Vec<Decision> {
        anchors
            .par_iter()
            .map_init(
                || (DecideScratch::default(), CandTables::default()),
                |(sc, tb), a| {
                    tb.clear();
                    decide_with_scratch(&a.patch, &a.cand, m, tol, a.start_ci, sc, tb)
                },
            )
            .collect()
    };
    let p0 = collect(&run(None));
    let t0 = tolerances_of(&p0);
    let p1 = collect(&run(Some(&t0)));
    let t1 = tolerances_of(&p1);
    let p2 = collect(&run(Some(&t1)));
    let tj = |t: &Q1FragTolerances| {
        json!({
            "offset_steps": t.offset_steps,
            "centre_steps": t.centre_steps,
            "corr2d_min": t.corr2d_min,
        })
    };
    let block = json!({
        "version": 1,
        "anchors": anchors.len(),
        "patch_cycles": 2 * PATCH_CYCLES + 1,
        "profile_cycles": 2 * PROFILE_CYCLES + 1,
        "margin_steps": MARGIN_STEPS,
        "min_cells": MIN_CELLS,
        "rule": {
            "tol_sigmas": TOL_SIGMAS,
            "corr_quantile": CORR_QUANTILE,
        },
        "tolerances": tj(&t1),
        "first_tolerances": tj(&t0),
        "learning_pass": pass_json(&p0),
        "under_first_tolerances": pass_json(&p1),
        "under_tolerances": pass_json(&p2),
    });
    (t1, block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    const STEP: f64 = 0.7614;

    fn model() -> Q1FragModel {
        Q1FragModel {
            step_mz: STEP,
            half_width_mz: 2.57,
            edge_width_mz: 4.0,
            offset_terms: vec![Q1OffsetTerm {
                var: "precursor_mz".into(),
                grid: vec![400.0, 900.0],
                offset_mz: vec![0.2, -0.05],
            }],
            tolerances: Q1FragTolerances {
                offset_steps: 0.8,
                centre_steps: 0.8,
                corr2d_min: 0.5,
            },
        }
    }

    fn cand(m: &Q1FragModel, pm: f64) -> CandQ1 {
        let fmz = [300.2, 401.3, 512.7, 620.1, 733.4, 845.0];
        let fz = [1; 6];
        let pred = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3];
        CandQ1::new(m, pm, 2, 600.0, &fmz, &fz, &pred, &|_| 1.0)
    }

    /// A patch of `cand` over targets `t` and seven cycles, the fragments in `own` at the
    /// candidate's expected profile with a Gaussian elution peaking at cycle 3, the ones in
    /// `shifted` (with their shift in m/z) at a precursor that much higher, a little floor.
    fn synthetic(
        m: &Q1FragModel,
        c: &CandQ1,
        t: &[f64],
        own: &[usize],
        shifted: &[(usize, f64)],
    ) -> Patch {
        let mut p = Patch::new((10..17).collect(), 0, t.to_vec(), c.frags.len());
        for ci in 0..7 {
            let el = (-0.5 * ((ci as f64 - 3.0) / 1.2).powi(2)).exp();
            for (si, &tt) in t.iter().enumerate() {
                for &f in own {
                    let v = 1000.0 * c.frags[f].pred * el * c.expected_at(m, f, tt, 0.0, STEP, 1.0);
                    p.set(f, ci, si, v as f32);
                }
                for &(f, d) in shifted {
                    let v = 800.0 * el * c.expected_at(m, f, tt, d / STEP, STEP, 1.0);
                    p.set(f, ci, si, v as f32);
                }
            }
        }
        p
    }

    fn targets_around(x: f64, n: i32) -> Vec<f64> {
        let base = (x / STEP).round() * STEP;
        (-n..=n).map(|k| base + k as f64 * STEP).collect()
    }

    #[test]
    fn transmission_is_the_trapezoid() {
        assert_eq!(transmission(0.0, 2.0, 1.0), 1.0);
        assert_eq!(transmission(1.5, 2.0, 1.0), 1.0);
        assert!((transmission(2.0, 2.0, 1.0) - 0.5).abs() < 1e-12);
        assert_eq!(transmission(2.6, 2.0, 1.0), 0.0);
        assert_eq!(transmission(1.9, 2.0, 0.0), 1.0);
        assert_eq!(transmission(2.1, 2.0, 0.0), 0.0);
    }

    #[test]
    fn the_fragment_conditional_weights_shift_the_centre_down() {
        let m = model();
        let c = cand(&m, 650.0);
        // A heavier fragment is likelier to carry the heavy isotope itself, so it stays
        // monoisotopic mostly when the precursor is light: its centre sits lower.
        assert!(c.frags[5].centre < c.frags[0].centre);
        assert!(c.centre > c.frags[5].centre);
        for f in &c.frags {
            assert!((f.w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn own_fragments_belong_and_a_neighbours_are_interfered() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        // Fragments 0-3 the candidate's, 4 a precursor 2.3 m/z (3 steps) higher, 5 absent.
        let p = synthetic(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)]);
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert_eq!(d.class, vec![1, 1, 1, 1, 2, 0], "{d:?}");
        assert!(d.centre.abs() < 0.1, "{}", d.centre);
        assert!((d.offset[4] - 3.0).abs() < 0.3, "{}", d.offset[4]);
        for f in 0..4 {
            assert!(d.offset[f].abs() < 0.1, "{f}: {}", d.offset[f]);
            assert!(d.corr2d[f] > 0.95, "{f}: {}", d.corr2d[f]);
            assert!(d.resid[f] < 0.05, "{f}: {}", d.resid[f]);
        }
        assert_eq!(d.apex_ci, 3);
        let s = d.summary(&c);
        assert_eq!((s.n_present, s.n_belong, s.n_interfered), (5.0, 4.0, 1.0));
        let pt: f64 = c.frags.iter().map(|f| f.pred).sum();
        assert!((s.belong_share - (1.0 + 0.8 + 0.6 + 0.5) / pt).abs() < 1e-12);
        assert!(s.interfered_share > 0.0 && s.interfered_share < 1.0);
        assert!(s.corr2d > 0.95 && s.fit_resid < 0.05);
    }

    #[test]
    fn a_shadow_whose_fragments_all_sit_elsewhere_has_none_that_belong() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let shifted: Vec<(usize, f64)> = (0..6).map(|f| (f, 2.6)).collect();
        let p = synthetic(&m, &c, &t, &[], &shifted);
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert!(d.class.iter().all(|&x| x == INTERFERED), "{d:?}");
        // The shared centre found where they are.
        assert!((d.centre - 2.6 / STEP).abs() < 0.3, "{}", d.centre);
        let s = d.summary(&c);
        assert_eq!(s.n_belong, 0.0);
        assert_eq!(s.belong_share, 0.0);
        assert!((s.offset_median - 2.6 / STEP).abs() < 0.3);
    }

    #[test]
    fn a_fragment_off_in_rt_is_interfered_by_its_2d_correlation() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let mut p = synthetic(&m, &c, &t, &[0, 1, 2, 3, 4], &[]);
        // Fragment 4: the right Q1 centre, eluting two cycles later than the others.
        for ci in 0..7 {
            let el = (-0.5 * ((ci as f64 - 6.0) / 0.6).powi(2)).exp();
            for (si, &tt) in t.iter().enumerate() {
                let v = 1000.0 * el * c.expected_at(&m, 4, tt, 0.0, STEP, 1.0);
                p.set(4, ci, si, v as f32);
            }
        }
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert_eq!(&d.class[..5], &[1, 1, 1, 1, 2], "{d:?}");
        assert!(d.corr2d[4] < 0.5, "{}", d.corr2d[4]);
    }

    #[test]
    fn without_tolerances_every_present_fragment_counts() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let p = synthetic(&m, &c, &t, &[0, 1, 2], &[(3, 2.3)]);
        let d = decide(&p, &c, &m, None, 3);
        assert_eq!(d.class, vec![1, 1, 1, 1, 0, 0]);
        assert!(d.has_fit);
        // The deterministic decision: the same bits twice.
        let e = decide(&p, &c, &m, None, 3);
        assert_eq!(format!("{d:?}"), format!("{e:?}"));
    }

    #[test]
    fn an_empty_patch_is_all_absent() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let p = Patch::new((0..7).collect(), 0, t, 6);
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert!(d.class.iter().all(|&x| x == ABSENT));
        assert!(!d.has_fit && d.centre == 0.0 && d.apex_ci == 3);
        let s = d.summary(&c);
        assert_eq!(s.n_present, 0.0);
        assert_eq!(s.fit_resid, 1.0);
    }

    /// Random matches stand alone in a cycle, so a fragment with only those is absent; the
    /// same number of cells in a run of neighbouring steps is present.
    #[test]
    fn isolated_random_matches_are_absent() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let mut p = synthetic(&m, &c, &t, &[0, 1, 2, 3], &[]);
        // Fragment 4: six isolated hits, no two in neighbouring steps of one cycle.
        for (ci, si) in [(0, 2), (1, 6), (2, 10), (3, 4), (4, 8), (6, 12)] {
            p.set(4, ci, si, 500.0);
        }
        // Fragment 5: three neighbouring steps of one cycle near the centre.
        for si in 7..10 {
            p.set(5, 3, si, 50.0);
        }
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert_eq!(d.class[4], ABSENT, "{d:?}");
        assert_ne!(d.class[5], ABSENT, "{d:?}");
    }

    #[test]
    fn the_repick_score_prefers_the_peak_whose_fragments_belong() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let good = synthetic(&m, &c, &t, &[0, 1, 2, 3, 4, 5], &[]);
        let bad = synthetic(&m, &c, &t, &[0], &[(1, 2.3), (2, 2.3), (3, 2.3), (4, 2.3)]);
        let dg = decide(&good, &c, &m, Some(&m.tolerances), 3);
        let db = decide(&bad, &c, &m, Some(&m.tolerances), 3);
        assert!(repick_score(&good, &dg, &c) > repick_score(&bad, &db, &c));
    }

    #[test]
    fn the_tolerances_are_learned_from_the_anchors() {
        let m = model();
        let anchors: Vec<LearnAnchor> = (0..60)
            .map(|i| {
                let pm = 450.0 + 7.3 * i as f64;
                let c = cand(&m, pm);
                let t = targets_around(c.centre, 8);
                // One fragment in six interfered by a neighbour 2 m/z away.
                let p = synthetic(&m, &c, &t, &[0, 1, 2, 3, 4], &[(5, 2.0)]);
                LearnAnchor {
                    cand: c,
                    patch: p,
                    start_ci: 3,
                }
            })
            .collect();
        let (tol, block) = learn(&anchors, &m);
        assert!(
            tol.offset_steps >= MIN_OFFSET_TOL && tol.offset_steps < 1.5,
            "{tol:?}"
        );
        assert!(
            tol.centre_steps >= MIN_CENTRE_TOL && tol.centre_steps < 1.5,
            "{tol:?}"
        );
        assert!(
            tol.corr2d_min > 0.5 && tol.corr2d_min <= MAX_CORR_MIN,
            "{tol:?}"
        );
        assert_eq!(block["anchors"], 60);
        let shares = &block["under_tolerances"];
        let b = shares["belong_share"].as_f64().unwrap();
        assert!((b - 5.0 / 6.0).abs() < 0.02, "{shares}");
        // Deterministic.
        let (tol2, block2) = learn(&anchors, &m);
        assert_eq!(tol, tol2);
        assert_eq!(block, block2);
    }

    #[test]
    fn the_model_is_read_from_the_calibration_block() {
        let block = json!({
            "status": "fitted",
            "sweep": {"step_mz": STEP},
            "half_width_mz": 2.57,
            "edge_width_mz": 4.0,
            "offset": {"terms": {
                "rt": {"grid": [100.0, 800.0], "offset_mz": [0.01, -0.01]},
                "precursor_mz": {"grid": [400.0, 900.0], "offset_mz": [0.2, -0.05]},
            }},
            "fragment_decision": {"tolerances": {
                "offset_steps": 0.7, "centre_steps": 0.6, "corr2d_min": 0.4,
            }},
        });
        let m = model_from_calibration(&block, true).unwrap();
        assert_eq!(m.offset_terms[0].var, "precursor_mz");
        assert_eq!(m.offset_terms[1].var, "rt");
        assert_eq!(m.tolerances.corr2d_min, 0.4);
        assert!((offset_mz(&m, 400.0, None, 100.0) - 0.21).abs() < 1e-12);
        assert!((offset_mz(&m, 900.0, Some(500.0), 800.0) + 0.06).abs() < 1e-12);
        let mut no_tol = block.clone();
        no_tol["fragment_decision"] = serde_json::Value::Null;
        assert!(model_from_calibration(&no_tol, true).is_err());
        assert!(model_from_calibration(&no_tol, false).is_ok());
        let mut failed = block.clone();
        failed["status"] = json!("too_few_profiles");
        assert!(model_from_calibration(&failed, false).is_err());
        let mut odd = block;
        odd["offset"]["terms"]["charge"] = json!({"grid": [1.0], "offset_mz": [0.0]});
        assert!(model_from_calibration(&odd, false).is_err());
    }

    #[test]
    fn fragment_charges_come_from_the_name() {
        assert_eq!(frag_charge_of("y7"), 1);
        assert_eq!(frag_charge_of("b3^2"), 2);
        assert_eq!(frag_charge_of("y12^3"), 3);
        assert_eq!(frag_charge_of("y5^x"), 1);
    }

    /// `cycles` sweeps of `steps` scans, the targets STEP apart; the scans in RT order.
    fn sweep(cycles: u32, steps: u32) -> (Vec<Ms2Scan>, crate::spectra::Q1SweepCols) {
        let mut scans = Vec::new();
        let mut cols = crate::spectra::Q1SweepCols {
            scan_index: Vec::new(),
            cycle: Vec::new(),
            step: Vec::new(),
        };
        for c in 0..cycles {
            for s in 0..steps {
                let t = 400.0 + STEP * s as f64;
                let idx = scans.len() as u32 * 2 + 7;
                scans.push(Ms2Scan {
                    scan_index: idx,
                    rt_seconds: c as f64 + 0.001 * s as f64,
                    window: IsolationWindow {
                        target_mz: t,
                        lower_mz: t - 1.9,
                        upper_mz: t + 1.9,
                        im_lower: None,
                        im_upper: None,
                    },
                    peaks: vec![Peak {
                        mz: 500.0,
                        intensity: (c * 100 + s) as f32,
                    }],
                    im: None,
                });
                cols.scan_index.push(idx);
                cols.cycle.push(c);
                cols.step.push(s);
            }
        }
        (scans, cols)
    }

    #[test]
    fn the_grid_maps_cycles_and_steps_to_scans() {
        let (scans, cols) = sweep(4, 20);
        let g = Q1Grid::build(&scans, &cols).unwrap();
        assert_eq!((g.n_cycles, g.n_steps), (4, 20));
        assert_eq!(g.scan(2, 5), Some(2 * 20 + 5));
        assert_eq!(g.scan(4, 0), None);
        assert_eq!(g.nearest_step(400.0 + STEP * 7.4), 7);
        assert_eq!(g.nearest_step(0.0), 0);
        assert_eq!(g.nearest_step(1e4), 19);
        let (s0, n) = g.steps_within(400.0 + STEP * 10.0, 2.0 * STEP + 1e-9);
        assert_eq!((s0, n), (8, 5));
        // The patch reads the nearest peak of each cell.
        let m = model();
        let c = CandQ1::new(&m, 405.0, 2, 1.0, &[500.0], &[1], &[1.0], &|_| 1.0);
        let p = read_patch(&g, &scans, &c, vec![1, 2], 3, 2, 10.0);
        assert_eq!(p.get(0, 1, 1), (200 + 4) as f64);
        // A spectrum convert dropped mid-cycle (cycle 1, step 5): convert records the later
        // steps of that cycle one lower; each scan still sits at its target's rank, and the
        // missing one is an empty cell.
        let (mut short, mut rec) = (scans.clone(), cols.clone());
        short.remove(25);
        rec.scan_index.remove(25);
        rec.cycle.remove(25);
        rec.step.remove(25);
        rec.step[25..39].iter_mut().for_each(|s| *s -= 1);
        let g = Q1Grid::build(&short, &rec).unwrap();
        assert_eq!((g.n_cycles, g.n_steps), (4, 20));
        assert_eq!(g.scan(1, 5), None);
        assert_eq!(g.scan(1, 4), Some(24));
        assert_eq!(g.scan(1, 6), Some(25));
        assert_eq!(g.scan(2, 0), Some(39));
        // A cycle that holds a step twice is refused.
        let mut twice = scans;
        twice[3].window.target_mz = twice[4].window.target_mz;
        assert!(Q1Grid::build(&twice, &cols).is_err());
    }

    /// The scale and the floor are both non-negative, and the fit is the better boundary
    /// when the unconstrained one leaves the orthant: an expected profile that runs against
    /// the observed one fits as a floor alone, not as nothing.
    #[test]
    fn the_profile_sse_takes_the_better_boundary() {
        let (y, e) = ([1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 1.0]);
        assert!((profile_sse(&y, &e) - 0.8).abs() < 1e-12);
        // A constant expected profile is the floor: the centred sum of squares.
        let yn = [0.5, 0.3, 0.2, 0.0];
        assert!((profile_sse(&yn, &[0.0; 4]) - sst_of(&yn)).abs() < 1e-12);
        assert!((profile_sse(&yn, &[0.7; 4]) - sst_of(&yn)).abs() < 1e-12);
        // A floor that would come out negative is 0, the scale alone.
        let (y, e) = ([0.0, 1.0, 4.0, 1.0, 0.0], [0.1, 0.4, 1.0, 0.4, 0.1]);
        let (tot, see): (f64, f64) = (y.iter().sum(), e.iter().map(|v| v * v).sum());
        let s = y.iter().zip(&e).map(|(a, b)| a / tot * b).sum::<f64>() / see;
        let want: f64 = y
            .iter()
            .zip(&e)
            .map(|(a, b)| (a / tot - s * b).powi(2))
            .sum();
        assert!((profile_sse(&y, &e) - want).abs() < 1e-12);
        // A flat profile has no spread to explain, whatever the rounding of its sums.
        let flat = [1.0f64 / 3.0; 7];
        assert!(profile_sse(&flat, &[0.3; 7]) >= 0.0);
        assert_eq!(
            resid_ratio(profile_sse(&flat, &[0.3; 7]), sst_of(&flat)),
            0.0
        );
        assert_eq!(resid_ratio(0.5, 1.0), 0.5);
    }

    /// A precursor without a mass has finite isotope weights.
    #[test]
    fn isotope_weights_are_finite_without_a_precursor_mass() {
        for (pm, z, fmz, fz) in [
            (PROTON, 2, PROTON, 1),
            (500.0, 0, 300.0, 0),
            (0.5, 1, 300.0, 1),
        ] {
            let w = isotope_weights(pm, z, fmz, fz);
            assert!(w.iter().all(|x| x.is_finite()), "{pm} {z}: {w:?}");
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    /// A patch with a step the sweep lacks is fitted at its own targets: the evenly spaced
    /// table would read every bin after the gap a step off.
    #[test]
    fn a_patch_with_a_missing_step_is_fitted_at_its_targets() {
        let m = model();
        let c = cand(&m, 650.0);
        let mut t = targets_around(c.centre, 8);
        t.remove(2);
        let p = synthetic(&m, &c, &t, &[0, 1, 2, 3], &[]);
        let d = decide(&p, &c, &m, Some(&m.tolerances), 3);
        assert_eq!(d.class, vec![1, 1, 1, 1, 0, 0], "{d:?}");
        assert!(d.centre.abs() < 0.1, "{}", d.centre);
        for f in 0..4 {
            assert!(d.offset[f].abs() < 0.1, "{f}: {}", d.offset[f]);
            assert!(d.resid[f] < 0.05, "{f}: {}", d.resid[f]);
        }
    }

    /// A scan recorded outside the sweep (`u32::MAX`) has no cell and sizes no table, and a
    /// cycle id that the count of scans cannot reach is refused.
    #[test]
    fn the_grid_skips_scans_outside_the_sweep() {
        let (scans, mut cols) = sweep(4, 20);
        cols.cycle[25] = u32::MAX;
        let g = Q1Grid::build(&scans, &cols).unwrap();
        assert_eq!((g.n_cycles, g.n_steps), (4, 20));
        assert_eq!(g.scan_cycle[25], u32::MAX);
        assert_eq!(g.scan(1, 5), None);
        assert_eq!(g.scan(1, 6), Some(26));
        cols.cycle[25] = 4_000_000;
        assert!(Q1Grid::build(&scans, &cols).is_err());
    }

    /// A cycle whose scan at the patch's middle step is missing is placed by its nearest
    /// step instead of dropped, and a scan without a retention time is in no window.
    #[test]
    fn a_cycle_without_its_middle_scan_stays_in_the_patch() {
        let (scans, cols) = sweep(4, 20);
        let m = model();
        let c = CandQ1::new(&m, 407.6, 2, 1.0, &[500.0], &[1], &[1.0], &|_| 1.0);
        let mid = Q1Grid::build(&scans, &cols).unwrap().nearest_step(c.centre) as usize;
        let k = 2 * 20 + mid;
        let (mut short, mut rec) = (scans, cols);
        short.remove(k);
        rec.scan_index.remove(k);
        rec.cycle.remove(k);
        rec.step.remove(k);
        let g = Q1Grid::build(&short, &rec).unwrap();
        assert_eq!(g.scan(2, mid as u32), None);
        let cycles = |scans: &[Ms2Scan]| {
            let at = DecideAt::new(&g, &m, scans, 10.0);
            // The apex in cycle 1, at the middle step.
            let (p, _) = at
                .at(&c, 20 + mid, f64::NEG_INFINITY, f64::INFINITY)
                .unwrap();
            p.cycles
        };
        assert_eq!(cycles(&short), vec![0, 1, 2, 3]);
        short[mid].rt_seconds = f64::NAN;
        assert_eq!(cycles(&short), vec![1, 2, 3]);
    }

    type RefTables = Vec<Vec<Option<Vec<f64>>>>;

    /// Verbatim pre-optimization reference implementation of [`Decision::summary`].
    fn summary_reference(d: &Decision, cand: &CandQ1) -> Summary {
        let n = d.class.len();
        let count = |c: u8| d.class.iter().filter(|&&x| x == c).count() as f64;
        let ptot: f64 = cand.frags.iter().map(|f| f.pred).sum();
        let pb: f64 = (0..n)
            .filter(|&f| d.class[f] == BELONGS)
            .map(|f| cand.frags[f].pred)
            .sum();
        let otot: f64 = (0..n)
            .filter(|&f| d.class[f] != ABSENT)
            .map(|f| d.tot[f])
            .sum();
        let oi: f64 = (0..n)
            .filter(|&f| d.class[f] == INTERFERED)
            .map(|f| d.tot[f])
            .sum();
        let offs: Vec<f64> = (0..n)
            .filter(|&f| d.has_q[f])
            .map(|f| d.offset[f])
            .collect();
        let corr_b: Vec<f64> = (0..n)
            .filter(|&f| d.class[f] == BELONGS)
            .map(|f| d.corr2d[f])
            .collect();
        let res: Vec<f64> = (0..n)
            .filter(|&f| d.in_set[f] && d.has_q[f])
            .map(|f| d.resid[f])
            .collect();
        Summary {
            n_present: n as f64 - count(ABSENT),
            n_belong: count(BELONGS),
            n_interfered: count(INTERFERED),
            belong_share: if ptot > 0.0 { pb / ptot } else { 0.0 },
            interfered_share: if otot > 0.0 { oi / otot } else { 0.0 },
            offset_median: median(&offs),
            offset_mad: mad(&offs),
            corr2d: if corr_b.is_empty() {
                0.0
            } else {
                corr_b.iter().sum::<f64>() / corr_b.len() as f64
            },
            fit_resid: if res.is_empty() {
                1.0
            } else {
                res.iter().sum::<f64>() / res.len() as f64
            },
            centre: d.centre,
            width: d.width,
        }
    }

    /// Verbatim pre-optimization reference implementation of [`decide`].
    fn decide_reference(
        p: &Patch,
        cand: &CandQ1,
        m: &Q1FragModel,
        tol: Option<&Q1FragTolerances>,
        start_ci: usize,
    ) -> Decision {
        struct RefRound {
            apex_ci: usize,
            has_q: Vec<bool>,
            mu_f: Vec<f64>,
            resid: Vec<f64>,
            corr2d: Vec<f64>,
            centre: f64,
            width: f64,
            has_fit: bool,
        }
        let nf = p.nf;
        let nc = p.cycles.len();
        let ns = p.ns();
        if nf == 0 || nc == 0 || ns == 0 {
            return Decision::empty(nf);
        }
        let step = p.step(m.step_mz);
        let (tot, present) = presence(p, cand, m);
        let elution: Vec<Vec<f64>> = (0..nf)
            .map(|f| {
                (0..nc)
                    .map(|ci| {
                        if tot[f] > 0.0 {
                            (0..ns).map(|si| p.get(f, ci, si)).sum::<f64>() / tot[f]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let uniform =
            p.t.iter()
                .enumerate()
                .all(|(si, &t)| (t - (p.t[0] + step * si as f64)).abs() <= UNIFORM_STEP_TOL * step);
        let nj = MU_Q * (ns - 1) + 2 * MU_K + 1;
        let table = |f: usize, omega: f64| -> Vec<f64> {
            let (h, e) = (omega * m.half_width_mz, omega * m.edge_width_mz);
            let base = p.t[0] - cand.frags[f].centre;
            (0..nj)
                .map(|j| {
                    cand.transmitted(
                        f,
                        base + step * (j as f64 - MU_K as f64) / MU_Q as f64,
                        h,
                        e,
                    )
                })
                .collect()
        };
        let mut tables: RefTables = vec![vec![None; WIDTHS.len()]; nf];
        let round = |set: &[bool], widths: &[usize], tables: &mut RefTables| -> RefRound {
            let mut g = vec![0.0f64; nc];
            for (f, &in_set) in set.iter().enumerate() {
                if in_set {
                    for (gd, &ev) in g.iter_mut().zip(&elution[f]) {
                        *gd += ev;
                    }
                }
            }
            let mut apex_ci = start_ci.min(nc - 1);
            let mut best = 0.0f64;
            for (ci, &v) in g.iter().enumerate() {
                if v > best {
                    best = v;
                    apex_ci = ci;
                }
            }
            let lo = apex_ci.saturating_sub(PROFILE_CYCLES);
            let hi = (apex_ci + PROFILE_CYCLES).min(nc - 1);
            let q: Vec<Vec<f64>> = (0..nf)
                .map(|f| {
                    (0..ns)
                        .map(|si| (lo..=hi).map(|ci| p.get(f, ci, si)).sum())
                        .collect()
                })
                .collect();
            let has_q: Vec<bool> = (0..nf)
                .map(|f| present[f] && q[f].iter().filter(|&&v| v > 0.0).count() >= 2)
                .collect();
            let mut sse: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); WIDTHS.len()]; nf];
            let mut sst = vec![0.0f64; nf];
            for f in 0..nf {
                if !has_q[f] {
                    continue;
                }
                let qt: f64 = q[f].iter().sum();
                let yn: Vec<f64> = q[f].iter().map(|v| v / qt).collect();
                let n = ns as f64;
                let sy: f64 = yn.iter().sum();
                let syy: f64 = yn.iter().map(|v| v * v).sum();
                sst[f] = sst_of(&yn);
                for &wi in widths {
                    let tab: Option<&Vec<f64>> = if uniform {
                        Some(tables[f][wi].get_or_insert_with(|| table(f, WIDTHS[wi])))
                    } else {
                        None
                    };
                    let row: Vec<f64> = (0..MU_N)
                        .map(|k| {
                            let (mut see, mut se, mut sey) = (0.0, 0.0, 0.0);
                            for (si, &y) in yn.iter().enumerate() {
                                let e = match tab {
                                    Some(tab) => tab[MU_Q * si + 2 * MU_K - k],
                                    None => cand.expected_at(
                                        m,
                                        f,
                                        p.t[si],
                                        mu_of(k as f64),
                                        step,
                                        WIDTHS[wi],
                                    ),
                                };
                                see += e * e;
                                se += e;
                                sey += e * y;
                            }
                            sse_of(n, see, se, sey, sy, syy)
                        })
                        .collect();
                    sse[f][wi] = row;
                }
            }
            let mut fit: Option<(usize, usize, f64)> = None;
            let mut totals: Vec<Vec<f64>> = vec![Vec::new(); WIDTHS.len()];
            for &wi in widths {
                let mut tsum = vec![0.0f64; MU_N];
                let mut any = false;
                for f in 0..nf {
                    if set[f] && has_q[f] {
                        any = true;
                        for (t, &s) in tsum.iter_mut().zip(&sse[f][wi]) {
                            *t += s;
                        }
                    }
                }
                if !any {
                    continue;
                }
                for (k, &v) in tsum.iter().enumerate() {
                    if fit.is_none_or(|(_, _, b)| v < b) {
                        fit = Some((wi, k, v));
                    }
                }
                totals[wi] = tsum;
            }
            let one = WIDTHS.iter().position(|&w| w == 1.0).unwrap();
            let (wi, centre, has_fit) = match fit {
                Some((wi, k, _)) => (wi, mu_of(refine(&totals[wi], k)), true),
                None => (one, 0.0, false),
            };
            let omega = WIDTHS[wi];
            let mut mu_f = vec![f64::NAN; nf];
            let mut resid = vec![f64::NAN; nf];
            for f in 0..nf {
                if !has_q[f] {
                    continue;
                }
                let row = &sse[f][wi];
                let mut kb = 0usize;
                for k in 1..MU_N {
                    if row[k] < row[kb] {
                        kb = k;
                    }
                }
                mu_f[f] = mu_of(refine(row, kb));
                let e: Vec<f64> =
                    p.t.iter()
                        .map(|&t| cand.expected_at(m, f, t, centre, step, omega))
                        .collect();
                resid[f] = resid_ratio(profile_sse(&q[f], &e), sst[f]);
            }
            let mut corr2d = vec![f64::NAN; nf];
            for f in 0..nf {
                if !present[f] {
                    continue;
                }
                let mut other: Vec<f64> = (0..nc)
                    .map(|ci| {
                        let own = if set[f] { elution[f][ci] } else { 0.0 };
                        (g[ci] - own).max(0.0)
                    })
                    .collect();
                if other.iter().all(|&v| v <= 0.0) {
                    other = (0..nc)
                        .map(|ci| {
                            (0..nf)
                                .filter(|&o| o != f && present[o])
                                .map(|o| elution[o][ci])
                                .sum()
                        })
                        .collect();
                }
                let e: Vec<f64> =
                    p.t.iter()
                        .map(|&t| cand.expected_at(m, f, t, centre, step, omega))
                        .collect();
                let mut obs = Vec::with_capacity(nc * ns);
                let mut model = Vec::with_capacity(nc * ns);
                for (ci, &o) in other.iter().enumerate() {
                    for (si, &ev) in e.iter().enumerate() {
                        obs.push(p.get(f, ci, si));
                        model.push(o * ev);
                    }
                }
                corr2d[f] = crate::stats::pearson(&obs, &model);
            }
            RefRound {
                apex_ci,
                has_q,
                mu_f,
                resid,
                corr2d,
                centre,
                width: omega,
                has_fit,
            }
        };
        let classify = |r: &RefRound, tol: &Q1FragTolerances| -> Vec<u8> {
            let refc = r.centre.clamp(-tol.centre_steps, tol.centre_steps);
            (0..nf)
                .map(|f| {
                    if !present[f] {
                        ABSENT
                    } else if r.has_q[f]
                        && (r.mu_f[f] - refc).abs() <= tol.offset_steps
                        && r.corr2d[f] >= tol.corr2d_min
                    {
                        BELONGS
                    } else {
                        INTERFERED
                    }
                })
                .collect()
        };
        let one = [WIDTHS.iter().position(|&w| w == 1.0).unwrap()];
        let all: [usize; WIDTHS.len()] = [0, 1, 2];
        let r1 = round(&present, &one, &mut tables);
        let (r, class, set) = match tol {
            None => {
                let class = present
                    .iter()
                    .map(|&x| if x { BELONGS } else { ABSENT })
                    .collect();
                (r1, class, present.clone())
            }
            Some(t) => {
                let c1 = classify(&r1, t);
                let b: Vec<bool> = c1.iter().map(|&c| c == BELONGS).collect();
                let set2 = if b.iter().filter(|&&x| x).count() >= 2 {
                    b
                } else {
                    present.clone()
                };
                let r2 = round(&set2, &all, &mut tables);
                let c2 = classify(&r2, t);
                (r2, c2, set2)
            }
        };
        Decision {
            class,
            offset: r.mu_f,
            resid: r.resid,
            corr2d: r.corr2d,
            tot,
            has_q: r.has_q,
            in_set: set,
            centre: r.centre,
            width: r.width,
            has_fit: r.has_fit,
            apex_ci: r.apex_ci,
            step,
        }
    }

    fn assert_slice_f64_bits(a: &[f64], b: &[f64], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}[{i}]: {x:?} ({:#x}) != {y:?} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn assert_slice_f32_bits(a: &[f32], b: &[f32], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}[{i}]: {x:?} ({:#x}) != {y:?} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn assert_decision_bits_eq(got: &Decision, want: &Decision, ctx: &str) {
        assert_eq!(got.class, want.class, "{ctx}: class");
        assert_slice_f64_bits(&got.offset, &want.offset, &format!("{ctx}.offset"));
        assert_slice_f64_bits(&got.resid, &want.resid, &format!("{ctx}.resid"));
        assert_slice_f64_bits(&got.corr2d, &want.corr2d, &format!("{ctx}.corr2d"));
        assert_slice_f64_bits(&got.tot, &want.tot, &format!("{ctx}.tot"));
        assert_eq!(got.has_q, want.has_q, "{ctx}: has_q");
        assert_eq!(got.in_set, want.in_set, "{ctx}: in_set");
        assert_eq!(got.centre.to_bits(), want.centre.to_bits(), "{ctx}: centre");
        assert_eq!(got.width.to_bits(), want.width.to_bits(), "{ctx}: width");
        assert_eq!(got.has_fit, want.has_fit, "{ctx}: has_fit");
        assert_eq!(got.apex_ci, want.apex_ci, "{ctx}: apex_ci");
        assert_eq!(got.step.to_bits(), want.step.to_bits(), "{ctx}: step");
    }

    fn assert_summary_bits_eq(got: &Summary, want: &Summary, ctx: &str) {
        let pairs = [
            ("n_present", got.n_present, want.n_present),
            ("n_belong", got.n_belong, want.n_belong),
            ("n_interfered", got.n_interfered, want.n_interfered),
            ("belong_share", got.belong_share, want.belong_share),
            (
                "interfered_share",
                got.interfered_share,
                want.interfered_share,
            ),
            ("offset_median", got.offset_median, want.offset_median),
            ("offset_mad", got.offset_mad, want.offset_mad),
            ("corr2d", got.corr2d, want.corr2d),
            ("fit_resid", got.fit_resid, want.fit_resid),
            ("centre", got.centre, want.centre),
            ("width", got.width, want.width),
        ];
        for (name, g, w) in pairs {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{ctx}.{name}: {g:?} ({:#x}) != {w:?} ({:#x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    fn assert_q1f_row_bits_eq(got: &Q1fRow, want: &Q1fRow, ctx: &str) {
        assert_summary_bits_eq(&got.summary, &want.summary, &format!("{ctx}.summary"));
        assert_slice_f32_bits(&got.class, &want.class, &format!("{ctx}.class"));
        assert_slice_f32_bits(&got.offset, &want.offset, &format!("{ctx}.offset"));
        assert_slice_f32_bits(&got.resid, &want.resid, &format!("{ctx}.resid"));
        assert_slice_f32_bits(&got.corr2d, &want.corr2d, &format!("{ctx}.corr2d"));
        assert_eq!(
            got.moved_s.to_bits(),
            want.moved_s.to_bits(),
            "{ctx}: moved_s"
        );
        assert_eq!(
            got.apex_shift_cycles.to_bits(),
            want.apex_shift_cycles.to_bits(),
            "{ctx}: apex_shift_cycles"
        );
    }

    fn assert_patch_bits_eq(got: &Patch, want: &Patch, ctx: &str) {
        assert_eq!(got.cycles, want.cycles, "{ctx}: cycles");
        assert_eq!(got.s0, want.s0, "{ctx}: s0");
        assert_slice_f64_bits(&got.t, &want.t, &format!("{ctx}.t"));
        assert_eq!(got.nf, want.nf, "{ctx}: nf");
        assert_slice_f32_bits(&got.y, &want.y, &format!("{ctx}.y"));
    }

    fn synthetic_omega(
        m: &Q1FragModel,
        c: &CandQ1,
        t: &[f64],
        own: &[usize],
        shifted: &[(usize, f64)],
        omega: f64,
    ) -> Patch {
        let mut p = Patch::new((10..17).collect(), 0, t.to_vec(), c.frags.len());
        for ci in 0..7 {
            let el = (-0.5 * ((ci as f64 - 3.0) / 1.2).powi(2)).exp();
            for (si, &tt) in t.iter().enumerate() {
                for &f in own {
                    let v =
                        1000.0 * c.frags[f].pred * el * c.expected_at(m, f, tt, 0.0, STEP, omega);
                    p.set(f, ci, si, v as f32);
                }
                for &(f, d) in shifted {
                    let v = 800.0 * el * c.expected_at(m, f, tt, d / STEP, STEP, omega);
                    p.set(f, ci, si, v as f32);
                }
            }
        }
        p
    }

    #[test]
    fn decide_with_scratch_matches_reference_bits_uniform_and_widths() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let cases = [
            (
                "mixed",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)], 1.0),
            ),
            (
                "narrow_085",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)], 0.85),
            ),
            (
                "wide_120",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)], 1.2),
            ),
            (
                "all_belong_085",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3, 4, 5], &[], 0.85),
            ),
            (
                "all_belong_100",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3, 4, 5], &[], 1.0),
            ),
            (
                "all_belong_120",
                synthetic_omega(&m, &c, &t, &[0, 1, 2, 3, 4, 5], &[], 1.2),
            ),
            (
                "lt2_belong_fallback",
                synthetic_omega(&m, &c, &t, &[0], &[(1, 2.6), (2, 2.6), (3, 2.6)], 1.2),
            ),
        ];
        let mut sc = DecideScratch::default();
        let mut tb = CandTables::default();
        for (name, p) in &cases {
            for tol in [None, Some(&m.tolerances)] {
                let want = decide_reference(p, &c, &m, tol, 3);
                let got = decide_with_scratch(p, &c, &m, tol, 3, &mut sc, &mut tb);
                let label = format!("{name}/tol={}", tol.is_some());
                assert_decision_bits_eq(&got, &want, &label);
                assert_summary_bits_eq(&got.summary(&c), &summary_reference(&want, &c), &label);
                let mut row_want = Q1fRow::of(&want, &c, p, 13);
                row_want.summary = summary_reference(&want, &c);
                let row_got = Q1fRow::of(&got, &c, p, 13);
                assert_q1f_row_bits_eq(&row_got, &row_want, &label);
                if tol.is_some() && name.ends_with("085") {
                    assert_eq!(got.width.to_bits(), 0.85f64.to_bits(), "{label}");
                }
                if tol.is_some() && name.ends_with("120") {
                    assert_eq!(got.width.to_bits(), 1.2f64.to_bits(), "{label}");
                }
                if tol.is_some() && *name == "all_belong_100" {
                    assert_eq!(got.width.to_bits(), 1.0f64.to_bits(), "{label}");
                }
                if tol.is_some() && *name == "lt2_belong_fallback" {
                    assert!(
                        got.in_set
                            .iter()
                            .zip(&got.class)
                            .all(|(&s, &cl)| s == (cl != ABSENT)),
                        "{label}: expected fallback set2 == present"
                    );
                }
            }
        }
    }

    #[test]
    fn decide_with_scratch_matches_reference_bits_when_r2_shifts_apex_cycle() {
        let mut m = model();
        m.tolerances = Q1FragTolerances {
            offset_steps: 1.1,
            centre_steps: 0.8,
            corr2d_min: 0.0,
        };
        let fmz = [300.2, 401.3, 512.7, 620.1, 733.4, 845.0, 910.2];
        let fz = [1; 7];
        let pred = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
        let c = CandQ1::new(&m, 650.0, 2, 600.0, &fmz, &fz, &pred, &|_| 1.0);
        let t = targets_around(c.centre, 8);
        let mut p = Patch::new((10..17).collect(), 0, t.clone(), c.frags.len());
        let el_own = [0.2, 0.65, 0.3, 0.1, 0.2, 1.0, 0.2];
        let el_int = [0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        for ci in 0..7 {
            for (si, &tt) in t.iter().enumerate() {
                for f in 0..3 {
                    let v = 1000.0 * el_own[ci] * c.expected_at(&m, f, tt, 0.0, STEP, 1.0);
                    p.set(f, ci, si, v as f32);
                }
                for f in 3..7 {
                    let v = 800.0 * el_int[ci] * c.expected_at(&m, f, tt, 3.0, STEP, 1.0);
                    p.set(f, ci, si, v as f32);
                }
            }
        }
        let mut sc = DecideScratch::default();
        let mut tb = CandTables::default();
        let r1_want = decide_reference(&p, &c, &m, None, 3);
        let r1_got = decide_with_scratch(&p, &c, &m, None, 3, &mut sc, &mut tb);
        assert_decision_bits_eq(&r1_got, &r1_want, "r1");
        let r2_want = decide_reference(&p, &c, &m, Some(&m.tolerances), 3);
        let r2_got = decide_with_scratch(&p, &c, &m, Some(&m.tolerances), 3, &mut sc, &mut tb);
        assert_ne!(r1_got.apex_ci, r2_got.apex_ci, "expected R2 apex shift");
        assert_eq!((r1_got.apex_ci, r2_got.apex_ci), (1, 5));
        assert_decision_bits_eq(&r2_got, &r2_want, "r2");
    }

    #[test]
    fn decide_with_scratch_matches_reference_bits_when_r1_has_no_fit() {
        let m = model();
        let c = cand(&m, 650.0);
        let t = targets_around(c.centre, 8);
        let empty = Patch::new((0..7).collect(), 0, t.clone(), 6);
        let mut isolated = Patch::new((0..7).collect(), 0, t.clone(), 6);
        for (ci, si) in [(0, 2), (1, 6), (2, 10), (3, 4), (4, 8), (6, 12)] {
            isolated.set(0, ci, si, 500.0);
        }
        // Coherent hits in cycles 0 and 6 (present), single-step spike at cycle 3 (apex = 3,
        // so cycles 1..=5 hold only 1 positive step -> has_q == false and !r1.has_fit).
        let mut outside_profile = Patch::new((0..7).collect(), 0, t, 6);
        for f in [0usize, 1] {
            for si in 7..10 {
                outside_profile.set(f, 0, si, 1.0);
                outside_profile.set(f, 6, si, 1.0);
            }
            outside_profile.set(f, 3, 8, 1000.0);
        }
        let mut sc = DecideScratch::default();
        let mut tb = CandTables::default();
        for (name, p) in [
            ("empty", &empty),
            ("isolated", &isolated),
            ("outside_profile", &outside_profile),
        ] {
            let want = decide_reference(p, &c, &m, Some(&m.tolerances), 3);
            let got = decide_with_scratch(p, &c, &m, Some(&m.tolerances), 3, &mut sc, &mut tb);
            assert!(!got.has_fit, "{name}: expected no fit");
            assert_decision_bits_eq(&got, &want, name);
            if name == "outside_profile" {
                assert_eq!(got.apex_ci, 3);
                assert_eq!(got.class[0], INTERFERED);
                assert_eq!(got.class[1], INTERFERED);
                assert!(!got.has_q[0] && !got.has_q[1]);
                assert!(got.corr2d[0].is_finite() && got.corr2d[1].is_finite());
            }
        }
    }

    #[test]
    fn decide_with_scratch_matches_reference_bits_missing_step_and_nonuniform() {
        let m = model();
        let mut boxcar_m = model();
        boxcar_m.edge_width_mz = 0.0;
        let c = cand(&m, 650.0);
        let base_t = targets_around(c.centre, 8);
        let mut miss1 = base_t.clone();
        miss1.remove(2);
        let mut miss2 = base_t.clone();
        miss2.remove(2);
        miss2.remove(5);
        let quad: Vec<f64> = (0..17)
            .map(|i| base_t[0] + STEP * i as f64 + 0.008 * (i as f64 - 8.0).powi(2))
            .collect();
        let single_ns = vec![base_t[8]];
        let p_miss1 = synthetic(&m, &c, &miss1, &[0, 1, 2, 3], &[(4, 2.3)]);
        let p_miss2 = synthetic(&m, &c, &miss2, &[0, 1, 2, 3], &[(4, 2.3)]);
        let p_quad = synthetic(&m, &c, &quad, &[0, 1, 2, 3], &[(4, 2.3)]);
        let p_ns1 = synthetic(&m, &c, &single_ns, &[0, 1, 2], &[]);
        let mut p_nc1 = Patch::new(vec![10], 0, base_t.clone(), 6);
        for f in 0..4 {
            for (si, &tt) in base_t.iter().enumerate() {
                p_nc1.set(
                    f,
                    0,
                    si,
                    (1000.0 * c.expected_at(&m, f, tt, 0.0, STEP, 1.0)) as f32,
                );
            }
        }
        let p_nf0 = Patch::new((10..17).collect(), 0, base_t.clone(), 0);
        let p_box = synthetic(&boxcar_m, &c, &base_t, &[0, 1, 2, 3], &[(4, 2.3)]);
        let p_box_miss = synthetic(&boxcar_m, &c, &miss1, &[0, 1, 2, 3], &[(4, 2.3)]);

        let mut sc = DecideScratch::default();
        let mut tb = CandTables::default();
        for (name, mod_ref, patch) in [
            ("miss1", &m, &p_miss1),
            ("miss2", &m, &p_miss2),
            ("quad", &m, &p_quad),
            ("ns1", &m, &p_ns1),
            ("nc1", &m, &p_nc1),
            ("nf0", &m, &p_nf0),
            ("boxcar_uniform", &boxcar_m, &p_box),
            ("boxcar_miss1", &boxcar_m, &p_box_miss),
        ] {
            tb.clear();
            let want = decide_reference(patch, &c, mod_ref, Some(&mod_ref.tolerances), 0);
            let cold = decide_with_scratch(
                patch,
                &c,
                mod_ref,
                Some(&mod_ref.tolerances),
                0,
                &mut sc,
                &mut tb,
            );
            assert_decision_bits_eq(&cold, &want, &format!("{name}/cold"));
            let warm = decide_with_scratch(
                patch,
                &c,
                mod_ref,
                Some(&mod_ref.tolerances),
                0,
                &mut sc,
                &mut tb,
            );
            assert_decision_bits_eq(&warm, &want, &format!("{name}/warm"));
        }
    }

    #[test]
    fn decide_with_scratch_matches_reference_bits_with_fragment_mz_offset_and_repick_reuse() {
        let terms_fwd = vec![
            Q1OffsetTerm {
                var: "precursor_mz".into(),
                grid: vec![400.0, 900.0],
                offset_mz: vec![0.2, -0.05],
            },
            Q1OffsetTerm {
                var: "fragment_mz".into(),
                grid: vec![200.0, 1000.0],
                offset_mz: vec![-0.12, 0.18],
            },
            Q1OffsetTerm {
                var: "rt".into(),
                grid: vec![0.0, 10.0],
                offset_mz: vec![0.03, -0.04],
            },
        ];
        let mut terms_rev = terms_fwd.clone();
        terms_rev.reverse();

        for (label, terms) in [("fwd", terms_fwd), ("rev", terms_rev)] {
            let m = Q1FragModel {
                step_mz: STEP,
                half_width_mz: 2.57,
                edge_width_mz: 4.0,
                offset_terms: terms,
                tolerances: Q1FragTolerances {
                    offset_steps: 0.8,
                    centre_steps: 0.8,
                    corr2d_min: 0.5,
                },
            };
            let fmz32 = [300.25f32, 401.5, 512.75, 620.0, 733.5, 845.25];
            let fz8 = [1u8, 1, 2, 1, 2, 1];
            let pred32 = [1.0f32, 0.8, 0.6, 0.5, 0.4, 0.3];
            let fmz64: Vec<f64> = fmz32.iter().map(|&x| x as f64).collect();
            let fz32: Vec<i32> = fz8.iter().map(|&x| x as i32).collect();
            let pred64: Vec<f64> = pred32.iter().map(|&x| x as f64).collect();
            let pm = 650.0;
            let z = 2;
            let rt = 4.5;
            let factor = |mz: f64| 1.0 + 1e-6 * (mz - 500.0) / 500.0;
            let c_new = CandQ1::new(&m, pm, z, rt, &fmz64, &fz32, &pred64, &factor);
            let c_chg = CandQ1::new_from_charges(&m, pm, z, rt, &fmz32, &fz8, &pred32, factor);
            let mut c_fill = CandQ1::new(&m, 500.0, 3, 1.0, &fmz64, &fz32, &pred64, &|_| 1.0);
            let cap_before = c_fill.frags.capacity();
            c_fill.fill_from_charges(&m, pm, z, rt, &fmz32, &fz8, &pred32, factor);
            assert_eq!(c_fill.frags.capacity(), cap_before, "{label}: frags cap");

            // Check exact bit-identity against direct q1dec / averagine formulas.
            assert_eq!(
                c_new.centre.to_bits(),
                crate::stages::q1dec::expected_centre(Some(&m), pm, z, rt).to_bits(),
                "{label}: cand.centre"
            );
            for (i, other) in [("new_from_charges", &c_chg), ("fill_from_charges", &c_fill)] {
                assert_eq!(c_new.sp.to_bits(), other.sp.to_bits(), "{label}/{i}: sp");
                assert_eq!(
                    c_new.centre.to_bits(),
                    other.centre.to_bits(),
                    "{label}/{i}: centre"
                );
                for (f, (fa, fb)) in c_new.frags.iter().zip(&other.frags).enumerate() {
                    assert_eq!(
                        fa.target_mz.to_bits(),
                        fb.target_mz.to_bits(),
                        "{label}/{i}[{f}].target_mz"
                    );
                    assert_eq!(
                        fa.pred.to_bits(),
                        fb.pred.to_bits(),
                        "{label}/{i}[{f}].pred"
                    );
                    assert_slice_f64_bits(&fa.w, &fb.w, &format!("{label}/{i}[{f}].w"));
                    assert_eq!(
                        fa.ibar.to_bits(),
                        fb.ibar.to_bits(),
                        "{label}/{i}[{f}].ibar"
                    );
                    assert_eq!(
                        fa.centre.to_bits(),
                        fb.centre.to_bits(),
                        "{label}/{i}[{f}].centre"
                    );
                }
            }
            for f in 0..fmz64.len() {
                let (want_c, want_w, want_ibar) =
                    crate::stages::q1dec::fragment_centre_weights(&m, pm, z, fmz64[f], fz32[f], rt);
                assert_eq!(
                    c_new.frags[f].centre.to_bits(),
                    want_c.to_bits(),
                    "{label}: frag[{f}].centre"
                );
                assert_slice_f64_bits(&c_new.frags[f].w, &want_w, &format!("{label}: frag[{f}].w"));
                assert_eq!(
                    c_new.frags[f].ibar.to_bits(),
                    want_ibar.to_bits(),
                    "{label}: frag[{f}].ibar"
                );
            }
            let prec = CandQ1::precursor(&m, pm, z, rt, 4, &factor);
            let want_pre = mumdia_core::constants::averagine_isotopes(neutral(pm, z), ISOTOPES);
            assert_eq!(
                prec.centre.to_bits(),
                crate::stages::q1dec::expected_centre(Some(&m), pm, z, rt).to_bits(),
                "{label}: prec.centre"
            );
            for (k, fr) in prec.frags.iter().enumerate() {
                let mz = pm + prec.sp * k as f64;
                assert_eq!(
                    fr.pred.to_bits(),
                    want_pre[k].to_bits(),
                    "{label}: prec[{k}].pred"
                );
                assert_eq!(
                    fr.centre.to_bits(),
                    (mz - offset_mz(&m, pm, Some(mz), rt)).to_bits(),
                    "{label}: prec[{k}].centre"
                );
                let mut want_w = [0.0f64; ISOTOPES];
                want_w[k] = 1.0;
                assert_slice_f64_bits(&fr.w, &want_w, &format!("{label}: prec[{k}].w"));
            }

            // Simulate 7-peak q1_repick with overlapping & truncated cycles, then a second
            // candidate on the exact same (s0, ns) after clear().
            let t = targets_around(c_new.centre, 8);
            let (mut scans, cols) = sweep(12, t.len() as u32);
            for (s, sc) in scans.iter_mut().enumerate() {
                let target = t[s % t.len()];
                sc.window.target_mz = target;
                sc.window.lower_mz = target - 2.0;
                sc.window.upper_mz = target + 2.0;
                let cyc = s / t.len();
                let el = (-0.5 * ((cyc as f64 - 5.0) / 1.5).powi(2)).exp();
                sc.peaks.clear();
                for (f, fr) in c_new.frags.iter().enumerate() {
                    let shift = if f == 4 { 2.3 / STEP } else { 0.0 };
                    let v = 1000.0 * el * c_new.expected_at(&m, f, target, shift, STEP, 1.0);
                    sc.peaks.push(Peak {
                        mz: fr.target_mz as f32,
                        intensity: v as f32,
                    });
                }
                sc.peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            }
            let g = Q1Grid::build(&scans, &cols).unwrap();
            let mut sc = DecideScratch::default();
            let mut tb = CandTables::default();
            let mut cache = PatchCache::default();
            let mut patch = Patch::default();
            let peak_cycles: [Vec<u32>; 7] = [
                vec![0, 1, 2, 3],
                vec![0, 1, 2, 3, 4],
                vec![1, 2, 3, 4, 5, 6, 7],
                vec![2, 3, 4, 5, 6, 7, 8],
                vec![3, 4, 5, 6, 7, 8, 9],
                vec![6, 7, 8, 9, 10, 11],
                vec![8, 9, 10, 11],
            ];
            for (pi, cycs) in peak_cycles.iter().enumerate() {
                cache.read_patch_into(
                    &g,
                    &scans,
                    &c_new,
                    cycs,
                    0,
                    t.len(),
                    10.0,
                    false,
                    &mut patch,
                );
                let ref_p = read_patch(&g, &scans, &c_new, cycs.clone(), 0, t.len(), 10.0);
                assert_patch_bits_eq(&patch, &ref_p, &format!("{label}/peak{pi}"));
                let start_ci = cycs.len() / 2;
                let want = decide_reference(&ref_p, &c_new, &m, Some(&m.tolerances), start_ci);
                let got = decide_with_scratch(
                    &patch,
                    &c_new,
                    &m,
                    Some(&m.tolerances),
                    start_ci,
                    &mut sc,
                    &mut tb,
                );
                assert_decision_bits_eq(&got, &want, &format!("{label}/peak{pi}"));
            }
            // Second candidate on the exact same (s0, ns) after clear().
            let fmz2 = [310.5, 421.75, 532.0, 640.25, 753.5, 865.75];
            let c2 = CandQ1::new(&m, pm + 0.3, z, rt + 1.0, &fmz2, &fz32, &pred64, &factor);
            tb.clear();
            cache.clear();
            cache.read_patch_into(
                &g,
                &scans,
                &c2,
                &peak_cycles[3],
                0,
                t.len(),
                10.0,
                false,
                &mut patch,
            );
            let ref_p2 = read_patch(&g, &scans, &c2, peak_cycles[3].clone(), 0, t.len(), 10.0);
            let want2 = decide_reference(&ref_p2, &c2, &m, Some(&m.tolerances), 3);
            let got2 =
                decide_with_scratch(&patch, &c2, &m, Some(&m.tolerances), 3, &mut sc, &mut tb);
            assert_decision_bits_eq(&got2, &want2, &format!("{label}/cand2"));
        }
    }

    #[test]
    fn decide_into_steady_state_retains_zero_new_scratch_allocations() {
        let m = model();
        let c = cand(&m, 650.0);
        let c2 = cand(&m, 650.25);
        let t = targets_around(c.centre, 8);
        let p_uni = synthetic_omega(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)], 1.0);
        let p_wide = synthetic_omega(&m, &c, &t, &[0, 1, 2, 3], &[(4, 2.3)], 1.2);
        let p_c2 = synthetic_omega(&m, &c2, &t, &[0, 1, 2, 3, 4], &[], 0.85);
        let mut sc = DecideScratch::default();
        let mut tb = CandTables::default();
        let mut out = Decision::default();
        // Warm up with full two-round width search so every Vec reaches steady-state size.
        decide_into(
            &p_uni,
            &c,
            &m,
            Some(&m.tolerances),
            3,
            &mut sc,
            &mut tb,
            &mut out,
        );
        let snap = |sc: &DecideScratch, tb: &CandTables, out: &Decision| {
            (
                [
                    (sc.tot.as_ptr() as usize, sc.tot.capacity()),
                    (sc.coherent.as_ptr() as usize, sc.coherent.capacity()),
                    (sc.present.as_ptr() as usize, sc.present.capacity()),
                    (sc.elution.as_ptr() as usize, sc.elution.capacity()),
                    (sc.g.as_ptr() as usize, sc.g.capacity()),
                    (sc.q.as_ptr() as usize, sc.q.capacity()),
                    (sc.has_q.as_ptr() as usize, sc.has_q.capacity()),
                    (sc.yn.as_ptr() as usize, sc.yn.capacity()),
                    (sc.sy.as_ptr() as usize, sc.sy.capacity()),
                    (sc.syy.as_ptr() as usize, sc.syy.capacity()),
                    (sc.sst.as_ptr() as usize, sc.sst.capacity()),
                    (sc.sse.as_ptr() as usize, sc.sse.capacity()),
                    (sc.e_buf.as_ptr() as usize, sc.e_buf.capacity()),
                    (sc.other_buf.as_ptr() as usize, sc.other_buf.capacity()),
                    (sc.mu_f.as_ptr() as usize, sc.mu_f.capacity()),
                    (sc.resid.as_ptr() as usize, sc.resid.capacity()),
                    (sc.corr2d.as_ptr() as usize, sc.corr2d.capacity()),
                    (sc.c1.as_ptr() as usize, sc.c1.capacity()),
                    (sc.set2.as_ptr() as usize, sc.set2.capacity()),
                ],
                [
                    (tb.t.as_ptr() as usize, tb.t.capacity()),
                    (tb.delta.as_ptr() as usize, tb.delta.capacity()),
                    (tb.ready.as_ptr() as usize, tb.ready.capacity()),
                    (tb.tab.as_ptr() as usize, tb.tab.capacity()),
                    (tb.se.as_ptr() as usize, tb.se.capacity()),
                    (tb.see.as_ptr() as usize, tb.see.capacity()),
                ],
                [
                    (out.class.as_ptr() as usize, out.class.capacity()),
                    (out.offset.as_ptr() as usize, out.offset.capacity()),
                    (out.resid.as_ptr() as usize, out.resid.capacity()),
                    (out.corr2d.as_ptr() as usize, out.corr2d.capacity()),
                    (out.tot.as_ptr() as usize, out.tot.capacity()),
                    (out.has_q.as_ptr() as usize, out.has_q.capacity()),
                    (out.in_set.as_ptr() as usize, out.in_set.capacity()),
                ],
            )
        };
        let before = snap(&sc, &tb, &out);
        for iter in 0..10usize {
            if iter == 5 {
                tb.clear();
                decide_into(
                    &p_c2,
                    &c2,
                    &m,
                    Some(&m.tolerances),
                    3,
                    &mut sc,
                    &mut tb,
                    &mut out,
                );
            } else if iter.is_multiple_of(2) {
                decide_into(
                    &p_uni,
                    &c,
                    &m,
                    Some(&m.tolerances),
                    3,
                    &mut sc,
                    &mut tb,
                    &mut out,
                );
            } else {
                decide_into(
                    &p_wide,
                    &c,
                    &m,
                    Some(&m.tolerances),
                    3,
                    &mut sc,
                    &mut tb,
                    &mut out,
                );
            }
            assert_eq!(snap(&sc, &tb, &out), before, "iter {iter} reallocated");
        }
    }

    #[test]
    fn nearest_step_scan_matches_sort_by_mid_exhaustively() {
        let s0 = 2u32;
        let ns = 6usize;
        let (base_scans, base_cols) = sweep(1, 10);
        for mask in 0..(1u32 << ns) {
            let mut scans = Vec::new();
            let mut cols = crate::spectra::Q1SweepCols {
                scan_index: Vec::new(),
                cycle: Vec::new(),
                step: Vec::new(),
            };
            for (s, sc) in base_scans.iter().enumerate() {
                if s >= s0 as usize && s < s0 as usize + ns {
                    let bit = s - s0 as usize;
                    if (mask & (1u32 << bit)) == 0 {
                        continue;
                    }
                }
                scans.push(sc.clone());
                cols.scan_index.push(base_cols.scan_index[s]);
                cols.cycle.push(base_cols.cycle[s]);
                cols.step.push(base_cols.step[s]);
            }
            let g = Q1Grid::build(&scans, &cols).unwrap();
            for mid in 0..=9u32 {
                let mut by_mid: Vec<u32> = (s0..s0 + ns as u32).collect();
                by_mid.sort_by_key(|&s| (s.abs_diff(mid), s));
                let want = by_mid.iter().find_map(|&s| g.scan(0, s));
                let got = nearest_step_scan(&g, 0, s0, ns, mid);
                assert_eq!(got, want, "mask={mask:#b} mid={mid}");
            }
        }
    }

    #[test]
    fn patch_peak_indices_and_precursor_and_scan_major_match_read_patch_bits() {
        let m = model();
        let (mut scans, mut cols) = sweep(5, 8);
        // Set peaks including an exact equidistant tie (lower m/z 499.75 must win) and a
        // zero-intensity matched peak (must still record peak_idx, not NO_PEAK).
        for (i, sc) in scans.iter_mut().enumerate() {
            let c = i / 8;
            let s = i % 8;
            sc.peaks = match (c, s) {
                (1, 3) => vec![
                    Peak {
                        mz: 499.75,
                        intensity: 11.0,
                    },
                    Peak {
                        mz: 500.25,
                        intensity: 22.0,
                    },
                ],
                (2, 4) => vec![Peak {
                    mz: 500.0,
                    intensity: 0.0,
                }],
                _ => vec![
                    Peak {
                        mz: 400.0,
                        intensity: (c * 10 + s) as f32,
                    },
                    Peak {
                        mz: 500.0,
                        intensity: (100 + c * 10 + s) as f32,
                    },
                ],
            };
        }
        // Drop one scan (cycle 3, step 2) to test missing cells.
        let drop_idx = 3 * 8 + 2;
        scans.remove(drop_idx);
        cols.scan_index.remove(drop_idx);
        cols.cycle.remove(drop_idx);
        cols.step.remove(drop_idx);
        let g = Q1Grid::build(&scans, &cols).unwrap();
        let at = DecideAt::new(&g, &m, &scans, 1000.0);
        assert_eq!(at.cycle_of_scan(0), Some(0));
        assert_eq!(at.cycle_of_scan(scans.len() + 5), None);

        let c = CandQ1::new(
            &m,
            402.0,
            2,
            1.0,
            &[500.0, 610.0],
            &[1, 1],
            &[1.0, 0.5],
            &|_| 1.0,
        );
        let prec = CandQ1::precursor(&m, 402.0, 2, 1.0, 2, &|_| 1.0);
        let cycs = vec![0u32, 1, 2, 3, 4];
        let s0 = 1u32;
        let ns = 5usize;

        let p_plain = read_patch(&g, &scans, &c, cycs.clone(), s0, ns, 1000.0);
        assert!(!p_plain.has_peak_indices());
        assert_eq!(p_plain.peak_index(0, 1, 2), None);

        let p_idx = read_patch_with_indices(&g, &scans, &c, cycs.clone(), s0, ns, 1000.0);
        assert!(p_idx.has_peak_indices());
        assert_patch_bits_eq(&p_idx, &p_plain, "with_indices");
        assert_eq!(p_idx.cycle_index(2), Some(2));
        assert_eq!(p_idx.cycle_index(99), None);
        assert_eq!(p_idx.step_index(s0 + 3), Some(3));
        assert_eq!(p_idx.step_index(0), None);
        assert_eq!(p_idx.step_index(s0 + ns as u32), None);
        // Verify exact tie (lower m/z = index 0) and zero-intensity hit (index 0, not None).
        assert_eq!(p_idx.peak_index(0, 1, 2), Some(0));
        assert_eq!(p_idx.get(0, 1, 2), 11.0);
        assert_eq!(p_idx.peak_index(0, 2, 3), Some(0));
        assert_eq!(p_idx.get(0, 2, 3), 0.0);
        // Verify against spectra::nearest_peak across every cell.
        for (ci, &cy) in cycs.iter().enumerate() {
            for si in 0..ns {
                for (f, fr) in c.frags.iter().enumerate() {
                    let want = g.scan(cy, s0 + si as u32).and_then(|s| {
                        crate::spectra::nearest_peak(&scans[s].peaks, fr.target_mz, 1000.0)
                    });
                    assert_eq!(p_idx.peak_index(f, ci, si), want, "f={f} ci={ci} si={si}");
                }
            }
        }

        let mut p_into = Patch::default();
        read_patch_into(&g, &scans, &c, &cycs, s0, ns, 1000.0, true, &mut p_into);
        assert_patch_bits_eq(&p_into, &p_idx, "read_patch_into");
        assert_eq!(p_into.peak_idx, p_idx.peak_idx);

        let mut cache = PatchCache::default();
        let mut p_cached = Patch::default();
        cache.read_patch_into(&g, &scans, &c, &cycs, s0, ns, 1000.0, true, &mut p_cached);
        assert_patch_bits_eq(&p_cached, &p_idx, "cache_cold");
        assert_eq!(p_cached.peak_idx, p_idx.peak_idx);
        cache.read_patch_into(
            &g,
            &scans,
            &c,
            &[1, 2, 3],
            s0,
            ns,
            1000.0,
            true,
            &mut p_cached,
        );
        let p_sub = read_patch_with_indices(&g, &scans, &c, vec![1, 2, 3], s0, ns, 1000.0);
        assert_patch_bits_eq(&p_cached, &p_sub, "cache_warm");
        assert_eq!(p_cached.peak_idx, p_sub.peak_idx);

        let (p_wp, pp_wp) = read_patch_with_precursor(
            &g,
            &scans,
            &c,
            Some(&prec),
            cycs.clone(),
            s0,
            ns,
            1000.0,
            true,
        );
        let p_prec_ref = read_patch_with_indices(&g, &scans, &prec, cycs.clone(), s0, ns, 1000.0);
        assert_patch_bits_eq(&p_wp, &p_idx, "with_prec.cand");
        assert_eq!(p_wp.peak_idx, p_idx.peak_idx);
        assert_patch_bits_eq(pp_wp.as_ref().unwrap(), &p_prec_ref, "with_prec.prec");
        assert_eq!(pp_wp.unwrap().peak_idx, p_prec_ref.peak_idx);

        let c_empty = CandQ1::new(&m, 402.0, 2, 1.0, &[], &[], &[], &|_| 1.0);
        let reqs = [
            PatchRequest {
                cand: &c,
                prec: Some(&prec),
                cycles: cycs.clone(),
                s0,
                ns,
            },
            PatchRequest {
                cand: &c,
                prec: None,
                cycles: vec![1, 2],
                s0,
                ns: 0,
            },
            PatchRequest {
                cand: &c_empty,
                prec: None,
                cycles: cycs.clone(),
                s0,
                ns,
            },
        ];
        let batch = read_patches_scan_major(&g, &scans, &reqs, 1000.0, true);
        assert_eq!(batch.len(), 3);
        assert_patch_bits_eq(&batch[0].0, &p_idx, "batch[0].cand");
        assert_eq!(batch[0].0.peak_idx, p_idx.peak_idx);
        assert_patch_bits_eq(batch[0].1.as_ref().unwrap(), &p_prec_ref, "batch[0].prec");
        assert_eq!(batch[0].1.as_ref().unwrap().peak_idx, p_prec_ref.peak_idx);
        assert_eq!(batch[1].0.ns(), 0);
        assert!(batch[1].1.is_none());
        assert_eq!(batch[2].0.nf, 0);
        assert!(batch[2].1.is_none());

        let mut p_manual = Patch::new(vec![0], 0, vec![400.0], 1);
        assert!(!p_manual.has_peak_indices());
        p_manual.set_with_peak(0, 0, 0, 7.5, 3);
        assert!(p_manual.has_peak_indices());
        assert_eq!(p_manual.get(0, 0, 0), 7.5);
        assert_eq!(p_manual.peak_index(0, 0, 0), Some(3));
    }

    #[test]
    fn decision_summary_matches_reference_bits_small_and_large_nf() {
        let m = model();
        for nf in [0usize, 1, 6, 12, 64, 80] {
            let fmz: Vec<f64> = (0..nf).map(|i| 250.0 + 7.5 * i as f64).collect();
            let fz = vec![1i32; nf];
            let pred: Vec<f64> = (0..nf).map(|i| 0.1 + (i % 5) as f64 * 0.25).collect();
            let c = CandQ1::new(&m, 650.0, 2, 600.0, &fmz, &fz, &pred, &|_| 1.0);
            let mut cases = vec![("empty", Decision::empty(nf))];
            if nf > 0 {
                let mut partial = Decision::empty(nf);
                let mut all_int = Decision::empty(nf);
                let mut mixed = Decision::empty(nf);
                for f in 0..nf {
                    all_int.class[f] = INTERFERED;
                    all_int.tot[f] = 10.0 + f as f64;
                    all_int.has_q[f] = f.is_multiple_of(2);
                    all_int.offset[f] = if f.is_multiple_of(4) {
                        -0.0
                    } else {
                        (f as f64 - nf as f64 * 0.5) * 0.13
                    };
                    if f.is_multiple_of(3) {
                        partial.class[f] = BELONGS;
                        partial.tot[f] = 5.0 + f as f64;
                        partial.has_q[f] = true;
                        partial.in_set[f] = true;
                        partial.offset[f] = 0.05 * (f % 7) as f64;
                        partial.resid[f] = 0.01 * (f % 9) as f64;
                        partial.corr2d[f] = 0.9 - 0.005 * f as f64;
                    }
                    mixed.class[f] = (f % 3) as u8;
                    mixed.tot[f] = if f.is_multiple_of(3) {
                        0.0
                    } else {
                        3.5 + f as f64 * 1.1
                    };
                    mixed.has_q[f] = !f.is_multiple_of(3) && !f.is_multiple_of(5);
                    mixed.in_set[f] = f % 3 == 1;
                    mixed.offset[f] = ((f * 17) % 13) as f64 * 0.17 - 1.1;
                    mixed.resid[f] = ((f * 7) % 11) as f64 * 0.03;
                    mixed.corr2d[f] = 0.4 + ((f * 3) % 7) as f64 * 0.08;
                }
                cases.push(("partial", partial));
                cases.push(("all_interfered", all_int));
                cases.push(("mixed", mixed));
            }
            for (name, d) in &cases {
                let want = summary_reference(d, &c);
                let got = d.summary(&c);
                assert_summary_bits_eq(&got, &want, &format!("nf={nf}/{name}"));
            }
        }
    }

    #[test]
    fn ms2_run_adapters_match_scans_bit_for_bit() {
        let m = model();
        let (mut scans, mut cols) = sweep(8, 20);
        let c = CandQ1::new(
            &m,
            407.2,
            2,
            1.0,
            &[400.0, 500.0, 610.0, 720.0],
            &[1, 1, 1, 1],
            &[1.0, 0.8, 0.6, 0.4],
            &|_| 1.0,
        );
        let prec = CandQ1::precursor(&m, 407.2, 2, 1.0, 2, &|_| 1.0);
        for (i, sc) in scans.iter_mut().enumerate() {
            let cyc = i / 20;
            let st = i % 20;
            let target = sc.window.target_mz;
            let el = (-0.5 * ((cyc as f64 - 3.0) / 1.3).powi(2)).exp();
            sc.peaks = match (cyc, st) {
                (2, 7) => vec![
                    Peak {
                        mz: 499.75,
                        intensity: 13.5,
                    },
                    Peak {
                        mz: 500.25,
                        intensity: 27.0,
                    },
                    Peak {
                        mz: 610.0,
                        intensity: 400.0,
                    },
                ],
                (3, 8) => vec![Peak {
                    mz: 500.0,
                    intensity: 0.0,
                }],
                (4, 9) => Vec::new(),
                _ => {
                    let mut pk = vec![
                        Peak {
                            mz: 407.2,
                            intensity: (250.0 * el) as f32,
                        },
                        Peak {
                            mz: (407.2 + prec.sp) as f32,
                            intensity: (180.0 * el) as f32,
                        },
                    ];
                    for (f, fr) in c.frags.iter().enumerate() {
                        let shift = if f == 3 { 2.3 / STEP } else { 0.0 };
                        let v =
                            1000.0 * fr.pred * el * c.expected_at(&m, f, target, shift, STEP, 1.0);
                        pk.push(Peak {
                            mz: fr.target_mz as f32,
                            intensity: v as f32,
                        });
                    }
                    pk.sort_by(|a, b| a.mz.total_cmp(&b.mz));
                    pk
                }
            };
        }
        // Drop one scan mid-cycle inside the patch window to exercise missing cells.
        let drop_idx = 5 * 20 + 6;
        scans.remove(drop_idx);
        cols.scan_index.remove(drop_idx);
        cols.cycle.remove(drop_idx);
        cols.step.remove(drop_idx);

        let run = crate::spectra::Ms2Run::from_scans(&scans);
        let g_aos = Q1Grid::build(&scans, &cols).unwrap();
        let g_run = Q1Grid::build(&run, &cols).unwrap();
        assert_eq!(g_run.n_cycles, g_aos.n_cycles);
        assert_eq!(g_run.n_steps, g_aos.n_steps);
        assert_slice_f64_bits(&g_run.target, &g_aos.target, "grid.target");
        assert_eq!(g_run.cell, g_aos.cell);
        assert_eq!(g_run.scan_cycle, g_aos.scan_cycle);

        let at_aos = DecideAt::new(&g_aos, &m, &scans, 1000.0);
        let at_run = DecideAt::new(&g_run, &m, &run, 1000.0);
        let (s0, ns) = patch_steps(&g_aos, &m, &c);
        assert!(ns > 0);
        let cycs = vec![0u32, 1, 2, 3, 4, 5, 6];

        let p_aos = read_patch_with_indices(&g_aos, &scans, &c, cycs.clone(), s0, ns, 1000.0);
        let p_run = read_patch_with_indices(&g_run, &run, &c, cycs.clone(), s0, ns, 1000.0);
        assert_patch_bits_eq(&p_run, &p_aos, "read_patch_with_indices");
        assert_eq!(p_run.peak_idx, p_aos.peak_idx);
        assert_eq!(p_run.peak_index(1, 2, 7 - s0 as usize), Some(0));
        assert_eq!(p_run.peak_index(1, 3, 8 - s0 as usize), Some(0));
        assert_eq!(p_run.get(1, 3, 8 - s0 as usize), 0.0);

        let pm = p_aos.as_patch_matches().expect("indices recorded");
        assert_eq!(pm.cycles, p_aos.cycles.as_slice());
        assert_eq!(pm.s0, p_aos.s0);
        assert_eq!(pm.ns, p_aos.ns());
        assert_eq!(pm.nf, p_aos.nf);
        assert_slice_f32_bits(pm.y, &p_aos.y, "patch_matches.y");
        assert_eq!(pm.peak_idx, p_aos.peak_idx.as_slice());
        let p_plain_run = read_patch(&g_run, &run, &c, cycs.clone(), s0, ns, 1000.0);
        assert!(p_plain_run.as_patch_matches().is_none());
        assert_patch_bits_eq(&p_plain_run, &p_aos, "read_patch_run");

        let (p_wp_aos, pp_wp_aos) = read_patch_with_precursor(
            &g_aos,
            &scans,
            &c,
            Some(&prec),
            cycs.clone(),
            s0,
            ns,
            1000.0,
            true,
        );
        let (p_wp_run, pp_wp_run) = read_patch_with_precursor(
            &g_run,
            &run,
            &c,
            Some(&prec),
            cycs.clone(),
            s0,
            ns,
            1000.0,
            true,
        );
        assert_patch_bits_eq(&p_wp_run, &p_wp_aos, "with_prec.cand");
        assert_eq!(p_wp_run.peak_idx, p_wp_aos.peak_idx);
        assert_patch_bits_eq(
            pp_wp_run.as_ref().unwrap(),
            pp_wp_aos.as_ref().unwrap(),
            "with_prec.prec",
        );
        assert_eq!(
            pp_wp_run.as_ref().unwrap().peak_idx,
            pp_wp_aos.as_ref().unwrap().peak_idx
        );

        let seed_cycs = vec![1u32, 2, 3, 4];
        let p_seed_aos =
            read_patch_with_indices(&g_aos, &scans, &c, seed_cycs.clone(), s0, ns, 1000.0);
        let p_seed_run = read_patch_with_indices(&g_run, &run, &c, seed_cycs, s0, ns, 1000.0);
        let mut cache_aos = PatchCache::default();
        let mut cache_run = PatchCache::default();
        cache_aos.seed_from_patch(&p_seed_aos);
        cache_run.seed_from_patch(&p_seed_run);
        let mut p_cache_aos = Patch::default();
        let mut p_cache_run = Patch::default();
        cache_aos.read_patch_into(
            &g_aos,
            &scans,
            &c,
            &cycs,
            s0,
            ns,
            1000.0,
            true,
            &mut p_cache_aos,
        );
        cache_run.read_patch_into(
            &g_run,
            &run,
            &c,
            &cycs,
            s0,
            ns,
            1000.0,
            true,
            &mut p_cache_run,
        );
        assert_patch_bits_eq(&p_cache_run, &p_cache_aos, "cache.aos_vs_run");
        assert_eq!(p_cache_run.peak_idx, p_cache_aos.peak_idx);
        assert_patch_bits_eq(&p_cache_run, &p_aos, "cache.vs_direct");
        assert_eq!(p_cache_run.peak_idx, p_aos.peak_idx);

        let reqs = [
            PatchRequest {
                cand: &c,
                prec: Some(&prec),
                cycles: cycs.clone(),
                s0,
                ns,
            },
            PatchRequest {
                cand: &c,
                prec: None,
                cycles: vec![2, 3, 4, 5],
                s0,
                ns,
            },
        ];
        let batch_aos = read_patches_scan_major(&g_aos, &scans, &reqs, 1000.0, true);
        let batch_run = read_patches_scan_major(&g_run, &run, &reqs, 1000.0, true);
        assert_eq!(batch_run.len(), batch_aos.len());
        for (ri, ((ga, gp), (wa, wp))) in batch_run.iter().zip(&batch_aos).enumerate() {
            assert_patch_bits_eq(ga, wa, &format!("scan_major[{ri}].cand"));
            assert_eq!(ga.peak_idx, wa.peak_idx, "scan_major[{ri}].cand.peak_idx");
            match (gp, wp) {
                (Some(gp), Some(wp)) => {
                    assert_patch_bits_eq(gp, wp, &format!("scan_major[{ri}].prec"));
                    assert_eq!(gp.peak_idx, wp.peak_idx, "scan_major[{ri}].prec.peak_idx");
                }
                (None, None) => {}
                _ => panic!("scan_major[{ri}].prec presence mismatch"),
            }
        }

        let apex_idx = g_aos.scan(3, g_aos.nearest_step(c.centre)).unwrap();
        let rt0 = scans[apex_idx].rt_seconds;
        let (lo, hi) = (rt0 - 2.5, rt0 + 2.5);
        let mut sc_aos = DecideScratch::default();
        let mut tb_aos = CandTables::default();
        let mut sc_run = DecideScratch::default();
        let mut tb_run = CandTables::default();
        let mut p_at_aos = Patch::default();
        let mut d_at_aos = Decision::default();
        let mut p_at_run = Patch::default();
        let mut d_at_run = Decision::default();
        at_aos
            .at_into(
                &c,
                apex_idx,
                lo,
                hi,
                &mut sc_aos,
                &mut tb_aos,
                None,
                true,
                &mut p_at_aos,
                &mut d_at_aos,
            )
            .unwrap();
        at_run
            .at_into(
                &c,
                apex_idx,
                lo,
                hi,
                &mut sc_run,
                &mut tb_run,
                None,
                true,
                &mut p_at_run,
                &mut d_at_run,
            )
            .unwrap();
        assert_patch_bits_eq(&p_at_run, &p_at_aos, "at_into.no_cache");
        assert_eq!(p_at_run.peak_idx, p_at_aos.peak_idx);
        assert_decision_bits_eq(&d_at_run, &d_at_aos, "at_into.no_cache");
        assert_eq!(
            at_run.apex_scan(&c, &p_at_run, &d_at_run, 407.2),
            at_aos.apex_scan(&c, &p_at_aos, &d_at_aos, 407.2)
        );
        let (p_ws, d_ws) = at_aos
            .at_with_scratch(&c, apex_idx, lo, hi, &mut sc_aos, &mut tb_aos, None, true)
            .unwrap();
        assert_patch_bits_eq(&p_at_aos, &p_ws, "at_into.vs_at_with_scratch");
        assert_eq!(p_at_aos.peak_idx, p_ws.peak_idx);
        assert_decision_bits_eq(&d_at_aos, &d_ws, "at_into.vs_at_with_scratch");

        let mut cache_at_aos = PatchCache::default();
        let mut cache_at_run = PatchCache::default();
        cache_at_aos.seed_from_patch(&p_seed_aos);
        cache_at_run.seed_from_patch(&p_seed_run);
        at_aos
            .at_into(
                &c,
                apex_idx,
                lo,
                hi,
                &mut sc_aos,
                &mut tb_aos,
                Some(&mut cache_at_aos),
                true,
                &mut p_at_aos,
                &mut d_at_aos,
            )
            .unwrap();
        at_run
            .at_into(
                &c,
                apex_idx,
                lo,
                hi,
                &mut sc_run,
                &mut tb_run,
                Some(&mut cache_at_run),
                true,
                &mut p_at_run,
                &mut d_at_run,
            )
            .unwrap();
        assert_patch_bits_eq(&p_at_run, &p_at_aos, "at_into.cached");
        assert_eq!(p_at_run.peak_idx, p_at_aos.peak_idx);
        assert_decision_bits_eq(&d_at_run, &d_at_aos, "at_into.cached");

        let prof_want = profiles(&p_at_aos, d_at_aos.apex_ci);
        let mut prof_buf = Vec::with_capacity(prof_want.len() + 4);
        let prof_ptr = prof_buf.as_ptr();
        profiles_into(&p_at_run, d_at_run.apex_ci, &mut prof_buf);
        assert_slice_f64_bits(&prof_buf, &prof_want, "profiles_into");
        assert_eq!(prof_buf.as_ptr(), prof_ptr);
    }

    #[test]
    fn patch_cache_seed_from_patch_and_cross_candidate_clear() {
        let m = model();
        let (mut scans, cols) = sweep(6, 16);
        let c1 = CandQ1::new(
            &m,
            406.0,
            2,
            1.0,
            &[500.0, 600.0, 700.0],
            &[1, 1, 1],
            &[1.0, 0.7, 0.4],
            &|_| 1.0,
        );
        let c2 = CandQ1::new(
            &m,
            406.0,
            2,
            1.0,
            &[510.0, 610.0, 710.0],
            &[1, 1, 1],
            &[1.0, 0.7, 0.4],
            &|_| 1.0,
        );
        for (i, sc) in scans.iter_mut().enumerate() {
            let cyc = i / 16;
            let st = i % 16;
            sc.peaks = vec![
                Peak {
                    mz: 500.0,
                    intensity: (100 + cyc * 20 + st) as f32,
                },
                Peak {
                    mz: 510.0,
                    intensity: (500 + cyc * 20 + st) as f32,
                },
                Peak {
                    mz: 600.0,
                    intensity: (200 + cyc * 20 + st) as f32,
                },
                Peak {
                    mz: 610.0,
                    intensity: (600 + cyc * 20 + st) as f32,
                },
                Peak {
                    mz: 700.0,
                    intensity: (300 + cyc * 20 + st) as f32,
                },
                Peak {
                    mz: 710.0,
                    intensity: (700 + cyc * 20 + st) as f32,
                },
            ];
        }
        let g = Q1Grid::build(&scans, &cols).unwrap();
        let (s0, ns) = patch_steps(&g, &m, &c1);
        assert_eq!(patch_steps(&g, &m, &c2), (s0, ns));
        assert_eq!(c1.frags.len(), c2.frags.len());

        let seed_cycs = vec![1u32, 2, 3];
        let all_cycs = vec![0u32, 1, 2, 3, 4, 5];
        let p1_seed = read_patch_with_indices(&g, &scans, &c1, seed_cycs.clone(), s0, ns, 20.0);
        let p2_seed = read_patch_with_indices(&g, &scans, &c2, seed_cycs, s0, ns, 20.0);
        let p1_full = read_patch_with_indices(&g, &scans, &c1, all_cycs.clone(), s0, ns, 20.0);
        let p2_full = read_patch_with_indices(&g, &scans, &c2, all_cycs.clone(), s0, ns, 20.0);

        // Sentinel intensities on cycles 1..=3 prove seeded cycles are served from the pool.
        let mut scans_sentinel = scans.clone();
        for (i, sc) in scans_sentinel.iter_mut().enumerate() {
            let cyc = i / 16;
            if (1..=3).contains(&cyc) {
                for pk in &mut sc.peaks {
                    pk.intensity = 999_999.0;
                }
            }
        }
        let mut cache = PatchCache::default();
        let mut out = Patch::default();
        cache.seed_from_patch(&p1_seed);
        cache.read_patch_into(
            &g,
            &scans_sentinel,
            &c1,
            &[0, 1, 2, 3, 4],
            s0,
            ns,
            20.0,
            true,
            &mut out,
        );
        for f in 0..c1.frags.len() {
            for si in 0..ns {
                for ci in 1..=3usize {
                    assert_eq!(
                        out.get(f, ci, si).to_bits(),
                        p1_seed.get(f, ci - 1, si).to_bits(),
                        "seeded hit mismatch f={f} ci={ci} si={si}"
                    );
                    assert_eq!(
                        out.peak_index(f, ci, si),
                        p1_seed.peak_index(f, ci - 1, si),
                        "seeded peak_idx mismatch f={f} ci={ci} si={si}"
                    );
                }
                for ci in [0usize, 4] {
                    assert_eq!(
                        out.get(f, ci, si).to_bits(),
                        p1_full.get(f, ci, si).to_bits(),
                        "uncached miss mismatch f={f} ci={ci} si={si}"
                    );
                    assert_eq!(
                        out.peak_index(f, ci, si),
                        p1_full.peak_index(f, ci, si),
                        "uncached miss peak_idx mismatch f={f} ci={ci} si={si}"
                    );
                }
            }
        }

        // Re-seeding with c2 (identical s0, ns, nf, record_indices) must clear c1 completely.
        cache.seed_from_patch(&p2_seed);
        cache.read_patch_into(&g, &scans, &c2, &all_cycs, s0, ns, 20.0, true, &mut out);
        assert_patch_bits_eq(&out, &p2_full, "reseed_c2");
        assert_eq!(out.peak_idx, p2_full.peak_idx);

        // Switching back to c1 after clear() (identical s0, ns, nf) must have zero c2 leakage.
        cache.clear();
        cache.read_patch_into(&g, &scans, &c1, &all_cycs, s0, ns, 20.0, true, &mut out);
        assert_patch_bits_eq(&out, &p1_full, "clear_then_c1");
        assert_eq!(out.peak_idx, p1_full.peak_idx);

        // Seeding without indices invalidates prior indexed pool cleanly.
        let p2_plain_seed = read_patch(&g, &scans, &c2, vec![1, 2, 3], s0, ns, 20.0);
        cache.seed_from_patch(&p2_plain_seed);
        cache.read_patch_into(&g, &scans, &c2, &all_cycs, s0, ns, 20.0, true, &mut out);
        assert_patch_bits_eq(&out, &p2_full, "plain_seed_then_indexed_c2");
        assert_eq!(out.peak_idx, p2_full.peak_idx);

        // Seeding an empty patch unconditionally clears prior entries.
        cache.seed_from_patch(&Patch::default());
        cache.read_patch_into(&g, &scans, &c1, &all_cycs, s0, ns, 20.0, true, &mut out);
        assert_patch_bits_eq(&out, &p1_full, "empty_seed_then_c1");
        assert_eq!(out.peak_idx, p1_full.peak_idx);
    }
}
