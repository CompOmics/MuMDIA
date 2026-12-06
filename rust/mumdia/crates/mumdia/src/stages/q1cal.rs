//! Q1 calibration of scanning-quadrupole spectra (`rt_im_train.q1_calibrate`).
//!
//! In a SCIEX ZT Scan DIA run every MS2 spectrum is one step of a quadrupole sweeping the
//! precursor range once a cycle, and a precursor is transmitted through the few consecutive
//! steps whose window covers it. Where in the sweep a precursor shows up says where the
//! quadrupole's window really is relative to the target the file records for each step, how
//! wide it is and how soft its edges are. This module measures that on the confident seed
//! PSMs, before extract, and writes it to `cal.json` (`q1_calibration`). Extract places each
//! candidate's Q1 window with it for the per-fragment decision (`extract.q1_fragments`,
//! `stages::q1frag`) and the Q1-deconvolved evidence (`stages::q1dec`), and the features stage
//! reads the decision tolerances learned here. A run with too few profiles to fit (a blank, a
//! failed injection) gets the nominal window below instead (`status: "nominal"`).
//!
//! For each anchor (a target seed PSM with `spectrum_q` under the anchor cut) and each of
//! its strongest library fragments, the matched intensity (the nearest peak within the
//! fragment tolerance of the offset-corrected fragment m/z, the seed's own rule) is read in
//! every step whose target lies within two half-widths of the precursor m/z, in the cycle
//! of the seed scan and the cycles either side, and summed per step over those cycles: the
//! fragment's Q1 profile. Its intensity-weighted centroid over the step targets is the
//! fragment's observed Q1 centre.
//!
//! The expected profile is the quadrupole's transmission summed over the precursor's
//! isotopes, each weighted by its Poisson-averagine abundance
//! (`mumdia_core::constants::averagine_isotopes`) times the chance that the fragment stays
//! monoisotopic when that isotope is transmitted, `(1 - f)^i` with `f` the fragment's share
//! of the precursor mass: a heavy isotope in the fragment moves it off the m/z matched
//! here. The transmission of a step with target `t` is a window centred at `t + delta`,
//! whole within `h - e/2` of the centre and falling linearly to nothing at `h + e/2` (a
//! box of `2h` convolved with a box of `e`, which is the window swept over one step when
//! `e` is the step). The nominal model is `delta = 0`, `h` the half-width as read
//! (`convert.isolation_half_width`) and `e` one step.
//!
//! The residual of a profile is its observed minus its expected centroid, in steps. A
//! window centred `delta` above its target shows a precursor `delta` early in the sweep, so
//! the offset is fitted to `delta - residual`: an additive model of robust LOESS terms
//! (backfitting, two rounds of two passes), always of the precursor m/z, and of the
//! fragment m/z (what a fragment's transit from the quadrupole to the detector depends on)
//! and the retention time, each kept when it narrows the profiles' residual spread by at
//! least 2%. `h` and `e` are fitted by least squares of the normalised profiles against
//! the model with a per-profile scale and floor (the random matches of a 20 ppm tolerance
//! in every step), on a grid; the offset is fitted under the nominal shape, the shape under
//! that offset and the offset again under the fitted shape. The nominal shape also scores
//! the three readings of the target, the window's centre (`delta = 0`), its lower edge
//! (`delta = +h`) and its upper edge (`delta = -h`), and `target_marks` names the one of
//! least squares.
//!
//! Measured on a ZenoTOF 8600 K562 run (25,305 anchors, 151,789 profiles, docs/08, section
//! 4h): the target is the window's centre (sum of squares 162 against 745 and 765 for the
//! edges); the residual median moved from -0.108 to +0.003 steps and the MAD from 0.188 to
//! 0.158 steps; the offset falls from +0.24 m/z at 395 m/z to -0.06 m/z at 900 m/z; and the
//! window is wider and softer than 3.8 m/z: whole within 0.57 m/z of its centre, nothing
//! beyond 4.56 m/z (h 2.57, e 4.00 m/z).
//!
//! Under `extract.q1_fragments` the calibration also learns the per-fragment decision
//! tolerances (`stages::q1frag::learn`) from the same anchors' RT x step patches of every
//! library fragment, read with the window it just fitted, and adds them to the block as
//! `fragment_decision`; extract decides with them.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use mumdia_core::config::interp_held;
use mumdia_core::constants::ISOTOPE_SPACING;
use mumdia_io::table::TableFile;
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

use crate::calibrate::{percentile, Loess, MAD_TO_SIGMA};
use crate::stages::extract::{Q1_MAX_STEP, Q1_MIN_OVERLAP, Q1_MIN_WINDOWS};
use crate::stages::q1dec;
use crate::stages::q1frag;
#[cfg(test)]
use crate::stages::q1frag::transmission;
use crate::stages::q1frag::{profile_sse, step_key};

/// Strongest library fragments read per anchor.
const FRAGMENTS: usize = 6;
/// Cycles read either side of the seed scan's cycle.
const CYCLES_EACH_SIDE: u32 = 2;
/// Steps read around a precursor: targets within this many half-widths of its m/z.
const RANGE_HALF_WIDTHS: f64 = 2.0;
/// Fewest profiles a calibration is fitted from.
const MIN_PROFILES: usize = 200;
/// Most anchors read: the best by seed score above it.
const MAX_ANCHORS: usize = 50_000;
/// Most profiles the width and edge fit reads (every k-th above it).
const FIT_PROFILES: usize = 20_000;
/// Points of each offset grid.
const GRID: usize = 20;
/// LOESS span and robustness iterations of the offset fit.
const SPAN: f64 = 0.3;
const ROBUST_ITERS: usize = 2;
/// A further offset term (fragment m/z, retention time) is kept when it reduces the
/// profiles' residual spread by this share.
const TERM_GAIN: f64 = 0.02;
/// Most profiles each LOESS of the offset reads (every k-th above it).
const LOESS_PROFILES: usize = 20_000;
/// Most anchors the fragment-decision tolerances are learned from (every k-th above it).
const LEARN_ANCHORS: usize = 20_000;

/// The inputs of [`run`].
pub struct Q1CalParams<'a> {
    pub seed_psms: &'a str,
    /// `spectra_ms2.parquet` of the run (v3 records the sweep; v1 is read off its targets).
    pub ms2: &'a str,
    pub library_fragments: &'a str,
    /// The seed's `masscal.json` (fragment offset and tolerance), when it exists.
    pub mass_cal: Option<&'a str>,
    /// The anchor cut on `spectrum_q` (`rt_im_train.q_train`, relaxed by the anchor plan).
    pub q_max: f64,
    /// The fragment tolerance without a mass calibration (`extract.frag_tol_ppm`).
    pub frag_tol_fallback_ppm: f64,
    /// The run's `cal.json`, which gains `q1_calibration`.
    pub out_cal: &'a str,
    /// Also learn the per-fragment decision tolerances (`extract.q1_fragments`) and add
    /// them as `fragment_decision`.
    pub fragment_decision: bool,
    /// Also learn the tolerance of the Q1-deconvolved evidence (`features.q1_deconvolved`,
    /// `stages::q1dec`) and add it as `deconvolution`.
    pub deconvolution: bool,
}

/// The Q1 sweep of a run's MS2 spectra, in file (acquisition) order.
struct Sweep {
    scan_index: Vec<u32>,
    target: Vec<f64>,
    /// First row of every cycle, and the row count last.
    cycle_start: Vec<usize>,
    row_cycle: Vec<u32>,
    step_mz: f64,
    half_width: f64,
    /// Whether the cycles came from spectra_ms2 v3 rather than from the targets.
    recorded: bool,
    /// The steps: the distinct targets (1e-4 m/z) ascending, and every row's step (the rank
    /// of its target, which spectra_ms2 v3 records on a regular sweep).
    step_target: Vec<f64>,
    row_step: Vec<u32>,
}

impl Sweep {
    fn n_cycles(&self) -> usize {
        self.cycle_start.len().saturating_sub(1)
    }

    /// The rows of cycle `c` whose target lies within `r` of `pm` (targets ascend within a
    /// cycle).
    fn rows_near(&self, c: usize, pm: f64, r: f64) -> std::ops::Range<usize> {
        let (a, b) = (self.cycle_start[c], self.cycle_start[c + 1]);
        let t = &self.target[a..b];
        let lo = t.partition_point(|&x| x < pm - r);
        let hi = t.partition_point(|&x| x <= pm + r);
        a + lo..a + hi
    }
}

/// The first row of every cycle (and the row count last) and every row's cycle as its
/// ordinal `0..n_cycles`, from the recorded ids `recorded` in file order. Every table of this
/// module is indexed by the ordinal, so ids that do not start at 0 or skip a number (a table
/// subset by hand; convert writes neither) read the right rows instead of another cycle's or
/// past the end. Refused when an id falls back or a cycle's targets do not rise.
fn cycle_ordinals(recorded: &[u32], target: &[f64]) -> Result<(Vec<usize>, Vec<u32>), String> {
    let mut cycle_start = Vec::new();
    let mut ordinal = Vec::with_capacity(recorded.len());
    for (i, &c) in recorded.iter().enumerate() {
        if i == 0 || c != recorded[i - 1] {
            if i > 0 && c < recorded[i - 1] {
                return Err(format!("q1_cycle falls back at row {i}"));
            }
            cycle_start.push(i);
        } else if target[i] <= target[i - 1] {
            return Err(format!(
                "the targets of cycle {c} do not rise at row {i}, so the rows are not one \
                 upward sweep"
            ));
        }
        ordinal.push(cycle_start.len() as u32 - 1);
    }
    cycle_start.push(recorded.len());
    Ok((cycle_start, ordinal))
}

/// The sweep of `ms2`: the cycles spectra_ms2 v3 recorded, or, on v1, the same rule convert
/// records them with (a cycle starts where the target does not rise). Refused when the
/// windows are not a scanning quadrupole's, or the spectra carry 1/K0.
fn read_sweep(ms2: &str) -> Result<Sweep> {
    let t = TableFile::open(ms2).with_context(|| format!("q1-calibrate: reading {ms2}"))?;
    if t.has_column("im") {
        anyhow::bail!(
            "rt_im_train.q1_calibrate calibrates a scanning quadrupole, and {ms2} carries 1/K0 \
             (diaPASEF); unset it for these spectra"
        );
    }
    let scan_index = t.u32("scan_index")?;
    let target = t.f64("window_target")?;
    let lo = t.f64("window_lower")?;
    let hi = t.f64("window_upper")?;
    let recorded = t.has_column("q1_cycle");
    let row_cycle: Vec<u32> = if recorded {
        t.u32("q1_cycle")?
    } else {
        let mut c = 0u32;
        let mut out = Vec::with_capacity(target.len());
        for (i, &x) in target.iter().enumerate() {
            if i > 0 && x <= target[i - 1] {
                c += 1;
            }
            out.push(c);
        }
        out
    };
    let (cycle_start, row_cycle) = cycle_ordinals(&row_cycle, &target)
        .map_err(|e| anyhow::anyhow!("q1-calibrate: {ms2}: {e}"))?;
    let mut d: Vec<f64> = target.iter().map(|x| (x * 1e4).round() / 1e4).collect();
    d.sort_by(f64::total_cmp);
    d.dedup();
    let steps: Vec<f64> = d.windows(2).map(|w| w[1] - w[0]).collect();
    let step_mz = if steps.is_empty() {
        0.0
    } else {
        percentile(&steps, 0.5)
    };
    let widths: Vec<f64> = lo.iter().zip(&hi).map(|(a, b)| b - a).collect();
    let width = percentile(&widths, 0.5);
    if d.len() < Q1_MIN_WINDOWS
        || !(step_mz > 0.0 && step_mz < Q1_MAX_STEP)
        || width < Q1_MIN_OVERLAP * step_mz
    {
        anyhow::bail!(
            "rt_im_train.q1_calibrate calibrates a scanning quadrupole (SCIEX ZT Scan DIA read \
             with convert.isolation_half_width): at least {Q1_MIN_WINDOWS} overlapping \
             isolation windows whose targets step less than {Q1_MAX_STEP} m/z. {ms2} has {} \
             distinct targets, a median step of {step_mz:.4} m/z and a median width of \
             {width:.4} m/z; unset it for these spectra",
            d.len()
        );
    }
    let keys: Vec<i64> = d.iter().map(|&x| step_key(x)).collect();
    let row_step: Vec<u32> = target
        .iter()
        .map(|&x| keys.partition_point(|&k| k < step_key(x)) as u32)
        .collect();
    Ok(Sweep {
        scan_index,
        target,
        cycle_start,
        row_cycle,
        step_mz,
        half_width: 0.5 * width,
        recorded,
        step_target: d,
        row_step,
    })
}

/// One anchor: its candidate, precursor m/z, charge, retention time and seed scan's cycle.
#[derive(Clone, Copy, Debug)]
struct Anchor {
    cid: u32,
    pm: f64,
    z: i32,
    rt: f64,
    c0: u32,
}

/// The seed PSMs `keep` accepts (by label and `spectrum_q`) whose seed scan is in the sweep,
/// with a finite precursor m/z and a charge: one per candidate (its best score), ordered by
/// candidate, with that score.
fn read_best(
    seed: &str,
    sweep: &Sweep,
    keep: impl Fn(&str, f64) -> bool,
) -> Result<Vec<(f64, Anchor)>> {
    let t = TableFile::open(seed)?;
    let label = t.str("label")?;
    let q = t.f64("spectrum_q")?;
    let cid = t.u32("candidate_id")?;
    let pm = t.f64("precursor_mz")?;
    let z = t.i32("charge")?;
    let rt = t.f64("observed_rt")?;
    let scan = t.u32("scan_index")?;
    let score = t.f64("score")?;
    let sorted = sweep.scan_index.windows(2).all(|w| w[0] < w[1]);
    let row_of = |s: u32| -> Option<usize> {
        if sorted {
            sweep.scan_index.binary_search(&s).ok()
        } else {
            sweep.scan_index.iter().position(|&x| x == s)
        }
    };
    let mut best: BTreeMap<u32, (f64, Anchor)> = BTreeMap::new();
    for i in 0..t.nrows {
        // A score that is not a number would replace a candidate's best (no comparison with
        // it holds), and a retention time that is not one has no offset.
        if !keep(label[i].as_str(), q[i])
            || !pm[i].is_finite()
            || z[i] <= 0
            || !score[i].is_finite()
            || !rt[i].is_finite()
        {
            continue;
        }
        let Some(row) = row_of(scan[i]) else {
            continue;
        };
        let a = Anchor {
            cid: cid[i],
            pm: pm[i],
            z: z[i],
            rt: rt[i],
            c0: sweep.row_cycle[row],
        };
        match best.get(&cid[i]) {
            Some((s, _)) if *s >= score[i] => {}
            _ => {
                best.insert(cid[i], (score[i], a));
            }
        }
    }
    Ok(best.into_values().collect())
}

/// The confident target seed PSMs whose seed scan is in the sweep, one per candidate, the
/// best `MAX_ANCHORS` by score, ordered by candidate.
fn read_anchors(seed: &str, sweep: &Sweep, q_max: f64) -> Result<Vec<Anchor>> {
    // A NaN q fails `q < q_max`.
    let mut v = read_best(seed, sweep, |label, q| label == "target" && q < q_max)?;
    if v.len() > MAX_ANCHORS {
        v.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.0, b.0).then(a.1.cid.cmp(&b.1.cid)));
        v.truncate(MAX_ANCHORS);
        v.sort_by_key(|a| a.1.cid);
    }
    Ok(v.into_iter().map(|(_, a)| a).collect())
}

/// Decoy seed PSMs whose seed scan is in the sweep, one per candidate (its best scan), at
/// most `max` (every k-th by candidate), ordered by candidate: the null the Q1-deconvolution
/// tolerance is learned against.
fn read_decoys(seed: &str, sweep: &Sweep, max: usize) -> Result<Vec<Anchor>> {
    let v: Vec<Anchor> = read_best(seed, sweep, |label, _| label == "decoy")?
        .into_iter()
        .map(|(_, a)| a)
        .collect();
    let k = v.len().div_ceil(max.max(1)).max(1);
    Ok(v.into_iter().step_by(k).collect())
}

/// One library fragment of an anchor: its m/z and charge.
#[derive(Clone, Copy, Debug)]
struct Frag {
    mz: f64,
    z: i32,
}

/// The `FRAGMENTS` strongest library fragments of every anchor (by predicted intensity, the
/// earlier row on a tie), with the charge from the name as extract reads it.
fn read_fragments(path: &str, anchors: &[Anchor]) -> Result<Vec<Vec<Frag>>> {
    Ok(read_all_fragments(path, anchors)?
        .into_iter()
        .map(|mut v| {
            v.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.1, b.1));
            v.truncate(FRAGMENTS);
            v.into_iter().map(|(mz, _, z)| Frag { mz, z }).collect()
        })
        .collect())
}

/// One fragment's Q1 profile: the anchor, the fragment's m/z and isotope weights and the
/// summed matched intensity at each of the anchor's step targets.
struct Profile {
    anchor: u32,
    fmz: f64,
    weights: Vec<f64>,
    y: Vec<f64>,
}

/// Read every anchor's fragment profiles from the MS2 spectra: per anchor, the steps
/// within `RANGE_HALF_WIDTHS` half-widths of its m/z in the cycles around its seed scan.
/// Returns the anchors' step targets and the profiles with signal in at least two steps.
fn read_profiles(
    ms2: &str,
    sweep: &Sweep,
    anchors: &[Anchor],
    frags: &[Vec<Frag>],
    factor: &dyn Fn(f64) -> f64,
    tol_ppm: f64,
) -> Result<(Vec<Vec<f64>>, Vec<Profile>)> {
    let r = RANGE_HALF_WIDTHS * sweep.half_width;
    let n_cycles = sweep.n_cycles();
    // The rows each anchor reads, and the anchor's step targets (keyed at 1e-4 m/z).
    let mut requests: Vec<(u32, u32)> = Vec::new(); // (row, anchor)
    let mut step_keys: Vec<Vec<(i64, f64)>> = vec![Vec::new(); anchors.len()];
    for (ai, a) in anchors.iter().enumerate() {
        if frags[ai].is_empty() {
            continue;
        }
        let lo = a.c0.saturating_sub(CYCLES_EACH_SIDE) as usize;
        let hi = (a.c0 + CYCLES_EACH_SIDE) as usize;
        let mut keys: BTreeMap<i64, f64> = BTreeMap::new();
        for c in lo..=hi.min(n_cycles.saturating_sub(1)) {
            for row in sweep.rows_near(c, a.pm, r) {
                requests.push((row as u32, ai as u32));
                let t = sweep.target[row];
                keys.entry((t * 1e4).round() as i64).or_insert(t);
            }
        }
        step_keys[ai] = keys.into_iter().collect();
    }
    requests.sort_unstable();
    // Fragment targets, offset-corrected once.
    let targets: Vec<Vec<f64>> = frags
        .iter()
        .map(|fs| fs.iter().map(|f| f.mz * factor(f.mz)).collect())
        .collect();
    let all = gather(ms2, &requests, &targets, tol_ppm)?;
    let step_t: Vec<Vec<f64>> = step_keys
        .iter()
        .map(|v| v.iter().map(|&(_, t)| t).collect())
        .collect();
    let mut profiles = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let (ai, fi) = (all[i].0, all[i].1);
        let keys = &step_keys[ai as usize];
        let mut y = vec![0.0f64; keys.len()];
        while i < all.len() && all[i].0 == ai && all[i].1 == fi {
            let key = (sweep.target[all[i].2 as usize] * 1e4).round() as i64;
            if let Ok(s) = keys.binary_search_by_key(&key, |&(k, _)| k) {
                y[s] += all[i].3;
            }
            i += 1;
        }
        if y.iter().filter(|&&v| v > 0.0).count() < 2 {
            continue;
        }
        let a = &anchors[ai as usize];
        let f = frags[ai as usize][fi as usize];
        profiles.push(Profile {
            anchor: ai,
            fmz: f.mz,
            weights: isotope_weights(a, f),
            y,
        });
    }
    Ok((step_t, profiles))
}

/// The precursor isotopes' weights for a fragment ([`q1frag::isotope_weights`]).
fn isotope_weights(a: &Anchor, f: Frag) -> Vec<f64> {
    q1frag::isotope_weights(a.pm, a.z, f.mz, f.z)
}

/// The expected profile over the step targets `t` of a precursor of m/z `pm` and charge
/// `z` whose isotopes carry `w`, windows centred `delta` above their targets.
fn expected(t: &[f64], pm: f64, z: i32, w: &[f64], delta: f64, h: f64, e: f64) -> Vec<f64> {
    let sp = ISOTOPE_SPACING / z as f64;
    t.iter()
        .map(|&tk| {
            w.iter()
                .enumerate()
                .map(|(i, wi)| wi * q1frag::transmission(pm + i as f64 * sp - (tk + delta), h, e))
                .sum()
        })
        .collect()
}

/// The intensity-weighted centroid of `y` over `t`.
fn centroid(y: &[f64], t: &[f64]) -> Option<f64> {
    let s: f64 = y.iter().sum();
    (s > 0.0).then(|| y.iter().zip(t).map(|(a, b)| a * b).sum::<f64>() / s)
}

/// A variable the window-centre offset can depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Term {
    /// The precursor m/z (always in the model).
    PrecursorMz,
    /// The fragment m/z: what the fragment's transit from the quadrupole to the detector
    /// depends on.
    FragmentMz,
    /// The retention time.
    Rt,
}

impl Term {
    fn name(self) -> &'static str {
        match self {
            Term::PrecursorMz => "precursor_mz",
            Term::FragmentMz => "fragment_mz",
            Term::Rt => "rt",
        }
    }
}

/// The window-centre offset model (m/z): a sum of smooth terms, each a grid over its
/// variable, linearly interpolated and held at its ends. The first term carries the level;
/// the others are centred on the profiles.
#[derive(Clone, Debug, Default)]
struct Offset {
    terms: Vec<(Term, Vec<f64>, Vec<f64>)>,
}

impl Offset {
    fn at(&self, a: &Anchor, p: &Profile) -> f64 {
        self.terms
            .iter()
            .map(|(t, g, v)| interp_held(g, v, var(*t, a, p)))
            .sum()
    }
}

/// The value of `t` for profile `p` of anchor `a`.
fn var(t: Term, a: &Anchor, p: &Profile) -> f64 {
    match t {
        Term::PrecursorMz => a.pm,
        Term::FragmentMz => p.fmz,
        Term::Rt => a.rt,
    }
}

/// `f` sampled on `GRID` points over `[lo, hi]`.
fn sample(f: &Loess, lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let g: Vec<f64> = (0..GRID)
        .map(|k| lo + (hi - lo) * k as f64 / (GRID - 1) as f64)
        .collect();
    let v = g.iter().map(|&x| f.predict(x)).collect();
    (g, v)
}

/// Median, median absolute deviation, robust standard deviation (1.4826 MAD), quartiles,
/// 5th and 95th percentile and count of `v`.
fn dist(v: &[f64]) -> serde_json::Value {
    if v.is_empty() {
        return json!({"n": 0});
    }
    let med = percentile(v, 0.5);
    let dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    json!({
        "n": v.len(),
        "median": med,
        "mad": percentile(&dev, 0.5),
        "sd": MAD_TO_SIGMA * percentile(&dev, 0.5),
        "p05": percentile(v, 0.05),
        "p25": percentile(v, 0.25),
        "p75": percentile(v, 0.75),
        "p95": percentile(v, 0.95),
    })
}

/// The robust standard deviation of `v`.
fn robust_sd(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let med = percentile(v, 0.5);
    let dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    MAD_TO_SIGMA * percentile(&dev, 0.5)
}

/// The window model a residual is computed under: an offset (m/z) per profile, the
/// half-width and the edge width.
type OffsetFn<'a> = &'a (dyn Fn(&Anchor, &Profile) -> f64 + Sync);

/// Everything the fit reads: the anchors, their step targets and the profiles.
struct Data<'a> {
    anchors: &'a [Anchor],
    step_t: &'a [Vec<f64>],
    profiles: &'a [Profile],
}

impl Data<'_> {
    /// Each profile's residual (observed minus expected centroid, m/z) under the model.
    fn residuals(&self, off: OffsetFn, h: f64, e: f64) -> Vec<Option<f64>> {
        self.profiles
            .par_iter()
            .map(|p| {
                let a = &self.anchors[p.anchor as usize];
                let t = &self.step_t[p.anchor as usize];
                let ex = expected(t, a.pm, a.z, &p.weights, off(a, p), h, e);
                Some(centroid(&p.y, t)? - centroid(&ex, t)?)
            })
            .collect()
    }

    /// The summed profile SSE of the model over every `k`-th profile.
    fn sse(&self, off: OffsetFn, h: f64, e: f64, k: usize) -> f64 {
        let parts: Vec<f64> = self
            .profiles
            .par_iter()
            .step_by(k.max(1))
            .map(|p| {
                let a = &self.anchors[p.anchor as usize];
                let t = &self.step_t[p.anchor as usize];
                profile_sse(&p.y, &expected(t, a.pm, a.z, &p.weights, off(a, p), h, e))
            })
            .collect();
        parts.iter().sum()
    }

    /// The robust standard deviation of the residuals (m/z) under the model.
    fn spread(&self, off: &Offset, h: f64, e: f64) -> f64 {
        let r: Vec<f64> = self
            .residuals(&|a, p| off.at(a, p), h, e)
            .into_iter()
            .flatten()
            .collect();
        robust_sd(&r)
    }

    /// The offset with the terms `terms`, fitted by backfitting robust LOESS terms to what
    /// the windows must move by (`delta - residual`, since a window centred `delta` above
    /// its target shows a precursor `delta` early), from `start`, over two rounds of two
    /// passes. Each LOESS reads every `k`-th profile.
    fn fit_offset(&self, terms: &[Term], start: &Offset, h: f64, e: f64) -> Offset {
        let k = self.profiles.len().div_ceil(LOESS_PROFILES).max(1);
        let mut off = Offset {
            terms: terms
                .iter()
                .map(|&t| {
                    start.terms.iter().find(|x| x.0 == t).cloned().unwrap_or((
                        t,
                        Vec::new(),
                        Vec::new(),
                    ))
                })
                .collect(),
        };
        for _ in 0..2 {
            let r = self.residuals(&|a, p| off.at(a, p), h, e);
            // The subsample, in profile order: its variables and the target offset.
            let rows: Vec<(usize, f64)> = r
                .iter()
                .enumerate()
                .step_by(k)
                .filter_map(|(i, x)| x.map(|v| (i, v)))
                .collect();
            let at = |i: usize| -> (&Anchor, &Profile) {
                let p = &self.profiles[i];
                (&self.anchors[p.anchor as usize], p)
            };
            let target: Vec<f64> = rows
                .iter()
                .map(|&(i, v)| {
                    let (a, p) = at(i);
                    off.at(a, p) - v
                })
                .collect();
            for _ in 0..2 {
                for ti in 0..off.terms.len() {
                    let t = off.terms[ti].0;
                    let xs: Vec<f64> = rows
                        .iter()
                        .map(|&(i, _)| {
                            let (a, p) = at(i);
                            var(t, a, p)
                        })
                        .collect();
                    let ys: Vec<f64> = rows
                        .iter()
                        .zip(&target)
                        .map(|(&(i, _), &y)| {
                            let (a, p) = at(i);
                            let others: f64 = off
                                .terms
                                .iter()
                                .enumerate()
                                .filter(|(j, _)| *j != ti)
                                .map(|(_, (tt, g, v))| interp_held(g, v, var(*tt, a, p)))
                                .sum();
                            y - others
                        })
                        .collect();
                    let (g, mut v) = smooth(&xs, &ys);
                    if ti > 0 {
                        let mean = xs.iter().map(|&x| interp_held(&g, &v, x)).sum::<f64>()
                            / xs.len().max(1) as f64;
                        for x in v.iter_mut() {
                            *x -= mean;
                        }
                    }
                    off.terms[ti] = (t, g, v);
                }
            }
        }
        off
    }

    /// The precursor-m/z offset, then each further term kept when it narrows the residuals
    /// by at least `TERM_GAIN`: fragment m/z, then retention time.
    fn select_offset(&self, start: &Offset, h: f64, e: f64) -> (Offset, Vec<(Term, f64)>) {
        let mut terms = vec![Term::PrecursorMz];
        let mut off = self.fit_offset(&terms, start, h, e);
        let mut sd = self.spread(&off, h, e);
        let mut trail = vec![(Term::PrecursorMz, sd)];
        for t in [Term::FragmentMz, Term::Rt] {
            let mut with = terms.clone();
            with.push(t);
            let cand = self.fit_offset(&with, &off, h, e);
            let sd_c = self.spread(&cand, h, e);
            trail.push((t, sd_c));
            if sd_c < (1.0 - TERM_GAIN) * sd {
                terms = with;
                off = cand;
                sd = sd_c;
            }
        }
        (off, trail)
    }

    /// The half-width and edge width of least SSE under `off`: a grid of half-widths from
    /// half to twice the one as read and edges from 0 to six steps, refined around the best.
    fn fit_shape(&self, off: &Offset, hw: f64, step: f64) -> (f64, f64, f64) {
        let k = self.profiles.len().div_ceil(FIT_PROFILES);
        let o = |a: &Anchor, p: &Profile| off.at(a, p);
        let mut best = (f64::INFINITY, hw, step);
        for i in 0..=30 {
            let h = hw * (0.5 + 0.05 * i as f64);
            for j in 0..=24 {
                let e = step * 0.25 * j as f64;
                if e > 2.0 * h {
                    continue;
                }
                let v = self.sse(&o, h, e, k);
                if v < best.0 {
                    best = (v, h, e);
                }
            }
        }
        let (_, h0, e0) = best;
        for i in -5..=5 {
            for j in -5..=5 {
                let h = h0 + 0.01 * hw * i as f64;
                let e = (e0 + 0.05 * step * j as f64).max(0.0);
                if h <= 0.0 || e > 2.0 * h {
                    continue;
                }
                let v = self.sse(&o, h, e, k);
                if v < best.0 {
                    best = (v, h, e);
                }
            }
        }
        best
    }
}

/// A robust LOESS of `ys` on `xs`, sampled on a grid over their range; an empty grid (an
/// offset of 0 everywhere) without points, which have no range to sample.
fn smooth(xs: &[f64], ys: &[f64]) -> (Vec<f64>, Vec<f64>) {
    if xs.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let f = Loess::fit_robust(xs, ys, SPAN, 200, ROBUST_ITERS);
    let (lo, hi) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    sample(&f, lo, hi)
}

/// The median residual (steps) of the profiles in each octile of `key`.
fn by_octile(
    d: &Data,
    r: &[Option<f64>],
    step: f64,
    key: impl Fn(&Anchor, &Profile) -> f64,
) -> serde_json::Value {
    let mut v: Vec<(f64, f64)> = d
        .profiles
        .iter()
        .zip(r)
        .filter_map(|(p, x)| x.map(|x| (key(&d.anchors[p.anchor as usize], p), x / step)))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = v.len();
    (0..8)
        .map(|b| {
            let s = &v[b * n / 8..(b + 1) * n / 8];
            let r: Vec<f64> = s.iter().map(|x| x.1).collect();
            json!({
                "lo": s.first().map(|x| x.0),
                "hi": s.last().map(|x| x.0),
                "median_residual_steps": percentile(&r, 0.5),
            })
        })
        .collect::<Vec<_>>()
        .into()
}

/// Fit the calibration on the profiles; the `q1_calibration` block of `cal.json`.
///
/// The offset is fitted under the nominal shape, the shape under that offset, and the
/// offset again under the fitted shape. The three readings of the target are scored under
/// the nominal shape.
fn fit(sweep: &Sweep, d: &Data) -> serde_json::Value {
    let step = sweep.step_mz;
    let hw = sweep.half_width;
    let steps = |v: &[Option<f64>]| -> Vec<f64> { v.iter().flatten().map(|x| x / step).collect() };
    let zero = |_: &Anchor, _: &Profile| 0.0;
    let r_nom = d.residuals(&zero, hw, step);
    let (off1, _) = d.select_offset(&Offset::default(), hw, step);
    let (_, h, e) = d.fit_shape(&off1, hw, step);
    let (off, trail) = d.select_offset(&off1, h, e);
    let (sse_fit, h, e) = d.fit_shape(&off, hw, step);
    let offf = |a: &Anchor, p: &Profile| off.at(a, p);
    let r_cal = d.residuals(&offf, h, e);
    let k = d.profiles.len().div_ceil(FIT_PROFILES);
    let hyp = |delta: f64| {
        let r = d.residuals(&|_: &Anchor, _: &Profile| delta, hw, step);
        json!({
            "sse": d.sse(&|_: &Anchor, _: &Profile| delta, hw, step, k),
            "median_residual_steps": percentile(&steps(&r), 0.5),
        })
    };
    let hyps = [
        ("centre", hyp(0.0)),
        ("lower_edge", hyp(hw)),
        ("upper_edge", hyp(-hw)),
    ];
    let sse_of = |v: &serde_json::Value| v["sse"].as_f64().unwrap_or(f64::INFINITY);
    let marks = hyps
        .iter()
        .min_by(|a, b| sse_of(&a.1).total_cmp(&sse_of(&b.1)))
        .map(|x| x.0)
        .unwrap_or("centre");
    let per_profile: Vec<f64> = d
        .profiles
        .iter()
        .map(|p| off.at(&d.anchors[p.anchor as usize], p))
        .collect();
    let med_off = percentile(&per_profile, 0.5);
    let (r_nom_s, r_cal_s) = (steps(&r_nom), steps(&r_cal));
    let used: Vec<&str> = off.terms.iter().map(|t| t.0.name()).collect();
    info!(
        profiles = d.profiles.len(),
        anchors = d.anchors.len(),
        target_marks = marks,
        offset_median_mz = med_off,
        offset_median_steps = med_off / step,
        offset_terms = %used.join("+"),
        half_width_mz = h,
        edge_width_mz = e,
        nominal_median_steps = percentile(&r_nom_s, 0.5),
        nominal_sd_steps = robust_sd(&r_nom_s),
        calibrated_median_steps = percentile(&r_cal_s, 0.5),
        calibrated_sd_steps = robust_sd(&r_cal_s),
        "q1-calibrate: Q1 centres of the seed fragments against the isotope-envelope model"
    );
    let terms = serde_json::Map::from_iter(
        off.terms
            .iter()
            .map(|(t, g, v)| (t.name().to_string(), json!({"grid": g, "offset_mz": v}))),
    );
    let trail_json: Vec<serde_json::Value> = trail
        .iter()
        .map(|(t, sd)| json!({"term": t.name(), "residual_sd_steps": sd / step}))
        .collect();
    json!({
        "version": 1,
        "status": "fitted",
        "anchors": d.anchors.len(),
        "profiles": d.profiles.len(),
        "fragments_per_anchor": FRAGMENTS,
        "cycles_read": 2 * CYCLES_EACH_SIDE + 1,
        "range_half_widths": RANGE_HALF_WIDTHS,
        "sweep": {
            "recorded": sweep.recorded,
            "cycles": sweep.n_cycles(),
            "step_mz": step,
            "half_width_as_read_mz": hw,
        },
        "isotope_model": "poisson_averagine_fragment_conditional",
        "target_marks": marks,
        "hypotheses": serde_json::Map::from_iter(
            hyps.iter().map(|(n, v)| (n.to_string(), v.clone()))
        ),
        "offset": {
            "median_mz": med_off,
            "median_steps": med_off / step,
            "terms": terms,
            "selection": trail_json,
        },
        "half_width_mz": h,
        "edge_width_mz": e,
        "plateau_half_mz": h - 0.5 * e,
        "support_half_mz": h + 0.5 * e,
        "sse": {"fitted": sse_fit, "profiles_per_point": k},
        "residual_steps": {
            "nominal": dist(&r_nom_s),
            "calibrated": dist(&r_cal_s),
            "nominal_by_precursor_mz": by_octile(d, &r_nom, step, |a, _| a.pm),
            "nominal_by_fragment_mz": by_octile(d, &r_nom, step, |_, p| p.fmz),
            "nominal_by_rt": by_octile(d, &r_nom, step, |a, _| a.rt),
            "calibrated_by_fragment_mz": by_octile(d, &r_cal, step, |_, p| p.fmz),
        },
    })
}

/// One library fragment row of an anchor for the decision: its m/z, predicted intensity and
/// charge (from the name, as extract reads it).
type DecisionFrag = (f64, f64, i32);

/// Every library fragment of the anchors, in the file's order (the library's order, which
/// extract's decision lists keep); the charge from the fragment name (`y7^2`), 1 without
/// one.
fn read_all_fragments(path: &str, anchors: &[Anchor]) -> Result<Vec<Vec<DecisionFrag>>> {
    let max_cid = anchors.iter().map(|a| a.cid).max().unwrap_or(0) as usize;
    let mut slot = vec![u32::MAX; max_cid + 1];
    for (i, a) in anchors.iter().enumerate() {
        slot[a.cid as usize] = i as u32;
    }
    let t = TableFile::open(path).with_context(|| format!("q1-calibrate: reading {path}"))?;
    let has_name = t.has_column("name");
    let parts = t.row_group_parts()?;
    let found: Vec<Result<Vec<(u32, DecisionFrag)>>> = parts
        .par_iter()
        .map(|p| {
            let cid = p.u32("candidate_id")?;
            let mz = p.f64_widening("mz")?;
            let pi = p.f64_widening("predicted_intensity")?;
            let names = if has_name {
                p.str("name")?
            } else {
                vec![String::new(); cid.len()]
            };
            Ok((0..cid.len())
                .filter_map(|i| {
                    let s = *slot.get(cid[i] as usize)?;
                    (s != u32::MAX).then(|| (s, (mz[i], pi[i], q1frag::frag_charge_of(&names[i]))))
                })
                .collect())
        })
        .collect();
    let mut per: Vec<Vec<DecisionFrag>> = vec![Vec::new(); anchors.len()];
    for f in found {
        for (s, fr) in f? {
            per[s as usize].push(fr);
        }
    }
    Ok(per)
}

/// The `fragment_decision` block: the anchors' RT x step patches of every library fragment,
/// read with the window `block` describes, and the tolerances [`q1frag::learn`] finds on
/// them. At most [`LEARN_ANCHORS`] anchors (every k-th).
#[allow(clippy::too_many_arguments)]
fn learn_decision(
    ms2: &str,
    sweep: &Sweep,
    anchors: &[Anchor],
    library_fragments: &str,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    block: &serde_json::Value,
) -> Result<serde_json::Value> {
    let model = q1frag::model_from_calibration(block, false)?;
    let k = anchors.len().div_ceil(LEARN_ANCHORS).max(1);
    let anchors: Vec<Anchor> = anchors.iter().step_by(k).copied().collect();
    let frags = read_all_fragments(library_fragments, &anchors)?;
    let n_cycles = sweep.n_cycles();
    let n_steps = sweep.step_target.len();
    // cycle x step -> row.
    let mut cell = vec![u32::MAX; n_cycles * n_steps];
    for (row, (&c, &st)) in sweep.row_cycle.iter().zip(&sweep.row_step).enumerate() {
        cell[c as usize * n_steps + st as usize] = row as u32;
    }
    let reach = q1frag::reach_mz(&model) + q1frag::MARGIN_STEPS * model.step_mz;
    // Each anchor's candidate, cycles and steps.
    struct Spec {
        cand: q1frag::CandQ1,
        cycles: Vec<u32>,
        s0: u32,
        ns: usize,
        start_ci: usize,
    }
    let specs: Vec<Spec> = anchors
        .iter()
        .zip(&frags)
        .map(|(a, fs)| {
            let mzs: Vec<f64> = fs.iter().map(|f| f.0).collect();
            let preds: Vec<f64> = fs.iter().map(|f| f.1).collect();
            let zs: Vec<i32> = fs.iter().map(|f| f.2).collect();
            let cand = q1frag::CandQ1::new(&model, a.pm, a.z, a.rt, &mzs, &zs, &preds, factor);
            let lo = a.c0.saturating_sub(q1frag::PATCH_CYCLES);
            let hi = (a.c0 + q1frag::PATCH_CYCLES).min(n_cycles.saturating_sub(1) as u32);
            let cycles: Vec<u32> = (lo..=hi).collect();
            let start_ci = (a.c0 - lo) as usize;
            let s0 = sweep
                .step_target
                .partition_point(|&t| t < cand.centre - reach) as u32;
            let s1 = sweep
                .step_target
                .partition_point(|&t| t <= cand.centre + reach);
            Spec {
                cand,
                cycles,
                s0,
                ns: s1.saturating_sub(s0 as usize),
                start_ci,
            }
        })
        .collect();
    // The rows each anchor reads.
    let mut requests: Vec<(u32, u32)> = Vec::new();
    for (ai, sp) in specs.iter().enumerate() {
        if sp.cand.frags.is_empty() {
            continue;
        }
        for &c in &sp.cycles {
            for si in 0..sp.ns {
                let row = cell[c as usize * n_steps + sp.s0 as usize + si];
                if row != u32::MAX {
                    requests.push((row, ai as u32));
                }
            }
        }
    }
    requests.sort_unstable();
    let targets: Vec<Vec<f64>> = specs
        .iter()
        .map(|sp| sp.cand.frags.iter().map(|f| f.target_mz).collect())
        .collect();
    let matches = gather(ms2, &requests, &targets, tol_ppm)?;
    let mut patches: Vec<q1frag::Patch> = specs
        .iter()
        .map(|sp| {
            let t = sweep.step_target[sp.s0 as usize..sp.s0 as usize + sp.ns].to_vec();
            q1frag::Patch::new(sp.cycles.clone(), sp.s0, t, sp.cand.frags.len())
        })
        .collect();
    for (ai, f, row, v) in matches {
        let sp = &specs[ai as usize];
        let (c, st) = (sweep.row_cycle[row as usize], sweep.row_step[row as usize]);
        let (ci, si) = ((c - sp.cycles[0]) as usize, (st - sp.s0) as usize);
        patches[ai as usize].set(f as usize, ci, si, v as f32);
    }
    let learn: Vec<q1frag::LearnAnchor> = specs
        .into_iter()
        .zip(patches)
        .filter(|(sp, _)| !sp.cand.frags.is_empty() && sp.ns > 0)
        .map(|(sp, patch)| q1frag::LearnAnchor {
            cand: sp.cand,
            patch,
            start_ci: sp.start_ci,
        })
        .collect();
    let (tol, out) = q1frag::learn(&learn, &model);
    info!(
        anchors = learn.len(),
        offset_tol_steps = tol.offset_steps,
        centre_tol_steps = tol.centre_steps,
        corr2d_min = tol.corr2d_min,
        belong_share = %out["under_tolerances"]["belong_share"],
        interfered_share = %out["under_tolerances"]["interfered_share"],
        "q1-calibrate: per-fragment decision tolerances learned from the seed"
    );
    Ok(out)
}

/// The centroid offsets (steps) of the Q1-deconvolved evidence for `psms` (at most
/// [`q1dec::LEARN_ANCHORS`], every k-th): over the steps of each one's seed-scan cycle within
/// the calibrated window's reach plus [`q1dec::LEARN_MARGIN_STEPS`] of its expected centre,
/// every peak's trace centroid ([`q1dec::annotate_run`]); for each library fragment, the
/// nearest peak within the tolerance in each step whose window as read covers the precursor,
/// its centroid against the fragment's calibrated expected centre
/// ([`q1dec::fragment_centre`]), which is what extract compares.
#[allow(clippy::too_many_arguments)]
fn deconvolution_offsets(
    ms2: &str,
    sweep: &Sweep,
    psms: &[Anchor],
    library_fragments: &str,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    model: &mumdia_core::config::Q1FragModel,
) -> Result<(usize, Vec<f64>)> {
    let k = psms.len().div_ceil(q1dec::LEARN_ANCHORS).max(1);
    let psms: Vec<Anchor> = psms.iter().step_by(k).copied().collect();
    let frags = read_all_fragments(library_fragments, &psms)?;
    let n_cycles = sweep.n_cycles();
    let n_steps = sweep.step_target.len();
    let mut cell = vec![u32::MAX; n_cycles * n_steps];
    for (row, (&c, &st)) in sweep.row_cycle.iter().zip(&sweep.row_step).enumerate() {
        cell[c as usize * n_steps + st as usize] = row as u32;
    }
    let step = q1dec::grid_step(&sweep.step_target);
    let reach = q1frag::reach_mz(model) + q1dec::LEARN_MARGIN_STEPS * model.step_mz;
    let specs: Vec<(usize, usize)> = psms
        .iter()
        .map(|a| {
            let c = q1dec::expected_centre(Some(model), a.pm, a.z, a.rt);
            let s0 = sweep.step_target.partition_point(|&t| t < c - reach);
            let s1 = sweep.step_target.partition_point(|&t| t <= c + reach);
            (s0, s1)
        })
        .collect();
    let mut rows: Vec<u32> = Vec::new();
    for (a, &(s0, s1)) in psms.iter().zip(&specs) {
        for s in s0..s1 {
            let r = cell[a.c0 as usize * n_steps + s];
            if r != u32::MAX {
                rows.push(r);
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    let peaks = crate::spectra::read_ms2_rows(ms2, &rows)?;
    let empty: Vec<mumdia_core::types::Peak> = Vec::new();
    let peaks_of = |r: u32| -> &[mumdia_core::types::Peak] {
        match rows.binary_search(&r) {
            Ok(i) => &peaks[i],
            Err(_) => &empty,
        }
    };
    let per: Vec<Vec<f64>> = psms
        .par_iter()
        .zip(specs.par_iter())
        .zip(frags.par_iter())
        .map(|((a, &(s0, s1)), fs)| {
            let rr: Vec<u32> = (s0..s1)
                .map(|s| cell[a.c0 as usize * n_steps + s])
                .collect();
            let pk: Vec<&[mumdia_core::types::Peak]> = rr
                .iter()
                .map(|&r| {
                    if r == u32::MAX {
                        &empty[..]
                    } else {
                        peaks_of(r)
                    }
                })
                .collect();
            let t = &sweep.step_target[s0..s1];
            let off = q1dec::annotate_run(&pk, t, step, tol_ppm);
            let cf: Vec<f64> = fs
                .iter()
                .map(|f| q1dec::fragment_centre(model, a.pm, a.z, f.0, f.2, a.rt))
                .collect();
            let mut d = Vec::new();
            for (si, &r) in rr.iter().enumerate() {
                if r == u32::MAX || (t[si] - a.pm).abs() > sweep.half_width {
                    continue;
                }
                for (f, c) in fs.iter().zip(&cf) {
                    let target = f.0 * factor(f.0);
                    if let Some(j) = crate::spectra::nearest_peak(pk[si], target, tol_ppm) {
                        let cen = t[si] + off[si][j] as f64 / q1dec::UNITS_PER_STEP * step;
                        d.push((cen - c) / step);
                    }
                }
            }
            d
        })
        .collect();
    Ok((psms.len(), per.into_iter().flatten().collect()))
}

/// The `deconvolution` block (`features.q1_deconvolved`): the centroid offsets of the
/// anchors' fragment peaks and of decoy seed PSMs' ([`deconvolution_offsets`]), and the
/// tolerance [`q1dec::learn_tolerance`] separates them at.
#[allow(clippy::too_many_arguments)]
fn learn_deconvolution(
    ms2: &str,
    sweep: &Sweep,
    anchors: &[Anchor],
    decoys: &[Anchor],
    library_fragments: &str,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    block: &serde_json::Value,
) -> Result<serde_json::Value> {
    let model = q1frag::model_from_calibration(block, false)?;
    let (na, da) = deconvolution_offsets(
        ms2,
        sweep,
        anchors,
        library_fragments,
        factor,
        tol_ppm,
        &model,
    )?;
    let (nd, dd) = deconvolution_offsets(
        ms2,
        sweep,
        decoys,
        library_fragments,
        factor,
        tol_ppm,
        &model,
    )?;
    let (tol, out) = q1dec::learn_tolerance(&da, &dd, na, nd);
    info!(
        anchors = na,
        decoys = nd,
        anchor_peaks = da.len(),
        decoy_peaks = dd.len(),
        tol_steps = tol,
        anchor_kept = %out["kept_at_tol"]["anchor"],
        decoy_kept = %out["kept_at_tol"]["decoy"],
        "q1-calibrate: Q1-deconvolution tolerance learned from the seed"
    );
    Ok(out)
}

/// A fragment match of the decision's patches: anchor, fragment, spectrum row, intensity.
type PatchMatch = (u32, u16, u32, f64);

/// Every (anchor, fragment, row, intensity) match of `requests` (rows ascending, each with
/// its anchor) against the anchors' fragment `targets`: the nearest peak of the row within
/// `tol_ppm`. Sorted by anchor, fragment and row.
fn gather(
    ms2: &str,
    requests: &[(u32, u32)],
    targets: &[Vec<f64>],
    tol_ppm: f64,
) -> Result<Vec<PatchMatch>> {
    let t = TableFile::open(ms2)?;
    let parts = t.row_group_parts()?;
    let mut first = Vec::with_capacity(parts.len());
    let mut acc = 0usize;
    for p in &parts {
        first.push(acc);
        acc += p.nrows;
    }
    let hits: Vec<Result<Vec<PatchMatch>>> = parts
        .par_iter()
        .zip(first.par_iter())
        .map(|(p, &f0)| {
            let a = requests.partition_point(|q| (q.0 as usize) < f0);
            let b = requests.partition_point(|q| (q.0 as usize) < f0 + p.nrows);
            let mut out = Vec::new();
            if a == b {
                return Ok(out);
            }
            let mut k = a;
            let mut row = f0;
            p.for_each_batch(Some(&["mz", "intensity"]), 1024, |batch| {
                let mza = crate::spectra::list_col(batch, "mz")?;
                let ina = crate::spectra::list_col(batch, "intensity")?;
                for i in 0..mza.len() {
                    while k < b && (requests[k].0 as usize) == row {
                        let ai = requests[k].1;
                        let (mz, inten) = (mza.row_slice(i, "mz")?, ina.row_slice(i, "intensity")?);
                        let n = mz.len().min(inten.len());
                        for (fi, &tg) in targets[ai as usize].iter().enumerate() {
                            if let Some(j) = crate::spectra::nearest_mz(&mz[..n], tg, tol_ppm) {
                                out.push((ai, fi as u16, row as u32, inten[j] as f64));
                            }
                        }
                        k += 1;
                    }
                    row += 1;
                }
                Ok(())
            })?;
            Ok(out)
        })
        .collect();
    let mut all = Vec::new();
    for h in hits {
        all.extend(h?);
    }
    all.sort_by_key(|x| (x.0, x.1, x.2));
    Ok(all)
}

/// The block of a run with too few profiles to fit (a blank, a failed injection): the
/// nominal window of the module docs, with the decision tolerances at their guards
/// (`q1frag::MIN_OFFSET_TOL`, `MIN_CENTRE_TOL`, no correlation floor) and the seed's
/// deconvolution tolerance, each only when asked for, as the fitted block carries them. The
/// run is then searched, and writes every column a calibrated run writes.
fn nominal(sweep: &Sweep, anchors: usize, profiles: usize, p: &Q1CalParams) -> serde_json::Value {
    let mut b = json!({
        "version": 1,
        "status": "nominal",
        "anchors": anchors,
        "profiles": profiles,
        "sweep": {
            "recorded": sweep.recorded,
            "cycles": sweep.n_cycles(),
            "step_mz": sweep.step_mz,
            "half_width_as_read_mz": sweep.half_width,
        },
        "half_width_mz": sweep.half_width,
        "edge_width_mz": sweep.step_mz,
    });
    if p.fragment_decision {
        b["fragment_decision"] = json!({"tolerances": {
            "offset_steps": q1frag::MIN_OFFSET_TOL,
            "centre_steps": q1frag::MIN_CENTRE_TOL,
            "corr2d_min": 0.0,
        }});
    }
    if p.deconvolution {
        b["deconvolution"] = json!({"tol_steps": q1dec::SEED_TOL_STEPS});
    }
    b
}

/// Run the Q1 calibration and add `q1_calibration` to `cal.json`. A run with too few
/// profiles gets the nominal window (`status: "nominal"`) and a warning.
pub fn run(p: Q1CalParams) -> Result<()> {
    let t0 = std::time::Instant::now();
    let sweep = read_sweep(p.ms2)?;
    let anchors = read_anchors(p.seed_psms, &sweep, p.q_max)?;
    let frags = read_fragments(p.library_fragments, &anchors)?;
    let (mass_off, tol) = crate::masscal::read_mass_cal(p.mass_cal, p.frag_tol_fallback_ppm)?;
    let factor = |mz: f64| mass_off.factor_at(mz);
    let (step_t, profiles) = read_profiles(p.ms2, &sweep, &anchors, &frags, &factor, tol)?;
    let mut block = if profiles.len() < MIN_PROFILES {
        warn!(
            anchors = anchors.len(),
            profiles = profiles.len(),
            min_profiles = MIN_PROFILES,
            "q1-calibrate: too few seed fragment profiles for a Q1 calibration; this run is \
             searched on the nominal Q1 window (centred on each step's target, the half-width \
             as read, one step of edge)"
        );
        nominal(&sweep, anchors.len(), profiles.len(), &p)
    } else {
        fit(
            &sweep,
            &Data {
                anchors: &anchors,
                step_t: &step_t,
                profiles: &profiles,
            },
        )
    };
    if p.deconvolution && block["status"] == "fitted" {
        let decoys = read_decoys(p.seed_psms, &sweep, q1dec::LEARN_ANCHORS)?;
        let d = learn_deconvolution(
            p.ms2,
            &sweep,
            &anchors,
            &decoys,
            p.library_fragments,
            &factor,
            tol,
            &block,
        )?;
        if let Some(obj) = block.as_object_mut() {
            obj.insert("deconvolution".into(), d);
        }
    }
    if p.fragment_decision && block["status"] == "fitted" {
        let d = learn_decision(
            p.ms2,
            &sweep,
            &anchors,
            p.library_fragments,
            &factor,
            tol,
            &block,
        )?;
        if let Some(obj) = block.as_object_mut() {
            obj.insert("fragment_decision".into(), d);
        }
    }
    let mut cal: serde_json::Value = mumdia_io::json::read_json(p.out_cal)
        .with_context(|| format!("q1-calibrate: reading {}", p.out_cal))?;
    if let Some(obj) = cal.as_object_mut() {
        obj.insert("q1_calibration".into(), block);
    }
    mumdia_io::json::write_json(p.out_cal, &cal)?;
    info!(
        elapsed_ms = t0.elapsed().as_millis() as u64,
        frag_tol_ppm = tol,
        "q1-calibrate: done"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real-data check of a finished run: `MUMDIA_BENCH_Q1CAL=<run out dir>,<library
    /// fragments> cargo test --release -- --ignored q1cal_real --nocapture`. Reads the run's
    /// seed, spectra and mass calibration, writes the calibration into a copy of its
    /// `cal.json` in the temp directory and prints it.
    #[test]
    #[ignore]
    fn q1cal_real_run() {
        let Ok(v) = std::env::var("MUMDIA_BENCH_Q1CAL") else {
            return;
        };
        let (run, libf) = v
            .split_once(',')
            .expect("<run out dir>,<library fragments>");
        let cal =
            std::env::temp_dir().join(format!("mumdia_q1cal_real_{}.json", std::process::id()));
        let cal = cal.to_string_lossy().to_string();
        std::fs::copy(format!("{run}/cal.json"), &cal).unwrap();
        let seed = format!("{run}/seed_psms.parquet");
        run_q1(
            &seed,
            &format!("{run}/spectra/spectra_ms2.parquet"),
            libf,
            &cal,
        );
        let out: serde_json::Value = mumdia_io::json::read_json(&cal).unwrap();
        println!(
            "{}",
            serde_json::to_string_pretty(&out["q1_calibration"]).unwrap()
        );
        let _ = std::fs::remove_file(&cal);
    }

    fn run_q1(seed: &str, ms2: &str, libf: &str, cal: &str) {
        let mass_cal = format!("{seed}.masscal.json");
        run(Q1CalParams {
            seed_psms: seed,
            ms2,
            library_fragments: libf,
            mass_cal: Some(&mass_cal),
            q_max: 0.01,
            frag_tol_fallback_ppm: 20.0,
            out_cal: cal,
            fragment_decision: std::env::var("MUMDIA_BENCH_Q1CAL_DECISION").is_ok(),
            deconvolution: std::env::var("MUMDIA_BENCH_Q1CAL_DECONV").is_ok(),
        })
        .unwrap();
    }

    #[test]
    fn the_transmission_is_a_trapezoid() {
        assert_eq!(transmission(0.0, 1.9, 0.76), 1.0);
        assert!((transmission(1.9 - 0.38, 1.9, 0.76) - 1.0).abs() < 1e-12);
        assert!((transmission(1.9, 1.9, 0.76) - 0.5).abs() < 1e-12);
        assert_eq!(transmission(1.9 + 0.38, 1.9, 0.76), 0.0);
        assert_eq!(transmission(-3.0, 1.9, 0.76), 0.0);
        assert_eq!(transmission(1.8, 1.9, 0.0), 1.0);
        assert_eq!(transmission(2.0, 1.9, 0.0), 0.0);
    }

    /// The fragment-conditional weights move the envelope toward the monoisotope as the
    /// fragment takes more of the precursor, and a fragment of nothing keeps the averagine.
    #[test]
    fn heavier_fragments_weight_the_monoisotope_more() {
        let a = Anchor {
            cid: 0,
            pm: 1000.0,
            z: 2,
            rt: 0.0,
            c0: 0,
        };
        let light = isotope_weights(&a, Frag { mz: 147.11, z: 1 });
        let heavy = isotope_weights(&a, Frag { mz: 1500.0, z: 1 });
        let neutral = |mz: f64, z: i32| (mz - mumdia_core::constants::PROTON) * z as f64;
        let avg = mumdia_core::constants::averagine_isotopes(neutral(1000.0, 2), q1frag::ISOTOPES);
        assert!(heavy[0] > light[0] && light[0] > avg[0] - 1e-12);
        assert!((light.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let none = isotope_weights(
            &a,
            Frag {
                mz: mumdia_core::constants::PROTON,
                z: 1,
            },
        );
        for (x, y) in none.iter().zip(&avg) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    /// A window centred `delta` above its target shows a precursor `delta` early in the
    /// sweep: the centroid of the expected profile moves by `-delta`.
    #[test]
    fn an_offset_window_moves_the_centroid_the_other_way() {
        let t: Vec<f64> = (0..40).map(|k| 640.0 + 0.7614 * k as f64).collect();
        let w = vec![1.0];
        let base = centroid(&expected(&t, 655.0, 2, &w, 0.0, 1.9, 0.76), &t).unwrap();
        let moved = centroid(&expected(&t, 655.0, 2, &w, 0.3, 1.9, 0.76), &t).unwrap();
        assert!((base - 655.0).abs() < 0.05, "{base}");
        assert!((moved - base + 0.3).abs() < 0.05, "{moved} {base}");
    }

    #[test]
    fn the_profile_sse_fits_scale_and_floor() {
        let e = vec![0.0, 0.5, 1.0, 1.0, 0.5, 0.0];
        // y = 2 e + 1, normalised: an exact fit.
        let y: Vec<f64> = e.iter().map(|v| 2.0 * v + 1.0).collect();
        assert!(profile_sse(&y, &e).abs() < 1e-12);
        // A negative floor is refused: y = e - 0.2 clipped is not fitted exactly.
        let y2: Vec<f64> = e.iter().map(|v| (v - 0.2f64).max(0.0)).collect();
        assert!(profile_sse(&y2, &e) > 0.0);
    }

    /// Recorded cycle ids that start above 0 and skip a number index the tables by their
    /// ordinal, so no cycle reads another's rows or past the end.
    #[test]
    fn recorded_cycle_ids_become_ordinals() {
        let target = [400.0, 401.0, 402.0, 400.0, 401.0, 400.0, 401.0];
        let (start, ord) = cycle_ordinals(&[3, 3, 3, 7, 7, 8, 8], &target).unwrap();
        assert_eq!(start, vec![0, 3, 5, 7]);
        assert_eq!(ord, vec![0, 0, 0, 1, 1, 2, 2]);
        // Contiguous ids from 0, as convert writes them, are their own ordinals.
        let (_, same) = cycle_ordinals(&[0, 0, 0, 1, 1, 2, 2], &target).unwrap();
        assert_eq!(same, vec![0, 0, 0, 1, 1, 2, 2]);
        assert!(cycle_ordinals(&[1, 1, 1, 0, 0, 2, 2], &target).is_err());
        assert!(cycle_ordinals(&[0, 0, 0, 0, 1, 2, 2], &target).is_err());
        assert_eq!(cycle_ordinals(&[], &[]).unwrap(), (vec![0], Vec::new()));
    }

    /// Without points the offset term is empty (0 everywhere), not a grid of NaN.
    #[test]
    fn a_smooth_of_nothing_is_an_empty_term() {
        let (g, v) = smooth(&[], &[]);
        assert!(g.is_empty() && v.is_empty());
        assert_eq!(interp_held(&g, &v, 500.0), 0.0);
    }

    const STEP: f64 = 0.7614;
    const HW: f64 = 1.9;
    /// How far above its recorded target a synthetic window's real centre sits (m/z).
    const SHIFT: f64 = 0.3;
    const N_STEPS: usize = 120;
    const N_CYCLES: usize = 12;
    const N_PREC: usize = 300;

    /// A synthetic ZT Scan run in a temp directory of its own: windows whose real centre sits
    /// `SHIFT` m/z above the recorded target, `HW` m/z half-width as read, `N_STEPS` steps a
    /// cycle; `N_PREC` precursors of charge 2 at m/z spread over the sweep, eluting at cycle 6,
    /// with three planted fragments each (`y3`, `y4`, `y5`); one seed PSM per precursor at
    /// spectrum q `seed_q`, at the step nearest it in cycle 6. `for_extract` adds what extract
    /// reads: candidate ids in precursor m/z order (a library's order), the sweep spectra_ms2
    /// v3 records (`q1_cycle`, `q1_step`), a fourth library fragment second in library order
    /// (`b2`) that is never in the spectra, the precursor table and RT windows over the run.
    struct Fixture {
        dir: std::path::PathBuf,
        ms2: String,
        seed: String,
        prec: String,
        frags: String,
        windows: String,
        cal: String,
    }

    impl Fixture {
        fn write(tag: &str, seed_q: f64, for_extract: bool) -> Fixture {
            use mumdia_io::table::{write_table, Col};
            let dir =
                std::env::temp_dir().join(format!("mumdia_q1cal_{tag}_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = |n: &str| dir.join(n).to_string_lossy().to_string();
            let fx = Fixture {
                ms2: path("ms2.parquet"),
                seed: path("seed.parquet"),
                prec: path("prec.parquet"),
                frags: path("frags.parquet"),
                windows: path("windows.parquet"),
                cal: path("cal.json"),
                dir: dir.clone(),
            };
            let target = |k: usize| 400.0 + STEP * k as f64;
            let mut prec_mz: Vec<f64> = (0..N_PREC)
                .map(|i| 410.0 + (i as f64 * 0.2637) % 70.0)
                .collect();
            if for_extract {
                prec_mz.sort_by(f64::total_cmp);
            }
            let frag_mz = |i: usize, f: usize| 200.0 + i as f64 * 1.7 + f as f64 * 0.31;
            let (mut si, mut rt, mut wt, mut wl, mut wu, mut mzs, mut ints) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let (mut cycle, mut step) = (vec![], vec![]);
            let mut row = 0u32;
            for c in 0..N_CYCLES {
                for k in 0..N_STEPS {
                    let t = target(k);
                    let mut peaks: Vec<(f32, f32)> = Vec::new();
                    let elution = (-((c as f64 - 6.0) / 2.0).powi(2)).exp();
                    for (i, &pm) in prec_mz.iter().enumerate() {
                        // The true transmission: centred at t + SHIFT, isotopes of a 2+.
                        let a = Anchor {
                            cid: i as u32,
                            pm,
                            z: 2,
                            rt: 0.0,
                            c0: 0,
                        };
                        for f in 0..3 {
                            let fr = Frag {
                                mz: frag_mz(i, f),
                                z: 1,
                            };
                            let w = isotope_weights(&a, fr);
                            let tr = expected(&[t], pm, 2, &w, SHIFT, HW, STEP)[0];
                            let v = 1000.0 * elution * tr;
                            if v > 1.0 {
                                peaks.push((fr.mz as f32, v as f32));
                            }
                        }
                    }
                    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                    si.push(row);
                    rt.push(c as f64 + 0.001 * k as f64);
                    wt.push(t);
                    wl.push(t - HW);
                    wu.push(t + HW);
                    mzs.push(peaks.iter().map(|p| p.0).collect::<Vec<f32>>());
                    ints.push(peaks.iter().map(|p| p.1).collect::<Vec<f32>>());
                    cycle.push(c as u32);
                    step.push(k as u32);
                    row += 1;
                }
            }
            let mut cols = vec![
                Col::U32("scan_index".into(), si),
                Col::F64("rt_seconds".into(), rt),
                Col::F64("window_target".into(), wt),
                Col::F64("window_lower".into(), wl),
                Col::F64("window_upper".into(), wu),
                Col::LargeListF32("mz".into(), mzs),
                Col::LargeListF32("intensity".into(), ints),
            ];
            if for_extract {
                cols.push(Col::U32("q1_cycle".into(), cycle));
                cols.push(Col::U32("q1_step".into(), step));
            }
            write_table(&fx.ms2, cols).unwrap();
            // Seed: each precursor at the step nearest it in cycle 6.
            let seed_scan: Vec<u32> = prec_mz
                .iter()
                .map(|&pm| {
                    let k = (((pm - 400.0) / STEP).round() as usize).min(N_STEPS - 1);
                    (6 * N_STEPS + k) as u32
                })
                .collect();
            write_table(
                &fx.seed,
                vec![
                    Col::U32("candidate_id".into(), (0..N_PREC as u32).collect()),
                    Col::Str("label".into(), vec!["target".to_string(); N_PREC]),
                    Col::F64("spectrum_q".into(), vec![seed_q; N_PREC]),
                    Col::F64("precursor_mz".into(), prec_mz.clone()),
                    Col::I32("charge".into(), vec![2; N_PREC]),
                    Col::F64("observed_rt".into(), vec![6.0; N_PREC]),
                    Col::U32("scan_index".into(), seed_scan),
                    Col::F64("score".into(), vec![1.0; N_PREC]),
                ],
            )
            .unwrap();
            let (mut fc, mut fm, mut fi, mut name) = (vec![], vec![], vec![], vec![]);
            for i in 0..N_PREC {
                for f in 0..3 {
                    if for_extract && f == 1 {
                        fc.push(i as u32);
                        fm.push(120.0 + 0.05 * i as f64);
                        fi.push(0.5f32);
                        name.push("b2".to_string());
                    }
                    fc.push(i as u32);
                    fm.push(frag_mz(i, f));
                    fi.push(1.0f32 - 0.1 * f as f32);
                    name.push(format!("y{}", 3 + f));
                }
            }
            if for_extract {
                // The paired decoys a library must hold, after the targets: above every target's
                // m/z and outside the sweep, their fragments never in the spectra.
                for i in 0..N_PREC {
                    for f in 0..3 {
                        fc.push((N_PREC + i) as u32);
                        fm.push(150.0 + 0.05 * i as f64 + 0.01 * f as f64);
                        fi.push(1.0f32 - 0.1 * f as f32);
                        name.push(format!("y{}", 3 + f));
                    }
                }
            }
            let ion: Vec<String> = name.iter().map(|n| n[..1].to_string()).collect();
            let ordinal: Vec<i32> = name.iter().map(|n| n[1..].parse().unwrap()).collect();
            let nf = fc.len();
            write_table(
                &fx.frags,
                vec![
                    Col::U32("candidate_id".into(), fc),
                    Col::F64("mz".into(), fm),
                    Col::F32("predicted_intensity".into(), fi),
                    Col::Str("name".into(), name),
                    Col::Str("ion_type".into(), ion),
                    Col::I32("ordinal".into(), ordinal),
                    Col::I32("frag_charge".into(), vec![1; nf]),
                ],
            )
            .unwrap();
            if for_extract {
                // The targets, then their decoys (candidate N_PREC + i pairs with i).
                let n = 2 * N_PREC;
                let is_target = |k: usize| k < N_PREC;
                let aa = b"ACDEFGHKMNPQRSTVWY";
                let pep: Vec<String> = (0..n)
                    .map(|k| {
                        let i = k % N_PREC;
                        let (a, b) = (
                            aa[i / aa.len() % aa.len()] as char,
                            aa[i % aa.len()] as char,
                        );
                        if is_target(k) {
                            format!("PEP{a}{b}K")
                        } else {
                            format!("{b}{a}PEPK")
                        }
                    })
                    .collect();
                let ids: Vec<u32> = (0..n as u32).collect();
                let mut mz = prec_mz.clone();
                mz.extend((0..N_PREC).map(|i| 600.0 + 0.01 * i as f64));
                let pick = |t: &str, d: &str| -> Vec<String> {
                    (0..n)
                        .map(|k| if is_target(k) { t } else { d }.to_string())
                        .collect()
                };
                write_table(
                    &fx.prec,
                    vec![
                        Col::U32("candidate_id".into(), ids.clone()),
                        Col::U32("peptidoform_id".into(), ids.clone()),
                        Col::U32(
                            "base_peptide_id".into(),
                            ids.iter().map(|&k| k % N_PREC as u32).collect(),
                        ),
                        Col::Str("peptidoform".into(), pep),
                        Col::I32("charge".into(), vec![2; n]),
                        Col::F64("precursor_mz".into(), mz),
                        Col::F32("predicted_irt".into(), vec![6.0; n]),
                        Col::Str("label".into(), pick("target", "decoy")),
                        Col::Str("protein".into(), pick("P1", "DECOY_P1")),
                        Col::I32(
                            "n_fragments".into(),
                            (0..n).map(|k| if is_target(k) { 4 } else { 3 }).collect(),
                        ),
                    ],
                )
                .unwrap();
                write_table(
                    &fx.windows,
                    vec![
                        Col::U32("candidate_id".into(), ids),
                        Col::F64("rt_pred_cal".into(), vec![6.0; n]),
                        Col::F64("rt_lo".into(), vec![0.0; n]),
                        Col::F64("rt_hi".into(), vec![N_CYCLES as f64; n]),
                        Col::OptF64("im_pred_cal".into(), vec![None; n]),
                        Col::OptF64("im_lo".into(), vec![None; n]),
                        Col::OptF64("im_hi".into(), vec![None; n]),
                    ],
                )
                .unwrap();
            }
            mumdia_io::json::write_json(&fx.cal, &json!({"method": "loess"})).unwrap();
            fx
        }

        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_string_lossy().to_string()
        }

        /// The calibration of the run, learning the decision and deconvolution tolerances.
        fn params(&self) -> Q1CalParams<'_> {
            Q1CalParams {
                seed_psms: &self.seed,
                ms2: &self.ms2,
                library_fragments: &self.frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &self.cal,
                fragment_decision: true,
                deconvolution: true,
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// The whole calibration on the synthetic run: the fit finds the offset, calls the
    /// target the centre, and the calibrated residuals are centred.
    #[test]
    fn a_synthetic_sweep_is_calibrated() {
        let fx = Fixture::write("fit", 0.001, false);
        run(fx.params()).unwrap();
        let cal: serde_json::Value = mumdia_io::json::read_json(&fx.cal).unwrap();
        assert_eq!(cal["method"], "loess", "the rest of cal.json is kept");
        let q = &cal["q1_calibration"];
        assert_eq!(q["status"], "fitted", "{q}");
        assert_eq!(q["target_marks"], "centre", "{q}");
        assert_eq!(q["sweep"]["recorded"], false);
        assert_eq!(q["sweep"]["cycles"], N_CYCLES);
        let off = q["offset"]["median_mz"].as_f64().unwrap();
        assert!((off - SHIFT).abs() < 0.05, "offset {off}");
        let nominal = q["residual_steps"]["nominal"]["median"].as_f64().unwrap();
        assert!((nominal + SHIFT / STEP).abs() < 0.1, "nominal {nominal}");
        let after = q["residual_steps"]["calibrated"]["median"]
            .as_f64()
            .unwrap();
        assert!(after.abs() < 0.05, "calibrated {after}");
        let h = q["half_width_mz"].as_f64().unwrap();
        let e = q["edge_width_mz"].as_f64().unwrap();
        assert!(
            (h - HW).abs() < 0.1 && (e - STEP).abs() < 0.2,
            "h {h} e {e}"
        );
        // The decision tolerances, learned on the same anchors under the fitted window: their
        // three fragments are all theirs, so nearly every present one belongs, and the
        // tolerances are a few tenths of a step.
        let fd = &q["fragment_decision"];
        let t = &fd["tolerances"];
        let off = t["offset_steps"].as_f64().unwrap();
        let cen = t["centre_steps"].as_f64().unwrap();
        assert!((0.25..1.0).contains(&off), "{fd}");
        assert!((0.25..1.0).contains(&cen), "{fd}");
        assert!(t["corr2d_min"].as_f64().unwrap() > 0.5, "{fd}");
        let b = fd["under_tolerances"]["belong_share"].as_f64().unwrap();
        assert!(b > 0.85, "{fd}");
        // Extract reads the same block back as its model.
        let m = q1frag::model_from_calibration(q, true).unwrap();
        assert_eq!(m.tolerances.offset_steps, off);
    }

    /// A run whose seed has no confident PSM (a blank) gets the nominal window, which extract
    /// reads as it reads a fitted one: centred on the targets, the half-width as read, one
    /// step of edge, the decision tolerances at their guards and the seed's deconvolution
    /// tolerance.
    #[test]
    fn a_run_without_profiles_gets_the_nominal_window() {
        let fx = Fixture::write("blank", 0.5, false);
        run(fx.params()).unwrap();
        let cal: serde_json::Value = mumdia_io::json::read_json(&fx.cal).unwrap();
        let q = &cal["q1_calibration"];
        assert_eq!(q["status"], "nominal", "{q}");
        assert_eq!(q["anchors"], 0, "{q}");
        assert_eq!(q["profiles"], 0, "{q}");
        let m = q1frag::read_model(&fx.cal).unwrap();
        assert!(m.offset_terms.is_empty());
        assert!((m.step_mz - STEP).abs() < 1e-6, "step {}", m.step_mz);
        assert!((m.half_width_mz - HW).abs() < 1e-6, "h {}", m.half_width_mz);
        assert_eq!(m.edge_width_mz, m.step_mz);
        assert_eq!(m.tolerances.offset_steps, q1frag::MIN_OFFSET_TOL);
        assert_eq!(m.tolerances.centre_steps, q1frag::MIN_CENTRE_TOL);
        assert_eq!(m.tolerances.corr2d_min, 0.0);
        assert_eq!(
            q1frag::read_deconvolution_tol(&fx.cal).unwrap(),
            q1dec::SEED_TOL_STEPS
        );
    }

    /// Extract with the ZT Scan analysis as `mumdia run` resolves and wires it
    /// (`Config::resolve_ztscan`, `q1frag::configure_extract`) on the calibrated synthetic
    /// run: every row's decision lists have one entry per chromatogram fragment row of its
    /// candidate, in their order (the fragment never in the spectra reads absent where its
    /// chromatogram row is empty), the planted fragments belong, and a second extract writes
    /// the same bytes.
    #[test]
    fn extract_decides_per_fragment_on_the_calibrated_sweep() {
        use crate::stages::extract;
        use mumdia_core::config::{Config, ZtScanInputs};
        use mumdia_io::table::Table;
        let fx = Fixture::write("extract", 0.001, true);
        run(fx.params()).unwrap();
        let mut cfg = Config::default();
        cfg.resolve_ztscan(ZtScanInputs::All { half_width: HW })
            .unwrap();
        assert!(cfg.extract.q1_fragments.on());
        let mut ext = cfg.extract.clone();
        q1frag::configure_extract(&cfg, Some(&fx.cal), &mut ext).unwrap();
        let go = |tag: &str| -> (String, String) {
            let psms = fx.path(&format!("psms_{tag}.parquet"));
            let chrom = fx.path(&format!("chrom_{tag}.parquet"));
            extract::run(extract::ExtractParams {
                precursor_span: None,
                fragment_offset: None,
                rt_windows: None,
                retrace_skeleton: None,
                trace_pad: None,
                chrom_im: false,
                sibling_bands: 1,
                scans: None,
                ms2: &fx.ms2,
                library_precursors: &fx.prec,
                library_fragments: &fx.frags,
                run_windows: &fx.windows,
                ms1: None,
                mass_cal: None,
                out_psms: &psms,
                out_chrom: &chrom,
                restrict_candidates: None,
                cfg: &ext,
                config_hash: "test",
            })
            .unwrap();
            (psms, chrom)
        };
        let (p1, c1) = go("a");
        let (p2, c2) = go("b");
        let h = |p: &str| mumdia_io::hash::blake3_file(p).unwrap();
        assert_eq!(h(&p1), h(&p2), "psms_extracted is not deterministic");
        assert_eq!(h(&c1), h(&c2), "the chromatograms are not deterministic");
        let psms = Table::read(&p1).unwrap();
        let cid = psms.u32("candidate_id").unwrap();
        let class = psms.list_f32("q1f_frag_class").unwrap();
        let chrom = Table::read(&c1).unwrap();
        let ccid = chrom.u32("candidate_id").unwrap();
        let cname = chrom.str("frag_name").unwrap();
        // A trace's sum, from either layout (v2 trims each trace to its nonzero span).
        let v1 = chrom.column_names().iter().any(|c| c == "intensity");
        let cint = chrom
            .list_f32(if v1 { "intensity" } else { "intensity_trimmed" })
            .unwrap();
        let mut rows: BTreeMap<u32, Vec<(String, f32)>> = BTreeMap::new();
        for k in 0..ccid.len() {
            let total: f32 = cint[k].iter().sum();
            rows.entry(ccid[k])
                .or_default()
                .push((cname[k].clone(), total));
        }
        let targets: Vec<(&u32, &Vec<f32>)> = cid
            .iter()
            .zip(&class)
            .filter(|(c, _)| (**c as usize) < N_PREC)
            .collect();
        assert!(targets.len() > N_PREC / 2, "{} target rows", targets.len());
        let (mut planted, mut belong) = (0usize, 0usize);
        for (c, cl) in targets {
            let r = &rows[c];
            let names: Vec<&str> = r.iter().map(|x| x.0.as_str()).collect();
            assert_eq!(
                names,
                ["y3", "b2", "y4", "y5"],
                "candidate {c}: library order"
            );
            assert_eq!(cl.len(), r.len(), "candidate {c}");
            assert_eq!(r[1].1, 0.0, "candidate {c}: b2 is never in the spectra");
            assert_eq!(cl[1], q1frag::ABSENT as f32, "candidate {c}: {cl:?}");
            for k in [0, 2, 3] {
                planted += 1;
                belong += usize::from(cl[k] == q1frag::BELONGS as f32);
            }
        }
        assert!(
            belong as f64 > 0.85 * planted as f64,
            "{belong} of {planted} planted fragments belong"
        );
    }
}
