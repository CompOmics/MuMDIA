//! Match-between-runs by a second pass (`mbr.strategy = second_pass`, the default of
//! `run-experiment`): the empirical library the second pass searches.
//!
//! The pooled first pass accepts precursors experiment-wide. Each one that it accepts
//! (`precursor_q <= mbr.q_anchor`, target) enters the empirical library with the library decoy
//! paired to it (within `base_peptide_id`, `charge` and modification composition,
//! `plan_rows`), and both get the precursor's cross-run consensus retention time:
//!
//! 1. every run's confident apexes (`run_psm_q <= q`, target) are mapped onto one reference
//!    run, the run with the most of them, by a monotone binned-median curve over the
//!    precursors the two runs share (`ALIGN_BINS` bins, at least `MIN_SHARED` shared; a run
//!    with fewer keeps its own scale and is counted as unaligned);
//! 2. the consensus is the median of a precursor's mapped apexes; a precursor accepted
//!    experiment-wide but in no single run takes the apex of its winning row, mapped the same
//!    way.
//!
//! On a run with ion mobility the pair also gets a consensus 1/K0 the same way: each run's
//! apex 1/K0 of the same confident apexes (joined from its `psms_extracted` on
//! `(candidate_id, selected_peak_rank)`), moved onto the same reference run by the run's
//! median 1/K0 offset over at least `MIN_SHARED` shared precursors, then the median. A 3D
//! experiment has no apex 1/K0, and its library is the one it always was.
//!
//! The fragments are the library's own, for the target and the decoy alike, so the only
//! thing the pair does not share with the first pass is its retention time (and 1/K0), and
//! that it shares with each other. Every run is then searched again on this library by the
//! ordinary chain (seed, retention-time calibration, extract, features, compete) and
//! rescored in one pool: the second pass controls its FDR with its own decoys, which is why
//! it can report a precursor in a run where the first pass did not, and why it is measured
//! against nulls rather than assumed (docs/12, "Second pass"). [`diagnose`] measures it
//! against the first pass after that rescore.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, StringArray, UInt32Array,
};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_core::config::EmpiricalSpectra;
use mumdia_io::table::{
    require_no_nulls, write_table, Col, ListF32, StrBatch, StrInterner, TableFile,
};
use rayon::prelude::*;
use serde::Serialize;
use tracing::{info, warn};

use crate::stages::sub_library::{self, LibOverride};

/// Fewest precursors a run must share with the reference run for its apexes to be aligned
/// onto the reference; below it the run keeps its own retention-time (and 1/K0) scale.
pub const MIN_SHARED: usize = 200;
/// Bins of the binned-median alignment curve.
pub const ALIGN_BINS: usize = 80;
const BATCH_ROWS: usize = 1 << 16;
/// The precursor m/z difference above which a target and its paired decoy are reported as
/// not being permutations of one another.
const PAIR_MZ_TOL: f64 = 1e-3;

/// Options governing empirical first-pass-anchored RT calibration for the second pass.
#[derive(Clone, Copy, Debug)]
pub struct EmpiricalRtOptions {
    pub enabled: bool,
    pub rt_window_min_s: f64,
    pub apex_rt_prior_sigma: f64,
    pub apex_count_tol: Option<usize>,
}

impl Default for EmpiricalRtOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            rt_window_min_s: 6.0,
            apex_rt_prior_sigma: 2.0,
            apex_count_tol: Some(3),
        }
    }
}

/// Fitted empirical Pass-2 RT calibration for one run (`consensus_irt -> run_rt`), built
/// directly from that run's confident first-pass targets (`run_psm_q <= q_anchor`).
#[derive(Clone, Debug)]
pub struct EmpiricalRunRt {
    pub(crate) curve: Curve,
    pub summary: EmpiricalRunRtSummary,
}

/// Fitted empirical Pass-2 1/K0 calibration for one 4D run (`consensus_im -> run_im`),
/// optionally including a 30-bin RT-dependent TIMS drift curve `delta_im(run_rt)`.
#[derive(Clone, Debug)]
pub struct EmpiricalRunIm {
    pub offset: f64,
    pub(crate) rt_drift: Option<Curve>,
    pub n_anchors: usize,
    pub sigma_mad_im: f64,
    pub p95_im: f64,
    pub p995_im: f64,
    pub w_im: f64,
}

impl EmpiricalRunIm {
    pub fn predict(&self, pred_im: f64, run_rt: Option<f64>) -> f64 {
        let drift = match (&self.rt_drift, run_rt) {
            (Some(c), Some(rt)) if rt.is_finite() => c.map(rt),
            _ => 0.0,
        };
        pred_im + self.offset + drift
    }
}

/// Serializable diagnostics of one run's empirical Pass-2 RT calibration (recorded in
/// `empirical_library.json` and `cal.json`).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct EmpiricalRunRtSummary {
    pub n_anchors: usize,
    pub cross_run_anchors: bool,
    pub median_abs_s: f64,
    pub sigma_mad_s: f64,
    pub p95_s: f64,
    pub p99_s: f64,
    pub p995_s: f64,
    pub w_rt_s: f64,
    pub apex_rt_prior_s: f64,
    pub apex_count_tol: Option<usize>,
}

pub struct BuildParams<'a> {
    /// The first pass's pooled scored table (`candidate_id`, `source`, `label`, `run_psm_q`,
    /// `precursor_q`, `apex_rt`, and `selected_peak_rank` when it has one).
    pub scored: &'a str,
    /// The library the first pass searched; its ids are the scored table's.
    pub lib_precursors: &'a str,
    pub lib_fragments: &'a str,
    /// Each source's first-pass `psms_extracted`, by `source`, for the apex 1/K0. A table
    /// without the 1/K0 evidence (v2, every 3D run), a missing one, or an empty slice gives
    /// no consensus 1/K0.
    pub psms_extracted: &'a [String],
    /// Each source's first-pass `chromatograms.parquet`, by `source`, read only when
    /// `empirical_spectra != EmpiricalSpectra::Off`.
    pub chromatograms: &'a [String],
    pub out_dir: &'a str,
    /// `mbr.q_anchor`.
    pub q: f64,
    /// `mbr.second_pass_empirical_spectra`.
    pub empirical_spectra: EmpiricalSpectra,
    /// `mbr.second_pass_empirical_spectra_prior`.
    pub empirical_spectra_prior: f64,
    /// `quant.pattern_source` is not `extracted`: where the fragment intensities are updated,
    /// also write the library's own as `lib_fragments_predicted.parquet`.
    pub predicted_fragments: bool,
    /// `mbr.second_pass_empirical_rt*`: per-run Pass-1-anchored empirical RT curves and apex
    /// RT prior settings.
    pub empirical_rt: EmpiricalRtOptions,
}

/// Per-source sorted, deduplicated candidate ids in CSR layout (4 B/entry, 2 allocations total).
///
/// Precondition: source indices are dense in `0..n_runs` (same contract as `diagnose` and
/// `report::count_runs_and_group_q`).
#[derive(Clone, Debug, Default)]
pub struct AcceptedBySource {
    /// Length `max_source + 2` (empty when empty or cleared).
    /// Source `s` occupies `cids[offsets[s]..offsets[s + 1]]`.
    offsets: Vec<usize>,
    cids: Vec<u32>,
}

impl AcceptedBySource {
    /// Build from ascending `(source, candidate_id)` pairs (e.g. `scan.obs.keys().copied()`).
    pub fn from_sorted_pairs(pairs: impl Iterator<Item = (u32, u32)>) -> Self {
        let mut offsets: Vec<usize> = Vec::new();
        let mut cids: Vec<u32> = Vec::new();
        let mut prev: Option<(u32, u32)> = None;
        for (s, c) in pairs {
            debug_assert!(prev.is_none_or(|p| p <= (s, c)));
            if prev == Some((s, c)) {
                continue;
            }
            prev = Some((s, c));
            let s_idx = s as usize;
            while offsets.len() <= s_idx {
                offsets.push(cids.len());
            }
            cids.push(c);
        }
        if !offsets.is_empty() {
            offsets.push(cids.len());
        }
        Self { offsets, cids }
    }

    /// Build from arbitrary `(source, candidate_id)` pairs, sorting and deduplicating as needed.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let mut buf: Vec<(u32, u32)> = pairs.into_iter().collect();
        if !buf.windows(2).all(|w| w[0] <= w[1]) {
            buf.sort_unstable();
        }
        Self::from_sorted_pairs(buf.into_iter())
    }

    /// Sorted ascending, unique candidate ids accepted in `source`.
    #[inline]
    pub fn of_source(&self, source: u32) -> &[u32] {
        let s = source as usize;
        if s + 1 >= self.offsets.len() {
            &[]
        } else {
            &self.cids[self.offsets[s]..self.offsets[s + 1]]
        }
    }

    #[inline]
    pub fn contains(&self, source: u32, entry: u32) -> bool {
        self.of_source(source).binary_search(&entry).is_ok()
    }

    pub fn len(&self) -> usize {
        self.cids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cids.is_empty()
    }

    /// Release backing heap allocations immediately (unlike `Vec::clear`, which keeps capacity).
    pub fn clear(&mut self) {
        self.offsets = Vec::new();
        self.cids = Vec::new();
    }
}

/// What [`build_library`] wrote, also recorded as `empirical_library.json` in its directory.
#[derive(Clone, Debug, Serialize)]
pub struct EmpiricalLibrary {
    pub precursors: String,
    pub fragments: String,
    /// `lib_fragments_predicted.parquet`: the rows of `fragments` with the library's
    /// `predicted_intensity`, written under [`BuildParams::predicted_fragments`] when the
    /// empirical update changed any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fragments_predicted: Option<String>,
    /// Target precursors accepted experiment-wide in the first pass.
    pub entries: u64,
    pub targets: u64,
    pub decoys: u64,
    pub fragment_rows: u64,
    /// The `source` every run's apexes were mapped onto.
    pub reference_source: Option<u32>,
    /// Runs with at least one confident apex, aligned onto the reference (the reference
    /// included).
    pub runs_aligned: usize,
    /// Runs with confident apexes but fewer than `MIN_SHARED` shared with the reference.
    pub runs_unaligned: usize,
    /// Entries accepted in no single run, which take their winning row's apex, mapped onto the
    /// reference.
    pub entries_from_winner: u64,
    /// Entries the library has no paired decoy for; they are searched without one.
    pub entries_without_decoy: u64,
    /// Median number of runs behind an entry's consensus.
    pub median_observations: f64,
    pub q: f64,
    /// The consensus 1/K0, when any run had an apex 1/K0; absent on a 3D experiment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub im: Option<ImConsensusSummary>,
    /// The second pass against the first ([`diagnose`]), written after the pooled
    /// second-pass rescore on an experiment with ion mobility.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Diagnostics>,
    /// Per-run empirical Pass-2 RT calibration summary (`consensus_irt -> run_rt`), by source.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub run_rt_summary: BTreeMap<u32, EmpiricalRunRtSummary>,
    /// The directory the library was written to.
    #[serde(skip)]
    pub dir: String,
    /// The entries, ascending: the first pass's accepted target candidate ids.
    #[serde(skip)]
    pub entry_ids: Vec<u32>,
    /// For every row of the empirical library, by its new `candidate_id`, the original id of
    /// the entry it belongs to: the row's own id for a target, its paired target's for a
    /// decoy.
    #[serde(skip)]
    pub entry_of: Vec<u32>,
    /// Every `(source, candidate)` target the first pass accepted in its run
    /// (`run_psm_q <= q`), entries or not, stored in CSR layout by source.
    #[serde(skip)]
    pub first_pass_accepted: AcceptedBySource,
    /// Fitted per-run empirical Pass-2 RT calibrations (`consensus_irt -> run_rt`), by source.
    /// Absent for runs with fewer than `MIN_SHARED` anchors or when `second_pass_empirical_rt`
    /// is disabled; those runs fall back to `rt-im-train`.
    #[serde(skip)]
    pub run_rt: BTreeMap<u32, EmpiricalRunRt>,
    /// Fitted per-run empirical Pass-2 1/K0 calibrations (`consensus_im -> run_im` with
    /// 30-bin RT-dependent TIMS drift), by source. Empty on 3D runs or when
    /// `mbr.second_pass_empirical_rt` is disabled; those runs fall back to `rt-im-train`.
    #[serde(skip)]
    pub run_im: BTreeMap<u32, EmpiricalRunIm>,
}

/// How the consensus 1/K0 was formed (`empirical_library.json`, `im`).
#[derive(Clone, Debug, Serialize)]
pub struct ImConsensusSummary {
    /// The run every run's 1/K0 was moved onto: the retention-time reference.
    pub reference_source: Option<u32>,
    /// Runs moved onto the reference by their median offset, the reference included.
    pub runs_aligned: usize,
    /// Runs with apex 1/K0 values but fewer than `MIN_SHARED` shared with the reference.
    pub runs_unaligned: usize,
    /// Each aligned run's offset (reference minus run, median over the shared precursors),
    /// by `source`; the reference's is 0.
    pub offsets: BTreeMap<u32, f64>,
    /// Entries whose 1/K0 is the median over their runs.
    pub entries_from_runs: u64,
    /// Entries with no confident run that has a 1/K0, which take their winning row's, moved by
    /// that run's offset.
    pub entries_from_winner: u64,
    /// Entries with no finite 1/K0 at all, which keep the library's `predicted_im`.
    pub entries_without_im: u64,
}

/// The second pass against the first, per run and pooled (`empirical_library.json`,
/// `diagnostics`). Rows are scored rows at `run_psm_q <= q`; a decoy belongs to the entry it
/// is paired with. A run is an anchor run of an entry when the first pass accepted that
/// entry in that run.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Diagnostics {
    pub q: f64,
    pub runs: Vec<RunDiagnostics>,
    /// Accepted second-pass targets and decoys in their entry's anchor runs.
    pub targets_anchor: u64,
    pub decoys_anchor: u64,
    /// The same in the other runs, where the first pass did not accept the entry.
    pub targets_non_anchor: u64,
    pub decoys_non_anchor: u64,
    /// `decoys_anchor / targets_anchor`; `None` without targets.
    pub decoy_fraction_anchor: Option<f64>,
    /// `decoys_non_anchor / targets_non_anchor`; `None` without targets.
    pub decoy_fraction_non_anchor: Option<f64>,
}

/// One run of [`Diagnostics`]: targets accepted by each pass, and the difference.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RunDiagnostics {
    pub source: u32,
    pub first_pass_accepted: u64,
    pub second_pass_accepted: u64,
    /// Accepted by the second pass and not by the first in this run.
    pub new: u64,
    /// Accepted by the first pass and not by the second, among the library's entries.
    pub dropped_in_library: u64,
    /// Accepted by the first pass in this run but not experiment-wide, so not searched again.
    pub dropped_outside_library: u64,
}

/// Fewest shared pairs each extrapolation slope of a [`Curve`] spans. A bin of a curve fitted on
/// a few hundred pairs holds 2 or 3 of them, and the slope through the two outer bin medians
/// alone is then noise.
const OUTER_SLOPE_PAIRS: usize = 20;

/// A monotone binned-median curve mapping one run's retention times onto the reference's.
#[derive(Clone, Debug)]
pub(crate) struct Curve {
    cx: Vec<f64>,
    cy: Vec<f64>,
    /// Bins between the two medians each extrapolation slope runs through: enough for
    /// `OUTER_SLOPE_PAIRS` pairs, so 1 from `ALIGN_BINS * OUTER_SLOPE_PAIRS` pairs on.
    edge: usize,
}

fn median_sorted(v: &[f64]) -> f64 {
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    let frac = pos - lo as f64;
    v[lo] + frac * (v[hi] - v[lo])
}

/// Fit one inverse monotone binned-median curve (`consensus_irt -> run_rt`) and residual-based
/// Pass-2 extraction tolerances per run from the first pass's confident target observations.
///
/// Prefers anchors observed in >= 2 runs (true cross-run RT scatter) whenever a run has at
/// least `MIN_SHARED` of them; otherwise falls back to all first-pass anchors of that run if
/// at least `MIN_SHARED` exist. Runs with fewer than `MIN_SHARED` anchors are omitted so the
/// caller falls back to `rt-im-train`.
/// Adaptive monotone-curve bin count (~150 anchors/bin, clamped to `[ALIGN_BINS, 400]`).
const ALIGN_BINS_MAX: usize = 400;
const ALIGN_ANCHORS_PER_BIN: usize = 150;
/// Iterative consensus-RT refinement passes: pass 1 aligns runs to the reference run;
/// pass 2 re-aligns every run directly to the cross-run consensus RT.
const CONSENSUS_ITERS: usize = 2;
/// Bin count bounds for the non-monotone RT-dependent TIMS drift curve `delta_im(run_rt)`
/// (~100 anchors/bin, clamped to `[5, 30]` so sparse single-cell runs stay smooth).
const IM_RT_DRIFT_BINS_MIN: usize = 5;
const IM_RT_DRIFT_BINS: usize = 30;
const IM_RT_DRIFT_ANCHORS_PER_BIN: usize = 100;
/// Minimum hard 1/K0 extraction half-width (V s cm^-2) under empirical Pass-1 1/K0 calibration.
const EMPIRICAL_IM_WINDOW_MIN: f64 = 0.015;

fn adaptive_bins(n: usize) -> usize {
    (n / ALIGN_ANCHORS_PER_BIN).clamp(ALIGN_BINS, ALIGN_BINS_MAX)
}

fn im_drift_bins(n: usize) -> usize {
    (n / IM_RT_DRIFT_ANCHORS_PER_BIN).clamp(IM_RT_DRIFT_BINS_MIN, IM_RT_DRIFT_BINS)
}

fn fit_empirical_run_ims(
    obs_im: &[(u32, u32, f64)],
    scan_obs: &BTreeMap<(u32, u32), Obs>,
    im_cons: &BTreeMap<u32, f64>,
    im_counts: &BTreeMap<u32, (f64, u32)>,
    enabled: bool,
) -> BTreeMap<u32, EmpiricalRunIm> {
    if !enabled || obs_im.is_empty() || im_cons.is_empty() {
        return BTreeMap::new();
    }
    // Per run: (im_cons, im_obs, run_rt)
    let mut by_run_cross: BTreeMap<u32, Vec<(f64, f64, f64)>> = BTreeMap::new();
    let mut by_run_all: BTreeMap<u32, Vec<(f64, f64, f64)>> = BTreeMap::new();
    for &(s, c, y) in obs_im {
        if !y.is_finite() {
            continue;
        }
        let Some(&x) = im_cons.get(&c) else { continue };
        if !x.is_finite() {
            continue;
        }
        let rt = scan_obs.get(&(s, c)).map_or(f64::NAN, |o| o.rt);
        by_run_all.entry(s).or_default().push((x, y, rt));
        if im_counts.get(&c).is_some_and(|&(_, n)| n >= 2) {
            by_run_cross.entry(s).or_default().push((x, y, rt));
        }
    }
    let mut out = BTreeMap::new();
    for (s, all_rows) in by_run_all {
        let cross_rows = by_run_cross.remove(&s).unwrap_or_default();
        let rows = if cross_rows.len() >= MIN_SHARED {
            cross_rows
        } else if all_rows.len() >= MIN_SHARED {
            all_rows
        } else {
            continue;
        };
        let mut diffs: Vec<f64> = rows.iter().map(|&(x, y, _)| y - x).collect();
        diffs.sort_by(f64::total_cmp);
        let offset = median_sorted(&diffs);
        let drift_pairs: Vec<(f64, f64)> = rows
            .iter()
            .filter(|&&(_, _, rt)| rt.is_finite())
            .map(|&(x, y, rt)| (rt, (y - x) - offset))
            .collect();
        let rt_drift = (drift_pairs.len() >= MIN_SHARED).then(|| {
            let bins = im_drift_bins(drift_pairs.len());
            Curve::fit_nonmonotone(drift_pairs, bins)
        });
        let mut res: Vec<f64> = rows
            .iter()
            .map(|&(x, y, rt)| {
                let d = match (&rt_drift, rt.is_finite()) {
                    (Some(c), true) => c.map(rt),
                    _ => 0.0,
                };
                (y - (x + offset + d)).abs()
            })
            .filter(|r| r.is_finite())
            .collect();
        if res.is_empty() {
            continue;
        }
        res.sort_by(f64::total_cmp);
        let med_abs = median_sorted(&res);
        let sigma_mad_im = 1.4826 * med_abs;
        let p95_im = quantile_sorted(&res, 0.95);
        let p995_im = quantile_sorted(&res, 0.995);
        let w_im = p995_im.min(3.5 * p95_im).max(EMPIRICAL_IM_WINDOW_MIN);
        out.insert(
            s,
            EmpiricalRunIm {
                offset,
                rt_drift,
                n_anchors: rows.len(),
                sigma_mad_im,
                p95_im,
                p995_im,
                w_im,
            },
        );
    }
    out
}

fn fit_empirical_run_rts(
    obs: &[(u32, u32, f64)],
    irt: &BTreeMap<u32, f32>,
    cons_rt: &BTreeMap<u32, (f32, u32)>,
    opts: EmpiricalRtOptions,
) -> BTreeMap<u32, EmpiricalRunRt> {
    if !opts.enabled || obs.is_empty() || irt.is_empty() {
        return BTreeMap::new();
    }
    let mut by_run_cross: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();
    let mut by_run_all: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();
    for &(s, c, y) in obs {
        if !y.is_finite() {
            continue;
        }
        let Some(&x32) = irt.get(&c) else {
            continue;
        };
        let x = f64::from(x32);
        if !x.is_finite() {
            continue;
        }
        by_run_all.entry(s).or_default().push((x, y));
        if cons_rt.get(&c).is_some_and(|&(_, n)| n >= 2) {
            by_run_cross.entry(s).or_default().push((x, y));
        }
    }
    let mut out = BTreeMap::new();
    for (s, all_pairs) in by_run_all {
        let cross_pairs = by_run_cross.remove(&s).unwrap_or_default();
        let (pairs, cross_run_anchors) = if cross_pairs.len() >= MIN_SHARED {
            (cross_pairs, true)
        } else if all_pairs.len() >= MIN_SHARED {
            (all_pairs, false)
        } else {
            continue;
        };
        let bins = adaptive_bins(pairs.len());
        let curve = Curve::fit(pairs.clone(), bins);
        let mut res: Vec<f64> = pairs
            .iter()
            .map(|&(x, y)| (y - curve.map(x)).abs())
            .filter(|r| r.is_finite())
            .collect();
        if res.is_empty() {
            continue;
        }
        res.sort_by(f64::total_cmp);
        let median_abs_s = median_sorted(&res);
        let sigma_mad_s = 1.4826 * median_abs_s;
        let p95_s = quantile_sorted(&res, 0.95);
        let p99_s = quantile_sorted(&res, 0.99);
        let p995_s = quantile_sorted(&res, 0.995);
        // Cap p99.5 at 3.5 * p95 so a 1-2% absent-species Pass-1 false-anchor tail cannot
        // blow up the hard window while clean heavy-tailed runs keep their full p99.5.
        let w_rt_s = p995_s.min(3.5 * p95_s).max(opts.rt_window_min_s);
        let apex_rt_prior_s = if opts.apex_rt_prior_sigma > 0.0 {
            (opts.apex_rt_prior_sigma * sigma_mad_s).max(0.5)
        } else {
            0.0
        };
        let apex_count_tol = (apex_rt_prior_s > 0.0)
            .then_some(opts.apex_count_tol)
            .flatten();
        out.insert(
            s,
            EmpiricalRunRt {
                curve,
                summary: EmpiricalRunRtSummary {
                    n_anchors: pairs.len(),
                    cross_run_anchors,
                    median_abs_s,
                    sigma_mad_s,
                    p95_s,
                    p99_s,
                    p995_s,
                    w_rt_s,
                    apex_rt_prior_s,
                    apex_count_tol,
                },
            },
        );
    }
    out
}

impl Curve {
    /// Fit on `(x, y)` pairs: sorted by x, cut into `bins` equal-count bins, the median x and
    /// the median y of each bin, then y made non-decreasing.
    pub(crate) fn fit(mut pairs: Vec<(f64, f64)>, bins: usize) -> Curve {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let n = pairs.len();
        let (mut cx, mut cy) = (Vec::with_capacity(bins), Vec::with_capacity(bins));
        let mut smallest = usize::MAX;
        for b in 0..bins {
            let (lo, hi) = (b * n / bins, (b + 1) * n / bins);
            if hi <= lo {
                continue;
            }
            smallest = smallest.min(hi - lo);
            let xs: Vec<f64> = pairs[lo..hi].iter().map(|p| p.0).collect();
            let mut ys: Vec<f64> = pairs[lo..hi].iter().map(|p| p.1).collect();
            ys.sort_by(f64::total_cmp);
            cx.push(median_sorted(&xs));
            cy.push(median_sorted(&ys));
        }
        for i in 1..cy.len() {
            if cy[i] < cy[i - 1] {
                cy[i] = cy[i - 1];
            }
        }
        Curve {
            cx,
            cy,
            edge: OUTER_SLOPE_PAIRS.div_ceil(smallest),
        }
    }

    /// Non-monotone binned-median curve for smooth drift functions such as `delta_im(RT)`.
    /// Flat clamping outside `[cx[0], cx[n-1]]` avoids noisy linear extrapolation of small drifts.
    pub(crate) fn fit_nonmonotone(mut pairs: Vec<(f64, f64)>, bins: usize) -> Curve {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let n = pairs.len();
        let (mut cx, mut cy) = (Vec::with_capacity(bins), Vec::with_capacity(bins));
        for b in 0..bins {
            let (lo, hi) = (b * n / bins, (b + 1) * n / bins);
            if hi <= lo {
                continue;
            }
            let xs: Vec<f64> = pairs[lo..hi].iter().map(|p| p.0).collect();
            let mut ys: Vec<f64> = pairs[lo..hi].iter().map(|p| p.1).collect();
            ys.sort_by(f64::total_cmp);
            cx.push(median_sorted(&xs));
            cy.push(median_sorted(&ys));
        }
        // edge = 0 signals flat clamping outside the outer bins in `map_clamped` or small slope
        Curve { cx, cy, edge: 0 }
    }

    /// Linear interpolation between the bin medians, and linear extrapolation past the outer
    /// ones along the slope to the median `edge` bins inward (or flat clamping when `edge == 0`).
    pub(crate) fn map(&self, x: f64) -> f64 {
        let (cx, cy) = (&self.cx, &self.cy);
        let n = cx.len();
        match n {
            0 => return x,
            1 => return cy[0] + (x - cx[0]),
            _ => {}
        }
        if self.edge == 0 {
            if x <= cx[0] {
                return cy[0];
            }
            if x >= cx[n - 1] {
                return cy[n - 1];
            }
        }
        let slope = |a: usize, b: usize| (cy[b] - cy[a]) / (cx[b] - cx[a]).max(1e-9);
        let k = self.edge.min(n - 1);
        if x <= cx[0] {
            return cy[0] + (x - cx[0]) * slope(0, k);
        }
        if x >= cx[n - 1] {
            return cy[n - 1] + (x - cx[n - 1]) * slope(n - 1 - k, n - 1);
        }
        let k = cx.partition_point(|&c| c <= x);
        let t = (x - cx[k - 1]) / (cx[k] - cx[k - 1]);
        cy[k - 1] + t * (cy[k] - cy[k - 1])
    }
}

/// How one run's values are put on the reference run's scale: retention time by a curve,
/// 1/K0 by a constant offset.
enum Align {
    Curve(Curve),
    Offset(f64),
}

impl Align {
    fn map(&self, x: f64) -> f64 {
        match self {
            Align::Curve(c) => c.map(x),
            Align::Offset(d) => x + d,
        }
    }
}

/// What [`consensus_onto`] returns.
struct Onto {
    /// Per candidate, the median on the reference's scale and the number of runs behind it.
    medians: BTreeMap<u32, (f64, u32)>,
    aligned: usize,
    unaligned: usize,
    /// Each aligned non-reference run's alignment, by source.
    maps: BTreeMap<u32, Align>,
}

/// Every run's values of `obs` (`(source, candidate_id, value)`, one per pair) moved onto
/// run `ref_s`, by the alignment `fit` makes from the `(run, reference)` pairs of the
/// candidates the two share (at least `MIN_SHARED`), then the median per candidate with the
/// number of runs behind it. A run sharing fewer keeps its own scale and is counted as
/// unaligned.
fn consensus_onto(
    obs: &[(u32, u32, f64)],
    ref_s: u32,
    fit: impl Fn(Vec<(f64, f64)>) -> Align,
) -> Onto {
    let mut by_run: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
    for &(s, c, v) in obs {
        by_run.entry(s).or_default().push((c, v));
    }
    let ref_v: HashMap<u32, f64> = by_run
        .get(&ref_s)
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default();
    let mut mapped: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut maps: BTreeMap<u32, Align> = BTreeMap::new();
    let (mut aligned, mut unaligned) = (0usize, 0usize);
    for (&s, v) in &by_run {
        let align = if s == ref_s {
            None
        } else {
            let shared: Vec<(f64, f64)> = v
                .iter()
                .filter_map(|&(c, x)| ref_v.get(&c).map(|&r| (x, r)))
                .collect();
            if shared.len() >= MIN_SHARED {
                Some(fit(shared))
            } else {
                unaligned += 1;
                None
            }
        };
        if s == ref_s || align.is_some() {
            aligned += 1;
        }
        for &(c, x) in v {
            let m = align.as_ref().map_or(x, |a| a.map(x));
            mapped.entry(c).or_default().push(m);
        }
        if let Some(a) = align {
            maps.insert(s, a);
        }
    }
    let medians = mapped
        .into_iter()
        .map(|(c, mut v)| {
            v.sort_by(f64::total_cmp);
            (c, (median_sorted(&v), v.len() as u32))
        })
        .collect();
    Onto {
        medians,
        aligned,
        unaligned,
        maps,
    }
}

/// The consensus retention time of every candidate in `obs` (`(source, candidate_id, apex)`,
/// one per pair), on the reference run's scale, with the number of runs behind it.
pub(crate) struct Consensus {
    pub rt: BTreeMap<u32, (f32, u32)>,
    pub reference: Option<u32>,
    pub aligned: usize,
    pub unaligned: usize,
    /// Each aligned non-reference run's curve onto the reference, by source.
    pub curves: BTreeMap<u32, Curve>,
}

/// The run with the most confident apexes in `obs`, the lowest source on a tie.
fn reference_of(obs: &[(u32, u32, f64)]) -> Option<u32> {
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for &(s, _, _) in obs {
        *counts.entry(s).or_default() += 1;
    }
    let mut reference: Option<(u32, usize)> = None;
    for (&s, &n) in &counts {
        if reference.is_none_or(|(_, m)| n > m) {
            reference = Some((s, n));
        }
    }
    reference.map(|r| r.0)
}

/// The retention-time alignment [`consensus`] fits, by run: the reference run and the curve
/// of every other run that shares at least `MIN_SHARED` of the candidates in `obs` (`(source,
/// candidate_id, apex)`) with it. The reference, and a run without a curve, keep their own
/// scale.
pub(crate) fn alignment(obs: &[(u32, u32, f64)]) -> (Option<u32>, BTreeMap<u32, Curve>) {
    let c = consensus(obs);
    (c.reference, c.curves)
}

pub(crate) fn consensus(obs: &[(u32, u32, f64)]) -> Consensus {
    let Some(ref_s) = reference_of(obs) else {
        return Consensus {
            rt: BTreeMap::new(),
            reference: None,
            aligned: 0,
            unaligned: 0,
            curves: BTreeMap::new(),
        };
    };
    let Onto {
        mut medians,
        mut aligned,
        mut unaligned,
        mut maps,
    } = consensus_onto(obs, ref_s, |shared| {
        let bins = adaptive_bins(shared.len());
        Align::Curve(Curve::fit(shared, bins))
    });
    if CONSENSUS_ITERS > 1 {
        let mut by_run: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
        for &(s, c, v) in obs {
            by_run.entry(s).or_default().push((c, v));
        }
        for _ in 1..CONSENSUS_ITERS {
            let cons_ref: HashMap<u32, f64> = medians.iter().map(|(&c, &(v, _))| (c, v)).collect();
            let mut mapped: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
            let mut new_maps: BTreeMap<u32, Align> = BTreeMap::new();
            let (mut al, mut unal) = (0usize, 0usize);
            for (&s, v) in &by_run {
                let shared: Vec<(f64, f64)> = v
                    .iter()
                    .filter_map(|&(c, x)| cons_ref.get(&c).map(|&r| (x, r)))
                    .collect();
                let align = if shared.len() >= MIN_SHARED {
                    let bins = adaptive_bins(shared.len());
                    Some(Align::Curve(Curve::fit(shared, bins)))
                } else {
                    unal += 1;
                    None
                };
                if align.is_some() {
                    al += 1;
                }
                for &(c, x) in v {
                    let m = align.as_ref().map_or(x, |a| a.map(x));
                    mapped.entry(c).or_default().push(m);
                }
                if let Some(a) = align {
                    new_maps.insert(s, a);
                }
            }
            medians = mapped
                .into_iter()
                .map(|(c, mut v)| {
                    v.sort_by(f64::total_cmp);
                    (c, (median_sorted(&v), v.len() as u32))
                })
                .collect();
            aligned = al;
            unaligned = unal;
            maps = new_maps;
        }
    }
    Consensus {
        rt: medians
            .into_iter()
            .map(|(c, (v, n))| (c, (v as f32, n)))
            .collect(),
        reference: Some(ref_s),
        aligned,
        unaligned,
        curves: maps
            .into_iter()
            .filter_map(|(s, a)| match a {
                Align::Curve(c) => Some((s, c)),
                Align::Offset(_) => None,
            })
            .collect(),
    }
}

/// The consensus 1/K0 of every candidate in `obs` (`(source, candidate_id, apex 1/K0)`), on
/// the scale of run `reference` (the retention-time reference, so both consensus values
/// refer to one run): each other run is moved by its median offset, reference minus run,
/// over the candidates it shares with the reference.
pub(crate) struct ImConsensus {
    pub im: BTreeMap<u32, (f64, u32)>,
    pub aligned: usize,
    pub unaligned: usize,
    pub offsets: BTreeMap<u32, f64>,
}

pub(crate) fn consensus_im(obs: &[(u32, u32, f64)], reference: u32) -> ImConsensus {
    let Onto {
        medians: im,
        aligned,
        unaligned,
        maps,
    } = consensus_onto(obs, reference, |shared| {
        let mut d: Vec<f64> = shared.iter().map(|&(x, r)| r - x).collect();
        d.sort_by(f64::total_cmp);
        Align::Offset(median_sorted(&d))
    });
    let mut offsets: BTreeMap<u32, f64> = maps
        .into_iter()
        .map(|(s, a)| match a {
            Align::Offset(d) => (s, d),
            Align::Curve(_) => unreachable!("1/K0 is aligned by an offset"),
        })
        .collect();
    if obs.iter().any(|&(s, _, _)| s == reference) {
        offsets.insert(reference, 0.0);
    }
    ImConsensus {
        im,
        aligned,
        unaligned,
        offsets,
    }
}

pub(crate) fn f64_col(b: &RecordBatch, name: &str, path: &str) -> Result<Float64Array> {
    let ix = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("{path} has no {name} column"))?;
    let a: ArrayRef = cast(b.column(ix), &DataType::Float64)?;
    Ok(a.as_any()
        .downcast_ref::<Float64Array>()
        .expect("cast to f64")
        .clone())
}

pub(crate) fn u32_col(b: &RecordBatch, name: &str, path: &str) -> Result<UInt32Array> {
    let ix = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("{path} has no {name} column"))?;
    b.column(ix)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .cloned()
        .ok_or_else(|| anyhow!("{path}: {name} is not u32"))
}

fn i64_col(b: &RecordBatch, name: &str, path: &str) -> Result<Int64Array> {
    let ix = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("{path} has no {name} column"))?;
    let a: ArrayRef = cast(b.column(ix), &DataType::Int64)?;
    Ok(a.as_any()
        .downcast_ref::<Int64Array>()
        .expect("cast to i64")
        .clone())
}

pub(crate) fn str_col(b: &RecordBatch, name: &str, path: &str) -> Result<StringArray> {
    let ix = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("{path} has no {name} column"))?;
    let a: ArrayRef = cast(b.column(ix), &DataType::Utf8)?;
    Ok(a.as_any()
        .downcast_ref::<StringArray>()
        .expect("cast to utf8")
        .clone())
}

fn label_col(b: &RecordBatch, path: &str) -> Result<StringArray> {
    str_col(b, "label", path)
}

/// A first-pass per-run observation: apex RT (kept `f64` for bit-identical alignment) and
/// `selected_peak_rank` (0 for a table without the column).
#[derive(Clone, Copy, Debug)]
struct Obs {
    rt: f64,
    rank: i32,
}

/// A first-pass experiment-wide winning observation: apex RT, `source`, and `selected_peak_rank`.
#[derive(Clone, Copy, Debug)]
struct WinnerObs {
    rt: f64,
    source: u32,
    rank: i32,
}

/// The first pass's entries and observations, from one streaming pass over its scored table:
/// the entries (sorted), every `(source, candidate)` apex at `run_psm_q <= q` (the row with the
/// lowest `run_psm_q` where a pair has several), and each entry's winning row.
struct Scan {
    entries: Vec<u32>,
    obs: BTreeMap<(u32, u32), Obs>,
    winner: BTreeMap<u32, WinnerObs>,
}

fn scan_scored(path: &str, q: f64) -> Result<Scan> {
    let t = TableFile::open(path)?;
    let with_rank = t.has_column("selected_peak_rank");
    let mut cols = vec![
        "candidate_id",
        "source",
        "label",
        "run_psm_q",
        "precursor_q",
        "apex_rt",
    ];
    if with_rank {
        cols.push("selected_peak_rank");
    }
    let mut entries: Vec<u32> = Vec::new();
    let mut obs: BTreeMap<(u32, u32), Obs> = BTreeMap::new();
    let mut obs_q: HashMap<(u32, u32), f64> = HashMap::new();
    let mut winner: BTreeMap<u32, WinnerObs> = BTreeMap::new();
    let mut winner_q: HashMap<u32, f64> = HashMap::new();
    for b in t.batches(Some(&cols), BATCH_ROWS)? {
        let b = b?;
        let cid = u32_col(&b, "candidate_id", path)?;
        let src = u32_col(&b, "source", path)?;
        let label = label_col(&b, path)?;
        let run_q = f64_col(&b, "run_psm_q", path)?;
        let prec_q = f64_col(&b, "precursor_q", path)?;
        let apex = f64_col(&b, "apex_rt", path)?;
        let rank: Option<Int32Array> = if with_rank {
            let ix = b.schema().index_of("selected_peak_rank")?;
            let a: ArrayRef = cast(b.column(ix), &DataType::Int32)?;
            Some(
                a.as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("cast to i32")
                    .clone(),
            )
        } else {
            None
        };
        for i in 0..b.num_rows() {
            if !label.is_valid(i) || label.value(i) != "target" || !apex.is_valid(i) {
                continue;
            }
            let rt = apex.value(i);
            if !rt.is_finite() {
                continue;
            }
            let c = cid.value(i);
            let s = src.value(i);
            let r = rank
                .as_ref()
                .map_or(0, |a| if a.is_valid(i) { a.value(i) } else { 0 });
            if prec_q.is_valid(i) && prec_q.value(i) <= q {
                entries.push(c);
                let pq = prec_q.value(i);
                if winner_q.get(&c).is_none_or(|&wq| pq < wq) {
                    winner_q.insert(c, pq);
                    winner.insert(
                        c,
                        WinnerObs {
                            rt,
                            source: s,
                            rank: r,
                        },
                    );
                }
            }
            if run_q.is_valid(i) && run_q.value(i) <= q {
                let rq = run_q.value(i);
                let key = (s, c);
                if obs_q.get(&key).is_none_or(|&oq| rq < oq) {
                    obs_q.insert(key, rq);
                    obs.insert(key, Obs { rt, rank: r });
                }
            }
        }
    }
    drop(obs_q);
    drop(winner_q);
    entries.sort_unstable();
    entries.dedup();
    Ok(Scan {
        entries,
        obs,
        winner,
    })
}

/// Maximum concurrent `psms_extracted.parquet` readers during consensus 1/K0 collection
/// (matches `MAX_EMPIRICAL_CHROM_READERS`).
const MAX_APEX_IM_READERS: usize = 6;

/// Stream apex 1/K0 values for one source's sorted unique `(candidate_id, peak_rank)` keys.
/// Inserts into `local` before filtering `is_finite()` so last-row-wins matches
/// `extract::apex_im_where`, and flattens in ascending `(c, r)` order so the largest `r` wins
/// when one `(s, c)` appears at two ranks.
fn read_source_apex_im(
    s: u32,
    keys: &[(u32, i32)],
    psms_extracted: &[String],
) -> Result<Vec<((u32, u32), f64)>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let Some(path) = psms_extracted.get(s as usize) else {
        return Ok(Vec::new());
    };
    if !std::path::Path::new(path).exists() {
        return Ok(Vec::new());
    }
    let t = TableFile::open(path)?;
    if !t.has_column("ms1_apex_im") || !t.has_column("apex_im") || t.nrows == 0 {
        return Ok(Vec::new());
    }
    let has_peak_rank = t.has_column("peak_rank");
    if t.schema.field_with_name("apex_im")?.data_type() != &DataType::Float64 {
        bail!("{path}: apex_im is not f64");
    }
    if t.schema.field_with_name("candidate_id")?.data_type() != &DataType::UInt32 {
        bail!("{path}: candidate_id is not u32");
    }
    if has_peak_rank && t.schema.field_with_name("peak_rank")?.data_type() != &DataType::Int32 {
        bail!("{path}: peak_rank is not i32");
    }
    let cols: &[&str] = if has_peak_rank {
        &["candidate_id", "peak_rank", "apex_im"]
    } else {
        &["candidate_id", "apex_im"]
    };
    let min_c = keys[0].0;
    let max_c = keys[keys.len() - 1].0;
    let mut local: BTreeMap<(u32, i32), f64> = BTreeMap::new();
    let mut row_offset = 0usize;
    for b in t.batches(Some(cols), BATCH_ROWS)? {
        let b = b?;
        let im_idx = b.schema().index_of("apex_im")?;
        let im = b
            .column(im_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow!("{path}: apex_im is not f64"))?;
        if im.null_count() < b.num_rows() {
            let cid_idx = b.schema().index_of("candidate_id")?;
            let cid = b
                .column(cid_idx)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("{path}: candidate_id is not u32"))?;
            require_no_nulls(cid, "candidate_id", path, row_offset)?;
            let rank = if has_peak_rank {
                let r_idx = b.schema().index_of("peak_rank")?;
                let r = b
                    .column(r_idx)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| anyhow!("{path}: peak_rank is not i32"))?;
                require_no_nulls(r, "peak_rank", path, row_offset)?;
                Some(r)
            } else {
                None
            };
            let cid_vals = cid.values();
            let im_vals = im.values();
            let im_has_nulls = im.null_count() > 0;
            let rank_vals = rank.map(|a| a.values());
            for i in 0..b.num_rows() {
                if im_has_nulls && im.is_null(i) {
                    continue;
                }
                let c = cid_vals[i];
                if c < min_c || c > max_c {
                    continue;
                }
                let r = rank_vals.map_or(0, |rv| rv[i]);
                if keys.binary_search(&(c, r)).is_ok() {
                    local.insert((c, r), im_vals[i]);
                }
            }
        }
        row_offset += b.num_rows();
    }
    Ok(local
        .into_iter()
        .filter(|(_, v)| v.is_finite())
        .map(|((c, _), v)| ((s, c), v))
        .collect())
}

/// The apex 1/K0 of the observations and winners the consensus needs, streamed per source in
/// bounded parallel waves from each source's `psms_extracted`. Only tables that carry the
/// 1/K0 evidence (`ms1_apex_im`, v4) are read, so a 3D experiment exits after one footer open.
fn apex_im_of(
    scan: &Scan,
    is_entry: impl Fn(u32) -> bool,
    psms_extracted: &[String],
) -> Result<BTreeMap<(u32, u32), f64>> {
    let mut wanted: BTreeMap<u32, Vec<(u32, i32)>> = BTreeMap::new();
    for (&(s, c), o) in &scan.obs {
        if is_entry(c) {
            wanted.entry(s).or_default().push((c, o.rank));
        }
    }
    for (&c, w) in &scan.winner {
        wanted.entry(w.source).or_default().push((c, w.rank));
    }
    let mut wanted: Vec<(u32, Vec<(u32, i32)>)> = wanted.into_iter().collect();
    for (_, keys) in &mut wanted {
        keys.sort_unstable();
        keys.dedup();
    }
    let readers = rayon::current_num_threads().clamp(1, MAX_APEX_IM_READERS);
    let mut out: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    type ApexImPart = Vec<((u32, u32), f64)>;
    for wave in wanted.chunks(readers) {
        let parts: Vec<Result<ApexImPart>> = wave
            .par_iter()
            .map(|(s, keys)| read_source_apex_im(*s, keys, psms_extracted))
            .collect();
        for part in parts {
            out.extend(part?);
        }
    }
    Ok(out)
}

/// Cap concurrent `lib_precursors.parquet` readers in `plan_rows`.
const MAX_PLAN_READERS: usize = 16;
const COMP_NONE: u32 = u32::MAX;
const COMP_EMPTY: u32 = 0;

/// Compact inline sorted mass-delta buffer (0 heap allocs for <= 4 mods).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CompKey {
    Inline { len: u8, vals: [i64; 4] },
    Heap(Box<[i64]>),
}

impl CompKey {
    #[inline]
    fn as_slice(&self) -> &[i64] {
        match self {
            CompKey::Inline { len, vals } => &vals[..(*len as usize)],
            CompKey::Heap(b) => b.as_ref(),
        }
    }

    fn of_slice(slice: &[i64]) -> Self {
        if slice.len() <= 4 {
            let mut vals = [0i64; 4];
            vals[..slice.len()].copy_from_slice(slice);
            CompKey::Inline {
                len: slice.len() as u8,
                vals,
            }
        } else {
            CompKey::Heap(slice.into())
        }
    }
}

/// Interns sorted modification delta vectors into `u32` ids (`COMP_EMPTY = 0`, `COMP_NONE = u32::MAX`).
struct CompInterner {
    ids: HashMap<CompKey, u32>,
    vals: Vec<Box<[i64]>>,
}

impl CompInterner {
    fn new() -> Self {
        let mut ids = HashMap::new();
        ids.insert(
            CompKey::Inline {
                len: 0,
                vals: [0; 4],
            },
            COMP_EMPTY,
        );
        Self {
            ids,
            vals: vec![Box::new([])],
        }
    }

    fn intern_key(&mut self, key: CompKey) -> u32 {
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }
        let id = u32::try_from(self.vals.len()).expect("composition id fits in u32");
        debug_assert!(id < COMP_NONE);
        let boxed: Box<[i64]> = key.as_slice().into();
        self.ids.insert(key, id);
        self.vals.push(boxed);
        id
    }

    fn intern_opt(&mut self, key: Option<CompKey>) -> u32 {
        match key {
            Some(k) => self.intern_key(k),
            None => COMP_NONE,
        }
    }

    fn remap_into(&self, dst: &mut CompInterner, out_map: &mut Vec<u32>) {
        out_map.clear();
        out_map.reserve(self.vals.len());
        for v in &self.vals {
            if v.is_empty() {
                out_map.push(COMP_EMPTY);
            } else {
                out_map.push(dst.intern_key(CompKey::of_slice(v)));
            }
        }
    }
}

#[inline]
fn parse_bracket_mass(s: &str, open: usize) -> Option<(f64, usize)> {
    let close = open + s[open..].find(']')?;
    let inner = &s[open + 1..close];
    let mass = if let Some(m) = mumdia_core::mass::unimod_mass(inner) {
        m
    } else {
        inner.parse::<f64>().ok().filter(|v| v.is_finite())?
    };
    Some((mass, close + 1))
}

/// Zero-alloc fast path matching `localise::hypotheses::composition_key` verbatim on all
/// valid and invalid ProForma-lite inputs (including `DECOY_`, lowercase, ambiguous residues,
/// terminal mods, duplicate brackets, and malformed numbers).
fn composition_key_fast(pf: &str) -> Option<CompKey> {
    let s = mumdia_core::constants::strip_decoy_prefix(pf);
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return None;
    }
    if !bytes.contains(&b'[') {
        if bytes
            .iter()
            .all(|&c| mumdia_core::constants::residue_mass(c).is_some())
        {
            return Some(CompKey::Inline {
                len: 0,
                vals: [0; 4],
            });
        }
        return None;
    }

    let mut inline = [0i64; 4];
    let mut ilen = 0usize;
    let mut heap: Option<Vec<i64>> = None;
    let mut push_delta = |m: f64| {
        if m == 0.0 {
            return;
        }
        let d = (m * 1e4).round() as i64;
        if let Some(ref mut h) = heap {
            h.push(d);
        } else if ilen < 4 {
            inline[ilen] = d;
            ilen += 1;
        } else {
            let mut h = Vec::with_capacity(8);
            h.extend_from_slice(&inline);
            h.push(d);
            heap = Some(h);
        }
    };

    let mut i = 0usize;
    let mut n_term_mod = 0.0f64;
    let mut c_term_mod = 0.0f64;
    let mut has_residue = false;

    if bytes[0] == b'[' {
        let (m, next) = parse_bracket_mass(s, 0)?;
        if next < n && bytes[next] == b'-' {
            n_term_mod = m;
            i = next + 1;
        }
    }

    while i < n {
        let c = bytes[i];
        if c == b'-' {
            if i + 1 < n && bytes[i + 1] == b'[' {
                let (m, next) = parse_bracket_mass(s, i + 1)?;
                if !has_residue || next != n {
                    return None;
                }
                c_term_mod = m;
                i = next;
                continue;
            }
            return None;
        }
        mumdia_core::constants::residue_mass(c)?;
        has_residue = true;
        i += 1;
        if i < n && bytes[i] == b'[' {
            let (m, next) = parse_bracket_mass(s, i)?;
            push_delta(m);
            i = next;
        }
    }

    if !has_residue {
        return None;
    }
    push_delta(n_term_mod);
    push_delta(c_term_mod);

    if let Some(mut h) = heap {
        h.sort_unstable();
        Some(CompKey::Heap(h.into_boxed_slice()))
    } else {
        inline[..ilen].sort_unstable();
        Some(CompKey::Inline {
            len: ilen as u8,
            vals: inline,
        })
    }
}

/// Exact ordering equivalent to `Option<Vec<i64>>::cmp` (`None < Some([]) < Some([neg]) < Some([pos])`).
#[inline]
fn cmp_comp(a: u32, b: u32, store: &[Box<[i64]>]) -> std::cmp::Ordering {
    if a == b {
        return std::cmp::Ordering::Equal;
    }
    match (a == COMP_NONE, b == COMP_NONE) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (false, false) => store[a as usize].as_ref().cmp(store[b as usize].as_ref()),
        (true, true) => std::cmp::Ordering::Equal,
    }
}

/// One library row of a `(base_peptide_id, charge)` group, as the pairing reads it (24 B).
struct Member {
    /// Interned sorted modification deltas (`COMP_NONE` for unparseable, `COMP_EMPTY = 0`).
    comp_id: u32,
    peptidoform_id: u32,
    candidate_id: u32,
    precursor_mz: f64,
}

/// For each of `targets` the index of its decoy in `decoys`; both are sorted by
/// `(cmp_comp, peptidoform_id, candidate_id)`. A target is paired inside its modification
/// composition only: first with the decoy that shares its `peptidoform_id`, then, among the
/// rows that are left, by rank.
fn pair_members(targets: &[Member], decoys: &[Member], store: &[Box<[i64]>]) -> Vec<Option<usize>> {
    let mut used = vec![false; decoys.len()];
    let mut pair: Vec<Option<usize>> = vec![None; targets.len()];
    for (ti, t) in targets.iter().enumerate() {
        let from = decoys.partition_point(|d| {
            cmp_comp(d.comp_id, t.comp_id, store)
                .then_with(|| d.peptidoform_id.cmp(&t.peptidoform_id))
                .is_lt()
        });
        let shared = (from..decoys.len())
            .take_while(|&k| {
                decoys[k].comp_id == t.comp_id && decoys[k].peptidoform_id == t.peptidoform_id
            })
            .find(|&k| !used[k]);
        if let Some(k) = shared {
            used[k] = true;
            pair[ti] = Some(k);
        }
    }
    let mut next = 0usize;
    for (ti, t) in targets.iter().enumerate() {
        if pair[ti].is_some() {
            continue;
        }
        while next < decoys.len()
            && (used[next] || cmp_comp(decoys[next].comp_id, t.comp_id, store).is_lt())
        {
            next += 1;
        }
        if next < decoys.len() && decoys[next].comp_id == t.comp_id {
            used[next] = true;
            pair[ti] = Some(next);
            next += 1;
        }
    }
    pair
}

/// Split coalesced `(first, rows)` row-group spans into roughly `target_parts` handles on
/// row-group boundaries (single handle per span when stats are absent or single-group).
fn split_row_group_spans(
    t: &TableFile,
    spans: Vec<(usize, usize)>,
    target_parts: usize,
) -> Result<Vec<TableFile>> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let rg_rows: Vec<usize> = t
        .row_group_stats("candidate_id")
        .map(|s| s.iter().map(|g| g.rows).collect())
        .unwrap_or_default();
    if rg_rows.len() < 2 || rg_rows.iter().sum::<usize>() != t.nrows {
        return spans
            .into_iter()
            .map(|(first, rows)| t.span(first, rows))
            .collect();
    }
    let total_rows: usize = spans.iter().map(|s| s.1).sum();
    let target_rows = total_rows.div_ceil(target_parts.max(1)).max(1);
    let mut out = Vec::new();
    for (s_first, s_rows) in spans {
        let s_end = s_first + s_rows;
        let mut cur_start: Option<usize> = None;
        let mut cur_len = 0usize;
        let mut rg_pos = 0usize;
        for &r in &rg_rows {
            let rg_end = rg_pos + r;
            if rg_end > s_first && rg_pos < s_end {
                let lo = rg_pos.max(s_first);
                let hi = rg_end.min(s_end);
                let take = hi - lo;
                if take > 0 {
                    if cur_start.is_none() {
                        cur_start = Some(lo);
                    }
                    cur_len += take;
                    if cur_len >= target_rows {
                        out.push(t.span(cur_start.take().expect("start set"), cur_len)?);
                        cur_len = 0;
                    }
                }
            }
            rg_pos = rg_end;
        }
        if let Some(st) = cur_start {
            if cur_len > 0 {
                out.push(t.span(st, cur_len)?);
            }
        }
    }
    Ok(out)
}

trait ChargeKey: Copy + Eq + std::hash::Hash + Ord + Send + Sync {
    type Arr<'a>;
    fn read<'a>(b: &'a RecordBatch, path: &str) -> Result<Self::Arr<'a>>;
    fn get(arr: &Self::Arr<'_>, i: usize) -> Self;
}

impl ChargeKey for i32 {
    type Arr<'a> = &'a Int32Array;
    fn read<'a>(b: &'a RecordBatch, path: &str) -> Result<&'a Int32Array> {
        let ix = b
            .schema()
            .index_of("charge")
            .map_err(|_| anyhow!("{path} has no charge column"))?;
        b.column(ix)
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow!("{path}: charge is not i32"))
    }
    #[inline]
    fn get(arr: &&Int32Array, i: usize) -> i32 {
        (*arr).value(i)
    }
}

impl ChargeKey for i64 {
    type Arr<'a> = Int64Array;
    fn read(b: &RecordBatch, path: &str) -> Result<Int64Array> {
        i64_col(b, "charge", path)
    }
    #[inline]
    fn get(arr: &Int64Array, i: usize) -> i64 {
        arr.value(i)
    }
}

fn resolve_decoy_batch(
    col: &ArrayRef,
    path: &str,
    out: &mut Vec<bool>,
    memo: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    out.reserve(col.len());
    if let Some(view) = StrBatch::of(col) {
        match view {
            StrBatch::Plain(a) => {
                for i in 0..a.len() {
                    out.push(a.is_valid(i) && a.value(i) == "decoy");
                }
            }
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                memo.clear();
                memo.resize(values.len(), 0);
                for (i, &raw_key) in keys.iter().enumerate() {
                    if key_nulls.is_some_and(|nb| nb.is_null(i)) {
                        out.push(false);
                        continue;
                    }
                    let Some(idx) = usize::try_from(raw_key).ok().filter(|&v| v < values.len())
                    else {
                        out.push(false);
                        continue;
                    };
                    let mut flag = memo[idx];
                    if flag == 0 {
                        flag = if values.is_null(idx) || values.value(idx) != "decoy" {
                            1
                        } else {
                            2
                        };
                        memo[idx] = flag;
                    }
                    out.push(flag == 2);
                }
            }
        }
        return Ok(());
    }
    let a: ArrayRef = cast(col, &DataType::Utf8)
        .with_context(|| format!("{path}: label cannot be cast to utf8"))?;
    let sa = a
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("cast to utf8");
    for i in 0..sa.len() {
        out.push(sa.is_valid(i) && sa.value(i) == "decoy");
    }
    Ok(())
}

/// The rows the second pass keeps: every entry and the decoy paired with it, each mapped to
/// its entry (the original candidate id of the target), and the number of entries that have
/// no decoy.
fn plan_rows<T: Sync>(
    lib_precursors: &str,
    entries: &BTreeMap<u32, T>,
) -> Result<(BTreeMap<u32, u32>, u64)> {
    let ft = TableFile::open(lib_precursors)?;
    let charge_ty = ft
        .schema
        .field_with_name("charge")
        .map_err(|_| anyhow!("{lib_precursors} has no charge column"))?
        .data_type()
        .clone();
    if charge_ty == DataType::Int32 {
        plan_rows_typed::<i32>(&ft, lib_precursors, entries, false)
    } else {
        plan_rows_typed::<i64>(&ft, lib_precursors, entries, false)
    }
}

fn plan_rows_typed<Z: ChargeKey>(
    ft: &TableFile,
    lib_precursors: &str,
    entries: &BTreeMap<u32, impl Sync>,
    force_prefilter: bool,
) -> Result<(BTreeMap<u32, u32>, u64)> {
    for col in [
        "candidate_id",
        "peptidoform_id",
        "base_peptide_id",
        "peptidoform",
        "charge",
        "precursor_mz",
        "label",
    ] {
        ft.schema
            .index_of(col)
            .map_err(|_| anyhow!("{lib_precursors} has no {col} column"))?;
    }
    if entries.is_empty() || ft.nrows == 0 {
        return Ok((BTreeMap::new(), 0));
    }

    let want_cids: Vec<u32> = entries.keys().copied().collect();
    let want_bits = CidBitset::from_sorted(&want_cids);
    let readers = rayon::current_num_threads().clamp(1, MAX_PLAN_READERS);

    // Pass 1: row-group pruned scan for `(base_peptide_id, charge)` groups containing entries.
    let rg_spans = candidate_row_group_spans(ft, &want_cids);
    let pass1_spans = split_row_group_spans(ft, rg_spans, readers)?;
    let pass1_cols = ["candidate_id", "base_peptide_id", "charge"];
    let mut groups: HashSet<(u32, Z)> = HashSet::with_capacity(entries.len());
    let mut base_ids: Vec<u32> = Vec::with_capacity(entries.len());
    for wave in pass1_spans.chunks(readers) {
        let found: Vec<Result<Vec<(u32, Z)>>> = wave
            .par_iter()
            .map(|span| {
                let mut keys = Vec::new();
                for b in span.batches(Some(&pass1_cols), BATCH_ROWS)? {
                    let b = b?;
                    let cid = u32_col(&b, "candidate_id", lib_precursors)?;
                    let base = u32_col(&b, "base_peptide_id", lib_precursors)?;
                    let ch = Z::read(&b, lib_precursors)?;
                    let cid_v = cid.values();
                    let base_v = base.values();
                    for i in 0..b.num_rows() {
                        if want_bits.contains(cid_v[i]) {
                            keys.push((base_v[i], Z::get(&ch, i)));
                        }
                    }
                }
                Ok(keys)
            })
            .collect();
        for keys in found {
            for (b_id, z) in keys? {
                if groups.insert((b_id, z)) {
                    base_ids.push(b_id);
                }
            }
        }
    }
    if groups.is_empty() {
        return Ok((BTreeMap::new(), 0));
    }
    base_ids.sort_unstable();
    base_ids.dedup();
    let base_bits = CidBitset::from_sorted(&base_ids);
    drop(base_ids);

    // Pass 2: collect members of matching groups without simultaneous `found` + `members`.
    let pass2_cols = [
        "candidate_id",
        "peptidoform_id",
        "base_peptide_id",
        "peptidoform",
        "charge",
        "precursor_mz",
        "label",
    ];
    type GroupMembers = (Vec<Member>, Vec<Member>);
    let mut global_comp = CompInterner::new();
    let mut members: HashMap<(u32, Z), GroupMembers> = HashMap::with_capacity(groups.len());

    let try_prefilter =
        force_prefilter || (groups.len().saturating_mul(8) <= ft.nrows && ft.nrows >= (1 << 20));
    let mut used_prefilter = false;
    if try_prefilter {
        let max_runs = (ft.nrows / 64).max(64);
        let mut runs: Vec<(usize, bool)> = Vec::new();
        let mut kept_rows = 0usize;
        let mut aborted = false;
        for b in ft.batches(Some(&["base_peptide_id", "charge"]), BATCH_ROWS)? {
            let b = b?;
            let base = u32_col(&b, "base_peptide_id", lib_precursors)?;
            let ch = Z::read(&b, lib_precursors)?;
            let base_v = base.values();
            for i in 0..b.num_rows() {
                let b_id = base_v[i];
                let keep = base_bits.contains(b_id) && groups.contains(&(b_id, Z::get(&ch, i)));
                if keep {
                    kept_rows += 1;
                }
                push_run(&mut runs, 1, keep);
                if runs.len() > max_runs || kept_rows.saturating_mul(4) > ft.nrows {
                    aborted = true;
                    break;
                }
            }
            if aborted {
                break;
            }
        }
        if !aborted {
            used_prefilter = true;
            if kept_rows == 0 {
                return Ok((BTreeMap::new(), 0));
            }
            let indexed = ft.with_offset_index()?;
            let mut is_decoy = Vec::new();
            let mut label_memo = Vec::new();
            for b in indexed.batches_selected(Some(&pass2_cols), BATCH_ROWS, &runs)? {
                let b = b?;
                let cid = u32_col(&b, "candidate_id", lib_precursors)?;
                let pf = u32_col(&b, "peptidoform_id", lib_precursors)?;
                let base = u32_col(&b, "base_peptide_id", lib_precursors)?;
                let pform = str_col(&b, "peptidoform", lib_precursors)?;
                let ch = Z::read(&b, lib_precursors)?;
                let mz = f64_col(&b, "precursor_mz", lib_precursors)?;
                let label_idx = b.schema().index_of("label")?;
                resolve_decoy_batch(
                    b.column(label_idx),
                    lib_precursors,
                    &mut is_decoy,
                    &mut label_memo,
                )?;
                let cid_v = cid.values();
                let pf_v = pf.values();
                let base_v = base.values();
                for i in 0..b.num_rows() {
                    let key = (base_v[i], Z::get(&ch, i));
                    let row = Member {
                        comp_id: global_comp.intern_opt(composition_key_fast(pform.value(i))),
                        peptidoform_id: pf_v[i],
                        candidate_id: cid_v[i],
                        precursor_mz: mz.value(i),
                    };
                    let m = members.entry(key).or_default();
                    if is_decoy[i] {
                        m.1.push(row);
                    } else {
                        m.0.push(row);
                    }
                }
            }
        }
    }

    if !used_prefilter {
        let pass2_spans = split_row_group_spans(ft, vec![(0, ft.nrows)], readers)?;
        let mut remap = Vec::new();
        for wave in pass2_spans.chunks(readers) {
            type WorkerOut<K> = (CompInterner, Vec<((K, bool), Member)>);
            let found: Vec<Result<WorkerOut<(u32, Z)>>> = wave
                .par_iter()
                .map(|span| {
                    let mut local_comp = CompInterner::new();
                    let mut rows = Vec::new();
                    let mut is_decoy = Vec::new();
                    let mut label_memo = Vec::new();
                    let reader = span.batches_dict(Some(&pass2_cols), BATCH_ROWS, &["label"])?;
                    for b in reader {
                        let b = b?;
                        let base = u32_col(&b, "base_peptide_id", lib_precursors)?;
                        let ch = Z::read(&b, lib_precursors)?;
                        let base_v = base.values();
                        let mut cid = None;
                        let mut pf = None;
                        let mut pform = None;
                        let mut mz = None;
                        let mut decoys_ready = false;
                        for i in 0..b.num_rows() {
                            let b_id = base_v[i];
                            if !base_bits.contains(b_id) {
                                continue;
                            }
                            let key = (b_id, Z::get(&ch, i));
                            if !groups.contains(&key) {
                                continue;
                            }
                            if !decoys_ready {
                                cid = Some(u32_col(&b, "candidate_id", lib_precursors)?);
                                pf = Some(u32_col(&b, "peptidoform_id", lib_precursors)?);
                                pform = Some(str_col(&b, "peptidoform", lib_precursors)?);
                                mz = Some(f64_col(&b, "precursor_mz", lib_precursors)?);
                                let label_idx = b.schema().index_of("label")?;
                                resolve_decoy_batch(
                                    b.column(label_idx),
                                    lib_precursors,
                                    &mut is_decoy,
                                    &mut label_memo,
                                )?;
                                decoys_ready = true;
                            }
                            let row = Member {
                                comp_id: local_comp.intern_opt(composition_key_fast(
                                    pform.as_ref().expect("pform loaded").value(i),
                                )),
                                peptidoform_id: pf.as_ref().expect("pf loaded").value(i),
                                candidate_id: cid.as_ref().expect("cid loaded").value(i),
                                precursor_mz: mz.as_ref().expect("mz loaded").value(i),
                            };
                            rows.push(((key, is_decoy[i]), row));
                        }
                    }
                    Ok((local_comp, rows))
                })
                .collect();
            for item in found {
                let (local_comp, rows) = item?;
                local_comp.remap_into(&mut global_comp, &mut remap);
                for ((key, decoy), mut row) in rows {
                    if row.comp_id != COMP_NONE {
                        row.comp_id = remap[row.comp_id as usize];
                    }
                    let m = members.entry(key).or_default();
                    if decoy {
                        m.1.push(row);
                    } else {
                        m.0.push(row);
                    }
                }
            }
        }
    }
    drop(groups);
    drop(base_bits);

    // Parallel deterministic sort + pair per group, merged in ascending `(base_peptide_id, charge)`.
    let mut groups_vec: Vec<((u32, Z), GroupMembers)> = members.into_iter().collect();
    groups_vec.par_sort_unstable_by_key(|(k, _)| *k);
    let comp_vals = &global_comp.vals;
    type PairPart = (Vec<(u32, u32)>, u64, u64);
    let parts: Vec<PairPart> = groups_vec
        .par_iter_mut()
        .map(|(_, (targets, decoys))| {
            let order = |a: &Member, b: &Member| {
                cmp_comp(a.comp_id, b.comp_id, comp_vals)
                    .then_with(|| a.peptidoform_id.cmp(&b.peptidoform_id))
                    .then_with(|| a.candidate_id.cmp(&b.candidate_id))
            };
            targets.sort_by(order);
            decoys.sort_by(order);
            let pair = pair_members(targets, decoys, comp_vals);
            let mut local_keep = Vec::new();
            let mut unpaired = 0u64;
            let mut off_mass = 0u64;
            for (t, d) in targets.iter().zip(pair) {
                let c = t.candidate_id;
                if !want_bits.contains(c) {
                    continue;
                }
                local_keep.push((c, c));
                match d.map(|k| &decoys[k]) {
                    Some(d) => {
                        local_keep.push((d.candidate_id, c));
                        off_mass +=
                            u64::from((d.precursor_mz - t.precursor_mz).abs() > PAIR_MZ_TOL);
                    }
                    None => unpaired += 1,
                }
            }
            (local_keep, unpaired, off_mass)
        })
        .collect();

    let mut keep: BTreeMap<u32, u32> = BTreeMap::new();
    let mut unpaired = 0u64;
    let mut off_mass = 0u64;
    for (local_keep, u, om) in parts {
        for (k, v) in local_keep {
            keep.insert(k, v);
        }
        unpaired += u;
        off_mass += om;
    }
    if off_mass > 0 {
        warn!(
            pairs = off_mass,
            tolerance_mz = PAIR_MZ_TOL,
            library = lib_precursors,
            "second pass: the target and the decoy of a pair differ in precursor m/z although \
             they share a modification composition; the library's decoys are not permutations \
             of their targets' sequences"
        );
    }
    Ok((keep, unpaired))
}

/// Each kept row's override, the decoy taking its target's: its entry's consensus retention
/// time and, when the entry has one, its consensus 1/K0.
fn overrides_of(
    rows: &BTreeMap<u32, u32>,
    values: &BTreeMap<u32, LibOverride>,
) -> HashMap<u32, LibOverride> {
    rows.iter()
        .filter_map(|(&row, entry)| values.get(entry).map(|&v| (row, v)))
        .collect()
}

/// Minimum positive normalized weight applied when replacing/shrinking `predicted_intensity`
/// so downstream stages that gate fragment rows on `predicted_intensity > 0.0` (e.g.
/// `retrace` and `mobilogram`) keep every fragment in the empirical library.
const MIN_EMPIRICAL_INTENSITY: f64 = 1e-5;

/// Cap on bytes allocated for the dense candidate bitset before falling back to `HashSet`.
const CID_BITSET_MAX_BYTES: usize = 64 << 20;
/// Maximum concurrent chromatogram readers during empirical spectrum extraction.
const MAX_EMPIRICAL_CHROM_READERS: usize = 6;
/// Sentinel dictionary-memo codes for `read_source_chroms` (valid ids are `< names.len()`).
const FID_NONE: u32 = u32::MAX;
const FID_MS1: u32 = u32::MAX - 1;
const FID_EMPTY: u32 = u32::MAX - 2;
const FID_UNSET: u32 = u32::MAX - 3;

/// Compact membership set built from sorted ascending candidate ids.
enum CidBitset {
    Bits { base: u32, bits: Vec<u64> },
    Hashed(HashSet<u32>),
}

impl CidBitset {
    fn from_sorted(sorted: &[u32]) -> Self {
        debug_assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
        let (Some(&base), Some(&top)) = (sorted.first(), sorted.last()) else {
            return Self::Bits {
                base: 0,
                bits: Vec::new(),
            };
        };
        let span = u64::from(top - base) + 1;
        if span.div_ceil(64) * 8 > CID_BITSET_MAX_BYTES as u64 {
            return Self::Hashed(sorted.iter().copied().collect());
        }
        let mut bits = vec![0u64; (span as usize).div_ceil(64)];
        for &c in sorted {
            let k = (c - base) as usize;
            bits[k >> 6] |= 1u64 << (k & 63);
        }
        Self::Bits { base, bits }
    }

    #[inline]
    fn contains(&self, c: u32) -> bool {
        match self {
            Self::Bits { base, bits } => match c.checked_sub(*base) {
                Some(k) => {
                    let k = k as usize;
                    bits.get(k >> 6).is_some_and(|w| (w >> (k & 63)) & 1 == 1)
                }
                None => false,
            },
            Self::Hashed(h) => h.contains(&c),
        }
    }
}

/// Zero-cast float column accessor avoiding full-array `f32 -> f64` Arrow casts on discarded rows.
enum FloatCol<'a> {
    F32(&'a Float32Array),
    F64(&'a Float64Array),
    Owned(Float64Array),
}

impl<'a> FloatCol<'a> {
    fn of(b: &'a RecordBatch, name: &str, path: &str) -> Result<Self> {
        let ix = b
            .schema()
            .index_of(name)
            .map_err(|_| anyhow!("{path} has no {name} column"))?;
        let col = b.column(ix);
        if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            return Ok(Self::F32(a));
        }
        if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            return Ok(Self::F64(a));
        }
        let a: ArrayRef = cast(col, &DataType::Float64)?;
        Ok(Self::Owned(
            a.as_any()
                .downcast_ref::<Float64Array>()
                .expect("cast to f64")
                .clone(),
        ))
    }

    #[inline]
    fn nonneg_f64(&self, i: usize) -> f64 {
        let v = match self {
            Self::F32(a) if a.is_valid(i) => f64::from(a.value(i)),
            Self::F64(a) if a.is_valid(i) => a.value(i),
            Self::Owned(a) if a.is_valid(i) => a.value(i),
            _ => return 0.0,
        };
        if v.is_finite() {
            v.max(0.0)
        } else {
            0.0
        }
    }
}

/// Compact CSR store of wanted `lib_fragments` rows in original file order.
struct LibFragsCsr {
    names: Vec<String>,
    offs: Vec<usize>,
    name_id: Vec<u32>,
    pred: Vec<f64>,
}

impl LibFragsCsr {
    fn empty_for(n_cids: usize) -> Self {
        Self {
            names: Vec::new(),
            offs: vec![0; n_cids + 1],
            name_id: Vec::new(),
            pred: Vec::new(),
        }
    }

    #[inline]
    fn len_of(&self, ni: u32) -> usize {
        let i = ni as usize;
        self.offs[i + 1] - self.offs[i]
    }

    #[inline]
    fn name_ids(&self, ni: u32) -> &[u32] {
        let i = ni as usize;
        &self.name_id[self.offs[i]..self.offs[i + 1]]
    }

    #[inline]
    fn preds(&self, ni: u32) -> &[f64] {
        let i = ni as usize;
        &self.pred[self.offs[i]..self.offs[i + 1]]
    }
}

#[inline]
fn push_run(runs: &mut Vec<(usize, bool)>, len: usize, keep: bool) {
    if len == 0 {
        return;
    }
    match runs.last_mut() {
        Some(last) if last.1 == keep => last.0 += len,
        _ => runs.push((len, keep)),
    }
}

type RunPlan = (Vec<(usize, bool)>, usize, bool);

/// Scan `candidate_id` on one handle into `(len, keep)` runs, aborting early above `max_runs`.
fn plan_runs_on_span(
    sub: &TableFile,
    path: &str,
    need_bits: &CidBitset,
    max_runs: usize,
) -> Result<RunPlan> {
    let mut runs: Vec<(usize, bool)> = Vec::new();
    let mut kept_rows = 0usize;
    let mut prev: Option<(u32, bool)> = None;
    for b in sub.batches(Some(&["candidate_id"]), BATCH_ROWS)? {
        let b = b?;
        let cid = u32_col(&b, "candidate_id", path)?;
        for &c in cid.values().iter() {
            let keep = match prev {
                Some((pc, pk)) if pc == c => pk,
                _ => {
                    let k = need_bits.contains(c);
                    prev = Some((c, k));
                    k
                }
            };
            if keep {
                kept_rows += 1;
            }
            push_run(&mut runs, 1, keep);
            if runs.len() > max_runs {
                return Ok((Vec::new(), kept_rows.max(1), false));
            }
        }
    }
    Ok((runs, kept_rows, true))
}

struct PartLibFrags {
    interner: StrInterner,
    row_ni: Vec<u32>,
    row_fid: Vec<u32>,
    row_pred: Vec<f64>,
}

fn scan_lib_frags_dense_part(
    sub: &TableFile,
    path: &str,
    name_col: &str,
    lib_cols: &[&str],
    need_cids: &[u32],
    need_bits: &CidBitset,
) -> Result<PartLibFrags> {
    let mut interner = StrInterner::new();
    let mut row_ni = Vec::new();
    let mut row_fid = Vec::new();
    let mut row_pred = Vec::new();
    let mut prev_cid: Option<(u32, Option<u32>)> = None;
    let reader = sub.batches_dict(Some(lib_cols), BATCH_ROWS, &[name_col])?;
    let sch = reader.schema();
    let i_name = sch.index_of(name_col)?;
    for b in reader {
        let b = b?;
        let cid = u32_col(&b, "candidate_id", path)?;
        let pint = FloatCol::of(&b, "predicted_intensity", path)?;
        let name_batch = StrBatch::of(b.column(i_name));
        let name_fallback = if name_batch.is_none() {
            Some(str_col(&b, name_col, path)?)
        } else {
            None
        };
        if let Some(nb) = &name_batch {
            interner.begin(nb);
        }
        let cid_vals = cid.values();
        for i in 0..b.num_rows() {
            let c = cid_vals[i];
            let ni_opt = match prev_cid {
                Some((pc, pni)) if pc == c => pni,
                _ => {
                    let found = if need_bits.contains(c) {
                        need_cids.binary_search(&c).ok().map(|x| x as u32)
                    } else {
                        None
                    };
                    prev_cid = Some((c, found));
                    found
                }
            };
            let Some(ni) = ni_opt else {
                continue;
            };
            let fid = match (&name_batch, &name_fallback) {
                (Some(nb), _) => interner.row(nb, i).unwrap_or_else(|| interner.intern("")),
                (None, Some(sa)) => {
                    let nm = if sa.is_valid(i) { sa.value(i) } else { "" };
                    interner.intern(nm)
                }
                (None, None) => unreachable!(),
            };
            row_ni.push(ni);
            row_fid.push(fid);
            row_pred.push(pint.nonneg_f64(i));
        }
    }
    Ok(PartLibFrags {
        interner,
        row_ni,
        row_fid,
        row_pred,
    })
}

/// Coalesced row-group spans covering `want_cids` sorted ascending (`row_group_stats("candidate_id")`),
/// falling back to `(0, tf.nrows)` when stats are absent or single-group.
fn candidate_row_group_spans(tf: &TableFile, want_cids: &[u32]) -> Vec<(usize, usize)> {
    if want_cids.is_empty() || tf.nrows == 0 {
        return Vec::new();
    }
    let stats = tf.row_group_stats("candidate_id").unwrap_or_default();
    if stats.len() > 1 && stats.iter().map(|s| s.rows).sum::<usize>() == tf.nrows {
        let has_any = |lo: f64, hi: f64| {
            let i = want_cids.partition_point(|&c| f64::from(c) < lo);
            want_cids.get(i).is_some_and(|&c| f64::from(c) <= hi)
        };
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut first = 0usize;
        for st in &stats {
            let skip = matches!((st.min, st.max), (Some(lo), Some(hi)) if !has_any(lo, hi));
            if !skip && st.rows > 0 {
                match out.last_mut() {
                    Some(last) if last.0 + last.1 == first => last.1 += st.rows,
                    _ => out.push((first, st.rows)),
                }
            }
            first += st.rows;
        }
        out
    } else {
        vec![(0, tf.nrows)]
    }
}

/// Load only the `need_cids` rows of `lib_fragments` into a compact CSR in original row order.
fn load_lib_frags_csr(path: &str, need_cids: &[u32], need_bits: &CidBitset) -> Result<LibFragsCsr> {
    let ft = TableFile::open(path)?;
    let name_col = if ft.has_column("name") {
        "name"
    } else if ft.has_column("frag_name") {
        "frag_name"
    } else {
        bail!("{path}: missing fragment name column ('name' or 'frag_name')");
    };
    if !ft.has_column("predicted_intensity") {
        bail!("{path} has no predicted_intensity column");
    }
    let spans = candidate_row_group_spans(&ft, need_cids);
    if spans.is_empty() {
        return Ok(LibFragsCsr::empty_for(need_cids.len()));
    }

    // Pass A: kept-row planning from `candidate_id` alone across coalesced spans.
    let max_runs = (ft.nrows / 64).max(64);
    let mut runs: Vec<(usize, bool)> = Vec::new();
    let mut runs_usable = true;
    let mut kept_rows = 0usize;
    let mut pos = 0usize;
    for &(first, nrows) in &spans {
        if runs_usable && first > pos {
            push_run(&mut runs, first - pos, false);
            if runs.len() > max_runs {
                runs_usable = false;
                runs.clear();
            }
        }
        let span;
        let sub = if first == 0 && nrows == ft.nrows {
            &ft
        } else {
            span = ft.span(first, nrows)?;
            &span
        };
        if nrows >= (1 << 20) {
            let n_parts = rayon::current_num_threads().clamp(1, 8);
            let parts = sub.row_parts(n_parts)?;
            let res: Vec<Result<RunPlan>> = parts
                .par_iter()
                .map(|part| plan_runs_on_span(part, path, need_bits, max_runs))
                .collect();
            for item in res {
                let (pruns, pkept, pok) = item?;
                kept_rows = kept_rows.saturating_add(pkept);
                if !pok {
                    runs_usable = false;
                    runs.clear();
                    continue;
                }
                if runs_usable {
                    for (len, keep) in pruns {
                        push_run(&mut runs, len, keep);
                        if runs.len() > max_runs {
                            runs_usable = false;
                            runs.clear();
                            break;
                        }
                    }
                }
            }
        } else {
            let (pruns, pkept, pok) = plan_runs_on_span(sub, path, need_bits, max_runs)?;
            kept_rows = kept_rows.saturating_add(pkept);
            if !pok {
                runs_usable = false;
                runs.clear();
            } else if runs_usable {
                for (len, keep) in pruns {
                    push_run(&mut runs, len, keep);
                    if runs.len() > max_runs {
                        runs_usable = false;
                        runs.clear();
                        break;
                    }
                }
            }
        }
        pos = first + nrows;
    }
    if runs_usable && pos < ft.nrows {
        push_run(&mut runs, ft.nrows - pos, false);
        if runs.len() > max_runs {
            runs_usable = false;
            runs.clear();
        }
    }
    if kept_rows == 0 {
        return Ok(LibFragsCsr::empty_for(need_cids.len()));
    }

    // Pass B: extract `name_col` and `predicted_intensity` without full-array f32->f64 cast.
    let lib_cols = ["candidate_id", name_col, "predicted_intensity"];
    let mut global_interner = StrInterner::new();
    let mut row_ni: Vec<u32> = Vec::new();
    let mut row_fid: Vec<u32> = Vec::new();
    let mut row_pred: Vec<f64> = Vec::new();

    if runs_usable && kept_rows.saturating_mul(4) <= ft.nrows {
        row_ni.reserve(kept_rows);
        row_fid.reserve(kept_rows);
        row_pred.reserve(kept_rows);
        let ft_idx = ft.with_offset_index()?;
        let mut prev_cid: Option<(u32, Option<u32>)> = None;
        for b in ft_idx.batches_selected(Some(&lib_cols), BATCH_ROWS, &runs)? {
            let b = b?;
            let cid = u32_col(&b, "candidate_id", path)?;
            let fname = str_col(&b, name_col, path)?;
            let pint = FloatCol::of(&b, "predicted_intensity", path)?;
            let cid_vals = cid.values();
            for i in 0..b.num_rows() {
                let c = cid_vals[i];
                let ni_opt = match prev_cid {
                    Some((pc, pni)) if pc == c => pni,
                    _ => {
                        let found = need_cids.binary_search(&c).ok().map(|x| x as u32);
                        prev_cid = Some((c, found));
                        found
                    }
                };
                let Some(ni) = ni_opt else {
                    continue;
                };
                let nm = if fname.is_valid(i) {
                    fname.value(i)
                } else {
                    ""
                };
                row_ni.push(ni);
                row_fid.push(global_interner.intern(nm));
                row_pred.push(pint.nonneg_f64(i));
            }
        }
    } else {
        let mut first_part = true;
        for &(first, nrows) in &spans {
            let span;
            let sub = if first == 0 && nrows == ft.nrows {
                &ft
            } else {
                span = ft.span(first, nrows)?;
                &span
            };
            let parts_res: Vec<Result<PartLibFrags>> = if nrows >= (1 << 20) {
                let n_parts = rayon::current_num_threads().clamp(1, 8);
                let parts = sub.row_parts(n_parts)?;
                parts
                    .par_iter()
                    .map(|part| {
                        scan_lib_frags_dense_part(
                            part, path, name_col, &lib_cols, need_cids, need_bits,
                        )
                    })
                    .collect()
            } else {
                vec![scan_lib_frags_dense_part(
                    sub, path, name_col, &lib_cols, need_cids, need_bits,
                )]
            };
            for res in parts_res {
                let part = res?;
                if first_part {
                    global_interner = part.interner;
                    row_ni = part.row_ni;
                    row_fid = part.row_fid;
                    row_pred = part.row_pred;
                    first_part = false;
                } else {
                    let remap: Vec<u32> = part
                        .interner
                        .into_values()
                        .into_iter()
                        .map(|s| global_interner.intern(&s))
                        .collect();
                    row_ni.extend_from_slice(&part.row_ni);
                    row_fid.extend(part.row_fid.into_iter().map(|id| remap[id as usize]));
                    row_pred.extend_from_slice(&part.row_pred);
                }
            }
        }
    }

    // 1-pass count + prefix sum + scatter preserving exact original row order within each `ni`.
    let n_cids = need_cids.len();
    let mut counts = vec![0usize; n_cids];
    for &ni in &row_ni {
        counts[ni as usize] += 1;
    }
    let mut offs = Vec::with_capacity(n_cids + 1);
    offs.push(0usize);
    let mut acc = 0usize;
    for cnt in counts {
        acc += cnt;
        offs.push(acc);
    }
    let mut cursor = offs[..n_cids].to_vec();
    let mut name_id = vec![0u32; acc];
    let mut pred = vec![0.0f64; acc];
    for i in 0..acc {
        let ni = row_ni[i] as usize;
        let dst = cursor[ni];
        name_id[dst] = row_fid[i];
        pred[dst] = row_pred[i];
        cursor[ni] = dst + 1;
    }
    drop((row_ni, row_fid, row_pred));

    Ok(LibFragsCsr {
        names: global_interner.into_values(),
        offs,
        name_id,
        pred,
    })
}

/// Compact per-source normalized empirical observations.
#[derive(Default)]
struct SourceChromObs {
    entry_ids: Vec<u32>,
    vals: Vec<f64>,
}

#[inline]
fn nearest_rt_linear(rt_row: &[f32], apex_rt: f64) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f64::MAX;
    for (idx, &t_rt) in rt_row.iter().enumerate() {
        let d = (t_rt as f64 - apex_rt).abs();
        if d < best_d {
            best_d = d;
            best_i = idx;
        }
    }
    best_i
}

#[inline]
fn encode_frag_name(name: &str, map: &HashMap<&str, u32>) -> u32 {
    if name.starts_with("ms1_") {
        FID_MS1
    } else if name.is_empty() {
        FID_EMPTY
    } else {
        map.get(name).copied().unwrap_or(FID_NONE)
    }
}

#[inline]
fn resolve_frag_code(
    name_batch: Option<&StrBatch<'_>>,
    name_fallback: Option<&StringArray>,
    k: usize,
    map: &HashMap<&str, u32>,
    memo: &mut [u32],
) -> u32 {
    match (name_batch, name_fallback) {
        (Some(StrBatch::Plain(a)), _) => {
            if a.is_valid(k) {
                encode_frag_name(a.value(k), map)
            } else {
                FID_EMPTY
            }
        }
        (
            Some(StrBatch::Dict {
                keys,
                key_nulls,
                values,
            }),
            _,
        ) => {
            if key_nulls.is_some_and(|n| n.is_null(k)) {
                return FID_EMPTY;
            }
            let Some(key) = usize::try_from(keys[k]).ok().filter(|&i| i < values.len()) else {
                return FID_EMPTY;
            };
            let cached = memo[key];
            if cached != FID_UNSET {
                return cached;
            }
            let code = if values.is_valid(key) {
                encode_frag_name(values.value(key), map)
            } else {
                FID_EMPTY
            };
            memo[key] = code;
            code
        }
        (None, Some(a)) => {
            if a.is_valid(k) {
                encode_frag_name(a.value(k), map)
            } else {
                FID_EMPTY
            }
        }
        (None, None) => FID_EMPTY,
    }
}

/// Exact O(R) median matching `sort_by(f64::total_cmp); median_sorted(v)` bit-for-bit.
fn median_in_place_total(v: &mut [f64]) -> f64 {
    let n = v.len();
    debug_assert!(n > 0);
    let mid = n / 2;
    let (left, &mut hi, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        hi
    } else {
        let lo = left
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("non-empty left half");
        0.5 * (lo + hi)
    }
}

struct ChromReadCtx<'a> {
    lib_frags: &'a LibFragsCsr,
    entry_ni: &'a [u32],
    frag_name_to_id: &'a HashMap<&'a str, u32>,
}

/// Read one source's wanted apex fragment observations; returns `Ok(None)` in streaming mode
/// if a candidate is revisited non-contiguously, signalling a single raw-map fallback pass.
#[allow(clippy::too_many_arguments)]
fn scan_source_chroms(
    tf_idx: &TableFile,
    path: &str,
    layout: crate::chromatograms::Layout,
    cols: &[&str],
    spans: &[(usize, usize)],
    targets: &[(u32, u32, f64)],
    want_bits: &CidBitset,
    ctx: &ChromReadCtx<'_>,
    raw_mode: bool,
) -> Result<Option<SourceChromObs>> {
    let (rt_col, int_col) = (layout.rt_column(), layout.intensity_column());
    let mut out = SourceChromObs::default();
    let mut cur_local: Option<usize> = None;
    let mut cand_obs: Vec<f64> = Vec::new();
    let mut seen_local: Vec<bool> = vec![false; targets.len()];
    let mut raw_by_local: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut dict_memo: Vec<u32> = Vec::new();
    let mut prev_cid: Option<(u32, Option<usize>)> = None;

    let flush_cur = |local_opt: Option<usize>, obs: &[f64], dst: &mut SourceChromObs| {
        if let Some(li) = local_opt {
            let sum_obs: f64 = obs.iter().sum();
            if sum_obs > 0.0 {
                let ei = targets[li].1;
                dst.entry_ids.push(ei);
                dst.vals.extend(obs.iter().map(|&v| v / sum_obs));
            }
        }
    };

    for &(first, nrows) in spans {
        let span;
        let sub = if nrows == tf_idx.nrows && first == 0 {
            tf_idx
        } else {
            span = tf_idx.span(first, nrows)?;
            &span
        };
        let max_runs = (sub.nrows / 64).max(64);
        let (runs, kept_rows, runs_usable) = plan_runs_on_span(sub, path, want_bits, max_runs)?;
        if kept_rows == 0 {
            continue;
        }
        let use_selected =
            runs_usable && kept_rows.saturating_mul(4) <= sub.nrows.saturating_mul(3);
        let reader = if use_selected {
            sub.batches_selected(Some(cols), 1 << 12, &runs)?
        } else {
            sub.batches_dict(Some(cols), 1 << 12, &["frag_name"])?
        };
        let sch = reader.schema();
        let i_fname = sch.index_of("frag_name")?;
        let i_rt = sch.index_of(rt_col)?;
        let i_int = sch.index_of(int_col)?;
        let mut dec = crate::chromatograms::Decoder::new();
        // Reset apex-index cache at each span seam (v2 axis rule restarts per row group).
        let mut cached_best_i: Option<usize> = None;

        for b in reader {
            let b = b?;
            let cid = u32_col(&b, "candidate_id", path)?;
            let name_batch = StrBatch::of(b.column(i_fname));
            let name_fallback = if name_batch.is_none() {
                Some(str_col(&b, "frag_name", path)?)
            } else {
                None
            };
            if let Some(StrBatch::Dict { values, .. }) = &name_batch {
                dict_memo.clear();
                dict_memo.resize(values.len(), FID_UNSET);
            }
            let rt = ListF32::of(b.column(i_rt), rt_col)?;
            let inten = ListF32::of(b.column(i_int), int_col)?;
            let trace = match layout {
                crate::chromatograms::Layout::V1 => None,
                crate::chromatograms::Layout::V2 => Some(crate::chromatograms::TraceCols::of(&b)?),
            };
            let cid_vals = cid.values();
            for k in 0..b.num_rows() {
                let c = cid_vals[k];
                let local_opt = match prev_cid {
                    Some((pc, pl)) if pc == c => pl,
                    _ => {
                        if !raw_mode {
                            flush_cur(cur_local, &cand_obs, &mut out);
                        }
                        let found = if want_bits.contains(c) {
                            targets.binary_search_by_key(&c, |t| t.0).ok()
                        } else {
                            None
                        };
                        prev_cid = Some((c, found));
                        cur_local = found;
                        cached_best_i = None;
                        if let Some(li) = found {
                            if !raw_mode {
                                if seen_local[li] {
                                    return Ok(None);
                                }
                                seen_local[li] = true;
                                let m = ctx.lib_frags.len_of(ctx.entry_ni[targets[li].1 as usize]);
                                cand_obs.clear();
                                cand_obs.resize(m, 0.0);
                            } else {
                                let m = ctx.lib_frags.len_of(ctx.entry_ni[targets[li].1 as usize]);
                                raw_by_local.entry(li).or_insert_with(|| vec![0.0; m]);
                            }
                        }
                        found
                    }
                };
                let Some(li) = local_opt else {
                    continue;
                };
                let fid = resolve_frag_code(
                    name_batch.as_ref(),
                    name_fallback.as_ref(),
                    k,
                    ctx.frag_name_to_id,
                    &mut dict_memo,
                );
                if fid == FID_MS1 {
                    if let Some(t) = &trace {
                        let rt_k = rt.row_slice(k, rt_col)?;
                        let int_k = inten.row_slice(k, int_col)?;
                        if !rt_k.is_empty() {
                            cached_best_i = None;
                        }
                        dec.skip(c, rt_k, int_k, t.offset(k), t.len(k))?;
                    }
                    continue;
                }
                let rt_k = rt.row_slice(k, rt_col)?;
                let int_k = inten.row_slice(k, int_col)?;
                let rt_row = match &trace {
                    None => rt_k,
                    Some(t) => dec.axis(c, rt_k, int_k, t.offset(k), t.len(k))?,
                };
                if rt_row.is_empty() || fid == FID_EMPTY {
                    continue;
                }
                if fid == FID_NONE {
                    if trace.is_some() && !rt_k.is_empty() {
                        cached_best_i = None;
                    }
                    continue;
                }
                let apex_rt = targets[li].2;
                let best_i = if trace.is_some() && rt_k.is_empty() {
                    if let Some(bi) = cached_best_i {
                        bi
                    } else {
                        let bi = nearest_rt_linear(rt_row, apex_rt);
                        cached_best_i = Some(bi);
                        bi
                    }
                } else {
                    let bi = nearest_rt_linear(rt_row, apex_rt);
                    cached_best_i = Some(bi);
                    bi
                };
                let v = match &trace {
                    None => int_k.get(best_i).copied().unwrap_or(0.0),
                    Some(t) => {
                        let off = t.offset(k) as usize;
                        if best_i >= off && best_i - off < int_k.len() {
                            int_k[best_i - off]
                        } else {
                            0.0
                        }
                    }
                };
                let val = f64::from(v.max(0.0));
                if val > 0.0 && val.is_finite() {
                    let ni = ctx.entry_ni[targets[li].1 as usize];
                    let fids = ctx.lib_frags.name_ids(ni);
                    let dst = if raw_mode {
                        raw_by_local.get_mut(&li).expect("entry initialized")
                    } else {
                        &mut cand_obs
                    };
                    for (slot, &lfid) in fids.iter().enumerate() {
                        if lfid == fid && val > dst[slot] {
                            dst[slot] = val;
                        }
                    }
                }
            }
        }
    }

    if !raw_mode {
        flush_cur(cur_local, &cand_obs, &mut out);
    } else {
        for li in 0..targets.len() {
            if let Some(obs) = raw_by_local.get(&li) {
                flush_cur(Some(li), obs, &mut out);
            }
        }
    }
    Ok(Some(out))
}

fn read_source_chroms(
    s: u32,
    targets: &[(u32, u32, f64)],
    p: &BuildParams,
    ctx: &ChromReadCtx<'_>,
) -> Result<SourceChromObs> {
    let Some(path) = p.chromatograms.get(s as usize) else {
        warn!(
            source = s,
            n_chroms = p.chromatograms.len(),
            "second pass: empirical_spectra missing chromatogram path for source; skipping"
        );
        return Ok(SourceChromObs::default());
    };
    if targets.is_empty() || !std::path::Path::new(path).exists() {
        if !targets.is_empty() {
            warn!(
                source = s,
                chromatograms = %path,
                "second pass: empirical_spectra chromatogram file missing; skipping source"
            );
        }
        return Ok(SourceChromObs::default());
    }
    let tf =
        TableFile::open(path).with_context(|| format!("second pass: empirical_spectra {path}"))?;
    if !tf.has_column("frag_name") {
        warn!(
            chromatograms = %path,
            "second pass: chromatograms has no frag_name column; skipping source"
        );
        return Ok(SourceChromObs::default());
    }
    let layout = crate::chromatograms::Layout::of(&tf)?;
    let mut cols = vec!["candidate_id", "frag_name"];
    cols.extend_from_slice(layout.trace_columns());

    let want_cids: Vec<u32> = targets.iter().map(|t| t.0).collect();
    let tf_idx = tf.with_offset_index()?;
    let spans = candidate_row_group_spans(&tf_idx, &want_cids);
    if spans.is_empty() {
        return Ok(SourceChromObs::default());
    }
    let want_bits = CidBitset::from_sorted(&want_cids);
    if let Some(obs) = scan_source_chroms(
        &tf_idx, path, layout, &cols, &spans, targets, &want_bits, ctx, false,
    )? {
        return Ok(obs);
    }
    // Non-contiguous candidate revisit in an unsorted file: re-read once into a raw map.
    Ok(scan_source_chroms(
        &tf_idx, path, layout, &cols, &spans, targets, &want_bits, ctx, true,
    )?
    .expect("raw fallback always completes"))
}

/// Extract empirical fragment intensities from first-pass apex chromatograms across contributing
/// runs and return per-`candidate_id` `predicted_intensity` override vectors (in original
/// `lib_fragments` row order) for both accepted entries and their rank-matched paired decoys.
fn empirical_fragment_intensities(
    p: &BuildParams,
    scan: &Scan,
    rows: &BTreeMap<u32, u32>,
) -> Result<HashMap<u32, Vec<f32>>> {
    if p.empirical_spectra.is_off() || rows.is_empty() {
        return Ok(HashMap::new());
    }
    if p.chromatograms.is_empty() {
        warn!(
            mode = ?p.empirical_spectra,
            "second pass: empirical_spectra is on, but no chromatograms were provided; \
             keeping library intensities"
        );
        return Ok(HashMap::new());
    }

    // `rows` is a `BTreeMap`, so keys are already strictly ascending and unique.
    let need_cids: Vec<u32> = rows.keys().copied().collect();
    let need_bits = CidBitset::from_sorted(&need_cids);
    let lib_frags = load_lib_frags_csr(p.lib_fragments, &need_cids, &need_bits)?;

    // Dense entry indexing (no duplicate target_sources / want_by_source maps).
    let entry_cids: Vec<u32> = scan
        .entries
        .iter()
        .copied()
        .filter(|t| rows.contains_key(t))
        .collect();
    let e_count = entry_cids.len();
    let entry_ni: Vec<u32> = entry_cids
        .iter()
        .map(|c| need_cids.binary_search(c).expect("entry in need_cids") as u32)
        .collect();
    let entry_m: Vec<usize> = entry_ni.iter().map(|&ni| lib_frags.len_of(ni)).collect();
    let mut target_to_decoys: Vec<Vec<u32>> = vec![Vec::new(); e_count];
    for (&row_cid, &entry_cid) in rows {
        if row_cid != entry_cid {
            if let (Ok(ei), Ok(d_ni)) = (
                entry_cids.binary_search(&entry_cid),
                need_cids.binary_search(&row_cid),
            ) {
                target_to_decoys[ei].push(d_ni as u32);
            }
        }
    }

    let mut entry_has_obs = vec![false; e_count];
    let mut entry_max_runs = vec![0u32; e_count];
    let mut by_source: BTreeMap<u32, Vec<(u32, u32, f64)>> = BTreeMap::new();
    for (&(s, c), o) in &scan.obs {
        if let Ok(ei) = entry_cids.binary_search(&c) {
            entry_has_obs[ei] = true;
            if entry_m[ei] == 0 {
                continue;
            }
            entry_max_runs[ei] += 1;
            by_source.entry(s).or_default().push((c, ei as u32, o.rt));
        }
    }
    let mut any_winner = false;
    for ei in 0..e_count {
        if entry_has_obs[ei] || entry_m[ei] == 0 {
            continue;
        }
        let c = entry_cids[ei];
        if let Some(w) = scan.winner.get(&c) {
            entry_max_runs[ei] += 1;
            by_source
                .entry(w.source)
                .or_default()
                .push((c, ei as u32, w.rt));
            any_winner = true;
        }
    }
    type SourceWinners = (u32, Vec<(u32, u32, f64)>);
    let mut source_list: Vec<SourceWinners> = by_source.into_iter().collect();
    if any_winner {
        for (_, list) in &mut source_list {
            if !list.windows(2).all(|w| w[0].0 < w[1].0) {
                list.sort_unstable_by_key(|x| x.0);
            }
        }
    }

    // One flat `[frag][run]` observation store across all entries.
    let mut entry_val_off = Vec::with_capacity(e_count + 1);
    entry_val_off.push(0usize);
    let mut total_vals = 0usize;
    for ei in 0..e_count {
        total_vals += entry_m[ei] * entry_max_runs[ei] as usize;
        entry_val_off.push(total_vals);
    }
    let mut obs_vals: Vec<f64> = vec![0.0; total_vals];
    let mut entry_valid_runs: Vec<u32> = vec![0; e_count];
    let frag_name_to_id: HashMap<&str, u32> = lib_frags
        .names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as u32))
        .collect();
    let ctx = ChromReadCtx {
        lib_frags: &lib_frags,
        entry_ni: &entry_ni,
        frag_name_to_id: &frag_name_to_id,
    };

    // Bounded parallel waves over sources, scattering immediately into `obs_vals`.
    let readers = rayon::current_num_threads().clamp(1, MAX_EMPIRICAL_CHROM_READERS);
    for wave in source_list.chunks(readers) {
        let wave_res: Vec<Result<SourceChromObs>> = wave
            .par_iter()
            .map(|(s, targets)| read_source_chroms(*s, targets, p, &ctx))
            .collect();
        for res in wave_res {
            let src = res?;
            let mut pos = 0usize;
            for ei_u32 in src.entry_ids {
                let ei = ei_u32 as usize;
                let m = entry_m[ei];
                let cap_r = entry_max_runs[ei] as usize;
                let r = entry_valid_runs[ei] as usize;
                let base = entry_val_off[ei];
                let norm = &src.vals[pos..pos + m];
                for (k, &v) in norm.iter().enumerate() {
                    obs_vals[base + k * cap_r + r] = v;
                }
                entry_valid_runs[ei] += 1;
                pos += m;
            }
        }
    }
    drop(source_list);

    // Parallel per-entry aggregation into disjoint slices of `obs_vals`.
    let mut entry_slices: Vec<&mut [f64]> = Vec::with_capacity(e_count);
    {
        let mut rest = obs_vals.as_mut_slice();
        for ei in 0..e_count {
            let len = entry_m[ei] * entry_max_runs[ei] as usize;
            let (head, tail) = rest.split_at_mut(len);
            entry_slices.push(head);
            rest = tail;
        }
    }
    let prior = p.empirical_spectra_prior;
    let mode = p.empirical_spectra;
    type EntrySpectra = (Vec<(u32, Vec<f32>)>, u64);
    let per_entry: Vec<Option<EntrySpectra>> = entry_slices
        .par_iter_mut()
        .enumerate()
        .map_init(
            || (Vec::<f64>::new(), Vec::<f32>::new(), Vec::<usize>::new()),
            |(med, sorted_vals, rank_idx), (ei, slice)| {
                let n_valid = entry_valid_runs[ei] as usize;
                if n_valid == 0 {
                    return None;
                }
                let m = entry_m[ei];
                let cap_r = entry_max_runs[ei] as usize;
                med.clear();
                med.reserve(m);
                let mut sum_med = 0.0f64;
                for k in 0..m {
                    let mk = median_in_place_total(&mut slice[k * cap_r..k * cap_r + n_valid]);
                    med.push(mk);
                    sum_med += mk;
                }
                if sum_med <= 0.0 {
                    return None;
                }
                for v in med.iter_mut() {
                    *v /= sum_med;
                }
                let t_preds = lib_frags.preds(entry_ni[ei]);
                let sum_p: f64 = t_preds.iter().copied().sum();
                let scale = if sum_p > 0.0 { sum_p } else { 1.0 };
                let n_f = n_valid as f64;
                let target_new: Vec<f32> = (0..m)
                    .map(|k| {
                        let p_norm_k = if sum_p > 0.0 {
                            t_preds[k] / sum_p
                        } else {
                            1.0 / m as f64
                        };
                        let w = match mode {
                            EmpiricalSpectra::Off => p_norm_k,
                            EmpiricalSpectra::Replace => med[k],
                            EmpiricalSpectra::Shrink => {
                                (n_f * med[k] + prior * p_norm_k) / (n_f + prior)
                            }
                        };
                        (w.max(MIN_EMPIRICAL_INTENSITY) * scale) as f32
                    })
                    .collect();

                // Rank-matched paired-decoy update: map the target's empirical intensity multiset
                // onto the paired decoy's own predicted intensity ranking so target/decoy
                // distributions stay matched without copying target peak positions.
                sorted_vals.clear();
                sorted_vals.extend_from_slice(&target_new);
                sorted_vals.sort_by(|a, b| b.total_cmp(a));
                let mut pairs = Vec::with_capacity(1 + target_to_decoys[ei].len());
                let mut decoys_n = 0u64;
                for &d_ni in &target_to_decoys[ei] {
                    let d_preds = lib_frags.preds(d_ni);
                    let md = d_preds.len();
                    if md == 0 {
                        continue;
                    }
                    rank_idx.clear();
                    rank_idx.extend(0..md);
                    rank_idx.sort_by(|&a, &b| d_preds[b].total_cmp(&d_preds[a]).then(a.cmp(&b)));
                    let mut decoy_new = vec![0.0f32; md];
                    for (r, &orig_k) in rank_idx.iter().enumerate() {
                        let src_r = if md == m {
                            r
                        } else if md == 1 {
                            0
                        } else {
                            (r * (m - 1)) / (md - 1)
                        };
                        decoy_new[orig_k] = sorted_vals[src_r];
                    }
                    pairs.push((need_cids[d_ni as usize], decoy_new));
                    decoys_n += 1;
                }
                pairs.push((entry_cids[ei], target_new));
                Some((pairs, decoys_n))
            },
        )
        .collect();
    drop(entry_slices);
    drop(obs_vals);

    let mut frag_overrides: HashMap<u32, Vec<f32>> = HashMap::with_capacity(rows.len());
    let (mut targets_updated, mut decoys_updated) = (0u64, 0u64);
    for (pairs, dec_n) in per_entry.into_iter().flatten() {
        for (cid, vals) in pairs {
            frag_overrides.insert(cid, vals);
        }
        decoys_updated += dec_n;
        targets_updated += 1;
    }

    info!(
        mode = ?p.empirical_spectra,
        prior = p.empirical_spectra_prior,
        targets_updated,
        decoys_updated,
        "second pass: empirical fragment intensities"
    );
    Ok(frag_overrides)
}

/// Build the empirical library of the second pass into `p.out_dir`
/// (`lib_precursors.parquet`, `lib_fragments.parquet`, `empirical_library.json`). With no
/// entry it writes only the summary and returns `targets == 0`; the caller then keeps the
/// first pass.
pub fn build_library(p: &BuildParams) -> Result<EmpiricalLibrary> {
    let t0 = Instant::now();
    std::fs::create_dir_all(p.out_dir).with_context(|| format!("creating {}", p.out_dir))?;
    let d = |name: &str| format!("{}/{name}", p.out_dir);
    let scan = scan_scored(p.scored, p.q)?;
    let is_entry = |c: u32| scan.entries.binary_search(&c).is_ok();
    let obs: Vec<(u32, u32, f64)> = scan
        .obs
        .iter()
        .filter(|((_, c), _)| is_entry(*c))
        .map(|(&(s, c), o)| (s, c, o.rt))
        .collect();
    let cons = consensus(&obs);
    let mut irt: BTreeMap<u32, f32> = cons.rt.iter().map(|(&c, &(v, _))| (c, v)).collect();
    // Entries accepted in no single run take the apex of their winning row, put on the
    // reference's scale by that run's curve as every other entry's apexes are (a run without
    // one keeps its own scale).
    let mut from_winner = 0u64;
    for &c in &scan.entries {
        if let (std::collections::btree_map::Entry::Vacant(slot), Some(w)) =
            (irt.entry(c), scan.winner.get(&c))
        {
            let rt = cons.curves.get(&w.source).map_or(w.rt, |k| k.map(w.rt));
            slot.insert(rt as f32);
            from_winner += 1;
        }
    }
    let mut n_obs: Vec<f64> = cons.rt.values().map(|&(_, n)| f64::from(n)).collect();
    n_obs.sort_by(f64::total_cmp);
    let median_observations = if n_obs.is_empty() {
        0.0
    } else {
        median_sorted(&n_obs)
    };
    let run_rt = fit_empirical_run_rts(&obs, &irt, &cons.rt, p.empirical_rt);
    let run_rt_summary: BTreeMap<u32, EmpiricalRunRtSummary> =
        run_rt.iter().map(|(&s, r)| (s, r.summary)).collect();
    drop(obs);
    let (ref_source, runs_aligned, runs_unaligned) = (cons.reference, cons.aligned, cons.unaligned);
    drop(cons);

    // The consensus 1/K0, from the same confident apexes, on the same reference run.
    let apex_im = apex_im_of(&scan, is_entry, p.psms_extracted)?;
    let mut im: BTreeMap<u32, f64> = BTreeMap::new();
    let mut im_summary: Option<ImConsensusSummary> = None;
    let mut run_im: BTreeMap<u32, EmpiricalRunIm> = BTreeMap::new();
    if !apex_im.is_empty() {
        let obs_im: Vec<(u32, u32, f64)> = scan
            .obs
            .keys()
            .filter(|(_, c)| is_entry(*c))
            .filter_map(|&(s, c)| apex_im.get(&(s, c)).map(|&v| (s, c, v)))
            .collect();
        let ic = match ref_source {
            Some(r) => consensus_im(&obs_im, r),
            None => ImConsensus {
                im: BTreeMap::new(),
                aligned: 0,
                unaligned: 0,
                offsets: BTreeMap::new(),
            },
        };
        let (mut from_runs, mut from_win, mut without) = (0u64, 0u64, 0u64);
        for &c in &scan.entries {
            let v = match ic.im.get(&c) {
                Some(&(v, _)) => {
                    from_runs += 1;
                    Some(v)
                }
                None => {
                    // The winning row's, moved onto the reference by its run's offset.
                    let w = scan.winner.get(&c).and_then(|w| {
                        let d = ic.offsets.get(&w.source).copied().unwrap_or(0.0);
                        apex_im.get(&(w.source, c)).map(|&v| v + d)
                    });
                    if w.is_some() {
                        from_win += 1;
                    }
                    w
                }
            };
            match v.filter(|v| v.is_finite()) {
                Some(v) => {
                    im.insert(c, v);
                }
                None => without += 1,
            }
        }
        run_im = fit_empirical_run_ims(&obs_im, &scan.obs, &im, &ic.im, p.empirical_rt.enabled);
        drop(obs_im);
        im_summary = Some(ImConsensusSummary {
            reference_source: ref_source,
            runs_aligned: ic.aligned,
            runs_unaligned: ic.unaligned,
            offsets: ic.offsets,
            entries_from_runs: from_runs,
            entries_from_winner: from_win,
            entries_without_im: without,
        });
    }
    drop(apex_im);

    let first_pass_accepted = AcceptedBySource::from_sorted_pairs(scan.obs.keys().copied());
    let mut lib = EmpiricalLibrary {
        precursors: d("lib_precursors.parquet"),
        fragments: d("lib_fragments.parquet"),
        fragments_predicted: None,
        entries: scan.entries.len() as u64,
        targets: 0,
        decoys: 0,
        fragment_rows: 0,
        reference_source: ref_source,
        runs_aligned,
        runs_unaligned,
        entries_from_winner: from_winner,
        entries_without_decoy: 0,
        median_observations,
        q: p.q,
        im: im_summary,
        diagnostics: None,
        run_rt_summary,
        dir: p.out_dir.to_string(),
        entry_ids: Vec::new(),
        entry_of: Vec::new(),
        first_pass_accepted,
        run_rt,
        run_im,
    };
    if irt.is_empty() {
        lib.entry_ids = scan.entries;
        warn!(
            q = p.q,
            "second pass: the first pass accepted no target precursor; there is nothing to \
             search again"
        );
        mumdia_io::json::write_json(&d("empirical_library.json"), &lib)?;
        return Ok(lib);
    }
    // One override per entry: the consensus retention time, and the consensus 1/K0 where
    // there is one. `plan_rows` gives it to both members of each pair.
    let values: BTreeMap<u32, LibOverride> = irt
        .iter()
        .map(|(&c, &v)| {
            (
                c,
                LibOverride {
                    irt: v,
                    im: im.get(&c).copied(),
                },
            )
        })
        .collect();
    drop((irt, im));
    let (rows, unpaired) = plan_rows(p.lib_precursors, &values)?;
    lib.entries_without_decoy = unpaired;
    let keep = overrides_of(&rows, &values);
    drop(values);
    let frag_overrides = empirical_fragment_intensities(p, &scan, &rows)?;
    if p.predicted_fragments && !frag_overrides.is_empty() {
        lib.fragments_predicted = Some(d("lib_fragments_predicted.parquet"));
    }
    let survivors: Vec<u32> = rows.keys().copied().collect();
    // The sub-library keeps the library's order, so the i-th kept row is new id i.
    lib.entry_of = rows.values().copied().collect();
    lib.entry_ids = scan.entries;
    drop(scan.obs);
    drop(scan.winner);
    drop(rows);
    let surv = d("entries.parquet");
    write_table(&surv, vec![Col::U32("candidate_id".into(), survivors)])?;
    let st = sub_library::run(sub_library::SubLibraryParams {
        precursors: p.lib_precursors,
        fragments: p.lib_fragments,
        survivors: &surv,
        out_precursors: &lib.precursors,
        out_fragments: &lib.fragments,
        // Pair-complete already: every entry and its paired decoy.
        pair_linked: false,
        overrides: Some(&keep),
        frag_intensity_overrides: (!frag_overrides.is_empty()).then_some(&frag_overrides),
        out_fragments_predicted: lib.fragments_predicted.as_deref(),
    })?;
    lib.targets = st.targets;
    lib.decoys = st.decoys;
    lib.fragment_rows = st.fragments;
    if unpaired > 0 {
        warn!(
            targets = st.targets,
            decoys = st.decoys,
            entries_without_decoy = unpaired,
            "second pass: some entries have no paired decoy in the library (fewer decoys than \
             targets in their base peptide and charge); they are searched without one"
        );
    }
    if st.targets != lib.entries {
        bail!(
            "second pass: {} entries but {} targets in the empirical library; an entry's \
             candidate_id did not resolve to a library row of the same id",
            lib.entries,
            st.targets
        );
    }
    mumdia_io::json::write_json(&d("empirical_library.json"), &lib)?;
    info!(
        entries = lib.entries,
        targets = lib.targets,
        decoys = lib.decoys,
        reference_source = ?lib.reference_source,
        runs_aligned = lib.runs_aligned,
        runs_unaligned = lib.runs_unaligned,
        entries_from_winner = lib.entries_from_winner,
        median_observations = lib.median_observations,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "second pass: empirical library"
    );
    if let Some(s) = &lib.im {
        info!(
            reference_source = ?s.reference_source,
            runs_aligned = s.runs_aligned,
            runs_unaligned = s.runs_unaligned,
            offsets = ?s.offsets,
            entries_from_runs = s.entries_from_runs,
            entries_from_winner = s.entries_from_winner,
            entries_without_im = s.entries_without_im,
            "second pass: consensus 1/K0"
        );
    }
    Ok(lib)
}

/// The second pass against the first, after the pooled second-pass rescore (`scored`, whose
/// `candidate_id`s are the empirical library's): per run, the targets each pass accepted at
/// `run_psm_q <= lib.q` and the difference, and the accepted decoys relative to the accepted
/// targets in the entries' anchor runs (where the first pass accepted the entry) and in the
/// other runs. Nothing is written to the scored table: a second-pass identification is a
/// search hit, not a transfer.
pub fn diagnose(lib: &EmpiricalLibrary, scored: &str, n_runs: usize) -> Result<Diagnostics> {
    let t = TableFile::open(scored)?;
    let cols = ["candidate_id", "source", "label", "run_psm_q"];
    let mut second: Vec<Vec<u32>> = vec![Vec::new(); n_runs];
    let mut d = Diagnostics {
        q: lib.q,
        ..Default::default()
    };
    let mut label_memo: Vec<u8> = Vec::new();
    for b in t.batches_dict(Some(&cols), BATCH_ROWS, &["label"])? {
        let b = b?;
        let cid = u32_col(&b, "candidate_id", scored)?;
        let src = u32_col(&b, "source", scored)?;
        let run_q = f64_col(&b, "run_psm_q", scored)?;
        let label_idx = b.schema().index_of("label")?;
        let label_col_ref = b.column(label_idx);
        let label_view = StrBatch::of(label_col_ref);
        let label_fallback = if label_view.is_none() {
            Some(label_col(&b, scored)?)
        } else {
            None
        };
        if let Some(StrBatch::Dict { values, .. }) = &label_view {
            label_memo.clear();
            label_memo.resize(values.len(), 0);
        }
        let cid_v = cid.values();
        let src_v = src.values();
        for i in 0..b.num_rows() {
            if !run_q.is_valid(i) || run_q.value(i) > lib.q {
                continue;
            }
            let is_decoy = match (&label_view, &label_fallback) {
                (Some(StrBatch::Plain(a)), _) => {
                    if !a.is_valid(i) {
                        continue;
                    }
                    a.value(i) == "decoy"
                }
                (
                    Some(StrBatch::Dict {
                        keys,
                        key_nulls,
                        values,
                    }),
                    _,
                ) => {
                    if key_nulls.is_some_and(|nb| nb.is_null(i)) {
                        continue;
                    }
                    let Some(idx) = usize::try_from(keys[i]).ok().filter(|&v| v < values.len())
                    else {
                        continue;
                    };
                    let mut flag = label_memo[idx];
                    if flag == 0 {
                        flag = if values.is_null(idx) {
                            3
                        } else if values.value(idx) == "decoy" {
                            2
                        } else {
                            1
                        };
                        label_memo[idx] = flag;
                    }
                    if flag == 3 {
                        continue;
                    }
                    flag == 2
                }
                (None, Some(a)) => {
                    if !a.is_valid(i) {
                        continue;
                    }
                    a.value(i) == "decoy"
                }
                (None, None) => unreachable!(),
            };
            let new_id = cid_v[i] as usize;
            let Some(&entry) = lib.entry_of.get(new_id) else {
                bail!(
                    "{scored}: candidate_id {new_id} is not a row of the empirical library \
                     ({} rows)",
                    lib.entry_of.len()
                );
            };
            let s = src_v[i];
            let anchor = lib.first_pass_accepted.contains(s, entry);
            match (is_decoy, anchor) {
                (false, true) => d.targets_anchor += 1,
                (false, false) => d.targets_non_anchor += 1,
                (true, true) => d.decoys_anchor += 1,
                (true, false) => d.decoys_non_anchor += 1,
            }
            if !is_decoy {
                if let Some(slot) = second.get_mut(s as usize) {
                    slot.push(entry);
                }
            }
        }
    }
    let frac = |dec: u64, tar: u64| (tar > 0).then(|| dec as f64 / tar as f64);
    d.decoy_fraction_anchor = frac(d.decoys_anchor, d.targets_anchor);
    d.decoy_fraction_non_anchor = frac(d.decoys_non_anchor, d.targets_non_anchor);
    let is_entry = |c: u32| lib.entry_ids.binary_search(&c).is_ok();
    for (s, sec_slot) in second.iter_mut().enumerate().take(n_runs) {
        let first = lib.first_pass_accepted.of_source(s as u32);
        let mut sec = std::mem::take(sec_slot);
        sec.sort_unstable();
        sec.dedup();
        let mut r = RunDiagnostics {
            source: s as u32,
            ..Default::default()
        };
        let (mut i, mut j) = (0usize, 0usize);
        while i < first.len() && j < sec.len() {
            match first[i].cmp(&sec[j]) {
                std::cmp::Ordering::Less => {
                    r.first_pass_accepted += 1;
                    if is_entry(first[i]) {
                        r.dropped_in_library += 1;
                    } else {
                        r.dropped_outside_library += 1;
                    }
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    r.second_pass_accepted += 1;
                    r.new += 1;
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    r.first_pass_accepted += 1;
                    r.second_pass_accepted += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < first.len() {
            r.first_pass_accepted += 1;
            if is_entry(first[i]) {
                r.dropped_in_library += 1;
            } else {
                r.dropped_outside_library += 1;
            }
            i += 1;
        }
        while j < sec.len() {
            r.second_pass_accepted += 1;
            r.new += 1;
            j += 1;
        }
        info!(
            source = s,
            first_pass = r.first_pass_accepted,
            second_pass = r.second_pass_accepted,
            new = r.new,
            dropped_in_library = r.dropped_in_library,
            dropped_outside_library = r.dropped_outside_library,
            q = lib.q,
            "second pass: accepted targets against the first pass (run_psm_q)"
        );
        d.runs.push(r);
    }
    info!(
        targets_anchor = d.targets_anchor,
        decoys_anchor = d.decoys_anchor,
        decoy_fraction_anchor = ?d.decoy_fraction_anchor,
        targets_non_anchor = d.targets_non_anchor,
        decoys_non_anchor = d.decoys_non_anchor,
        decoy_fraction_non_anchor = ?d.decoy_fraction_non_anchor,
        "second pass: accepted decoys per accepted target in anchor and non-anchor runs"
    );
    Ok(d)
}

/// Rewrite `empirical_library.json` with `d` as its `diagnostics`.
pub fn record_diagnostics(lib: &mut EmpiricalLibrary, d: Diagnostics) -> Result<()> {
    lib.diagnostics = Some(d);
    mumdia_io::json::write_json(&format!("{}/empirical_library.json", lib.dir), lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> String {
        let d =
            std::env::temp_dir().join(format!("mumdia_second_pass_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.to_str().unwrap().to_string()
    }

    #[test]
    fn the_curve_maps_a_shifted_run_onto_the_reference_and_extrapolates() {
        let pairs: Vec<(f64, f64)> = (0..1000).map(|i| (i as f64, i as f64 + 30.0)).collect();
        let k = Curve::fit(pairs, ALIGN_BINS);
        for x in [0.0, 1.5, 500.0, 998.0] {
            assert!((k.map(x) - (x + 30.0)).abs() < 1e-6, "{x}");
        }
        assert!(
            (k.map(-100.0) - (-70.0)).abs() < 1e-6,
            "below the first bin"
        );
        assert!((k.map(1500.0) - 1530.0).abs() < 1e-6, "past the last bin");
    }

    #[test]
    fn the_curve_is_monotone_on_noisy_pairs() {
        // A spike in one bin cannot make a later bin map lower.
        let mut pairs: Vec<(f64, f64)> = (0..800).map(|i| (i as f64, i as f64)).collect();
        for p in pairs.iter_mut().skip(100).take(10) {
            p.1 = 5000.0;
        }
        let k = Curve::fit(pairs, 80);
        let ys: Vec<f64> = (0..800).map(|x| k.map(x as f64)).collect();
        assert!(ys.windows(2).all(|w| w[1] >= w[0]));
    }

    #[test]
    fn a_thin_curve_extrapolates_along_its_trend_not_through_two_near_tied_bins() {
        // 200 pairs on y = x - 3 (bins of 2 and 3 pairs), the first two bins near-tied in x:
        // the slope through their medians alone is 9.47 and put 200 s at -652.7 s.
        let mut pairs = vec![
            (300.0, 296.0),
            (300.5, 298.0),
            (301.0, 303.0),
            (301.2, 306.0),
            (301.5, 309.0),
        ];
        pairs.extend((5..200).map(|i| (280.0 + 5.0 * i as f64, 277.0 + 5.0 * i as f64)));
        let k = Curve::fit(pairs, ALIGN_BINS);
        assert!((k.map(200.0) - 197.0).abs() < 5.0, "{}", k.map(200.0));
        assert!((k.map(1500.0) - 1497.0).abs() < 5.0, "{}", k.map(1500.0));
        // From 1,600 pairs (bins of 20) the slopes still run through the outer two bins.
        let mut wide: Vec<(f64, f64)> = (0..1600).map(|i| (i as f64, i as f64)).collect();
        wide[20..40].iter_mut().for_each(|p| p.1 += 10.0);
        let k = Curve::fit(wide, ALIGN_BINS);
        let two = k.cy[0] + (-100.0 - k.cx[0]) * ((k.cy[1] - k.cy[0]) / (k.cx[1] - k.cx[0]));
        assert_eq!(k.map(-100.0), two);
    }

    #[test]
    fn consensus_aligns_runs_that_share_enough_and_keeps_the_others_unaligned() {
        let mut obs: Vec<(u32, u32, f64)> = Vec::new();
        // Run 0 (the reference, most apexes): 400 candidates at rt = 10 * c.
        for c in 0..400u32 {
            obs.push((0, c, 10.0 * c as f64));
        }
        // Run 1: 300 of them 20 s late, and candidate 1000 that only run 1 saw.
        for c in 0..300u32 {
            obs.push((1, c, 10.0 * c as f64 + 20.0));
        }
        obs.push((1, 1000, 520.0));
        // Run 2: 50 shared, 40 s late: too few to align, so it keeps its own scale.
        for c in 0..50u32 {
            obs.push((2, c, 10.0 * c as f64 + 40.0));
        }
        let cons = consensus(&obs);
        assert_eq!(cons.reference, Some(0));
        assert_eq!((cons.aligned, cons.unaligned), (2, 1));
        let (rt, n) = cons.rt[&1000];
        assert!(
            (rt - 500.0).abs() < 1e-3,
            "run 1's 520 s is the reference's 500 s: {rt}"
        );
        assert_eq!(n, 1);
        // Candidate 10: 100 (run 0), 120 -> 100 (run 1), 140 unaligned (run 2): median 100.
        let (rt, n) = cons.rt[&10];
        assert!((rt - 100.0).abs() < 1e-3, "{rt}");
        assert_eq!(n, 3);
    }

    /// A library of `n` peptidoforms, each a target (even id) and its decoy (odd id) sharing
    /// `peptidoform_id`, plus a second charge state of peptidoform 0 at the end.
    fn library(dir: &str, n: u32) -> (String, String) {
        let p = format!("{dir}/prec.parquet");
        let f = format!("{dir}/frag.parquet");
        let rows = 2 * n + 2;
        let mut pf: Vec<u32> = (0..2 * n).map(|i| i / 2).collect();
        pf.extend([0, 0]);
        let mut charge = vec![2i32; 2 * n as usize];
        charge.extend([3, 3]);
        let label: Vec<String> = (0..rows)
            .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
            .collect();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..rows).collect()),
                Col::U32("peptidoform_id".into(), pf.clone()),
                Col::U32("base_peptide_id".into(), pf.clone()),
                Col::Str(
                    "peptidoform".into(),
                    pf.iter().map(|x| format!("P{x}")).collect(),
                ),
                Col::I32("charge".into(), charge),
                Col::F64(
                    "precursor_mz".into(),
                    (0..rows).map(|i| 400.0 + i as f64).collect(),
                ),
                Col::F32("predicted_irt".into(), vec![-1.0; rows as usize]),
                Col::Str("label".into(), label),
                Col::Str("protein".into(), vec!["X".to_string(); rows as usize]),
            ],
        )
        .unwrap();
        write_table(
            &f,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    (0..rows).flat_map(|c| [c, c]).collect(),
                ),
                Col::F32(
                    "frag_mz".into(),
                    (0..2 * rows).map(|i| 100.0 + i as f32).collect(),
                ),
            ],
        )
        .unwrap();
        (p, f)
    }

    #[test]
    fn the_empirical_library_holds_each_entry_and_its_decoy_at_the_consensus_rt() {
        let dir = tmp("build");
        let (lp, lf) = library(&dir, 4);
        // Scored rows over two runs. Targets 0 and 2 are accepted experiment-wide (2 in run 1
        // only, by its winner row); target 4 is confident in run 0 but not accepted
        // experiment-wide; decoy 1 would pass every cut and must not enter.
        let scored = format!("{dir}/scored.parquet");
        let rows: Vec<(u32, u32, &str, f64, f64, f64)> = vec![
            // (candidate, source, label, run_psm_q, precursor_q, apex_rt)
            (0, 0, "target", 0.001, 0.001, 100.0),
            (0, 1, "target", 0.002, 1.0, 104.0),
            (2, 1, "target", 0.5, 0.004, 300.0),
            (4, 0, "target", 0.001, 0.2, 500.0),
            (1, 0, "decoy", 0.001, 0.001, 700.0),
        ];
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::U32("source".into(), rows.iter().map(|r| r.1).collect()),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.2.to_string()).collect(),
                ),
                Col::F64("run_psm_q".into(), rows.iter().map(|r| r.3).collect()),
                Col::F64("precursor_q".into(), rows.iter().map(|r| r.4).collect()),
                Col::F64("apex_rt".into(), rows.iter().map(|r| r.5).collect()),
            ],
        )
        .unwrap();
        let out = format!("{dir}/emp");
        let lib = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &[],
            chromatograms: &[],
            out_dir: &out,
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        assert_eq!(lib.entries, 2);
        assert_eq!(
            (lib.targets, lib.decoys),
            (2, 2),
            "each entry with its own decoy"
        );
        assert_eq!(
            lib.entries_from_winner, 1,
            "target 2 was confident in no run"
        );
        let t = TableFile::open(&lib.precursors).unwrap();
        assert_eq!(
            t.u32("candidate_id").unwrap(),
            vec![0, 1, 2, 3],
            "contiguous ids"
        );
        assert_eq!(
            t.f64("precursor_mz").unwrap(),
            vec![400.0, 401.0, 402.0, 403.0],
            "library order kept; the charge-3 rows of peptidoform 0 are not entries"
        );
        // Target 0: run 0 is the reference (one apex each, the lower source wins the tie) and
        // run 1 shares too little to align, so its 104 s stays as it is: median 102 s.
        let irt = t.f32("predicted_irt").unwrap();
        assert_eq!(
            irt,
            vec![102.0, 102.0, 300.0, 300.0],
            "decoys take their target's RT"
        );
        assert_eq!(
            TableFile::open(&lib.fragments)
                .unwrap()
                .u32("candidate_id")
                .unwrap(),
            vec![0, 0, 1, 1, 2, 2, 3, 3]
        );
        assert!(std::path::Path::new(&format!("{out}/empirical_library.json")).exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A precursor table of one base peptide at charge 2 for `plan_rows`: rows
    /// `(peptidoform_id, peptidoform, label)`, `candidate_id` the row index, the precursor
    /// m/z from the mass model.
    fn pairing_library(dir: &str, rows: &[(u32, &str, &str)]) -> (String, Vec<f64>) {
        let p = format!("{dir}/prec.parquet");
        let n = rows.len();
        let mz: Vec<f64> = rows
            .iter()
            .map(|r| {
                let seq = r.1.strip_prefix("DECOY_").unwrap_or(r.1);
                mumdia_core::mass::parse_peptidoform(seq)
                    .unwrap()
                    .precursor_mz(2)
            })
            .collect();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("peptidoform_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::U32("base_peptide_id".into(), vec![7; n]),
                Col::Str(
                    "peptidoform".into(),
                    rows.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::I32("charge".into(), vec![2; n]),
                Col::F64("precursor_mz".into(), mz.clone()),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.2.to_string()).collect(),
                ),
            ],
        )
        .unwrap();
        (p, mz)
    }

    #[test]
    fn a_native_decoy_with_its_own_peptidoform_id_is_paired_by_rank_in_its_composition() {
        // One base peptide at charge 2 with two positional isomers: targets at peptidoform
        // ids 10 and 11, their decoys at 20 and 21 (the native digest numbers decoys
        // separately). The entry is the second target, so its decoy is the second decoy.
        let dir = tmp("native");
        let (p, _) = pairing_library(
            &dir,
            &[
                (10, "S[Phospho]PTK", "target"),
                (20, "T[Phospho]PSK", "decoy"),
                (11, "SPT[Phospho]K", "target"),
                (21, "TPS[Phospho]K", "decoy"),
            ],
        );
        let irt: BTreeMap<u32, f32> = [(2, 42.0)].into_iter().collect();
        let (rows, unpaired) = plan_rows(&p, &irt).unwrap();
        let kept: Vec<(u32, u32)> = rows.into_iter().collect();
        assert_eq!(kept, vec![(2, 2), (3, 2)], "the decoy belongs to entry 2");
        assert_eq!(unpaired, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Two variable modifications on a native library: the decoy is the reversed sequence, so
    /// its modforms are enumerated in the other order (`peptidoforms::variable_combos` walks
    /// the candidate sites from the N-terminus). `MSPEPTIDEK` with Oxidation (M) and Phospho
    /// (S), at most two per peptide: the target's forms are unmodified, oxidised,
    /// phosphorylated, both; the decoy `EDITPEPSMK`'s unmodified, phosphorylated, oxidised,
    /// both. Rank over the group paired the phosphorylated target with the oxidised decoy;
    /// every pair now shares its composition and its precursor m/z.
    #[test]
    fn two_variable_modifications_pair_by_composition_not_by_rank() {
        let dir = tmp("twomods");
        let rows = [
            (0, "MSPEPTIDEK", "target"),
            (1, "M[Oxidation]SPEPTIDEK", "target"),
            (2, "MS[Phospho]PEPTIDEK", "target"),
            (3, "M[Oxidation]S[Phospho]PEPTIDEK", "target"),
            (4, "EDITPEPSMK", "decoy"),
            (5, "EDITPEPS[Phospho]MK", "decoy"),
            (6, "EDITPEPSM[Oxidation]K", "decoy"),
            (7, "EDITPEPS[Phospho]M[Oxidation]K", "decoy"),
        ];
        let (p, mz) = pairing_library(&dir, &rows);
        let entries: BTreeMap<u32, f32> = (0..4).map(|c| (c, 1.0)).collect();
        let (kept, unpaired) = plan_rows(&p, &entries).unwrap();
        assert_eq!(unpaired, 0);
        let decoy_of = |target: u32| -> u32 {
            let d: Vec<u32> = kept
                .iter()
                .filter(|&(&row, &entry)| entry == target && row != target)
                .map(|(&row, _)| row)
                .collect();
            assert_eq!(d.len(), 1, "one decoy for target {target}: {d:?}");
            d[0]
        };
        assert_eq!(decoy_of(0), 4, "unmodified");
        assert_eq!(decoy_of(1), 6, "oxidised with oxidised (rank gave 5)");
        assert_eq!(
            decoy_of(2),
            5,
            "phosphorylated with phosphorylated (rank gave 6)"
        );
        assert_eq!(decoy_of(3), 7, "both modifications");
        for t in 0..4u32 {
            let d = decoy_of(t) as usize;
            assert!(
                (mz[t as usize] - mz[d]).abs() < 1e-9,
                "{} and {} share a precursor m/z",
                rows[t as usize].1,
                rows[d].1
            );
        }
        // one entry alone takes its own decoy and nothing else
        let one: BTreeMap<u32, f32> = [(2, 1.0)].into_iter().collect();
        let (kept, _) = plan_rows(&p, &one).unwrap();
        assert_eq!(kept.into_iter().collect::<Vec<_>>(), vec![(2, 2), (5, 2)]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An imported library's decoy carries the `DECOY_` marker and its target's
    /// `peptidoform_id`. The shared id pairs them inside the composition, also where another
    /// target of the group has lost its decoy: rank would have moved every later pair by one.
    #[test]
    fn an_imported_decoy_is_paired_by_its_shared_peptidoform_id() {
        let dir = tmp("imported");
        let (p, _) = pairing_library(
            &dir,
            &[
                (5, "S[Phospho]PTYK", "target"),
                (6, "SPT[Phospho]YK", "target"),
                (7, "SPTY[Phospho]K", "target"),
                (5, "DECOY_YTPS[Phospho]K", "decoy"),
                (7, "DECOY_Y[Phospho]TPSK", "decoy"),
            ],
        );
        let entries: BTreeMap<u32, f32> = (0..3).map(|c| (c, 1.0)).collect();
        let (kept, unpaired) = plan_rows(&p, &entries).unwrap();
        assert_eq!(
            kept.into_iter().collect::<Vec<_>>(),
            vec![(0, 0), (1, 1), (2, 2), (3, 0), (4, 2)]
        );
        assert_eq!(unpaired, 1, "the middle target has no decoy");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The parallel scan over row-group spans plans what the single-group table plans,
    /// with a base peptide's members spread over several row groups.
    #[test]
    fn the_plan_does_not_depend_on_the_row_groups() {
        let dir = tmp("spans");
        let n = 6_000u32;
        let cols = || {
            vec![
                Col::U32("candidate_id".into(), (0..n).collect()),
                // Decoys numbered apart from their targets, as the native digest does.
                Col::U32(
                    "peptidoform_id".into(),
                    (0..n).map(|c| (c % 2) * n + c / 2).collect(),
                ),
                // Each base peptide's rows are 500 apart: in different row groups below.
                Col::U32(
                    "base_peptide_id".into(),
                    (0..n).map(|c| c / 2 % 250).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    (0..n)
                        .map(|c| {
                            if c % 2 == 0 {
                                "PEPTIDEK"
                            } else {
                                "DECOY_EDITPEPK"
                            }
                            .to_string()
                        })
                        .collect(),
                ),
                Col::I32(
                    "charge".into(),
                    (0..n).map(|c| 2 + (c / 2 % 2) as i32).collect(),
                ),
                Col::F64("precursor_mz".into(), vec![500.0; n as usize]),
                Col::Str(
                    "label".into(),
                    (0..n)
                        .map(|c| if c % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
            ]
        };
        let one = format!("{dir}/one.parquet");
        write_table(&one, cols()).unwrap();
        let many = format!("{dir}/many.parquet");
        let mut w = mumdia_io::table::TableWriter::new(&many).with_row_group_rows(256);
        w.write_cols(cols()).unwrap();
        w.close().unwrap();
        assert!(
            TableFile::open(&many)
                .unwrap()
                .row_group_stats("candidate_id")
                .unwrap()
                .len()
                > 1
        );
        let entries: BTreeMap<u32, f32> = (0..n).step_by(7).map(|c| (c - c % 2, 1.0)).collect();
        let a = plan_rows(&one, &entries).unwrap();
        let b = plan_rows(&many, &entries).unwrap();
        assert!(a.0.len() > entries.len(), "decoys are paired in");
        assert_eq!(a, b);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_first_pass_without_entries_writes_only_the_summary() {
        let dir = tmp("empty");
        let (lp, lf) = library(&dir, 2);
        let scored = format!("{dir}/scored.parquet");
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![0]),
                Col::U32("source".into(), vec![0]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::F64("run_psm_q".into(), vec![0.5]),
                Col::F64("precursor_q".into(), vec![0.5]),
                Col::F64("apex_rt".into(), vec![10.0]),
            ],
        )
        .unwrap();
        let out = format!("{dir}/emp");
        let lib = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &[],
            chromatograms: &[],
            out_dir: &out,
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        assert_eq!((lib.entries, lib.targets), (0, 0));
        assert!(!std::path::Path::new(&lib.precursors).exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn consensus_im_moves_each_run_by_its_median_offset_onto_the_reference() {
        let mut obs: Vec<(u32, u32, f64)> = Vec::new();
        for c in 0..300u32 {
            obs.push((0, c, 0.8 + 1e-4 * c as f64));
            obs.push((1, c, 0.8 + 1e-4 * c as f64 + 0.01));
        }
        // Run 2 shares too little: it keeps its own scale.
        for c in 0..50u32 {
            obs.push((2, c, 0.9));
        }
        let ic = consensus_im(&obs, 0);
        assert_eq!((ic.aligned, ic.unaligned), (2, 1));
        assert_eq!(ic.offsets.len(), 2, "the reference and run 1");
        assert_eq!(ic.offsets[&0], 0.0);
        assert!((ic.offsets[&1] + 0.01).abs() < 1e-12, "{:?}", ic.offsets);
        let (v, n) = ic.im[&100];
        assert!((v - 0.81).abs() < 1e-9, "{v}");
        assert_eq!(n, 2);
        // Candidate 10: 0.801 twice and 0.9 unaligned: the median is 0.801.
        let (v, n) = ic.im[&10];
        assert!((v - 0.801).abs() < 1e-9, "{v}");
        assert_eq!(n, 3);
    }

    /// A library of `n` target/decoy pairs (target `2k`, decoy `2k + 1`, one peptidoform and
    /// one precursor m/z per pair) with a nullable `predicted_im`, two runs' first-pass scored
    /// rows over every target, and each run's `psms_extracted` with the 1/K0 evidence when
    /// `with_im` (v4) and without it otherwise (v2). Run 1 elutes 20 s later and 0.01 higher
    /// in 1/K0 than run 0, and its rows were selected at peak rank 1.
    fn im_experiment(dir: &str, n: u32, with_im: bool) -> (String, String, String, Vec<String>) {
        let p = format!("{dir}/prec.parquet");
        let f = format!("{dir}/frag.parquet");
        let rows = 2 * n;
        let pf: Vec<u32> = (0..rows).map(|i| i / 2).collect();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..rows).collect()),
                Col::U32("peptidoform_id".into(), pf.clone()),
                Col::U32("base_peptide_id".into(), pf.clone()),
                Col::Str(
                    "peptidoform".into(),
                    pf.iter().map(|x| format!("P{x}")).collect(),
                ),
                Col::I32("charge".into(), vec![2; rows as usize]),
                Col::F64(
                    "precursor_mz".into(),
                    (0..rows).map(|i| 400.0 + (i / 2) as f64).collect(),
                ),
                Col::F32("predicted_irt".into(), vec![-1.0; rows as usize]),
                Col::OptF64("predicted_im".into(), vec![Some(0.5); rows as usize]),
                Col::Str(
                    "label".into(),
                    (0..rows)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
                Col::Str("protein".into(), vec!["X".to_string(); rows as usize]),
            ],
        )
        .unwrap();
        write_table(
            &f,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    (0..rows).flat_map(|c| [c, c]).collect(),
                ),
                Col::F32(
                    "frag_mz".into(),
                    (0..2 * rows).map(|i| 100.0 + i as f32).collect(),
                ),
            ],
        )
        .unwrap();
        // Scored rows: every target in both runs; target 0 is confident in no run (its
        // winner is run 1's row), so it takes the winner's 1/K0.
        let scored = format!("{dir}/scored.parquet");
        let (mut cid, mut src, mut rq, mut pq, mut rt, mut rank) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for s in 0..2u32 {
            for k in 0..n {
                cid.push(2 * k);
                src.push(s);
                rq.push(if k == 0 { 0.5 } else { 0.001 });
                pq.push(if k == 0 && s == 0 { 1.0 } else { 0.001 });
                rt.push(10.0 * k as f64 + 20.0 * s as f64);
                rank.push(s as i32);
            }
        }
        let m = cid.len();
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), cid),
                Col::U32("source".into(), src),
                Col::Str("label".into(), vec!["target".to_string(); m]),
                Col::F64("run_psm_q".into(), rq),
                Col::F64("precursor_q".into(), pq),
                Col::F64("apex_rt".into(), rt),
                Col::I32("selected_peak_rank".into(), rank),
            ],
        )
        .unwrap();
        // Each run's extracted rows: rank 0 and rank 1 of every target, the selected rank
        // carrying the run's 1/K0 and the other an unrelated value.
        let mut psms = Vec::new();
        for s in 0..2u32 {
            let path = format!("{dir}/psms_{s}.parquet");
            let (mut c, mut r, mut im) = (vec![], vec![], vec![]);
            for k in 0..n {
                for rk in 0..2i32 {
                    c.push(2 * k);
                    r.push(rk);
                    let v = if rk == s as i32 {
                        0.8 + 1e-4 * k as f64 + 0.01 * s as f64
                    } else {
                        1.4
                    };
                    im.push(with_im.then_some(v));
                }
            }
            let rows = c.len();
            let mut cols = vec![
                Col::U32("candidate_id".into(), c),
                Col::I32("peak_rank".into(), r),
                Col::OptF64("apex_im".into(), im),
            ];
            if with_im {
                cols.push(Col::OptF64("ms1_apex_im".into(), vec![None; rows]));
            }
            write_table(&path, cols).unwrap();
            psms.push(path);
        }
        (p, f, scored, psms)
    }

    /// The consensus 1/K0 of the empirical library, and the pair rule it rests on: within
    /// every pair `plan_rows` formed, the target and its decoy carry the same precursor m/z,
    /// `predicted_irt` and `predicted_im`.
    #[test]
    fn the_empirical_library_carries_a_consensus_im_shared_within_every_pair() {
        let dir = tmp("im");
        let n = 250u32;
        let (lp, lf, scored, psms) = im_experiment(&dir, n, true);
        let out = format!("{dir}/emp");
        let lib = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &psms,
            chromatograms: &[],
            out_dir: &out,
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        assert_eq!(
            (lib.entries, lib.targets, lib.decoys),
            (n as u64, n as u64, n as u64)
        );
        let im = lib.im.as_ref().expect("a consensus 1/K0");
        assert_eq!(im.reference_source, Some(0));
        assert_eq!((im.runs_aligned, im.runs_unaligned), (2, 0));
        assert!((im.offsets[&1] + 0.01).abs() < 1e-9, "{:?}", im.offsets);
        assert_eq!(
            (
                im.entries_from_runs,
                im.entries_from_winner,
                im.entries_without_im
            ),
            (n as u64 - 1, 1, 0)
        );
        let t = TableFile::open(&lib.precursors).unwrap();
        let (cid, mz) = (
            t.u32("candidate_id").unwrap(),
            t.f64("precursor_mz").unwrap(),
        );
        let (irt, pim) = (
            t.f32("predicted_irt").unwrap(),
            t.opt_f64("predicted_im").unwrap(),
        );
        let label = t.str("label").unwrap();
        assert_eq!(cid, (0..2 * n).collect::<Vec<_>>());
        for k in 0..n as usize {
            let (a, b) = (2 * k, 2 * k + 1);
            assert_eq!((label[a].as_str(), label[b].as_str()), ("target", "decoy"));
            assert_eq!(mz[a].to_bits(), mz[b].to_bits(), "pair {k}: precursor_mz");
            assert_eq!(
                irt[a].to_bits(),
                irt[b].to_bits(),
                "pair {k}: predicted_irt"
            );
            assert_eq!(
                pim[a].map(f64::to_bits),
                pim[b].map(f64::to_bits),
                "pair {k}: predicted_im"
            );
        }
        // The selected rank's 1/K0, put on the reference's scale, not the other rank's.
        assert!((pim[2 * 100].unwrap() - (0.8 + 1e-4 * 100.0)).abs() < 1e-9);
        let json: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}/empirical_library.json")).unwrap();
        assert_eq!(json["im"]["offsets"]["0"], 0.0);
        assert!(json.get("diagnostics").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Target 0 was confident in no run, and its winning row is run 1's, which elutes 20 s
    /// later and 0.01 higher in 1/K0 than the reference run 0: both values come back onto the
    /// reference's scale.
    #[test]
    fn a_winner_only_entry_takes_its_winning_row_on_the_reference_scale() {
        let dir = tmp("winner");
        let (lp, lf, scored, psms) = im_experiment(&dir, 250, true);
        let lib = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &psms,
            chromatograms: &[],
            out_dir: &format!("{dir}/emp"),
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        assert_eq!(
            (lib.reference_source, lib.entries_from_winner),
            (Some(0), 1)
        );
        let t = TableFile::open(&lib.precursors).unwrap();
        let irt = t.f32("predicted_irt").unwrap();
        let pim = t.opt_f64("predicted_im").unwrap();
        assert!(
            irt[0].abs() < 1e-3,
            "run 1's 20 s is the reference's 0 s: {}",
            irt[0]
        );
        assert!((pim[0].unwrap() - 0.80).abs() < 1e-9, "{:?}", pim[0]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Without the 1/K0 evidence (a 3D experiment) the library keeps its `predicted_im`, and
    /// the empirical library's summary and tables are those of a build that never looked for
    /// one.
    #[test]
    fn a_3d_experiment_gets_no_consensus_im_and_the_same_library() {
        let dir = tmp("im3d");
        let (lp, lf, scored, psms) = im_experiment(&dir, 250, false);
        let build = |tag: &str, psms: &[String]| {
            let out = format!("{dir}/{tag}");
            let lib = build_library(&BuildParams {
                scored: &scored,
                lib_precursors: &lp,
                lib_fragments: &lf,
                psms_extracted: psms,
                chromatograms: &[],
                out_dir: &out,
                q: 0.01,
                empirical_spectra: EmpiricalSpectra::Off,
                empirical_spectra_prior: 1.0,
                predicted_fragments: false,
                empirical_rt: EmpiricalRtOptions::default(),
            })
            .unwrap();
            let bytes = |p: &str| std::fs::read(p).unwrap();
            (
                lib,
                bytes(&format!("{out}/lib_precursors.parquet")),
                bytes(&format!("{out}/lib_fragments.parquet")),
                std::fs::read_to_string(format!("{out}/empirical_library.json")).unwrap(),
            )
        };
        let (lib, p1, f1, j1) = build("with", &psms);
        let (_, p2, f2, j2) = build("without", &[]);
        assert!(lib.im.is_none());
        assert_eq!((p1, f1), (p2, f2));
        // The summaries differ only in their directory.
        assert_eq!(j1.replace("/with/", "/without/"), j2);
        assert!(!j1.contains("\"im\""));
        let t = TableFile::open(&lib.precursors).unwrap();
        assert!(t
            .opt_f64("predicted_im")
            .unwrap()
            .iter()
            .all(|v| *v == Some(0.5)));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The second pass against the first: per run the new and dropped targets, and the
    /// accepted decoys per accepted target in the entries' anchor runs and in the others.
    #[test]
    fn the_diagnostics_compare_each_run_with_the_first_pass() {
        let dir = tmp("diag");
        let (lp, lf, scored, psms) = im_experiment(&dir, 250, true);
        let out = format!("{dir}/emp");
        let mut lib = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &psms,
            chromatograms: &[],
            out_dir: &out,
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        // First pass: run 0 and run 1 accepted targets 2..500 (entry 0 in neither).
        // Second pass, run 0: targets of entries 1..=9 (new ids 2, 4, .., 18) and the decoy
        // of entry 1 (new id 3), all in anchor runs; entry 0's target (new id 0) and decoy
        // (new id 1), both in a non-anchor run, and one row above the cut.
        let rows: Vec<(u32, u32, &str, f64)> = (1..10u32)
            .map(|k| (2 * k, 0, "target", 0.001))
            .chain([
                (3, 0, "decoy", 0.002),
                (0, 0, "target", 0.003),
                (1, 0, "decoy", 0.004),
                (20, 0, "target", 0.5),
            ])
            .collect();
        let s2 = format!("{dir}/scored2.parquet");
        write_table(
            &s2,
            vec![
                Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::U32("source".into(), rows.iter().map(|r| r.1).collect()),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.2.to_string()).collect(),
                ),
                Col::F64("run_psm_q".into(), rows.iter().map(|r| r.3).collect()),
            ],
        )
        .unwrap();
        let d = diagnose(&lib, &s2, 2).unwrap();
        assert_eq!((d.targets_anchor, d.decoys_anchor), (9, 1));
        assert_eq!((d.targets_non_anchor, d.decoys_non_anchor), (1, 1));
        assert!((d.decoy_fraction_anchor.unwrap() - 1.0 / 9.0).abs() < 1e-12);
        assert_eq!(d.decoy_fraction_non_anchor, Some(1.0));
        let r0 = &d.runs[0];
        assert_eq!(
            (
                r0.first_pass_accepted,
                r0.second_pass_accepted,
                r0.new,
                r0.dropped_in_library
            ),
            (249, 10, 1, 240)
        );
        assert_eq!(r0.dropped_outside_library, 0);
        assert_eq!(
            (d.runs[1].second_pass_accepted, d.runs[1].dropped_in_library),
            (0, 249)
        );
        record_diagnostics(&mut lib, d).unwrap();
        let json: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}/empirical_library.json")).unwrap();
        assert_eq!(json["diagnostics"]["targets_anchor"], 9);
        assert_eq!(json["diagnostics"]["runs"][0]["new"], 1);
        // An id outside the library is an error, not a silent miss.
        let bad = format!("{dir}/scored_bad.parquet");
        write_table(
            &bad,
            vec![
                Col::U32("candidate_id".into(), vec![10_000]),
                Col::U32("source".into(), vec![0]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::F64("run_psm_q".into(), vec![0.001]),
            ],
        )
        .unwrap();
        assert!(diagnose(&lib, &bad, 2).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empirical_spectra_shrink_and_replace_update_target_and_rank_match_decoy() {
        use crate::chromatograms::{Encoder, Layout, Optional, Rows};
        let dir = tmp("emp_spec");
        let lp = format!("{dir}/prec.parquet");
        let lf = format!("{dir}/frag.parquet");
        // One pair: target 0 and paired decoy 1, 4 fragments each with distinct predicted ranks.
        write_table(
            &lp,
            vec![
                Col::U32("candidate_id".into(), vec![0, 1]),
                Col::U32("peptidoform_id".into(), vec![0, 0]),
                Col::U32("base_peptide_id".into(), vec![0, 0]),
                Col::Str("peptidoform".into(), vec!["PEP".into(), "PEP".into()]),
                Col::I32("charge".into(), vec![2, 2]),
                Col::F64("precursor_mz".into(), vec![500.0, 500.0]),
                Col::F32("predicted_irt".into(), vec![-1.0, -1.0]),
                Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
                Col::Str("protein".into(), vec!["P".into(), "P".into()]),
            ],
        )
        .unwrap();
        // Library normalized predictions for target 0: [0.4, 0.3, 0.2, 0.1] (sum = 1.0).
        // Decoy 1 has rank order: y1 (0.10, rank 3), y2 (0.40, rank 0), y3 (0.20, rank 2), y4 (0.30, rank 1).
        write_table(
            &lf,
            vec![
                Col::U32("candidate_id".into(), vec![0, 0, 0, 0, 1, 1, 1, 1]),
                Col::F32(
                    "frag_mz".into(),
                    vec![200.0, 300.0, 400.0, 500.0, 205.0, 305.0, 405.0, 505.0],
                ),
                Col::F32(
                    "predicted_intensity".into(),
                    vec![0.4, 0.3, 0.2, 0.1, 0.1, 0.4, 0.2, 0.3],
                ),
                Col::Str(
                    "name".into(),
                    vec![
                        "y1".into(),
                        "y2".into(),
                        "y3".into(),
                        "y4".into(),
                        "y1".into(),
                        "y2".into(),
                        "y3".into(),
                        "y4".into(),
                    ],
                ),
            ],
        )
        .unwrap();

        let scored = format!("{dir}/scored.parquet");
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![0, 0]),
                Col::U32("source".into(), vec![0, 1]),
                Col::Str("label".into(), vec!["target".into(), "target".into()]),
                Col::F64("run_psm_q".into(), vec![0.001, 0.002]),
                Col::F64("precursor_q".into(), vec![0.001, 0.001]),
                Col::F64("apex_rt".into(), vec![100.0, 100.0]),
            ],
        )
        .unwrap();

        // Two runs with apex scans at RT 100.0:
        // Run 0 normalized obs: [0.1, 0.2, 0.7, 0.0]; Run 1 normalized obs: [0.3, 0.2, 0.5, 0.0]
        // Median across runs: [0.2, 0.2, 0.6, 0.0] (sum = 1.0; y4 hits MIN_EMPIRICAL_INTENSITY).
        let run_obs = [
            vec![100.0f32, 200.0, 700.0, 0.0],
            vec![600.0f32, 400.0, 1000.0, 0.0],
        ];
        let mut chrom_paths = Vec::new();
        for (s, obs) in run_obs.iter().enumerate() {
            let p = format!("{dir}/chrom_{s}.parquet");
            let mut enc = Encoder::new(64);
            let mut rows_v2 = Rows::default();
            let rt_axis = vec![98.0f32, 100.0, 102.0];
            for (k, &v) in obs.iter().enumerate() {
                let er = enc.encode(0, rt_axis.clone(), vec![0.0, v, 0.0]).unwrap();
                rows_v2.cid.push(0);
                rows_v2.name.push(format!("y{}", k + 1));
                rows_v2.frag_mz.push(200.0 + k as f64 * 100.0);
                rows_v2.frag_obs_mz.push(200.0 + k as f64 * 100.0);
                rows_v2.predicted_intensity.push(1.0);
                rows_v2.rt.push(er.rt);
                rows_v2.intensity.push(er.intensity);
                rows_v2.trace_offset.push(er.trace_offset);
                rows_v2.trace_len.push(er.trace_len);
            }
            write_table(&p, rows_v2.into_cols(Layout::V2, Optional::ALL)).unwrap();
            chrom_paths.push(p);
        }

        // 1. Off: original predicted intensities preserved untouched.
        let lib_off = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &[],
            chromatograms: &chrom_paths,
            out_dir: &format!("{dir}/off"),
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Off,
            empirical_spectra_prior: 1.0,
            predicted_fragments: true,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        assert_eq!(
            TableFile::open(&lib_off.fragments)
                .unwrap()
                .f32("predicted_intensity")
                .unwrap(),
            vec![0.4, 0.3, 0.2, 0.1, 0.1, 0.4, 0.2, 0.3]
        );
        // No empirical update, so no second table.
        assert!(lib_off.fragments_predicted.is_none());

        // 2. Replace: target gets [0.2, 0.2, 0.6, 1e-5], decoy gets sorted [0.6, 0.2, 0.2, 1e-5]
        // mapped onto decoy rank order [3, 0, 2, 1] -> [1e-5, 0.6, 0.2, 0.2].
        let lib_rep = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &[],
            chromatograms: &chrom_paths,
            out_dir: &format!("{dir}/replace"),
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Replace,
            empirical_spectra_prior: 1.0,
            predicted_fragments: false,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        let rep_int = TableFile::open(&lib_rep.fragments)
            .unwrap()
            .f32("predicted_intensity")
            .unwrap();
        // Not asked for (`quant.pattern_source = extracted`): nothing more is written.
        assert!(lib_rep.fragments_predicted.is_none());
        assert!(
            !std::path::Path::new(&format!("{dir}/replace/lib_fragments_predicted.parquet"))
                .exists()
        );
        let want_t = [0.2f32, 0.2, 0.6, MIN_EMPIRICAL_INTENSITY as f32];
        let want_d = [MIN_EMPIRICAL_INTENSITY as f32, 0.6, 0.2, 0.2];
        for k in 0..4 {
            assert!(
                (rep_int[k] - want_t[k]).abs() < 1e-6,
                "target[{k}]={}",
                rep_int[k]
            );
            assert!(
                (rep_int[4 + k] - want_d[k]).abs() < 1e-6,
                "decoy[{k}]={}",
                rep_int[4 + k]
            );
            assert!(rep_int[k] > 0.0 && rep_int[4 + k] > 0.0);
        }

        // 3. Shrink with prior=2.0, n_obs=2 -> 0.5 * med + 0.5 * pred = [0.3, 0.25, 0.4, 0.05].
        // Sorted desc: [0.4, 0.3, 0.25, 0.05] -> decoy ranks [3, 0, 2, 1] -> [0.05, 0.4, 0.25, 0.3].
        let lib_shr = build_library(&BuildParams {
            scored: &scored,
            lib_precursors: &lp,
            lib_fragments: &lf,
            psms_extracted: &[],
            chromatograms: &chrom_paths,
            out_dir: &format!("{dir}/shrink"),
            q: 0.01,
            empirical_spectra: EmpiricalSpectra::Shrink,
            empirical_spectra_prior: 2.0,
            predicted_fragments: true,
            empirical_rt: EmpiricalRtOptions::default(),
        })
        .unwrap();
        // Asked for with an empirical update: the same rows with the library's intensities.
        let pred = TableFile::open(lib_shr.fragments_predicted.as_deref().unwrap()).unwrap();
        assert_eq!(
            pred.f32("predicted_intensity").unwrap(),
            vec![0.4, 0.3, 0.2, 0.1, 0.1, 0.4, 0.2, 0.3]
        );
        assert_eq!(
            pred.u32("candidate_id").unwrap(),
            TableFile::open(&lib_shr.fragments)
                .unwrap()
                .u32("candidate_id")
                .unwrap()
        );
        let shr_int = TableFile::open(&lib_shr.fragments)
            .unwrap()
            .f32("predicted_intensity")
            .unwrap();
        let want_st = [0.3f32, 0.25, 0.4, 0.05];
        let want_sd = [0.05f32, 0.4, 0.25, 0.3];
        for k in 0..4 {
            assert!(
                (shr_int[k] - want_st[k]).abs() < 1e-6,
                "shrink target[{k}]={}",
                shr_int[k]
            );
            assert!(
                (shr_int[4 + k] - want_sd[k]).abs() < 1e-6,
                "shrink decoy[{k}]={}",
                shr_int[4 + k]
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empirical_run_rt_fits_above_threshold_and_falls_back_below() {
        let mut obs = Vec::new();
        // Run 0: 300 shared anchors (reference); Run 1: shifted by +12s + 0.02*rt + small jitter;
        // Run 2: only 50 anchors (< MIN_SHARED) -> must fall back (absent from map).
        for cid in 0..300u32 {
            let rt0 = 100.0 + f64::from(cid) * 2.0;
            let jitter = match cid % 5 {
                0 => -1.0,
                1 => -0.4,
                2 => 0.0,
                3 => 0.4,
                _ => 1.0,
            };
            let rt1 = 12.0 + 1.02 * rt0 + jitter;
            obs.push((0u32, cid, rt0));
            obs.push((1u32, cid, rt1));
            if cid < 50 {
                obs.push((2u32, cid, rt0 + 5.0));
            }
        }
        let cons = consensus(&obs);
        let irt: BTreeMap<u32, f32> = cons.rt.iter().map(|(&c, &(v, _))| (c, v)).collect();
        let fits = fit_empirical_run_rts(&obs, &irt, &cons.rt, EmpiricalRtOptions::default());
        assert!(fits.contains_key(&0));
        assert!(fits.contains_key(&1));
        assert!(
            !fits.contains_key(&2),
            "run with < MIN_SHARED anchors must fall back to rt-im-train"
        );
        let r1 = &fits[&1];
        assert!(r1.summary.cross_run_anchors);
        assert_eq!(r1.summary.n_anchors, 300);
        // Predicted run-1 RT near mid-gradient should match 12 + 1.02 * rt0 within ~1 s.
        let pred_mid = r1.curve.map(f64::from(irt[&150]));
        let want_mid = 12.0 + 1.02 * (100.0 + 300.0);
        assert!(
            (pred_mid - want_mid).abs() < 1.5,
            "pred={pred_mid} want={want_mid}"
        );
        // Tight residuals -> w_rt floored at 6.0 s, apex prior positive, tol = 3.
        assert_eq!(r1.summary.w_rt_s, 6.0);
        assert!(r1.summary.apex_rt_prior_s >= 0.5 && r1.summary.apex_rt_prior_s < 4.0);
        assert_eq!(r1.summary.apex_count_tol, Some(3));

        // Disabled returns empty map.
        let off = fit_empirical_run_rts(
            &obs,
            &irt,
            &cons.rt,
            EmpiricalRtOptions {
                enabled: false,
                ..EmpiricalRtOptions::default()
            },
        );
        assert!(off.is_empty());

        // Contaminating 1% of run-1 anchors with +100s outliers must not blow up w_rt_s
        // beyond 3.5 * p95 (while clean p95 stays small).
        let mut obs_noisy = obs.clone();
        for item in &mut obs_noisy {
            if item.0 == 1 && item.1 < 3 {
                item.2 += 120.0;
            }
        }
        let cons_n = consensus(&obs_noisy);
        let irt_n: BTreeMap<u32, f32> = cons_n.rt.iter().map(|(&c, &(v, _))| (c, v)).collect();
        let fits_n = fit_empirical_run_rts(
            &obs_noisy,
            &irt_n,
            &cons_n.rt,
            EmpiricalRtOptions::default(),
        );
        let r1n = &fits_n[&1].summary;
        assert!(
            r1n.p995_s > 50.0,
            "expected contaminated p99.5 > 50s, got {}",
            r1n.p995_s
        );
        assert!(
            r1n.w_rt_s <= (3.5 * r1n.p95_s).max(6.0) + 1e-6,
            "w_rt_s={} must be capped at max(6.0, 3.5 * p95={})",
            r1n.w_rt_s,
            3.5 * r1n.p95_s
        );
    }

    #[test]
    fn adaptive_bins_and_empirical_run_im_recover_rt_dependent_drift() {
        assert_eq!(adaptive_bins(500), ALIGN_BINS);
        assert_eq!(adaptive_bins(30_000), 200);
        assert_eq!(adaptive_bins(200_000), 400);
        assert_eq!(im_drift_bins(250), IM_RT_DRIFT_BINS_MIN);
        assert_eq!(im_drift_bins(1_500), 15);
        assert_eq!(im_drift_bins(50_000), IM_RT_DRIFT_BINS);

        // Synthetic 4D experiment: Run 0 is reference, Run 1 has a +0.008 global 1/K0 offset
        // plus a smooth RT-dependent TIMS drift of +0.006 * sin(pi * rt / 1200).
        // Run 2 has only 50 anchors (< MIN_SHARED) and must fall back (absent from map).
        let mut obs_im = Vec::new();
        let mut scan_obs: BTreeMap<(u32, u32), Obs> = BTreeMap::new();
        let mut im_cons: BTreeMap<u32, f64> = BTreeMap::new();
        let mut im_counts: BTreeMap<u32, (f64, u32)> = BTreeMap::new();
        for cid in 0..600u32 {
            let rt = 100.0 + f64::from(cid) * 2.0;
            let base_im = 0.75 + 0.0008 * f64::from(cid);
            let drift = 0.006 * (std::f64::consts::PI * (rt - 100.0) / 1200.0).sin();
            let im1 = base_im + 0.008 + drift;
            im_cons.insert(cid, base_im);
            im_counts.insert(cid, (base_im, 2));
            obs_im.push((0u32, cid, base_im));
            obs_im.push((1u32, cid, im1));
            scan_obs.insert((0, cid), Obs { rt, rank: 0 });
            scan_obs.insert((1, cid), Obs { rt, rank: 0 });
            if cid < 50 {
                obs_im.push((2u32, cid, base_im + 0.01));
                scan_obs.insert((2, cid), Obs { rt, rank: 0 });
            }
        }
        let fits = fit_empirical_run_ims(&obs_im, &scan_obs, &im_cons, &im_counts, true);
        assert!(fits.contains_key(&0));
        assert!(fits.contains_key(&1));
        assert!(!fits.contains_key(&2));
        let r1 = &fits[&1];
        assert!(r1.rt_drift.is_some());
        assert_eq!(r1.n_anchors, 600);
        // Check recovered prediction at peak drift (rt = 700, sin(pi/2) = 1.0 -> +0.014 total).
        let pred_peak = r1.offset + r1.rt_drift.as_ref().unwrap().map(700.0);
        assert!(
            (pred_peak - 0.014).abs() < 0.001,
            "peak drift recovery: {pred_peak} vs 0.014"
        );
        // Residuals after RT drift removal should be tiny -> w_im floored at EMPIRICAL_IM_WINDOW_MIN.
        assert!(r1.sigma_mad_im < 0.001, "sigma_mad_im={}", r1.sigma_mad_im);
        assert_eq!(r1.w_im, EMPIRICAL_IM_WINDOW_MIN);
        assert!(fit_empirical_run_ims(&obs_im, &scan_obs, &im_cons, &im_counts, false).is_empty());
    }

    #[test]
    fn candidate_row_group_spans_coalesces_contiguous_groups() {
        use mumdia_io::table::TableWriter;
        let dir = tmp("rg_coalesce");
        let p = format!("{dir}/multi.parquet");
        let mut w = TableWriter::new(&p).with_row_group_rows(4);
        for g in 0..6u32 {
            let base = g * 10;
            w.write_cols(vec![Col::U32(
                "candidate_id".into(),
                vec![base, base + 1, base + 2, base + 3],
            )])
            .unwrap();
        }
        w.close().unwrap();
        let tf = TableFile::open(&p).unwrap();
        assert_eq!(candidate_row_group_spans(&tf, &[]), Vec::new());
        assert_eq!(
            candidate_row_group_spans(&tf, &[1, 11, 31, 41]),
            vec![(0, 8), (12, 8)]
        );
        assert_eq!(candidate_row_group_spans(&tf, &[99]), Vec::new());
        assert_eq!(
            candidate_row_group_spans(&tf, &[0, 10, 20, 30, 40, 50]),
            vec![(0, 24)]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empirical_spectra_matches_reference_across_row_groups_ms1_duplicates_and_non_contiguous() {
        use crate::chromatograms::{Encoder, Layout, Optional, Rows};
        use mumdia_io::table::TableWriter;

        let dir = tmp("emp_spec_edge");
        let lp = format!("{dir}/prec.parquet");
        let lf32 = format!("{dir}/frag_f32.parquet");
        let lf64 = format!("{dir}/frag_f64.parquet");

        // Targets 0 (decoy 1) and 2 (decoy 3); extra unaccepted candidates 100..112.
        let mut p_cid = Vec::new();
        let mut p_pf = Vec::new();
        let mut p_base = Vec::new();
        let mut p_pform = Vec::new();
        let mut p_z = Vec::new();
        let mut p_mz = Vec::new();
        let mut p_irt = Vec::new();
        let mut p_lab = Vec::new();
        let mut p_prot = Vec::new();
        for &(c, pf, lab, mz) in &[
            (0u32, 0u32, "target", 500.0),
            (1, 0, "decoy", 500.0),
            (2, 1, "target", 600.0),
            (3, 1, "decoy", 600.0),
        ] {
            p_cid.push(c);
            p_pf.push(pf);
            p_base.push(pf);
            p_pform.push(format!("PEP{pf}"));
            p_z.push(2);
            p_mz.push(mz);
            p_irt.push(0.0f32);
            p_lab.push(lab.to_string());
            p_prot.push("P".to_string());
        }
        write_table(
            &lp,
            vec![
                Col::U32("candidate_id".into(), p_cid),
                Col::U32("peptidoform_id".into(), p_pf),
                Col::U32("base_peptide_id".into(), p_base),
                Col::Str("peptidoform".into(), p_pform),
                Col::I32("charge".into(), p_z),
                Col::F64("precursor_mz".into(), p_mz),
                Col::F32("predicted_irt".into(), p_irt),
                Col::Str("label".into(), p_lab),
                Col::Str("protein".into(), p_prot),
            ],
        )
        .unwrap();

        // Multi-RG lib_fragments (row_group_rows = 4); target 0 has duplicate fragment name `y1`.
        let frag_rows: Vec<(u32, &str, f32)> = vec![
            (0, "y1", 0.30),
            (0, "y2", 0.25),
            (0, "y1", 0.15), // duplicate library fragment name
            (0, "y3", 0.30),
            (1, "y1", 0.10),
            (1, "y2", 0.40),
            (1, "y3", 0.20),
            (1, "y4", 0.30),
            (2, "y1", 0.50),
            (2, "y2", 0.30),
            (2, "y3", 0.20),
            (3, "y1", 0.20),
            (3, "y2", 0.50),
            (3, "y3", 0.30),
            // Extra unaccepted candidates to create skipped row groups.
            (100, "y1", 0.50),
            (101, "y1", 0.50),
            (102, "y1", 0.50),
            (103, "y1", 0.50),
            (104, "y1", 0.50),
            (105, "y1", 0.50),
        ];
        for (path, as_f64) in [(&lf32, false), (&lf64, true)] {
            let mut w = TableWriter::new(path).with_row_group_rows(4);
            for chunk in frag_rows.chunks(4) {
                let cids: Vec<u32> = chunk.iter().map(|r| r.0).collect();
                let nms: Vec<String> = chunk.iter().map(|r| r.1.to_string()).collect();
                let mzs: Vec<f32> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, _)| 200.0 + i as f32)
                    .collect();
                let pcol = if as_f64 {
                    Col::F64(
                        "predicted_intensity".into(),
                        chunk.iter().map(|r| f64::from(r.2)).collect(),
                    )
                } else {
                    Col::F32(
                        "predicted_intensity".into(),
                        chunk.iter().map(|r| r.2).collect(),
                    )
                };
                w.write_cols(vec![
                    Col::U32("candidate_id".into(), cids),
                    Col::F32("frag_mz".into(), mzs),
                    pcol,
                    Col::Str("name".into(), nms),
                ])
                .unwrap();
            }
            w.close().unwrap();
        }

        // 3 runs: target 0 observed in runs 0,1,2 (odd); target 2 observed in runs 0,1 (even).
        let mut obs = BTreeMap::new();
        for s in 0..3u32 {
            obs.insert((s, 0), Obs { rt: 100.0, rank: 0 });
        }
        for s in 0..2u32 {
            obs.insert((s, 2), Obs { rt: 200.0, rank: 0 });
        }
        let scan = Scan {
            entries: vec![0, 2],
            obs,
            winner: BTreeMap::new(),
        };
        let rows: BTreeMap<u32, u32> = [(0, 0), (1, 0), (2, 2), (3, 2)].into_iter().collect();

        // Run 0: v2 table where `ms1_prec` carries the FIRST `rt_axis` of target 0,
        // `y1` appears twice (max rule: 300 > 100), and target 0 is revisited non-contiguously
        // after target 2 with higher `y2` (400 > 200).
        let rt0 = vec![98.0f32, 100.0, 102.0];
        let rt2 = vec![198.0f32, 200.0, 202.0];
        let push_v2 =
            |rows_v2: &mut Rows, enc: &mut Encoder, c: u32, nm: &str, rt: &[f32], it: Vec<f32>| {
                let er = enc.encode(c, rt.to_vec(), it).unwrap();
                rows_v2.cid.push(c);
                rows_v2.name.push(nm.to_string());
                rows_v2.frag_mz.push(200.0);
                rows_v2.frag_obs_mz.push(200.0);
                rows_v2.predicted_intensity.push(1.0);
                rows_v2.rt.push(er.rt);
                rows_v2.intensity.push(er.intensity);
                rows_v2.trace_offset.push(er.trace_offset);
                rows_v2.trace_len.push(er.trace_len);
            };
        let c0 = format!("{dir}/c0.parquet");
        {
            let mut enc = Encoder::new(64);
            let mut rv = Rows::default();
            push_v2(&mut rv, &mut enc, 0, "ms1_prec", &rt0, vec![0.0, 50.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y1", &rt0, vec![0.0, 100.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y1", &rt0, vec![0.0, 300.0, 0.0]); // max -> 300
            push_v2(&mut rv, &mut enc, 0, "y2", &rt0, vec![0.0, 200.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y3", &rt0, vec![0.0, 100.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y1", &rt2, vec![0.0, 500.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y2", &rt2, vec![0.0, 300.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y3", &rt2, vec![0.0, 200.0, 0.0]);
            // Non-contiguous revisit of target 0 with higher y2.
            push_v2(&mut rv, &mut enc, 0, "y2", &rt0, vec![0.0, 400.0, 0.0]);
            write_table(&c0, rv.into_cols(Layout::V2, Optional::ALL)).unwrap();
        }
        // Run 1: v2 table, contiguous.
        let c1 = format!("{dir}/c1.parquet");
        {
            let mut enc = Encoder::new(64);
            let mut rv = Rows::default();
            push_v2(&mut rv, &mut enc, 0, "y1", &rt0, vec![0.0, 200.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y2", &rt0, vec![0.0, 300.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y3", &rt0, vec![0.0, 300.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y1", &rt2, vec![0.0, 100.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y2", &rt2, vec![0.0, 400.0, 0.0]);
            push_v2(&mut rv, &mut enc, 2, "y3", &rt2, vec![0.0, 500.0, 0.0]);
            write_table(&c1, rv.into_cols(Layout::V2, Optional::ALL)).unwrap();
        }
        // Run 2: v2 table, only target 0.
        let c2 = format!("{dir}/c2.parquet");
        {
            let mut enc = Encoder::new(64);
            let mut rv = Rows::default();
            push_v2(&mut rv, &mut enc, 0, "y1", &rt0, vec![0.0, 100.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y2", &rt0, vec![0.0, 500.0, 0.0]);
            push_v2(&mut rv, &mut enc, 0, "y3", &rt0, vec![0.0, 300.0, 0.0]);
            write_table(&c2, rv.into_cols(Layout::V2, Optional::ALL)).unwrap();
        }
        let chroms = vec![c0, c1, c2];

        // Reference computation matching original semantics exactly.
        let ref_for = |mode: EmpiricalSpectra, prior: f64| -> HashMap<u32, Vec<f32>> {
            let mut obs_map: HashMap<(u32, u32), Vec<f64>> = HashMap::new();
            // Target 0: [y1, y2, y1, y3]
            obs_map.insert((0, 0), vec![300.0, 400.0, 300.0, 100.0]);
            obs_map.insert((1, 0), vec![200.0, 300.0, 200.0, 300.0]);
            obs_map.insert((2, 0), vec![100.0, 500.0, 100.0, 300.0]);
            // Target 2: [y1, y2, y3]
            obs_map.insert((0, 2), vec![500.0, 300.0, 200.0]);
            obs_map.insert((1, 2), vec![100.0, 400.0, 500.0]);
            let mut out = HashMap::new();
            for (t, d, t_preds, d_preds, srcs) in [
                (
                    0u32,
                    1u32,
                    vec![
                        f64::from(0.30f32),
                        f64::from(0.25f32),
                        f64::from(0.15f32),
                        f64::from(0.30f32),
                    ],
                    vec![
                        f64::from(0.10f32),
                        f64::from(0.40f32),
                        f64::from(0.20f32),
                        f64::from(0.30f32),
                    ],
                    vec![0u32, 1, 2],
                ),
                (
                    2,
                    3,
                    vec![f64::from(0.50f32), f64::from(0.30f32), f64::from(0.20f32)],
                    vec![f64::from(0.20f32), f64::from(0.50f32), f64::from(0.30f32)],
                    vec![0, 1],
                ),
            ] {
                let m = t_preds.len();
                let sum_p: f64 = t_preds.iter().sum();
                let mut per_frag = vec![Vec::new(); m];
                for &s in &srcs {
                    let rv = &obs_map[&(s, t)];
                    let tot: f64 = rv.iter().sum();
                    for k in 0..m {
                        per_frag[k].push(rv[k] / tot);
                    }
                }
                let mut med = vec![0.0; m];
                for k in 0..m {
                    per_frag[k].sort_by(f64::total_cmp);
                    med[k] = median_sorted(&per_frag[k]);
                }
                let sm: f64 = med.iter().sum();
                med.iter_mut().for_each(|v| *v /= sm);
                let n_f = srcs.len() as f64;
                let t_new: Vec<f32> = (0..m)
                    .map(|k| {
                        let pn = t_preds[k] / sum_p;
                        let w = match mode {
                            EmpiricalSpectra::Off => pn,
                            EmpiricalSpectra::Replace => med[k],
                            EmpiricalSpectra::Shrink => (n_f * med[k] + prior * pn) / (n_f + prior),
                        };
                        (w.max(MIN_EMPIRICAL_INTENSITY) * sum_p) as f32
                    })
                    .collect();
                let mut sv = t_new.clone();
                sv.sort_by(|a, b| b.total_cmp(a));
                let md = d_preds.len();
                let mut ridx: Vec<usize> = (0..md).collect();
                ridx.sort_by(|&a, &b| d_preds[b].total_cmp(&d_preds[a]).then(a.cmp(&b)));
                let mut d_new = vec![0.0f32; md];
                for (r, &ok) in ridx.iter().enumerate() {
                    let sr = if md == m {
                        r
                    } else if md == 1 {
                        0
                    } else {
                        (r * (m - 1)) / (md - 1)
                    };
                    d_new[ok] = sv[sr];
                }
                out.insert(t, t_new);
                out.insert(d, d_new);
            }
            out
        };

        let to_bits = |m: &HashMap<u32, Vec<f32>>| -> BTreeMap<u32, Vec<u32>> {
            m.iter()
                .map(|(&k, v)| (k, v.iter().map(|x| x.to_bits()).collect()))
                .collect()
        };

        for mode in [EmpiricalSpectra::Replace, EmpiricalSpectra::Shrink] {
            let want = to_bits(&ref_for(mode, 2.0));
            for lib_path in [&lf32, &lf64] {
                let bp = BuildParams {
                    scored: "",
                    lib_precursors: &lp,
                    lib_fragments: lib_path,
                    psms_extracted: &[],
                    chromatograms: &chroms,
                    out_dir: &dir,
                    q: 0.01,
                    empirical_spectra: mode,
                    empirical_spectra_prior: 2.0,
                    predicted_fragments: false,
                    empirical_rt: EmpiricalRtOptions::default(),
                };
                let p1 = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap();
                let g1 = to_bits(
                    &p1.install(|| empirical_fragment_intensities(&bp, &scan, &rows).unwrap()),
                );
                let p4 = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap();
                let g4 = to_bits(
                    &p4.install(|| empirical_fragment_intensities(&bp, &scan, &rows).unwrap()),
                );
                assert_eq!(g1, want, "mode={mode:?} lib={lib_path} t=1");
                assert_eq!(g4, want, "mode={mode:?} lib={lib_path} t=4");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apex_im_of_streams_bounded_handles_duplicate_nan_and_3d_missing_col() {
        let dir = tmp("sp3_apex_im");
        let p_3d = format!("{dir}/psms_3d.parquet");
        write_table(
            &p_3d,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::I32("peak_rank".into(), vec![0]),
                Col::OptF64("apex_im".into(), vec![Some(1.1)]),
            ],
        )
        .unwrap();
        let p_all_null = format!("{dir}/psms_all_null.parquet");
        write_table(
            &p_all_null,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::I32("peak_rank".into(), vec![0]),
                Col::OptF64("ms1_apex_im".into(), vec![None]),
                Col::OptF64("apex_im".into(), vec![None]),
            ],
        )
        .unwrap();
        // Sources 0..8 exercise > MAX_APEX_IM_READERS waves; source 2 tests duplicate (c, r)
        // where row 2 is NaN (must drop!) and same (s, c) with ranks 0 and 1 (largest rank wins!).
        let mut paths = vec![p_3d, p_all_null];
        for s in 2..9u32 {
            let p = format!("{dir}/psms_{s}.parquet");
            if s == 2 {
                write_table(
                    &p,
                    vec![
                        Col::U32("candidate_id".into(), vec![10, 10, 20, 20]),
                        Col::I32("peak_rank".into(), vec![0, 0, 0, 1]),
                        Col::OptF64("ms1_apex_im".into(), vec![Some(1.0); 4]),
                        Col::OptF64(
                            "apex_im".into(),
                            vec![Some(1.23), Some(f64::NAN), Some(0.85), Some(0.95)],
                        ),
                    ],
                )
                .unwrap();
            } else {
                write_table(
                    &p,
                    vec![
                        Col::U32("candidate_id".into(), vec![20]),
                        Col::I32("peak_rank".into(), vec![0]),
                        Col::OptF64("ms1_apex_im".into(), vec![Some(1.0)]),
                        Col::OptF64("apex_im".into(), vec![Some(1.0 + s as f64 * 0.01)]),
                    ],
                )
                .unwrap();
            }
            paths.push(p);
        }
        let mut obs = BTreeMap::new();
        obs.insert((0, 1), Obs { rt: 1.0, rank: 0 });
        obs.insert((1, 1), Obs { rt: 1.0, rank: 0 });
        obs.insert((2, 10), Obs { rt: 1.0, rank: 0 });
        obs.insert((2, 20), Obs { rt: 1.0, rank: 0 });
        for s in 3..9u32 {
            obs.insert((s, 20), Obs { rt: 1.0, rank: 0 });
        }
        let mut winner = BTreeMap::new();
        winner.insert(
            20,
            WinnerObs {
                rt: 1.0,
                source: 2,
                rank: 1,
            },
        );
        let scan = Scan {
            entries: vec![1, 10, 20],
            obs,
            winner,
        };
        let got = apex_im_of(&scan, |_| true, &paths).unwrap();
        assert!(!got.contains_key(&(0, 1)), "3D table lacks ms1_apex_im");
        assert!(!got.contains_key(&(1, 1)), "all-null apex_im");
        assert!(
            !got.contains_key(&(2, 10)),
            "later NaN overwrites earlier finite"
        );
        assert_eq!(got.get(&(2, 20)), Some(&0.95), "largest rank wins");
        for s in 3..9u32 {
            assert_eq!(got.get(&(s, 20)), Some(&(1.0 + s as f64 * 0.01)));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn accepted_by_source_csr_handles_empty_sparse_duplicates_and_clear() {
        let empty = AcceptedBySource::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.of_source(0), &[] as &[u32]);
        assert!(!empty.contains(0, 1));

        let mut csr =
            AcceptedBySource::from_pairs([(5, 30), (0, 20), (0, 10), (0, 10), (5, 10), (5, 30)]);
        assert_eq!(csr.len(), 4);
        assert!(!csr.is_empty());
        assert_eq!(csr.of_source(0), &[10, 20]);
        assert_eq!(csr.of_source(1), &[] as &[u32]);
        assert_eq!(csr.of_source(4), &[] as &[u32]);
        assert_eq!(csr.of_source(5), &[10, 30]);
        assert_eq!(csr.of_source(6), &[] as &[u32]);
        assert!(csr.contains(0, 10));
        assert!(!csr.contains(0, 15));
        assert!(csr.contains(5, 30));
        csr.clear();
        assert!(csr.is_empty());
        assert_eq!(csr.offsets.capacity(), 0);
        assert_eq!(csr.cids.capacity(), 0);
    }

    #[test]
    fn diagnose_linear_merge_matches_reference_with_duplicates_and_out_of_range_source() {
        let dir = tmp("sp4_diag");
        let scored = format!("{dir}/s2.parquet");
        write_table(
            &scored,
            vec![
                // new_id 0 -> entry 10, new_id 1 -> entry 20, new_id 2 -> entry 30
                // Source 0: entry 10 twice (duplicate promoted peak), entry 30 (new), decoy of 10 (anchor)
                // Source 5 (>= n_runs=2): target entry 20 (non-anchor), decoy entry 20 (non-anchor)
                Col::U32("candidate_id".into(), vec![0, 0, 2, 0, 1, 1]),
                Col::U32("source".into(), vec![0, 0, 0, 0, 5, 5]),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "target".into(),
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                        "decoy".into(),
                    ],
                ),
                Col::F64(
                    "run_psm_q".into(),
                    vec![0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
                ),
            ],
        )
        .unwrap();
        let lib = EmpiricalLibrary {
            precursors: String::new(),
            fragments: String::new(),
            fragments_predicted: None,
            entries: 3,
            targets: 3,
            decoys: 3,
            fragment_rows: 0,
            reference_source: Some(0),
            runs_aligned: 1,
            runs_unaligned: 0,
            entries_from_winner: 0,
            entries_without_decoy: 0,
            median_observations: 1.0,
            q: 0.01,
            im: None,
            diagnostics: None,
            run_rt_summary: BTreeMap::new(),
            dir: dir.clone(),
            entry_ids: vec![10, 20, 30],
            entry_of: vec![10, 20, 30],
            // Source 0 accepted 10 (in lib), 20 (in lib, dropped), 99 (outside lib, dropped).
            // Source 1 accepted 30 (in lib, dropped).
            first_pass_accepted: AcceptedBySource::from_pairs([(0, 10), (0, 20), (0, 99), (1, 30)]),
            run_rt: BTreeMap::new(),
            run_im: BTreeMap::new(),
        };
        let d = diagnose(&lib, &scored, 2).unwrap();
        assert_eq!(d.targets_anchor, 2);
        assert_eq!(d.decoys_anchor, 1);
        assert_eq!(d.targets_non_anchor, 2);
        assert_eq!(d.decoys_non_anchor, 1);
        let r0 = &d.runs[0];
        assert_eq!(r0.first_pass_accepted, 3);
        assert_eq!(r0.second_pass_accepted, 2);
        assert_eq!(r0.new, 1);
        assert_eq!(r0.dropped_in_library, 1);
        assert_eq!(r0.dropped_outside_library, 1);
        let r1 = &d.runs[1];
        assert_eq!(r1.first_pass_accepted, 1);
        assert_eq!(r1.second_pass_accepted, 0);
        assert_eq!(r1.new, 0);
        assert_eq!(r1.dropped_in_library, 1);
        assert_eq!(r1.dropped_outside_library, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn composition_key_fast_matches_hypotheses_composition_key_on_corpus() {
        let corpus = [
            "",
            "PEPTIDEK",
            "peptider",
            "DECOY_PEPTIDEK",
            "DECOY_MS[Phospho]PEPTIDEM[Oxidation]K",
            "PEPTXB",
            "PEPJOUZ",
            "PEP\u{00E9}K",
            "PEP123K",
            "[Acetyl]-PEPTIDEK",
            "[Acetyl]-PEPTIDEK-[+10.0]",
            "PEPK-[+10]",
            "PEPK[+0.0]",
            "PEPK[-0.0]",
            "M[Oxidation]S[Phospho]T[Phospho]Y[Phospho]C[Carbamidomethyl]K[Acetyl]",
            "[+15.9949]-A[+1]B[-2]C[+3]D[-4]E[+5]-[+6]",
            "PEPK[NaN]",
            "PEPK[inf]",
            "PEPK[+++15.99]",
            "PEPK[+-15.99]",
            "PEPK[+]",
            "PEPK[]",
            "PEPK[Oxidation",
            "PEP-[+10]TIDE",
            "-[+10]PEP",
            "PEP-[+10]-[+20]",
            "[Acetyl]--[+10]",
            "-[+10]",
            "PEPK[Oxidation][Phospho]",
            "[Acetyl]PEPTIDE",
            "PEP-TIDE",
        ];
        for pf in corpus {
            let want = crate::stages::localise::hypotheses::composition_key(pf);
            let got = composition_key_fast(pf).map(|k| k.as_slice().to_vec());
            assert_eq!(got, want, "mismatch on {pf:?}");
        }
        // Verify exact ordering: None < Some([]) < Some([neg]) < Some([pos]).
        let mut ci = CompInterner::new();
        let id_neg = ci.intern_opt(composition_key_fast("PEPK[-10.0]"));
        let id_pos = ci.intern_opt(composition_key_fast("PEPK[+10.0]"));
        assert_eq!(
            cmp_comp(COMP_NONE, COMP_EMPTY, &ci.vals),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            cmp_comp(COMP_EMPTY, id_neg, &ci.vals),
            std::cmp::Ordering::Less
        );
        assert_eq!(cmp_comp(id_neg, id_pos, &ci.vals), std::cmp::Ordering::Less);
        assert_eq!(
            cmp_comp(id_pos, COMP_NONE, &ci.vals),
            std::cmp::Ordering::Greater
        );
    }

    #[test]
    fn plan_rows_i32_and_i64_fallback_match_and_handle_sparse_and_dense_groups() {
        let dir = tmp("sp5_i32_i64");
        let p_i32 = format!("{dir}/lib_i32.parquet");
        let p_i64 = format!("{dir}/lib_i64.parquet");
        let cids = vec![100u32, 101, 200, 201, 500, 501];
        let pf_ids = vec![10u32, 11, 20, 21, 30, 31];
        let bases = vec![1u32, 1, 2, 2, 3, 3];
        let pfs = vec![
            "MS[Phospho]K".to_string(),
            "SM[Phospho]K".to_string(),
            "BAD[NaN]K".to_string(),
            "BAD[inf]K".to_string(),
            "PEPTIDEK".to_string(),
            "EDITPEPK".to_string(),
        ];
        let charges_i32 = vec![2i32, 2, 3, 3, 2, 2];
        let charges_i64 = vec![2i64, 2, 3, 3, 2, 2];
        let mzs = vec![500.0, 500.0, 600.0, 600.0, 400.0, 400.0];
        let labels = vec![
            "target".to_string(),
            "decoy".to_string(),
            "target".to_string(),
            "decoy".to_string(),
            "target".to_string(),
            "decoy".to_string(),
        ];
        write_table(
            &p_i32,
            vec![
                Col::U32("candidate_id".into(), cids.clone()),
                Col::U32("peptidoform_id".into(), pf_ids.clone()),
                Col::U32("base_peptide_id".into(), bases.clone()),
                Col::Str("peptidoform".into(), pfs.clone()),
                Col::I32("charge".into(), charges_i32),
                Col::F64("precursor_mz".into(), mzs.clone()),
                Col::Str("label".into(), labels.clone()),
            ],
        )
        .unwrap();
        write_table(
            &p_i64,
            vec![
                Col::U32("candidate_id".into(), cids),
                Col::U32("peptidoform_id".into(), pf_ids),
                Col::U32("base_peptide_id".into(), bases),
                Col::Str("peptidoform".into(), pfs),
                Col::I64("charge".into(), charges_i64),
                Col::F64("precursor_mz".into(), mzs),
                Col::Str("label".into(), labels),
            ],
        )
        .unwrap();
        let entries: BTreeMap<u32, ()> = [(100, ()), (200, ())].into_iter().collect();
        let r_i32 = plan_rows(&p_i32, &entries).unwrap();
        let r_i64 = plan_rows(&p_i64, &entries).unwrap();
        let ft_i32 = TableFile::open(&p_i32).unwrap();
        let r_pre = plan_rows_typed::<i32>(&ft_i32, &p_i32, &entries, true).unwrap();
        assert_eq!(r_i32, r_i64);
        assert_eq!(r_i32, r_pre);
        assert_eq!(r_i32.0.get(&101), Some(&100));
        assert_eq!(r_i32.0.get(&201), Some(&200));
        assert_eq!(r_i32.1, 0);
        std::fs::remove_dir_all(&dir).ok();
    }
}
