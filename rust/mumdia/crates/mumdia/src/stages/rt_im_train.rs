//! Stage B `mumdia rt-im-train`: per-run RT calibration and windows
//! (docs/08_rt_im_train.md). Calibrates the run-independent predicted iRT to
//! observed RT from confident seed PSMs, then sets a per-candidate RT window from
//! the residuals. When the seed carries `observed_im` (spectra with 1/K0) and the library
//! `predicted_im`, the same confident targets calibrate ion mobility: a per-charge linear
//! map in CCS space and a held-out half-window (`fit_im`). Otherwise the IM columns are
//! null and `cal.json` has no IM block. The sidecars are not re-run here.

use std::borrow::Cow;
use std::collections::HashMap;
use std::time::Instant;

use anyhow::{anyhow, Result};
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
};
use mumdia_core::config::{CalibrationMethod, FallbackWindows, RtImTrainConfig};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{require_no_nulls, Col, TableFile, TableWriter, WRITE_TABLE_CHUNK_ROWS};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

use crate::calibrate::{linear_fit, percentile, x_domain_inliers, Loess, MAD_TO_SIGMA};

pub struct RtImTrainParams<'a> {
    pub seed_psms: &'a str,
    pub library_precursors: &'a str,
    pub out_windows: &'a str,
    pub out_cal: &'a str,
    pub cfg: &'a RtImTrainConfig,
    pub config_hash: &'a str,
    /// Take each anchor's predicted iRT from the seed table's own `predicted_irt` column
    /// instead of joining the library by `candidate_id`. For a pooled seed of a grouped
    /// run: its ids are library-wide while the band's table is local, and the pooling step
    /// has refreshed the column from the re-predicted band libraries, so the seed is the
    /// source of truth there. Off, anchors outside the library are dropped silently.
    pub anchor_irt_from_seed: bool,
    /// `library_precursors` is the WHOLE library and the windows are written for its rows
    /// `[first, first + n)` only, with local ids `0..n`: what the same rows written out as a
    /// band file would give. `None` reads the whole table.
    pub precursor_span: Option<(usize, usize)>,
    /// The second pass of match-between-runs raised `cfg.im_window_min` to this run's
    /// first-pass `w_im`; recorded in `cal.json` as `im_window_floor`. `None` everywhere else.
    pub im_window_floor: Option<ImWindowFloor<'a>>,
    /// The seed's own confident cut (`search_seed.fdr_seed`): an ion-mobility anchor must be
    /// at or below it as well as below `cfg.q_train`. Until `im_window_sizing =
    /// seed_decoy_corrected` only those targets carried `observed_im`, so a relaxed anchor
    /// cut (`anchor_q_ladder`) never added IM anchors; the sizing gives weaker rows an
    /// `observed_im` for its window estimate, and this keeps them out of the calibration.
    /// `None`: `cfg.q_train` alone.
    pub im_anchor_q: Option<f64>,
    /// Take the ion-mobility anchors and the 1/K0 window sizing from this seed-shaped table
    /// instead of `seed_psms` (`rt_im_train.bootstrap_im_mass_anchors`: the bootstrap
    /// search's PSMs, `rt_bootstrap::Recal`), with the same `cfg.q_train` and `im_anchor_q`
    /// cuts. The retention-time anchors stay `seed_psms`'. Recorded in `cal.json` as
    /// `im_anchor_source`. `None`: `seed_psms`.
    pub im_psms: Option<&'a str>,
}

/// Where a run's 1/K0 window floor came from: the configured `im_window_min`, an earlier
/// pass's `w_im` and the `cal.json` it was read from. Two rules, by `fragment_width`:
///
/// - `false`, the final pass of a run recalibrated from its bootstrap search
///   (`rt_bootstrap::Recal`): the floor is the larger of the configured value and the
///   bootstrap pass's `w_im`, and it is what `cfg.im_window_min` already holds.
/// - `true`, the second pass of match-between-runs
///   (`run_experiment::search_second_pass`): `cfg.im_window_min` is the configured value,
///   and the width fitted here is widened by the fragment mobility half-width in quadrature
///   and capped at the first pass's `w_im` (`fragment_width_w_im`).
#[derive(Clone, Copy, Debug)]
pub struct ImWindowFloor<'a> {
    pub configured: f64,
    pub first_pass_w_im: f64,
    pub source: &'a str,
    pub fragment_width: bool,
}

/// Half-width in 1/K0 (V s cm^-2) that holds one precursor's fragment centroids around its
/// apex 1/K0: the 1/K0 gate tests every fragment centroid against the window, and a centroid
/// of a few ions scatters over its ion's mobility peak, where the anchors' residual that
/// sizes `w_im` is the error of a median over all fragments. Narrowing the first-pass window
/// to `apex_im +/- 0.020` lost no identifications and `+/- 0.012` lost 1.4%
/// (docs/35_diapasef.md section 12), and the raw summation band is flat from 0.012 to 0.020
/// (section 6). An assumption until the second pass is measured with it (arm T9 and the
/// multi-run entrapment, docs/35 section 14).
pub(crate) const FRAG_IM_HALF_WIDTH: f64 = 0.021;

/// The second pass's 1/K0 half-window from the width `fitted` on its own anchors and the
/// run's first-pass `w_im`.
///
/// The second pass predicts a precursor's 1/K0 from its consensus over the runs, so its
/// anchors' residual is the run-to-run alignment error alone (0.008-0.010), and a window
/// that narrow cuts fragment centroids off the precursor's own mobility peak. The alignment
/// error and the fragments' scatter around the apex are independent, so they add in
/// quadrature: `hypot(fitted, FRAG_IM_HALF_WIDTH)`. The first pass's `w_im` caps it: that
/// window also holds the library's prediction error, which the consensus removes, so the
/// second pass is never wider than the first unless its own fit is.
///
/// Through 0.16.0 the floor was the first pass's `w_im` itself. That was measured at
/// 0.033-0.034; the decoy-corrected sizing and the 1.3 multiplier have since taken it to
/// 0.05-0.07 on low-input runs, where it left the second pass little 1/K0 specificity.
pub(crate) fn fragment_width_w_im(fitted: f64, first_pass_w_im: f64) -> f64 {
    fitted
        .hypot(FRAG_IM_HALF_WIDTH)
        .min(first_pass_w_im)
        .max(fitted)
}

/// `calibration_status` of a run with fewer than two target anchors: no iRT -> RT mapping,
/// so every candidate is extracted over the whole gradient (`rt_health` reports it).
pub(crate) const INSUFFICIENT_ANCHORS_STATUS: &str = "insufficient_anchors_unbounded";
/// `calibration_status` of a run with too few anchors for a residual-sized window: the
/// broad `fallback_rt_window_s` around a fit on those few anchors.
pub(crate) const FALLBACK_FIXED_STATUS: &str = "fallback_fixed";
/// `calibration_status` of a run with fewer than two target anchors under
/// `fallback_windows = library`: the library's iRT range mapped onto the run's gradient
/// ([`library_range_map`]).
pub(crate) const FALLBACK_LIBRARY_STATUS: &str = "fallback_library";
/// `w_im_sizing` of the 1/K0 window of `fallback_windows = library` on a run without an
/// ion-mobility calibration: the library's `predicted_im` plus or minus `fallback_im_window`.
const IM_FALLBACK_SIZING: &str = "fallback_library";

/// The RT window of `fallback_windows = library` (docs/08_rt_im_train.md section 4i).
#[derive(Clone, Copy, Debug, PartialEq)]
struct LibraryRangeMap {
    /// The library's `predicted_irt`, 1st and 99th percentile.
    irt: (f64, f64),
    /// The seed's `observed_rt` (every row, targets and decoys), 1st and 99th percentile.
    rt: (f64, f64),
    slope: f64,
    intercept: f64,
    half_width: f64,
}

fn downcast<'a, T: 'static>(col: &'a ArrayRef, name: &str, what: &str) -> Result<&'a T> {
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| anyhow!("column '{name}' is not {what}"))
}

#[inline]
fn f32_or_nan(a: &Float32Array, has_nulls: bool, k: usize) -> f32 {
    if has_nulls && a.is_null(k) {
        f32::NAN
    } else {
        a.values()[k]
    }
}

#[inline]
fn f64_or_nan(a: &Float64Array, has_nulls: bool, k: usize) -> f64 {
    if has_nulls && a.is_null(k) {
        f64::NAN
    } else {
        a.values()[k]
    }
}

fn p01_p99_f64(mut v: Vec<f64>) -> Option<(f64, f64)> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable_by(f64::total_cmp);
    // The rank rule of `calibrate::percentile`, on one sort.
    let at = |p: f64| v[(p * (v.len() - 1) as f64).round() as usize];
    Some((at(0.01), at(0.99)))
}

/// Order-preserving bijection from IEEE-754 `f32` bit patterns to `u32` matching
/// `f32::total_cmp` (and `f64::total_cmp` after widening) for all finite values,
/// including signed zeros (`-0.0 < +0.0`) and subnormals.
#[inline]
fn f32_to_ord_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[inline]
fn ord_u32_to_f32(k: u32) -> f32 {
    let bits = if (k & 0x8000_0000) != 0 {
        k ^ 0x8000_0000
    } else {
        !k
    };
    f32::from_bits(bits)
}

/// Exact 1st and 99th percentiles of the finite `predicted_irt` values of `lib`,
/// streamed via two 16-bit radix-histogram passes (~1.5 MB peak regardless of `lib.nrows`):
/// bit-identical to collecting finite values as `f64`, sorting by `f64::total_cmp`, and
/// indexing `round(p * (m - 1))`.
fn p01_p99_f32_stream(lib: &TableFile) -> Result<Option<(f64, f64)>> {
    let mut hi_counts = vec![0u64; 1 << 16];
    let mut total = 0u64;
    for batch in lib.batches(Some(&["predicted_irt"]), WRITE_TABLE_CHUNK_ROWS)? {
        let batch = batch?;
        let a = downcast::<Float32Array>(batch.column(0), "predicted_irt", "f32")?;
        let has_nulls = a.null_count() > 0;
        for k in 0..a.len() {
            let v = f32_or_nan(a, has_nulls, k);
            if v.is_finite() {
                hi_counts[(f32_to_ord_u32(v) >> 16) as usize] += 1;
                total += 1;
            }
        }
    }
    if total == 0 {
        return Ok(None);
    }
    let rank = |p: f64| (p * (total - 1) as f64).round() as u64;
    let (r01, r99) = (rank(0.01), rank(0.99));

    let locate = |counts: &[u64], target: u64| -> (u32, u64) {
        let mut acc = 0u64;
        for (bucket, &c) in counts.iter().enumerate() {
            if target < acc + c {
                return (bucket as u32, target - acc);
            }
            acc += c;
        }
        unreachable!("rank {target} must be < total {total}")
    };
    let (hi01, rem01) = locate(&hi_counts, r01);
    let (hi99, rem99) = locate(&hi_counts, r99);
    drop(hi_counts);

    let mut lo01_counts = vec![0u64; 1 << 16];
    let mut lo99_counts = (hi99 != hi01).then(|| vec![0u64; 1 << 16]);
    for batch in lib.batches(Some(&["predicted_irt"]), WRITE_TABLE_CHUNK_ROWS)? {
        let batch = batch?;
        let a = downcast::<Float32Array>(batch.column(0), "predicted_irt", "f32")?;
        let has_nulls = a.null_count() > 0;
        for k in 0..a.len() {
            let v = f32_or_nan(a, has_nulls, k);
            if v.is_finite() {
                let ord = f32_to_ord_u32(v);
                let hi = ord >> 16;
                let lo = (ord & 0xFFFF) as usize;
                if hi == hi01 {
                    lo01_counts[lo] += 1;
                }
                if let Some(c99) = lo99_counts.as_mut() {
                    if hi == hi99 {
                        c99[lo] += 1;
                    }
                }
            }
        }
    }
    let (lo01, _) = locate(&lo01_counts, rem01);
    let (lo99, _) = match lo99_counts.as_deref() {
        Some(c99) => locate(c99, rem99),
        None => locate(&lo01_counts, rem99),
    };
    let x0 = ord_u32_to_f32((hi01 << 16) | lo01) as f64;
    let x1 = ord_u32_to_f32((hi99 << 16) | lo99) as f64;
    Ok(Some((x0, x1)))
}

fn seed_rt_p01_p99(seed_rt: &[f64]) -> Option<(f64, f64)> {
    let (y0, y1) = p01_p99_f64(seed_rt.iter().copied().filter(|v| v.is_finite()).collect())?;
    (y1.partial_cmp(&y0) == Some(std::cmp::Ordering::Greater)).then_some((y0, y1))
}

fn library_range_map_from_span(
    lib: &TableFile,
    (y0, y1): (f64, f64),
    fraction: f64,
) -> Result<Option<LibraryRangeMap>> {
    if y1.partial_cmp(&y0) != Some(std::cmp::Ordering::Greater) {
        return Ok(None);
    }
    let Some((x0, x1)) = p01_p99_f32_stream(lib)? else {
        return Ok(None);
    };
    if x1.partial_cmp(&x0) != Some(std::cmp::Ordering::Greater) {
        return Ok(None);
    }
    let slope = (y1 - y0) / (x1 - x0);
    Ok(Some(LibraryRangeMap {
        irt: (x0, x1),
        rt: (y0, y1),
        slope,
        intercept: y0 - slope * x0,
        half_width: fraction * (y1 - y0),
    }))
}

/// Streaming counterpart of [`library_range_map`] over an already-open library `TableFile`.
#[cfg(test)]
fn library_range_map_from_table(
    lib: &TableFile,
    seed_rt: &[f64],
    fraction: f64,
) -> Result<Option<LibraryRangeMap>> {
    let Some(span) = seed_rt_p01_p99(seed_rt) else {
        return Ok(None);
    };
    library_range_map_from_span(lib, span, fraction)
}

/// The library's iRT, its 1st to 99th percentile, mapped linearly onto the 1st to 99th
/// percentile of the seed's observed retention times, with a half-width of `fraction` of that
/// span. Non-finite values are ignored. `None` when either side has no spread. The slope is
/// positive whenever it is `Some`, so the map keeps the predicted elution order.
#[cfg(test)]
fn library_range_map(lib_irt: &[f32], seed_rt: &[f64], fraction: f64) -> Option<LibraryRangeMap> {
    let (x0, x1) = p01_p99_f64(
        lib_irt
            .iter()
            .map(|&v| v as f64)
            .filter(|v| v.is_finite())
            .collect(),
    )?;
    let (y0, y1) = p01_p99_f64(seed_rt.iter().copied().filter(|v| v.is_finite()).collect())?;
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let slope = (y1 - y0) / (x1 - x0);
    Some(LibraryRangeMap {
        irt: (x0, x1),
        rt: (y0, y1),
        slope,
        intercept: y0 - slope * x0,
        half_width: fraction * (y1 - y0),
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowPlan {
    /// No trustworthy iRT -> run-RT mapping exists. Extract over the complete
    /// isolation-window RT range and mark calibrated RT as unavailable.
    Unbounded,
    /// A linear mapping is available, but too few anchors exist to estimate its
    /// residual distribution. Retain the configured broad fixed half-window.
    Fixed(f64),
    /// Enough anchors exist to derive the residual-percentile half-window.
    Calibrated,
}

/// Whether a fit on `n_train` anchors leaves the RT windows unbounded: zero or one point
/// cannot define an iRT -> RT mapping across the gradient. The one rule [`window_plan`] and
/// the grouped run's refusal of unbounded windows (`groups.allow_unbounded_rt`,
/// `run_groups`) both read, so the two cannot disagree.
pub(crate) fn windows_unbounded(n_train: usize) -> bool {
    n_train < 2
}

fn window_plan(n_train: usize, min_anchors: usize, fallback_width: f64) -> WindowPlan {
    if windows_unbounded(n_train) {
        WindowPlan::Unbounded
    } else if n_train < min_anchors {
        WindowPlan::Fixed(fallback_width)
    } else {
        WindowPlan::Calibrated
    }
}

/// Convert the best-per-base-peptide map into a fixed anchor order before any
/// floating-point fit or reduction. HashMap iteration order is randomized.
fn sorted_anchor_vectors(
    best_per_pep: HashMap<u32, (f64, f64, f64)>,
) -> (Vec<u32>, Vec<f64>, Vec<f64>) {
    let mut anchors: Vec<(u32, (f64, f64, f64))> = best_per_pep.into_iter().collect();
    anchors.sort_by_key(|(base_peptide_id, _)| *base_peptide_id);
    let ids = anchors.iter().map(|(id, _)| *id).collect();
    let train_irt = anchors.iter().map(|(_, values)| values.1).collect();
    let train_rt = anchors.iter().map(|(_, values)| values.2).collect();
    (ids, train_irt, train_rt)
}

/// Deterministic anchor-peptide holdout for window sizing. The rule
/// (`base_peptide_id % 1000 < round(frac*1000)`) is duplicated verbatim in
/// `deeplc_finetune.py` so the fine-tune reference excludes exactly these
/// peptides; keying on the base peptide keeps every charge/modform of one
/// peptide on the same side of the split (a row-wise split leaks).
fn is_holdout(base_peptide_id: u32, frac: f64) -> bool {
    base_peptide_id % 1000 < (frac * 1000.0).round() as u32
}

/// Minimum held-out anchors for a trustworthy p95; below this, sizing falls
/// back to in-sample with a warning rather than trusting a noisy tail estimate.
const MIN_HOLDOUT_ANCHORS: usize = 20;

/// Fraction of the ion-mobility anchors' base peptides held out to size `w_im`
/// ([`is_holdout`]). The IM window is always sized on held-out anchors: in-sample residuals
/// are optimistic and can rank two models backwards (docs/08_rt_im_train.md section 4). It
/// is a constant rather than `window_holdout_frac`, which also drives the DeepLC fine-tune
/// and multi-head exclusion and is exclusive with `adaptive_rt_window`.
const IM_HOLDOUT_FRAC: f64 = 0.3;

/// Result of held-out window sizing, kept for `cal.json` so a run records both
/// which sizing produced `w_rt` and the held-out residual scale it came from.
struct HoldoutSizing {
    width: f64,
    n_sizing_train: usize,
    n_holdout: usize,
    /// Held-out residual at the configured `p_rt` percentile, pre-multiplier.
    resid_p_rt_s: f64,
    resid_abs_median_s: f64,
}

/// The `candidate_id -> library row` join the anchors read their library values through:
/// the predicted iRT, and on a run with ion mobility the predicted 1/K0 from the same row.
///
/// It used to be a `HashMap<u32, f64>` of the iRT over every library row, built
/// unconditionally: about 4.5 GB of transient on an unbanded 203M-row library, built even
/// when `anchor_irt_from_seed` meant it was never read. A library as the engine writes and
/// loads it carries `candidate_id` as the row-aligned range `0..n` (`index.rs` refuses
/// anything else), so the join is the id itself. The hash table remains for any other id
/// layout, and it keeps exactly the old meaning there: the LAST row with a given id wins,
/// as repeated `insert`s did.
#[cfg(test)]
enum CidJoin {
    /// `anchor_irt_from_seed`: the seed table carries the iRT, nothing is joined.
    Unused,
    /// `candidate_id[i] == i` for every one of these many rows: the id is the row.
    Dense(usize),
    /// Any other layout: the historical hash join, to the row.
    Map(HashMap<u32, usize>),
}

#[cfg(test)]
impl CidJoin {
    fn new(cid: &[u32]) -> CidJoin {
        if cid.iter().enumerate().all(|(i, &c)| c as usize == i) {
            return CidJoin::Dense(cid.len());
        }
        let mut m: HashMap<u32, usize> = HashMap::with_capacity(cid.len());
        for (row, &c) in cid.iter().enumerate() {
            m.insert(c, row);
        }
        CidJoin::Map(m)
    }

    /// The library row of candidate `c`; `None` when the library has no such candidate.
    #[inline]
    fn row(&self, c: u32) -> Option<usize> {
        match self {
            CidJoin::Unused => None,
            CidJoin::Dense(n) => ((c as usize) < *n).then_some(c as usize),
            CidJoin::Map(m) => m.get(&c).copied(),
        }
    }

    /// The library iRT of candidate `c`, widened exactly as the hash join stored it.
    #[inline]
    fn irt(&self, c: u32, irt: &[f32]) -> Option<f64> {
        self.row(c).map(|r| irt[r] as f64)
    }
}

/// Anchor-only `(predicted_irt, predicted_im)` lookup fetched from `library_precursors` in
/// one streaming pass over 65,536-row projected batches.
///
/// Only the unique local `candidate_id`s referenced by the seed / IM anchor tables are
/// retained (~10k-300k entries, a few MB) instead of whole-library arrays (`cid`, `irt`,
/// `predicted_im`). Preserves exact last-row-wins semantics for non-standard/duplicate ids
/// and exact contiguous-span validation when `precursor_span` is `Some`.
struct LibAnchorTable {
    /// Sorted, deduplicated local `candidate_id`s requested.
    cids: Vec<u32>,
    /// `Some((predicted_irt, predicted_im))` from the LAST matching library row;
    /// `predicted_im` is `f64::NAN` when not requested or null in the library.
    vals: Vec<Option<(f32, f64)>>,
}

impl LibAnchorTable {
    fn empty() -> Self {
        Self {
            cids: Vec::new(),
            vals: Vec::new(),
        }
    }

    fn fetch(
        lib: &TableFile,
        span: Option<(usize, usize)>,
        mut cids: Vec<u32>,
        need_im: bool,
    ) -> Result<Self> {
        cids.sort_unstable();
        cids.dedup();
        let mut vals = vec![None; cids.len()];
        if cids.is_empty() || lib.nrows == 0 {
            return Ok(Self { cids, vals });
        }
        let first32 = span
            .map(|(first, _)| {
                u32::try_from(first).map_err(|_| anyhow!("row span start {first} does not fit u32"))
            })
            .transpose()?;
        let span_first = span.map_or(0usize, |(f, _)| f);
        let min_cid = cids[0];
        let max_cid = *cids.last().unwrap();
        // Lazily populated only if a whole-file batch is non-contiguous (non-standard lib).
        let mut cid_index: Option<HashMap<u32, usize>> = None;

        let cols: &[&str] = if need_im {
            &["candidate_id", "predicted_irt", "predicted_im"]
        } else {
            &["candidate_id", "predicted_irt"]
        };
        let reader = lib.batches(Some(cols), WRITE_TABLE_CHUNK_ROWS)?;
        let schema = reader.schema();
        let i_cid = schema.index_of("candidate_id")?;
        let i_irt = schema.index_of("predicted_irt")?;
        let i_im = need_im
            .then(|| schema.index_of("predicted_im"))
            .transpose()?;

        let mut row_offset = 0usize;
        for batch in reader {
            let batch = batch?;
            let len = batch.num_rows();
            if len == 0 {
                continue;
            }
            let a_cid = downcast::<UInt32Array>(batch.column(i_cid), "candidate_id", "u32")?;
            require_no_nulls(a_cid, "candidate_id", lib.path(), span_first + row_offset)?;
            let a_irt = downcast::<Float32Array>(batch.column(i_irt), "predicted_irt", "f32")?;
            let a_im = i_im
                .map(|idx| downcast::<Float64Array>(batch.column(idx), "predicted_im", "f64"))
                .transpose()?;

            let cid_vals = a_cid.values();
            let irt_nulls = a_irt.null_count() > 0;
            let im_nulls = a_im.is_some_and(|a| a.null_count() > 0);
            let read_row = |k: usize| -> (f32, f64) {
                let irt = f32_or_nan(a_irt, irt_nulls, k);
                let im = match a_im {
                    Some(a) => f64_or_nan(a, im_nulls, k),
                    None => f64::NAN,
                };
                (irt, im)
            };

            if let Some(f32_start) = first32 {
                let row_off32 = u32::try_from(row_offset).map_err(|_| {
                    anyhow!(
                        "{}: row {} overflows u32 candidate_id",
                        lib.path(),
                        span_first + row_offset
                    )
                })?;
                let expected_base = f32_start.checked_add(row_off32).ok_or_else(|| {
                    anyhow!(
                        "{}: row {} overflows u32 candidate_id",
                        lib.path(),
                        span_first + row_offset
                    )
                })?;
                let last_delta = u32::try_from(len - 1).ok();
                if last_delta
                    .and_then(|d| expected_base.checked_add(d))
                    .is_none()
                {
                    anyhow::bail!(
                        "{}: row {} overflows u32 candidate_id",
                        lib.path(),
                        span_first + row_offset + len - 1
                    );
                }
                for (k, &raw) in cid_vals.iter().enumerate() {
                    let expected = expected_base + k as u32;
                    if raw != expected {
                        anyhow::bail!(
                            "{}: row {} has candidate_id {raw}, expected {}; the library must \
                             carry candidate_id as the contiguous row-aligned range",
                            lib.path(),
                            span_first + row_offset + k,
                            expected
                        );
                    }
                }
                let local_lo = row_off32;
                let local_hi = local_lo + (len - 1) as u32;
                if local_hi >= min_cid && local_lo <= max_cid {
                    let mut idx = cids.partition_point(|&w| w < local_lo);
                    while idx < cids.len() && cids[idx] <= local_hi {
                        let k = (cids[idx] - local_lo) as usize;
                        vals[idx] = Some(read_row(k));
                        idx += 1;
                    }
                }
            } else {
                // Whole-file fast path: contiguous `base ..= base + len - 1` (standard MuMDIA
                // library) avoids per-row hashing and only probes wanted ids in this batch.
                let base = cid_vals[0];
                let contiguous = u32::try_from(len - 1)
                    .ok()
                    .and_then(|d| base.checked_add(d))
                    .is_some()
                    && cid_vals
                        .iter()
                        .enumerate()
                        .all(|(k, &c)| c == base + k as u32);
                if contiguous {
                    let hi = base + (len - 1) as u32;
                    if hi >= min_cid && base <= max_cid {
                        let mut idx = cids.partition_point(|&w| w < base);
                        while idx < cids.len() && cids[idx] <= hi {
                            let k = (cids[idx] - base) as usize;
                            vals[idx] = Some(read_row(k));
                            idx += 1;
                        }
                    }
                } else {
                    let map = cid_index.get_or_insert_with(|| {
                        cids.iter().enumerate().map(|(idx, &c)| (c, idx)).collect()
                    });
                    for (k, &c) in cid_vals.iter().enumerate() {
                        if (min_cid..=max_cid).contains(&c) {
                            if let Some(&idx) = map.get(&c) {
                                vals[idx] = Some(read_row(k));
                            }
                        }
                    }
                }
            }
            row_offset += len;
        }
        Ok(Self { cids, vals })
    }

    #[inline]
    fn get(&self, cid: u32) -> Option<(f32, f64)> {
        let idx = self.cids.binary_search(&cid).ok()?;
        self.vals[idx]
    }

    #[inline]
    fn irt(&self, cid: u32) -> Option<f64> {
        self.get(cid).map(|(irt, _)| irt as f64)
    }

    #[inline]
    fn im(&self, cid: u32) -> Option<f64> {
        self.get(cid).map(|(_, im)| im)
    }
}

/// Materialize one candidate's RT metadata. `None` means calibration is
/// unavailable: NaN is an explicit internal sentinel for `rt_pred_cal`, while
/// infinite bounds make extraction recall-safe.
fn candidate_window(calibrated_rt: Option<f64>, width: Option<f64>) -> (f64, f64, f64) {
    match (calibrated_rt, width) {
        (Some(cal), Some(w)) => (cal, cal - w, cal + w),
        _ => (f64::NAN, f64::NEG_INFINITY, f64::INFINITY),
    }
}

/// Composition features of a peptidoform and charge for the RT correction: intercept,
/// charge 3, charge >= 4, length, internal K/R, His, Met-ox. Modifications are written in
/// square brackets (MuMDIA) or round brackets (UniMod); only residues count toward length.
///
/// The `DECOY_` marker of an imported library's decoys is skipped: its five letters are not
/// residues, and counted they made every such decoy five residues longer than its target.
/// Met-ox is a bracket whose whole text is `Oxidation` or `UniMod:35`, so `UniMod:351` and
/// `UniMod:354` are not it. One pass over the bytes, no allocation: this runs once per
/// library candidate.
/// Single pass computing both [`composition_features`] and [`c_terminal_basic`]:
/// `DECOY_PREFIX` (`"DECOY_"`) contains no brackets and ends in `'Y'` (not `'K'`/`'R'`),
/// so `last_kr` on the stripped slice is mathematically identical to [`c_terminal_basic`]
/// for every UTF-8 string.
#[inline]
fn composition_features_and_basic(peptidoform: &str, charge: i32) -> ([f64; 7], bool) {
    let b = mumdia_core::constants::strip_decoy_prefix(peptidoform).as_bytes();
    let (mut n, mut kr, mut his, mut mox) = (0usize, 0usize, 0usize, 0usize);
    // Whether the last residue seen is K or R: the C-terminal one is not internal.
    let mut last_kr = false;
    let mut depth = 0i32;
    let mut open = 0usize;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'[' | b'(' => {
                if depth == 0 {
                    open = i + 1;
                }
                depth += 1;
            }
            b']' | b')' => {
                depth -= 1;
                if depth == 0 {
                    let text = &b[open..i];
                    mox += usize::from(text == b"Oxidation" || text == b"UniMod:35");
                }
            }
            _ if depth == 0 && c.is_ascii_uppercase() => {
                n += 1;
                last_kr = c == b'K' || c == b'R';
                kr += usize::from(last_kr);
                his += usize::from(c == b'H');
            }
            _ => {}
        }
    }
    (
        [
            1.0,
            f64::from(u8::from(charge == 3)),
            f64::from(u8::from(charge >= 4)),
            n as f64,
            (kr - usize::from(last_kr)) as f64,
            his as f64,
            mox as f64,
        ],
        last_kr,
    )
}

pub(crate) fn composition_features(peptidoform: &str, charge: i32) -> [f64; 7] {
    composition_features_and_basic(peptidoform, charge).0
}

/// Is the C-terminal residue of a peptidoform K or R: its last residue letter outside a
/// modification bracket, residues read as [`composition_features`] reads them. The class of
/// `rt_im_train.im_class_offset`.
pub(crate) fn c_terminal_basic(peptidoform: &str) -> bool {
    let (mut depth, mut last) = (0i32, 0u8);
    for &b in peptidoform.as_bytes() {
        match b {
            b'[' | b'(' => depth += 1,
            b']' | b')' => depth -= 1,
            _ if depth == 0 && b.is_ascii_uppercase() => last = b,
            _ => {}
        }
    }
    last == b'K' || last == b'R'
}

/// Fewest anchors that must carry a composition term (nonzero feature) for it to be fitted.
const MIN_ANCHORS_PER_TERM: usize = 20;

/// Zero every non-intercept column that fewer than `min` rows carry, so its coefficient
/// stays at 0 under the ridge in [`huber_fit`].
fn drop_sparse_columns(mut x: Vec<[f64; 7]>, min: usize) -> Vec<[f64; 7]> {
    for c in 1..7 {
        let n = x.iter().filter(|r| r[c] != 0.0).count();
        if n < min {
            for r in x.iter_mut() {
                r[c] = 0.0;
            }
        }
    }
    x
}

/// Huber regression (k = 1.345 on a MAD scale, iteratively reweighted least squares) of
/// `y` on the rows of `x`. `None` when the normal equations are singular.
fn huber_fit(x: &[[f64; 7]], y: &[f64]) -> Option<Vec<f64>> {
    const P: usize = 7;
    let n = y.len();
    if n < 3 * P {
        return None;
    }
    let mut w = vec![1.0f64; n];
    let mut beta = vec![0.0f64; P];
    for _ in 0..30 {
        // weighted normal equations with a tiny ridge for unused columns (e.g. no charge 4)
        let mut a = [[0.0f64; P]; P];
        let mut b = [0.0f64; P];
        for i in 0..n {
            for r in 0..P {
                b[r] += w[i] * x[i][r] * y[i];
                for c in 0..P {
                    a[r][c] += w[i] * x[i][r] * x[i][c];
                }
            }
        }
        for (r, row) in a.iter_mut().enumerate() {
            row[r] += 1e-6;
        }
        let sol = solve(a, b)?;
        let resid: Vec<f64> = (0..n)
            .map(|i| y[i] - (0..P).map(|c| x[i][c] * sol[c]).sum::<f64>())
            .collect();
        let abs: Vec<f64> = resid.iter().map(|r| r.abs()).collect();
        let s = MAD_TO_SIGMA * percentile(&abs, 0.5);
        let done = sol.iter().zip(&beta).all(|(a, b)| (a - b).abs() < 1e-6);
        beta = sol;
        if !(s.is_finite() && s > 0.0) || done {
            break;
        }
        for (wi, r) in w.iter_mut().zip(&resid) {
            let k = 1.345 * s;
            *wi = if r.abs() <= k { 1.0 } else { k / r.abs() };
        }
    }
    Some(beta)
}

/// Gaussian elimination with partial pivoting.
fn solve(mut a: [[f64; 7]; 7], mut b: [f64; 7]) -> Option<Vec<f64>> {
    const P: usize = 7;
    for col in 0..P {
        let piv = (col..P).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..P {
            let f = a[r][col] / a[col][col];
            let pivot_row = a[col];
            for (c, v) in a[r].iter_mut().enumerate().skip(col) {
                *v -= f * pivot_row[c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0f64; P];
    for r in (0..P).rev() {
        let s: f64 = (r + 1..P).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Early (`left`) and late (`right`) half-widths of the widen-only local RT window on an
/// ascending grid of calibrated RT; linear in between, the end values beyond the grid.
#[derive(Clone, Debug)]
struct LocalWindow {
    grid: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
}

impl LocalWindow {
    fn at(&self, cal: f64) -> (f64, f64) {
        let g = &self.grid;
        let last = g.len() - 1;
        if cal <= g[0] {
            return (self.left[0], self.right[0]);
        }
        if cal >= g[last] {
            return (self.left[last], self.right[last]);
        }
        let j = g.partition_point(|&x| x < cal);
        let t = (cal - g[j - 1]) / (g[j] - g[j - 1]).max(1e-12);
        (
            self.left[j - 1] + t * (self.left[j] - self.left[j - 1]),
            self.right[j - 1] + t * (self.right[j] - self.right[j - 1]),
        )
    }

    /// Fit from the anchors' calibrated RT and signed residuals (observed - calibrated):
    /// on a grid over the anchors' calibrated range, the `k` anchors nearest each point give
    /// the `(1 - p_rt) / 2` and `(1 + p_rt) / 2` residual quantiles, times `mult`, floored at
    /// the global `w_rt` and capped at `cap`.
    fn fit(
        cal: &[f64],
        resid: &[f64],
        k: usize,
        p_rt: f64,
        mult: f64,
        w_rt: f64,
        cap: f64,
    ) -> Option<Self> {
        const GRID: usize = 200;
        let n = cal.len();
        if n < 2 {
            return None;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| cal[a].total_cmp(&cal[b]).then(a.cmp(&b)));
        let c: Vec<f64> = order.iter().map(|&i| cal[i]).collect();
        let r: Vec<f64> = order.iter().map(|&i| resid[i]).collect();
        let (lo, hi) = (c[0], c[n - 1]);
        if hi <= lo {
            return None;
        }
        let k = k.clamp(2, n);
        let (q_lo, q_hi) = ((1.0 - p_rt) / 2.0, (1.0 + p_rt) / 2.0);
        let cap = cap.max(w_rt);
        let mut grid = Vec::with_capacity(GRID);
        let mut left = Vec::with_capacity(GRID);
        let mut right = Vec::with_capacity(GRID);
        for gi in 0..GRID {
            let x = lo + (hi - lo) * gi as f64 / (GRID - 1) as f64;
            // The k anchors nearest x: grow [a, b) outward from the insertion point.
            let mut a = c.partition_point(|&v| v < x);
            let mut b = a;
            while b - a < k {
                let take_left = if a == 0 {
                    false
                } else if b == n {
                    true
                } else {
                    (x - c[a - 1]) <= (c[b] - x)
                };
                if take_left {
                    a -= 1;
                } else {
                    b += 1;
                }
            }
            let near = &r[a..b];
            grid.push(x);
            left.push((-percentile(near, q_lo) * mult).max(w_rt).min(cap));
            right.push((percentile(near, q_hi) * mult).max(w_rt).min(cap));
        }
        Some(LocalWindow { grid, left, right })
    }
}

/// A fitted retention-time calibration: everything the anchors determine, which
/// [`apply_in_memory`] then maps over a library table.
///
/// Under `groups.calibration = global` every band of a grouped run fits the same pooled
/// anchors with their iRT read from the seed (`anchor_irt_from_seed`), so the fit depends on
/// the seed and the configuration only, never on the band's library. `run_groups` therefore
/// fits once per run ([`fit_from_seed`]) and applies the one fit to every band, which is
/// what each band computed for itself before: one seed decode and one fit per band
/// (docs/33 section 4).
pub struct RtFit {
    n_train: usize,
    calibration_available: bool,
    slope: f64,
    intercept: f64,
    use_loess: bool,
    loess: Option<Loess>,
    w_rt: Option<f64>,
    status: String,
    holdout_frac: f64,
    holdout_sizing: Option<HoldoutSizing>,
    adaptive: Option<(f64, f64, Vec<f64>)>,
    /// Widen-only local window (`local_window_anchors`): the early and late half-widths on a
    /// grid of calibrated RT.
    local: Option<LocalWindow>,
    /// Composition correction coefficients (`composition_correction`), over
    /// [`composition_features`].
    composition: Option<Vec<f64>>,
    /// Signed median, absolute median and MAD of the in-sample residuals (seconds).
    residuals: (f64, f64, f64),
    /// The ion-mobility calibration, `None` without one.
    im: Option<ImCal>,
    /// The seed carries `observed_im` (a run whose spectra have 1/K0), so `cal.json` records
    /// the IM calibration, or that there is none. A 3D run records none of it, and its
    /// `cal.json` is what it was before IM calibration existed.
    im_reported: bool,
    /// Anchors `anchor_x_filter` removed before the fit; recorded in `cal.json` only when
    /// above 0, so a run without removals writes the `cal.json` it always wrote.
    n_rt_outliers_removed: usize,
    /// The library-range map that stands in for a calibration under `fallback_windows =
    /// library` (its slope and intercept are the fit's); `None` everywhere else.
    rt_fallback: Option<LibraryRangeMap>,
    /// Seed observed-RT `(p01, p99)` deferred from [`fit_from_seed`] (which has no library)
    /// so [`apply_in_memory`] resolves the exact same `LibraryRangeMap` against each
    /// target library table as [`run`] does.
    pending_fallback_rt: Option<(f64, f64)>,
    /// Empirical first-pass-anchored RT curve (`consensus_irt -> run_rt`) for the second pass;
    /// `None` for standard seed-based `rt-im-train`.
    empirical_curve: Option<crate::stages::second_pass::Curve>,
    /// Diagnostics of `empirical_curve`, written to `cal.json` when present.
    empirical_rt_info: Option<crate::stages::second_pass::EmpiricalRunRtSummary>,
}

/// The fitted windows, handed from `rt-im-train` to `extract` in memory by the
/// orchestrators (`run`, `run-experiment`, the grouped band loop) instead of through a
/// re-read of `run_windows.parquet`.
///
/// It is exactly what `extract` would build from the file it was just written to: three
/// arrays indexed by candidate id over the library's `n` rows, `(NaN, -inf, +inf)` for a
/// candidate with no row, and for every row `i` with `candidate_id[i] < n`, in row order,
/// that row's `(rt_pred_cal, rt_lo, rt_hi)`. The file is still written and is still the
/// contract of the standalone stages.
///
/// The arrays carry the identity of what they were fitted for: the precursor table
/// `rt-im-train` read and the `run_windows` path it wrote. `extract` takes them only when
/// both are the paths it was itself given and its library has the same `n` candidates
/// ([`RtWindows::mismatch`]), and reads the file otherwise. A count alone would accept
/// windows fitted on a different library of the same size (a re-predicted or fine-tuned
/// precursor table, another band), which the file-based contract cannot do, because
/// `extract` reads the `run_windows` path it is given.
///
/// On a run with an ion-mobility calibration the same holds for the 1/K0 window and the
/// calibrated 1/K0 of every candidate (`im_lo`, `im_hi`, `im_pred_cal`): `-inf`/`+inf` and
/// `None` for a candidate without one. They are `None` as a whole when no row carries a
/// 1/K0 window, which is every 3D run, so a 3D extract holds nothing for them.
/// Hot-path 4D window bounds packed into 24 bytes (align 8, zero padding) so `admits`,
/// `admits_padded`, and `classify` fetch `(rt_lo, rt_hi, im_lo, im_hi)` in one contiguous
/// cache-line access.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct Bounds4D {
    pub(crate) rt_lo: f64,
    pub(crate) rt_hi: f64,
    pub(crate) im_lo: f32,
    pub(crate) im_hi: f32,
}

#[derive(Clone, Debug)]
pub(crate) enum WindowBounds {
    /// 3D run (no 1/K0 windows): 16 B/cand (`[rt_lo, rt_hi]`), 4 cands per 64 B cache line.
    D3(Vec<[f64; 2]>),
    /// 4D run (with 1/K0 windows): 24 B/cand (`Bounds4D`).
    D4(Vec<Bounds4D>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowHit {
    Reject,
    Inside,
    Pad,
}

#[derive(Debug)]
pub struct RtWindows {
    /// Cold calibrated RT (`f64::NAN` sentinel when unavailable): 8 B/cand.
    pub(crate) rt_cal: Vec<f64>,
    /// Hot-path AoS window bounds: 16 B/cand (3D) or 24 B/cand (4D).
    pub(crate) bounds: WindowBounds,
    /// Cold calibrated 1/K0 (`f64::NAN` sentinel for `None`): 8 B/cand on 4D (was 16 B/cand
    /// `Vec<Option<f64>>`), `None` on 3D (and optionally `None` in 4D test fixtures).
    pub(crate) im_cal: Option<Vec<f64>>,
    /// `(library_precursors, run_windows)` of the `rt-im-train` call that fitted these
    /// windows; `None` for windows read back from a file, which are never handed over.
    pub(crate) fitted_for: Option<(String, String)>,
    /// The RT windows are the library-range fallback of a run without anchors
    /// (`fallback_windows = library`), not a calibration; `extract` then halves its default
    /// windows in flight. `false` for windows read back from a file.
    pub(crate) library_fallback: bool,
}

impl RtWindows {
    /// Candidates covered (the library's row count).
    pub fn len(&self) -> usize {
        self.rt_cal.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rt_cal.is_empty()
    }

    pub(crate) fn from_parts(
        rt_cal: Vec<f64>,
        bounds: WindowBounds,
        im_cal: Option<Vec<f64>>,
    ) -> Self {
        let n = rt_cal.len();
        match &bounds {
            WindowBounds::D3(v) => {
                assert_eq!(v.len(), n, "WindowBounds::D3 length must match rt_cal");
                assert!(im_cal.is_none(), "3D RtWindows must not carry im_cal");
            }
            WindowBounds::D4(v) => {
                assert_eq!(v.len(), n, "WindowBounds::D4 length must match rt_cal");
                if let Some(cal) = &im_cal {
                    assert_eq!(cal.len(), n, "im_cal length must match rt_cal");
                }
            }
        }
        Self {
            rt_cal,
            bounds,
            im_cal,
            fitted_for: None,
            library_fallback: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_d3(rt_cal: Vec<f64>, rt_bounds: Vec<[f64; 2]>) -> Self {
        Self::from_parts(rt_cal, WindowBounds::D3(rt_bounds), None)
    }

    #[cfg(test)]
    pub(crate) fn from_d4(
        rt_cal: Vec<f64>,
        bounds: Vec<Bounds4D>,
        im_cal: Option<Vec<f64>>,
    ) -> Self {
        Self::from_parts(rt_cal, WindowBounds::D4(bounds), im_cal)
    }

    #[cfg(test)]
    pub(crate) fn from_vecs(
        rt_cal: Vec<f64>,
        rt_lo: Vec<f64>,
        rt_hi: Vec<f64>,
        im_lo: Option<Vec<f32>>,
        im_hi: Option<Vec<f32>>,
        im_cal: Option<Vec<Option<f64>>>,
    ) -> Self {
        let n = rt_cal.len();
        assert_eq!(rt_lo.len(), n, "rt_lo length must match rt_cal");
        assert_eq!(rt_hi.len(), n, "rt_hi length must match rt_cal");
        match (im_lo, im_hi) {
            (None, None) => {
                assert!(im_cal.is_none(), "im_cal without im_lo/im_hi");
                let bounds = rt_lo.into_iter().zip(rt_hi).map(|(l, h)| [l, h]).collect();
                Self::from_d3(rt_cal, bounds)
            }
            (Some(il), Some(ih)) => {
                assert_eq!(il.len(), n, "im_lo length must match rt_cal");
                assert_eq!(ih.len(), n, "im_hi length must match rt_cal");
                let bounds = rt_lo
                    .into_iter()
                    .zip(rt_hi)
                    .zip(il.into_iter().zip(ih))
                    .map(|((rt_lo, rt_hi), (im_lo, im_hi))| Bounds4D {
                        rt_lo,
                        rt_hi,
                        im_lo,
                        im_hi,
                    })
                    .collect();
                let cal = im_cal.map(|v| {
                    assert_eq!(v.len(), n, "im_cal length must match rt_cal");
                    let mut out = Vec::with_capacity(n);
                    out.extend(v.into_iter().map(|o| o.unwrap_or(f64::NAN)));
                    out
                });
                Self::from_d4(rt_cal, bounds, cal)
            }
            _ => panic!("im_lo and im_hi must both be Some or both be None"),
        }
    }

    #[inline]
    pub(crate) fn bounds(&self) -> &WindowBounds {
        &self.bounds
    }

    /// Whether any candidate has a 1/K0 window, which `extract.im_gate = auto` needs.
    #[inline]
    pub(crate) fn has_im(&self) -> bool {
        matches!(self.bounds, WindowBounds::D4(_))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn rt_cal_at(&self, c: usize) -> f64 {
        self.rt_cal[c]
    }

    #[inline]
    pub(crate) fn rt_bounds(&self, c: usize) -> (f64, f64) {
        match &self.bounds {
            WindowBounds::D3(v) => {
                let [lo, hi] = v[c];
                (lo, hi)
            }
            WindowBounds::D4(v) => {
                let b = v[c];
                (b.rt_lo, b.rt_hi)
            }
        }
    }

    #[inline]
    pub(crate) fn im_bounds(&self, c: usize) -> Option<(f32, f32)> {
        match &self.bounds {
            WindowBounds::D3(_) => None,
            WindowBounds::D4(v) => {
                let b = v[c];
                Some((b.im_lo, b.im_hi))
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn bounds_at(&self, c: usize) -> (f64, f64, Option<(f32, f32)>) {
        match &self.bounds {
            WindowBounds::D3(v) => {
                let [lo, hi] = v[c];
                (lo, hi, None)
            }
            WindowBounds::D4(v) => {
                let b = v[c];
                (b.rt_lo, b.rt_hi, Some((b.im_lo, b.im_hi)))
            }
        }
    }

    #[inline]
    pub(crate) fn im_cal(&self, c: usize) -> Option<f64> {
        self.im_cal
            .as_deref()
            .and_then(|v| v.get(c).copied())
            .filter(|v| !v.is_nan())
    }

    /// Whether candidate `c` may take a peak at retention time `rt` and, when `im` is
    /// given, at 1/K0 `im`. The one window test of extract: every probe, the two-pass
    /// arbitration, the demix and the promoted alternatives go through it. `im` is `None`
    /// when the 1/K0 gate is off (`extract.im_gate`) or the scan carries no 1/K0, and the
    /// test is then the retention-time test alone, `!(rt < rt_lo || rt > rt_hi)`, as it
    /// always was. A candidate without a 1/K0 window holds `-inf`/`+inf` and is never
    /// gated, as an unbounded RT window is not.
    #[inline]
    pub(crate) fn admits(&self, c: usize, rt: f64, im: Option<f32>) -> bool {
        match &self.bounds {
            WindowBounds::D3(v) => {
                let [lo, hi] = v[c];
                !(rt < lo || rt > hi)
            }
            WindowBounds::D4(v) => {
                let b = v[c];
                if rt < b.rt_lo || rt > b.rt_hi {
                    return false;
                }
                match im {
                    Some(x) => !(x < b.im_lo || x > b.im_hi),
                    None => true,
                }
            }
        }
    }

    /// [`RtWindows::admits`] with the RT window widened by `pad` seconds on each side; the
    /// 1/K0 test is unchanged. Extract's trace pad (`extract::TracePad`) reads it.
    #[cfg(test)]
    #[inline]
    pub(crate) fn admits_padded(&self, c: usize, rt: f64, im: Option<f32>, pad: f64) -> bool {
        match &self.bounds {
            WindowBounds::D3(v) => {
                let [lo, hi] = v[c];
                !(rt < lo - pad || rt > hi + pad)
            }
            WindowBounds::D4(v) => {
                let b = v[c];
                if rt < b.rt_lo - pad || rt > b.rt_hi + pad {
                    return false;
                }
                match im {
                    Some(x) => !(x < b.im_lo || x > b.im_hi),
                    None => true,
                }
            }
        }
    }

    #[inline]
    pub(crate) fn classify(&self, c: usize, rt: f64, im: Option<f32>, pad: f64) -> WindowHit {
        match &self.bounds {
            WindowBounds::D3(v) => {
                let [rt_lo, rt_hi] = v[c];
                if !(rt < rt_lo || rt > rt_hi) {
                    WindowHit::Inside
                } else if pad > 0.0 && !(rt < rt_lo - pad || rt > rt_hi + pad) {
                    WindowHit::Pad
                } else {
                    WindowHit::Reject
                }
            }
            WindowBounds::D4(v) => {
                let b = v[c];
                if let Some(x) = im {
                    if x < b.im_lo || x > b.im_hi {
                        return WindowHit::Reject;
                    }
                }
                if !(rt < b.rt_lo || rt > b.rt_hi) {
                    WindowHit::Inside
                } else if pad > 0.0 && !(rt < b.rt_lo - pad || rt > b.rt_hi + pad) {
                    WindowHit::Pad
                } else {
                    WindowHit::Reject
                }
            }
        }
    }

    #[allow(dead_code)] // Used by PR 5
    pub(crate) fn all_rt_lo_neg_inf(&self) -> bool {
        match &self.bounds {
            WindowBounds::D3(v) => v.iter().all(|b| b[0] == f64::NEG_INFINITY),
            WindowBounds::D4(v) => v.iter().all(|b| b.rt_lo == f64::NEG_INFINITY),
        }
    }

    pub(crate) fn count_im_gated(&self) -> usize {
        match &self.bounds {
            WindowBounds::D3(_) => 0,
            WindowBounds::D4(v) => v.iter().filter(|b| b.im_lo.is_finite()).count(),
        }
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        let rt_cal = self.rt_cal.capacity() * std::mem::size_of::<f64>();
        let bounds = match &self.bounds {
            WindowBounds::D3(v) => v.capacity() * std::mem::size_of::<[f64; 2]>(),
            WindowBounds::D4(v) => v.capacity() * std::mem::size_of::<Bounds4D>(),
        };
        let im_cal = self
            .im_cal
            .as_ref()
            .map_or(0, |v| v.capacity() * std::mem::size_of::<f64>());
        rt_cal + bounds + im_cal
    }

    /// Why these windows are NOT the ones `extract` would read from `run_windows` for the
    /// `ncand`-candidate library at `library_precursors`, or `None` when they are: the same
    /// precursor table and the same `run_windows` path as the fit, and the same candidate
    /// count. The paths are compared as given, so an equivalent path spelled differently
    /// reads the file, which is the safe direction.
    pub fn mismatch(
        &self,
        library_precursors: &str,
        run_windows: &str,
        ncand: usize,
    ) -> Option<String> {
        let Some((lib, rw)) = &self.fitted_for else {
            return Some("they were not fitted by rt-im-train in this process".to_string());
        };
        if lib != library_precursors {
            return Some(format!(
                "they were fitted on the precursor table {lib}, not {library_precursors}"
            ));
        }
        if rw != run_windows {
            return Some(format!(
                "they were written to {rw}, not to the run_windows path {run_windows}"
            ));
        }
        if self.len() != ncand {
            return Some(format!(
                "they cover {} candidates and this library has {ncand}",
                self.len()
            ));
        }
        None
    }
}

/// Collects the dense windows while the table is streamed out, or refuses to.
struct RtWindowsBuilder {
    w: RtWindows,
    /// A row with a NaN `rt_lo` or `rt_hi`, or a NaN 1/K0 bound, was seen. `extract`
    /// rejects such a table with the row named; the in-memory form is then withheld, so
    /// `extract` reads the file and reports exactly that error.
    poisoned: bool,
    /// Rows that carried a 1/K0 window. None at all leaves the 1/K0 fields `None`, as
    /// `read_run_windows` leaves them for a table whose 1/K0 columns are all null.
    n_im: usize,
}

impl RtWindowsBuilder {
    /// `with_im`: the fit has an ion-mobility calibration, so the rows carry 1/K0 windows.
    fn new(n: usize, with_im: bool) -> RtWindowsBuilder {
        let bounds = if with_im {
            WindowBounds::D4(vec![
                Bounds4D {
                    rt_lo: f64::NEG_INFINITY,
                    rt_hi: f64::INFINITY,
                    im_lo: f32::NEG_INFINITY,
                    im_hi: f32::INFINITY,
                };
                n
            ])
        } else {
            WindowBounds::D3(vec![[f64::NEG_INFINITY, f64::INFINITY]; n])
        };
        RtWindowsBuilder {
            w: RtWindows {
                rt_cal: vec![f64::NAN; n],
                bounds,
                im_cal: with_im.then(|| vec![f64::NAN; n]),
                fitted_for: None,
                library_fallback: false,
            },
            poisoned: false,
            n_im: 0,
        }
    }

    /// One written row's 1/K0 columns, in row order: the scatter `read_run_windows` applies
    /// to `im_pred_cal`, `im_lo` and `im_hi`. A row whose bounds are null keeps the
    /// unbounded window, and a NaN bound poisons the builder as a NaN RT bound does.
    #[cfg(test)]
    #[inline]
    fn im_row(&mut self, cid: u32, cal: Option<f64>, lo: Option<f64>, hi: Option<f64>) {
        let c = cid as usize;
        let (WindowBounds::D4(bounds), Some(wcal)) = (&mut self.w.bounds, &mut self.w.im_cal)
        else {
            return;
        };
        if c >= wcal.len() {
            return;
        }
        wcal[c] = cal.unwrap_or(f64::NAN);
        if let (Some(l), Some(h)) = (lo, hi) {
            if l.is_nan() || h.is_nan() {
                self.poisoned = true;
            }
            bounds[c].im_lo = l as f32;
            bounds[c].im_hi = h as f32;
            self.n_im += 1;
        }
    }

    /// One written row, in row order: the scatter `extract` applies to the file.
    #[cfg(test)]
    #[inline]
    fn row(&mut self, cid: u32, cal: f64, lo: f64, hi: f64) {
        let c = cid as usize;
        if c < self.w.rt_cal.len() {
            if lo.is_nan() || hi.is_nan() {
                self.poisoned = true;
            }
            self.w.rt_cal[c] = cal;
            match &mut self.w.bounds {
                WindowBounds::D3(v) => v[c] = [lo, hi],
                WindowBounds::D4(v) => {
                    v[c].rt_lo = lo;
                    v[c].rt_hi = hi;
                }
            }
        }
    }

    /// Fused scatter for RT and (when `with_im`) 1/K0 columns of one row in row order.
    #[inline]
    fn push_full(
        &mut self,
        cid: u32,
        rt: (f64, f64, f64),
        im: (Option<f64>, Option<f64>, Option<f64>),
    ) {
        let c = cid as usize;
        if c >= self.w.rt_cal.len() {
            return;
        }
        if rt.1.is_nan() || rt.2.is_nan() {
            self.poisoned = true;
        }
        self.w.rt_cal[c] = rt.0;
        match &mut self.w.bounds {
            WindowBounds::D3(v) => {
                v[c] = [rt.1, rt.2];
            }
            WindowBounds::D4(v) => {
                let b = &mut v[c];
                b.rt_lo = rt.1;
                b.rt_hi = rt.2;
                if let Some(wcal) = &mut self.w.im_cal {
                    wcal[c] = im.0.unwrap_or(f64::NAN);
                }
                if let (Some(l), Some(h)) = (im.1, im.2) {
                    if l.is_nan() || h.is_nan() {
                        self.poisoned = true;
                    }
                    b.im_lo = l as f32;
                    b.im_hi = h as f32;
                    self.n_im += 1;
                }
            }
        }
    }

    /// The windows, stamped with the precursor table they were fitted on and the
    /// `run_windows` path they were written to; `None` when a NaN bound was seen.
    fn finish(self, library_precursors: &str, run_windows: &str) -> Option<RtWindows> {
        let mut w = self.w;
        if self.n_im == 0 {
            if let WindowBounds::D4(v) = w.bounds {
                w.bounds = WindowBounds::D3(v.into_iter().map(|b| [b.rt_lo, b.rt_hi]).collect());
            }
            w.im_cal = None;
        }
        w.fitted_for = Some((library_precursors.to_string(), run_windows.to_string()));
        (!self.poisoned).then_some(w)
    }
}

impl RtFit {
    fn predict(&self, irt: f64) -> f64 {
        if !self.calibration_available {
            return f64::NAN;
        }
        if let Some(c) = &self.empirical_curve {
            return c.map(irt);
        }
        match &self.loess {
            Some(l) => l.predict(irt),
            None => self.slope * irt + self.intercept,
        }
    }

    /// Anchors the fit was made on.
    pub fn n_train(&self) -> usize {
        self.n_train
    }
}

/// What [`apply_in_memory`] writes: the windows of one library table and its `cal.json`.
pub struct ApplyParams<'a> {
    pub library_precursors: &'a str,
    /// As [`RtImTrainParams::precursor_span`].
    pub precursor_span: Option<(usize, usize)>,
    pub out_windows: &'a str,
    pub out_cal: &'a str,
    pub cfg: &'a RtImTrainConfig,
    pub config_hash: &'a str,
    /// As [`RtImTrainParams::im_window_floor`].
    pub im_window_floor: Option<ImWindowFloor<'a>>,
    /// As [`RtImTrainParams::im_psms`], for the `cal.json` record only.
    pub im_psms: Option<&'a str>,
}

/// The keys' refusals are `Config::validate`'s, at load. Both windows size the window per
/// calibrated RT; the local window is on by default, so an explicit `adaptive_rt_window`
/// takes the slot instead of failing the run.
fn note_window_choice(cfg: &RtImTrainConfig) {
    if cfg.local_window_anchors > 0 && cfg.adaptive_rt_window {
        info!("rt-im-train: adaptive_rt_window is set, so the local RT window is not used");
    }
}

pub(crate) const RUN_WINDOWS_ROW_GROUP_ROWS: usize = 131_072;
const RUN_WINDOWS_ROW_GROUPS_IN_FLIGHT: usize = 4;
const PARALLEL_WINDOWS_MIN_ROWS: usize = 262_144;
const PARALLEL_WINDOWS_SUBCHUNK: usize = 4_096;

#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowWriteOpts {
    pub(crate) hash_output: bool,
    pub(crate) write_file: bool,
}

impl WindowWriteOpts {
    const DEFAULT: Self = Self {
        hash_output: true,
        write_file: true,
    };
}

pub fn run(p: RtImTrainParams) -> Result<u64> {
    run_impl(
        p,
        None,
        None,
        false,
        WindowWriteOpts::DEFAULT,
        PARALLEL_WINDOWS_MIN_ROWS,
    )
    .map(|(written, _)| written.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again, and the
/// fitted windows in the form `extract` consumes, so it can hand them over instead of
/// having `extract` decode the table it just wrote. `None` only when the table holds a NaN
/// bound (see [`RtWindows`]).
pub fn run_in_memory(p: RtImTrainParams) -> Result<(Written, Option<RtWindows>)> {
    run_impl(
        p,
        None,
        None,
        true,
        WindowWriteOpts::DEFAULT,
        PARALLEL_WINDOWS_MIN_ROWS,
    )
}

/// [`run_in_memory`], using a pre-fitted first-pass empirical RT curve (`consensus_irt -> run_rt`)
/// and optional pre-fitted empirical 1/K0 calibration (offset + 30-bin RT-dependent TIMS drift)
/// for the second pass when `empirical_rt` / `empirical_im` are `Some`.
pub fn run_in_memory_with_empirical(
    p: RtImTrainParams,
    empirical_rt: Option<&crate::stages::second_pass::EmpiricalRunRt>,
    empirical_im: Option<&crate::stages::second_pass::EmpiricalRunIm>,
) -> Result<(Written, Option<RtWindows>)> {
    run_impl(
        p,
        empirical_rt,
        empirical_im,
        true,
        WindowWriteOpts::DEFAULT,
        PARALLEL_WINDOWS_MIN_ROWS,
    )
}

/// [`run_in_memory`] with explicit file-emission and content-hashing options (used by
/// `chain` to elide `run_windows.parquet` under `retain = results` / bootstrap passes and
/// skip BLAKE3 hashing on bootstrap scratch).
#[allow(dead_code)] // Used by PR 5 (`stages/chain.rs`)
pub(crate) fn run_in_memory_with(
    p: RtImTrainParams,
    opts: WindowWriteOpts,
) -> Result<(Written, Option<RtWindows>)> {
    run_impl(p, None, None, true, opts, PARALLEL_WINDOWS_MIN_ROWS)
}

fn run_impl(
    p: RtImTrainParams,
    empirical_rt: Option<&crate::stages::second_pass::EmpiricalRunRt>,
    empirical_im: Option<&crate::stages::second_pass::EmpiricalRunIm>,
    keep_windows: bool,
    opts: WindowWriteOpts,
    parallel_min_rows: usize,
) -> Result<(Written, Option<RtWindows>)> {
    let t0 = Instant::now();
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    for out in [p.out_windows, p.out_cal] {
        mumdia_io::refuse_output_over_input(
            out,
            &[
                ("--seed-psms", p.seed_psms),
                ("--lib-precursors", p.library_precursors),
            ],
        )?;
    }
    if empirical_rt.is_none() {
        note_window_choice(p.cfg);
    }

    let lib = library_rows(p.library_precursors, p.precursor_span)?;
    let mut fit = match empirical_rt {
        Some(emp) => fit_empirical_rt(
            emp,
            empirical_im,
            p.seed_psms,
            p.cfg,
            Some(&lib),
            p.precursor_span,
            p.anchor_irt_from_seed,
            p.im_anchor_q,
            p.im_psms,
        )?,
        None => fit_anchors(
            p.seed_psms,
            p.cfg,
            Some(&lib),
            p.precursor_span,
            p.anchor_irt_from_seed,
            p.im_anchor_q,
            p.im_psms,
        )?,
    };
    // The second pass's 1/K0 window: the fitted width with the fragment half-width. An
    // uncalibrated library window (`fallback_windows = library`) is no alignment width and
    // stays as configured.
    if let (Some(f), Some(c)) = (
        p.im_window_floor.filter(|f| f.fragment_width),
        fit.im.as_mut().filter(|c| c.sizing != IM_FALLBACK_SIZING),
    ) {
        let fitted = c.w_im;
        c.w_im = fragment_width_w_im(fitted, f.first_pass_w_im);
        c.fitted_w_im = Some(fitted);
        info!(
            fitted_w_im = fitted,
            first_pass_w_im = f.first_pass_w_im,
            frag_im_half_width = FRAG_IM_HALF_WIDTH,
            w_im = c.w_im,
            "rt-im-train: second pass, 1/K0 window from the fitted width and the fragment \
             half-width, capped at the first pass's"
        );
    }
    write_windows(
        &fit,
        &ApplyParams {
            library_precursors: p.library_precursors,
            out_windows: p.out_windows,
            out_cal: p.out_cal,
            cfg: p.cfg,
            config_hash: p.config_hash,
            precursor_span: p.precursor_span,
            im_window_floor: p.im_window_floor,
            im_psms: p.im_psms,
        },
        &lib,
        t0,
        keep_windows,
        None,
        opts,
        parallel_min_rows,
    )
}

/// The rows of a library table this stage reads: the whole table, or its rows
/// `[first, first + n)`. Opened once and shared across anchor lookup, optional fallback
/// percentile scanning, and streamed window generation.
fn library_rows(path: &str, span: Option<(usize, usize)>) -> Result<TableFile> {
    match span {
        None => TableFile::open(path),
        Some((first, n)) => TableFile::open_rows(path, first, n),
    }
}

/// The anchor cut a run actually calibrates with, from [`plan_anchors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorPlan {
    /// The `spectrum_q` cut used for the anchors: `q_train`, or the first rung of
    /// `anchor_q_ladder` that reaches `min_seed_for_calibration` anchors.
    pub q_train: f64,
    /// Distinct target base peptides at that cut.
    pub n_anchors: usize,
    /// Whether `n_anchors` reaches `min_seed_for_calibration`. When false, `q_train` is the
    /// last rung tried, and a calibration that needs anchors (multi-head) must be skipped.
    pub sufficient: bool,
}

/// Choose the anchor cut for a run. A seed search on a hard run (few peptides, a dominant
/// contaminant, a library whose decoys score high) can leave fewer than
/// `min_seed_for_calibration` target anchors at `q_train`, and then the multi-head
/// calibration has nothing to fit and the per-run LOESS falls back to a fixed window. The
/// cut is relaxed through `anchor_q_ladder` until enough anchors exist; anchors are only
/// an RT reference, and a few percent of false ones move a robust curve far less than no
/// curve at all. Counted as `fit_anchors` counts: finite target rows, one per base
/// peptide.
pub fn plan_anchors(seed_psms: &str, cfg: &RtImTrainConfig) -> Result<AnchorPlan> {
    let plan = plan_from_best_q(&best_target_q(seed_psms)?, cfg);
    let need = cfg.min_seed_for_calibration.max(2);
    if plan.q_train == cfg.q_train && plan.sufficient {
        return Ok(plan);
    }
    if plan.sufficient {
        warn!(
            q_train = cfg.q_train,
            relaxed_q = plan.q_train,
            n_anchors = plan.n_anchors,
            need,
            "rt-im-train: too few confident seed anchors at q_train; relaxed the anchor cut"
        );
    } else {
        warn!(
            q_train = cfg.q_train,
            last_q = plan.q_train,
            n_anchors = plan.n_anchors,
            need,
            "rt-im-train: too few seed anchors even at the most relaxed cut; retention-time \
             calibration that needs anchors is skipped"
        );
    }
    Ok(plan)
}

/// [`plan_anchors`] on the best `spectrum_q` per target base peptide, without its log lines:
/// the one rule search-seed also applies to its in-memory rows, so that its mass calibrants
/// relax exactly when rt-im-train relaxes the anchors (`relax_im_mass_anchors`).
pub(crate) fn plan_from_best_q(best_q: &HashMap<u32, f64>, cfg: &RtImTrainConfig) -> AnchorPlan {
    let count = |q: f64| best_q.values().filter(|&&v| v < q).count();
    let need = cfg.min_seed_for_calibration.max(2);
    let mut plan = AnchorPlan {
        q_train: cfg.q_train,
        n_anchors: count(cfg.q_train),
        sufficient: false,
    };
    plan.sufficient = plan.n_anchors >= need;
    if plan.sufficient {
        return plan;
    }
    for &q in cfg.anchor_q_ladder.iter().filter(|&&q| q > cfg.q_train) {
        plan = AnchorPlan {
            q_train: q,
            n_anchors: count(q),
            sufficient: false,
        };
        plan.sufficient = plan.n_anchors >= need;
        if plan.sufficient {
            break;
        }
    }
    plan
}

/// The relaxed anchor cut the ion-mobility anchors and the mass calibrants follow under
/// `relax_im_mass_anchors`: `plan.q_train` when the key is on and `plan` relaxed `q_train`
/// to a rung that reaches `min_seed_for_calibration`, else `None` (they keep the seed's own
/// cut). A plan still short at the last rung skips the anchored RT calibration, and the
/// other two do not widen on its behalf.
pub fn relaxed_cut(cfg: &RtImTrainConfig, plan: &AnchorPlan) -> Option<f64> {
    (cfg.relax_im_mass_anchors && plan.sufficient && plan.q_train > cfg.q_train)
        .then_some(plan.q_train)
}

/// [`RtImTrainParams::im_anchor_q`] of a run calibrated with `plan`: the seed's own cut
/// `fdr_seed`, or no extra cut when the anchors relaxed under `relax_im_mass_anchors`, so the
/// ion-mobility anchors are the targets below the relaxed `q_train` as the RT anchors are.
pub fn im_anchor_q(cfg: &RtImTrainConfig, plan: &AnchorPlan, fdr_seed: f64) -> Option<f64> {
    match relaxed_cut(cfg, plan) {
        Some(_) => None,
        None => Some(fdr_seed),
    }
}

/// Best (lowest) `spectrum_q` per target base peptide, over the seed rows with a finite q,
/// score and retention time: the rows `fit_anchors` may take as anchors before it joins
/// their iRT. The anchor count at a cut is then one comparison per peptide.
fn best_target_q(seed_psms: &str) -> Result<HashMap<u32, f64>> {
    let seed = TableFile::open(seed_psms)?;
    let cols = [
        "base_peptide_id",
        "spectrum_q",
        "score",
        "observed_rt",
        "label",
    ];
    let reader = seed.batches(Some(&cols), WRITE_TABLE_CHUNK_ROWS)?;
    let schema = reader.schema();
    let i_base = schema.index_of("base_peptide_id")?;
    let i_q = schema.index_of("spectrum_q")?;
    let i_score = schema.index_of("score")?;
    let i_rt = schema.index_of("observed_rt")?;
    let i_label = schema.index_of("label")?;
    let mut best_q: HashMap<u32, f64> = HashMap::new();
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let len = batch.num_rows();
        let a_base = downcast::<UInt32Array>(batch.column(i_base), "base_peptide_id", "u32")?;
        let a_q = downcast::<Float64Array>(batch.column(i_q), "spectrum_q", "f64")?;
        let a_score = downcast::<Float64Array>(batch.column(i_score), "score", "f64")?;
        let a_rt = downcast::<Float64Array>(batch.column(i_rt), "observed_rt", "f64")?;
        let a_label = downcast::<StringArray>(batch.column(i_label), "label", "utf8")?;
        require_no_nulls(a_base, "base_peptide_id", seed.path(), row_offset)?;
        require_no_nulls(a_label, "label", seed.path(), row_offset)?;
        let base_vals = a_base.values();
        let q_nulls = a_q.null_count() > 0;
        let score_nulls = a_score.null_count() > 0;
        let rt_nulls = a_rt.null_count() > 0;
        for k in 0..len {
            let q = f64_or_nan(a_q, q_nulls, k);
            let score = f64_or_nan(a_score, score_nulls, k);
            let rt = f64_or_nan(a_rt, rt_nulls, k);
            if !q.is_finite() || !score.is_finite() || !rt.is_finite() {
                continue;
            }
            if a_label.value(k) != "target" {
                continue;
            }
            let e = best_q.entry(base_vals[k]).or_insert(f64::INFINITY);
            if q < *e {
                *e = q;
            }
        }
        row_offset += len;
    }
    Ok(best_q)
}

/// The most anchors a fit at `q_train` on `seed_psms` can keep: the distinct target base
/// peptides with a finite score and retention time at `spectrum_q < q_train`, counted as
/// [`plan_anchors`] counts them and without its log lines. `fit_anchors` takes the same rows
/// and also drops those without a finite iRT and those `anchor_x_filter` removes, and
/// `seed_pool::refresh_irt` changes only the iRT, so the fit's `n_train` is never larger.
/// A grouped run counts each seed with it before any retention-time step, so that a seed
/// that cannot give bounded windows ([`windows_unbounded`]) is refused before the DeepLC
/// sidecars and the extraction (`groups.allow_unbounded_rt`).
pub(crate) fn seed_anchor_bound(seed_psms: &str, q_train: f64) -> Result<usize> {
    Ok(best_target_q(seed_psms)?
        .values()
        .filter(|&&v| v < q_train)
        .count())
}

/// `cfg` with the anchor cut of `plan`.
pub fn with_anchor_cut(cfg: &RtImTrainConfig, plan: &AnchorPlan) -> RtImTrainConfig {
    let mut c = cfg.clone();
    c.q_train = plan.q_train;
    c
}

/// Fit the calibration on a seed table whose own `predicted_irt` column carries the anchors'
/// iRT (`RtImTrainParams::anchor_irt_from_seed`): the fit a grouped run's bands share under
/// `groups.calibration = global`. No library is read.
pub fn fit_from_seed(seed_psms: &str, cfg: &RtImTrainConfig) -> Result<RtFit> {
    note_window_choice(cfg);
    fit_anchors(seed_psms, cfg, None, None, true, None, None)
}

/// Write the windows of `p.library_precursors` and its `cal.json` from a fit made by
/// [`fit_from_seed`], and return them in the form `extract` consumes, as [`run_in_memory`]
/// does for [`run`]. With the fit [`run`] would have made and the same table, this writes
/// what [`run`] writes, byte for byte (the report's `elapsed_ms` aside).
pub fn apply_in_memory(fit: &RtFit, p: &ApplyParams) -> Result<(Written, Option<RtWindows>)> {
    apply_impl(fit, p, true, WindowWriteOpts::DEFAULT)
}

/// [`apply_in_memory`] with explicit file-emission and content-hashing options (used by
/// `run_groups` to elide `gNN/run_windows.parquet` when the run keeps no manifest, `LPL-28`).
#[allow(dead_code)] // Used by PR 5 (`stages/run_groups.rs`)
pub(crate) fn apply_in_memory_with(
    fit: &RtFit,
    p: &ApplyParams,
    opts: WindowWriteOpts,
) -> Result<(Written, Option<RtWindows>)> {
    apply_impl(fit, p, true, opts)
}

fn apply_impl(
    fit: &RtFit,
    p: &ApplyParams,
    keep_windows: bool,
    opts: WindowWriteOpts,
) -> Result<(Written, Option<RtWindows>)> {
    let t0 = Instant::now();
    for out in [p.out_windows, p.out_cal] {
        mumdia_io::refuse_output_over_input(out, &[("--lib-precursors", p.library_precursors)])?;
    }
    let lib = library_rows(p.library_precursors, p.precursor_span)?;
    let deferred_fallback = if let Some(sp) = fit.pending_fallback_rt {
        let m = library_range_map_from_span(&lib, sp, p.cfg.fallback_rt_gradient_fraction)?;
        if let Some(ref map) = m {
            warn!(
                n_train = fit.n_train,
                half_width_s = map.half_width,
                rt_p01_s = map.rt.0,
                rt_p99_s = map.rt.1,
                fallback_windows = p.cfg.fallback_windows.as_str(),
                "rt-im-train: fewer than two target anchors; using the library's iRT \
                 range mapped onto the gradient (rt_im_train.fallback_windows resolved to \
                 library)"
            );
        } else {
            warn!(
                "rt-im-train: fallback_windows = library, but there is no library iRT to \
                 map (a grouped run reads its anchors from the seed), or it or the seed's \
                 retention times have no spread; the RT windows stay unbounded"
            );
        }
        m
    } else {
        None
    };
    write_windows(
        fit,
        p,
        &lib,
        t0,
        keep_windows,
        deferred_fallback.as_ref(),
        opts,
        PARALLEL_WINDOWS_MIN_ROWS,
    )
}

struct ImSeedCols<'a> {
    table: &'a TableFile,
    cid: Cow<'a, [u32]>,
    base: Cow<'a, [u32]>,
    q: Cow<'a, [f64]>,
    label_ids: Cow<'a, [u32]>,
    target_id: Option<u32>,
    decoy_id: Option<u32>,
    /// `observed_im` decoded via `TableFile::f64` (null -> `f64::NAN`, 8 B/row instead of
    /// 16 B/row `opt_f64`), populated only when `lib_has_im`.
    obs_im: Option<Vec<f64>>,
}

/// The anchors and the fit. When `anchor_irt_from_seed` is `false` and `lib` is `Some`,
/// only the anchor rows' `predicted_irt` (and, when `lib_has_im`, `predicted_im`) are
/// fetched from `lib` via one streaming scan ([`LibAnchorTable::fetch`]). When
/// `anchor_irt_from_seed` is `true`, the iRT is read from the seed's own `predicted_irt`
/// column and no ion-mobility calibration is fitted.
/// Build an [`RtFit`] from a pre-fitted first-pass empirical RT curve (`consensus_irt -> run_rt`),
/// skipping seed RT LOESS / composition / local-window fitting while running ion-mobility
/// calibration unchanged on 4D runs.
#[allow(clippy::too_many_arguments)]
fn fit_empirical_rt(
    emp: &crate::stages::second_pass::EmpiricalRunRt,
    emp_im: Option<&crate::stages::second_pass::EmpiricalRunIm>,
    seed_psms: &str,
    cfg: &RtImTrainConfig,
    lib: Option<&TableFile>,
    precursor_span: Option<(usize, usize)>,
    anchor_irt_from_seed: bool,
    im_anchor_q: Option<f64>,
    im_psms: Option<&str>,
) -> Result<RtFit> {
    let (im, im_reported) = if let Some(ei) = emp_im {
        info!(
            n_train = ei.n_anchors,
            w_im = ei.w_im,
            sigma_mad_im = ei.sigma_mad_im,
            rt_drift = ei.rt_drift.is_some(),
            "rt-im-train: empirical Pass-1 1/K0 calibration"
        );
        (Some(ImCal::from_empirical(ei.clone())), true)
    } else {
        let seed = TableFile::open(seed_psms)?;
        let im_table = im_psms.map(TableFile::open).transpose()?;
        let im_from_bootstrap = im_table
            .as_ref()
            .is_some_and(|t| t.has_column("observed_im"));
        let im_reported = seed.has_column("observed_im") || im_from_bootstrap;
        let lib_has_im = !anchor_irt_from_seed
            && im_reported
            && lib.is_some_and(|t| t.has_column("predicted_im"));
        let im = if im_reported {
            let im_src = if im_from_bootstrap {
                let t = im_table
                    .as_ref()
                    .expect("im_from_bootstrap implies im_table");
                info!(
                    table = im_psms.unwrap_or_default(),
                    "rt-im-train: ion-mobility anchors from the bootstrap search, not the seed"
                );
                let (label_ids, label_dict) = t.str_interned("label")?;
                let target_id = label_dict
                    .iter()
                    .position(|s| s == "target")
                    .and_then(|i| u32::try_from(i).ok());
                let decoy_id = label_dict
                    .iter()
                    .position(|s| s == "decoy")
                    .and_then(|i| u32::try_from(i).ok());
                let obs_im = lib_has_im.then(|| t.f64("observed_im")).transpose()?;
                ImSeedCols {
                    table: t,
                    cid: Cow::Owned(t.u32("candidate_id")?),
                    base: Cow::Owned(t.u32("base_peptide_id")?),
                    q: Cow::Owned(t.f64("spectrum_q")?),
                    label_ids: Cow::Owned(label_ids),
                    target_id,
                    decoy_id,
                    obs_im,
                }
            } else {
                let (label_ids, label_dict) = seed.str_interned("label")?;
                let target_id = label_dict
                    .iter()
                    .position(|s| s == "target")
                    .and_then(|i| u32::try_from(i).ok());
                let decoy_id = label_dict
                    .iter()
                    .position(|s| s == "decoy")
                    .and_then(|i| u32::try_from(i).ok());
                let obs_im = lib_has_im.then(|| seed.f64("observed_im")).transpose()?;
                ImSeedCols {
                    table: &seed,
                    cid: Cow::Owned(seed.u32("candidate_id")?),
                    base: Cow::Owned(seed.u32("base_peptide_id")?),
                    q: Cow::Owned(seed.f64("spectrum_q")?),
                    label_ids: Cow::Owned(label_ids),
                    target_id,
                    decoy_id,
                    obs_im,
                }
            };
            let lib_anchors = match (lib_has_im, lib) {
                (true, Some(lib_file)) => {
                    let obs = im_src
                        .obs_im
                        .as_deref()
                        .expect("obs_im decoded when lib_has_im");
                    let mut wanted = Vec::new();
                    for (i, &o) in obs.iter().enumerate().take(im_src.table.nrows) {
                        if o.is_finite()
                            && o > 0.0
                            && im_src.q[i].is_finite()
                            && (im_src.q[i] < cfg.q_train || im_src.q[i] <= cfg.im_window_sizing_q)
                        {
                            wanted.push(im_src.cid[i]);
                        }
                    }
                    LibAnchorTable::fetch(lib_file, precursor_span, wanted, true)?
                }
                _ => LibAnchorTable::empty(),
            };
            im_from_seed(
                &im_src,
                cfg,
                anchor_irt_from_seed,
                lib_has_im,
                &lib_anchors,
                im_anchor_q,
            )?
        } else {
            None
        };
        let fallback = cfg.fallback_windows.resolve(im_reported);
        let im = match im {
            None if im_reported && lib_has_im && fallback == FallbackWindows::Library => {
                warn!(
                    w_im = cfg.fallback_im_window,
                    "rt-im-train: no ion-mobility calibration; the 1/K0 window is the library's \
                     predicted 1/K0 plus or minus rt_im_train.fallback_im_window"
                );
                Some(ImCal::library_fallback(cfg.fallback_im_window))
            }
            im => im,
        };
        (im, im_reported)
    };

    let s = emp.summary;
    info!(
        n_train = s.n_anchors,
        w_rt_s = s.w_rt_s,
        sigma_mad_s = s.sigma_mad_s,
        p995_s = s.p995_s,
        "rt-im-train: empirical Pass-1 RT curve"
    );
    Ok(RtFit {
        n_train: s.n_anchors,
        calibration_available: true,
        slope: f64::NAN,
        intercept: f64::NAN,
        use_loess: false,
        loess: None,
        w_rt: Some(s.w_rt_s),
        status: "empirical_pass1".to_string(),
        holdout_frac: 0.0,
        holdout_sizing: None,
        adaptive: None,
        local: None,
        composition: None,
        residuals: (0.0, s.median_abs_s, s.median_abs_s),
        im,
        im_reported,
        n_rt_outliers_removed: 0,
        rt_fallback: None,
        pending_fallback_rt: None,
        empirical_curve: Some(emp.curve.clone()),
        empirical_rt_info: Some(s),
    })
}

fn fit_anchors(
    seed_psms: &str,
    cfg: &RtImTrainConfig,
    lib: Option<&TableFile>,
    precursor_span: Option<(usize, usize)>,
    anchor_irt_from_seed: bool,
    im_anchor_q: Option<f64>,
    im_psms: Option<&str>,
) -> Result<RtFit> {
    let holdout_frac = cfg.window_holdout_frac;
    // Training rows: confident seed PSMs, one apex (best score) per peptide;
    // predicted iRT is fetched from the library for wanted candidate_ids only.
    let seed = TableFile::open(seed_psms)?;
    // The table the ion-mobility anchors come from: the seed, or the bootstrap search's
    // seed-shaped PSMs (`im_psms`).
    let im_table = im_psms.map(TableFile::open).transpose()?;
    let s_cid = seed.u32("candidate_id")?;
    let s_base = seed.u32("base_peptide_id")?;
    let s_q = seed.f64("spectrum_q")?;
    let s_score = seed.f64("score")?;
    let s_rt = seed.f64("observed_rt")?;
    let (s_label_ids, s_label_dict) = seed.str_interned("label")?;
    let s_target_id = s_label_dict
        .iter()
        .position(|s| s == "target")
        .and_then(|i| u32::try_from(i).ok());
    let s_decoy_id = s_label_dict
        .iter()
        .position(|s| s == "decoy")
        .and_then(|i| u32::try_from(i).ok());
    let s_irt: Option<Vec<f32>> = anchor_irt_from_seed
        .then(|| seed.f32("predicted_irt"))
        .transpose()?;

    // A seed with `observed_im` is a run whose spectra carry 1/K0.
    let im_from_bootstrap = im_table
        .as_ref()
        .is_some_and(|t| t.has_column("observed_im"));
    let im_reported = seed.has_column("observed_im") || im_from_bootstrap;
    let lib_has_im =
        !anchor_irt_from_seed && im_reported && lib.is_some_and(|t| t.has_column("predicted_im"));

    let im_src: Option<ImSeedCols<'_>> = if im_from_bootstrap {
        let t = im_table
            .as_ref()
            .expect("im_from_bootstrap implies im_table");
        let (label_ids, label_dict) = t.str_interned("label")?;
        let target_id = label_dict
            .iter()
            .position(|s| s == "target")
            .and_then(|i| u32::try_from(i).ok());
        let decoy_id = label_dict
            .iter()
            .position(|s| s == "decoy")
            .and_then(|i| u32::try_from(i).ok());
        let obs_im = lib_has_im.then(|| t.f64("observed_im")).transpose()?;
        Some(ImSeedCols {
            table: t,
            cid: Cow::Owned(t.u32("candidate_id")?),
            base: Cow::Owned(t.u32("base_peptide_id")?),
            q: Cow::Owned(t.f64("spectrum_q")?),
            label_ids: Cow::Owned(label_ids),
            target_id,
            decoy_id,
            obs_im,
        })
    } else if im_reported {
        let obs_im = lib_has_im.then(|| seed.f64("observed_im")).transpose()?;
        Some(ImSeedCols {
            table: &seed,
            cid: Cow::Borrowed(&s_cid),
            base: Cow::Borrowed(&s_base),
            q: Cow::Borrowed(&s_q),
            label_ids: Cow::Borrowed(&s_label_ids),
            target_id: s_target_id,
            decoy_id: s_decoy_id,
            obs_im,
        })
    } else {
        None
    };

    let lib_anchors = match (!anchor_irt_from_seed, lib) {
        (true, Some(lib_file)) => {
            let mut wanted = Vec::new();
            for i in 0..seed.nrows {
                if s_q[i].is_finite()
                    && s_score[i].is_finite()
                    && s_rt[i].is_finite()
                    && s_q[i] < cfg.q_train
                    && Some(s_label_ids[i]) == s_target_id
                {
                    wanted.push(s_cid[i]);
                }
            }
            if lib_has_im {
                if let Some(src) = im_src.as_ref() {
                    let obs = src
                        .obs_im
                        .as_deref()
                        .expect("obs_im decoded when lib_has_im");
                    for (i, &o) in obs.iter().enumerate().take(src.table.nrows) {
                        if o.is_finite()
                            && o > 0.0
                            && src.q[i].is_finite()
                            && (src.q[i] < cfg.q_train || src.q[i] <= cfg.im_window_sizing_q)
                        {
                            wanted.push(src.cid[i]);
                        }
                    }
                }
            }
            LibAnchorTable::fetch(lib_file, precursor_span, wanted, lib_has_im)?
        }
        _ => LibAnchorTable::empty(),
    };

    let mut best_per_pep: HashMap<u32, (f64, f64, f64)> = HashMap::new(); // base -> (score, irt, rt)
    let mut best_row: HashMap<u32, usize> = HashMap::new(); // base -> seed row of that apex
    for i in 0..seed.nrows {
        if !s_q[i].is_finite()
            || !s_score[i].is_finite()
            || !s_rt[i].is_finite()
            || s_q[i] >= cfg.q_train
        {
            continue;
        }
        // Only target PSMs may anchor the RT calibration; a decoy anchor injects a
        // random iRT<->RT pair into the fit.
        if Some(s_label_ids[i]) != s_target_id {
            continue;
        }
        let irt = match &s_irt {
            Some(col) => {
                let v = col[i] as f64;
                if !v.is_finite() {
                    continue;
                }
                v
            }
            None => match lib_anchors.irt(s_cid[i]) {
                Some(v) if v.is_finite() => v,
                _ => continue,
            },
        };
        let e = best_per_pep
            .entry(s_base[i])
            .or_insert((f64::NEG_INFINITY, 0.0, 0.0));
        if s_score[i] > e.0 {
            *e = (s_score[i], irt, s_rt[i]);
            best_row.insert(s_base[i], i);
        }
    }
    let (anchor_ids, train_irt, train_rt) = sorted_anchor_vectors(best_per_pep);
    // `anchor_x_filter`: the anchors outside the x-domain fences of their predicted iRT are
    // dropped here, before the first fit, so every consumer below (the linear and LOESS
    // fits, `boundary_slopes`, the held-out, in-sample and local window sizing and the
    // composition correction) sees the same filtered anchors.
    let (anchor_ids, train_irt, train_rt, n_rt_outliers_removed) = if cfg.anchor_x_filter {
        let keep = x_domain_inliers(&train_irt);
        let pick = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(x, _)| *x)
                .collect()
        };
        let ids: Vec<u32> = anchor_ids
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(x, _)| *x)
            .collect();
        let removed = keep.iter().filter(|k| !**k).count();
        if removed > 0 {
            info!(
                removed,
                of = keep.len(),
                "rt-im-train: dropped anchors outside the x-domain fences of predicted iRT"
            );
        }
        (ids, pick(&train_irt), pick(&train_rt), removed)
    } else {
        (anchor_ids, train_irt, train_rt, 0)
    };
    let n_train = train_irt.len();
    info!(n_train, "rt-im-train: training points");
    // `fallback_windows`: a run that cannot define a mapping is refused, or mapped by the
    // library's iRT range onto its gradient. Without the library (anchors read from the seed)
    // there is nothing to map, and the windows stay unbounded. `auto` is `library` on both 3D
    // and 4D runs.
    let fallback = cfg.fallback_windows.resolve(im_reported);
    let (rt_fallback, pending_fallback_rt) = match fallback {
        _ if !windows_unbounded(n_train) => (None, None),
        FallbackWindows::Unbounded | FallbackWindows::Auto => (None, None),
        FallbackWindows::Refuse => anyhow::bail!(
            "rt-im-train: {seed_psms} gives {n_train} target anchor(s), fewer than the two a \
             retention-time calibration needs, and rt_im_train.fallback_windows = refuse, so \
             the run is not searched over the whole gradient. Set fallback_windows = library \
             for bounded windows from the library, or unbounded to search it anyway; \
             docs/17_troubleshooting.md, \"Seed: no confident targets\"."
        ),
        FallbackWindows::Library => {
            let rt_span = seed_rt_p01_p99(&s_rt);
            if let Some(t) = lib {
                let m = rt_span
                    .map(|sp| library_range_map_from_span(t, sp, cfg.fallback_rt_gradient_fraction))
                    .transpose()?
                    .flatten();
                if m.is_none() {
                    warn!(
                        "rt-im-train: fallback_windows = library, but there is no library iRT to \
                         map (a grouped run reads its anchors from the seed), or it or the seed's \
                         retention times have no spread; the RT windows stay unbounded"
                    );
                }
                (m, None)
            } else {
                if rt_span.is_none() {
                    warn!(
                        "rt-im-train: fallback_windows = library, but there is no library iRT to \
                         map (a grouped run reads its anchors from the seed), or it or the seed's \
                         retention times have no spread; the RT windows stay unbounded"
                    );
                }
                (None, rt_span)
            }
        }
    };
    // The ion-mobility calibration, on a seed with 1/K0 only.
    let im = if let Some(src) = im_src.as_ref() {
        if im_from_bootstrap {
            info!(
                table = im_psms.unwrap_or_default(),
                "rt-im-train: ion-mobility anchors from the bootstrap search, not the seed"
            );
        }
        im_from_seed(
            src,
            cfg,
            anchor_irt_from_seed,
            lib_has_im,
            &lib_anchors,
            im_anchor_q,
        )?
    } else {
        None
    };
    // `fallback_windows = library` on a run with 1/K0 that could not be calibrated: the
    // library's 1/K0 with a fixed half-width rather than no 1/K0 window at all.
    let im = match im {
        None if im_reported && lib_has_im && fallback == FallbackWindows::Library => {
            warn!(
                w_im = cfg.fallback_im_window,
                "rt-im-train: no ion-mobility calibration; the 1/K0 window is the library's \
                 predicted 1/K0 plus or minus rt_im_train.fallback_im_window"
            );
            Some(ImCal::library_fallback(cfg.fallback_im_window))
        }
        im => im,
    };
    drop(lib_anchors);
    drop(im_src);
    drop(im_table);
    drop(s_cid);
    drop(s_base);
    drop(s_q);
    drop(s_score);
    drop(s_rt);
    drop(s_label_ids);
    drop(s_irt);

    // Fit calibration predicted_irt -> observed RT (seconds).
    // Zero or one point cannot define a useful mapping across the gradient.
    let calibration_available = !windows_unbounded(n_train) || rt_fallback.is_some();
    let (slope, intercept) = match &rt_fallback {
        _ if !windows_unbounded(n_train) => linear_fit(&train_irt, &train_rt),
        Some(m) => (m.slope, m.intercept),
        None => (f64::NAN, f64::NAN),
    };
    let use_loess = calibration_available
        && matches!(cfg.calibration_method, CalibrationMethod::Loess)
        && n_train >= cfg.min_seed_for_calibration;
    let loess = if use_loess {
        Some(Loess::fit_robust(
            &train_irt,
            &train_rt,
            cfg.loess_span,
            200,
            cfg.loess_robust_iters,
        ))
    } else {
        None
    };

    let mut fit = RtFit {
        n_train,
        calibration_available,
        slope,
        intercept,
        use_loess,
        loess,
        w_rt: None,
        status: String::new(),
        holdout_frac,
        holdout_sizing: None,
        adaptive: None,
        local: None,
        composition: None,
        residuals: (f64::NAN, f64::NAN, f64::NAN),
        im,
        im_reported,
        n_rt_outliers_removed,
        rt_fallback,
        pending_fallback_rt,
        empirical_curve: None,
        empirical_rt_info: None,
    };

    // Residuals and RT window. Require enough anchors before trusting the
    // residual-percentile window: with only a handful of points a linear fit
    // passes ~exactly through them, so residuals ~0 and the window collapses to
    // the 1s floor (which then discards nearly every true co-elution). Below the
    // threshold, use the configured fixed fallback instead.
    let min_anchors = cfg.min_seed_for_calibration.max(2);
    let plan = window_plan(n_train, min_anchors, cfg.fallback_rt_window_s);

    // Held-out window sizing (`window_holdout_frac > 0`): fit the sizing curve on
    // the non-held-out anchors only and take the residual percentile of the
    // held-out anchors against it. In-sample residuals underestimate the tail an
    // unseen library peptide actually has, and they reward a memorizing RT model
    // with a narrower window; the held-out anchors never entered this fit nor
    // (when `finetune_deeplc` ran with the same fraction) the DeepLC fine-tune,
    // so their residuals are an honest error estimate. The final calibration
    // curve applied to the library still uses every anchor; only the width is
    // sized out-of-sample, which is slightly conservative (the all-anchor curve
    // is marginally better than the sizing curve).
    let holdout_sizing: Option<HoldoutSizing> =
        if holdout_frac > 0.0 && plan == WindowPlan::Calibrated {
            let (mut tr_x, mut tr_y, mut ho_x, mut ho_y) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for k in 0..n_train {
                if is_holdout(anchor_ids[k], holdout_frac) {
                    ho_x.push(train_irt[k]);
                    ho_y.push(train_rt[k]);
                } else {
                    tr_x.push(train_irt[k]);
                    tr_y.push(train_rt[k]);
                }
            }
            if ho_x.len() < MIN_HOLDOUT_ANCHORS || tr_x.len() < min_anchors {
                warn!(
                    n_holdout = ho_x.len(),
                    n_sizing_train = tr_x.len(),
                    min_holdout = MIN_HOLDOUT_ANCHORS,
                    min_anchors,
                    "rt-im-train: too few anchors on one side of the holdout split; \
                 falling back to in-sample window sizing"
                );
                None
            } else {
                // Same method selection as the main fit, refit on the sizing subset.
                let sizing_loess = use_loess.then(|| {
                    Loess::fit_robust(&tr_x, &tr_y, cfg.loess_span, 200, cfg.loess_robust_iters)
                });
                let (s_slope, s_intercept) = if sizing_loess.is_none() {
                    linear_fit(&tr_x, &tr_y)
                } else {
                    (f64::NAN, f64::NAN)
                };
                let sizing_predict = |x: f64| -> f64 {
                    match &sizing_loess {
                        Some(l) => l.predict(x),
                        None => s_slope * x + s_intercept,
                    }
                };
                let resid: Vec<f64> = ho_x
                    .iter()
                    .zip(&ho_y)
                    .map(|(x, y)| (y - sizing_predict(*x)).abs())
                    .collect();
                let p_rt_s = percentile(&resid, cfg.p_rt);
                Some(HoldoutSizing {
                    width: (p_rt_s * cfg.rt_window_multiplier).max(cfg.rt_window_min_s),
                    n_sizing_train: tr_x.len(),
                    n_holdout: ho_x.len(),
                    resid_p_rt_s: p_rt_s,
                    resid_abs_median_s: percentile(&resid, 0.5),
                })
            }
        } else {
            None
        };

    let (w_rt, status): (Option<f64>, String) = match plan {
        WindowPlan::Unbounded => match &fit.rt_fallback {
            Some(m) => {
                warn!(
                    n_train,
                    half_width_s = m.half_width,
                    rt_p01_s = m.rt.0,
                    rt_p99_s = m.rt.1,
                    fallback_windows = cfg.fallback_windows.as_str(),
                    "rt-im-train: fewer than two target anchors; using the library's iRT \
                     range mapped onto the gradient (rt_im_train.fallback_windows resolved to \
                     library)"
                );
                (Some(m.half_width), FALLBACK_LIBRARY_STATUS.to_string())
            }
            None => {
                warn!(
                    n_train,
                    min_anchors,
                    "rt-im-train: fewer than two target anchors; using unbounded RT windows"
                );
                (None, INSUFFICIENT_ANCHORS_STATUS.to_string())
            }
        },
        WindowPlan::Fixed(width) => {
            warn!(
                n_train,
                min_anchors, "rt-im-train: too few target anchors; using fallback fixed RT window"
            );
            (Some(width), FALLBACK_FIXED_STATUS.to_string())
        }
        WindowPlan::Calibrated => {
            let width = match &holdout_sizing {
                Some(h) => h.width,
                None => {
                    let resid: Vec<f64> = train_irt
                        .iter()
                        .zip(&train_rt)
                        .map(|(x, y)| (y - fit.predict(*x)).abs())
                        .collect();
                    (percentile(&resid, cfg.p_rt) * cfg.rt_window_multiplier)
                        .max(cfg.rt_window_min_s)
                }
            };
            let status = if use_loess { "loess" } else { "linear" };
            (Some(width), status.to_string())
        }
    };

    // Optional adaptive window: local residual-percentile half-width per
    // calibrated-RT bin, so well-calibrated regions get a tight window (less
    // interference) and poorly-calibrated regions a wider one (more recall).
    // `None` keeps the single global `w_rt`. Empty bins fall back to `w_rt`.
    let adaptive: Option<(f64, f64, Vec<f64>)> = if cfg.adaptive_rt_window && n_train >= min_anchors
    {
        let cals: Vec<f64> = train_irt.iter().map(|x| fit.predict(*x)).collect();
        let resid: Vec<f64> = cals
            .iter()
            .zip(&train_rt)
            .map(|(c, y)| (y - c).abs())
            .collect();
        let rt_min = cals.iter().cloned().fold(f64::INFINITY, f64::min);
        let rt_max = cals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let nb = cfg.adaptive_rt_bins.max(1);
        if rt_max > rt_min {
            let span = rt_max - rt_min;
            let mut per_bin: Vec<Vec<f64>> = vec![Vec::new(); nb];
            for (c, r) in cals.iter().zip(&resid) {
                let frac = ((c - rt_min) / span).clamp(0.0, 0.999_999);
                per_bin[(frac * nb as f64) as usize].push(*r);
            }
            let lo_clamp = cfg.rt_window_min_s.max(0.0);
            let hi_clamp = cfg.fallback_rt_window_s.max(lo_clamp);
            let widths: Vec<f64> = per_bin
                .iter()
                .map(|rs| {
                    if rs.is_empty() {
                        w_rt.expect("adaptive RT windows require a calibrated global width")
                    } else {
                        (percentile(rs, cfg.p_rt) * cfg.rt_window_multiplier)
                            .clamp(lo_clamp, hi_clamp)
                    }
                })
                .collect();
            Some((rt_min, span, widths))
        } else {
            None
        }
    } else {
        None
    };

    // RT calibration-quality residuals over the training anchors (seconds):
    // signed median = residual bias, absolute median = typical accuracy, MAD =
    // spread. Diagnostic only (the RT window already derives from these
    // residuals); surfaced so a run's RT calibration can be judged good or biased. None for
    // the library-range fallback, which was not fitted to anchors.
    let residuals = if !windows_unbounded(n_train) {
        let signed: Vec<f64> = train_irt
            .iter()
            .zip(&train_rt)
            .map(|(x, y)| y - fit.predict(*x))
            .collect();
        let med = percentile(&signed, 0.5);
        let absres: Vec<f64> = signed.iter().map(|r| r.abs()).collect();
        let mad: Vec<f64> = signed.iter().map(|r| (r - med).abs()).collect();
        (med, percentile(&absres, 0.5), percentile(&mad, 0.5))
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };

    fit.w_rt = w_rt;
    fit.status = status;
    fit.holdout_sizing = holdout_sizing;
    let local = match (w_rt, &plan) {
        (Some(w), WindowPlan::Calibrated)
            if cfg.local_window_anchors > 0 && !cfg.adaptive_rt_window =>
        {
            let cals: Vec<f64> = train_irt.iter().map(|x| fit.predict(*x)).collect();
            let signed: Vec<f64> = cals.iter().zip(&train_rt).map(|(c, y)| y - c).collect();
            LocalWindow::fit(
                &cals,
                &signed,
                cfg.local_window_anchors,
                cfg.p_rt,
                cfg.local_window_multiplier,
                w,
                cfg.fallback_rt_window_s,
            )
        }
        _ => None,
    };
    if let Some(lw) = &local {
        let max_l = lw.left.iter().cloned().fold(0.0, f64::max);
        let max_r = lw.right.iter().cloned().fold(0.0, f64::max);
        info!(
            max_left_s = max_l,
            max_right_s = max_r,
            "rt-im-train: widen-only local RT window"
        );
    }
    // A seed table without the sequence or charge (older or hand-built anchors) skips the
    // correction rather than failing the stage.
    let composition = if cfg.composition_correction
        && calibration_available
        && n_train >= 50
        && seed.has_column("peptidoform")
        && seed.has_column("charge")
    {
        let mut rows: Vec<(usize, usize)> = anchor_ids
            .iter()
            .enumerate()
            .map(|(idx, b)| (best_row[b], idx))
            .collect();
        rows.sort_unstable_by_key(|&(row, _)| row);
        let mut x = vec![[0.0f64; 7]; anchor_ids.len()];
        let reader = seed.batches(Some(&["peptidoform", "charge"]), WRITE_TABLE_CHUNK_ROWS)?;
        let schema = reader.schema();
        let i_pform = schema.index_of("peptidoform")?;
        let i_charge = schema.index_of("charge")?;
        let mut row_offset = 0usize;
        let mut next = 0usize;
        for batch in reader {
            let batch = batch?;
            let len = batch.num_rows();
            let a_pform = downcast::<StringArray>(batch.column(i_pform), "peptidoform", "utf8")?;
            let a_charge = downcast::<Int32Array>(batch.column(i_charge), "charge", "i32")?;
            require_no_nulls(a_pform, "peptidoform", seed.path(), row_offset)?;
            require_no_nulls(a_charge, "charge", seed.path(), row_offset)?;
            let charge_vals = a_charge.values();
            let batch_end = row_offset + len;
            while next < rows.len() && rows[next].0 < batch_end {
                let (abs_row, anchor_idx) = rows[next];
                let local = abs_row - row_offset;
                x[anchor_idx] = composition_features(a_pform.value(local), charge_vals[local]);
                next += 1;
            }
            row_offset = batch_end;
        }
        let y: Vec<f64> = train_irt
            .iter()
            .zip(&train_rt)
            .map(|(xi, yi)| yi - fit.predict(*xi))
            .collect();
        // A composition term only enters when enough anchors carry it: with a handful of
        // charge-4 anchors (HeLa) the charge-4 coefficient came out at -65 to -74 s.
        let x = drop_sparse_columns(x, MIN_ANCHORS_PER_TERM);
        let beta = huber_fit(&x, &y);
        if let Some(b) = &beta {
            info!(
                intercept = b[0],
                charge3 = b[1],
                charge4plus = b[2],
                per_residue = b[3],
                internal_kr = b[4],
                his = b[5],
                met_ox = b[6],
                "rt-im-train: composition RT correction (s)"
            );
        }
        beta
    } else {
        None
    };
    fit.adaptive = adaptive;
    fit.local = local;
    fit.composition = composition;
    fit.residuals = residuals;
    Ok(fit)
}

enum WindowColBufs {
    F64 {
        cal: Vec<f64>,
        lo: Vec<f64>,
        hi: Vec<f64>,
        im_cal: Vec<Option<f64>>,
        im_lo: Vec<Option<f64>>,
        im_hi: Vec<Option<f64>>,
    },
    F32 {
        cal: Vec<f32>,
        lo: Vec<f32>,
        hi: Vec<f32>,
        im_cal: Vec<Option<f32>>,
        im_lo: Vec<Option<f32>>,
        im_hi: Vec<Option<f32>>,
    },
}

impl WindowColBufs {
    fn new(f32_out: bool, cap: usize) -> Self {
        if f32_out {
            WindowColBufs::F32 {
                cal: Vec::with_capacity(cap),
                lo: Vec::with_capacity(cap),
                hi: Vec::with_capacity(cap),
                im_cal: Vec::with_capacity(cap),
                im_lo: Vec::with_capacity(cap),
                im_hi: Vec::with_capacity(cap),
            }
        } else {
            WindowColBufs::F64 {
                cal: Vec::with_capacity(cap),
                lo: Vec::with_capacity(cap),
                hi: Vec::with_capacity(cap),
                im_cal: Vec::with_capacity(cap),
                im_lo: Vec::with_capacity(cap),
                im_hi: Vec::with_capacity(cap),
            }
        }
    }

    #[inline]
    fn push(&mut self, rt: (f64, f64, f64), im: (Option<f64>, Option<f64>, Option<f64>)) {
        match self {
            WindowColBufs::F64 {
                cal,
                lo,
                hi,
                im_cal,
                im_lo,
                im_hi,
            } => {
                cal.push(rt.0);
                lo.push(rt.1);
                hi.push(rt.2);
                im_cal.push(im.0);
                im_lo.push(im.1);
                im_hi.push(im.2);
            }
            WindowColBufs::F32 {
                cal,
                lo,
                hi,
                im_cal,
                im_lo,
                im_hi,
            } => {
                cal.push(rt.0 as f32);
                lo.push(rt.1 as f32);
                hi.push(rt.2 as f32);
                im_cal.push(im.0.map(|y| y as f32));
                im_lo.push(im.1.map(|y| y as f32));
                im_hi.push(im.2.map(|y| y as f32));
            }
        }
    }
}

/// Accumulates streamed window rows and flushes to a capped [`TableWriter`] at exact
/// [`RUN_WINDOWS_ROW_GROUP_ROWS`] (131,072) boundaries — decoupled from the input Parquet
/// file's row-group seams so `run_windows.parquet` feeds one full row group at a time into
/// the 4-deep parallel RG encoder with `candidate_id` written PLAIN.
struct WindowChunkWriter {
    writer: TableWriter,
    hash_output: bool,
    cid: Vec<u32>,
    cols: WindowColBufs,
    remaining: usize,
}

impl WindowChunkWriter {
    fn new(path: &str, total_rows: usize, f32_out: bool, hash_output: bool) -> Self {
        let cap = total_rows.min(RUN_WINDOWS_ROW_GROUP_ROWS);
        let mut writer = TableWriter::new(path)
            .with_row_group_rows(RUN_WINDOWS_ROW_GROUP_ROWS)
            .with_plain_column("candidate_id")
            .with_row_groups_in_flight(RUN_WINDOWS_ROW_GROUPS_IN_FLIGHT);
        if hash_output {
            writer = writer.with_content_hash();
        }
        Self {
            writer,
            hash_output,
            cid: Vec::with_capacity(cap),
            cols: WindowColBufs::new(f32_out, cap),
            remaining: total_rows,
        }
    }

    #[inline]
    fn push(
        &mut self,
        cid: u32,
        rt: (f64, f64, f64),
        im: (Option<f64>, Option<f64>, Option<f64>),
    ) -> Result<()> {
        self.cid.push(cid);
        self.cols.push(rt, im);
        if self.cid.len() == RUN_WINDOWS_ROW_GROUP_ROWS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_bufs(&mut self, cid: &[u32], cols: &WindowColBufs) -> Result<()> {
        let mut off = 0usize;
        while off < cid.len() {
            let take = (RUN_WINDOWS_ROW_GROUP_ROWS - self.cid.len()).min(cid.len() - off);
            let end = off + take;
            self.cid.extend_from_slice(&cid[off..end]);
            match (&mut self.cols, cols) {
                (
                    WindowColBufs::F64 {
                        cal: d_cal,
                        lo: d_lo,
                        hi: d_hi,
                        im_cal: d_imc,
                        im_lo: d_iml,
                        im_hi: d_imh,
                    },
                    WindowColBufs::F64 {
                        cal,
                        lo,
                        hi,
                        im_cal,
                        im_lo,
                        im_hi,
                    },
                ) => {
                    d_cal.extend_from_slice(&cal[off..end]);
                    d_lo.extend_from_slice(&lo[off..end]);
                    d_hi.extend_from_slice(&hi[off..end]);
                    d_imc.extend_from_slice(&im_cal[off..end]);
                    d_iml.extend_from_slice(&im_lo[off..end]);
                    d_imh.extend_from_slice(&im_hi[off..end]);
                }
                (
                    WindowColBufs::F32 {
                        cal: d_cal,
                        lo: d_lo,
                        hi: d_hi,
                        im_cal: d_imc,
                        im_lo: d_iml,
                        im_hi: d_imh,
                    },
                    WindowColBufs::F32 {
                        cal,
                        lo,
                        hi,
                        im_cal,
                        im_lo,
                        im_hi,
                    },
                ) => {
                    d_cal.extend_from_slice(&cal[off..end]);
                    d_lo.extend_from_slice(&lo[off..end]);
                    d_hi.extend_from_slice(&hi[off..end]);
                    d_imc.extend_from_slice(&im_cal[off..end]);
                    d_iml.extend_from_slice(&im_lo[off..end]);
                    d_imh.extend_from_slice(&im_hi[off..end]);
                }
                _ => unreachable!("WindowColBufs width mismatch"),
            }
            if self.cid.len() == RUN_WINDOWS_ROW_GROUP_ROWS {
                self.flush()?;
            }
            off = end;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let flushed = self.cid.len();
        self.remaining = self.remaining.saturating_sub(flushed);
        let next = self.remaining.min(RUN_WINDOWS_ROW_GROUP_ROWS);
        let cid = std::mem::replace(&mut self.cid, Vec::with_capacity(next));
        let cols = match &mut self.cols {
            WindowColBufs::F64 {
                cal,
                lo,
                hi,
                im_cal,
                im_lo,
                im_hi,
            } => vec![
                Col::U32("candidate_id".into(), cid),
                Col::F64(
                    "rt_pred_cal".into(),
                    std::mem::replace(cal, Vec::with_capacity(next)),
                ),
                Col::F64(
                    "rt_lo".into(),
                    std::mem::replace(lo, Vec::with_capacity(next)),
                ),
                Col::F64(
                    "rt_hi".into(),
                    std::mem::replace(hi, Vec::with_capacity(next)),
                ),
                Col::OptF64(
                    "im_pred_cal".into(),
                    std::mem::replace(im_cal, Vec::with_capacity(next)),
                ),
                Col::OptF64(
                    "im_lo".into(),
                    std::mem::replace(im_lo, Vec::with_capacity(next)),
                ),
                Col::OptF64(
                    "im_hi".into(),
                    std::mem::replace(im_hi, Vec::with_capacity(next)),
                ),
            ],
            WindowColBufs::F32 {
                cal,
                lo,
                hi,
                im_cal,
                im_lo,
                im_hi,
            } => vec![
                Col::U32("candidate_id".into(), cid),
                Col::F32(
                    "rt_pred_cal".into(),
                    std::mem::replace(cal, Vec::with_capacity(next)),
                ),
                Col::F32(
                    "rt_lo".into(),
                    std::mem::replace(lo, Vec::with_capacity(next)),
                ),
                Col::F32(
                    "rt_hi".into(),
                    std::mem::replace(hi, Vec::with_capacity(next)),
                ),
                Col::OptF32(
                    "im_pred_cal".into(),
                    std::mem::replace(im_cal, Vec::with_capacity(next)),
                ),
                Col::OptF32(
                    "im_lo".into(),
                    std::mem::replace(im_lo, Vec::with_capacity(next)),
                ),
                Col::OptF32(
                    "im_hi".into(),
                    std::mem::replace(im_hi, Vec::with_capacity(next)),
                ),
            ],
        };
        self.writer.write_cols(cols)
    }

    fn finish(mut self) -> Result<Written> {
        if !self.cid.is_empty() || self.writer.rows() == 0 {
            self.flush()?;
        }
        if self.hash_output {
            self.writer.close_hashed()
        } else {
            Ok(Written {
                rows: self.writer.close()?,
                content_hash: String::new(),
            })
        }
    }
}

#[derive(Clone, Copy)]
struct WindowEvalCtx<'a> {
    fit: &'a RtFit,
    rt_fallback_override: Option<&'a LibraryRangeMap>,
    im_cal: Option<&'a ImCal>,
    comp_beta: Option<&'a [f64]>,
    calibration_available: bool,
    has_comp: bool,
    class_offsets: bool,
    w_rt: Option<f64>,
    comp_cap: f64,
}

#[derive(Clone, Copy)]
struct KeptRow {
    cid: u32,
    rt: (f64, f64, f64),
    im: (Option<f64>, Option<f64>, Option<f64>),
}

struct SubchunkOut {
    cid: Vec<u32>,
    cols: Option<WindowColBufs>,
    kept_rows: Option<Vec<KeptRow>>,
    n_nonfinite_irt: u64,
}

/// Pure per-row window evaluator preserving the exact IEEE-754 operation order (including
/// `pred + shift` when `shift == 0.0` so `-0.0 + 0.0 -> +0.0` stays bit-identical).
type EvaluatedWindowRow = (
    u32,
    (f64, f64, f64),
    (Option<f64>, Option<f64>, Option<f64>),
    bool,
);

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_window_row(
    ctx: WindowEvalCtx<'_>,
    c: u32,
    irt_f32: f32,
    im_k: f64,
    mz_k: f64,
    z_k: i32,
    pform: &str,
) -> EvaluatedWindowRow {
    // A row whose library iRT is not finite has no calibrated RT, which is the
    // documented "search the whole gradient" sentinel rather than an arithmetic
    // accident. The parquet reader maps a null f32 to NaN, so one failed prediction
    // in an imported library reaches here (docs/31 F4).
    let irt_f64 = irt_f32 as f64;
    let usable_irt = irt_f64.is_finite();
    let need_shift = ctx.calibration_available && usable_irt && ctx.has_comp;
    let (shift, basic) = match (need_shift, ctx.class_offsets) {
        (true, true) => {
            let beta = ctx.comp_beta.expect("has_comp implies comp_beta");
            let (f, basic) = composition_features_and_basic(pform, z_k);
            let v: f64 = (0..7).map(|j| f[j] * beta[j]).sum();
            (v.clamp(-ctx.comp_cap, ctx.comp_cap), basic)
        }
        (true, false) => {
            let beta = ctx.comp_beta.expect("has_comp implies comp_beta");
            let f = composition_features(pform, z_k);
            let v: f64 = (0..7).map(|j| f[j] * beta[j]).sum();
            (v.clamp(-ctx.comp_cap, ctx.comp_cap), false)
        }
        (false, true) => (0.0, c_terminal_basic(pform)),
        (false, false) => (0.0, false),
    };
    // Keep `+ shift` even when `shift == 0.0` so `-0.0 + 0.0 -> +0.0` stays bit-identical.
    let calibrated_rt = (ctx.calibration_available && usable_irt).then(|| {
        let pred = match ctx.rt_fallback_override {
            Some(m) => m.slope * irt_f64 + m.intercept,
            None => ctx.fit.predict(irt_f64),
        };
        pred + shift
    });
    let width = calibrated_rt.map(|cal| match &ctx.fit.adaptive {
        Some((rt_min, span, widths)) => {
            let nb = widths.len();
            let frac = ((cal - rt_min) / span).clamp(0.0, 0.999_999);
            widths[(frac * nb as f64) as usize]
        }
        None => ctx
            .w_rt
            .expect("available RT calibration requires a bounded window"),
    });
    let (cal, lo, hi) = match (&ctx.fit.local, calibrated_rt) {
        (Some(lw), Some(c_rt)) => {
            let (l, r) = lw.at(c_rt);
            (c_rt, c_rt - l, c_rt + r)
        }
        _ => candidate_window(calibrated_rt, width),
    };
    // The IM columns: the fit's IM calibration applied to each row's `predicted_im`, at
    // the row's m/z and charge for the CCS conversion; null for a row without a finite,
    // positive 1/K0. Without a calibration they are null, as on every 3D run.
    let im = match ctx.im_cal {
        Some(cal_im) => {
            let pred = (im_k.is_finite() && im_k > 0.0)
                .then(|| cal_im.predict_at_rt(im_k, mz_k, z_k, basic, Some(cal)));
            (
                pred,
                pred.map(|v| v - cal_im.w_im),
                pred.map(|v| v + cal_im.w_im),
            )
        }
        None => (None, None, None),
    };
    (c, (cal, lo, hi), im, !usable_irt)
}

/// Apply `fit` to every row of one library table and write the windows (unless
/// `!opts.write_file`), the `cal.json`, and the windows' report. With `keep_windows`, also
/// return the windows in the form `extract` consumes (see [`RtWindows`]; `None` when the
/// table holds a NaN bound and the file was written; bails when `!opts.write_file`).
#[allow(clippy::too_many_arguments)]
fn write_windows(
    fit: &RtFit,
    p: &ApplyParams,
    lib: &TableFile,
    t0: Instant,
    keep_windows: bool,
    rt_fallback_override: Option<&LibraryRangeMap>,
    opts: WindowWriteOpts,
    parallel_min_rows: usize,
) -> Result<(Written, Option<RtWindows>)> {
    let rt_fallback = rt_fallback_override.or(fit.rt_fallback.as_ref());
    let (calibration_available, slope_val, intercept_val, w_rt, status) = match rt_fallback_override
    {
        Some(m) => (
            true,
            m.slope,
            m.intercept,
            Some(m.half_width),
            FALLBACK_LIBRARY_STATUS,
        ),
        None => (
            fit.calibration_available,
            fit.slope,
            fit.intercept,
            fit.w_rt,
            fit.status.as_str(),
        ),
    };
    let n = lib.nrows;
    let first32 = p
        .precursor_span
        .map(|(first, _)| {
            u32::try_from(first).map_err(|_| anyhow!("row span start {first} does not fit u32"))
        })
        .transpose()?;
    let span_first = p.precursor_span.map_or(0usize, |(f, _)| f);

    let im_cal: Option<&ImCal> = fit.im.as_ref().filter(|_| lib.has_column("predicted_im"));
    let has_im = im_cal.is_some();
    let comp_beta = fit.composition.as_deref();
    let has_comp = comp_beta.is_some();
    let class_offsets = im_cal.is_some_and(|cal| !cal.class_offsets.is_empty());
    let need_charge = has_comp || has_im;
    let need_mz = has_im;
    let need_pform = has_comp || class_offsets;
    let comp_cap = 3.0 * w_rt.unwrap_or(f64::INFINITY);
    let eval_ctx = WindowEvalCtx {
        fit,
        rt_fallback_override,
        im_cal,
        comp_beta,
        calibration_available,
        has_comp,
        class_offsets,
        w_rt,
        comp_cap,
    };

    let mut proj: Vec<&str> = Vec::with_capacity(6);
    proj.push("candidate_id");
    proj.push("predicted_irt");
    if has_im {
        proj.push("predicted_im");
    }
    if need_charge {
        proj.push("charge");
    }
    if need_mz {
        proj.push("precursor_mz");
    }
    if need_pform {
        proj.push("peptidoform");
    }

    let reader = lib.batches(Some(&proj), RUN_WINDOWS_ROW_GROUP_ROWS)?;
    let schema = reader.schema();
    let i_cid = schema.index_of("candidate_id")?;
    let i_irt = schema.index_of("predicted_irt")?;
    let i_im = has_im
        .then(|| schema.index_of("predicted_im"))
        .transpose()?;
    let i_charge = need_charge.then(|| schema.index_of("charge")).transpose()?;
    let i_mz = need_mz
        .then(|| schema.index_of("precursor_mz"))
        .transpose()?;
    let i_pform = need_pform
        .then(|| schema.index_of("peptidoform"))
        .transpose()?;

    let f32_out = p.cfg.run_windows_f32;
    let mut n_nonfinite_irt = 0u64;
    let mut kept = keep_windows.then(|| RtWindowsBuilder::new(n, has_im));
    let mut chunk_writer = opts
        .write_file
        .then(|| WindowChunkWriter::new(p.out_windows, n, f32_out, opts.hash_output));
    let mut row_offset = 0usize;

    for batch in reader {
        let batch = batch?;
        let len = batch.num_rows();
        if len == 0 {
            continue;
        }
        let abs_offset = span_first + row_offset;
        let a_cid = downcast::<UInt32Array>(batch.column(i_cid), "candidate_id", "u32")?;
        require_no_nulls(a_cid, "candidate_id", p.library_precursors, abs_offset)?;
        let a_irt = downcast::<Float32Array>(batch.column(i_irt), "predicted_irt", "f32")?;
        let a_im = i_im
            .map(|idx| downcast::<Float64Array>(batch.column(idx), "predicted_im", "f64"))
            .transpose()?;
        let a_charge = i_charge
            .map(|idx| downcast::<Int32Array>(batch.column(idx), "charge", "i32"))
            .transpose()?;
        if let Some(a) = a_charge {
            require_no_nulls(a, "charge", p.library_precursors, abs_offset)?;
        }
        let a_mz = i_mz
            .map(|idx| downcast::<Float64Array>(batch.column(idx), "precursor_mz", "f64"))
            .transpose()?;
        let a_pform = i_pform
            .map(|idx| downcast::<StringArray>(batch.column(idx), "peptidoform", "utf8"))
            .transpose()?;
        if let Some(a) = a_pform {
            require_no_nulls(a, "peptidoform", p.library_precursors, abs_offset)?;
        }

        let cid_vals = a_cid.values();
        if let Some(f32_start) = first32 {
            let expected_base = u32::try_from(row_offset)
                .ok()
                .and_then(|o| f32_start.checked_add(o))
                .ok_or_else(|| {
                    anyhow!(
                        "{}: row {} overflows u32 candidate_id",
                        p.library_precursors,
                        abs_offset
                    )
                })?;
            if u32::try_from(len - 1)
                .ok()
                .and_then(|d| expected_base.checked_add(d))
                .is_none()
            {
                anyhow::bail!(
                    "{}: row {} overflows u32 candidate_id",
                    p.library_precursors,
                    abs_offset + len - 1
                );
            }
            for (k, &raw) in cid_vals.iter().enumerate() {
                let expected = expected_base + k as u32;
                if raw != expected {
                    anyhow::bail!(
                        "{}: row {} has candidate_id {raw}, expected {}; the library must \
                         carry candidate_id as the contiguous row-aligned range",
                        p.library_precursors,
                        abs_offset + k,
                        expected
                    );
                }
            }
        }

        let irt_nulls = a_irt.null_count() > 0;
        let im_nulls = a_im.is_some_and(|a| a.null_count() > 0);
        let mz_nulls = a_mz.is_some_and(|a| a.null_count() > 0);
        let charge_vals = a_charge.map(|a| a.values());

        if n < parallel_min_rows || len < 2 * PARALLEL_WINDOWS_SUBCHUNK {
            for k in 0..len {
                let c = match first32 {
                    Some(f32_start) => cid_vals[k] - f32_start,
                    None => cid_vals[k],
                };
                let irt_f32 = f32_or_nan(a_irt, irt_nulls, k);
                let im_k = a_im.map_or(f64::NAN, |a| f64_or_nan(a, im_nulls, k));
                let mz_k = a_mz.map_or(f64::NAN, |a| f64_or_nan(a, mz_nulls, k));
                let z_k = charge_vals.map_or(0, |v| v[k]);
                let pform = a_pform.map_or("", |a| a.value(k));
                let (c, rt, im, nonfinite_irt) =
                    eval_window_row(eval_ctx, c, irt_f32, im_k, mz_k, z_k, pform);
                if nonfinite_irt {
                    n_nonfinite_irt += 1;
                }
                if let Some(b) = kept.as_mut() {
                    b.push_full(c, rt, im);
                }
                if let Some(cw) = chunk_writer.as_mut() {
                    cw.push(c, rt, im)?;
                }
            }
        } else {
            let n_sub = len.div_ceil(PARALLEL_WINDOWS_SUBCHUNK);
            let sub_outputs: Vec<SubchunkOut> = (0..n_sub)
                .into_par_iter()
                .map(|sub| {
                    let s = sub * PARALLEL_WINDOWS_SUBCHUNK;
                    let e = (s + PARALLEL_WINDOWS_SUBCHUNK).min(len);
                    let sub_len = e - s;
                    let mut out_cid = opts.write_file.then(|| Vec::with_capacity(sub_len));
                    let mut out_cols = opts
                        .write_file
                        .then(|| WindowColBufs::new(f32_out, sub_len));
                    let need_kept_rows = keep_windows && (!opts.write_file || f32_out);
                    let mut kept_rows = need_kept_rows.then(|| Vec::with_capacity(sub_len));
                    let mut sub_nonfinite = 0u64;
                    for k in s..e {
                        let c = match first32 {
                            Some(f32_start) => cid_vals[k] - f32_start,
                            None => cid_vals[k],
                        };
                        let irt_f32 = f32_or_nan(a_irt, irt_nulls, k);
                        let im_k = a_im.map_or(f64::NAN, |a| f64_or_nan(a, im_nulls, k));
                        let mz_k = a_mz.map_or(f64::NAN, |a| f64_or_nan(a, mz_nulls, k));
                        let z_k = charge_vals.map_or(0, |v| v[k]);
                        let pform = a_pform.map_or("", |a| a.value(k));
                        let (c, rt, im, nonfinite_irt) =
                            eval_window_row(eval_ctx, c, irt_f32, im_k, mz_k, z_k, pform);
                        if nonfinite_irt {
                            sub_nonfinite += 1;
                        }
                        if let Some(cv) = out_cid.as_mut() {
                            cv.push(c);
                        }
                        if let Some(cols) = out_cols.as_mut() {
                            cols.push(rt, im);
                        }
                        if let Some(kr) = kept_rows.as_mut() {
                            kr.push(KeptRow { cid: c, rt, im });
                        }
                    }
                    SubchunkOut {
                        cid: out_cid.unwrap_or_default(),
                        cols: out_cols,
                        kept_rows,
                        n_nonfinite_irt: sub_nonfinite,
                    }
                })
                .collect();

            for sub in sub_outputs {
                n_nonfinite_irt += sub.n_nonfinite_irt;
                if let Some(b) = kept.as_mut() {
                    if let Some(kr) = &sub.kept_rows {
                        for r in kr {
                            b.push_full(r.cid, r.rt, r.im);
                        }
                    } else if let Some(WindowColBufs::F64 {
                        cal,
                        lo,
                        hi,
                        im_cal,
                        im_lo,
                        im_hi,
                    }) = &sub.cols
                    {
                        for (j, &c) in sub.cid.iter().enumerate() {
                            b.push_full(c, (cal[j], lo[j], hi[j]), (im_cal[j], im_lo[j], im_hi[j]));
                        }
                    }
                }
                if let (Some(cw), Some(cols)) = (chunk_writer.as_mut(), &sub.cols) {
                    cw.extend_bufs(&sub.cid, cols)?;
                }
            }
        }
        row_offset += len;
    }
    if row_offset != n {
        anyhow::bail!(
            "{}: streamed {row_offset} rows, expected {n} from footer",
            p.library_precursors
        );
    }
    let windows = match chunk_writer {
        Some(cw) => cw.finish()?,
        None => Written {
            rows: n as u64,
            content_hash: String::new(),
        },
    };
    let rows = windows.rows;

    let method = if !calibration_available {
        "unavailable"
    } else if fit.empirical_curve.is_some() {
        "empirical_pass1"
    } else if rt_fallback.is_some() {
        "library_range"
    } else if fit.use_loess {
        "loess"
    } else {
        "linear"
    };
    let slope_report =
        (calibration_available && fit.empirical_curve.is_none()).then_some(slope_val);
    let intercept_report =
        (calibration_available && fit.empirical_curve.is_none()).then_some(intercept_val);
    let (rt_residual_median_s, rt_residual_abs_median_s, rt_residual_mad_s) = fit.residuals;
    let holdout_sizing = &fit.holdout_sizing;
    let holdout_frac = fit.holdout_frac;
    let n_train = fit.n_train;

    // cal.json
    let mut cal_json = json!({
            "method": method,
            "slope": slope_report,
            "intercept": intercept_report,
            "w_rt": w_rt,
            "p_rt": p.cfg.p_rt,
            "multiplier": p.cfg.rt_window_multiplier,
            "n_train": n_train,
            "calibration_status": status,
            // Window sizing provenance. "holdout" means w_rt came from held-out
            // residuals; "holdout_fallback_in_sample" means it was requested but
            // an anchor-count guard fell back; "in_sample" is the historical
            // behavior. The holdout_* fields are null unless sizing ran held-out.
            "w_rt_sizing": match (holdout_sizing, holdout_frac > 0.0) {
                (Some(_), _) => "holdout",
                (None, true) => "holdout_fallback_in_sample",
                (None, false) => "in_sample",
            },
            "window_holdout_frac": holdout_frac,
            "n_sizing_train": holdout_sizing.as_ref().map(|h| h.n_sizing_train),
            "n_holdout": holdout_sizing.as_ref().map(|h| h.n_holdout),
            "holdout_resid_p_rt_s": holdout_sizing.as_ref().map(|h| h.resid_p_rt_s),
            "holdout_resid_abs_median_s": holdout_sizing.as_ref().map(|h| h.resid_abs_median_s),
            // Calibration-quality diagnostics (post-fit RT residuals, seconds).
            "rt_residual_median_s": rt_residual_median_s,
            "rt_residual_abs_median_s": rt_residual_abs_median_s,
            "rt_residual_mad_s": rt_residual_mad_s,
            "local_window_anchors": p.cfg.local_window_anchors,
            "local_window": fit.local.as_ref().map(|lw| json!({
                "multiplier": p.cfg.local_window_multiplier,
                "max_left_s": lw.left.iter().cloned().fold(0.0, f64::max),
                "max_right_s": lw.right.iter().cloned().fold(0.0, f64::max),
                "grid_rt": lw.grid,
                "left_s": lw.left,
                "right_s": lw.right,
            })),
    });
    // The ion-mobility calibration, on a run whose seed carries 1/K0 only (null fields when
    // it could not be fitted), so a 3D `cal.json` is unchanged. `w_im` is sized on held-out
    // anchors unless `w_im_sizing` says otherwise; the in-sample residual is a fit
    // diagnostic only (docs/08_rt_im_train.md section 4).
    if fit.n_rt_outliers_removed > 0 {
        cal_json["n_rt_outliers_removed"] = json!(fit.n_rt_outliers_removed);
    }
    // Only under `fallback_windows = library` on a run without anchors, so every other
    // `cal.json` is unchanged.
    if let Some(m) = rt_fallback {
        cal_json["rt_fallback"] = json!({
            "mode": "library",
            "fallback_windows": p.cfg.fallback_windows.as_str(),
            "irt_p01": m.irt.0,
            "irt_p99": m.irt.1,
            "rt_p01_s": m.rt.0,
            "rt_p99_s": m.rt.1,
            "gradient_fraction": p.cfg.fallback_rt_gradient_fraction,
            "half_width_s": m.half_width,
        });
    }
    if let Some(info) = &fit.empirical_rt_info {
        cal_json["empirical_pass1"] = json!(info);
    }
    let im = fit.im.as_ref();
    if fit.im_reported {
        let im_fields = json!({
            "im_method": match im {
                Some(c) if c.sizing == IM_FALLBACK_SIZING => "library_uncalibrated",
                Some(_) => "per_charge_linear_ccs",
                None => "unavailable",
            },
            "im_n_train": im.map(|c| c.n_train),
            "im_global": im.map(|c| json!({"a": c.coefs.0 .0, "b": c.coefs.0 .1})),
            "im_per_charge": im.map(|c| c.coefs.1.iter()
                .map(|(z, (a, b, n))| (z.to_string(), json!({"a": a, "b": b, "n": n})))
                .collect::<serde_json::Map<_, _>>()),
            "w_im": im.map(|c| c.w_im),
            "w_im_sizing": im.map(|c| c.sizing),
            "p_im": p.cfg.p_im,
            "im_window_multiplier": p.cfg.im_window_multiplier,
            "im_window_min": p.cfg.im_window_min,
            "im_holdout_frac": IM_HOLDOUT_FRAC,
            "im_n_holdout": im.map(|c| c.n_holdout),
            "im_holdout_resid_abs_median": im.and_then(|c| c.holdout_abs_median),
            "im_holdout_resid_p_im": im.and_then(|c| c.holdout_p_im),
            "im_in_sample_resid_abs_median": im.map(|c| c.in_sample_abs_median),
        });
        if let (Some(obj), serde_json::Value::Object(extra)) = (cal_json.as_object_mut(), im_fields)
        {
            obj.extend(extra);
        }
        // The decoy-corrected seed sizing (the default), on a run with an IM calibration only,
        // so a 3D cal.json is unchanged.
        if let Some(e) = im.and_then(|c| c.seed.as_ref()) {
            cal_json["im_window_sizing"] = json!({
                "mode": "seed_decoy_corrected",
                "q_max": p.cfg.im_window_sizing_q,
                "seed_targets": e.n_targets,
                "seed_decoys": e.n_decoys,
                "decoy_corrected_p_im": e.p_im_residual,
                "applied": e.applied,
            });
        }
        // The class offsets, under the key only, so every other cal.json is unchanged.
        if let (true, Some(c)) = (p.cfg.im_class_offset, im) {
            cal_json["im_class_offset"] = json!({
                "q_max": p.cfg.im_window_sizing_q,
                "min_true": IM_CLASS_MIN_TRUE,
                "classes": c.class_offsets.iter().map(|((z, basic), o)| json!({
                    "charge": z,
                    "c_terminal": if *basic { "K/R" } else { "other" },
                    "offset": o.offset,
                    "seed_targets": o.n_targets,
                    "seed_decoys": o.n_decoys,
                    "anchors": o.n_anchors,
                })).collect::<Vec<_>>(),
            });
        }
        // Where the ion-mobility anchors came from, when not the seed.
        if let Some(t) = p.im_psms {
            cal_json["im_anchor_source"] = json!({"source": "bootstrap_search", "table": t});
        }
        // The second pass's floor on `w_im` and where it came from.
        if let Some(f) = &p.im_window_floor {
            cal_json["im_window_floor"] = json!({
                "floor": p.cfg.im_window_min,
                "configured": f.configured,
                "first_pass_w_im": f.first_pass_w_im,
                "source": f.source,
            });
            // The second pass's rule: `floor` is what the fitted width was raised to.
            if let (true, Some(c)) = (f.fragment_width, im) {
                cal_json["im_window_floor"]["rule"] = json!("fragment_width");
                cal_json["im_window_floor"]["frag_im_half_width"] = json!(FRAG_IM_HALF_WIDTH);
                cal_json["im_window_floor"]["fitted_w_im"] = json!(c.fitted_w_im);
                cal_json["im_window_floor"]["floor"] = json!(c.fitted_w_im.map(|_| c.w_im));
            }
        }
    }
    mumdia_io::json::write_json(p.out_cal, &cal_json)?;

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("n_train".to_string(), json!(n_train));
    stats.insert("w_rt".to_string(), json!(w_rt));
    stats.insert("calibration_status".to_string(), json!(status));
    if fit.im_reported {
        stats.insert("im_n_train".to_string(), json!(im.map(|c| c.n_train)));
        stats.insert("w_im".to_string(), json!(im.map(|c| c.w_im)));
    }
    stats.insert(
        "candidates_without_finite_irt".to_string(),
        json!(n_nonfinite_irt),
    );
    if opts.write_file {
        let report = ArtifactReport {
            logical_name: artifact::RUN_WINDOWS.0.to_string(),
            schema_name: artifact::RUN_WINDOWS.0.to_string(),
            schema_version: artifact::run_windows(p.cfg.run_windows_f32).1,
            stage: "rt-im-train".to_string(),
            rows,
            // Computed while the table was written (empty when unhashed).
            content_hash: windows.content_hash.clone(),
            params: json!({"q_train": p.cfg.q_train, "p_rt": p.cfg.p_rt, "method": format!("{:?}", p.cfg.calibration_method)}),
            stats,
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(p.out_windows)?;
    }

    if n_nonfinite_irt > 0 {
        tracing::warn!(
            candidates = n_nonfinite_irt,
            of = rows,
            "rt-im-train: these candidates have no finite library iRT, so they get the \
             unbounded RT window rather than a calibrated one; a null predicted_irt reads \
             as NaN (docs/31 F4)"
        );
    }
    info!(
        rows,
        w_rt = ?w_rt,
        status,
        without_finite_irt = n_nonfinite_irt,
        elapsed_ms = elapsed,
        "rt-im-train: done"
    );
    if !opts.write_file && kept.as_ref().is_some_and(|b| b.poisoned) {
        anyhow::bail!("run_windows has a NaN RT or 1/K0 bound");
    }
    Ok((
        windows,
        kept.and_then(|b| b.finish(p.library_precursors, p.out_windows))
            .map(|w| RtWindows {
                library_fallback: rt_fallback.is_some(),
                ..w
            }),
    ))
}

fn seed_cterm_basic(table: &TableFile) -> Result<Vec<bool>> {
    let mut out = Vec::with_capacity(table.nrows);
    let mut row_offset = 0usize;
    for batch in table.batches(Some(&["peptidoform"]), WRITE_TABLE_CHUNK_ROWS)? {
        let batch = batch?;
        let a = downcast::<StringArray>(batch.column(0), "peptidoform", "utf8")?;
        require_no_nulls(a, "peptidoform", table.path(), row_offset)?;
        for k in 0..a.len() {
            out.push(c_terminal_basic(a.value(k)));
        }
        row_offset += a.len();
    }
    Ok(out)
}

/// The ion-mobility calibration from the confident target rows of a seed with
/// `observed_im` (`src` holds the columns `fit_anchors` decoded): each anchor's observed
/// 1/K0 from the seed, its `predicted_im` from `lib_anchors`. The
/// confident cut is `cfg.q_train` and, when given, the seed's own cut `im_anchor_q`
/// (`RtImTrainParams::im_anchor_q`), so a relaxed `anchor_q_ladder` cut adds RT anchors but
/// no IM anchors. The seed holds one row per candidate,
/// and 1/K0 depends on charge where RT does not, so the anchors are per candidate, not per
/// base peptide. `None`, with a warning, when there is nothing to calibrate.
fn im_from_seed(
    src: &ImSeedCols<'_>,
    cfg: &RtImTrainConfig,
    anchor_irt_from_seed: bool,
    lib_has_im: bool,
    lib_anchors: &LibAnchorTable,
    im_anchor_q: Option<f64>,
) -> Result<Option<ImCal>> {
    if anchor_irt_from_seed {
        warn!(
            "rt-im-train: the anchors take their iRT from the seed, so no library row is \
             joined for their predicted 1/K0; ion mobility is not calibrated and the IM \
             windows are null"
        );
        return Ok(None);
    }
    if !lib_has_im {
        warn!(
            "rt-im-train: the seed carries observed 1/K0 but the library has no predicted_im; \
             ion mobility is not calibrated and the IM windows are null"
        );
        return Ok(None);
    }
    let s_obs = src
        .obs_im
        .as_deref()
        .expect("obs_im decoded when lib_has_im");
    let s_mz = src.table.f64("precursor_mz")?;
    let s_z = src.table.i32("charge")?;
    let mut anchors: Vec<ImAnchor> = Vec::new();
    for i in 0..src.table.nrows {
        if !src.q[i].is_finite()
            || src.q[i] >= cfg.q_train
            || im_anchor_q.is_some_and(|c| src.q[i] > c)
            || Some(src.label_ids[i]) != src.target_id
        {
            continue;
        }
        let obs = s_obs[i];
        if !(obs.is_finite() && obs > 0.0) {
            continue;
        }
        let Some(pred) = lib_anchors.im(src.cid[i]) else {
            continue;
        };
        if pred.is_finite() && pred > 0.0 {
            anchors.push(ImAnchor {
                cid: src.cid[i],
                base_peptide_id: src.base[i],
                charge: s_z[i],
                mz: s_mz[i],
                pred_im: pred,
                obs_im: obs,
            });
        }
    }
    // A fixed order before any fit or reduction.
    anchors.sort_by_key(|a| a.cid);
    let mut fit = fit_im(&anchors, cfg);
    // `im_class_offset`: the C-terminus class of every seed row, and the offset of each
    // (charge, class) from the seed PSMs up to the sizing cut, targets and decoys.
    let s_cterm: Option<Vec<bool>> = if cfg.im_class_offset && fit.is_some() {
        if src.table.has_column("peptidoform") {
            Some(seed_cterm_basic(src.table)?)
        } else {
            warn!(
                "rt-im-train: rt_im_train.im_class_offset is on, but the seed table has no \
                 peptidoform column; the 1/K0 calibration keeps the per-charge line"
            );
            None
        }
    } else {
        None
    };
    if let (Some(c), Some(cterm)) = (fit.as_mut(), s_cterm.as_deref()) {
        // Per class: the signed residuals of its targets and of its decoys, and how many of
        // its targets are anchors of the line.
        type ClassRows = (Vec<f64>, Vec<f64>, usize);
        let mut by_class: std::collections::BTreeMap<(i32, bool), ClassRows> = Default::default();
        for i in 0..src.table.nrows {
            if !(src.q[i].is_finite() && src.q[i] <= cfg.im_window_sizing_q) {
                continue;
            }
            let obs = s_obs[i];
            if !(obs.is_finite() && obs > 0.0) {
                continue;
            }
            let Some(pred) = lib_anchors.im(src.cid[i]) else {
                continue;
            };
            if !(pred.is_finite() && pred > 0.0) {
                continue;
            }
            let r = obs - im_predict(&c.coefs, pred, s_mz[i], s_z[i]);
            let e = by_class.entry((s_z[i], cterm[i])).or_default();
            if Some(src.label_ids[i]) == src.decoy_id {
                e.1.push(r);
            } else {
                e.0.push(r);
                // The anchor rule of the loop above.
                if src.q[i] < cfg.q_train && !im_anchor_q.is_some_and(|cut| src.q[i] > cut) {
                    e.2 += 1;
                }
            }
        }
        for ((z, basic), (mut t, mut d, n_anchors)) in by_class {
            let (n_t, n_d) = (t.len(), d.len());
            // A class the line already rests on needs no offset, and moving it would only add
            // the noise of a second estimate. A class whose seed hits are mostly false gives no
            // offset worth trusting. Otherwise the offset is a quantile of observed residuals,
            // so it stays inside what the class's own seed hits show.
            let covered = n_anchors >= cfg.im_min_anchors_per_charge;
            let mostly_false = 2 * n_d > n_t;
            let est = if covered || mostly_false {
                None
            } else {
                decoy_corrected_quantile(&mut t, &mut d, 0.5, IM_CLASS_MIN_TRUE)
            };
            info!(
                charge = z,
                c_terminal_basic = basic,
                seed_targets = n_t,
                seed_decoys = n_d,
                anchors = n_anchors,
                offset = est,
                "rt-im-train: 1/K0 class offset (rt_im_train.im_class_offset)"
            );
            if let Some(offset) = est {
                c.class_offsets.insert(
                    (z, basic),
                    ImClassOffset {
                        offset,
                        n_targets: n_t,
                        n_decoys: n_d,
                        n_anchors,
                    },
                );
            }
        }
    }
    if let (Some(c), mumdia_core::config::ImWindowSizing::SeedDecoyCorrected) =
        (fit.as_mut(), cfg.im_window_sizing)
    {
        // Every seed PSM up to the cut, targets and decoys, against this calibration.
        let (mut t, mut d) = (Vec::new(), Vec::new());
        for i in 0..src.table.nrows {
            if !(src.q[i].is_finite() && src.q[i] <= cfg.im_window_sizing_q) {
                continue;
            }
            let obs = s_obs[i];
            if !(obs.is_finite() && obs > 0.0) {
                continue;
            }
            let Some(pred) = lib_anchors.im(src.cid[i]) else {
                continue;
            };
            if !(pred.is_finite() && pred > 0.0) {
                continue;
            }
            let basic = s_cterm.as_deref().is_some_and(|ct| ct[i]);
            let r = (obs - c.predict(pred, s_mz[i], s_z[i], basic)).abs();
            if Some(src.label_ids[i]) == src.decoy_id {
                d.push(r);
            } else {
                t.push(r);
            }
        }
        let (n_t, n_d) = (t.len(), d.len());
        // No decoy with a 1/K0: the seed was written without `observed_im_q` (an older
        // engine, or `search-seed` under `anchors`), so only its confident targets carry
        // one and there is nothing to correct against.
        let est = if n_d == 0 {
            warn!(
                seed_targets = n_t,
                "rt-im-train: no seed decoy carries an observed 1/K0, so the seed was not written for the decoy-corrected 1/K0 window; keeping the anchors' w_im"
            );
            None
        } else {
            decoy_corrected_quantile(&mut t, &mut d, cfg.p_im, SEED_SIZING_MIN_TRUE)
        };
        let sized = est.map(|e| (e * cfg.im_window_multiplier).max(cfg.im_window_min));
        let applied = sized.is_some_and(|w| w > c.w_im);
        info!(
            seed_targets = n_t,
            seed_decoys = n_d,
            q_max = cfg.im_window_sizing_q,
            decoy_corrected_p_im = est,
            anchors_w_im = c.w_im,
            applied,
            "rt-im-train: 1/K0 window from every seed PSM, decoy-corrected (rt_im_train.im_window_sizing = seed_decoy_corrected)"
        );
        if est.is_none() && n_d > 0 {
            warn!(
                seed_targets = n_t,
                seed_decoys = n_d,
                min_true = SEED_SIZING_MIN_TRUE,
                "rt-im-train: too few seed targets above the decoys for the decoy-corrected 1/K0 window; keeping the anchors' w_im"
            );
        }
        c.seed = Some(SeedImEstimate {
            p_im_residual: est,
            n_targets: n_t,
            n_decoys: n_d,
            applied,
        });
        if applied {
            c.w_im = sized.unwrap();
            c.sizing = "seed_decoy_corrected";
        }
    }
    match &fit {
        Some(c) => info!(
            n_anchors = c.n_train,
            w_im = c.w_im,
            sizing = c.sizing,
            "rt-im-train: ion-mobility calibration"
        ),
        None => warn!(
            n_anchors = anchors.len(),
            min_anchors = cfg.min_seed_for_calibration,
            "rt-im-train: too few ion-mobility anchors; ion mobility is not calibrated and \
             the IM windows are null"
        ),
    }
    Ok(fit)
}

/// Fewest true hits (targets minus decoys) the decoy-corrected 1/K0 window is taken from.
const SEED_SIZING_MIN_TRUE: usize = 100;

/// Fewest true hits (targets minus decoys) of a (charge, C-terminus class) for its 1/K0 offset
/// (`rt_im_train.im_class_offset`); a class with fewer keeps the per-charge line. So does a
/// class with `im_min_anchors_per_charge` anchors or more, and one with more than half as many
/// decoys as targets.
const IM_CLASS_MIN_TRUE: usize = 20;

/// The 1/K0 offset of one (charge, C-terminus class) under `rt_im_train.im_class_offset`: the
/// decoy-corrected median of observed minus calibrated 1/K0 over the seed PSMs it was read
/// from.
#[derive(Clone, Debug)]
struct ImClassOffset {
    offset: f64,
    n_targets: usize,
    n_decoys: usize,
    /// The class's anchors of the per-charge line: fewer than `im_min_anchors_per_charge`,
    /// or the class would have taken no offset.
    n_anchors: usize,
}

/// The decoy-corrected sizing of `rt_im_train.im_window_sizing = "seed_decoy_corrected"`,
/// for `cal.json`.
#[derive(Clone, Debug)]
struct SeedImEstimate {
    /// The `p_im` percentile of the true hits' |observed - calibrated| 1/K0.
    p_im_residual: Option<f64>,
    n_targets: usize,
    n_decoys: usize,
    /// Whether it widened `w_im` (it never narrows the anchors' window).
    applied: bool,
}

/// The `q` quantile of the TRUE hits among `targets` and `decoys` residuals: the smallest
/// target residual `x` at which `(T(<= x) - D(<= x)) / (T - D)`, made non-decreasing, reaches
/// `q`. A false target is distributed as a decoy, so the difference of the two cumulative
/// counts is the true hits' cumulative count. `None` when `T - D < min_true`. Both inputs are
/// sorted in place; the result depends on the values only, not their order.
fn decoy_corrected_quantile(
    targets: &mut [f64],
    decoys: &mut [f64],
    q: f64,
    min_true: usize,
) -> Option<f64> {
    if targets.len() < decoys.len() + min_true {
        return None;
    }
    targets.sort_by(f64::total_cmp);
    decoys.sort_by(f64::total_cmp);
    let n_true = (targets.len() - decoys.len()) as f64;
    let (mut j, mut best) = (0usize, 0.0f64);
    for (k, &x) in targets.iter().enumerate() {
        // Count every target at the same value before reading the fraction.
        if k + 1 < targets.len() && targets[k + 1] == x {
            continue;
        }
        while j < decoys.len() && decoys[j] <= x {
            j += 1;
        }
        best = best.max((k + 1) as f64 - j as f64);
        if best / n_true >= q {
            return Some(x);
        }
    }
    targets.last().copied()
}

/// One ion-mobility calibration anchor: a confident target seed PSM with an observed and a
/// library-predicted 1/K0.
#[derive(Clone, Debug)]
struct ImAnchor {
    cid: u32,
    base_peptide_id: u32,
    charge: i32,
    mz: f64,
    pred_im: f64,
    obs_im: f64,
}

/// `(global (a, b), per charge (a, b, n))` of `obs_ccs = a + b * pred_ccs`.
type ImCoefs = (
    (f64, f64),
    std::collections::BTreeMap<i32, (f64, f64, usize)>,
);

/// A fitted per-run ion-mobility calibration: `obs_ccs = a + b * pred_ccs`, per charge where
/// that charge has `im_min_anchors_per_charge` anchors, else the global fit, and the
/// half-window `w_im` around it.
struct ImCal {
    coefs: ImCoefs,
    /// `rt_im_train.im_class_offset`: the offset of each `(charge, C-terminal K/R)` class on
    /// the calibrated 1/K0. Empty with the key off, so every prediction is the line's.
    class_offsets: std::collections::BTreeMap<(i32, bool), ImClassOffset>,
    w_im: f64,
    /// The width fitted on this pass's anchors, where the second pass's fragment-width rule
    /// replaced it in `w_im` ([`fragment_width_w_im`]); `None` everywhere else.
    fitted_w_im: Option<f64>,
    /// The decoy-corrected seed sizing, when configured.
    seed: Option<SeedImEstimate>,
    /// `holdout`, or `holdout_fallback_in_sample` (the `w_rt_sizing` vocabulary).
    sizing: &'static str,
    n_train: usize,
    n_holdout: usize,
    holdout_abs_median: Option<f64>,
    holdout_p_im: Option<f64>,
    in_sample_abs_median: f64,
    empirical: Option<crate::stages::second_pass::EmpiricalRunIm>,
}

impl ImCal {
    /// The 1/K0 window of `fallback_windows = library`: the identity map (`obs_ccs =
    /// pred_ccs`) with a half-width of `w_im`.
    fn library_fallback(w_im: f64) -> ImCal {
        ImCal {
            coefs: ((0.0, 1.0), Default::default()),
            class_offsets: Default::default(),
            w_im,
            fitted_w_im: None,
            seed: None,
            sizing: IM_FALLBACK_SIZING,
            n_train: 0,
            n_holdout: 0,
            holdout_abs_median: None,
            holdout_p_im: None,
            in_sample_abs_median: f64::NAN,
            empirical: None,
        }
    }

    fn from_empirical(ei: crate::stages::second_pass::EmpiricalRunIm) -> ImCal {
        let w_im = ei.w_im;
        let n_train = ei.n_anchors;
        let med = ei.sigma_mad_im / 1.4826;
        ImCal {
            coefs: ((0.0, 1.0), Default::default()),
            class_offsets: Default::default(),
            w_im,
            fitted_w_im: None,
            seed: None,
            sizing: "empirical_pass1",
            n_train,
            n_holdout: 0,
            holdout_abs_median: None,
            holdout_p_im: None,
            in_sample_abs_median: med,
            empirical: Some(ei),
        }
    }

    /// The calibrated 1/K0 of a library 1/K0 at a precursor m/z and charge: the per-charge
    /// line, plus the offset of the precursor's class when `im_class_offset` fitted one.
    fn predict(&self, pred_im: f64, mz: f64, charge: i32, c_terminal_basic: bool) -> f64 {
        let line = im_predict(&self.coefs, pred_im, mz, charge);
        match self.class_offsets.get(&(charge, c_terminal_basic)) {
            Some(o) => line + o.offset,
            None => line,
        }
    }

    fn predict_at_rt(
        &self,
        pred_im: f64,
        mz: f64,
        charge: i32,
        c_terminal_basic: bool,
        run_rt: Option<f64>,
    ) -> f64 {
        if let Some(ei) = &self.empirical {
            ei.predict(pred_im, run_rt)
        } else {
            self.predict(pred_im, mz, charge, c_terminal_basic)
        }
    }
}

fn im_predict(coefs: &ImCoefs, pred_im: f64, mz: f64, charge: i32) -> f64 {
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    let (a, b) = coefs.1.get(&charge).map(|c| (c.0, c.1)).unwrap_or(coefs.0);
    ccs_to_im(a + b * im_to_ccs(pred_im, mz, charge), mz, charge)
}

/// Fewest anchors [`robust_line`] reweights; with fewer the line is ordinary least squares,
/// because a robust scale from a handful of residuals is itself noise.
const ROBUST_LINE_MIN_POINTS: usize = 20;
/// Tukey's bisquare tuning constant in robust standard deviations: 95% of least squares'
/// efficiency on Gaussian residuals, no weight at all beyond it.
const BISQUARE_C: f64 = 4.685;

/// The line `y = slope * x + intercept` by iteratively reweighted least squares with
/// Tukey's bisquare weights on a MAD scale, started from the least-squares line.
///
/// The 1/K0 anchors are seed PSMs at a q cut, and `relax_im_mass_anchors` takes that cut up
/// to 0.05: one anchor in twenty is then a false match whose observed 1/K0 is another ion's,
/// anywhere in the mobility range. Least squares gives each of them full weight and they
/// tilt the map, per charge most where a charge has few anchors; here an anchor more than
/// [`BISQUARE_C`] robust standard deviations off the line has none. On clean anchors the
/// weights are near 1 and the line is the least-squares one to within its own error.
///
/// Deterministic: the points are summed in the order given and the iteration count is
/// bounded. The least-squares line is kept below [`ROBUST_LINE_MIN_POINTS`] points, when
/// the residual scale is zero or not finite (more than half the points on the line), and
/// if the reweighted system becomes degenerate.
fn robust_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let (mut slope, mut intercept) = linear_fit(x, y);
    if x.len() < ROBUST_LINE_MIN_POINTS {
        return (slope, intercept);
    }
    for _ in 0..30 {
        let abs: Vec<f64> = x
            .iter()
            .zip(y)
            .map(|(x, y)| (y - (slope * x + intercept)).abs())
            .collect();
        let scale = MAD_TO_SIGMA * percentile(&abs, 0.5);
        if !(scale.is_finite() && scale > 0.0) {
            break;
        }
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for ((&xi, &yi), &r) in x.iter().zip(y).zip(&abs) {
            let u = r / (BISQUARE_C * scale);
            if u < 1.0 {
                let w = (1.0 - u * u).powi(2);
                sw += w;
                sx += w * xi;
                sy += w * yi;
                sxx += w * xi * xi;
                sxy += w * xi * yi;
            }
        }
        let denom = sw * sxx - sx * sx;
        // Relative, unlike `linear_fit`: the weights are not integers, so equal x leave a
        // rounding residue rather than an exact zero.
        if !(denom.is_finite() && denom.abs() > 1e-9 * (sw * sxx).abs()) {
            break;
        }
        let b = (sw * sxy - sx * sy) / denom;
        let a = (sy - b * sx) / sw;
        let moved = |new: f64, old: f64| (new - old).abs() > 1e-10 * old.abs().max(1.0);
        let done = !moved(b, slope) && !moved(a, intercept);
        (slope, intercept) = (b, a);
        if done {
            break;
        }
    }
    (slope, intercept)
}

/// Robust `obs_ccs = a + b * pred_ccs` ([`robust_line`]), globally and per charge. The
/// anchors are in a fixed order (sorted by candidate id) and the per-charge map is ordered,
/// so the fit is deterministic.
fn fit_im_coefs(anchors: &[&ImAnchor], min_per_charge: usize) -> ImCoefs {
    use mumdia_core::constants::im_to_ccs;
    let ccs = |a: &ImAnchor| {
        (
            im_to_ccs(a.pred_im, a.mz, a.charge),
            im_to_ccs(a.obs_im, a.mz, a.charge),
        )
    };
    let (x, y): (Vec<f64>, Vec<f64>) = anchors.iter().map(|a| ccs(a)).unzip();
    let (b, a) = robust_line(&x, &y);
    let mut by_z: std::collections::BTreeMap<i32, (Vec<f64>, Vec<f64>)> = Default::default();
    for an in anchors {
        let (px, py) = ccs(an);
        let e = by_z.entry(an.charge).or_default();
        e.0.push(px);
        e.1.push(py);
    }
    let per_charge = by_z
        .into_iter()
        .filter(|(_, (xs, _))| xs.len() >= min_per_charge.max(2))
        .map(|(z, (xs, ys))| {
            let (bz, az) = robust_line(&xs, &ys);
            (z, (az, bz, xs.len()))
        })
        .collect();
    ((a, b), per_charge)
}

/// Fit the ion-mobility calibration on every anchor and size `w_im` from the anchors held
/// out of a refit ([`is_holdout`] on the base peptide at [`IM_HOLDOUT_FRAC`], as the RT
/// holdout splits). `None` below `min_seed_for_calibration` anchors: no IM window is safer
/// than one from a handful of points, and a null window means "do not gate". Too few
/// anchors on one side of the split size `w_im` in-sample, with a warning.
fn fit_im(anchors: &[ImAnchor], cfg: &RtImTrainConfig) -> Option<ImCal> {
    if anchors.len() < cfg.min_seed_for_calibration.max(2) {
        return None;
    }
    let all: Vec<&ImAnchor> = anchors.iter().collect();
    let coefs = fit_im_coefs(&all, cfg.im_min_anchors_per_charge);
    let resid = |c: &ImCoefs, set: &[&ImAnchor]| -> Vec<f64> {
        set.iter()
            .map(|a| (a.obs_im - im_predict(c, a.pred_im, a.mz, a.charge)).abs())
            .collect()
    };
    let in_sample = resid(&coefs, &all);
    let (train, held): (Vec<&ImAnchor>, Vec<&ImAnchor>) = all
        .iter()
        .partition(|a| !is_holdout(a.base_peptide_id, IM_HOLDOUT_FRAC));
    let (p_resid, sizing, holdout) = if held.len() >= MIN_HOLDOUT_ANCHORS
        && train.len() >= cfg.min_seed_for_calibration.max(2)
    {
        let r = resid(&fit_im_coefs(&train, cfg.im_min_anchors_per_charge), &held);
        let pr = percentile(&r, cfg.p_im);
        (pr, "holdout", Some((percentile(&r, 0.5), pr)))
    } else {
        warn!(
            n_holdout = held.len(),
            n_sizing_train = train.len(),
            "rt-im-train: too few ion-mobility anchors on one side of the holdout split; \
             sizing w_im in-sample"
        );
        (
            percentile(&in_sample, cfg.p_im),
            "holdout_fallback_in_sample",
            None,
        )
    };
    Some(ImCal {
        coefs,
        class_offsets: Default::default(),
        w_im: (p_resid * cfg.im_window_multiplier).max(cfg.im_window_min),
        fitted_w_im: None,
        seed: None,
        sizing,
        n_train: anchors.len(),
        n_holdout: held.len(),
        holdout_abs_median: holdout.map(|h| h.0),
        holdout_p_im: holdout.map(|h| h.1),
        in_sample_abs_median: percentile(&in_sample, 0.5),
        empirical: None,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use mumdia_core::constants::{ccs_to_im, im_to_ccs};
    use mumdia_io::table::write_table;
    use std::sync::Arc;

    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mumdia_rt_im_train_stream_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn path_in(dir: &std::path::Path, name: &str) -> String {
        dir.join(name).to_str().unwrap().to_string()
    }

    fn rt_bits(w: &RtWindows) -> Vec<(u64, u64, u64)> {
        (0..w.len())
            .map(|c| {
                let (lo, hi) = w.rt_bounds(c);
                (w.rt_cal_at(c).to_bits(), lo.to_bits(), hi.to_bits())
            })
            .collect()
    }

    #[allow(clippy::type_complexity)]
    fn im_bits(w: &RtWindows) -> Option<Vec<(u32, u32, Option<u64>)>> {
        if !w.has_im() {
            return None;
        }
        Some(
            (0..w.len())
                .map(|c| {
                    let (lo, hi) = w.im_bounds(c).expect("has_im");
                    (lo.to_bits(), hi.to_bits(), w.im_cal(c).map(f64::to_bits))
                })
                .collect(),
        )
    }

    fn write_chunked_rg(path: &str, rg_rows: usize, cols: Vec<Col>) {
        let nrows = cols.first().map_or(0, Col::len);
        let mut w = TableWriter::new(path).with_row_group_rows(rg_rows);
        if nrows == 0 {
            w.write_cols(cols).unwrap();
        } else {
            let slice_col = |c: &Col, s: usize, e: usize| -> Col {
                match c {
                    Col::U32(n, v) => Col::U32(n.clone(), v[s..e].to_vec()),
                    Col::I32(n, v) => Col::I32(n.clone(), v[s..e].to_vec()),
                    Col::F32(n, v) => Col::F32(n.clone(), v[s..e].to_vec()),
                    Col::F64(n, v) => Col::F64(n.clone(), v[s..e].to_vec()),
                    Col::OptF32(n, v) => Col::OptF32(n.clone(), v[s..e].to_vec()),
                    Col::OptF64(n, v) => Col::OptF64(n.clone(), v[s..e].to_vec()),
                    Col::OptI32(n, v) => Col::OptI32(n.clone(), v[s..e].to_vec()),
                    Col::Str(n, v) => Col::Str(n.clone(), v[s..e].to_vec()),
                    Col::OptStr(n, v) => Col::OptStr(n.clone(), v[s..e].to_vec()),
                    _ => panic!("unexpected col variant in test helper"),
                }
            };
            let mut s = 0usize;
            while s < nrows {
                let e = (s + rg_rows).min(nrows);
                w.write_cols(cols.iter().map(|c| slice_col(c, s, e)).collect())
                    .unwrap();
                s = e;
            }
        }
        w.close().unwrap();
    }

    #[test]
    fn composition_features_and_basic_matches_separate_passes() {
        let cases = [
            "",
            "DECOY_",
            "DECOY_PEPTIDEK",
            "DECOY_KEDITPEL",
            "DECOY_A",
            "DECOY_[Acetyl]PEPTIDEK",
            "[Acetyl]PEPTIDEK[Amidated]",
            "(UniMod:1)M(UniMod:35)PEPTM[Oxidation]R(UniMod:4)",
            "M(UniMod:351)PEPTM(UniMod:354)K",
            "K[Oxidation]R(UniMod:35)H[Phospho]H",
            "AAA",
            "[Acetyl]",
            "PEPTM[Oxidation]",
            "KRPEPTIDEL",
        ];
        for p in cases {
            for z in 1..=5 {
                assert_eq!(
                    composition_features_and_basic(p, z),
                    (composition_features(p, z), c_terminal_basic(p)),
                    "peptidoform={p:?} charge={z}"
                );
            }
        }
    }

    #[test]
    fn p01_p99_f32_stream_is_bit_identical_to_reference_sort() {
        let dir = test_dir("p01_p99");
        // Verify exact IEEE-754 ordering bijection across all finite categories.
        let ordered = [
            -f32::MAX,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0f32,
            0.0f32,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
        ];
        for w in ordered.windows(2) {
            assert!(
                f32_to_ord_u32(w[0]) < f32_to_ord_u32(w[1]),
                "{:?} vs {:?}",
                w[0].to_bits(),
                w[1].to_bits()
            );
        }
        for v in ordered {
            assert_eq!(ord_u32_to_f32(f32_to_ord_u32(v)).to_bits(), v.to_bits());
        }

        let seed_rt: Vec<f64> = (0..500).map(|i| 100.0 + i as f64 * 1.5).collect();
        let tight: Vec<Option<f32>> = (0..250)
            .map(|i| Some(f32::from_bits(10.0f32.to_bits() + i as u32)))
            .collect();
        let mut mixed: Vec<Option<f32>> = vec![
            None,
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            Some(-f32::MAX),
            Some(f32::MAX),
            Some(-f32::from_bits(1)),
            Some(f32::from_bits(1)),
            Some(-0.0),
            Some(0.0),
        ];
        for i in 0..300 {
            mixed.push(Some((i as f32 - 150.0) * 0.25));
        }
        let mut zeros = vec![Some(-0.0f32); 100];
        zeros.extend(vec![Some(0.0f32); 100]);

        let datasets: Vec<(&str, Vec<Option<f32>>)> = vec![
            ("mixed", mixed),
            ("tight_same_hi", tight),
            ("signed_zeros", zeros),
            ("identical", vec![Some(42.0f32); 120]),
            ("single", vec![Some(-3.5f32)]),
            ("all_nan", vec![Some(f32::NAN), None, Some(f32::INFINITY)]),
            ("empty", Vec::new()),
        ];
        for (tag, vals) in datasets {
            let p = path_in(&dir, &format!("{tag}.parquet"));
            write_chunked_rg(&p, 37, vec![Col::OptF32("predicted_irt".into(), vals)]);
            let tf = TableFile::open(&p).unwrap();
            let raw_f32 = tf.f32("predicted_irt").unwrap();
            let want_p = p01_p99_f64(
                raw_f32
                    .iter()
                    .map(|&v| v as f64)
                    .filter(|v| v.is_finite())
                    .collect(),
            );
            let got_p = p01_p99_f32_stream(&tf).unwrap();
            assert_eq!(
                got_p.map(|(a, b)| (a.to_bits(), b.to_bits())),
                want_p.map(|(a, b)| (a.to_bits(), b.to_bits())),
                "{tag}"
            );
            let want_m = library_range_map(&raw_f32, &seed_rt, 0.25);
            let got_m = library_range_map_from_table(&tf, &seed_rt, 0.25).unwrap();
            assert_eq!(
                got_m.map(|m| (
                    m.irt.0.to_bits(),
                    m.irt.1.to_bits(),
                    m.rt.0.to_bits(),
                    m.rt.1.to_bits(),
                    m.slope.to_bits(),
                    m.intercept.to_bits(),
                    m.half_width.to_bits(),
                )),
                want_m.map(|m| (
                    m.irt.0.to_bits(),
                    m.irt.1.to_bits(),
                    m.rt.0.to_bits(),
                    m.rt.1.to_bits(),
                    m.slope.to_bits(),
                    m.intercept.to_bits(),
                    m.half_width.to_bits(),
                )),
                "range map mismatch for {tag}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lib_anchor_table_matches_cid_join_on_dense_permuted_duplicate_and_span() {
        let dir = test_dir("anchor_table");
        type LayoutCase = (&'static str, Vec<u32>, Vec<Option<f32>>, Vec<Option<f64>>);
        let layouts: Vec<LayoutCase> = vec![
            (
                "dense",
                (0..150u32).collect(),
                (0..150)
                    .map(|i| (i % 19 != 3).then_some(i as f32 * 0.5))
                    .collect(),
                (0..150)
                    .map(|i| (i % 17 != 5).then_some(0.7 + i as f64 * 0.002))
                    .collect(),
            ),
            (
                "offset",
                (100..350u32).collect(),
                (0..250).map(|i| Some(-10.0 + i as f32 * 0.1)).collect(),
                (0..250).map(|i| Some(0.8 + i as f64 * 0.001)).collect(),
            ),
            (
                "dup_perm",
                vec![
                    50, 2, 7, 2, 99, 10, 11, 12, 7, 13, 14, 15, 16, 17, 50, 2, 18, 19, 20, 21, 99,
                    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                    42, 43, 44, 45, 7, 46, 47, 50, 99,
                ],
                (0..50)
                    .map(|i| match i {
                        3 => None,
                        15 => Some(f32::NAN),
                        _ => Some(i as f32 * 1.25),
                    })
                    .collect(),
                (0..50)
                    .map(|i| match i {
                        8 => None,
                        45 => Some(1.42),
                        _ => Some(0.6 + i as f64 * 0.01),
                    })
                    .collect(),
            ),
        ];

        for (tag, cids, irt, im) in layouts {
            let p = path_in(&dir, &format!("{tag}.parquet"));
            write_chunked_rg(
                &p,
                16,
                vec![
                    Col::U32("candidate_id".into(), cids.clone()),
                    Col::OptF32("predicted_irt".into(), irt),
                    Col::OptF64("predicted_im".into(), im),
                ],
            );
            let tf = TableFile::open(&p).unwrap();
            let raw_irt = tf.f32("predicted_irt").unwrap();
            let raw_im = tf.f64("predicted_im").unwrap();
            let join = CidJoin::new(&cids);
            let wanted: Vec<u32> = (0..400u32)
                .filter(|c| c.is_multiple_of(3) || *c == 2 || *c == 7 || *c == 50 || *c == 99)
                .collect();
            let got = LibAnchorTable::fetch(&tf, None, wanted.clone(), true).unwrap();
            for c in wanted {
                assert_eq!(
                    got.irt(c).map(f64::to_bits),
                    join.irt(c, &raw_irt).map(f64::to_bits),
                    "{tag} irt cid={c}"
                );
                assert_eq!(
                    got.im(c).map(f64::to_bits),
                    join.row(c).map(|r| raw_im[r].to_bits()),
                    "{tag} im cid={c}"
                );
            }
            let empty = LibAnchorTable::fetch(&tf, None, Vec::new(), true).unwrap();
            assert_eq!(empty.get(0), None);
        }

        // Valid span & corrupt span error wording.
        let p_span = path_in(&dir, "span.parquet");
        write_chunked_rg(
            &p_span,
            37,
            vec![
                Col::U32("candidate_id".into(), (0..200u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..200).map(|i| i as f32 * 0.5).collect(),
                ),
                Col::OptF64(
                    "predicted_im".into(),
                    (0..200).map(|i| Some(0.7 + i as f64 * 0.001)).collect(),
                ),
            ],
        );
        let span_tf = TableFile::open_rows(&p_span, 50, 90).unwrap();
        let got_span =
            LibAnchorTable::fetch(&span_tf, Some((50, 90)), vec![0, 39, 89, 90], true).unwrap();
        assert_eq!(got_span.irt(0), Some(25.0));
        assert_eq!(got_span.irt(39), Some(44.5));
        assert_eq!(got_span.irt(89), Some(69.5));
        assert_eq!(got_span.irt(90), None);
        assert_eq!(got_span.im(0).map(f64::to_bits), Some(0.75f64.to_bits()));

        let p_bad = path_in(&dir, "bad_span.parquet");
        let mut bad_cids: Vec<u32> = (0..200u32).collect();
        bad_cids[80] = 777;
        write_chunked_rg(
            &p_bad,
            37,
            vec![
                Col::U32("candidate_id".into(), bad_cids),
                Col::F32("predicted_irt".into(), (0..200).map(|i| i as f32).collect()),
            ],
        );
        let bad_tf = TableFile::open_rows(&p_bad, 50, 90).unwrap();
        let err = LibAnchorTable::fetch(&bad_tf, Some((50, 90)), vec![30], false)
            .err()
            .expect("corrupt span must fail");
        let msg = err.to_string();
        assert!(msg.contains("contiguous row-aligned range"), "{msg}");
        assert!(msg.contains("expected 80"), "{msg}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_write_windows_is_byte_identical_across_chunk_and_rg_boundaries() {
        let dir = test_dir("byte_identical");
        let seed_path = path_in(&dir, "seed.parquet");

        // 480 confident anchors (charges 1..=4, rich composition terms) + 300 wider targets
        // and 100 decoys at q=0.05 to trigger composition clamping, im_class_offset,
        // seed_decoy_corrected, and local_window_anchors simultaneously.
        let n_anchor = 480usize;
        let n_class = 60usize;
        let n_wide = 240usize;
        let n_decoy = 100usize;
        let n_seed = n_anchor + n_class + n_wide + n_decoy; // 880

        let seed_z = |i: usize| -> i32 {
            if i < 400 {
                // Interleave z=1 and z=2 so both holdout (id % 1000 < 300) and train
                // (>= 300) have >= 50 anchors of each charge.
                if i.is_multiple_of(2) {
                    1
                } else {
                    2
                }
            } else if i < 440 {
                3
            } else if i < 480 {
                4
            } else if i < n_anchor + n_class {
                1
            } else if i < n_anchor + n_class + n_wide {
                2
            } else if i < n_anchor + n_class + n_wide + 30 {
                1
            } else {
                2
            }
        };
        let seed_pform = |i: usize| -> String {
            if i < 200 {
                match i % 4 {
                    0 => "PEPTIDEL".to_string(),
                    1 => "HPEPTM[Oxidation]KRPEPTIDEL".to_string(),
                    2 => "AKRHPEPTM(UniMod:35)EL".to_string(),
                    _ => "AALLLPEPTIDEL".to_string(),
                }
            } else if i < n_anchor {
                match i % 4 {
                    0 => "PEPTIDEL".to_string(),
                    1 => "HPEPTM[Oxidation]KRPEPTIDEL".to_string(),
                    2 => "AKRHPEPTM(UniMod:35)EL".to_string(),
                    _ => "AAAHHHKKRRMM[Oxidation]EL".to_string(),
                }
            } else if i < n_anchor + n_class {
                "PEPTIDEK".to_string()
            } else if i < n_anchor + n_class + n_wide {
                "PEPTIDEL".to_string()
            } else if i < n_anchor + n_class + n_wide + 15 {
                "PEPTIDEK".to_string()
            } else {
                "PEPTIDEL".to_string()
            }
        };
        let seed_mz = |i: usize| 420.0 + i as f64 * 0.6;
        let seed_irt = |i: usize| i as f32 * 0.1;
        let seed_im = |i: usize| 0.72 + i as f64 * 0.0005;
        let line_im = |i: usize| {
            let z = seed_z(i);
            let (a, b) = if z == 1 { (12.0, 1.01) } else { (-6.0, 0.99) };
            ccs_to_im(a + b * im_to_ccs(seed_im(i), seed_mz(i), z), seed_mz(i), z)
        };
        let obs_rt = |i: usize| -> f64 {
            let p = seed_pform(i);
            let len = composition_features(&p, seed_z(i))[3];
            let jitter = if i.is_multiple_of(2) { 0.8 } else { -0.8 };
            120.0 + 18.0 * seed_irt(i) as f64 + 0.8 * (len - 10.0) + jitter
        };
        let obs_im = |i: usize| -> f64 {
            let sign = if (i % 4) < 2 { 1.0 } else { -1.0 };
            let off = if i < n_anchor {
                sign * 0.004
            } else if i < n_anchor + n_class {
                0.08 + sign * 0.004
            } else if i < n_anchor + n_class + n_wide {
                sign * 0.025
            } else {
                ((i * 37) % 201) as f64 / 1000.0 - 0.1
            };
            line_im(i) + off
        };

        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n_seed as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n_seed as u32).collect()),
                Col::F64(
                    "spectrum_q".into(),
                    (0..n_seed)
                        .map(|i| if i < n_anchor { 0.001 } else { 0.05 })
                        .collect(),
                ),
                Col::F64(
                    "score".into(),
                    (0..n_seed).map(|i| 1.0 + i as f64).collect(),
                ),
                Col::F64("observed_rt".into(), (0..n_seed).map(obs_rt).collect()),
                Col::Str(
                    "label".into(),
                    (0..n_seed)
                        .map(|i| {
                            if i >= n_seed - n_decoy {
                                "decoy"
                            } else {
                                "target"
                            }
                            .to_string()
                        })
                        .collect(),
                ),
                Col::Str("peptidoform".into(), (0..n_seed).map(seed_pform).collect()),
                Col::F64("precursor_mz".into(), (0..n_seed).map(seed_mz).collect()),
                Col::I32("charge".into(), (0..n_seed).map(seed_z).collect()),
                Col::OptF64(
                    "observed_im".into(),
                    (0..n_seed).map(|i| Some(obs_im(i))).collect(),
                ),
            ],
        )
        .unwrap();

        let long_pform = "A".repeat(500);
        for (tag, n, f32_out) in [
            ("over_chunk_f64", WRITE_TABLE_CHUNK_ROWS + 1_337, false),
            ("over_chunk_f32", WRITE_TABLE_CHUNK_ROWS + 1_337, true),
            ("exact_chunk_f64", WRITE_TABLE_CHUNK_ROWS, false),
            ("empty_f64", 0usize, false),
        ] {
            let prec_path = path_in(&dir, &format!("prec_{tag}.parquet"));
            let cid: Vec<u32> = (0..n as u32).collect();
            let irt: Vec<Option<f32>> = (0..n)
                .map(|i| {
                    if i < n_seed {
                        Some(seed_irt(i))
                    } else {
                        match i {
                            1_001 => Some(f32::NAN),
                            1_002 => None,
                            1_003 => Some(f32::INFINITY),
                            1_004 => Some(f32::NEG_INFINITY),
                            1_005 => Some(-0.0f32),
                            65_535 => Some(f32::NAN),
                            _ => Some((i % 900) as f32 * 0.1),
                        }
                    }
                })
                .collect();
            let im: Vec<Option<f64>> = (0..n)
                .map(|i| {
                    if i < n_seed {
                        Some(seed_im(i))
                    } else {
                        match i {
                            1_006 | 65_535 => None,
                            1_007 => Some(f64::NAN),
                            1_008 => Some(0.0),
                            1_009 => Some(-0.5),
                            _ => Some(0.70 + (i % 500) as f64 * 0.001),
                        }
                    }
                })
                .collect();
            let mz: Vec<f64> = (0..n)
                .map(|i| {
                    if i < n_seed {
                        seed_mz(i)
                    } else {
                        400.0 + (i % 800) as f64 * 0.7
                    }
                })
                .collect();
            let z: Vec<i32> = (0..n)
                .map(|i| {
                    if i < n_seed {
                        seed_z(i)
                    } else {
                        1 + (i % 4) as i32
                    }
                })
                .collect();
            let pform: Vec<String> = (0..n)
                .map(|i| {
                    if i < n_seed {
                        seed_pform(i)
                    } else if i == 25_000 {
                        long_pform.clone()
                    } else if i == 65_536 || i.is_multiple_of(5) {
                        "PEPTM[Oxidation]K".to_string()
                    } else {
                        "PEPTIDEL".to_string()
                    }
                })
                .collect();

            write_chunked_rg(
                &prec_path,
                25_000,
                vec![
                    Col::U32("candidate_id".into(), cid),
                    Col::OptF32("predicted_irt".into(), irt),
                    Col::OptF64("predicted_im".into(), im),
                    Col::F64("precursor_mz".into(), mz),
                    Col::I32("charge".into(), z),
                    Col::Str("peptidoform".into(), pform),
                ],
            );

            let cfg = RtImTrainConfig {
                run_windows_f32: f32_out,
                ..RtImTrainConfig::default()
            };
            let stream_win = path_in(&dir, &format!("stream_win_{tag}.parquet"));
            let stream_cal = path_in(&dir, &format!("stream_cal_{tag}.json"));
            let (stream_written, kept) = run_in_memory(RtImTrainParams {
                seed_psms: &seed_path,
                library_precursors: &prec_path,
                out_windows: &stream_win,
                out_cal: &stream_cal,
                cfg: &cfg,
                config_hash: "test",
                anchor_irt_from_seed: false,
                precursor_span: None,
                im_window_floor: None,
                im_anchor_q: Some(0.01),
                im_psms: None,
            })
            .unwrap();
            let kept = kept.expect("no NaN bounds");

            // Reference: whole-column computation + `write_table_hashed`.
            let lib_ref = TableFile::open(&prec_path).unwrap();
            let fit_ref = fit_anchors(
                &seed_path,
                &cfg,
                Some(&lib_ref),
                None,
                false,
                Some(0.01),
                None,
            )
            .unwrap();
            if n > 0 {
                assert!(fit_ref.composition.is_some(), "{tag}");
                assert!(fit_ref.local.is_some(), "{tag}");
                let im_c = fit_ref.im.as_ref().expect("4D IM fit");
                assert!(!im_c.class_offsets.is_empty(), "{tag}");
                assert_eq!(im_c.sizing, "seed_decoy_corrected", "{tag}");
            }
            let r_cid = lib_ref.u32("candidate_id").unwrap();
            let r_irt = lib_ref.f32("predicted_irt").unwrap();
            let r_im = fit_ref
                .im
                .as_ref()
                .map(|_| lib_ref.opt_f64("predicted_im").unwrap());
            let r_z = lib_ref.i32("charge").unwrap();
            let r_mz = lib_ref.f64("precursor_mz").unwrap();
            let r_pf = lib_ref.str("peptidoform").unwrap();

            let mut ref_cal = Vec::with_capacity(n);
            let mut ref_lo = Vec::with_capacity(n);
            let mut ref_hi = Vec::with_capacity(n);
            let mut ref_imc = Vec::with_capacity(n);
            let mut ref_imlo = Vec::with_capacity(n);
            let mut ref_imhi = Vec::with_capacity(n);
            let mut want_builder = RtWindowsBuilder::new(n, fit_ref.im.is_some());
            for i in 0..n {
                let x = r_irt[i] as f64;
                let shift = match &fit_ref.composition {
                    Some(beta) => {
                        let f = composition_features(&r_pf[i], r_z[i]);
                        let v: f64 = (0..7).map(|j| f[j] * beta[j]).sum();
                        let cap = 3.0 * fit_ref.w_rt.unwrap_or(f64::INFINITY);
                        v.clamp(-cap, cap)
                    }
                    None => 0.0,
                };
                let c_rt = (fit_ref.calibration_available && x.is_finite())
                    .then(|| fit_ref.predict(x) + shift);
                let width = c_rt.map(|_| fit_ref.w_rt.unwrap());
                let (cal, lo, hi) = match (&fit_ref.local, c_rt) {
                    (Some(lw), Some(v)) => {
                        let (l, r) = lw.at(v);
                        (v, v - l, v + r)
                    }
                    _ => candidate_window(c_rt, width),
                };
                let (ip, il, ih) = match (&fit_ref.im, &r_im) {
                    (Some(im_c), Some(im_col)) => {
                        let pred = im_col[i]
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .map(|v| im_c.predict(v, r_mz[i], r_z[i], c_terminal_basic(&r_pf[i])));
                        (
                            pred,
                            pred.map(|v| v - im_c.w_im),
                            pred.map(|v| v + im_c.w_im),
                        )
                    }
                    _ => (None, None, None),
                };
                want_builder.row(r_cid[i], cal, lo, hi);
                if fit_ref.im.is_some() {
                    want_builder.im_row(r_cid[i], ip, il, ih);
                }
                ref_cal.push(cal);
                ref_lo.push(lo);
                ref_hi.push(hi);
                ref_imc.push(ip);
                ref_imlo.push(il);
                ref_imhi.push(ih);
            }
            let want_kept = want_builder.finish(&prec_path, &stream_win).unwrap();
            assert_eq!(rt_bits(&kept), rt_bits(&want_kept), "{tag}");
            assert_eq!(im_bits(&kept), im_bits(&want_kept), "{tag}");
            if !f32_out {
                let from_file = crate::stages::extract::read_run_windows(&stream_win, n).unwrap();
                assert_eq!(rt_bits(&kept), rt_bits(&from_file), "{tag} vs file");
                assert_eq!(im_bits(&kept), im_bits(&from_file), "{tag} im vs file");
            }

            let ref_win = path_in(&dir, &format!("ref_win_{tag}.parquet"));
            let ref_cols = if f32_out {
                vec![
                    Col::U32("candidate_id".into(), r_cid),
                    Col::F32(
                        "rt_pred_cal".into(),
                        ref_cal.into_iter().map(|v| v as f32).collect(),
                    ),
                    Col::F32(
                        "rt_lo".into(),
                        ref_lo.into_iter().map(|v| v as f32).collect(),
                    ),
                    Col::F32(
                        "rt_hi".into(),
                        ref_hi.into_iter().map(|v| v as f32).collect(),
                    ),
                    Col::OptF32(
                        "im_pred_cal".into(),
                        ref_imc.into_iter().map(|o| o.map(|v| v as f32)).collect(),
                    ),
                    Col::OptF32(
                        "im_lo".into(),
                        ref_imlo.into_iter().map(|o| o.map(|v| v as f32)).collect(),
                    ),
                    Col::OptF32(
                        "im_hi".into(),
                        ref_imhi.into_iter().map(|o| o.map(|v| v as f32)).collect(),
                    ),
                ]
            } else {
                vec![
                    Col::U32("candidate_id".into(), r_cid),
                    Col::F64("rt_pred_cal".into(), ref_cal),
                    Col::F64("rt_lo".into(), ref_lo),
                    Col::F64("rt_hi".into(), ref_hi),
                    Col::OptF64("im_pred_cal".into(), ref_imc),
                    Col::OptF64("im_lo".into(), ref_imlo),
                    Col::OptF64("im_hi".into(), ref_imhi),
                ]
            };
            let slice_ref = |c: &Col, s: usize, e: usize| -> Col {
                match c {
                    Col::U32(name, v) => Col::U32(name.clone(), v[s..e].to_vec()),
                    Col::F32(name, v) => Col::F32(name.clone(), v[s..e].to_vec()),
                    Col::F64(name, v) => Col::F64(name.clone(), v[s..e].to_vec()),
                    Col::OptF32(name, v) => Col::OptF32(name.clone(), v[s..e].to_vec()),
                    Col::OptF64(name, v) => Col::OptF64(name.clone(), v[s..e].to_vec()),
                    _ => unreachable!(),
                }
            };
            let mut rw = TableWriter::new(&ref_win)
                .with_row_group_rows(RUN_WINDOWS_ROW_GROUP_ROWS)
                .with_plain_column("candidate_id")
                .with_row_groups_in_flight(RUN_WINDOWS_ROW_GROUPS_IN_FLIGHT)
                .with_content_hash();
            if n == 0 {
                rw.write_cols(ref_cols.iter().map(|c| slice_ref(c, 0, 0)).collect())
                    .unwrap();
            } else {
                let mut s = 0usize;
                while s < n {
                    let e = (s + RUN_WINDOWS_ROW_GROUP_ROWS).min(n);
                    rw.write_cols(ref_cols.iter().map(|c| slice_ref(c, s, e)).collect())
                        .unwrap();
                    s = e;
                }
            }
            let ref_written = rw.close_hashed().unwrap();
            assert_eq!(stream_written.rows, ref_written.rows, "{tag}");
            assert_eq!(
                stream_written.content_hash, ref_written.content_hash,
                "{tag}"
            );
            assert_eq!(
                std::fs::read(&stream_win).unwrap(),
                std::fs::read(&ref_win).unwrap(),
                "{tag} parquet bytes differ"
            );
            // Also verify decoded columns are bit-identical to `ref_cols`.
            let got_tf = TableFile::open(&stream_win).unwrap();
            for col in &ref_cols {
                match col {
                    Col::U32(name, want) => {
                        assert_eq!(&got_tf.u32(name).unwrap(), want, "{tag} {name}")
                    }
                    Col::F32(name, want) => {
                        let got: Vec<u32> = got_tf
                            .f32(name)
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect();
                        let want: Vec<u32> = want.iter().copied().map(f32::to_bits).collect();
                        assert_eq!(got, want, "{tag} {name}");
                    }
                    Col::F64(name, want) => {
                        let got: Vec<u64> = got_tf
                            .f64(name)
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect();
                        let want: Vec<u64> = want.iter().copied().map(f64::to_bits).collect();
                        assert_eq!(got, want, "{tag} {name}");
                    }
                    Col::OptF32(name, want) => {
                        let got: Vec<Option<u32>> = got_tf
                            .opt_f32(name)
                            .unwrap()
                            .into_iter()
                            .map(|o| o.map(f32::to_bits))
                            .collect();
                        let want: Vec<Option<u32>> =
                            want.iter().map(|o| o.map(f32::to_bits)).collect();
                        assert_eq!(got, want, "{tag} {name}");
                    }
                    Col::OptF64(name, want) => {
                        let got: Vec<Option<u64>> = got_tf
                            .opt_f64(name)
                            .unwrap()
                            .into_iter()
                            .map(|o| o.map(f64::to_bits))
                            .collect();
                        let want: Vec<Option<u64>> =
                            want.iter().map(|o| o.map(f64::to_bits)).collect();
                        assert_eq!(got, want, "{tag} {name}");
                    }
                    _ => unreachable!(),
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_precursor_span_matches_sliced_band_file_byte_for_byte() {
        let dir = test_dir("precursor_span");
        let total = 1_200usize;
        let first = 250usize;
        let len = 700usize;

        let irt: Vec<f32> = (0..total).map(|i| i as f32 * 0.2).collect();
        let mz: Vec<f64> = (0..total).map(|i| 400.0 + i as f64 * 0.5).collect();
        let z: Vec<i32> = (0..total).map(|i| 2 + (i % 2) as i32).collect();
        let im: Vec<Option<f64>> = (0..total)
            .map(|i| (i % 31 != 4).then_some(0.75 + i as f64 * 0.0004))
            .collect();
        let pf: Vec<String> = (0..total)
            .map(|i| {
                if i.is_multiple_of(3) {
                    "PEPTIDEK"
                } else {
                    "PEPTIDEL"
                }
                .to_string()
            })
            .collect();

        let full_prec = path_in(&dir, "full_prec.parquet");
        let band_prec = path_in(&dir, "band_prec.parquet");
        write_chunked_rg(
            &full_prec,
            300,
            vec![
                Col::U32("candidate_id".into(), (0..total as u32).collect()),
                Col::F32("predicted_irt".into(), irt.clone()),
                Col::OptF64("predicted_im".into(), im.clone()),
                Col::F64("precursor_mz".into(), mz.clone()),
                Col::I32("charge".into(), z.clone()),
                Col::Str("peptidoform".into(), pf.clone()),
            ],
        );
        write_chunked_rg(
            &band_prec,
            300,
            vec![
                Col::U32("candidate_id".into(), (0..len as u32).collect()),
                Col::F32("predicted_irt".into(), irt[first..first + len].to_vec()),
                Col::OptF64("predicted_im".into(), im[first..first + len].to_vec()),
                Col::F64("precursor_mz".into(), mz[first..first + len].to_vec()),
                Col::I32("charge".into(), z[first..first + len].to_vec()),
                Col::Str("peptidoform".into(), pf[first..first + len].to_vec()),
            ],
        );

        let seed_path = path_in(&dir, "seed.parquet");
        let n_s = 300usize;
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n_s as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n_s as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.001; n_s]),
                Col::F64("score".into(), (0..n_s).map(|i| 10.0 + i as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    (0..n_s)
                        .map(|i| 100.0 + 15.0 * irt[first + i] as f64)
                        .collect(),
                ),
                Col::Str("label".into(), vec!["target".to_string(); n_s]),
                Col::F32("predicted_irt".into(), irt[first..first + n_s].to_vec()),
                Col::F64("precursor_mz".into(), mz[first..first + n_s].to_vec()),
                Col::I32("charge".into(), z[first..first + n_s].to_vec()),
                Col::Str("peptidoform".into(), pf[first..first + n_s].to_vec()),
                Col::OptF64(
                    "observed_im".into(),
                    (0..n_s)
                        .map(|i| {
                            im[first + i].map(|p| {
                                ccs_to_im(
                                    1.01 * im_to_ccs(p, mz[first + i], z[first + i]),
                                    mz[first + i],
                                    z[first + i],
                                )
                            })
                        })
                        .collect(),
                ),
            ],
        )
        .unwrap();

        let cfg = RtImTrainConfig::default();
        // `run_in_memory`: full+span vs standalone band file.
        let (ws, cb) = (
            path_in(&dir, "run_span_win.parquet"),
            path_in(&dir, "run_span_cal.json"),
        );
        let (wb, cc) = (
            path_in(&dir, "run_band_win.parquet"),
            path_in(&dir, "run_band_cal.json"),
        );
        let (w_span, kept_span) = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &full_prec,
            out_windows: &ws,
            out_cal: &cb,
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: Some((first, len)),
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .unwrap();
        let (w_band, kept_band) = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &band_prec,
            out_windows: &wb,
            out_cal: &cc,
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .unwrap();
        assert_eq!(w_span.rows, w_band.rows);
        assert_eq!(w_span.content_hash, w_band.content_hash);
        assert_eq!(std::fs::read(&ws).unwrap(), std::fs::read(&wb).unwrap());
        assert_eq!(std::fs::read(&cb).unwrap(), std::fs::read(&cc).unwrap());
        let (ks, kb) = (kept_span.unwrap(), kept_band.unwrap());
        assert_eq!(rt_bits(&ks), rt_bits(&kb));
        assert_eq!(im_bits(&ks), im_bits(&kb));

        // `apply_in_memory`: full+span vs standalone band file.
        let fit = fit_from_seed(&seed_path, &cfg).unwrap();
        let (aws, acb) = (
            path_in(&dir, "apply_span_win.parquet"),
            path_in(&dir, "apply_span_cal.json"),
        );
        let (awb, acc) = (
            path_in(&dir, "apply_band_win.parquet"),
            path_in(&dir, "apply_band_cal.json"),
        );
        let (aw_span, ak_span) = apply_in_memory(
            &fit,
            &ApplyParams {
                library_precursors: &full_prec,
                precursor_span: Some((first, len)),
                out_windows: &aws,
                out_cal: &acb,
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
        )
        .unwrap();
        let (aw_band, ak_band) = apply_in_memory(
            &fit,
            &ApplyParams {
                library_precursors: &band_prec,
                precursor_span: None,
                out_windows: &awb,
                out_cal: &acc,
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
        )
        .unwrap();
        assert_eq!(aw_span.rows, aw_band.rows);
        assert_eq!(aw_span.content_hash, aw_band.content_hash);
        assert_eq!(std::fs::read(&aws).unwrap(), std::fs::read(&awb).unwrap());
        assert_eq!(std::fs::read(&acb).unwrap(), std::fs::read(&acc).unwrap());
        assert_eq!(rt_bits(&ak_span.unwrap()), rt_bits(&ak_band.unwrap()));

        // Corrupt span id must fail.
        let mut bad_cids: Vec<u32> = (0..total as u32).collect();
        bad_cids[500] = 9_999;
        let bad_prec = path_in(&dir, "bad_full_prec.parquet");
        write_chunked_rg(
            &bad_prec,
            300,
            vec![
                Col::U32("candidate_id".into(), bad_cids),
                Col::F32("predicted_irt".into(), irt),
                Col::OptF64("predicted_im".into(), im),
                Col::F64("precursor_mz".into(), mz),
                Col::I32("charge".into(), z),
                Col::Str("peptidoform".into(), pf),
            ],
        );
        let err = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &bad_prec,
            out_windows: &path_in(&dir, "bad_win.parquet"),
            out_cal: &path_in(&dir, "bad_cal.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: Some((first, len)),
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .map(|_| ())
        .expect_err("corrupt span must fail");
        let msg = err.to_string();
        assert!(msg.contains("expected 500"), "{msg}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_rejects_null_in_required_library_columns() {
        let dir = test_dir("null_required");
        let n = 80usize;
        let seed_path = path_in(&dir, "seed.parquet");
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.001; n]),
                Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    (0..n).map(|i| 60.0 + 3.0 * i as f64).collect(),
                ),
                Col::Str("label".into(), vec!["target".to_string(); n]),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 500.0 + i as f64).collect(),
                ),
                Col::I32(
                    "charge".into(),
                    (0..n).map(|i| 2 + (i % 2) as i32).collect(),
                ),
                Col::Str("peptidoform".into(), vec!["PEPTIDEL".to_string(); n]),
                Col::OptF64(
                    "observed_im".into(),
                    (0..n).map(|i| Some(0.8 + i as f64 * 0.002)).collect(),
                ),
            ],
        )
        .unwrap();
        let cfg = RtImTrainConfig::default();

        // NULL in required `candidate_id` (written with ArrowWriter because `Col` has no OptU32).
        let null_cid = path_in(&dir, "null_cid.parquet");
        {
            let schema = Arc::new(arrow::datatypes::Schema::new(vec![
                arrow::datatypes::Field::new(
                    "candidate_id",
                    arrow::datatypes::DataType::UInt32,
                    true,
                ),
                arrow::datatypes::Field::new(
                    "predicted_irt",
                    arrow::datatypes::DataType::Float32,
                    true,
                ),
            ]));
            let cids: Vec<Option<u32>> = (0..n as u32).map(|i| (i != 7).then_some(i)).collect();
            let irts: Vec<Option<f32>> = (0..n).map(|i| Some(i as f32 * 0.5)).collect();
            let batch = arrow::record_batch::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(cids)),
                    Arc::new(Float32Array::from(irts)),
                ],
            )
            .unwrap();
            let file = std::fs::File::create(&null_cid).unwrap();
            let mut w = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        }
        let err = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &null_cid,
            out_windows: &path_in(&dir, "w_cid.parquet"),
            out_cal: &path_in(&dir, "c_cid.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .map(|_| ())
        .expect_err("NULL candidate_id must fail");
        assert!(format!("{err:#}").contains("NULL at row"), "{err}");

        // NULL in required `charge`.
        let null_charge = path_in(&dir, "null_charge.parquet");
        write_table(
            &null_charge,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
                Col::OptF64(
                    "predicted_im".into(),
                    (0..n).map(|i| Some(0.8 + i as f64 * 0.002)).collect(),
                ),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 500.0 + i as f64).collect(),
                ),
                Col::OptI32(
                    "charge".into(),
                    (0..n).map(|i| (i != 11).then_some(2)).collect(),
                ),
                Col::Str("peptidoform".into(), vec!["PEPTIDEL".to_string(); n]),
            ],
        )
        .unwrap();
        let err = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &null_charge,
            out_windows: &path_in(&dir, "w_z.parquet"),
            out_cal: &path_in(&dir, "c_z.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .map(|_| ())
        .expect_err("NULL charge must fail");
        assert!(format!("{err:#}").contains("NULL at row"), "{err}");

        // NULL in required `peptidoform`.
        let null_pf = path_in(&dir, "null_pf.parquet");
        write_table(
            &null_pf,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
                Col::OptF64(
                    "predicted_im".into(),
                    (0..n).map(|i| Some(0.8 + i as f64 * 0.002)).collect(),
                ),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 500.0 + i as f64).collect(),
                ),
                Col::I32(
                    "charge".into(),
                    (0..n).map(|i| 2 + (i % 2) as i32).collect(),
                ),
                Col::OptStr(
                    "peptidoform".into(),
                    (0..n)
                        .map(|i| (i != 13).then(|| "PEPTIDEL".to_string()))
                        .collect(),
                ),
            ],
        )
        .unwrap();
        let err = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &null_pf,
            out_windows: &path_in(&dir, "w_pf.parquet"),
            out_cal: &path_in(&dir, "c_pf.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .map(|_| ())
        .expect_err("NULL peptidoform must fail");
        assert!(format!("{err:#}").contains("NULL at row"), "{err}");

        // NULL in nullable `predicted_irt` and `predicted_im` succeeds with unbounded/null windows.
        let nullable_ok = path_in(&dir, "nullable_ok.parquet");
        write_table(
            &nullable_ok,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::OptF32(
                    "predicted_irt".into(),
                    (0..n)
                        .map(|i| (i != 17).then_some(i as f32 * 0.5))
                        .collect(),
                ),
                Col::OptF64(
                    "predicted_im".into(),
                    (0..n)
                        .map(|i| (i != 19).then_some(0.8 + i as f64 * 0.002))
                        .collect(),
                ),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 500.0 + i as f64).collect(),
                ),
                Col::I32(
                    "charge".into(),
                    (0..n).map(|i| 2 + (i % 2) as i32).collect(),
                ),
                Col::Str("peptidoform".into(), vec!["PEPTIDEL".to_string(); n]),
            ],
        )
        .unwrap();
        let (_, kept) = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &nullable_ok,
            out_windows: &path_in(&dir, "w_ok.parquet"),
            out_cal: &path_in(&dir, "c_ok.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .unwrap();
        let kept = kept.unwrap();
        assert!(kept.rt_cal_at(17).is_nan());
        assert_eq!(kept.rt_bounds(17), (f64::NEG_INFINITY, f64::INFINITY));
        assert!(kept.im_cal(19).is_none());
        assert_eq!(kept.im_bounds(19), Some((f32::NEG_INFINITY, f32::INFINITY)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounds4d_layout_and_im_cal_nan_sentinel_memory_and_admits_parity() {
        assert_eq!(std::mem::size_of::<Bounds4D>(), 24);
        assert_eq!(std::mem::align_of::<Bounds4D>(), 8);
        assert_eq!(std::mem::size_of::<[f64; 2]>(), 16);

        // Exact capacity_bytes for 3D (24 B/cand) and 4D (40 B/cand).
        let n = 5usize;
        let w3 = RtWindows::from_d3(
            vec![10.0, 20.0, f64::NAN, 40.0, 50.0],
            vec![
                [5.0, 15.0],
                [15.0, 25.0],
                [f64::NEG_INFINITY, f64::INFINITY],
                [35.0, 45.0],
                [45.0, 55.0],
            ],
        );
        assert_eq!(w3.capacity_bytes(), 24 * n);
        assert!(!w3.has_im());
        assert_eq!(w3.count_im_gated(), 0);
        assert!(!w3.all_rt_lo_neg_inf());
        assert!(matches!(w3.bounds(), WindowBounds::D3(_)));
        assert_eq!(w3.rt_bounds(0), (5.0, 15.0));
        assert_eq!(w3.im_bounds(0), None);
        assert_eq!(w3.bounds_at(0), (5.0, 15.0, None));
        assert_eq!(w3.im_cal(0), None);
        assert!(w3.admits(0, 10.0, Some(9.9)));
        assert!(!w3.admits(0, 17.0, None));
        assert!(w3.admits_padded(0, 17.0, None, 3.0));
        assert_eq!(w3.classify(0, 10.0, None, 3.0), WindowHit::Inside);
        assert_eq!(w3.classify(0, 17.0, None, 3.0), WindowHit::Pad);
        assert_eq!(w3.classify(0, 17.0, None, 0.0), WindowHit::Reject);
        assert_eq!(w3.classify(0, 19.0, None, 3.0), WindowHit::Reject);
        // NaN RT probe matches legacy `!(rt < lo || rt > hi)` semantics.
        assert!(w3.admits(0, f64::NAN, None));
        assert_eq!(w3.classify(0, f64::NAN, None, 2.0), WindowHit::Inside);
        assert!(w3.admits(2, 1e6, None));

        let w4 = RtWindows::from_vecs(
            vec![10.0, 20.0, f64::NAN, 40.0, 50.0],
            vec![5.0, 15.0, f64::NEG_INFINITY, 35.0, 45.0],
            vec![15.0, 25.0, f64::INFINITY, 45.0, 55.0],
            Some(vec![0.8, f32::NEG_INFINITY, 0.9, 1.0, f32::NEG_INFINITY]),
            Some(vec![0.9, f32::INFINITY, 1.1, 1.2, f32::INFINITY]),
            Some(vec![Some(0.85), None, Some(1.0), Some(1.1), None]),
        );
        assert_eq!(w4.capacity_bytes(), 40 * n);
        assert!(w4.has_im());
        assert_eq!(w4.count_im_gated(), 3);
        assert!(matches!(w4.bounds(), WindowBounds::D4(_)));
        assert_eq!(w4.im_cal(0), Some(0.85));
        assert_eq!(w4.im_cal(1), None);
        assert_eq!(w4.im_cal(99), None);
        assert_eq!(w4.bounds_at(0), (5.0, 15.0, Some((0.8, 0.9))));
        assert!(w4.admits(0, 10.0, Some(0.85)));
        assert!(!w4.admits(0, 10.0, Some(0.95)));
        assert!(w4.admits(0, 10.0, None));
        assert!(w4.admits(0, 10.0, Some(f32::NAN)));
        assert_eq!(w4.classify(0, 10.0, Some(0.85), 3.0), WindowHit::Inside);
        assert_eq!(w4.classify(0, 17.0, Some(0.85), 3.0), WindowHit::Pad);
        assert_eq!(w4.classify(0, 10.0, Some(0.95), 3.0), WindowHit::Reject);
        assert_eq!(w4.classify(0, 17.0, Some(0.95), 3.0), WindowHit::Reject);
        assert_eq!(w4.classify(0, 17.0, None, 3.0), WindowHit::Pad);
        assert_eq!(w4.classify(0, 17.0, Some(0.85), 0.0), WindowHit::Reject);
        assert!(w4.admits(1, 20.0, Some(99.0)));

        // Empty and all-unbounded cases.
        let empty = RtWindows::from_d3(Vec::new(), Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.capacity_bytes(), 0);
        assert!(empty.all_rt_lo_neg_inf());
        let unb = RtWindows::from_d4(
            vec![f64::NAN],
            vec![Bounds4D {
                rt_lo: f64::NEG_INFINITY,
                rt_hi: f64::INFINITY,
                im_lo: f32::NEG_INFINITY,
                im_hi: f32::INFINITY,
            }],
            Some(vec![f64::NAN]),
        );
        assert!(unb.all_rt_lo_neg_inf());
        assert_eq!(unb.count_im_gated(), 0);
        assert_eq!(unb.im_cal(0), None);

        // Builder with all-null IM downgrades D4 -> D3 and drops im_cal.
        let mut b = RtWindowsBuilder::new(2, true);
        b.push_full(0, (1.0, 0.0, 2.0), (None, None, None));
        b.push_full(1, (3.0, 2.0, 4.0), (None, None, None));
        let built = b.finish("lib", "rw").unwrap();
        assert!(!built.has_im());
        assert!(built.im_cal.is_none());
        assert!(matches!(built.bounds(), WindowBounds::D3(_)));
    }

    #[test]
    fn write_windows_parallel_and_capped_rg_matches_serial_bit_for_bit() {
        use parquet::file::reader::{FileReader, SerializedFileReader};

        let dir = test_dir("par_capped_rg");
        let seed_path = path_in(&dir, "seed.parquet");
        let n_anchor = 480usize;
        let n_class = 60usize;
        let n_wide = 240usize;
        let n_decoy = 100usize;
        let n_seed = n_anchor + n_class + n_wide + n_decoy;
        let seed_z = |i: usize| -> i32 {
            if i < 400 {
                if i.is_multiple_of(2) {
                    1
                } else {
                    2
                }
            } else if i < 440 {
                3
            } else if i < 480 {
                4
            } else if i < n_anchor + n_class {
                1
            } else if i < n_anchor + n_class + n_wide {
                2
            } else if i < n_anchor + n_class + n_wide + 30 {
                1
            } else {
                2
            }
        };
        let seed_pform = |i: usize| -> String {
            if i < 200 {
                match i % 4 {
                    0 => "PEPTIDEL",
                    1 => "HPEPTM[Oxidation]KRPEPTIDEL",
                    2 => "AKRHPEPTM(UniMod:35)EL",
                    _ => "AALLLPEPTIDEL",
                }
                .to_string()
            } else if i < n_anchor {
                match i % 4 {
                    0 => "PEPTIDEL",
                    1 => "HPEPTM[Oxidation]KRPEPTIDEL",
                    2 => "AKRHPEPTM(UniMod:35)EL",
                    _ => "AAAHHHKKRRMM[Oxidation]EL",
                }
                .to_string()
            } else if i < n_anchor + n_class
                || (i >= n_anchor + n_class + n_wide && i < n_anchor + n_class + n_wide + 15)
            {
                "PEPTIDEK".to_string()
            } else {
                "PEPTIDEL".to_string()
            }
        };
        let seed_mz = |i: usize| 420.0 + i as f64 * 0.6;
        let seed_irt = |i: usize| i as f32 * 0.1;
        let seed_im = |i: usize| 0.72 + i as f64 * 0.0005;
        let obs_rt = |i: usize| -> f64 {
            let p = seed_pform(i);
            let len = composition_features(&p, seed_z(i))[3];
            let jitter = if i.is_multiple_of(2) { 0.8 } else { -0.8 };
            120.0 + 18.0 * seed_irt(i) as f64 + 0.8 * (len - 10.0) + jitter
        };
        let obs_im = |i: usize| -> f64 {
            let z = seed_z(i);
            let (a, b) = if z == 1 { (12.0, 1.01) } else { (-6.0, 0.99) };
            let line = ccs_to_im(a + b * im_to_ccs(seed_im(i), seed_mz(i), z), seed_mz(i), z);
            let sign = if (i % 4) < 2 { 1.0 } else { -1.0 };
            let off = if i < n_anchor {
                sign * 0.004
            } else if i < n_anchor + n_class {
                0.08 + sign * 0.004
            } else if i < n_anchor + n_class + n_wide {
                sign * 0.025
            } else {
                ((i * 37) % 201) as f64 / 1000.0 - 0.1
            };
            line + off
        };
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n_seed as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n_seed as u32).collect()),
                Col::F64(
                    "spectrum_q".into(),
                    (0..n_seed)
                        .map(|i| if i < n_anchor { 0.001 } else { 0.05 })
                        .collect(),
                ),
                Col::F64(
                    "score".into(),
                    (0..n_seed).map(|i| 1.0 + i as f64).collect(),
                ),
                Col::F64("observed_rt".into(), (0..n_seed).map(obs_rt).collect()),
                Col::Str(
                    "label".into(),
                    (0..n_seed)
                        .map(|i| {
                            if i >= n_seed - n_decoy {
                                "decoy"
                            } else {
                                "target"
                            }
                            .to_string()
                        })
                        .collect(),
                ),
                Col::Str("peptidoform".into(), (0..n_seed).map(seed_pform).collect()),
                Col::F64("precursor_mz".into(), (0..n_seed).map(seed_mz).collect()),
                Col::I32("charge".into(), (0..n_seed).map(seed_z).collect()),
                Col::OptF64(
                    "observed_im".into(),
                    (0..n_seed).map(|i| Some(obs_im(i))).collect(),
                ),
            ],
        )
        .unwrap();

        let n = RUN_WINDOWS_ROW_GROUP_ROWS + 1_337;
        let prec_path = path_in(&dir, "prec.parquet");
        write_chunked_rg(
            &prec_path,
            25_000,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::OptF32(
                    "predicted_irt".into(),
                    (0..n)
                        .map(|i| {
                            if i < n_seed {
                                Some(seed_irt(i))
                            } else if i == 1_001 || i == RUN_WINDOWS_ROW_GROUP_ROWS {
                                Some(f32::NAN)
                            } else if i == 1_002 {
                                None
                            } else if i == 1_005 {
                                Some(-0.0)
                            } else {
                                Some((i % 900) as f32 * 0.1)
                            }
                        })
                        .collect(),
                ),
                Col::OptF64(
                    "predicted_im".into(),
                    (0..n)
                        .map(|i| {
                            if i < n_seed {
                                Some(seed_im(i))
                            } else if i == 1_006 || i == RUN_WINDOWS_ROW_GROUP_ROWS + 5 {
                                None
                            } else {
                                Some(0.70 + (i % 500) as f64 * 0.001)
                            }
                        })
                        .collect(),
                ),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n)
                        .map(|i| {
                            if i < n_seed {
                                seed_mz(i)
                            } else {
                                400.0 + (i % 800) as f64 * 0.7
                            }
                        })
                        .collect(),
                ),
                Col::I32(
                    "charge".into(),
                    (0..n)
                        .map(|i| {
                            if i < n_seed {
                                seed_z(i)
                            } else {
                                1 + (i % 4) as i32
                            }
                        })
                        .collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    (0..n)
                        .map(|i| {
                            if i < n_seed {
                                seed_pform(i)
                            } else if i.is_multiple_of(5) {
                                "PEPTM[Oxidation]K".to_string()
                            } else {
                                "PEPTIDEL".to_string()
                            }
                        })
                        .collect(),
                ),
            ],
        );

        for f32_out in [false, true] {
            let cfg = RtImTrainConfig {
                run_windows_f32: f32_out,
                ..RtImTrainConfig::default()
            };
            let run_mode = |tag: &str, min_rows: usize, threads: usize| {
                let win = path_in(&dir, &format!("win_{f32_out}_{tag}.parquet"));
                let cal = path_in(&dir, &format!("cal_{f32_out}_{tag}.json"));
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (written, kept) = pool
                    .install(|| {
                        run_impl(
                            RtImTrainParams {
                                seed_psms: &seed_path,
                                library_precursors: &prec_path,
                                out_windows: &win,
                                out_cal: &cal,
                                cfg: &cfg,
                                config_hash: "test",
                                anchor_irt_from_seed: false,
                                precursor_span: None,
                                im_window_floor: None,
                                im_anchor_q: Some(0.01),
                                im_psms: None,
                            },
                            None,
                            None,
                            true,
                            WindowWriteOpts::DEFAULT,
                            min_rows,
                        )
                    })
                    .unwrap();
                (win, written, kept.unwrap())
            };

            let (w_ser, wr_ser, k_ser) = run_mode("serial", usize::MAX, 1);
            let (w_p1, wr_p1, k_p1) = run_mode("par1", 0, 1);
            let (w_p4, wr_p4, k_p4) = run_mode("par4", 0, 4);

            let bytes_ser = std::fs::read(&w_ser).unwrap();
            assert_eq!(
                std::fs::read(&w_p1).unwrap(),
                bytes_ser,
                "f32={f32_out} par1"
            );
            assert_eq!(
                std::fs::read(&w_p4).unwrap(),
                bytes_ser,
                "f32={f32_out} par4"
            );
            assert_eq!(wr_p1, wr_ser);
            assert_eq!(wr_p4, wr_ser);
            assert_eq!(rt_bits(&k_p1), rt_bits(&k_ser));
            assert_eq!(rt_bits(&k_p4), rt_bits(&k_ser));
            assert_eq!(im_bits(&k_p1), im_bits(&k_ser));
            assert_eq!(im_bits(&k_p4), im_bits(&k_ser));

            let tf = TableFile::open(&w_p4).unwrap();
            assert_eq!(tf.row_group_rows(), vec![RUN_WINDOWS_ROW_GROUP_ROWS, 1_337]);
            let reader = SerializedFileReader::new(std::fs::File::open(&w_p4).unwrap()).unwrap();
            for g in 0..reader.metadata().num_row_groups() {
                let col0 = reader.metadata().row_group(g).column(0);
                assert_eq!(col0.column_descr().name(), "candidate_id");
                assert!(
                    col0.dictionary_page_offset().is_none(),
                    "candidate_id must be PLAIN (no dictionary page) in rg {g}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_windows_elided_and_unhashed_modes() {
        let dir = test_dir("elided_unhashed");
        let n = 100usize;
        let prec_path = path_in(&dir, "prec.parquet");
        write_table(
            &prec_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
            ],
        )
        .unwrap();
        let seed_path = path_in(&dir, "seed.parquet");
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.001; n]),
                Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    (0..n).map(|i| 60.0 + 2.0 * i as f64).collect(),
                ),
                Col::Str("label".into(), vec!["target".to_string(); n]),
            ],
        )
        .unwrap();
        let cfg = RtImTrainConfig::default();
        let hash_win = path_in(&dir, "win_hashed.parquet");
        let hash_cal = path_in(&dir, "cal_hashed.json");
        let unhash_win = path_in(&dir, "win_unhashed.parquet");
        let unhash_cal = path_in(&dir, "cal_unhashed.json");
        let elided_win = path_in(&dir, "win_elided.parquet");
        let elided_cal = path_in(&dir, "cal_elided.json");
        let run_one = |out_windows: &str, out_cal: &str, opts: WindowWriteOpts| {
            run_in_memory_with(
                RtImTrainParams {
                    seed_psms: &seed_path,
                    library_precursors: &prec_path,
                    out_windows,
                    out_cal,
                    cfg: &cfg,
                    config_hash: "test",
                    anchor_irt_from_seed: false,
                    precursor_span: None,
                    im_window_floor: None,
                    im_anchor_q: None,
                    im_psms: None,
                },
                opts,
            )
            .unwrap()
        };

        let (wr_hash, k_hash) = run_one(
            &hash_win,
            &hash_cal,
            WindowWriteOpts {
                hash_output: true,
                write_file: true,
            },
        );
        let (wr_unhash, k_unhash) = run_one(
            &unhash_win,
            &unhash_cal,
            WindowWriteOpts {
                hash_output: false,
                write_file: true,
            },
        );
        let (wr_elided, k_elided) = run_one(
            &elided_win,
            &elided_cal,
            WindowWriteOpts {
                hash_output: false,
                write_file: false,
            },
        );

        assert_eq!(wr_unhash.rows, wr_hash.rows);
        assert!(wr_unhash.content_hash.is_empty());
        assert!(!wr_hash.content_hash.is_empty());
        assert_eq!(
            std::fs::read(path_in(&dir, "win_unhashed.parquet")).unwrap(),
            std::fs::read(path_in(&dir, "win_hashed.parquet")).unwrap()
        );
        assert_eq!(wr_elided.rows, wr_hash.rows);
        assert!(wr_elided.content_hash.is_empty());
        assert!(!std::path::Path::new(&elided_win).exists());
        assert!(!std::path::Path::new(&format!("{elided_win}.report.json")).exists());
        assert!(std::path::Path::new(&elided_cal).exists());
        let k_elided = k_elided.unwrap();
        let k_hash = k_hash.unwrap();
        let k_unhash = k_unhash.unwrap();
        assert_eq!(rt_bits(&k_elided), rt_bits(&k_hash));
        assert_eq!(rt_bits(&k_unhash), rt_bits(&k_elided));

        // Poisoned NaN bound under write_file = false must bail explicitly instead of returning None.
        let lib = TableFile::open(&prec_path).unwrap();
        let poisoned_fit = RtFit {
            n_train: 10,
            calibration_available: true,
            slope: f64::NAN,
            intercept: 0.0,
            use_loess: false,
            loess: None,
            w_rt: Some(10.0),
            status: "linear".to_string(),
            holdout_frac: 0.0,
            holdout_sizing: None,
            adaptive: None,
            local: None,
            composition: None,
            residuals: (0.0, 0.0, 0.0),
            im: None,
            im_reported: false,
            n_rt_outliers_removed: 0,
            rt_fallback: None,
            pending_fallback_rt: None,
            empirical_curve: None,
            empirical_rt_info: None,
        };
        let p_win = path_in(&dir, "win_poison.parquet");
        let p_cal = path_in(&dir, "cal_poison.json");
        let err = write_windows(
            &poisoned_fit,
            &ApplyParams {
                library_precursors: &prec_path,
                precursor_span: None,
                out_windows: &p_win,
                out_cal: &p_cal,
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
            &lib,
            Instant::now(),
            true,
            None,
            WindowWriteOpts {
                hash_output: false,
                write_file: false,
            },
            PARALLEL_WINDOWS_MIN_ROWS,
        )
        .map(|_| ())
        .expect_err("poisoned elided run_windows must bail");
        assert!(err.to_string().contains("NaN RT or 1/K0 bound"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_in_memory_pending_fallback_sets_library_fallback_flag() {
        let dir = test_dir("pending_fb_flag");
        let n = 120usize;
        let prec_path = path_in(&dir, "prec.parquet");
        write_table(
            &prec_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
            ],
        )
        .unwrap();
        let seed_path = path_in(&dir, "seed.parquet");
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.5; n]), // no confident anchors
                Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    (0..n).map(|i| 100.0 + 3.0 * i as f64).collect(),
                ),
                Col::Str("label".into(), vec!["target".to_string(); n]),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
            ],
        )
        .unwrap();
        let cfg = RtImTrainConfig {
            fallback_windows: FallbackWindows::Library,
            ..RtImTrainConfig::default()
        };
        let (_, k_run) = run_in_memory(RtImTrainParams {
            seed_psms: &seed_path,
            library_precursors: &prec_path,
            out_windows: &path_in(&dir, "win_run.parquet"),
            out_cal: &path_in(&dir, "cal_run.json"),
            cfg: &cfg,
            config_hash: "test",
            anchor_irt_from_seed: false,
            precursor_span: None,
            im_window_floor: None,
            im_anchor_q: None,
            im_psms: None,
        })
        .unwrap();
        let fit = fit_from_seed(&seed_path, &cfg).unwrap();
        assert!(fit.pending_fallback_rt.is_some());
        let (_, k_apply) = apply_in_memory(
            &fit,
            &ApplyParams {
                library_precursors: &prec_path,
                precursor_span: None,
                out_windows: &path_in(&dir, "win_apply.parquet"),
                out_cal: &path_in(&dir, "cal_apply.json"),
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
        )
        .unwrap();
        let k_run = k_run.unwrap();
        let k_apply = k_apply.unwrap();
        assert!(k_run.library_fallback);
        assert!(k_apply.library_fallback);
        assert_eq!(rt_bits(&k_apply), rt_bits(&k_run));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_in_memory_with_write_file_false_writes_cal_and_skips_windows() {
        let dir = test_dir("apply_elide_windows");
        let n = 120usize;
        let prec_path = path_in(&dir, "prec.parquet");
        write_table(
            &prec_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
            ],
        )
        .unwrap();
        let seed_path = path_in(&dir, "seed.parquet");
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
                Col::F64("spectrum_q".into(), vec![0.001; n]),
                Col::F64("score".into(), (0..n).map(|i| 1.0 + i as f64).collect()),
                Col::F64(
                    "observed_rt".into(),
                    (0..n).map(|i| 100.0 + 3.0 * i as f64).collect(),
                ),
                Col::Str("label".into(), vec!["target".to_string(); n]),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n).map(|i| i as f32 * 0.5).collect(),
                ),
            ],
        )
        .unwrap();
        let cfg = RtImTrainConfig::default();
        let fit = fit_from_seed(&seed_path, &cfg).unwrap();
        let win_written_path = path_in(&dir, "win_written.parquet");
        let cal_written_path = path_in(&dir, "cal_written.json");
        let (_, k_written) = apply_in_memory(
            &fit,
            &ApplyParams {
                library_precursors: &prec_path,
                precursor_span: None,
                out_windows: &win_written_path,
                out_cal: &cal_written_path,
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
        )
        .unwrap();
        let win_elided_path = path_in(&dir, "win_elided.parquet");
        let cal_elided_path = path_in(&dir, "cal_elided.json");
        let (w_elided, k_elided) = apply_in_memory_with(
            &fit,
            &ApplyParams {
                library_precursors: &prec_path,
                precursor_span: None,
                out_windows: &win_elided_path,
                out_cal: &cal_elided_path,
                cfg: &cfg,
                config_hash: "test",
                im_window_floor: None,
                im_psms: None,
            },
            WindowWriteOpts {
                hash_output: false,
                write_file: false,
            },
        )
        .unwrap();
        assert!(!std::path::Path::new(&win_elided_path).exists());
        assert!(!std::path::Path::new(&format!("{win_elided_path}.report.json")).exists());
        assert_eq!(w_elided.rows, n as u64);
        assert!(w_elided.content_hash.is_empty());
        assert_eq!(
            std::fs::read(&cal_elided_path).unwrap(),
            std::fs::read(&cal_written_path).unwrap()
        );
        assert_eq!(rt_bits(&k_elided.unwrap()), rt_bits(&k_written.unwrap()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
