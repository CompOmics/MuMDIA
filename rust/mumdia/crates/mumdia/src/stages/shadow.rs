//! Shadow demotion (`rescore.shadow_min_shared`).
//!
//! In DIA a co-eluting, co-isolated peptide that the first pass already accepts lends its
//! fragments to every other candidate whose library fragments fall on the same m/z: a
//! "shadow" scores on borrowed evidence. On the single-cell and HeLa Astral runs 25-37% of
//! the decoys above the 1% cut were such shadows, and they set the cut. A candidate of
//! either label is demoted below every other score when at least `min_shared` of its
//! library fragments lie within `ppm` of a fragment of a higher-scoring, first-pass-accepted
//! target in the same run and in an isolation window that holds both precursors (every
//! window whose m/z range holds a precursor is one of its windows, so overlapping, staggered
//! and nested windows each count), whose apex is within `rt_s` of its own; the
//! candidate's own base peptide (itself, its target/decoy partner, its sibling charge
//! states and modforms) never counts as the lender. Only the candidates in the top
//! `region x accepted` rows of their run by first-pass score are examined (label-blind,
//! equal scores by candidate and peak), because a candidate further down cannot cross the
//! cut anyway. A row whose score, precursor m/z or apex is not a number neither lends nor is
//! examined.
//!
//! On a run whose spectra carry 1/K0 the test takes a 1/K0 term
//! (`rescore.shadow_im_tolerance`, default 0.03 since 0.17.0; 0 disables): a lender then counts only when its apex
//! 1/K0 lies within the tolerance of the candidate's, because two precursors co-isolated in
//! one diaPASEF slot but separated in mobility do not share fragment peaks. The apex 1/K0 of
//! each row is joined from its run's `psms_extracted` on `(candidate_id, peak_rank)`
//! (streaming, filtered to active keys, with an O(1) footer skip on 3D all-null files);
//! a row without one keeps the m/z-and-RT test alone, so with
//! the term off, and on every 3D run, the demotion is what it was.
//!
//! On scanning-quadrupole spectra the test can take a Q1 term (`rescore.shadow_q1`, off by
//! default), from each run's per-fragment Q1 decisions (`extract.q1_fragments`, the
//! `q1f_frag_class` and `q1f_frag_offset` lists of `psms_extracted`, and the window's reach,
//! step and offset tolerance from its report). The overlapping windows of a sweep put every
//! precursor in a window of its own, so co-isolation is read from the m/z instead: a lender
//! counts when the two precursors are closer than twice the calibrated window's reach (they
//! share a Q1 step). Each of the candidate's library fragments that a lender shares then
//! counts by where the candidate's patch saw its signal in Q1: 0 when the patch has none for
//! it (nothing was borrowed); 0 when its Q1 centre matches the candidate's expected one and
//! 1 when it matches the lender's, within the decision's offset tolerance; otherwise the
//! two-component split of its centre, `mu / d` (its offset from the candidate's centre over
//! the lender's, both in steps, clamped to 0..1); and 1 when the precursors are closer than
//! the offset tolerance, where Q1 cannot tell them apart, or the fragment has no Q1 profile;
//! the largest over the lenders sharing it.
//! The candidate is demoted when these add up to `min_shared`. A run without the decisions
//! keeps the window test, with a warning.
//!
//! Deterministic: rows are examined independently against one fragment index per lender
//! list, sorted once, and no floating-point value is reduced across rows.
use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use arrow::array::{Array, Float32Array, Float64Array, UInt32Array};
use mumdia_io::table::TableFile;
use rayon::prelude::*;

use super::prescan::WindowLookup;
use crate::stages::quant_pattern::{FastMap, FastSet};

/// What the demotion reads besides the scored rows: the library's fragments and, per run
/// (`source`), its isolation windows and, for the 1/K0 term, its `psms_extracted`.
pub struct ShadowInputs<'a> {
    pub lib_fragments: &'a str,
    /// `isolation_windows.parquet` of each run, indexed by `source`.
    pub isolation_windows: &'a [String],
    /// `psms_extracted.parquet` of each run, indexed by `source`, read only for the 1/K0
    /// term (`rescore.shadow_im_tolerance`). Empty when the caller has none.
    pub psms_extracted: &'a [String],
}

impl<'a> ShadowInputs<'a> {
    pub fn new(lib_fragments: &'a str, isolation_windows: &'a [String]) -> Self {
        ShadowInputs {
            lib_fragments,
            isolation_windows,
            psms_extracted: &[],
        }
    }

    /// With each run's `psms_extracted`, for the 1/K0 term.
    pub fn with_psms_extracted(mut self, psms_extracted: &'a [String]) -> Self {
        self.psms_extracted = psms_extracted;
        self
    }
}

/// Accepted lender inside an isolation window (32 B; 2 per cache line). `im` is `NaN` when absent.
#[derive(Clone, Copy)]
struct Lender {
    rt: f64,
    score: f64,
    im: f64,
    cid: u32,
    base: u32,
}

/// Accepted lender for Q1 shadow lookup (40 B, self-contained: zero global-array indirection).
#[derive(Clone, Copy)]
struct Q1Lender {
    pm: f64,
    rt: f64,
    score: f64,
    im: f64,
    cid: u32,
    base: u32,
}

/// The scored rows the demotion examines, all of length `n`.
pub struct ShadowRows<'a> {
    pub source: &'a [u32],
    pub cid: &'a [u32],
    pub base: &'a [u32],
    pub apex_rt: &'a [f64],
    pub precursor_mz: &'a [f64],
    pub score: &'a [f64],
    /// First-pass accepted targets (the possible lenders).
    pub accepted: &'a [bool],
    /// The peak each row selected (`selected_peak_rank`), which with `cid` finds the row's
    /// extracted row for the 1/K0 term.
    pub peak_rank: &'a [i32],
}

#[derive(Clone, Copy, Debug)]
pub struct ShadowParams {
    pub min_shared: usize,
    pub ppm: f64,
    pub rt_s: f64,
    pub region: usize,
    /// `rescore.shadow_im_tolerance`: the apex 1/K0 distance within which a lender counts;
    /// 0 is no 1/K0 term.
    pub im_tol: f64,
    /// `rescore.shadow_q1`: the Q1 term of scanning-quadrupole runs.
    pub q1: bool,
}

/// Sentinel in `Q1Run::spans[i].0` marking an examined key absent from `psms_extracted`
/// (or invalidated by a later duplicate row whose class/offset lengths disagreed).
const Q1_ABSENT: u32 = u32::MAX;

/// Flat CSR storage for one run's Q1 fragment decisions (`rescore.shadow_q1`).
/// `spans` is `(offset: u32, len: u32)` = 8 B (no 65,535-fragment-per-row cap).
struct Q1Run {
    reach: f64,
    step: f64,
    tol: f64,
    /// Unique examined `(candidate_id, peak_rank)` keys, sorted ascending.
    keys: Vec<(u32, i32)>,
    /// Parallel to `keys`: `(start, len)` into `cls` and `off`, or `(Q1_ABSENT, 0)`.
    spans: Vec<(u32, u32)>,
    cls: Vec<f32>,
    off: Vec<f32>,
}

impl Q1Run {
    #[inline]
    fn get(&self, cid: u32, peak_rank: i32) -> Option<(&[f32], &[f32])> {
        let idx = self.keys.binary_search(&(cid, peak_rank)).ok()?;
        let (start, len) = self.spans[idx];
        if start == Q1_ABSENT {
            return None;
        }
        let s = start as usize;
        let e = s + len as usize;
        Some((&self.cls[s..e], &self.off[s..e]))
    }

    #[cfg(test)]
    fn from_map(
        reach: f64,
        step: f64,
        tol: f64,
        map: HashMap<(u32, i32), (Vec<f32>, Vec<f32>)>,
    ) -> Self {
        let mut pairs: Vec<_> = map.into_iter().collect();
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut keys = Vec::with_capacity(pairs.len());
        let mut spans = Vec::with_capacity(pairs.len());
        let mut cls = Vec::new();
        let mut off = Vec::new();
        for (k, (c, o)) in pairs {
            keys.push(k);
            if c.len() == o.len() {
                let s = cls.len() as u32;
                let l = c.len() as u32;
                cls.extend_from_slice(&c);
                off.extend_from_slice(&o);
                spans.push((s, l));
            } else {
                spans.push((Q1_ABSENT, 0));
            }
        }
        Q1Run {
            reach,
            step,
            tol,
            keys,
            spans,
            cls,
            off,
        }
    }
}

/// What a shared fragment counts for under the Q1 term (the module doc): its class and Q1
/// offset `mu` (steps) in the candidate's decision, and `d`, the lender's precursor m/z
/// minus the candidate's, in steps. Assigned whole to the precursor whose centre it matches
/// within the decision's offset tolerance `tol`, split `mu / d` when it matches neither
/// (or both), and counted whole when the two centres are within `tol` of each other.
fn q1_borrowed(class: f32, mu: f32, d: f64, tol: f64) -> f64 {
    if class == 0.0 {
        return 0.0;
    }
    if !mu.is_finite() || d.abs() <= tol {
        return 1.0;
    }
    let mu = mu as f64;
    match ((mu - d).abs() <= tol, mu.abs() <= tol) {
        (true, false) => 1.0,
        (false, true) => 0.0,
        _ => (mu / d).clamp(0.0, 1.0),
    }
}

/// The Q1 term of one run (`rescore.shadow_q1`), `None` when the run has no decisions (with
/// a warning). Reads the lists only for run `s`'s `examined` rows into flat CSR buffers.
fn load_q1_run(
    s: usize,
    rows: &ShadowRows,
    inputs: &ShadowInputs,
    examined: &[usize],
) -> Result<Option<Q1Run>> {
    let Some(path) = inputs.psms_extracted.get(s) else {
        tracing::warn!(
            run = s,
            "rescore: shadow_q1 is set, but this rescore has no psms_extracted for the \
             run; its shadow test keeps the isolation-window term"
        );
        return Ok(None);
    };
    let report = format!("{path}.report.json");
    let q = std::path::Path::new(&report)
        .exists()
        .then(|| mumdia_io::json::read_json(&report).ok())
        .flatten()
        .map(|r: serde_json::Value| r["params"]["q1_fragments"].clone())
        .filter(|q| !q.is_null());
    // Check report JSON metadata BEFORE opening `TableFile` (avoids footer parse when absent).
    let Some(q) = q else {
        tracing::warn!(
            psms_extracted = %path,
            "rescore: shadow_q1 is set, but this run's psms_extracted carries no \
             per-fragment Q1 decisions (extract.q1_fragments); its shadow test keeps \
             the isolation-window term"
        );
        return Ok(None);
    };
    let t = if std::path::Path::new(path).exists() {
        Some(TableFile::open(path)?)
    } else {
        None
    };
    let Some(t) = t.filter(|t| t.has_column("q1f_frag_class")) else {
        tracing::warn!(
            psms_extracted = %path,
            "rescore: shadow_q1 is set, but this run's psms_extracted carries no \
             per-fragment Q1 decisions (extract.q1_fragments); its shadow test keeps \
             the isolation-window term"
        );
        return Ok(None);
    };
    let num = |v: &serde_json::Value| v.as_f64().filter(|x| x.is_finite() && *x > 0.0);
    let (Some(reach), Some(step), Some(tol)) = (
        num(&q["reach_mz"]),
        num(&q["step_mz"]),
        num(&q["tolerances"]["offset_steps"]),
    ) else {
        bail!("shadow: {report}: q1_fragments has no reach, step or offset tolerance");
    };
    let mut keys: Vec<(u32, i32)> = examined
        .iter()
        .map(|&i| (rows.cid[i], rows.peak_rank[i]))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let mut spans = vec![(Q1_ABSENT, 0u32); keys.len()];
    let mut cls_buf: Vec<f32> = Vec::new();
    let mut off_buf: Vec<f32> = Vec::new();
    if !keys.is_empty() {
        if let Ok(rg_stats) = t.row_group_list_stats("q1f_frag_class") {
            let total_vals: u64 = rg_stats
                .iter()
                .map(mumdia_io::table::ListRowGroupStats::non_null_est)
                .sum();
            let total_rows: u64 = rg_stats.iter().map(|st| st.rows as u64).sum();
            if total_rows > 0 {
                let est = ((u128::from(total_vals) * keys.len() as u128) / u128::from(total_rows))
                    .min(u128::from(u32::MAX - 1)) as usize;
                let cap = est.min(keys.len().saturating_mul(64));
                cls_buf.reserve(cap);
                off_buf.reserve(cap);
            }
        }
        let mut unique_cids: Vec<u32> = keys.iter().map(|&(c, _)| c).collect();
        unique_cids.dedup();
        let rg_spans = candidate_row_group_spans(&t, &unique_cids);
        let mut pos = 0usize;
        let mut fallback: Option<FastMap<(u32, i32), usize>> = None;
        for (first, nrows) in rg_spans {
            let sub = if first == 0 && nrows == t.nrows {
                None
            } else {
                Some(t.span(first, nrows)?)
            };
            let reader = sub.as_ref().unwrap_or(&t);
            reader.for_each_batch(
                Some(&[
                    "candidate_id",
                    "peak_rank",
                    "q1f_frag_class",
                    "q1f_frag_offset",
                ]),
                1 << 16,
                |b| {
                    let col = |n: &str| -> Result<&arrow::array::ArrayRef> {
                        Ok(b.column(b.schema().index_of(n)?))
                    };
                    let cid = col("candidate_id")?
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .context("shadow: psms_extracted.candidate_id is not u32")?;
                    let rank = col("peak_rank")?
                        .as_any()
                        .downcast_ref::<arrow::array::Int32Array>()
                        .context("shadow: psms_extracted.peak_rank is not i32")?;
                    let cls =
                        mumdia_io::table::ListF32::of(col("q1f_frag_class")?, "q1f_frag_class")?;
                    let off =
                        mumdia_io::table::ListF32::of(col("q1f_frag_offset")?, "q1f_frag_offset")?;
                    for k in 0..b.num_rows() {
                        let key = (cid.value(k), rank.value(k));
                        let idx_opt = if let Some(map) = fallback.as_ref() {
                            map.get(&key).copied()
                        } else {
                            if pos < keys.len() && keys[pos] < key {
                                pos += keys[pos..].partition_point(|&x| x < key);
                            }
                            if pos < keys.len() && keys[pos] == key {
                                Some(pos)
                            } else if pos > 0 && key <= keys[pos - 1] {
                                // File is not globally sorted by (cid, peak_rank); build FastMap once.
                                let map = fallback.insert(
                                    keys.iter().enumerate().map(|(i, &kk)| (kk, i)).collect(),
                                );
                                map.get(&key).copied()
                            } else {
                                None
                            }
                        };
                        let Some(idx) = idx_opt else {
                            continue;
                        };
                        let cs = cls.row_slice(k, "q1f_frag_class")?;
                        let os = off.row_slice(k, "q1f_frag_offset")?;
                        if cs.len() != os.len() {
                            spans[idx] = (Q1_ABSENT, 0);
                            continue;
                        }
                        let (prev_start, prev_len) = spans[idx];
                        if prev_start != Q1_ABSENT && prev_len as usize == cs.len() {
                            let s0 = prev_start as usize;
                            let l0 = prev_len as usize;
                            cls_buf[s0..s0 + l0].copy_from_slice(cs);
                            off_buf[s0..s0 + l0].copy_from_slice(os);
                        } else {
                            let start = u32::try_from(cls_buf.len())
                                .context("shadow: q1f_frag_class buffer exceeds u32::MAX values")?;
                            if start == Q1_ABSENT {
                                bail!("shadow: q1f_frag_class buffer reached sentinel offset");
                            }
                            let len = u32::try_from(cs.len())
                                .context("shadow: q1f_frag_class row exceeds u32::MAX values")?;
                            start
                                .checked_add(len)
                                .filter(|&end| end != Q1_ABSENT)
                                .context(
                                    "shadow: q1f_frag_class buffer exceeds u32::MAX - 1 values",
                                )?;
                            cls_buf.extend_from_slice(cs);
                            off_buf.extend_from_slice(os);
                            spans[idx] = (start, len);
                        }
                    }
                    Ok(())
                },
            )?;
        }
    }
    Ok(Some(Q1Run {
        reach: 2.0 * reach,
        step,
        tol,
        keys,
        spans,
        cls: cls_buf,
        off: off_buf,
    }))
}

/// Filtered apex 1/K0 values for one run's active (`examined ∪ accepted`) `(cid, peak_rank)`
/// keys, sorted ascending by key; `f64::NAN` marks absent values (16 B/active key, 2 allocs).
struct RunApexIm {
    keys: Vec<(u32, i32)>,
    vals: Vec<f64>,
}

impl RunApexIm {
    fn empty() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, cid: u32, peak_rank: i32) -> f64 {
        if self.keys.is_empty() {
            return f64::NAN;
        }
        match self.keys.binary_search(&(cid, peak_rank)) {
            Ok(idx) => self.vals[idx],
            Err(_) => f64::NAN,
        }
    }
}

/// O(1) Parquet footer check: returns `true` when `apex_im` is absent, the table is empty,
/// or every non-empty row group records `null_count >= num_rows` for `apex_im`. Falls back to
/// `Ok(false)` (streaming scan) whenever statistics are missing.
fn apex_im_is_all_null_from_footer(path: &str) -> Result<bool> {
    use parquet::file::metadata::ParquetMetaDataReader;
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let meta = ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .with_context(|| format!("reading parquet footer {path}"))?;
    let descr = meta.file_metadata().schema_descr();
    let Some(col_idx) = (0..descr.num_columns()).find(|&c| descr.column(c).name() == "apex_im")
    else {
        return Ok(true);
    };
    if meta.file_metadata().num_rows() <= 0 || meta.num_row_groups() == 0 {
        return Ok(true);
    }
    for g in 0..meta.num_row_groups() {
        let rg = meta.row_group(g);
        let rg_rows = rg.num_rows().max(0) as u64;
        if rg_rows == 0 {
            continue;
        }
        let all_null = rg
            .column(col_idx)
            .statistics()
            .and_then(|s| s.null_count_opt())
            .is_some_and(|nc| nc >= rg_rows);
        if !all_null {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Stream one run's `psms_extracted.parquet` and retain only `apex_im` values for its active
/// (`examined ∪ accepted`) `(cid, peak_rank)` keys (last non-null wins on duplicates).
fn load_run_apex_im(
    path: &str,
    examined: &[usize],
    accepted: &[usize],
    rows: &ShadowRows,
) -> Result<RunApexIm> {
    if !std::path::Path::new(path).exists() {
        tracing::warn!(
            psms_extracted = %path,
            "rescore: no psms_extracted for the shadow test's 1/K0 term of this run"
        );
        return Ok(RunApexIm::empty());
    }
    if examined.is_empty() || accepted.is_empty() || apex_im_is_all_null_from_footer(path)? {
        return Ok(RunApexIm::empty());
    }
    let mut keys: Vec<(u32, i32)> = Vec::with_capacity(examined.len() + accepted.len());
    for &i in examined.iter().chain(accepted.iter()) {
        keys.push((rows.cid[i], rows.peak_rank[i]));
    }
    keys.sort_unstable();
    keys.dedup();
    let mut vals = vec![f64::NAN; keys.len()];
    let t = TableFile::open(path)?;
    if !t.has_column("apex_im") {
        return Ok(RunApexIm::empty());
    }
    let has_rank = t.has_column("peak_rank");
    let cols: &[&str] = if has_rank {
        &["candidate_id", "peak_rank", "apex_im"]
    } else {
        &["candidate_id", "apex_im"]
    };
    let mut any_non_null = false;
    t.for_each_batch(Some(cols), 1 << 16, |b| {
        let col =
            |n: &str| -> Result<&arrow::array::ArrayRef> { Ok(b.column(b.schema().index_of(n)?)) };
        let im_arr = col("apex_im")?
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("shadow: psms_extracted.apex_im is not f64")?;
        if im_arr.null_count() == im_arr.len() {
            return Ok(());
        }
        let cid_arr = col("candidate_id")?
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("shadow: psms_extracted.candidate_id is not u32")?;
        let rank_arr = if has_rank {
            Some(
                col("peak_rank")?
                    .as_any()
                    .downcast_ref::<arrow::array::Int32Array>()
                    .context("shadow: psms_extracted.peak_rank is not i32")?,
            )
        } else {
            None
        };
        let has_nulls = im_arr.null_count() > 0;
        let mut pos = 0usize;
        for k in 0..b.num_rows() {
            if has_nulls && im_arr.is_null(k) {
                continue;
            }
            let key = (cid_arr.value(k), rank_arr.map_or(0, |r| r.value(k)));
            let v = im_arr.value(k);
            if pos < keys.len() && keys[pos] < key {
                pos += keys[pos..].partition_point(|&x| x < key);
            }
            if pos < keys.len() && keys[pos] == key {
                vals[pos] = v;
                any_non_null = true;
            } else if pos > 0 && key <= keys[pos - 1] {
                if let Ok(idx) = keys.binary_search(&key) {
                    vals[idx] = v;
                    any_non_null = true;
                }
            }
        }
        Ok(())
    })?;
    if !any_non_null {
        return Ok(RunApexIm::empty());
    }
    Ok(RunApexIm { keys, vals })
}

/// Isolation windows of one run, each known by its row in the table.
fn read_windows(path: &str) -> Result<WindowLookup> {
    let t = TableFile::open(path).with_context(|| format!("shadow: isolation windows {path}"))?;
    let lo = t.f64("lower")?;
    let hi = t.f64("upper")?;
    let id: Vec<u32> = (0..lo.len() as u32).collect();
    Ok(WindowLookup::new(&id, &lo, &hi))
}

/// Every window holding `mz` (`lower <= mz < upper`), ascending. One on a scheme of disjoint
/// windows; more where windows overlap (the edges of adjacent windows, a staggered or a
/// nested scheme, a scanning-quadrupole sweep, diaPASEF slots that share an m/z range), and
/// extract reads a precursor's evidence from each of them. The last window starting at or
/// below the m/z alone, which this used to be, indexed a lender in the overlap of two windows
/// in the upper one only, and found none for a precursor in the outer part of a nested pair.
fn windows_of(w: &WindowLookup, mz: f64) -> Vec<u32> {
    let mut out = Vec::new();
    w.containing(mz, |id| {
        out.push(id);
        false
    });
    out.sort_unstable();
    out
}

const CID_BITSET_MAX_BITS: u64 = 1 << 28; // 32 MiB max

enum CidBitset {
    Bits { base: u32, bits: Vec<u64> },
    Hashed(FastSet<u32>),
}

impl CidBitset {
    /// Builds from sorted-unique ascending `sorted`. Uses a `base`-shifted dense bitset
    /// whenever `top - base + 1 <= 2^28` (<= 32 MiB); `FastSet` fallback otherwise.
    fn from_sorted(sorted: &[u32]) -> Self {
        debug_assert!(sorted.windows(2).all(|w| w[0] < w[1]));
        let (Some(&base), Some(&top)) = (sorted.first(), sorted.last()) else {
            return Self::Bits {
                base: 0,
                bits: Vec::new(),
            };
        };
        let span = u64::from(top - base) + 1;
        if span > CID_BITSET_MAX_BITS {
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
            Self::Hashed(s) => s.contains(&c),
        }
    }
}

/// Coalesced row-group spans covering sorted `want_cids`, with a `lo.is_finite() &&
/// hi.is_finite() && lo <= hi` NaN guard.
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
            let skip = match (st.min, st.max) {
                (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => {
                    !has_any(lo, hi)
                }
                _ => false,
            };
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

#[derive(Clone, Copy)]
enum FragSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> FragSlice<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_f64(self, i: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[i]),
            Self::F64(s) => s[i],
        }
    }

    #[inline]
    fn push_indexed(self, idx: u32, out: &mut Vec<(f64, u32)>) {
        match self {
            Self::F32(s) => out.extend(s.iter().map(|&m| (f64::from(m), idx))),
            Self::F64(s) => out.extend(s.iter().map(|&m| (m, idx))),
        }
    }

    #[inline]
    fn any_in_range(self, lo: f64, hi: f64) -> bool {
        match self {
            Self::F32(s) => s.iter().any(|&m| {
                let v = f64::from(m);
                v >= lo && v <= hi
            }),
            Self::F64(s) => s.iter().any(|&m| m >= lo && m <= hi),
        }
    }
}

enum FragOffs {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl FragOffs {
    #[inline]
    fn range(&self, idx: usize) -> std::ops::Range<usize> {
        match self {
            Self::U32(v) => v[idx] as usize..v[idx + 1] as usize,
            Self::U64(v) => v[idx] as usize..v[idx + 1] as usize,
        }
    }

    #[inline]
    fn push_usize(&mut self, val: usize) {
        match self {
            Self::U32(v) => v.push(val as u32),
            Self::U64(v) => v.push(val as u64),
        }
    }

    #[inline]
    fn pop(&mut self) {
        match self {
            Self::U32(v) => {
                v.pop();
            }
            Self::U64(v) => {
                v.pop();
            }
        }
    }
}

enum FragMz {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl FragMz {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    #[inline]
    fn slice(&self, r: std::ops::Range<usize>) -> FragSlice<'_> {
        match self {
            Self::F32(v) => FragSlice::F32(&v[r]),
            Self::F64(v) => FragSlice::F64(&v[r]),
        }
    }
}

/// Flat CSR store of needed library fragments in exact library row order.
/// `cids` is sorted ascending (unique); `offs` has length `cids.len() + 1`.
struct FragStore {
    cids: Vec<u32>,
    offs: FragOffs,
    mz: FragMz,
}

impl FragStore {
    fn empty() -> Self {
        Self {
            cids: Vec::new(),
            offs: FragOffs::U32(vec![0]),
            mz: FragMz::F64(Vec::new()),
        }
    }

    #[inline]
    fn get(&self, cid: u32) -> Option<FragSlice<'_>> {
        let idx = self.cids.binary_search(&cid).ok()?;
        Some(self.mz.slice(self.offs.range(idx)))
    }

    #[cfg(test)]
    fn from_map(map: &HashMap<u32, Vec<f64>>) -> Self {
        let mut pairs: Vec<(u32, &[f64])> = map.iter().map(|(&c, v)| (c, v.as_slice())).collect();
        pairs.sort_unstable_by_key(|&(c, _)| c);
        let mut cids = Vec::with_capacity(pairs.len());
        let mut offs = Vec::with_capacity(pairs.len() + 1);
        let mut mz = Vec::new();
        offs.push(0u32);
        for (c, fs) in pairs {
            cids.push(c);
            mz.extend_from_slice(fs);
            offs.push(mz.len() as u32);
        }
        Self {
            cids,
            offs: FragOffs::U32(offs),
            mz: FragMz::F64(mz),
        }
    }
}

struct PartFrags {
    cids: Vec<u32>,
    offs: Vec<usize>,
    mz: FragMz,
    monotonic: bool,
}

fn pack_sorted_frags_f32(mut entries: Vec<(u32, u64, f32)>) -> FragStore {
    if entries.is_empty() {
        return FragStore::empty();
    }
    entries.par_sort_unstable_by_key(|e| (e.0, e.1));
    let total_vals = entries.len();
    let mut cids = Vec::new();
    let mut offs = if total_vals <= u32::MAX as usize {
        FragOffs::U32(vec![0u32])
    } else {
        FragOffs::U64(vec![0u64])
    };
    let mut mz = Vec::with_capacity(total_vals);
    for (c, _, m) in entries {
        if cids.last() != Some(&c) {
            if !cids.is_empty() {
                offs.push_usize(mz.len());
            }
            cids.push(c);
        }
        mz.push(m);
    }
    if !cids.is_empty() {
        offs.push_usize(mz.len());
    }
    FragStore {
        cids,
        offs,
        mz: FragMz::F32(mz),
    }
}

fn pack_sorted_frags_f64(mut entries: Vec<(u32, u64, f64)>) -> FragStore {
    if entries.is_empty() {
        return FragStore::empty();
    }
    entries.par_sort_unstable_by_key(|e| (e.0, e.1));
    let total_vals = entries.len();
    let mut cids = Vec::new();
    let mut offs = if total_vals <= u32::MAX as usize {
        FragOffs::U32(vec![0u32])
    } else {
        FragOffs::U64(vec![0u64])
    };
    let mut mz = Vec::with_capacity(total_vals);
    for (c, _, m) in entries {
        if cids.last() != Some(&c) {
            if !cids.is_empty() {
                offs.push_usize(mz.len());
            }
            cids.push(c);
        }
        mz.push(m);
    }
    if !cids.is_empty() {
        offs.push_usize(mz.len());
    }
    FragStore {
        cids,
        offs,
        mz: FragMz::F64(mz),
    }
}

/// Library fragment m/z of every candidate in `need_cids`, in exact library row order,
/// decoded via row-group pruning and parallel `row_parts` into a flat CSR [`FragStore`].
fn read_fragments(path: &str, need_cids: &[u32], need_bits: &CidBitset) -> Result<FragStore> {
    read_fragments_with_par_threshold(path, need_cids, need_bits, 1 << 20)
}

/// Pack ordered `parts` into at most `max_buckets` contiguous, order-preserving worker
/// buckets balanced by row count. Keeps concurrent Parquet readers bounded even when
/// row-group pruning yields thousands of disjoint small spans.
fn pack_ordered_buckets(parts: Vec<TableFile>, max_buckets: usize) -> Vec<Vec<TableFile>> {
    let max_buckets = max_buckets.max(1);
    if parts.is_empty() {
        return Vec::new();
    }
    if max_buckets == 1 {
        return vec![parts];
    }
    if parts.len() <= max_buckets {
        return parts.into_iter().map(|p| vec![p]).collect();
    }
    let mut remaining_rows: usize = parts.iter().map(|p| p.nrows).sum();
    let mut buckets: Vec<Vec<TableFile>> = Vec::with_capacity(max_buckets);
    let mut cur: Vec<TableFile> = Vec::new();
    let mut cur_rows = 0usize;
    for part in parts {
        let r = part.nrows;
        let rem_buckets = max_buckets - buckets.len();
        if !cur.is_empty() && rem_buckets > 1 {
            let bucket_target = remaining_rows.div_ceil(rem_buckets).max(1);
            if cur_rows >= bucket_target
                || (cur_rows + r > bucket_target && cur_rows.saturating_mul(2) >= bucket_target)
            {
                buckets.push(std::mem::take(&mut cur));
                remaining_rows = remaining_rows.saturating_sub(cur_rows);
                cur_rows = 0;
            }
        }
        cur_rows += r;
        cur.push(part);
    }
    if !cur.is_empty() {
        buckets.push(cur);
    }
    buckets
}

fn read_fragments_with_par_threshold(
    path: &str,
    need_cids: &[u32],
    need_bits: &CidBitset,
    par_threshold: usize,
) -> Result<FragStore> {
    let t = TableFile::open(path).with_context(|| format!("shadow: library fragments {path}"))?;
    if need_cids.is_empty() {
        return Ok(FragStore::empty());
    }
    let mz_idx = t
        .schema
        .index_of("mz")
        .map_err(|_| anyhow::anyhow!("shadow: lib_fragments has no column 'mz'"))?;
    let is_f32 = match t.schema.field(mz_idx).data_type() {
        arrow::datatypes::DataType::Float32 => true,
        arrow::datatypes::DataType::Float64 => false,
        _ => bail!("shadow: lib_fragments.mz is neither f64 nor f32"),
    };
    if t.schema.index_of("candidate_id").is_err() {
        bail!("shadow: lib_fragments has no column 'candidate_id'");
    }
    let spans = candidate_row_group_spans(&t, need_cids);
    if spans.is_empty() {
        return Ok(FragStore::empty());
    }
    let span_rows: usize = spans.iter().map(|&(_, r)| r).sum();
    let split = span_rows >= par_threshold && rayon::current_num_threads() > 1;
    let max_parts = if split {
        rayon::current_num_threads().clamp(1, 8)
    } else {
        1
    };
    let target_rows = span_rows.div_ceil(max_parts).max(1);
    let mut parts: Vec<TableFile> = Vec::new();
    for &(first, nrows) in &spans {
        let sub = t.span(first, nrows)?;
        if split && nrows > target_rows {
            let k = nrows.div_ceil(target_rows).clamp(1, max_parts);
            parts.extend(sub.row_parts(k)?);
        } else {
            parts.push(sub);
        }
    }
    let buckets = pack_ordered_buckets(parts, max_parts);
    let decoded: Vec<PartFrags> = buckets
        .par_iter()
        .map(|bucket| -> Result<PartFrags> {
            let mut cids: Vec<u32> = Vec::new();
            let mut offs: Vec<usize> = vec![0];
            let mut mz = if is_f32 {
                FragMz::F32(Vec::new())
            } else {
                FragMz::F64(Vec::new())
            };
            let mut monotonic = true;
            let mut prev_cid: Option<(u32, bool)> = None;
            let mut last_kept_cid: Option<u32> = None;
            for part in bucket {
                part.for_each_batch(Some(&["candidate_id", "mz"]), 1 << 20, |b| {
                    let ci = b.schema().index_of("candidate_id")?;
                    let mi = b.schema().index_of("mz")?;
                    let cid = b
                        .column(ci)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .context("shadow: lib_fragments.candidate_id is not u32")?;
                    let mzc = b.column(mi);
                    match &mut mz {
                        FragMz::F32(dst) => {
                            let a = mzc
                                .as_any()
                                .downcast_ref::<Float32Array>()
                                .context("shadow: lib_fragments.mz is not f32")?;
                            let vals = a.values();
                            for (i, &c) in cid.values().iter().enumerate() {
                                let keep = match prev_cid {
                                    Some((pc, pk)) if pc == c => pk,
                                    _ => {
                                        let k = need_bits.contains(c);
                                        prev_cid = Some((c, k));
                                        k
                                    }
                                };
                                if !keep {
                                    continue;
                                }
                                match last_kept_cid {
                                    Some(lc) if lc == c => {}
                                    Some(lc) => {
                                        if c < lc {
                                            monotonic = false;
                                        }
                                        offs.push(dst.len());
                                        cids.push(c);
                                        last_kept_cid = Some(c);
                                    }
                                    None => {
                                        cids.push(c);
                                        last_kept_cid = Some(c);
                                    }
                                }
                                dst.push(vals[i]);
                            }
                        }
                        FragMz::F64(dst) => {
                            let a = mzc
                                .as_any()
                                .downcast_ref::<Float64Array>()
                                .context("shadow: lib_fragments.mz is not f64")?;
                            let vals = a.values();
                            for (i, &c) in cid.values().iter().enumerate() {
                                let keep = match prev_cid {
                                    Some((pc, pk)) if pc == c => pk,
                                    _ => {
                                        let k = need_bits.contains(c);
                                        prev_cid = Some((c, k));
                                        k
                                    }
                                };
                                if !keep {
                                    continue;
                                }
                                match last_kept_cid {
                                    Some(lc) if lc == c => {}
                                    Some(lc) => {
                                        if c < lc {
                                            monotonic = false;
                                        }
                                        offs.push(dst.len());
                                        cids.push(c);
                                        last_kept_cid = Some(c);
                                    }
                                    None => {
                                        cids.push(c);
                                        last_kept_cid = Some(c);
                                    }
                                }
                                dst.push(vals[i]);
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            if !cids.is_empty() {
                offs.push(mz.len());
            }
            Ok(PartFrags {
                cids,
                offs,
                mz,
                monotonic,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut all_mono = true;
    let mut prev_last: Option<u32> = None;
    let mut total_cids = 0usize;
    let mut total_vals = 0usize;
    for p in &decoded {
        if p.cids.is_empty() {
            continue;
        }
        if !p.monotonic {
            all_mono = false;
            break;
        }
        if let Some(pl) = prev_last {
            if pl > p.cids[0] {
                all_mono = false;
                break;
            }
            if pl == p.cids[0] {
                total_cids -= 1;
            }
        }
        total_cids += p.cids.len();
        total_vals += p.mz.len();
        prev_last = p.cids.last().copied();
    }

    if all_mono {
        if total_cids == 0 {
            return Ok(FragStore::empty());
        }
        let mut cids = Vec::with_capacity(total_cids);
        let mut offs = if total_vals <= u32::MAX as usize {
            FragOffs::U32(Vec::with_capacity(total_cids + 1))
        } else {
            FragOffs::U64(Vec::with_capacity(total_cids + 1))
        };
        offs.push_usize(0);
        let mut mz = if is_f32 {
            FragMz::F32(Vec::with_capacity(total_vals))
        } else {
            FragMz::F64(Vec::with_capacity(total_vals))
        };
        for p in decoded {
            if p.cids.is_empty() {
                continue;
            }
            let base = mz.len();
            match (&mut mz, p.mz) {
                (FragMz::F32(dst), FragMz::F32(src)) => dst.extend_from_slice(&src),
                (FragMz::F64(dst), FragMz::F64(src)) => dst.extend_from_slice(&src),
                _ => unreachable!("part mz dtype matches schema check"),
            }
            let skip_first = cids.last() == Some(&p.cids[0]);
            if skip_first {
                offs.pop();
                for &o in &p.offs[1..] {
                    offs.push_usize(base + o);
                }
                cids.extend_from_slice(&p.cids[1..]);
            } else {
                for &o in &p.offs[1..] {
                    offs.push_usize(base + o);
                }
                cids.extend_from_slice(&p.cids);
            }
        }
        Ok(FragStore { cids, offs, mz })
    } else if is_f32 {
        let mut entries: Vec<(u32, u64, f32)> = Vec::new();
        let mut seq = 0u64;
        for p in decoded {
            let FragMz::F32(src) = p.mz else {
                unreachable!("part mz dtype matches schema check");
            };
            for (gi, &c) in p.cids.iter().enumerate() {
                for &m in &src[p.offs[gi]..p.offs[gi + 1]] {
                    entries.push((c, seq, m));
                    seq += 1;
                }
            }
        }
        Ok(pack_sorted_frags_f32(entries))
    } else {
        let mut entries: Vec<(u32, u64, f64)> = Vec::new();
        let mut seq = 0u64;
        for p in decoded {
            let FragMz::F64(src) = p.mz else {
                unreachable!("part mz dtype matches schema check");
            };
            for (gi, &c) in p.cids.iter().enumerate() {
                for &m in &src[p.offs[gi]..p.offs[gi + 1]] {
                    entries.push((c, seq, m));
                    seq += 1;
                }
            }
        }
        Ok(pack_sorted_frags_f64(entries))
    }
}

/// Compact Structure-of-Arrays fragment m/z index (12 B/entry vs 16 B padded tuple),
/// ascending by `mz` (ties by `lender`). Binary search touches only dense `mz: Vec<f64>`.
#[derive(Default)]
struct FragIndex {
    mz: Vec<f64>,
    lender: Vec<u32>,
}

impl FragIndex {
    fn from_slice(cands: &[Lender], base_idx: usize, frags: &FragStore) -> FragIndex {
        let total: usize = cands
            .iter()
            .filter_map(|c| frags.get(c.cid))
            .map(FragSlice::len)
            .sum();
        if total == 0 {
            return FragIndex::default();
        }
        let mut pairs: Vec<(f64, u32)> = Vec::with_capacity(total);
        for (local, c) in cands.iter().enumerate() {
            if let Some(f) = frags.get(c.cid) {
                let idx = (base_idx + local) as u32;
                f.push_indexed(idx, &mut pairs);
            }
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut mz = Vec::with_capacity(pairs.len());
        let mut lender = Vec::with_capacity(pairs.len());
        for (m, l) in pairs {
            mz.push(m);
            lender.push(l);
        }
        FragIndex { mz, lender }
    }
}

const WINDOW_BLOCK_LENDERS: usize = 64;

struct WindowIndex {
    cands: Vec<Lender>,
    /// One L1-hot SoA [`FragIndex`] per contiguous 64-lender slice of RT-sorted `cands`.
    /// Stored `lender` indices are global indices into `self.cands`.
    blocks: Vec<FragIndex>,
}

impl WindowIndex {
    fn build(cands: Vec<Lender>, frags: &FragStore) -> WindowIndex {
        let blocks: Vec<FragIndex> = cands
            .chunks(WINDOW_BLOCK_LENDERS)
            .enumerate()
            .map(|(bi, slice)| FragIndex::from_slice(slice, bi * WINDOW_BLOCK_LENDERS, frags))
            .collect();
        WindowIndex { cands, blocks }
    }
}

fn block_has_match(ix: &FragIndex, f: f64, tol: f64, lends: impl Fn(usize) -> bool) -> bool {
    let p = ix.mz.partition_point(|&m| m < f);
    ix.mz[p..]
        .iter()
        .zip(&ix.lender[p..])
        .take_while(|(&m, _)| (m - f).abs() <= tol)
        .any(|(_, &l)| lends(l as usize))
        || ix.mz[..p]
            .iter()
            .zip(&ix.lender[..p])
            .rev()
            .take_while(|(&m, _)| (f - m).abs() <= tol)
            .any(|(_, &l)| lends(l as usize))
}

/// The window test of row `i` (the module doc) against the RT-blocked lenders of one
/// isolation window. `im_i` is `f64::NAN` when absent.
fn window_shadow(
    i: usize,
    rows: &ShadowRows,
    wi: &WindowIndex,
    own: FragSlice<'_>,
    frags: &FragStore,
    im_i: f64,
    prm: ShadowParams,
) -> bool {
    let rt = rows.apex_rt[i];
    let lo = wi.cands.partition_point(|c| c.rt < rt - prm.rt_s);
    let hi = lo
        + wi.cands[lo..].partition_point(|c| {
            c.rt.partial_cmp(&(rt + prm.rt_s)) != Some(std::cmp::Ordering::Greater)
        });
    if lo == hi {
        return false;
    }
    let lends = |p: usize| {
        if p < lo || p >= hi {
            return false;
        }
        let c = &wi.cands[p];
        if c.cid == rows.cid[i] || c.base == rows.base[i] || c.score <= rows.score[i] {
            return false;
        }
        // The 1/K0 term: NaN on either side evaluates `!= Some(Greater) == true` identically to Option::None.
        (im_i - c.im).abs().partial_cmp(&prm.im_tol) != Some(std::cmp::Ordering::Greater)
    };
    // A row with no lending fragment at all is never demoted, also at `min_shared` 0.
    if prm.min_shared == 0 {
        return (lo..hi)
            .any(|p| lends(p) && frags.get(wi.cands[p].cid).is_some_and(|f| !f.is_empty()));
    }
    if own.len() < prm.min_shared {
        return false;
    }
    let (b_lo, b_hi) = (lo / WINDOW_BLOCK_LENDERS, (hi - 1) / WINDOW_BLOCK_LENDERS);
    let mut shared = 0usize;
    for idx in 0..own.len() {
        if shared + (own.len() - idx) < prm.min_shared {
            return false;
        }
        let f = own.get_f64(idx);
        let tol = f * prm.ppm * 1e-6;
        if (b_lo..=b_hi).any(|b| block_has_match(&wi.blocks[b], f, tol, lends)) {
            shared += 1;
            if shared >= prm.min_shared {
                return true;
            }
        }
    }
    false
}

/// [`window_shadow`] across multiple isolation windows that hold row `i`'s precursor m/z
/// (overlapping, staggered, nested, or scanning-quadrupole fallback): a fragment of `own` is
/// shared when any qualifying lender in any of those windows carries a fragment within `ppm`.
fn windows_shadow(
    i: usize,
    rows: &ShadowRows,
    win_lists: &[&WindowIndex],
    own: FragSlice<'_>,
    frags: &FragStore,
    im_i: f64,
    prm: ShadowParams,
) -> bool {
    let rt = rows.apex_rt[i];
    let active: Vec<(&WindowIndex, usize, usize)> = win_lists
        .iter()
        .filter_map(|&wi| {
            let lo = wi.cands.partition_point(|c| c.rt < rt - prm.rt_s);
            let hi = lo
                + wi.cands[lo..].partition_point(|c| {
                    c.rt.partial_cmp(&(rt + prm.rt_s)) != Some(std::cmp::Ordering::Greater)
                });
            (lo < hi).then_some((wi, lo, hi))
        })
        .collect();
    if active.is_empty() {
        return false;
    }
    let lends = |wi: &WindowIndex, lo: usize, hi: usize, p: usize| {
        if p < lo || p >= hi {
            return false;
        }
        let c = &wi.cands[p];
        if c.cid == rows.cid[i] || c.base == rows.base[i] || c.score <= rows.score[i] {
            return false;
        }
        (im_i - c.im).abs().partial_cmp(&prm.im_tol) != Some(std::cmp::Ordering::Greater)
    };
    if prm.min_shared == 0 {
        return active.iter().any(|&(wi, lo, hi)| {
            (lo..hi).any(|p| {
                lends(wi, lo, hi, p) && frags.get(wi.cands[p].cid).is_some_and(|f| !f.is_empty())
            })
        });
    }
    if own.len() < prm.min_shared {
        return false;
    }
    let mut shared = 0usize;
    for idx in 0..own.len() {
        if shared + (own.len() - idx) < prm.min_shared {
            return false;
        }
        let f = own.get_f64(idx);
        let tol = f * prm.ppm * 1e-6;
        if active.iter().any(|&(wi, lo, hi)| {
            let (b_lo, b_hi) = (lo / WINDOW_BLOCK_LENDERS, (hi - 1) / WINDOW_BLOCK_LENDERS);
            (b_lo..=b_hi).any(|b| block_has_match(&wi.blocks[b], f, tol, |p| lends(wi, lo, hi, p)))
        }) {
            shared += 1;
            if shared >= prm.min_shared {
                return true;
            }
        }
    }
    false
}

const Q1_MAX_DENSE_BINS: usize = 131_072;
const Q1_DIRECT_LENDER_LIMIT: usize = 32;

enum Q1Index {
    /// Normal path: dense RT bins of width `rt_s * (1 + 1e-6)`, each sorted ascending by `pm`.
    /// Because `rt_s / width < 1 - 9e-7` (far exceeding f64 rounding over <=131,072 bins),
    /// any lender within `|l.rt - rt| <= rt_s` is strictly guaranteed to lie in bins `b-1..=b+1`.
    Dense {
        origin: f64,
        rt_max: f64,
        width: f64,
        bins: Vec<Vec<Q1Lender>>,
    },
    /// Fallback for `rt_s <= 0`, non-finite `rt_s`, or extreme RT spans: single `pm`-sorted list.
    Single(Vec<Q1Lender>),
}

impl Q1Index {
    fn build(accepted: &[usize], rows: &ShadowRows, run_im: &RunApexIm, rt_s: f64) -> Q1Index {
        let mut lenders: Vec<Q1Lender> = accepted
            .iter()
            .map(|&i| Q1Lender {
                pm: rows.precursor_mz[i],
                rt: rows.apex_rt[i],
                score: rows.score[i],
                im: run_im.get(rows.cid[i], rows.peak_rank[i]),
                cid: rows.cid[i],
                base: rows.base[i],
            })
            .collect();
        if lenders.is_empty() {
            return Q1Index::Single(Vec::new());
        }
        let mut rt_min = f64::INFINITY;
        let mut rt_max = f64::NEG_INFINITY;
        for l in &lenders {
            rt_min = rt_min.min(l.rt);
            rt_max = rt_max.max(l.rt);
        }
        if rt_s.is_finite() && rt_s > 0.0 {
            let width = rt_s * (1.0 + 1e-6);
            if width.is_finite() {
                let span = ((rt_max - rt_min) / width).floor();
                if span.is_finite() && span >= 0.0 && span < Q1_MAX_DENSE_BINS as f64 {
                    let n_bins = span as usize + 1;
                    let mut bins: Vec<Vec<Q1Lender>> = vec![Vec::new(); n_bins];
                    for l in lenders {
                        let b = ((l.rt - rt_min) / width).floor();
                        let bi = if b <= 0.0 {
                            0
                        } else if b >= (n_bins - 1) as f64 {
                            n_bins - 1
                        } else {
                            b as usize
                        };
                        bins[bi].push(l);
                    }
                    for bin in &mut bins {
                        bin.sort_unstable_by(|a, b| a.pm.total_cmp(&b.pm).then(a.cid.cmp(&b.cid)));
                    }
                    return Q1Index::Dense {
                        origin: rt_min,
                        rt_max,
                        width,
                        bins,
                    };
                }
            }
        }
        lenders.sort_unstable_by(|a, b| a.pm.total_cmp(&b.pm).then(a.cid.cmp(&b.cid)));
        Q1Index::Single(lenders)
    }
}

/// The Q1 test of row `i` (the module doc): its co-isolated lenders by RT bin and precursor
/// m/z, and its shared fragments counted by where their signal sits in Q1.
fn q1_shadow(
    i: usize,
    rows: &ShadowRows,
    q: &Q1Run,
    q1_index: &Q1Index,
    frags: &FragStore,
    run_im: &RunApexIm,
    prm: ShadowParams,
) -> bool {
    let Some(own) = frags.get(rows.cid[i]) else {
        return false;
    };
    let (pm, rt, cid_i, base_i, score_i) = (
        rows.precursor_mz[i],
        rows.apex_rt[i],
        rows.cid[i],
        rows.base[i],
        rows.score[i],
    );
    let im_i = run_im.get(cid_i, rows.peak_rank[i]);
    let mut qual: Vec<(f64, FragSlice<'_>)> = Vec::new();
    let mut push_bin = |bin: &[Q1Lender]| {
        let lo = bin.partition_point(|l| l.pm < pm - q.reach);
        let hi = lo
            + bin[lo..].partition_point(|l| {
                l.pm.partial_cmp(&(pm + q.reach)) != Some(std::cmp::Ordering::Greater)
            });
        for l in &bin[lo..hi] {
            if (l.rt - rt).abs() > prm.rt_s
                || l.cid == cid_i
                || l.base == base_i
                || l.score <= score_i
                || (im_i - l.im).abs() > prm.im_tol
            {
                continue;
            }
            if let Some(lf) = frags.get(l.cid) {
                if !lf.is_empty() {
                    qual.push((l.pm, lf));
                }
            }
        }
    };
    match q1_index {
        Q1Index::Dense {
            origin,
            rt_max,
            width,
            bins,
        } => {
            if rt + prm.rt_s < *origin || rt - prm.rt_s > *rt_max {
                return false;
            }
            let b_c = ((rt - *origin) / *width).floor() as isize;
            let b_lo = (b_c - 1).max(0) as usize;
            let b_hi_i = (b_c + 1).min(bins.len() as isize - 1);
            if b_hi_i < 0 || b_lo > b_hi_i as usize {
                return false;
            }
            for bin in &bins[b_lo..=b_hi_i as usize] {
                push_bin(bin);
            }
        }
        Q1Index::Single(v) => push_bin(v),
    }
    // A row with no lending fragment at all is never demoted, also at `min_shared` 0.
    if qual.is_empty() {
        return false;
    }
    if prm.min_shared == 0 {
        return true;
    }
    let target = prm.min_shared as f64;
    if (own.len() as f64) < target - 1e-9 {
        return false;
    }
    let lists = q
        .get(cid_i, rows.peak_rank[i])
        .filter(|(c, o)| c.len() == own.len() && o.len() == own.len());
    let pool: Vec<(f64, u32)> = if qual.len() > Q1_DIRECT_LENDER_LIMIT {
        let cap: usize = qual.iter().map(|(_, lf)| lf.len()).sum();
        let mut p = Vec::with_capacity(cap);
        for (qi, &(_, lf)) in qual.iter().enumerate() {
            lf.push_indexed(qi as u32, &mut p);
        }
        p.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        p
    } else {
        Vec::new()
    };
    let mut total = 0.0f64;
    for k in 0..own.len() {
        if total + ((own.len() - k) as f64) < target - 1e-9 {
            return false;
        }
        // Only `c[k] == 0.0` is unconditionally zero; never skip on `o[k]` because `|d| <= tol` overrides it.
        if let Some((c, _)) = lists {
            if c[k] == 0.0 {
                continue;
            }
        }
        let f = own.get_f64(k);
        let tol = f * prm.ppm * 1e-6;
        let (f_lo, f_hi) = (f - tol, f + tol);
        let mut best: Option<f64> = None;
        if qual.len() > Q1_DIRECT_LENDER_LIMIT {
            let a = pool.partition_point(|e| e.0 < f_lo);
            for &(m, qi) in &pool[a..] {
                if m > f_hi {
                    break;
                }
                let b = match lists {
                    Some((c, o)) => {
                        q1_borrowed(c[k], o[k], (qual[qi as usize].0 - pm) / q.step, q.tol)
                    }
                    None => 1.0,
                };
                best = Some(best.map_or(b, |x| x.max(b)));
                if b >= 1.0 {
                    break;
                }
            }
        } else {
            for &(l_pm, lf) in &qual {
                if lf.any_in_range(f_lo, f_hi) {
                    let b = match lists {
                        Some((c, o)) => q1_borrowed(c[k], o[k], (l_pm - pm) / q.step, q.tol),
                        None => 1.0,
                    };
                    best = Some(best.map_or(b, |x| x.max(b)));
                    if b >= 1.0 {
                        break;
                    }
                }
            }
        }
        if let Some(b) = best {
            total += b;
            if total >= target {
                return true;
            }
        }
    }
    total >= target
}

/// The rows to demote. `rows.*` must all have the same length.
pub fn flag(rows: &ShadowRows, inputs: &ShadowInputs, prm: ShadowParams) -> Result<Vec<bool>> {
    let n = rows.cid.len();
    let n_sources = rows
        .source
        .iter()
        .copied()
        .max()
        .map_or(0, |m| m as usize + 1);
    if inputs.isolation_windows.len() < n_sources {
        bail!(
            "shadow demotion needs the isolation windows of every run: {} given, {} runs",
            inputs.isolation_windows.len(),
            n_sources
        );
    }
    let im_enabled = if prm.im_tol <= 0.0 {
        false
    } else if inputs.psms_extracted.len() < n_sources {
        tracing::warn!(
            given = inputs.psms_extracted.len(),
            runs = n_sources,
            "rescore: shadow_im_tolerance is set, but this rescore has no psms_extracted for \
             every run; the shadow test runs without its 1/K0 term"
        );
        false
    } else {
        true
    };
    // A row whose score, precursor m/z or apex is not a number neither lends nor is
    // examined: no comparison with it holds, so as a lender it would outscore every
    // candidate at every retention time, and as a candidate it would borrow from all.
    let usable = |i: usize| {
        rows.score[i].is_finite() && rows.precursor_mz[i].is_finite() && rows.apex_rt[i].is_finite()
    };

    // The label-blind region of each run: its top `region x accepted` rows by score, equal
    // scores by candidate and peak rather than by where the rows happen to sit in the table.
    let mut by_source: Vec<Vec<u32>> = vec![Vec::new(); n_sources];
    for i in 0..n {
        by_source[rows.source[i] as usize].push(i as u32);
    }
    let mut accepted_by_source: Vec<Vec<usize>> = vec![Vec::new(); n_sources];
    let mut examined_by_source: Vec<Vec<usize>> = vec![Vec::new(); n_sources];
    let mut need_cids: Vec<u32> = Vec::new();
    for (s, idx) in by_source.iter_mut().enumerate() {
        let nacc = idx.iter().filter(|&&i| rows.accepted[i as usize]).count();
        idx.retain(|&i| usable(i as usize));
        for &i in idx.iter() {
            let i = i as usize;
            if rows.accepted[i] {
                accepted_by_source[s].push(i);
                need_cids.push(rows.cid[i]);
            }
        }
        idx.sort_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            crate::stats::cmp_desc_nan_last_f64(rows.score[a], rows.score[b])
                .then(rows.cid[a].cmp(&rows.cid[b]))
                .then(rows.peak_rank[a].cmp(&rows.peak_rank[b]))
                .then(a.cmp(&b))
        });
        for &i in idx.iter().take(prm.region.saturating_mul(nacc)) {
            let i = i as usize;
            examined_by_source[s].push(i);
            need_cids.push(rows.cid[i]);
        }
    }
    drop(by_source);
    need_cids.par_sort_unstable();
    need_cids.dedup();
    let need_bits = CidBitset::from_sorted(&need_cids);
    let frags = read_fragments(inputs.lib_fragments, &need_cids, &need_bits)?;
    drop(need_bits);
    drop(need_cids);

    let mut demote = vec![false; n];
    for s in 0..n_sources {
        let examined = &examined_by_source[s];
        let accepted = &accepted_by_source[s];
        if examined.is_empty() || accepted.is_empty() {
            continue;
        }
        let run_im = if im_enabled {
            load_run_apex_im(&inputs.psms_extracted[s], examined, accepted, rows)?
        } else {
            RunApexIm::empty()
        };
        let run_q1 = if prm.q1 {
            load_q1_run(s, rows, inputs, examined)?
        } else {
            None
        };
        if let Some(q) = &run_q1 {
            let q1_index = Q1Index::build(accepted, rows, &run_im, prm.rt_s);
            let flags: Vec<bool> = examined
                .par_iter()
                .map(|&i| q1_shadow(i, rows, q, &q1_index, &frags, &run_im, prm))
                .collect();
            for (&i, flag) in examined.iter().zip(flags) {
                demote[i] = flag;
            }
        } else {
            let win_lookup = read_windows(&inputs.isolation_windows[s])?;
            let mut win_lenders: HashMap<u32, Vec<Lender>> = HashMap::new();
            for &i in accepted {
                let im_val = run_im.get(rows.cid[i], rows.peak_rank[i]);
                let lender = Lender {
                    rt: rows.apex_rt[i],
                    score: rows.score[i],
                    im: im_val,
                    cid: rows.cid[i],
                    base: rows.base[i],
                };
                for w in windows_of(&win_lookup, rows.precursor_mz[i]) {
                    win_lenders.entry(w).or_default().push(lender);
                }
            }
            let win_indices: HashMap<u32, WindowIndex> = win_lenders
                .into_par_iter()
                .map(|(w, mut v)| {
                    v.sort_by(|a, b| a.rt.total_cmp(&b.rt).then(a.cid.cmp(&b.cid)));
                    (w, WindowIndex::build(v, &frags))
                })
                .collect();
            let flags: Vec<bool> = examined
                .par_iter()
                .map(|&i| {
                    let Some(own) = frags.get(rows.cid[i]) else {
                        return false;
                    };
                    let ws = windows_of(&win_lookup, rows.precursor_mz[i]);
                    let win_lists: Vec<&WindowIndex> =
                        ws.iter().filter_map(|w| win_indices.get(w)).collect();
                    let im_i = run_im.get(rows.cid[i], rows.peak_rank[i]);
                    match win_lists.as_slice() {
                        [] => false,
                        [wi] => window_shadow(i, rows, wi, own, &frags, im_i, prm),
                        many => windows_shadow(i, rows, many, own, &frags, im_i, prm),
                    }
                })
                .collect();
            for (&i, flag) in examined.iter().zip(flags) {
                demote[i] = flag;
            }
        }
    }
    Ok(demote)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fragments of `frag` within `ppm` of some value in the sorted `pool`.
    fn n_shared(frag: &[f64], pool: &[f64], ppm: f64) -> usize {
        if pool.is_empty() {
            return 0;
        }
        frag.iter()
            .filter(|&&f| {
                let p = pool.partition_point(|&x| x < f);
                let tol = f * ppm * 1e-6;
                (p < pool.len() && (pool[p] - f).abs() <= tol)
                    || (p > 0 && (f - pool[p - 1]).abs() <= tol)
            })
            .count()
    }

    #[test]
    fn windows_and_shared_fragments() {
        let lookup = |w: &[(f64, f64)]| {
            let id: Vec<u32> = (0..w.len() as u32).collect();
            let (lo, hi): (Vec<f64>, Vec<f64>) = w.iter().copied().unzip();
            WindowLookup::new(&id, &lo, &hi)
        };
        let w = lookup(&[(400.0, 420.0), (420.0, 440.0)]);
        assert_eq!(windows_of(&w, 399.9), Vec::<u32>::new());
        assert_eq!(windows_of(&w, 400.0), vec![0]);
        assert_eq!(windows_of(&w, 420.0), vec![1]);
        assert_eq!(windows_of(&w, 440.0), Vec::<u32>::new());
        assert_eq!(windows_of(&w, f64::NAN), Vec::<u32>::new());
        // Staggered, nested and slots sharing a range: every window that holds the m/z.
        let w = lookup(&[
            (400.0, 420.0),
            (410.0, 430.0),
            (500.0, 600.0),
            (520.0, 540.0),
            (700.0, 725.0),
            (700.0, 725.0),
        ]);
        assert_eq!(windows_of(&w, 405.0), vec![0]);
        assert_eq!(windows_of(&w, 415.0), vec![0, 1]);
        assert_eq!(windows_of(&w, 530.0), vec![2, 3]);
        assert_eq!(windows_of(&w, 560.0), vec![2]);
        assert_eq!(windows_of(&w, 710.0), vec![4, 5]);
        let pool = vec![300.0, 500.0, 700.0];
        // 10 ppm of 500 is 0.005
        assert_eq!(n_shared(&[300.002, 500.004, 600.0, 700.01], &pool, 10.0), 2);
        assert_eq!(n_shared(&[300.0], &[], 10.0), 0);
    }

    type RefLender = (f64, f64, u32, u32, Option<f64>);

    fn apex_im(im: &[Option<f64>], i: usize) -> Option<f64> {
        im.get(i).copied().flatten()
    }

    fn run_im_from_rows(rows: &ShadowRows, im: &[Option<f64>]) -> RunApexIm {
        if im.is_empty() {
            return RunApexIm::empty();
        }
        let mut pairs: Vec<((u32, i32), f64)> = (0..rows.cid.len())
            .filter_map(|i| apex_im(im, i).map(|v| ((rows.cid[i], rows.peak_rank[i]), v)))
            .collect();
        pairs.sort_by_key(|p| p.0);
        pairs.dedup_by_key(|p| p.0);
        let (keys, vals) = pairs.into_iter().unzip();
        RunApexIm { keys, vals }
    }

    /// The window test as it was: the qualifying lenders' fragments pooled and sorted per row.
    fn window_shadow_ref(
        i: usize,
        rows: &ShadowRows,
        cands: &[RefLender],
        own: &[f64],
        frags: &HashMap<u32, Vec<f64>>,
        im: &[Option<f64>],
        prm: ShadowParams,
    ) -> bool {
        let rt = rows.apex_rt[i];
        let lo = cands.partition_point(|c| c.0 < rt - prm.rt_s);
        let mut pool: Vec<f64> = Vec::new();
        for c in &cands[lo..] {
            if c.0 > rt + prm.rt_s {
                break;
            }
            if c.2 == rows.cid[i] || c.3 == rows.base[i] || c.1 <= rows.score[i] {
                continue;
            }
            if let (Some(a), Some(b)) = (apex_im(im, i), c.4) {
                if (a - b).abs() > prm.im_tol {
                    continue;
                }
            }
            if let Some(f) = frags.get(&c.2) {
                pool.extend_from_slice(f);
            }
        }
        if pool.is_empty() {
            return false;
        }
        pool.sort_by(|a, b| a.total_cmp(b));
        n_shared(own, &pool, prm.ppm) >= prm.min_shared
    }

    /// The Q1 test as it was: the co-isolated lenders' fragments pooled and sorted per row.
    fn q1_shadow_ref(
        i: usize,
        rows: &ShadowRows,
        q: &Q1Run,
        lenders: &[usize],
        frags: &HashMap<u32, Vec<f64>>,
        im: &[Option<f64>],
        prm: ShadowParams,
    ) -> bool {
        let Some(own) = frags.get(&rows.cid[i]) else {
            return false;
        };
        let (pm, rt) = (rows.precursor_mz[i], rows.apex_rt[i]);
        let lo = lenders.partition_point(|&j| rows.precursor_mz[j] < pm - q.reach);
        let mut pool: Vec<(f64, f64)> = Vec::new();
        for &j in &lenders[lo..] {
            if rows.precursor_mz[j] > pm + q.reach {
                break;
            }
            if (rows.apex_rt[j] - rt).abs() > prm.rt_s
                || rows.cid[j] == rows.cid[i]
                || rows.base[j] == rows.base[i]
                || rows.score[j] <= rows.score[i]
            {
                continue;
            }
            if let (Some(a), Some(b)) = (apex_im(im, i), apex_im(im, j)) {
                if (a - b).abs() > prm.im_tol {
                    continue;
                }
            }
            if let Some(f) = frags.get(&rows.cid[j]) {
                let d = (rows.precursor_mz[j] - pm) / q.step;
                pool.extend(f.iter().map(|&m| (m, d)));
            }
        }
        if pool.is_empty() {
            return false;
        }
        pool.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let lists = q
            .get(rows.cid[i], rows.peak_rank[i])
            .filter(|(c, o)| c.len() == own.len() && o.len() == own.len());
        let mut total = 0.0f64;
        for (k, &f) in own.iter().enumerate() {
            let tol = f * prm.ppm * 1e-6;
            let a = pool.partition_point(|e| e.0 < f - tol);
            let mut best: Option<f64> = None;
            for e in &pool[a..] {
                if e.0 > f + tol {
                    break;
                }
                let b = match lists {
                    Some((c, o)) => q1_borrowed(c[k], o[k], e.1, q.tol),
                    None => 1.0,
                };
                best = Some(best.map_or(b, |x: f64| x.max(b)));
            }
            if let Some(b) = best {
                total += b;
            }
        }
        total >= prm.min_shared as f64
    }

    /// The indexed tests decide every row as the per-row pooling did, on crowded random
    /// rows: fragments drawn from a small m/z grid so that most are shared, with ties in
    /// score, RT and m/z, missing fragment lists and 1/K0 values, and `min_shared` 0.
    #[test]
    fn the_fragment_index_decides_as_the_per_row_pool_did() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |m: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % m
        };
        let (mut demoted, mut kept) = (0usize, 0usize);
        for round in 0..40 {
            let n = 60 + next(60) as usize;
            let cid: Vec<u32> = (0..n).map(|_| next(n as u64 * 3 / 4) as u32).collect();
            let base: Vec<u32> = cid.iter().map(|c| c / 2).collect();
            let apex: Vec<f64> = (0..n).map(|_| next(40) as f64 * 0.5).collect();
            let mz: Vec<f64> = (0..n).map(|_| 400.0 + next(30) as f64 * 0.7614).collect();
            let score: Vec<f64> = (0..n).map(|_| next(12) as f64 / 12.0).collect();
            let accepted: Vec<bool> = (0..n).map(|_| next(3) == 0).collect();
            let peak_rank = vec![0i32; n];
            let source = vec![0u32; n];
            let im: Vec<Option<f64>> = if round % 2 == 0 {
                Vec::new()
            } else {
                // Keyed per `(cid, peak_rank)` as `psms_extracted` is in real runs.
                let mut im_by_cid: HashMap<u32, Option<f64>> = HashMap::new();
                cid.iter()
                    .map(|&c| {
                        *im_by_cid
                            .entry(c)
                            .or_insert_with(|| (next(4) > 0).then(|| 0.8 + next(10) as f64 * 0.02))
                    })
                    .collect()
            };
            let mut frags: HashMap<u32, Vec<f64>> = HashMap::new();
            let mut q1rows: HashMap<(u32, i32), (Vec<f32>, Vec<f32>)> = HashMap::new();
            for &c in &cid {
                if next(10) == 0 || frags.contains_key(&c) {
                    continue;
                }
                let k = next(8) as usize; // 0 is an empty list
                let f: Vec<f64> = (0..k)
                    .map(|_| 200.0 + next(25) as f64 * 20.0 + next(5) as f64 * 0.0012)
                    .collect();
                if next(5) > 0 {
                    q1rows.insert(
                        (c, 0),
                        (
                            (0..k).map(|_| next(3) as f32).collect(),
                            (0..k)
                                .map(|_| match next(8) {
                                    0 => f32::NAN,
                                    v => v as f32 - 4.0,
                                })
                                .collect(),
                        ),
                    );
                }
                frags.insert(c, f);
            }
            let rows = ShadowRows {
                source: &source,
                cid: &cid,
                base: &base,
                apex_rt: &apex,
                precursor_mz: &mz,
                score: &score,
                accepted: &accepted,
                peak_rank: &peak_rank,
            };
            let prm = ShadowParams {
                min_shared: next(4) as usize,
                ppm: 10.0,
                rt_s: 3.0,
                region: 8,
                im_tol: 0.05,
                q1: true,
            };
            let run_im = run_im_from_rows(&rows, &im);
            let mut ref_cands: Vec<RefLender> = (0..n)
                .filter(|&i| accepted[i])
                .map(|i| (apex[i], score[i], cid[i], base[i], apex_im(&im, i)))
                .collect();
            ref_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
            let cands: Vec<Lender> = ref_cands
                .iter()
                .map(|&(rt, sc, c, b, im_v)| Lender {
                    rt,
                    score: sc,
                    im: im_v.unwrap_or(f64::NAN),
                    cid: c,
                    base: b,
                })
                .collect();
            type IndexedLenders = Vec<(usize, Lender)>;
            let (split0, split1): (IndexedLenders, IndexedLenders) = cands
                .iter()
                .copied()
                .enumerate()
                .partition(|(p, _)| p % 2 == 0);
            let frag_store = FragStore::from_map(&frags);
            let wi = WindowIndex::build(cands, &frag_store);
            let wi0 = WindowIndex::build(split0.into_iter().map(|(_, c)| c).collect(), &frag_store);
            let wi1 = WindowIndex::build(split1.into_iter().map(|(_, c)| c).collect(), &frag_store);
            let mut q1l: Vec<usize> = (0..n).filter(|&i| accepted[i]).collect();
            q1l.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]).then(a.cmp(&b)));
            let q1_index = Q1Index::build(&q1l, &rows, &run_im, prm.rt_s);
            let q = Q1Run::from_map(2.0, 0.7614, 0.8, q1rows);
            for (i, c) in cid.iter().enumerate() {
                let im_i = run_im.get(*c, peak_rank[i]);
                if let Some(own) = frags.get(c) {
                    let own_s = frag_store.get(*c).unwrap();
                    let want = window_shadow_ref(i, &rows, &ref_cands, own, &frags, &im, prm);
                    assert_eq!(
                        window_shadow(i, &rows, &wi, own_s, &frag_store, im_i, prm),
                        want,
                        "window test, round {round} row {i}"
                    );
                    assert_eq!(
                        windows_shadow(i, &rows, &[&wi0, &wi1], own_s, &frag_store, im_i, prm),
                        want,
                        "split windows test, round {round} row {i}"
                    );
                    if want {
                        demoted += 1;
                    } else {
                        kept += 1;
                    }
                }
                let want = q1_shadow_ref(i, &rows, &q, &q1l, &frags, &im, prm);
                assert_eq!(
                    q1_shadow(i, &rows, &q, &q1_index, &frag_store, &run_im, prm),
                    want,
                    "Q1 test, round {round} row {i}"
                );
                if want {
                    demoted += 1;
                } else {
                    kept += 1;
                }
            }
        }
        assert!(
            demoted > 200 && kept > 200,
            "{demoted} demoted, {kept} kept"
        );
    }

    fn scratch(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mumdia_shadow_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_str().unwrap().to_string()
    }

    #[test]
    fn a_shared_fragment_counts_by_where_its_q1_signal_sits() {
        // Absent: nothing borrowed. Centred on the candidate: nothing; on the lender (3 steps
        // away): all of it; matching neither: the split. Closer than the tolerance, or no
        // profile: all.
        assert_eq!(q1_borrowed(0.0, 3.0, 3.0, 0.8), 0.0);
        assert_eq!(q1_borrowed(1.0, 0.0, 3.0, 0.8), 0.0);
        assert_eq!(q1_borrowed(2.0, 3.0, 3.0, 0.8), 1.0);
        assert!((q1_borrowed(2.0, 1.5, 3.0, 0.8) - 0.5).abs() < 1e-12);
        assert_eq!(q1_borrowed(2.0, -1.0, 3.0, 0.8), 0.0);
        assert_eq!(q1_borrowed(2.0, 0.3, -3.0, 0.8), 0.0);
        assert_eq!(q1_borrowed(2.0, 2.4, 3.0, 0.8), 1.0);
        assert_eq!(q1_borrowed(2.0, 0.6, 3.0, 0.8), 0.0);
        assert_eq!(q1_borrowed(1.0, 0.0, 0.5, 0.8), 1.0);
        assert_eq!(q1_borrowed(1.0, f32::NAN, 3.0, 0.8), 1.0);
    }

    /// The Q1 term on overlapping windows: the lender 2.3 m/z (3 steps) away co-isolates by
    /// m/z although the two precursors' windows differ; a candidate whose three shared
    /// fragments sit at the lender's Q1 centre is demoted, one whose shared fragments sit at
    /// its own is not, and without the decisions the run keeps the window test.
    #[test]
    fn the_q1_term_demotes_by_where_the_shared_signal_sits() {
        use mumdia_io::table::{write_table, Col};
        let step = 0.7614;
        // Overlapping ZT Scan windows, one per step.
        let n_w = 40;
        let t: Vec<f64> = (0..n_w).map(|k| 400.0 + step * k as f64).collect();
        let win = scratch("q1_iw.parquet");
        write_table(
            &win,
            vec![
                Col::U32("window_id".into(), (0..n_w as u32).collect()),
                Col::F64("target".into(), t.clone()),
                Col::F64("lower".into(), t.iter().map(|x| x - 1.9).collect()),
                Col::F64("upper".into(), t.iter().map(|x| x + 1.9).collect()),
            ],
        )
        .unwrap();
        // cid 1 the lender at 410; cid 2 and 3 at 412.3, each sharing 3 of the lender's 4.
        let lender = [200.0, 300.0, 400.0, 500.0];
        let borrower = [200.001, 300.001, 400.001, 650.0];
        let (mut fc, mut fm) = (Vec::new(), Vec::new());
        for c in 1u32..=3 {
            for &m in if c == 1 { &lender } else { &borrower } {
                fc.push(c);
                fm.push(m);
            }
        }
        let frag = scratch("q1_frag.parquet");
        write_table(
            &frag,
            vec![
                Col::U32("candidate_id".into(), fc),
                Col::F64("mz".into(), fm),
            ],
        )
        .unwrap();
        // The decisions: cid 2's shared fragments at the lender (+3 steps), cid 3's at its own.
        let psms = scratch("q1_psms_extracted.parquet");
        write_table(
            &psms,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3]),
                Col::I32("peak_rank".into(), vec![0; 3]),
                Col::ListF32(
                    "q1f_frag_class".into(),
                    vec![vec![1.0; 4], vec![2.0, 2.0, 2.0, 1.0], vec![1.0; 4]],
                ),
                Col::ListF32(
                    "q1f_frag_offset".into(),
                    vec![vec![0.0; 4], vec![3.0, 3.0, 3.0, 0.0], vec![0.1; 4]],
                ),
            ],
        )
        .unwrap();
        mumdia_io::json::write_json(
            &format!("{psms}.report.json"),
            &serde_json::json!({"params": {"q1_fragments": {
                "reach_mz": 4.57, "step_mz": step, "tolerances": {"offset_steps": 0.8}
            }}}),
        )
        .unwrap();
        let source = vec![0u32; 3];
        let cid = vec![1u32, 2, 3];
        let base = vec![10u32, 20, 30];
        let apex = vec![100.0, 100.5, 100.5];
        let mz = vec![412.3, 410.0, 410.0];
        let score = vec![0.99, 0.9, 0.9];
        let accepted = vec![true, false, false];
        let peak_rank = vec![0i32; 3];
        let rows = ShadowRows {
            source: &source,
            cid: &cid,
            base: &base,
            apex_rt: &apex,
            precursor_mz: &mz,
            score: &score,
            accepted: &accepted,
            peak_rank: &peak_rank,
        };
        let windows = vec![win];
        let tables = vec![psms];
        let prm = |q1: bool| ShadowParams {
            min_shared: 3,
            ppm: 10.0,
            rt_s: 3.0,
            region: 8,
            im_tol: 0.0,
            q1,
        };
        let inputs = ShadowInputs::new(&frag, &windows).with_psms_extracted(&tables);
        assert_eq!(
            flag(&rows, &inputs, prm(true)).unwrap(),
            vec![false, true, false]
        );
        // The window test: the precursors 2.3 m/z apart share two of the sweep's overlapping
        // windows, and it cannot read where the shared signal sits, so both borrowers go.
        assert_eq!(
            flag(&rows, &inputs, prm(false)).unwrap(),
            vec![false, true, true]
        );
        // Without the decisions the run keeps the window test.
        let bare = ShadowInputs::new(&frag, &windows);
        assert_eq!(
            flag(&rows, &bare, prm(true)).unwrap(),
            vec![false, true, true]
        );
    }

    /// One run of `rows` (`(cid, precursor m/z, score, accepted)`, each its own base peptide,
    /// all at one apex) against `windows` and the candidates' `fragments`, flagged per row.
    fn flag_rows(
        name: &str,
        windows: &[(f64, f64)],
        fragments: &[(u32, [f64; 4])],
        rows: &[(u32, f64, f64, bool)],
        region: usize,
    ) -> Vec<bool> {
        use mumdia_io::table::{write_table, Col};
        let win = scratch(&format!("{name}_iw.parquet"));
        write_table(
            &win,
            vec![
                Col::F64("lower".into(), windows.iter().map(|w| w.0).collect()),
                Col::F64("upper".into(), windows.iter().map(|w| w.1).collect()),
            ],
        )
        .unwrap();
        let frag = scratch(&format!("{name}_frag.parquet"));
        write_table(
            &frag,
            vec![
                Col::U32(
                    "candidate_id".into(),
                    fragments.iter().flat_map(|f| [f.0; 4]).collect(),
                ),
                Col::F64("mz".into(), fragments.iter().flat_map(|f| f.1).collect()),
            ],
        )
        .unwrap();
        let n = rows.len();
        let cid: Vec<u32> = rows.iter().map(|r| r.0).collect();
        let mz: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let score: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let accepted: Vec<bool> = rows.iter().map(|r| r.3).collect();
        let (source, apex, peak_rank) = (vec![0u32; n], vec![100.0; n], vec![0i32; n]);
        let windows = vec![win];
        flag(
            &ShadowRows {
                source: &source,
                cid: &cid,
                base: &cid,
                apex_rt: &apex,
                precursor_mz: &mz,
                score: &score,
                accepted: &accepted,
                peak_rank: &peak_rank,
            },
            &ShadowInputs::new(&frag, &windows),
            ShadowParams {
                min_shared: 3,
                ppm: 10.0,
                rt_s: 3.0,
                region,
                im_tol: 0.0,
                q1: false,
            },
        )
        .unwrap()
    }

    /// A lender lends in every window that holds it, and a candidate borrows in every window
    /// that holds it: one in the overlap of two staggered windows reaches a candidate in the
    /// lower one alone, and the outer part of a nested pair is a window too. A row whose
    /// score or precursor m/z is not a number neither lends nor is flagged.
    #[test]
    fn overlapping_and_nested_windows_lend_in_every_window() {
        let a = [200.0, 300.0, 400.0, 500.0];
        let a3 = [200.001, 300.001, 400.001, 650.0];
        let c = [210.0, 310.0, 410.0, 510.0];
        let c3 = [210.001, 310.001, 410.001, 660.0];
        let d = [220.0, 320.0, 420.0, 520.0];
        let d3 = [220.001, 320.001, 420.001, 670.0];
        let fragments = [
            (1, a),
            (2, a3),
            (3, c),
            (4, c3),
            (5, c3),
            (6, d),
            (7, d3),
            (8, a3),
        ];
        let rows = [
            (1, 415.0, 0.99, true),     // lender in the overlap of the staggered windows
            (2, 405.0, 0.9, false),     // the lower window alone: borrows from 1
            (3, 550.0, 0.99, true),     // lender in the outer window of the nested pair alone
            (4, 530.0, 0.9, false),     // in both nested windows: borrows from 3
            (5, 560.0, 0.9, false),     // the outer window alone: borrows from 3
            (6, 405.0, f64::NAN, true), // an accepted row without a score lends nothing
            (7, 407.0, 0.9, false),     // shares three fragments with 6 only
            (8, f64::NAN, 0.9, false),  // no precursor m/z: in no window
        ];
        let windows = [
            (400.0, 420.0),
            (410.0, 430.0),
            (500.0, 600.0),
            (520.0, 540.0),
        ];
        assert_eq!(
            flag_rows("overlap", &windows, &fragments, &rows, 8),
            vec![false, true, false, true, true, false, false, false]
        );
    }

    /// Equal scores at the edge of the examined region go by candidate, so the rows flagged
    /// do not depend on the order the table holds them in.
    #[test]
    fn the_examined_region_breaks_score_ties_by_candidate() {
        let a = [200.0, 300.0, 400.0, 500.0];
        let a3 = [200.001, 300.001, 400.001, 650.0];
        let fragments = [(1, a), (2, a3), (3, a3)];
        let windows = [(400.0, 420.0)];
        // One accepted row and a region of two: the lender and one of the two tied borrowers.
        let lender = (1, 410.0, 0.99, true);
        let (two, three) = ((2, 405.0, 0.9, false), (3, 406.0, 0.9, false));
        assert_eq!(
            flag_rows("tie_a", &windows, &fragments, &[lender, two, three], 2),
            vec![false, true, false]
        );
        assert_eq!(
            flag_rows("tie_b", &windows, &fragments, &[lender, three, two], 2),
            vec![false, false, true]
        );
    }

    #[test]
    fn only_a_co_eluting_co_isolated_borrower_of_a_better_accepted_target_is_demoted() {
        use mumdia_io::table::{write_table, Col};
        let win = scratch("iw.parquet");
        write_table(
            &win,
            vec![
                Col::U32("window_id".into(), vec![0, 1]),
                Col::F64("target".into(), vec![410.0, 430.0]),
                Col::F64("lower".into(), vec![400.0, 420.0]),
                Col::F64("upper".into(), vec![420.0, 440.0]),
            ],
        )
        .unwrap();
        // cid 1: the accepted lender. cid 2..6 each share 3 of its 4 fragments.
        let lender = [200.0, 300.0, 400.0, 500.0];
        let borrower = [200.001, 300.001, 400.001, 650.0];
        let mut fc = Vec::new();
        let mut fm = Vec::new();
        for c in 1u32..=6 {
            let f: &[f64] = if c == 1 { &lender } else { &borrower };
            for &m in f {
                fc.push(c);
                fm.push(m);
            }
        }
        let frag = scratch("frag.parquet");
        write_table(
            &frag,
            vec![
                Col::U32("candidate_id".into(), fc),
                Col::F64("mz".into(), fm),
            ],
        )
        .unwrap();
        // rows: lender; co-eluting decoy (demote); target 10 s away (keep); the lender's own
        // decoy partner (same base, keep); a candidate in the other window (keep); a
        // co-eluting target scoring ABOVE the lender (keep)
        let source = vec![0u32; 6];
        let cid = vec![1u32, 2, 3, 4, 5, 6];
        let base = vec![10u32, 20, 30, 10, 50, 60];
        let apex = vec![100.0, 101.0, 110.0, 100.5, 100.0, 100.2];
        let mz = vec![410.0, 405.0, 405.0, 410.0, 430.0, 415.0];
        let score = vec![0.99, 0.95, 0.95, 0.95, 0.95, 0.999];
        let accepted = vec![true, false, false, false, false, false];
        let peak_rank = vec![0i32; 6];
        let windows = vec![win];
        let rows = ShadowRows {
            source: &source,
            cid: &cid,
            base: &base,
            apex_rt: &apex,
            precursor_mz: &mz,
            score: &score,
            accepted: &accepted,
            peak_rank: &peak_rank,
        };
        let prm = |im_tol: f64| ShadowParams {
            min_shared: 3,
            ppm: 10.0,
            rt_s: 3.0,
            region: 8,
            im_tol,
            q1: false,
        };
        let d = flag(&rows, &ShadowInputs::new(&frag, &windows), prm(0.0)).unwrap();
        assert_eq!(d, vec![false, true, false, false, false, false]);

        // The 1/K0 term. The lender (cid 1) and the borrower (cid 2) are 0.05 apart in
        // apex 1/K0: within 0.1 the borrower is still demoted, within 0.02 it is not.
        let psms = scratch("psms_extracted.parquet");
        write_table(
            &psms,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3, 4, 5, 6]),
                Col::I32("peak_rank".into(), vec![0; 6]),
                Col::OptF64(
                    "apex_im".into(),
                    vec![
                        Some(0.90),
                        Some(0.95),
                        Some(0.9),
                        None,
                        Some(0.9),
                        Some(0.9),
                    ],
                ),
            ],
        )
        .unwrap();
        let tables = vec![psms];
        let with_im = ShadowInputs::new(&frag, &windows).with_psms_extracted(&tables);
        assert_eq!(flag(&rows, &with_im, prm(0.1)).unwrap(), d);
        assert_eq!(
            flag(&rows, &with_im, prm(0.02)).unwrap(),
            vec![false; 6],
            "a lender separated in 1/K0 lends nothing"
        );
        // The term off reads no table: the same flags with or without one.
        assert_eq!(flag(&rows, &with_im, prm(0.0)).unwrap(), d);
        // A 3D table (no apex_im values) keeps the m/z-and-RT test.
        let psms3 = scratch("psms_extracted_3d.parquet");
        write_table(
            &psms3,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::I32("peak_rank".into(), vec![0; 2]),
                Col::OptF64("apex_im".into(), vec![None; 2]),
            ],
        )
        .unwrap();
        let tables3 = vec![psms3];
        let flat = ShadowInputs::new(&frag, &windows).with_psms_extracted(&tables3);
        assert_eq!(flag(&rows, &flat, prm(0.02)).unwrap(), d);
        // Without the tables the term is skipped with a warning.
        assert_eq!(
            flag(&rows, &ShadowInputs::new(&frag, &windows), prm(0.02)).unwrap(),
            d
        );
    }

    #[test]
    fn streaming_apex_im_matches_full_table_and_skips_3d_all_null_from_footer() {
        use mumdia_io::table::{write_table, Col, TableWriter};
        let dir =
            std::env::temp_dir().join(format!("mumdia_shadow_im_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().to_string();

        // 1. Footer all-null checks: missing col, empty table, multi-RG 3D all-null, 4D without ms1_apex_im.
        let p_missing_col = path("missing_col.parquet");
        write_table(
            &p_missing_col,
            vec![Col::U32("candidate_id".into(), vec![1, 2])],
        )
        .unwrap();
        assert!(apex_im_is_all_null_from_footer(&p_missing_col).unwrap());

        let p_empty = path("empty.parquet");
        write_table(
            &p_empty,
            vec![
                Col::U32("candidate_id".into(), Vec::new()),
                Col::OptF64("apex_im".into(), Vec::new()),
            ],
        )
        .unwrap();
        assert!(apex_im_is_all_null_from_footer(&p_empty).unwrap());

        let p_3d = path("all_null_3d.parquet");
        let mut w = TableWriter::new(&p_3d).with_row_group_rows(4);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), (0..12u32).collect()),
            Col::I32("peak_rank".into(), vec![0; 12]),
            Col::OptF64("apex_im".into(), vec![None; 12]),
        ])
        .unwrap();
        w.close().unwrap();
        assert!(apex_im_is_all_null_from_footer(&p_3d).unwrap());

        let p_4d_rg1 = path("rg1_non_null_4d.parquet");
        let mut w = TableWriter::new(&p_4d_rg1).with_row_group_rows(4);
        let mut im_vals = vec![None; 8];
        im_vals[6] = Some(0.91);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), (0..8u32).collect()),
            Col::I32("peak_rank".into(), vec![0; 8]),
            Col::OptF64("apex_im".into(), im_vals),
        ])
        .unwrap();
        w.close().unwrap();
        assert!(!apex_im_is_all_null_from_footer(&p_4d_rg1).unwrap());

        // 2. Sorted multi-batch (>65,536 rows), duplicate key (last non-null wins), missing peak_rank, unsorted.
        let n_big = 66_000usize;
        let p_big = path("sorted_multi_batch.parquet");
        let mut big_cid: Vec<u32> = (0..n_big as u32).collect();
        let mut big_rank: Vec<i32> = vec![0; n_big];
        let mut big_im: Vec<Option<f64>> = (0..n_big)
            .map(|k| (k % 3 == 0).then_some(0.7 + (k % 100) as f64 * 0.005))
            .collect();
        // Duplicate key (100, 0): first Some(0.81), second Some(0.99), third None -> must keep 0.99.
        big_cid[100] = 100;
        big_cid[101] = 100;
        big_cid[102] = 100;
        big_rank[100] = 0;
        big_rank[101] = 0;
        big_rank[102] = 0;
        big_im[100] = Some(0.81);
        big_im[101] = Some(0.99);
        big_im[102] = None;
        write_table(
            &p_big,
            vec![
                Col::U32("candidate_id".into(), big_cid),
                Col::I32("peak_rank".into(), big_rank),
                Col::OptF64("apex_im".into(), big_im),
            ],
        )
        .unwrap();
        let q_cid = [10u32, 100, 65_997, 65_999];
        let q_base = [1u32, 2, 3, 4];
        let q_apex = [100.0; 4];
        let q_mz = [410.0; 4];
        let q_score = [0.9; 4];
        let q_acc = [true, false, false, false];
        let q_rank = [0i32; 4];
        let q_src = [0u32; 4];
        let q_rows = ShadowRows {
            source: &q_src,
            cid: &q_cid,
            base: &q_base,
            apex_rt: &q_apex,
            precursor_mz: &q_mz,
            score: &q_score,
            accepted: &q_acc,
            peak_rank: &q_rank,
        };
        let got = load_run_apex_im(&p_big, &[1, 2, 3], &[0], &q_rows).unwrap();
        assert_eq!(got.keys.len(), 4);
        assert_eq!(got.get(100, 0), 0.99);
        assert_eq!(got.get(65_997, 0), 0.7 + (65_997 % 100) as f64 * 0.005);
        assert!(got.get(10, 0).is_nan());
        assert!(got.get(65_999, 0).is_nan());

        // Only inactive rows carry non-null apex_im -> empty result.
        let p_inactive = path("inactive_only.parquet");
        write_table(
            &p_inactive,
            vec![
                Col::U32("candidate_id".into(), vec![5, 100]),
                Col::I32("peak_rank".into(), vec![0, 0]),
                Col::OptF64("apex_im".into(), vec![Some(0.88), None]),
            ],
        )
        .unwrap();
        assert!(load_run_apex_im(&p_inactive, &[1], &[0], &q_rows)
            .unwrap()
            .keys
            .is_empty());

        // Missing peak_rank defaults to 0.
        let p_norank = path("no_rank.parquet");
        write_table(
            &p_norank,
            vec![
                Col::U32("candidate_id".into(), vec![10, 100]),
                Col::OptF64("apex_im".into(), vec![Some(0.82), Some(0.93)]),
            ],
        )
        .unwrap();
        let got_nr = load_run_apex_im(&p_norank, &[1], &[0], &q_rows).unwrap();
        assert_eq!(got_nr.get(10, 0), 0.82);
        assert_eq!(got_nr.get(100, 0), 0.93);

        // Unsorted / shuffled table with duplicate key.
        let p_unsorted = path("unsorted.parquet");
        write_table(
            &p_unsorted,
            vec![
                Col::U32("candidate_id".into(), vec![65_997, 5, 100, 10, 100]),
                Col::I32("peak_rank".into(), vec![0, 0, 0, 0, 0]),
                Col::OptF64(
                    "apex_im".into(),
                    vec![Some(0.94), Some(0.5), Some(0.71), Some(0.85), Some(0.96)],
                ),
            ],
        )
        .unwrap();
        let got_u = load_run_apex_im(&p_unsorted, &[1, 2], &[0], &q_rows).unwrap();
        assert_eq!(got_u.get(10, 0), 0.85);
        assert_eq!(got_u.get(100, 0), 0.96);
        assert_eq!(got_u.get(65_997, 0), 0.94);

        // 3. Multi-run flag() mixing 4D (run 0), 3D all-null (run 1), and missing psms_extracted (run 2).
        let win = path("multi_iw.parquet");
        write_table(
            &win,
            vec![
                Col::F64("lower".into(), vec![400.0]),
                Col::F64("upper".into(), vec![420.0]),
            ],
        )
        .unwrap();
        let frag = path("multi_frag.parquet");
        write_table(
            &frag,
            vec![
                Col::U32("candidate_id".into(), vec![1, 1, 1, 2, 2, 2]),
                Col::F64("mz".into(), vec![200.0, 300.0, 400.0, 200.0, 300.0, 400.0]),
            ],
        )
        .unwrap();
        let p_run0 = path("run0_4d.parquet");
        write_table(
            &p_run0,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::I32("peak_rank".into(), vec![0, 0]),
                Col::OptF64("apex_im".into(), vec![Some(0.90), Some(0.99)]),
            ],
        )
        .unwrap();
        let source = vec![0u32, 0, 1, 1, 2, 2];
        let cid = vec![1u32, 2, 1, 2, 1, 2];
        let base = vec![10u32, 20, 10, 20, 10, 20];
        let apex = vec![100.0; 6];
        let mz = vec![410.0; 6];
        let score = vec![0.99, 0.90, 0.99, 0.90, 0.99, 0.90];
        let accepted = vec![true, false, true, false, true, false];
        let peak_rank = vec![0i32; 6];
        let windows = vec![win.clone(), win.clone(), win];
        let tables = vec![p_run0, p_3d, path("does_not_exist.parquet")];
        let out = flag(
            &ShadowRows {
                source: &source,
                cid: &cid,
                base: &base,
                apex_rt: &apex,
                precursor_mz: &mz,
                score: &score,
                accepted: &accepted,
                peak_rank: &peak_rank,
            },
            &ShadowInputs::new(&frag, &windows).with_psms_extracted(&tables),
            ShadowParams {
                min_shared: 3,
                ppm: 10.0,
                rt_s: 3.0,
                region: 8,
                im_tol: 0.03,
                q1: false,
            },
        )
        .unwrap();
        assert_eq!(out, vec![false, false, false, true, false, true]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rt_binned_window_and_q1_shadow_match_reference_on_boundaries_and_crowded_runs() {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut next = move |m: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % m
        };
        // 250 lenders (> 3 * WINDOW_BLOCK_LENDERS) + 1 query row at exact boundaries.
        let n_lend = 250usize;
        let n = n_lend + 6;
        let mut cid: Vec<u32> = (0..n as u32).collect();
        let base: Vec<u32> = (0..n as u32).collect();
        let mut apex = vec![100.0f64; n];
        let mut mz = vec![410.0f64; n];
        let mut score = vec![0.99f64; n];
        let mut accepted = vec![false; n];
        let peak_rank = vec![0i32; n];
        let source = vec![0u32; n];
        let mut im: Vec<Option<f64>> = vec![None; n];
        let mut frags: HashMap<u32, Vec<f64>> = HashMap::new();
        let mut q1rows: HashMap<(u32, i32), (Vec<f32>, Vec<f32>)> = HashMap::new();

        for i in 0..n_lend {
            accepted[i] = true;
            apex[i] = match i {
                0 => 97.0,         // exact rt - rt_s
                1 => 103.0,        // exact rt + rt_s
                2 => 103.0 + 1e-6, // just outside rt + rt_s
                3 => 97.0 - 1e-6,  // just outside rt - rt_s
                _ => 95.0 + next(100) as f64 * 0.1,
            };
            mz[i] = match i {
                0 => 408.0,        // exact pm - reach
                1 => 412.0,        // exact pm + reach
                2 => 412.0 + 1e-6, // just outside pm + reach
                _ => 408.5 + next(30) as f64 * 0.1,
            };
            im[i] = Some(match i {
                0 => 0.95,        // |0.90 - 0.95| == 0.05 (exact im_tol boundary -> allowed)
                1 => 0.95 + 1e-6, // just outside im_tol -> excluded
                _ => 0.88 + next(6) as f64 * 0.02,
            });
            frags.insert(cid[i], vec![200.0, 300.0, 400.0, 500.0]);
        }
        // Query rows: normal, c[k] == 0.0, o[k] == 0.0 with |d| <= tol, and low-score/high-score.
        for q_i in n_lend..n {
            cid[q_i] = 10_000 + q_i as u32;
            score[q_i] = 0.5;
            apex[q_i] = 100.0;
            mz[q_i] = 410.0;
            im[q_i] = Some(0.90);
            frags.insert(cid[q_i], vec![200.0, 300.0, 400.0, 650.0]);
        }
        q1rows.insert(
            (cid[n_lend], 0),
            (vec![0.0, 1.0, 2.0, 1.0], vec![3.0, 0.0, 2.0, 0.0]),
        );
        q1rows.insert(
            (cid[n_lend + 1], 0),
            (vec![1.0, 1.0, 1.0, 1.0], vec![0.0, 0.0, 0.0, 0.0]),
        );

        let rows = ShadowRows {
            source: &source,
            cid: &cid,
            base: &base,
            apex_rt: &apex,
            precursor_mz: &mz,
            score: &score,
            accepted: &accepted,
            peak_rank: &peak_rank,
        };
        let run_im = run_im_from_rows(&rows, &im);
        let mut ref_cands: Vec<RefLender> = (0..n_lend)
            .map(|i| (apex[i], score[i], cid[i], base[i], im[i]))
            .collect();
        ref_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        let cands: Vec<Lender> = ref_cands
            .iter()
            .map(|&(rt, sc, c, b, im_v)| Lender {
                rt,
                score: sc,
                im: im_v.unwrap_or(f64::NAN),
                cid: c,
                base: b,
            })
            .collect();
        assert!(cands.len() > 3 * WINDOW_BLOCK_LENDERS);
        let frag_store = FragStore::from_map(&frags);
        let wi = WindowIndex::build(cands.clone(), &frag_store);
        let (s0, s1): (Vec<_>, Vec<_>) =
            cands.into_iter().enumerate().partition(|(p, _)| p % 2 == 0);
        let wi0 = WindowIndex::build(s0.into_iter().map(|(_, c)| c).collect(), &frag_store);
        let wi1 = WindowIndex::build(s1.into_iter().map(|(_, c)| c).collect(), &frag_store);

        let mut q1l: Vec<usize> = (0..n_lend).collect();
        q1l.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]).then(a.cmp(&b)));
        let q_dense = Q1Run::from_map(2.0, 0.7614, 0.8, q1rows.clone());
        // |d| <= 0.4 <= tol=0.8 so o[k] == 0.0 must still count as 1.0!
        let q_small_d = Q1Run::from_map(2.0, 5.0, 0.8, q1rows);

        let mut saw_direct = false;
        let mut saw_pool = false;
        for min_shared in [0usize, 1, 2, 3] {
            for rt_s in [3.0f64, 0.0] {
                let prm = ShadowParams {
                    min_shared,
                    ppm: 10.0,
                    rt_s,
                    region: 8,
                    im_tol: 0.05,
                    q1: true,
                };
                let q1_ix = Q1Index::build(&q1l, &rows, &run_im, rt_s);
                if rt_s == 0.0 {
                    assert!(matches!(q1_ix, Q1Index::Single(_)));
                } else {
                    assert!(matches!(q1_ix, Q1Index::Dense { .. }));
                }
                for qi in n_lend..n {
                    let own = frags.get(&cid[qi]).unwrap();
                    let own_s = frag_store.get(cid[qi]).unwrap();
                    let im_i = run_im.get(cid[qi], 0);
                    let w_ref = window_shadow_ref(qi, &rows, &ref_cands, own, &frags, &im, prm);
                    assert_eq!(
                        window_shadow(qi, &rows, &wi, own_s, &frag_store, im_i, prm),
                        w_ref
                    );
                    assert_eq!(
                        windows_shadow(qi, &rows, &[&wi0, &wi1], own_s, &frag_store, im_i, prm),
                        w_ref
                    );
                    for q in [&q_dense, &q_small_d] {
                        let q_ref = q1_shadow_ref(qi, &rows, q, &q1l, &frags, &im, prm);
                        assert_eq!(
                            q1_shadow(qi, &rows, q, &q1_ix, &frag_store, &run_im, prm),
                            q_ref
                        );
                    }
                    // Track both direct (<=32) and pooled (>32) qualifying counts.
                    let n_qual = q1l
                        .iter()
                        .filter(|&&j| {
                            (mz[j] - mz[qi]).abs() <= q_dense.reach
                                && (apex[j] - apex[qi]).abs() <= rt_s
                                && (im[qi].unwrap() - im[j].unwrap()).abs() <= prm.im_tol
                        })
                        .count();
                    if n_qual > Q1_DIRECT_LENDER_LIMIT {
                        saw_pool = true;
                    } else {
                        saw_direct = true;
                    }
                }
            }
        }
        assert!(
            saw_pool && saw_direct,
            "pool={saw_pool}, direct={saw_direct}"
        );

        // Verify extreme RT gap forces `Q1Index::Single` fallback and still matches reference.
        let mut ext_apex = apex.clone();
        ext_apex[0] = 1e9;
        let ext_rows = ShadowRows {
            apex_rt: &ext_apex,
            ..rows
        };
        let ext_ix = Q1Index::build(&q1l, &ext_rows, &run_im, 1.0);
        assert!(matches!(ext_ix, Q1Index::Single(_)));
        let prm_ext = ShadowParams {
            min_shared: 2,
            ppm: 10.0,
            rt_s: 1.0,
            region: 8,
            im_tol: 0.05,
            q1: true,
        };
        assert_eq!(
            q1_shadow(
                n_lend,
                &ext_rows,
                &q_dense,
                &ext_ix,
                &frag_store,
                &run_im,
                prm_ext
            ),
            q1_shadow_ref(n_lend, &ext_rows, &q_dense, &q1l, &frags, &im, prm_ext)
        );
        // Verify o[k] == 0.0 with |d| <= tol actually demotes at min_shared = 3.
        assert!(q1_shadow(
            n_lend + 1,
            &rows,
            &q_small_d,
            &Q1Index::build(&q1l, &rows, &run_im, 3.0),
            &frag_store,
            &run_im,
            ShadowParams {
                min_shared: 3,
                ppm: 10.0,
                rt_s: 3.0,
                region: 8,
                im_tol: 0.05,
                q1: true,
            },
        ));
    }

    #[test]
    fn q1_csr_handles_unsorted_duplicates_mismatched_lengths_and_empty_rows() {
        use arrow::array::{Float32Builder, Int32Array, ListBuilder};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!(
            "mumdia_shadow_q1_csr_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let psms = dir.join("psms_extracted.parquet").display().to_string();

        // >65,536 rows so batch boundaries are crossed, plus unsorted `(cid, peak_rank)`
        // triggering the `FastMap` fallback, duplicate overwrites (same len, different len,
        // mismatched cls/off len invalidating an earlier valid row), an empty list row, and
        // a genuine Arrow NULL list row.
        let n_fill = 65_600usize;
        let mut cids: Vec<u32> = Vec::with_capacity(n_fill + 10);
        let mut ranks: Vec<i32> = Vec::with_capacity(n_fill + 10);
        let mut cls_b = ListBuilder::new(Float32Builder::new());
        let mut off_b = ListBuilder::new(Float32Builder::new());
        let mut push_row = |c: u32, r: i32, cl: Option<&[f32]>, of: Option<&[f32]>| {
            cids.push(c);
            ranks.push(r);
            match cl {
                Some(s) => {
                    cls_b.values().append_slice(s);
                    cls_b.append(true);
                }
                None => cls_b.append_null(),
            }
            match of {
                Some(s) => {
                    off_b.values().append_slice(s);
                    off_b.append(true);
                }
                None => off_b.append_null(),
            }
        };
        for i in 0..n_fill {
            let c = (i + 100) as u32;
            push_row(c, 0, Some(&[1.0, 2.0]), Some(&[0.0, 3.0]));
        }
        // Unsorted backward jumps + duplicate semantics:
        push_row(10, 0, Some(&[1.0, 1.0]), Some(&[0.0, 0.0])); // valid
        push_row(10, 0, Some(&[2.0, 2.0]), Some(&[3.0, 3.0])); // same-len overwrite in place
        push_row(11, 0, Some(&[1.0]), Some(&[0.0])); // valid
        push_row(11, 0, Some(&[2.0, 2.0, 2.0]), Some(&[3.0, 3.0, 3.0])); // diff-len overwrite
        push_row(12, 0, Some(&[1.0, 1.0]), Some(&[0.0, 0.0])); // valid first
        push_row(12, 0, Some(&[2.0, 2.0]), Some(&[3.0])); // mismatched -> invalidates to None
        push_row(13, 0, Some(&[]), Some(&[])); // empty list row
        push_row(14, 0, None, None); // Arrow NULL list row (reads as empty slice)
        push_row(15, 0, Some(&[2.0, 2.0]), Some(&[0.0])); // mismatched only -> None

        let item_f = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("peak_rank", DataType::Int32, false),
            Field::new("q1f_frag_class", DataType::List(item_f.clone()), true),
            Field::new("q1f_frag_offset", DataType::List(item_f), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(cids)),
                Arc::new(Int32Array::from(ranks)),
                Arc::new(cls_b.finish()),
                Arc::new(off_b.finish()),
            ],
        )
        .unwrap();
        mumdia_io::table::write_batches(&psms, schema, &[batch]).unwrap();
        mumdia_io::json::write_json(
            &format!("{psms}.report.json"),
            &serde_json::json!({"params": {"q1_fragments": {
                "reach_mz": 4.5, "step_mz": 0.75, "tolerances": {"offset_steps": 0.8}
            }}}),
        )
        .unwrap();

        let q_cid = [10u32, 11, 12, 13, 14, 15, 100, 65_699, 999_999];
        let q_rank = [0i32; 9];
        let q_base = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let q_rt = [100.0; 9];
        let q_mz = [410.0; 9];
        let q_score = [0.9; 9];
        let q_acc = [false; 9];
        let q_src = [0u32; 9];
        let rows = ShadowRows {
            source: &q_src,
            cid: &q_cid,
            base: &q_base,
            apex_rt: &q_rt,
            precursor_mz: &q_mz,
            score: &q_score,
            accepted: &q_acc,
            peak_rank: &q_rank,
        };
        let tables = vec![psms];
        let windows = vec![String::new()];
        let inputs = ShadowInputs::new("", &windows).with_psms_extracted(&tables);
        let examined: Vec<usize> = (0..q_cid.len()).collect();
        let q = load_q1_run(0, &rows, &inputs, &examined).unwrap().unwrap();
        assert_eq!(q.get(10, 0), Some((&[2.0f32, 2.0][..], &[3.0f32, 3.0][..])));
        assert_eq!(
            q.get(11, 0),
            Some((&[2.0f32, 2.0, 2.0][..], &[3.0f32, 3.0, 3.0][..]))
        );
        assert_eq!(q.get(12, 0), None);
        assert_eq!(q.get(13, 0), Some((&[][..], &[][..])));
        assert_eq!(q.get(14, 0), Some((&[][..], &[][..])));
        assert_eq!(q.get(15, 0), None);
        assert_eq!(
            q.get(100, 0),
            Some((&[1.0f32, 2.0][..], &[0.0f32, 3.0][..]))
        );
        assert_eq!(
            q.get(65_699, 0),
            Some((&[1.0f32, 2.0][..], &[0.0f32, 3.0][..]))
        );
        assert_eq!(q.get(999_999, 0), None);

        // Parity vs `q1_shadow_ref` with a lender sharing cid 10's 2 fragments.
        let mut frags: HashMap<u32, Vec<f64>> = HashMap::new();
        frags.insert(1, vec![200.0, 300.0]);
        frags.insert(10, vec![200.0, 300.0]);
        frags.insert(12, vec![200.0, 300.0]);
        let frag_store = FragStore::from_map(&frags);
        let p_cid = [1u32, 10, 12];
        let p_base = [1u32, 2, 3];
        let p_rt = [100.0; 3];
        let p_mz = [412.25, 410.0, 410.0];
        let p_score = [0.99, 0.9, 0.9];
        let p_acc = [true, false, false];
        let p_rank = [0i32; 3];
        let p_src = [0u32; 3];
        let p_rows = ShadowRows {
            source: &p_src,
            cid: &p_cid,
            base: &p_base,
            apex_rt: &p_rt,
            precursor_mz: &p_mz,
            score: &p_score,
            accepted: &p_acc,
            peak_rank: &p_rank,
        };
        let prm = ShadowParams {
            min_shared: 2,
            ppm: 10.0,
            rt_s: 3.0,
            region: 8,
            im_tol: 0.0,
            q1: true,
        };
        let im = RunApexIm::empty();
        let q1_ix = Q1Index::build(&[0], &p_rows, &im, prm.rt_s);
        for row_i in [1usize, 2] {
            assert_eq!(
                q1_shadow(row_i, &p_rows, &q, &q1_ix, &frag_store, &im, prm),
                q1_shadow_ref(row_i, &p_rows, &q, &[0], &frags, &[], prm),
                "row {row_i}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn q1_active_run_skips_reading_isolation_windows() {
        use mumdia_io::table::{write_table, Col};
        let dir = std::env::temp_dir().join(format!(
            "mumdia_shadow_q1_skip_iw_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let frag = dir.join("frag.parquet").display().to_string();
        write_table(
            &frag,
            vec![
                Col::U32("candidate_id".into(), vec![1, 1, 2, 2]),
                Col::F64("mz".into(), vec![200.0, 300.0, 200.0, 300.0]),
            ],
        )
        .unwrap();
        let psms = dir.join("psms_extracted.parquet").display().to_string();
        write_table(
            &psms,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::I32("peak_rank".into(), vec![0, 0]),
                Col::ListF32("q1f_frag_class".into(), vec![vec![1.0; 2], vec![2.0; 2]]),
                Col::ListF32("q1f_frag_offset".into(), vec![vec![0.0; 2], vec![3.0; 2]]),
            ],
        )
        .unwrap();
        mumdia_io::json::write_json(
            &format!("{psms}.report.json"),
            &serde_json::json!({"params": {"q1_fragments": {
                "reach_mz": 4.5, "step_mz": 0.75, "tolerances": {"offset_steps": 0.8}
            }}}),
        )
        .unwrap();
        let missing_iw = dir.join("does_not_exist_iw.parquet").display().to_string();
        let source = [0u32, 0];
        let cid = [1u32, 2];
        let base = [10u32, 20];
        let rt = [100.0, 100.0];
        let mz = [412.25, 410.0];
        let score = [0.99, 0.9];
        let accepted = [true, false];
        let peak_rank = [0i32, 0];
        let rows = ShadowRows {
            source: &source,
            cid: &cid,
            base: &base,
            apex_rt: &rt,
            precursor_mz: &mz,
            score: &score,
            accepted: &accepted,
            peak_rank: &peak_rank,
        };
        let prm = ShadowParams {
            min_shared: 2,
            ppm: 10.0,
            rt_s: 3.0,
            region: 8,
            im_tol: 0.0,
            q1: true,
        };
        let windows = vec![missing_iw];
        let tables = vec![psms];
        let inputs = ShadowInputs::new(&frag, &windows).with_psms_extracted(&tables);
        assert_eq!(flag(&rows, &inputs, prm).unwrap(), vec![false, true]);
        // `len() < n_sources` check still bails.
        let empty_inputs = ShadowInputs::new(&frag, &[]).with_psms_extracted(&tables);
        assert!(flag(&rows, &empty_inputs, prm).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_fragments_parallel_pruned_preserves_order_across_part_boundaries_and_dtypes() {
        use mumdia_io::table::{write_table, Col, TableWriter};
        let dir = std::env::temp_dir().join(format!(
            "mumdia_shadow_frag_csr_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Multi-row-group sorted table with cid 2 straddling row groups 0 and 1, cid 3
        //    skipped, and Float32 vs Float64 bit-identity (`f64::from`).
        let cids = vec![1u32, 1, 2, 2, 2, 2, 3, 3, 5, 5, 5, 5];
        let mz_f32 = vec![
            500.1f32, 200.2, 600.3, 100.4, 400.5, 300.6, 700.7, 800.8, 900.1, 150.2, 250.3, 350.4,
        ];
        let mz_f64: Vec<f64> = mz_f32.iter().map(|&x| f64::from(x)).collect();
        let p64 = dir.join("frags_f64.parquet").display().to_string();
        let mut w = TableWriter::new(&p64).with_row_group_rows(4);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cids.clone()),
            Col::F64("mz".into(), mz_f64.clone()),
        ])
        .unwrap();
        w.close().unwrap();
        let p32 = dir.join("frags_f32.parquet").display().to_string();
        let mut w = TableWriter::new(&p32).with_row_group_rows(4);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cids),
            Col::F32("mz".into(), mz_f32),
        ])
        .unwrap();
        w.close().unwrap();

        let need = [1u32, 2, 5];
        let bits = CidBitset::from_sorted(&need);
        let s64 = read_fragments_with_par_threshold(&p64, &need, &bits, 4).unwrap();
        let s32 = read_fragments_with_par_threshold(&p32, &need, &bits, 4).unwrap();
        assert_eq!(s64.get(3).map(FragSlice::len), None);
        assert_eq!(s32.get(3).map(FragSlice::len), None);
        for &(cid, want) in &[
            (1u32, &mz_f64[0..2]),
            (2u32, &mz_f64[2..6]),
            (5u32, &mz_f64[8..12]),
        ] {
            let g64: Vec<u64> = {
                let s = s64.get(cid).unwrap();
                (0..s.len()).map(|i| s.get_f64(i).to_bits()).collect()
            };
            let g32: Vec<u64> = {
                let s = s32.get(cid).unwrap();
                (0..s.len()).map(|i| s.get_f64(i).to_bits()).collect()
            };
            let w_bits: Vec<u64> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(g64, w_bits, "f64 cid={cid}");
            assert_eq!(g32, w_bits, "f32 cid={cid}");
        }

        // 2. Unsorted / interleaved `candidate_id` across row groups preserves exact file order.
        let p_uns = dir.join("frags_unsorted.parquet").display().to_string();
        let mut w = TableWriter::new(&p_uns).with_row_group_rows(3);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), vec![5, 2, 5, 1, 2, 5, 2, 1]),
            Col::F64(
                "mz".into(),
                vec![50.0, 20.0, 51.0, 10.0, 21.0, 52.0, 22.0, 11.0],
            ),
        ])
        .unwrap();
        w.close().unwrap();
        let s_uns = read_fragments_with_par_threshold(&p_uns, &need, &bits, 2).unwrap();
        let collect = |st: &FragStore, c: u32| -> Vec<f64> {
            let s = st.get(c).unwrap();
            (0..s.len()).map(|i| s.get_f64(i)).collect()
        };
        assert_eq!(collect(&s_uns, 1), vec![10.0, 11.0]);
        assert_eq!(collect(&s_uns, 2), vec![20.0, 21.0, 22.0]);
        assert_eq!(collect(&s_uns, 5), vec![50.0, 51.0, 52.0]);

        // 3. NaN `candidate_id` stats are never skipped by `candidate_row_group_spans`.
        let p_nan = dir.join("frags_nan_stats.parquet").display().to_string();
        let mut w = TableWriter::new(&p_nan).with_row_group_rows(2);
        w.write_cols(vec![
            Col::F64("candidate_id".into(), vec![100.0, 200.0, f64::NAN, 2.0]),
            Col::F64("mz".into(), vec![1.0, 2.0, 3.0, 4.0]),
        ])
        .unwrap();
        w.close().unwrap();
        let tf_nan = TableFile::open(&p_nan).unwrap();
        let spans = candidate_row_group_spans(&tf_nan, &[2]);
        assert!(
            spans.iter().any(|&(f, r)| f <= 2 && f + r >= 4),
            "NaN row group must not be skipped: {spans:?}"
        );

        // 4. `CidBitset::Hashed` fallback when `top - base >= 1 << 28`.
        let wide_cids = [1u32, (1u32 << 28) + 2];
        let wide_bits = CidBitset::from_sorted(&wide_cids);
        assert!(matches!(wide_bits, CidBitset::Hashed(_)));
        assert!(wide_bits.contains(1));
        assert!(wide_bits.contains((1u32 << 28) + 2));
        assert!(!wide_bits.contains(2));
        let p_wide = dir.join("frags_wide.parquet").display().to_string();
        write_table(
            &p_wide,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, (1u32 << 28) + 2]),
                Col::F64("mz".into(), vec![111.0, 222.0, 333.0]),
            ],
        )
        .unwrap();
        let s_wide = read_fragments_with_par_threshold(&p_wide, &wide_cids, &wide_bits, 1).unwrap();
        assert_eq!(collect(&s_wide, 1), vec![111.0]);
        assert_eq!(collect(&s_wide, (1u32 << 28) + 2), vec![333.0]);
        assert!(s_wide.get(2).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_fragments_many_disjoint_indexed_spans_bounds_buckets_and_preserves_order() {
        use mumdia_io::table::{Col, TableWriter};
        let dir = std::env::temp_dir().join(format!(
            "mumdia_shadow_disjoint_spans_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 32 small row groups written with offset indexes (mirroring `sub-library` fragments);
        // requesting every other row group yields 16 disjoint single-RG spans.
        let n_groups = 32u32;
        let rows_per_group = 4usize;
        let mut cids = Vec::with_capacity(n_groups as usize * rows_per_group);
        let mut mzs = Vec::with_capacity(n_groups as usize * rows_per_group);
        for g in 0..n_groups {
            for k in 0..rows_per_group {
                cids.push(g * 10);
                mzs.push(100.0 + f64::from(g) * 10.0 + k as f64 * 0.25);
            }
        }
        let path = dir.join("frags_many_rgs.parquet").display().to_string();
        let mut w = TableWriter::new(&path).with_row_group_rows(rows_per_group);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cids),
            Col::F64("mz".into(), mzs),
        ])
        .unwrap();
        w.close().unwrap();

        let need: Vec<u32> = (0..n_groups).step_by(2).map(|g| g * 10).collect();
        let bits = CidBitset::from_sorted(&need);
        let tf = TableFile::open(&path).unwrap();
        let spans = candidate_row_group_spans(&tf, &need);
        assert_eq!(spans.len(), 16, "expected 16 disjoint spans: {spans:?}");

        let span_handles: Vec<TableFile> = spans
            .iter()
            .map(|&(first, nrows)| tf.span(first, nrows).unwrap())
            .collect();
        let buckets = pack_ordered_buckets(span_handles, 4);
        assert_eq!(buckets.len(), 4);
        let total_rows: usize = buckets.iter().flat_map(|b| b.iter()).map(|p| p.nrows).sum();
        assert_eq!(total_rows, 16 * rows_per_group);

        let store = read_fragments_with_par_threshold(&path, &need, &bits, 8).unwrap();
        for g in 0..n_groups {
            let cid = g * 10;
            if g % 2 == 0 {
                let s = store.get(cid).expect("kept cid must be present");
                let got: Vec<f64> = (0..s.len()).map(|i| s.get_f64(i)).collect();
                let want: Vec<f64> = (0..rows_per_group)
                    .map(|k| 100.0 + f64::from(g) * 10.0 + k as f64 * 0.25)
                    .collect();
                assert_eq!(got, want, "cid={cid}");
            } else {
                assert!(store.get(cid).is_none(), "skipped cid={cid} must be absent");
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
