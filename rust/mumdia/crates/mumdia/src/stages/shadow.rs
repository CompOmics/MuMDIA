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
//! (`extract::apex_im_by_peak`); a row without one keeps the m/z-and-RT test alone, so with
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
use std::collections::{HashMap, HashSet};

use anyhow::{bail, Context, Result};
use arrow::array::{Array, Float32Array, Float64Array, UInt32Array};
use mumdia_io::table::TableFile;
use rayon::prelude::*;

use super::prescan::WindowLookup;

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

/// A lender: `(apex_rt, score, candidate_id, base_peptide_id, apex 1/K0)`.
type Lender = (f64, f64, u32, u32, Option<f64>);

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

/// The Q1 term of one run (`rescore.shadow_q1`): from its extract report, the distance
/// within which two precursors are co-isolated (twice the window's reach, m/z), the step
/// (m/z) and the decision's offset tolerance (steps); and per examined row, keyed by
/// `(candidate_id, peak_rank)`, its fragments' classes and Q1 offsets in the library's
/// order.
struct Q1Run {
    reach: f64,
    step: f64,
    tol: f64,
    rows: HashMap<(u32, i32), (Vec<f32>, Vec<f32>)>,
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

/// The Q1 term of every run, `None` for a run without the decisions (with a warning). Reads
/// the lists only for the rows in `examine`.
fn q1_runs(
    rows: &ShadowRows,
    inputs: &ShadowInputs,
    n_sources: usize,
    examine: &[bool],
) -> Result<Vec<Option<Q1Run>>> {
    let mut want: Vec<std::collections::HashSet<(u32, i32)>> = vec![Default::default(); n_sources];
    for (i, &e) in examine.iter().enumerate() {
        if e {
            want[rows.source[i] as usize].insert((rows.cid[i], rows.peak_rank[i]));
        }
    }
    (0..n_sources)
        .map(|s| {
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
            let t = if std::path::Path::new(path).exists() {
                Some(TableFile::open(path)?)
            } else {
                None
            };
            let (Some(q), Some(t)) = (q, t.filter(|t| t.has_column("q1f_frag_class"))) else {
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
            let mut out: HashMap<(u32, i32), (Vec<f32>, Vec<f32>)> = HashMap::new();
            let want = &want[s];
            t.for_each_batch(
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
                        if want.contains(&key) {
                            out.insert(
                                key,
                                (
                                    cls.row_slice(k, "q1f_frag_class")?.to_vec(),
                                    off.row_slice(k, "q1f_frag_offset")?.to_vec(),
                                ),
                            );
                        }
                    }
                    Ok(())
                },
            )?;
            Ok(Some(Q1Run {
                reach: 2.0 * reach,
                step,
                tol,
                rows: out,
            }))
        })
        .collect()
}

/// The apex 1/K0 of every row, joined from its run's `psms_extracted` on
/// `(candidate_id, peak_rank)`; `None` for a row without one. Empty when the 1/K0 term is
/// off, and, with a warning, when the caller passed no `psms_extracted` for the runs, so
/// the default costs nothing per row: read it through `apex_im`.
fn apex_ims(
    rows: &ShadowRows,
    inputs: &ShadowInputs,
    prm: ShadowParams,
    n_sources: usize,
) -> Result<Vec<Option<f64>>> {
    if prm.im_tol <= 0.0 {
        return Ok(Vec::new());
    }
    if inputs.psms_extracted.len() < n_sources {
        tracing::warn!(
            given = inputs.psms_extracted.len(),
            runs = n_sources,
            "rescore: shadow_im_tolerance is set, but this rescore has no psms_extracted for \
             every run; the shadow test runs without its 1/K0 term"
        );
        return Ok(Vec::new());
    }
    let by_source: Vec<std::collections::BTreeMap<(u32, i32), f64>> = inputs.psms_extracted
        [..n_sources]
        .iter()
        .map(|p| {
            // A grouped run that did not pool its bands has no run-level table; its rows
            // keep the m/z-and-RT test.
            if !std::path::Path::new(p).exists() {
                tracing::warn!(
                    psms_extracted = %p,
                    "rescore: no psms_extracted for the shadow test's 1/K0 term of this run"
                );
                return Ok(std::collections::BTreeMap::new());
            }
            crate::stages::extract::apex_im_by_peak(p)
        })
        .collect::<Result<_>>()?;
    if by_source.iter().all(std::collections::BTreeMap::is_empty) {
        return Ok(Vec::new());
    }
    Ok((0..rows.cid.len())
        .map(|i| {
            by_source[rows.source[i] as usize]
                .get(&(rows.cid[i], rows.peak_rank[i]))
                .copied()
        })
        .collect())
}

/// Row `i`'s apex 1/K0 from [`apex_ims`], `None` when it has none or the term is off.
fn apex_im(im: &[Option<f64>], i: usize) -> Option<f64> {
    im.get(i).copied().flatten()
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

/// Library fragment m/z of every candidate in `need`, in the library's order (the order of
/// the per-fragment Q1 decision lists).
fn read_fragments(path: &str, need: &HashSet<u32>) -> Result<HashMap<u32, Vec<f64>>> {
    let t = TableFile::open(path).with_context(|| format!("shadow: library fragments {path}"))?;
    let mut out: HashMap<u32, Vec<f64>> = HashMap::with_capacity(need.len());
    t.for_each_batch(Some(&["candidate_id", "mz"]), 1 << 20, |b| {
        let ci = b.schema().index_of("candidate_id")?;
        let mi = b.schema().index_of("mz")?;
        let cid = b
            .column(ci)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .context("shadow: lib_fragments.candidate_id is not u32")?;
        let mzc = b.column(mi);
        let mz: Vec<f64> = if let Some(a) = mzc.as_any().downcast_ref::<Float64Array>() {
            a.values().to_vec()
        } else if let Some(a) = mzc.as_any().downcast_ref::<Float32Array>() {
            a.values().iter().map(|&x| x as f64).collect()
        } else {
            bail!("shadow: lib_fragments.mz is neither f64 nor f32");
        };
        for (i, &c) in cid.values().iter().enumerate() {
            if need.contains(&c) {
                out.entry(c).or_default().push(mz[i]);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// [`fragment_index`]: `(fragment m/z, the lender's position in its list)`, ascending.
type FragIndex = Vec<(f64, u32)>;

/// Every fragment of a lender list as `(m/z, the lender's position in the list)`, ascending
/// by m/z. Built once per list, so a row looks its fragments up instead of pooling and
/// sorting its lenders' fragments again.
fn fragment_index(cids: impl Iterator<Item = u32>, frags: &HashMap<u32, Vec<f64>>) -> FragIndex {
    let mut v = Vec::new();
    for (p, c) in cids.enumerate() {
        if let Some(f) = frags.get(&c) {
            v.extend(f.iter().map(|&m| (m, p as u32)));
        }
    }
    v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v
}

/// The window test of row `i` (the module doc) against the lenders of its run and window,
/// `cands` ascending by apex RT, and their fragments, `index`. A fragment of `own` is shared
/// when a fragment of a lender that qualifies for this row lies within `ppm` of it; the
/// nearest such fragment decides, and it is within the tolerance exactly when any is.
#[allow(clippy::too_many_arguments)]
fn window_shadow(
    i: usize,
    rows: &ShadowRows,
    cands: &[Lender],
    index: &[(f64, u32)],
    own: &[f64],
    frags: &HashMap<u32, Vec<f64>>,
    im: &[Option<f64>],
    prm: ShadowParams,
) -> bool {
    let rt = rows.apex_rt[i];
    let lo = cands.partition_point(|c| c.0 < rt - prm.rt_s);
    let hi = lo
        + cands[lo..]
            .iter()
            .position(|c| c.0 > rt + prm.rt_s)
            .unwrap_or(cands.len() - lo);
    let lends = |p: usize| {
        if p < lo || p >= hi {
            return false;
        }
        let c = &cands[p];
        if c.2 == rows.cid[i] || c.3 == rows.base[i] || c.1 <= rows.score[i] {
            return false;
        }
        // The 1/K0 term: a lender separated in mobility shares no fragment peak.
        !matches!((apex_im(im, i), c.4), (Some(a), Some(b)) if (a - b).abs() > prm.im_tol)
    };
    let shared = own
        .iter()
        .filter(|&&f| {
            let p = index.partition_point(|e| e.0 < f);
            let tol = f * prm.ppm * 1e-6;
            index[p..]
                .iter()
                .take_while(|e| (e.0 - f).abs() <= tol)
                .any(|e| lends(e.1 as usize))
                || index[..p]
                    .iter()
                    .rev()
                    .take_while(|e| (f - e.0).abs() <= tol)
                    .any(|e| lends(e.1 as usize))
        })
        .count();
    // A row with no lending fragment at all is never demoted, also at `min_shared` 0.
    shared >= prm.min_shared
        && (prm.min_shared > 0
            || (lo..hi).any(|p| lends(p) && frags.get(&cands[p].2).is_some_and(|f| !f.is_empty())))
}

/// A window's lenders sorted by apex RT alongside their sorted fragment m/z index.
type WindowLenders<'a> = (&'a [Lender], &'a [(f64, u32)]);

/// [`window_shadow`] across multiple isolation windows that hold row `i`'s precursor m/z
/// (overlapping, staggered, nested, or scanning-quadrupole fallback): a fragment of `own` is
/// shared when any qualifying lender in any of those windows carries a fragment within `ppm`.
#[allow(clippy::too_many_arguments)]
fn windows_shadow(
    i: usize,
    rows: &ShadowRows,
    win_lists: &[WindowLenders<'_>],
    own: &[f64],
    frags: &HashMap<u32, Vec<f64>>,
    im: &[Option<f64>],
    prm: ShadowParams,
) -> bool {
    let rt = rows.apex_rt[i];
    let spans: Vec<(usize, usize)> = win_lists
        .iter()
        .map(|&(cands, _)| {
            let lo = cands.partition_point(|c| c.0 < rt - prm.rt_s);
            let hi = lo
                + cands[lo..]
                    .iter()
                    .position(|c| c.0 > rt + prm.rt_s)
                    .unwrap_or(cands.len() - lo);
            (lo, hi)
        })
        .collect();
    let lends = |cands: &[Lender], lo: usize, hi: usize, p: usize| {
        if p < lo || p >= hi {
            return false;
        }
        let c = &cands[p];
        if c.2 == rows.cid[i] || c.3 == rows.base[i] || c.1 <= rows.score[i] {
            return false;
        }
        !matches!((apex_im(im, i), c.4), (Some(a), Some(b)) if (a - b).abs() > prm.im_tol)
    };
    let shared = own
        .iter()
        .filter(|&&f| {
            let tol = f * prm.ppm * 1e-6;
            win_lists
                .iter()
                .zip(&spans)
                .any(|(&(cands, index), &(lo, hi))| {
                    if lo == hi {
                        return false;
                    }
                    let p = index.partition_point(|e| e.0 < f);
                    index[p..]
                        .iter()
                        .take_while(|e| (e.0 - f).abs() <= tol)
                        .any(|e| lends(cands, lo, hi, e.1 as usize))
                        || index[..p]
                            .iter()
                            .rev()
                            .take_while(|e| (f - e.0).abs() <= tol)
                            .any(|e| lends(cands, lo, hi, e.1 as usize))
                })
        })
        .count();
    shared >= prm.min_shared
        && (prm.min_shared > 0
            || win_lists
                .iter()
                .zip(&spans)
                .any(|(&(cands, _), &(lo, hi))| {
                    (lo..hi).any(|p| {
                        lends(cands, lo, hi, p)
                            && frags.get(&cands[p].2).is_some_and(|f| !f.is_empty())
                    })
                }))
}

/// The Q1 test of row `i` (the module doc): its co-isolated lenders by precursor m/z, and
/// its shared fragments counted by where their signal sits in Q1. `lenders` are the run's
/// accepted rows ascending by precursor m/z and `index` their fragments.
#[allow(clippy::too_many_arguments)]
fn q1_shadow(
    i: usize,
    rows: &ShadowRows,
    q: &Q1Run,
    lenders: &[usize],
    index: &[(f64, u32)],
    frags: &HashMap<u32, Vec<f64>>,
    im: &[Option<f64>],
    prm: ShadowParams,
) -> bool {
    let Some(own) = frags.get(&rows.cid[i]) else {
        return false;
    };
    let (pm, rt) = (rows.precursor_mz[i], rows.apex_rt[i]);
    let lo = lenders.partition_point(|&j| rows.precursor_mz[j] < pm - q.reach);
    let hi = lo
        + lenders[lo..]
            .iter()
            .position(|&j| rows.precursor_mz[j] > pm + q.reach)
            .unwrap_or(lenders.len() - lo);
    let lends = |p: usize| {
        if p < lo || p >= hi {
            return false;
        }
        let j = lenders[p];
        if (rows.apex_rt[j] - rt).abs() > prm.rt_s
            || rows.cid[j] == rows.cid[i]
            || rows.base[j] == rows.base[i]
            || rows.score[j] <= rows.score[i]
        {
            return false;
        }
        !matches!((apex_im(im, i), apex_im(im, j)), (Some(a), Some(b)) if (a - b).abs() > prm.im_tol)
    };
    let lists = q
        .rows
        .get(&(rows.cid[i], rows.peak_rank[i]))
        .filter(|(c, o)| c.len() == own.len() && o.len() == own.len());
    let mut total = 0.0f64;
    for (k, &f) in own.iter().enumerate() {
        let tol = f * prm.ppm * 1e-6;
        let a = index.partition_point(|e| e.0 < f - tol);
        let mut best: Option<f64> = None;
        for e in &index[a..] {
            if e.0 > f + tol {
                break;
            }
            if !lends(e.1 as usize) {
                continue;
            }
            let b = match lists {
                // The lender's precursor m/z offset in steps.
                Some((c, o)) => q1_borrowed(
                    c[k],
                    o[k],
                    (rows.precursor_mz[lenders[e.1 as usize]] - pm) / q.step,
                    q.tol,
                ),
                None => 1.0,
            };
            best = Some(best.map_or(b, |x: f64| x.max(b)));
        }
        if let Some(b) = best {
            total += b;
        }
    }
    // A row with no lending fragment at all is never demoted, also at `min_shared` 0.
    total >= prm.min_shared as f64
        && (prm.min_shared > 0
            || (lo..hi).any(|p| {
                lends(p)
                    && frags
                        .get(&rows.cid[lenders[p]])
                        .is_some_and(|f| !f.is_empty())
            }))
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
    let windows: Vec<WindowLookup> = inputs.isolation_windows[..n_sources]
        .iter()
        .map(|p| read_windows(p))
        .collect::<Result<_>>()?;
    // Only the accepted and the examined rows read their windows, so they are found per row.
    let wins = |i: usize| windows_of(&windows[rows.source[i] as usize], rows.precursor_mz[i]);
    let im = apex_ims(rows, inputs, prm, n_sources)?;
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
    let mut in_region = vec![false; n];
    for idx in by_source.iter_mut() {
        let nacc = idx.iter().filter(|&&i| rows.accepted[i as usize]).count();
        idx.retain(|&i| usable(i as usize));
        idx.sort_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            crate::stats::cmp_desc_nan_last_f64(rows.score[a], rows.score[b])
                .then(rows.cid[a].cmp(&rows.cid[b]))
                .then(rows.peak_rank[a].cmp(&rows.peak_rank[b]))
                .then(a.cmp(&b))
        });
        for &i in idx.iter().take(prm.region.saturating_mul(nacc)) {
            in_region[i as usize] = true;
        }
    }

    // Lenders per (run, window), in every window that holds them: (apex_rt, score, cid,
    // base), ascending by apex_rt.
    let mut lenders: HashMap<(u32, u32), Vec<Lender>> = HashMap::new();
    for i in 0..n {
        if rows.accepted[i] && usable(i) {
            for w in wins(i) {
                lenders.entry((rows.source[i], w)).or_default().push((
                    rows.apex_rt[i],
                    rows.score[i],
                    rows.cid[i],
                    rows.base[i],
                    apex_im(&im, i),
                ));
            }
        }
    }
    for v in lenders.values_mut() {
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    }

    let mut need: HashSet<u32> = HashSet::new();
    for (i, &reg) in in_region.iter().enumerate() {
        if reg || rows.accepted[i] {
            need.insert(rows.cid[i]);
        }
    }
    let frags = read_fragments(inputs.lib_fragments, &need)?;

    // The Q1 term (`rescore.shadow_q1`): per run its reach, step, tolerance and the examined
    // rows' decisions, and its lenders ascending by precursor m/z.
    let q1: Vec<Option<Q1Run>> = if prm.q1 {
        q1_runs(rows, inputs, n_sources, &in_region)?
    } else {
        (0..n_sources).map(|_| None).collect()
    };
    let mut q1_lenders: Vec<Vec<usize>> = vec![Vec::new(); n_sources];
    if prm.q1 {
        for i in 0..n {
            if rows.accepted[i] && usable(i) {
                q1_lenders[rows.source[i] as usize].push(i);
            }
        }
        for v in q1_lenders.iter_mut() {
            v.sort_by(|&a, &b| {
                rows.precursor_mz[a]
                    .total_cmp(&rows.precursor_mz[b])
                    .then(a.cmp(&b))
            });
        }
    }
    // The lenders' fragments, sorted once per lender list: per run for the Q1 term, per
    // (run, window) for the runs without it.
    let q1_index: Vec<FragIndex> = q1_lenders
        .par_iter()
        .zip(q1.par_iter())
        .map(|(l, q)| match q {
            Some(_) => fragment_index(l.iter().map(|&j| rows.cid[j]), &frags),
            None => Vec::new(),
        })
        .collect();
    let lenders: HashMap<(u32, u32), (Vec<Lender>, FragIndex)> = lenders
        .into_par_iter()
        .filter(|(k, _)| q1[k.0 as usize].is_none())
        .map(|(k, v)| {
            let index = fragment_index(v.iter().map(|c| c.2), &frags);
            (k, (v, index))
        })
        .collect();

    let demote: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !in_region[i] {
                return false;
            }
            let s = rows.source[i] as usize;
            if let Some(q) = &q1[s] {
                return q1_shadow(i, rows, q, &q1_lenders[s], &q1_index[s], &frags, &im, prm);
            }
            let Some(own) = frags.get(&rows.cid[i]) else {
                return false;
            };
            let ws = wins(i);
            let win_lists: Vec<WindowLenders<'_>> = ws
                .iter()
                .filter_map(|&w| {
                    lenders
                        .get(&(rows.source[i], w))
                        .map(|(c, ix)| (c.as_slice(), ix.as_slice()))
                })
                .collect();
            match win_lists.as_slice() {
                [] => false,
                [(cands, index)] => window_shadow(i, rows, cands, index, own, &frags, &im, prm),
                many => windows_shadow(i, rows, many, own, &frags, &im, prm),
            }
        })
        .collect();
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

    /// The window test as it was: the qualifying lenders' fragments pooled and sorted per row.
    fn window_shadow_ref(
        i: usize,
        rows: &ShadowRows,
        cands: &[Lender],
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
            .rows
            .get(&(rows.cid[i], rows.peak_rank[i]))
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
                (0..n)
                    .map(|_| (next(4) > 0).then(|| 0.8 + next(10) as f64 * 0.02))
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
            let mut cands: Vec<Lender> = (0..n)
                .filter(|&i| accepted[i])
                .map(|i| (apex[i], score[i], cid[i], base[i], apex_im(&im, i)))
                .collect();
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
            let index = fragment_index(cands.iter().map(|c| c.2), &frags);
            let mut q1l: Vec<usize> = (0..n).filter(|&i| accepted[i]).collect();
            q1l.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]).then(a.cmp(&b)));
            let q1i = fragment_index(q1l.iter().map(|&j| cid[j]), &frags);
            let q = Q1Run {
                reach: 2.0,
                step: 0.7614,
                tol: 0.8,
                rows: q1rows,
            };
            for (i, c) in cid.iter().enumerate() {
                if let Some(own) = frags.get(c) {
                    let want = window_shadow_ref(i, &rows, &cands, own, &frags, &im, prm);
                    assert_eq!(
                        window_shadow(i, &rows, &cands, &index, own, &frags, &im, prm),
                        want,
                        "window test, round {round} row {i}"
                    );
                    if want {
                        demoted += 1;
                    } else {
                        kept += 1;
                    }
                }
                let want = q1_shadow_ref(i, &rows, &q, &q1l, &frags, &im, prm);
                assert_eq!(
                    q1_shadow(i, &rows, &q, &q1l, &q1i, &frags, &im, prm),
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
}
