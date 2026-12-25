//! The final pass's ion-mobility and fragment mass calibration from the bootstrap search
//! (`rt_im_train.bootstrap_im_mass_anchors`, docs/08_rt_im_train.md section 4k).
//!
//! The bootstrap pass (`rt_bootstrap::refit`) searches the run once and finds several times
//! the seed's confident targets, but until this module it refitted only the multi-head
//! retention-time library: the final pass still took its 1/K0 anchors and window from the
//! seed PSMs and extract its mass calibration from the seed's `masscal.json`. On a run whose
//! seed found few or no confident targets those stay uncalibrated.
//!
//! After the bootstrap rescore, [`write()`] writes the bootstrap search's PSMs at
//! `spectrum_q <= max(q_train, im_window_sizing_q)` in the seed's column shape
//! ([`RECAL_PSMS`]: observed 1/K0 = the extraction's `apex_im`, which is the seed's
//! `observed_im` rule at the extraction apex, observed RT = `apex_rt`, `spectrum_q` = the
//! single-run PSM `q_value`), and fits a `masscal.json` beside it from the fragment
//! deviations of the targets at `q_value <= q_train` at their apex scan, by the seed's rule
//! (the nearest peak to every library fragment within the collection window,
//! `MassCal::fit_from`). [`recalibration`] hands both to the final pass's rt-im-train and
//! extract. Anything missing, too small or written for another seed keeps the seed's
//! calibrations.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result};
use arrow::array::{Array, Float32Array, Float64Array, UInt32Array};
use mumdia_core::config::Config;
use mumdia_core::schema::artifact;
use mumdia_io::table::{require_no_nulls, Col, TableFile};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

/// The bootstrap search's PSMs in the seed's column shape, inside `rt_bootstrap/`.
pub const RECAL_PSMS: &str = "recal_psms.parquet";
/// What [`write()`] wrote and for which seed, inside `rt_bootstrap/`; written last, so a pass
/// that stopped half-way leaves none.
pub const RECAL_JSON: &str = "recal.json";

/// The calibration inputs the final pass takes from the bootstrap search ([`recalibration`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Recal {
    /// The seed-shaped PSMs: the ion-mobility anchors and the 1/K0 window sizing.
    pub psms: String,
    /// The fragment mass calibration fitted on them; `None` keeps the seed's.
    pub mass_cal: Option<String>,
    /// The bootstrap pass's own calibrated `w_im` and the `cal.json` it is read from: the
    /// final window's floor, because that window bounded the 1/K0 the pass could observe.
    pub w_im_floor: Option<(f64, String)>,
}

/// The inputs of [`write()`].
pub struct RecalParams<'a> {
    pub cfg: &'a Config,
    /// The bootstrap pass's single-run scored table.
    pub scored: &'a str,
    /// The bootstrap pass's extracted table, for each row's `precursor_mz`, `apex_im`,
    /// `predicted_irt` and `n_matched_fragments`.
    pub psms_extracted: &'a str,
    /// The run's MS2 spectra.
    pub ms2: &'a str,
    pub lib_f: &'a str,
    /// The run's seed table: its report's content hash ties the output to it, and its
    /// `masscal.json` sets the deviation collection window.
    pub seed: &'a str,
    /// The bootstrap directory, where the outputs go.
    pub dir: &'a str,
}

/// What [`write()`] wrote.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecalSummary {
    pub rows: usize,
    /// Targets at `q_value <= q_train` with an observed 1/K0: the ion-mobility anchors.
    pub im_anchors: usize,
    /// Calibrant deviations, and whether a mass calibration was fitted from them.
    pub n_dev: usize,
    pub mass_cal: bool,
}

/// The bootstrap directories whose pass wrote a recalibration in this process. The final
/// pass takes one only from here ([`bootstrapped_here`]): a `recal.json` an earlier
/// invocation left in the directory is never this run's, whatever its seed hash says.
static WRITTEN: std::sync::Mutex<BTreeSet<String>> = std::sync::Mutex::new(BTreeSet::new());

fn written() -> std::sync::MutexGuard<'static, BTreeSet<String>> {
    WRITTEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A bootstrap directory as [`WRITTEN`] holds it: its components joined by `/`, without
/// repeated or trailing separators. The pass records the directory it wrote to and the final
/// pass asks by the run's output directory, and `out/` against `out` (or `\` against `/`)
/// spelled the same directory two ways, so the recalibration was written and never taken.
/// A key only: never opened as a path.
fn written_key(dir: &str) -> String {
    let parts: Vec<&str> = dir.split(['/', '\\']).filter(|c| !c.is_empty()).collect();
    let root = if dir.starts_with(['/', '\\']) {
        "/"
    } else {
        ""
    };
    format!("{root}{}", parts.join("/"))
}

/// Whether the run in `out` took the bootstrap pass in this process and it wrote a
/// recalibration: the decision [`recalibration`] is handed.
pub fn bootstrapped_here(out: &str) -> bool {
    written().contains(&written_key(&super::dir(out)))
}

/// Remove an earlier pass's outputs from `dir`, so they cannot be taken for this one's.
pub fn remove_stale(dir: &str) {
    written().remove(&written_key(dir));
    let psms = format!("{dir}/{RECAL_PSMS}");
    for f in [
        format!("{dir}/{RECAL_JSON}"),
        crate::masscal::json_path(&psms),
        psms,
    ] {
        std::fs::remove_file(f).ok();
    }
}

/// The content hash `<seed>.report.json` records, when it does.
fn seed_hash(seed: &str) -> Option<String> {
    let v: serde_json::Value = mumdia_io::json::read_json(&format!("{seed}.report.json")).ok()?;
    v.get("content_hash")?.as_str().map(str::to_string)
}

/// The `w_im` of a `cal.json` whose ion mobility was calibrated (not the library fallback).
fn calibrated_w_im(cal: &str) -> Option<f64> {
    let v: serde_json::Value = mumdia_io::json::read_json(cal).ok()?;
    if v.get("im_method")?.as_str()? != "per_charge_linear_ccs" {
        return None;
    }
    v.get("w_im")?
        .as_f64()
        .filter(|w| w.is_finite() && *w > 0.0)
}

/// What the final pass of the run in `out` takes from its bootstrap search: `None` without
/// 1/K0 (`has_im`), with `bootstrap_im_mass_anchors` off, when this invocation did not take
/// the bootstrap pass for the run (`bootstrapped`, [`bootstrapped_here`]) or it wrote no
/// [`RECAL_JSON`], and, with a warning, when that record was written for another seed than
/// `seed` or its table or mass calibration cannot be read, so that a damaged file never
/// fails the final pass.
pub fn recalibration(
    cfg: &Config,
    out: &str,
    seed: &str,
    has_im: bool,
    bootstrapped: bool,
) -> Option<Recal> {
    if !(has_im && cfg.rt_im_train.bootstrap_im_mass_anchors && bootstrapped) {
        return None;
    }
    let d = super::dir(out);
    let record = format!("{d}/{RECAL_JSON}");
    if !std::path::Path::new(&record).exists() {
        return None;
    }
    let v: serde_json::Value = match mumdia_io::json::read_json(&record) {
        Ok(v) => v,
        Err(e) => {
            warn!(record = %record, error = %format!("{e:#}"), "rt-bootstrap: unreadable recalibration record; the final pass keeps the seed's ion-mobility and mass calibration");
            return None;
        }
    };
    let recorded = v.get("seed_content_hash").and_then(|h| h.as_str());
    if recorded.is_none() || recorded.map(str::to_string) != seed_hash(seed) {
        warn!(
            record = %record,
            seed = %seed,
            "rt-bootstrap: the recalibration record was written for another seed; the final \
             pass keeps the seed's ion-mobility and mass calibration"
        );
        return None;
    }
    let psms = format!("{d}/{RECAL_PSMS}");
    if !std::path::Path::new(&psms).exists() {
        return None;
    }
    let mass_cal =
        Some(crate::masscal::json_path(&psms)).filter(|m| std::path::Path::new(m).exists());
    // Read here what the final pass reads, so that a damaged file costs the recalibration and
    // not the run.
    if let Err(e) = readable(&psms, mass_cal.as_deref(), cfg) {
        warn!(
            psms = %psms,
            error = %format!("{e:#}"),
            "rt-bootstrap: the recalibration cannot be read; the final pass keeps the seed's              ion-mobility and mass calibration"
        );
        return None;
    }
    let cal = format!("{d}/cal.json");
    let w_im_floor = calibrated_w_im(&cal).map(|w| (w, cal));
    info!(
        psms = %psms,
        mass_cal = mass_cal.as_deref().unwrap_or("the seed's"),
        w_im_floor = w_im_floor.as_ref().map(|f| f.0),
        "rt-bootstrap: the final pass takes its ion-mobility and fragment mass calibration \
         from the bootstrap search (rt_im_train.bootstrap_im_mass_anchors)"
    );
    Some(Recal {
        psms,
        mass_cal,
        w_im_floor,
    })
}

/// Decode the columns rt-im-train reads from the recalibration table and parse its mass
/// calibration as extract does. The table is small (the bootstrap PSMs up to the sizing q).
fn readable(psms: &str, mass_cal: Option<&str>, cfg: &Config) -> Result<()> {
    let t = TableFile::open(psms)?;
    t.u32("candidate_id")?;
    t.u32("base_peptide_id")?;
    t.f64("spectrum_q")?;
    t.str("label")?;
    t.f64("precursor_mz")?;
    t.i32("charge")?;
    t.opt_f64("observed_im")?;
    if let Some(m) = mass_cal {
        crate::masscal::read_mass_cal(Some(m), cfg.extract.frag_tol_ppm)?;
    }
    Ok(())
}

/// The bootstrap rows [`write()`] keeps: per candidate, its best-scoring scored row with a
/// finite `q_value <= q_max`, score and `apex_rt` (equal scores by `super::beats`, not by
/// the table's row order), in ascending candidate order.
fn select(cid: &[u32], score: &[f64], q: &[f64], apex: &[f64], q_max: f64) -> BTreeMap<u32, usize> {
    let mut best: BTreeMap<u32, usize> = BTreeMap::new();
    for i in 0..cid.len() {
        if !(q[i].is_finite() && q[i] <= q_max && score[i].is_finite() && apex[i].is_finite()) {
            continue;
        }
        match best.get(&cid[i]) {
            Some(&j) if !super::beats((score[i], q[i], apex[i]), (score[j], q[j], apex[j])) => {}
            _ => {
                best.insert(cid[i], i);
            }
        }
    }
    best
}

/// The scored rows with a finite `q_value <= q_max`, read one row group at a time, so that
/// only those rows' strings are ever held (a bootstrap scored table has millions of rows).
#[derive(Default)]
struct ScoredRows {
    cid: Vec<u32>,
    pform: Vec<String>,
    charge: Vec<i32>,
    label: Vec<String>,
    protein: Vec<String>,
    base: Vec<u32>,
    score: Vec<f64>,
    q: Vec<f64>,
    apex: Vec<f64>,
    rank: Vec<i32>,
}

fn scored_rows(path: &str, q_max: f64) -> Result<ScoredRows> {
    let t = TableFile::open(path)?;
    let mut o = ScoredRows::default();
    for part in t.row_group_parts()? {
        let q = part.f64("q_value")?;
        let keep: Vec<usize> = (0..q.len())
            .filter(|&i| q[i].is_finite() && q[i] <= q_max)
            .collect();
        if keep.is_empty() {
            continue;
        }
        let (cid, score, apex) = (
            part.u32("candidate_id")?,
            part.f64("score")?,
            part.f64("apex_rt")?,
        );
        let (rank, charge, base) = (
            part.i32("selected_peak_rank")?,
            part.i32("charge")?,
            part.u32("base_peptide_id")?,
        );
        let (pform, label, protein) = (
            part.str("peptidoform")?,
            part.str("label")?,
            part.str("protein")?,
        );
        for i in keep {
            o.cid.push(cid[i]);
            o.pform.push(pform[i].clone());
            o.charge.push(charge[i]);
            o.label.push(label[i].clone());
            o.protein.push(protein[i].clone());
            o.base.push(base[i]);
            o.score.push(score[i]);
            o.q.push(q[i]);
            o.apex.push(apex[i]);
            o.rank.push(rank[i]);
        }
    }
    Ok(o)
}

/// One extracted row's columns [`write()`] needs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ext {
    mz: f64,
    im: Option<f64>,
    irt: f32,
    matched: i32,
}

/// The extracted rows of `want` (candidate, peak rank), read one row group at a time.
fn extracted_rows(path: &str, want: &BTreeSet<(u32, i32)>) -> Result<BTreeMap<u32, Ext>> {
    let t = TableFile::open(path)?;
    let mut out = BTreeMap::new();
    for part in t.row_group_parts()? {
        let cid = part.u32("candidate_id")?;
        let rank = if part.has_column("peak_rank") {
            part.i32("peak_rank")?
        } else {
            vec![0; cid.len()]
        };
        let keep: Vec<usize> = (0..cid.len())
            .filter(|&i| want.contains(&(cid[i], rank[i])))
            .collect();
        if keep.is_empty() {
            continue;
        }
        let mz = part.f64("precursor_mz")?;
        let im = part.opt_f64("apex_im")?;
        let irt = part.f32("predicted_irt")?;
        let matched = part.i32("n_matched_fragments")?;
        for i in keep {
            out.insert(
                cid[i],
                Ext {
                    mz: mz[i],
                    im: im[i],
                    irt: irt[i],
                    matched: matched[i],
                },
            );
        }
    }
    Ok(out)
}

/// An isolation window's bits: m/z lower and upper, 1/K0 lower and upper.
type WindowKey = (u64, u64, Option<u32>, Option<u32>);

/// The scans of a spectra table without their peaks, grouped by isolation window, to find
/// a PSM's apex scan ([`ScanIndex::apex`]).
struct ScanIndex {
    scan_index: Vec<u32>,
    rt: Vec<f64>,
    /// Per distinct window: its file rows, ascending in retention time (the file row on a
    /// tie).
    groups: Vec<(WindowKey, Vec<usize>)>,
}

impl ScanIndex {
    fn read(ms2: &str) -> Result<ScanIndex> {
        let t = TableFile::open(ms2)?;
        let scan_index = t.u32("scan_index")?;
        let rt = t.f64("rt_seconds")?;
        let lo = t.f64("window_lower")?;
        let hi = t.f64("window_upper")?;
        let opt = |name: &str| -> Result<Vec<Option<f32>>> {
            if t.has_column(name) {
                t.opt_f32(name)
            } else {
                Ok(vec![None; t.nrows])
            }
        };
        let (im_lo, im_hi) = (opt("window_im_lower")?, opt("window_im_upper")?);
        Ok(ScanIndex::new(scan_index, rt, &lo, &hi, &im_lo, &im_hi))
    }

    fn new(
        scan_index: Vec<u32>,
        rt: Vec<f64>,
        lo: &[f64],
        hi: &[f64],
        im_lo: &[Option<f32>],
        im_hi: &[Option<f32>],
    ) -> ScanIndex {
        let mut by: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
        for i in 0..rt.len() {
            let k = (
                lo[i].to_bits(),
                hi[i].to_bits(),
                im_lo[i].map(f32::to_bits),
                im_hi[i].map(f32::to_bits),
            );
            by.entry(k).or_default().push(i);
        }
        let groups = by
            .into_iter()
            .map(|(k, mut rows)| {
                rows.sort_by(|&a, &b| rt[a].total_cmp(&rt[b]).then(a.cmp(&b)));
                (k, rows)
            })
            .collect();
        ScanIndex {
            scan_index,
            rt,
            groups,
        }
    }

    /// The file row of the apex scan of a PSM at precursor `mz`, apex 1/K0 `im` and
    /// retention time `apex_rt`: of the scans whose isolation window covers `mz` and, when the
    /// window has 1/K0 bounds, whose 1/K0 range holds `im`, the one nearest `apex_rt`, the
    /// lower `scan_index` on a tie. A PSM without `im` matches no window with 1/K0 bounds:
    /// on diaPASEF slots that share an m/z range, the nearest scan could be another slot's.
    /// A scan without a retention time is never the apex: its distance is not a number, and
    /// no later scan compares below it.
    fn apex(&self, mz: f64, im: Option<f64>, apex_rt: f64) -> Option<usize> {
        let mut best: Option<(f64, u32, usize)> = None;
        for ((lo, hi, im_lo, im_hi), rows) in &self.groups {
            if !(mz >= f64::from_bits(*lo) && mz <= f64::from_bits(*hi)) {
                continue;
            }
            if let (Some(a), Some(b)) = (im_lo, im_hi) {
                let (a, b) = (f32::from_bits(*a) as f64, f32::from_bits(*b) as f64);
                if !im.is_some_and(|x| x >= a && x <= b) {
                    continue;
                }
            }
            let k = rows.partition_point(|&r| self.rt[r] < apex_rt);
            for &r in rows[k.saturating_sub(1)..(k + 1).min(rows.len())].iter() {
                if !self.rt[r].is_finite() {
                    continue;
                }
                let c = ((self.rt[r] - apex_rt).abs(), self.scan_index[r], r);
                if best.is_none_or(|b| (c.0, c.1) < (b.0, b.1)) {
                    best = Some(c);
                }
            }
        }
        best.map(|b| b.2)
    }
}

const FRAG_BITSET_MAX_SPAN: u64 = 512_000_000;

fn holds_any_sorted(want_sorted: &[u32], min: f64, max: f64) -> bool {
    let lo = min.max(0.0).floor() as u64;
    let hi = max.min(u32::MAX as f64).ceil() as u64;
    if lo > hi {
        return false;
    }
    let lo32 = lo as u32;
    let hi32 = hi as u32;
    let idx = want_sorted.partition_point(|&c| c < lo32);
    idx < want_sorted.len() && want_sorted[idx] <= hi32
}

/// Every library fragment m/z of `want_sorted` (strictly ascending and unique), in the file's
/// order per candidate, narrowed to the library's own f32 width as the seed holds it. Only the
/// row groups whose `candidate_id` statistics can hold one of them are streamed.
fn fragments(lib_f: &str, want_sorted: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); want_sorted.len()];
    if want_sorted.is_empty() {
        return Ok(out);
    }
    debug_assert!(want_sorted.windows(2).all(|w| w[0] < w[1]));
    let min_cid = want_sorted[0];
    let max_cid = want_sorted[want_sorted.len() - 1];
    let span_len = (max_cid as u64) - (min_cid as u64) + 1;
    let bits: Option<Vec<u64>> = if span_len <= FRAG_BITSET_MAX_SPAN {
        let n_words = (span_len as usize).div_ceil(64);
        let mut b = vec![0u64; n_words];
        for &c in want_sorted {
            let off = (c - min_cid) as usize;
            b[off >> 6] |= 1u64 << (off & 63);
        }
        Some(b)
    } else {
        None
    };

    let t = TableFile::open(lib_f)?;
    let stats = t.row_group_stats("candidate_id")?;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut first = 0usize;
    for s in &stats {
        let hit = match (s.min, s.max) {
            (Some(a), Some(b)) if a <= b => holds_any_sorted(want_sorted, a, b),
            (Some(_), Some(_)) => false,
            _ => true,
        };
        if hit && s.rows > 0 {
            match spans.last_mut() {
                Some(l) if l.0 + l.1 == first => l.1 += s.rows,
                _ => spans.push((first, s.rows)),
            }
        }
        first += s.rows;
    }

    let lookup = |c: u32| -> Option<usize> {
        if c < min_cid || c > max_cid {
            return None;
        }
        if let Some(b) = &bits {
            let off = (c - min_cid) as usize;
            if (b[off >> 6] & (1u64 << (off & 63))) == 0 {
                return None;
            }
        }
        want_sorted.binary_search(&c).ok()
    };

    for (start, nrows) in spans {
        let span = t.span(start, nrows)?;
        let reader = span.batches(Some(&["candidate_id", "mz"]), 1 << 16)?;
        let schema = reader.schema();
        let i_cid = schema.index_of("candidate_id")?;
        let i_mz = schema.index_of("mz")?;
        let mut row_offset = start;
        let mut last_cid: Option<u32> = None;
        let mut last_slot: Option<usize> = None;
        for batch in reader {
            let batch = batch?;
            let len = batch.num_rows();
            let a_cid = batch
                .column(i_cid)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32"))?;
            require_no_nulls(a_cid, "candidate_id", lib_f, row_offset)?;
            let cids = a_cid.values();
            let mz_col = batch.column(i_mz);
            if let Some(a_mz) = mz_col.as_any().downcast_ref::<Float32Array>() {
                let has_nulls = a_mz.null_count() > 0;
                let vals = a_mz.values();
                for (i, &c) in cids.iter().enumerate() {
                    let slot = if last_cid == Some(c) {
                        last_slot
                    } else {
                        let s = lookup(c);
                        last_cid = Some(c);
                        last_slot = s;
                        s
                    };
                    if let Some(s) = slot {
                        let v = if has_nulls && a_mz.is_null(i) {
                            f32::NAN
                        } else {
                            vals[i]
                        };
                        out[s].push(v);
                    }
                }
            } else if let Some(a_mz) = mz_col.as_any().downcast_ref::<Float64Array>() {
                let has_nulls = a_mz.null_count() > 0;
                let vals = a_mz.values();
                for (i, &c) in cids.iter().enumerate() {
                    let slot = if last_cid == Some(c) {
                        last_slot
                    } else {
                        let s = lookup(c);
                        last_cid = Some(c);
                        last_slot = s;
                        s
                    };
                    if let Some(s) = slot {
                        let v = if has_nulls && a_mz.is_null(i) {
                            f32::NAN
                        } else {
                            vals[i] as f32
                        };
                        out[s].push(v);
                    }
                }
            } else {
                anyhow::bail!("column 'mz' in {lib_f} is not f32 or f64");
            }
            row_offset += len;
        }
    }
    Ok(out)
}

/// The seed's calibrant rule on one PSM: for every library fragment, the ppm deviation of
/// the nearest peak of `peaks` within `collect_ppm` (`spectra::nearest_peak`), appended to
/// `devs` with the fragment m/z in `dev_mz`.
#[cfg(test)]
fn deviations(
    frags: &[f32],
    peaks: &[mumdia_core::types::Peak],
    collect_ppm: f64,
    devs: &mut Vec<f64>,
    dev_mz: &mut Vec<f64>,
) {
    for &f in frags {
        let fmz = f as f64;
        if let Some(j) = crate::spectra::nearest_peak(peaks, fmz, collect_ppm) {
            devs.push(mumdia_core::constants::ppm_diff(peaks[j].mz as f64, fmz));
            dev_mz.push(fmz);
        }
    }
}

/// The window (ppm) the calibrant deviations are collected in: the seed's tolerance `tol`
/// around the largest offset the bootstrap extraction matched at, at least 50 ppm (the seed's
/// own floor). The largest offset is the scalar or, when the offset is a curve over m/z, the
/// extreme of its grid: the scalar is that curve's level, and a fragment where the curve runs
/// further out was matched outside a window sized by the scalar alone.
fn collection_ppm(tol: f64, offset: &crate::masscal::MassOffset) -> f64 {
    let reach = offset
        .grid_ppm
        .iter()
        .fold(offset.scalar_ppm.abs(), |a, g| a.max(g.abs()));
    50.0_f64.max(tol + reach)
}

/// Write the bootstrap search's seed-shaped PSMs, the mass calibration fitted on them and
/// the record [`recalibration`] reads. An error, or fewer ion-mobility anchors than
/// `min_seed_for_calibration`, writes no record, so the final pass keeps the seed's
/// calibrations.
pub fn write(p: &RecalParams) -> Result<RecalSummary> {
    let rt = &p.cfg.rt_im_train;
    let q_train = rt.q_train;
    // The rows rt-im-train reads: the anchors at `q_train` and, under
    // `seed_decoy_corrected`, every PSM up to `im_window_sizing_q` for the window.
    let q_max = rt.seed_observed_im_q().unwrap_or(q_train).max(q_train);
    let hash = seed_hash(p.seed).context("the seed table has no report with a content hash")?;
    let mut t = scored_rows(p.scored, q_max)
        .with_context(|| format!("reading the bootstrap scored table {}", p.scored))?;
    let is_target: Vec<bool> = t.label.iter().map(|l| l == "target").collect();
    let best = select(&t.cid, &t.score, &t.q, &t.apex, q_max);
    let want: BTreeSet<(u32, i32)> = best.iter().map(|(&c, &i)| (c, t.rank[i])).collect();
    let ext = extracted_rows(p.psms_extracted, &want)?;
    let scans = ScanIndex::read(p.ms2)?;
    // (scored row, extracted row, apex file row), ascending in candidate.
    let rows: Vec<(usize, Ext, usize)> = best
        .iter()
        .filter_map(|(c, &i)| {
            let e = *ext.get(c)?;
            Some((i, e, scans.apex(e.mz, e.im, t.apex[i])?))
        })
        .collect();
    let row_scan_index: Vec<u32> = rows.iter().map(|r| scans.scan_index[r.2]).collect();
    drop(want);
    drop(ext);
    drop(scans);

    let anchor = |&(i, e, _): &(usize, Ext, usize)| {
        is_target[i] && t.q[i] <= q_train && e.im.is_some_and(|v| v.is_finite() && v > 0.0)
    };
    let im_anchors = rows.iter().filter(|r| anchor(r)).count();
    // The threshold is in distinct base peptides, the unit `rt_im_train::plan_anchors` counts
    // the seed anchors in and `rt_bootstrap` the search anchors: counted in precursors, the
    // charge states and modforms of a few peptides passed it and rt-im-train then found too
    // few anchors in the table.
    let anchor_peptides = rows
        .iter()
        .filter(|r| anchor(r))
        .map(|r| t.base[r.0])
        .collect::<BTreeSet<u32>>()
        .len();
    let need = rt.min_seed_for_calibration.max(2);
    if anchor_peptides < need {
        anyhow::bail!(
            "the bootstrap search has {anchor_peptides} target base peptides ({im_anchors} \
             precursors) at q_value <= {q_train} with an observed 1/K0 (need \
             rt_im_train.min_seed_for_calibration = {need})"
        );
    }

    // The mass calibrants: every target at `q_train`, with or without a 1/K0. `rows` is
    // strictly ascending in candidate_id (from `best: BTreeMap`), so `want_c` is strictly
    // ascending and unique, 1-to-1 with `cal_idx`.
    let mut want_c: Vec<u32> = Vec::new();
    let mut cal_entries: Vec<(u32, u32)> = Vec::new();
    for &(i, _, scan_row) in &rows {
        if is_target[i] && t.q[i] <= q_train {
            let cal_idx = u32::try_from(want_c.len())
                .context("too many calibration targets for u32 index")?;
            want_c.push(t.cid[i]);
            cal_entries.push((
                u32::try_from(scan_row).context("apex scan row exceeds u32")?,
                cal_idx,
            ));
        }
    }
    let frags = fragments(p.lib_f, &want_c)?;
    drop(want_c);
    cal_entries.sort_unstable();

    // The bootstrap extraction matched at the seed's offset plus or minus its tolerance, so
    // the collection window holds both; at least 50 ppm, the seed's own floor.
    let (offset, tol) = crate::masscal::read_mass_cal(
        Some(&crate::masscal::json_path(p.seed)),
        p.cfg.search_seed.fragment_tol_ppm,
    )?;
    let collect_ppm = collection_ppm(tol, &offset);

    let mut raw_devs: Vec<(u32, u32, f64, f64)> = if cal_entries.is_empty() {
        Vec::new()
    } else {
        let ms2_tf = TableFile::open(p.ms2)?;
        crate::spectra::refuse_thinned(&ms2_tf)?;
        let parts = ms2_tf.row_parts(rayon::current_num_threads().min(8))?;
        let mut first = Vec::with_capacity(parts.len());
        let mut acc = 0usize;
        for part in &parts {
            first.push(acc);
            acc += part.nrows;
        }
        type RecalPartRows = Vec<(u32, u32, f64, f64)>;
        let part_results: Vec<Result<RecalPartRows>> = parts
            .into_par_iter()
            .zip(first.into_par_iter())
            .map(|(part, f0)| -> Result<RecalPartRows> {
                let f_lo = u32::try_from(f0).context("ms2 part start exceeds u32")?;
                let f_hi = u32::try_from(f0 + part.nrows).context("ms2 part end exceeds u32")?;
                let a = cal_entries.partition_point(|&(sr, _)| sr < f_lo);
                let b = cal_entries.partition_point(|&(sr, _)| sr < f_hi);
                if a == b {
                    return Ok(Vec::new());
                }
                let slice = &cal_entries[a..b];
                let mut cursor = 0usize;
                let mut batch_start = f0;
                let mut local: Vec<(u32, u32, f64, f64)> = Vec::new();
                part.for_each_batch(Some(&["mz"]), 1024, |batch| {
                    let n_rows = batch.num_rows();
                    let batch_end = batch_start + n_rows;
                    if cursor < slice.len() && (slice[cursor].0 as usize) < batch_end {
                        let mza = crate::spectra::list_col(batch, "mz")?;
                        while cursor < slice.len() && (slice[cursor].0 as usize) < batch_end {
                            let sr = slice[cursor].0;
                            let local_row = sr as usize - batch_start;
                            let mz_slice = mza.row_slice(local_row, "mz")?;
                            while cursor < slice.len() && slice[cursor].0 == sr {
                                let cal_idx = slice[cursor].1;
                                for (frag_idx, &f) in frags[cal_idx as usize].iter().enumerate() {
                                    let fmz = f as f64;
                                    if let Some(j) =
                                        crate::spectra::nearest_mz(mz_slice, fmz, collect_ppm)
                                    {
                                        local.push((
                                            cal_idx,
                                            frag_idx as u32,
                                            mumdia_core::constants::ppm_diff(
                                                mz_slice[j] as f64,
                                                fmz,
                                            ),
                                            fmz,
                                        ));
                                    }
                                }
                                cursor += 1;
                            }
                        }
                    }
                    batch_start = batch_end;
                    Ok(())
                })?;
                Ok(local)
            })
            .collect();
        drop(ms2_tf);
        let mut all = Vec::new();
        for res in part_results {
            all.extend(res?);
        }
        all
    };
    drop(frags);
    drop(cal_entries);
    // Reproduce exact sequential `(cal_idx, frag_idx)` deviation order for deterministic LOESS.
    raw_devs.sort_unstable_by_key(|&(cal_idx, frag_idx, _, _)| (cal_idx, frag_idx));
    let mut devs = Vec::with_capacity(raw_devs.len());
    let mut dev_mz = Vec::with_capacity(raw_devs.len());
    for (_, _, d, m) in raw_devs {
        devs.push(d);
        dev_mz.push(m);
    }
    let cal = crate::masscal::MassCal::fit_from(&devs, &dev_mz, &p.cfg.search_seed);
    let n_dev = devs.len();
    drop((devs, dev_mz));

    let out = format!("{}/{RECAL_PSMS}", p.dir);
    let out_rows = rows.len();
    let out_cols = vec![
        Col::U32(
            "candidate_id".into(),
            rows.iter().map(|r| t.cid[r.0]).collect(),
        ),
        Col::Str(
            "peptidoform".into(),
            rows.iter()
                .map(|r| std::mem::take(&mut t.pform[r.0]))
                .collect(),
        ),
        Col::I32(
            "charge".into(),
            rows.iter().map(|r| t.charge[r.0]).collect(),
        ),
        Col::F64("precursor_mz".into(), rows.iter().map(|r| r.1.mz).collect()),
        Col::U32(
            "base_peptide_id".into(),
            rows.iter().map(|r| t.base[r.0]).collect(),
        ),
        Col::Str(
            "protein".into(),
            rows.iter()
                .map(|r| std::mem::take(&mut t.protein[r.0]))
                .collect(),
        ),
        Col::Str(
            "label".into(),
            rows.iter()
                .map(|r| std::mem::take(&mut t.label[r.0]))
                .collect(),
        ),
        Col::F64("score".into(), rows.iter().map(|r| t.score[r.0]).collect()),
        Col::F64("spectrum_q".into(), rows.iter().map(|r| t.q[r.0]).collect()),
        Col::F64(
            "observed_rt".into(),
            rows.iter().map(|r| t.apex[r.0]).collect(),
        ),
        Col::F32(
            "predicted_irt".into(),
            rows.iter().map(|r| r.1.irt).collect(),
        ),
        Col::I32(
            "matched_peaks".into(),
            rows.iter().map(|r| r.1.matched).collect(),
        ),
        Col::U32("scan_index".into(), row_scan_index),
        Col::OptF64("observed_im".into(), rows.iter().map(|r| r.1.im).collect()),
    ];
    drop(is_target);
    drop(t);
    drop(rows);
    mumdia_io::table::write_table(&out, out_cols).with_context(|| format!("writing {out}"))?;
    // Fewer than `masscal::MIN_CALIBRANTS` deviations fit nothing: the seed's stays.
    let mass_cal = (cal.cal_passes > 0).then(|| crate::masscal::json_path(&out));
    if let Some(m) = &mass_cal {
        let mut j = cal.to_json();
        j["calibrants_from"] = json!("bootstrap_search");
        mumdia_io::json::write_json(m, &j)?;
    }
    let summary = RecalSummary {
        rows: out_rows,
        im_anchors,
        n_dev,
        mass_cal: mass_cal.is_some(),
    };
    mumdia_io::json::write_json(
        &format!("{}/{RECAL_JSON}", p.dir),
        &json!({
            "schema": artifact::SEED_PSMS_V2.0,
            "seed": p.seed,
            "seed_content_hash": hash,
            "psms": out,
            "rows": summary.rows,
            "q_train": q_train,
            "q_max": q_max,
            "im_anchors": im_anchors,
            "mass_cal": mass_cal,
            "n_dev": summary.n_dev,
            "frag_ppm_offset": cal.frag_ppm_offset,
            "frag_tol_ppm": cal.frag_tol_ppm,
            "collect_ppm": collect_ppm,
        }),
    )?;
    written().insert(written_key(p.dir));
    info!(
        rows = summary.rows,
        im_anchors,
        n_dev = summary.n_dev,
        frag_ppm_offset = cal.frag_ppm_offset,
        frag_tol_ppm = cal.frag_tol_ppm,
        cal_passes = cal.cal_passes,
        "rt-bootstrap: wrote the bootstrap search's ion-mobility anchors and mass calibration \
         for the final pass"
    );
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::types::Peak;
    use mumdia_io::table::write_table;

    fn tmp(name: &str) -> String {
        let d = std::env::temp_dir().join(format!("mumdia_recal_{}_{}", std::process::id(), name));
        std::fs::create_dir_all(&d).unwrap();
        d.to_string_lossy().replace('\\', "/")
    }

    #[test]
    fn the_apex_scan_is_the_nearest_covering_scan_of_the_right_mobility_slot() {
        // Rows: two slots of one m/z range told apart by 1/K0, and a slot of another range.
        let idx = ScanIndex::new(
            vec![10, 11, 12, 13, 14, 15],
            vec![100.0, 102.0, 100.0, 102.0, 101.0, 102.0],
            &[400.0, 400.0, 400.0, 400.0, 425.0, 400.0],
            &[425.0, 425.0, 425.0, 425.0, 450.0, 425.0],
            &[Some(0.6), Some(0.6), Some(0.9), Some(0.9), None, Some(0.6)],
            &[Some(0.9), Some(0.9), Some(1.2), Some(1.2), None, Some(0.9)],
        );
        // The low-mobility slot, nearest 101.8: row 1 (102.0, scan 11) ties row 5 (102.0,
        // scan 15); the lower scan_index wins.
        assert_eq!(idx.apex(410.0, Some(0.8), 101.8), Some(1));
        // The high-mobility slot.
        assert_eq!(idx.apex(410.0, Some(1.0), 100.4), Some(2));
        // No apex 1/K0: no slot with 1/K0 bounds is taken, since the nearest scan could be
        // another slot's; a window without bounds still is.
        assert_eq!(idx.apex(410.0, None, 99.0), None);
        assert_eq!(idx.apex(430.0, None, 101.0), Some(4));
        // A window without 1/K0 bounds takes any 1/K0.
        assert_eq!(idx.apex(430.0, Some(5.0), 0.0), Some(4));
        // Nothing covers the m/z.
        assert_eq!(idx.apex(460.0, None, 100.0), None);
    }

    #[test]
    fn the_rows_are_the_best_scoring_row_per_candidate_up_to_q_max() {
        let cid = [5, 3, 5, 7, 9];
        let score = [1.0, 2.0, 3.0, f64::NAN, 4.0];
        let q = [0.01, 0.05, 0.02, 0.0, 0.2];
        let apex = [1.0, 2.0, 3.0, 4.0, 5.0];
        let best = select(&cid, &score, &q, &apex, 0.1);
        assert_eq!(best.into_iter().collect::<Vec<_>>(), vec![(3, 1), (5, 2)]);
        // Two rows of one candidate at one score: the lower q, then the earlier apex,
        // whichever the table holds first.
        let pick = |q: [f64; 2], apex: [f64; 2]| select(&[5, 5], &[3.0, 3.0], &q, &apex, 0.1)[&5];
        assert_eq!(pick([0.02, 0.01], [1.0, 1.0]), 1);
        assert_eq!(pick([0.01, 0.02], [1.0, 1.0]), 0);
        assert_eq!(pick([0.01, 0.01], [9.0, 4.0]), 1);
        assert_eq!(pick([0.01, 0.01], [4.0, 9.0]), 0);
    }

    /// A scan without a retention time is never the apex, wherever it sits among the scans
    /// of its window.
    #[test]
    fn a_scan_without_a_retention_time_is_not_the_apex() {
        let idx = ScanIndex::new(
            vec![10, 11, 12],
            vec![f64::NAN, 100.0, 104.0],
            &[400.0; 3],
            &[425.0; 3],
            &[None; 3],
            &[None; 3],
        );
        assert_eq!(idx.apex(410.0, None, 103.0), Some(2));
        // Past the last timed scan, where the untimed one sorts next to it.
        assert_eq!(idx.apex(410.0, None, 500.0), Some(2));
        let none = ScanIndex::new(
            vec![10],
            vec![f64::NAN],
            &[400.0],
            &[425.0],
            &[None],
            &[None],
        );
        assert_eq!(none.apex(410.0, None, 100.0), None);
    }

    /// The collection window follows the largest offset of an m/z-dependent calibration, not
    /// its scalar level alone, and is never under the seed's 50 ppm floor.
    #[test]
    fn the_collection_window_reaches_the_extreme_of_the_offset_curve() {
        let offset = |scalar_ppm: f64, grid_ppm: &[f64]| crate::masscal::MassOffset {
            scalar_ppm,
            grid_mz: (0..grid_ppm.len())
                .map(|k| 200.0 + 100.0 * k as f64)
                .collect(),
            grid_ppm: grid_ppm.to_vec(),
        };
        assert_eq!(collection_ppm(20.0, &offset(5.0, &[])), 50.0);
        assert_eq!(collection_ppm(40.0, &offset(-15.0, &[])), 55.0);
        assert_eq!(collection_ppm(40.0, &offset(2.0, &[1.0, -30.0, 4.0])), 70.0);
        assert_eq!(collection_ppm(40.0, &offset(-15.0, &[1.0, 2.0])), 55.0);
    }

    /// The anchors the threshold counts are base peptides: two precursors of one peptide are
    /// one anchor, as they are to the rt-im-train that reads the table.
    #[test]
    fn the_anchor_threshold_counts_base_peptides() {
        let x = fixture_with_bases("onepeptide", [40, 10, 30, 10]);
        let err = write_fixture(&x, &cfg(2)).unwrap_err();
        assert!(
            format!("{err:#}").contains("1 target base peptides (2 precursors)"),
            "{err:#}"
        );
        assert!(!bootstrapped_here(&x.dir));
    }

    #[test]
    fn the_deviations_follow_the_nearest_peak_rule_of_the_seed() {
        let peaks = [
            Peak {
                mz: 200.0,
                intensity: 1.0,
            },
            Peak {
                mz: 300.003,
                intensity: 1.0,
            },
            Peak {
                mz: 300.006,
                intensity: 1.0,
            },
        ];
        let (mut d, mut m) = (Vec::new(), Vec::new());
        // 300.0: the nearer peak (10 ppm), not the farther one; 500.0: nothing within 50.
        deviations(&[300.0, 500.0], &peaks, 50.0, &mut d, &mut m);
        assert_eq!(m, vec![300.0]);
        let want = mumdia_core::constants::ppm_diff(300.003f32 as f64, 300.0);
        assert_eq!(d, vec![want]);
    }

    /// The inputs of [`write()`]: two confident targets 5 ppm off in their apex scans, a
    /// decoy at sizing q and a target above every cut; the seed's report and mass
    /// calibration beside an absent seed table.
    struct Fixture {
        dir: String,
        scored: String,
        ext: String,
        ms2: String,
        lib_f: String,
        seed: String,
    }

    fn fixture(tag: &str) -> Fixture {
        fixture_with_bases(tag, [40, 20, 30, 10])
    }

    /// [`fixture`] with the scored rows' base peptides (candidates 4, 2, 3, 1).
    fn fixture_with_bases(tag: &str, bases: [u32; 4]) -> Fixture {
        let dir = tmp(tag);
        let f = |n: &str| format!("{dir}/{n}");
        let frags = |base: f32| -> Vec<f32> { (0..12).map(|k| base + 50.0 * k as f32).collect() };
        // cid 1 at m/z 410 (window 400-425, apex 100.9 -> the 101.0 scan), cid 2 at 430
        // (window 425-450), cid 3 a decoy at q 0.05, cid 4 a target at q 0.5 (above q_max).
        let (f1, f2) = (frags(201.0), frags(226.0));
        let shifted = |v: &[f32]| -> Vec<f32> {
            v.iter()
                .map(|&x| (x as f64 * (1.0 + 5e-6)) as f32)
                .collect()
        };
        write_table(
            &f("ms2.parquet"),
            vec![
                Col::U32("scan_index".into(), vec![7, 8, 9]),
                Col::F64("rt_seconds".into(), vec![100.0, 101.0, 100.5]),
                Col::F64("window_lower".into(), vec![400.0, 400.0, 425.0]),
                Col::F64("window_upper".into(), vec![425.0, 425.0, 450.0]),
                Col::F64("window_target".into(), vec![412.5, 412.5, 437.5]),
                Col::ListF32("mz".into(), vec![vec![999.0], shifted(&f1), shifted(&f2)]),
                Col::ListF32(
                    "intensity".into(),
                    vec![vec![1.0], vec![1.0; 12], vec![1.0; 12]],
                ),
            ],
        )
        .unwrap();
        let mut lib_cid = Vec::new();
        let mut lib_mz = Vec::new();
        for (c, v) in [(1u32, &f1), (2, &f2), (3, &f1), (4, &f2)] {
            lib_cid.extend(std::iter::repeat_n(c, v.len()));
            lib_mz.extend(v.iter().copied());
        }
        write_table(
            &f("lib_f.parquet"),
            vec![
                Col::U32("candidate_id".into(), lib_cid),
                Col::F32("mz".into(), lib_mz),
            ],
        )
        .unwrap();
        let strs = |v: &[&str]| -> Vec<String> { v.iter().map(|s| s.to_string()).collect() };
        write_table(
            &f("scored.parquet"),
            vec![
                Col::U32("candidate_id".into(), vec![4, 2, 3, 1]),
                Col::Str("peptidoform".into(), strs(&["D", "B", "C", "A"])),
                Col::I32("charge".into(), vec![2, 2, 2, 2]),
                Col::Str(
                    "label".into(),
                    strs(&["target", "target", "decoy", "target"]),
                ),
                Col::Str("protein".into(), strs(&["P"; 4])),
                Col::U32("base_peptide_id".into(), bases.to_vec()),
                Col::F64("score".into(), vec![1.0, 5.0, 2.0, 6.0]),
                Col::F64("q_value".into(), vec![0.5, 0.001, 0.05, 0.001]),
                Col::F64("apex_rt".into(), vec![100.0, 100.4, 100.0, 100.9]),
                Col::I32("selected_peak_rank".into(), vec![0, 0, 0, 0]),
            ],
        )
        .unwrap();
        write_table(
            &f("psms_extracted.parquet"),
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3, 4, 1]),
                Col::I32("peak_rank".into(), vec![0, 0, 0, 0, 1]),
                Col::F64(
                    "precursor_mz".into(),
                    vec![410.0, 430.0, 412.0, 430.0, 410.0],
                ),
                Col::OptF64(
                    "apex_im".into(),
                    vec![Some(0.9), Some(1.0), Some(0.95), None, Some(2.0)],
                ),
                Col::F32("predicted_irt".into(), vec![1.0, 2.0, 3.0, 4.0, 1.0]),
                Col::I32("n_matched_fragments".into(), vec![12, 12, 4, 3, 1]),
            ],
        )
        .unwrap();
        let seed = f("seed_psms.parquet");
        mumdia_io::json::write_json(
            &format!("{seed}.report.json"),
            &json!({"content_hash": "abc"}),
        )
        .unwrap();
        mumdia_io::json::write_json(
            &crate::masscal::json_path(&seed),
            &json!({"frag_ppm_offset": 0.0, "frag_tol_ppm": 20.0}),
        )
        .unwrap();
        Fixture {
            scored: f("scored.parquet"),
            ext: f("psms_extracted.parquet"),
            ms2: f("ms2.parquet"),
            lib_f: f("lib_f.parquet"),
            seed,
            dir,
        }
    }

    fn cfg(min_seed: usize) -> Config {
        let mut c = Config::default();
        c.rt_im_train.min_seed_for_calibration = min_seed;
        // Opt-in since 0.16.0; these tests exercise the key on.
        c.rt_im_train.bootstrap_im_mass_anchors = true;
        c
    }

    fn write_fixture(x: &Fixture, c: &Config) -> Result<RecalSummary> {
        let bdir = super::super::dir(&x.dir);
        std::fs::create_dir_all(&bdir).unwrap();
        write(&RecalParams {
            cfg: c,
            scored: &x.scored,
            psms_extracted: &x.ext,
            ms2: &x.ms2,
            lib_f: &x.lib_f,
            seed: &x.seed,
            dir: &bdir,
        })
    }

    #[test]
    fn the_bootstrap_rows_become_a_seed_table_and_a_mass_calibration() {
        let x = fixture("write");
        let c = cfg(2);
        let s = write_fixture(&x, &c).unwrap();
        assert_eq!(
            s,
            RecalSummary {
                rows: 3,
                im_anchors: 2,
                n_dev: 24,
                mass_cal: true
            }
        );
        let r = recalibration(&c, &x.dir, &x.seed, true, true).expect("a recalibration");
        let t = TableFile::open(&r.psms).unwrap();
        // The seed's column set, in its order (`seed_psms` v2).
        assert_eq!(
            t.column_names(),
            [
                "candidate_id",
                "peptidoform",
                "charge",
                "precursor_mz",
                "base_peptide_id",
                "protein",
                "label",
                "score",
                "spectrum_q",
                "observed_rt",
                "predicted_irt",
                "matched_peaks",
                "scan_index",
                "observed_im"
            ]
        );
        // Candidate order; the target above q_max is not a row; the extracted row of the
        // selected peak rank (0) gives the 1/K0, not rank 1's.
        assert_eq!(t.u32("candidate_id").unwrap(), vec![1, 2, 3]);
        assert_eq!(t.u32("scan_index").unwrap(), vec![8, 9, 7]);
        assert_eq!(
            t.opt_f64("observed_im").unwrap(),
            vec![Some(0.9), Some(1.0), Some(0.95)]
        );
        assert_eq!(t.f64("spectrum_q").unwrap(), vec![0.001, 0.001, 0.05]);
        assert_eq!(t.f64("observed_rt").unwrap(), vec![100.9, 100.4, 100.0]);
        // The 24 deviations of the two targets are +5 ppm: the fitted offset.
        let m: serde_json::Value =
            mumdia_io::json::read_json(r.mass_cal.as_deref().unwrap()).unwrap();
        let off = m["frag_ppm_offset"].as_f64().unwrap();
        assert!((off - 5.0).abs() < 0.5, "{off}");
        assert_eq!(m["n_dev"], 24);
        // No bootstrap cal.json: no floor.
        assert_eq!(r.w_im_floor, None);
        // A calibrated bootstrap window is the floor; the library fallback is not.
        let cal = format!("{}/cal.json", super::super::dir(&x.dir));
        mumdia_io::json::write_json(
            &cal,
            &json!({"im_method": "library_uncalibrated", "w_im": 0.07}),
        )
        .unwrap();
        assert_eq!(
            recalibration(&c, &x.dir, &x.seed, true, true)
                .unwrap()
                .w_im_floor,
            None
        );
        mumdia_io::json::write_json(
            &cal,
            &json!({"im_method": "per_charge_linear_ccs", "w_im": 0.02}),
        )
        .unwrap();
        assert_eq!(
            recalibration(&c, &x.dir, &x.seed, true, true)
                .unwrap()
                .w_im_floor,
            Some((0.02, cal))
        );
    }

    #[test]
    fn anything_short_or_foreign_keeps_the_calibrations_of_the_seed() {
        let x = fixture("fallback");
        // Three anchors needed, two found: nothing is written, nothing is taken.
        let err = write_fixture(&x, &cfg(3)).unwrap_err();
        assert!(
            format!("{err:#}").contains("2 target base peptides"),
            "{err:#}"
        );
        assert_eq!(recalibration(&cfg(3), &x.dir, &x.seed, true, true), None);
        // Written, then: not without 1/K0, not with the key off, not for another seed.
        let c = cfg(2);
        write_fixture(&x, &c).unwrap();
        assert!(recalibration(&c, &x.dir, &x.seed, true, true).is_some());
        assert_eq!(recalibration(&c, &x.dir, &x.seed, false, true), None);
        let mut off = c.clone();
        off.rt_im_train.bootstrap_im_mass_anchors = false;
        assert_eq!(recalibration(&off, &x.dir, &x.seed, true, true), None);
        mumdia_io::json::write_json(
            &format!("{}.report.json", x.seed),
            &json!({"content_hash": "another"}),
        )
        .unwrap();
        assert_eq!(recalibration(&c, &x.dir, &x.seed, true, true), None);
        // A pass that starts removes an earlier pass's record.
        let bdir = super::super::dir(&x.dir);
        remove_stale(&bdir);
        assert!(!std::path::Path::new(&format!("{bdir}/{RECAL_JSON}")).exists());
    }

    /// Review fix: a recalibration is taken only from this invocation's bootstrap pass, and
    /// a damaged table or mass calibration costs the recalibration, never the run.
    #[test]
    fn only_this_invocations_readable_recalibration_is_taken() {
        let x = fixture("invocation");
        let c = cfg(2);
        write_fixture(&x, &c).unwrap();
        assert!(bootstrapped_here(&x.dir));
        // The same directory spelled with a trailing or a doubled separator is the same pass.
        assert!(bootstrapped_here(&format!("{}/", x.dir)));
        assert!(bootstrapped_here(&x.dir.replace('/', "//")));
        assert_eq!(written_key("a//b\\c/"), "a/b/c");
        assert_eq!(written_key("/a/b/"), "/a/b");
        let here =
            |x: &Fixture| recalibration(&c, &x.dir, &x.seed, true, bootstrapped_here(&x.dir));
        assert!(here(&x).is_some());
        // The same files, as an earlier invocation would have left them: not taken.
        let bdir = super::super::dir(&x.dir);
        written().remove(&written_key(&bdir));
        assert!(!bootstrapped_here(&x.dir));
        assert_eq!(here(&x), None);
        // A pass that does not bootstrap clears them.
        write_fixture(&x, &c).unwrap();
        remove_stale(&bdir);
        assert!(!bootstrapped_here(&x.dir));
        assert!(!std::path::Path::new(&format!("{bdir}/{RECAL_PSMS}")).exists());

        // A damaged mass calibration, then a damaged table: none, with a warning.
        write_fixture(&x, &c).unwrap();
        let psms = format!("{bdir}/{RECAL_PSMS}");
        std::fs::write(crate::masscal::json_path(&psms), b"{ not json").unwrap();
        assert_eq!(here(&x), None);
        write_fixture(&x, &c).unwrap();
        assert!(here(&x).is_some());
        std::fs::write(&psms, b"not a parquet file").unwrap();
        assert_eq!(here(&x), None);
    }

    /// Review fix: on 1/K0 spectra a PSM without an apex 1/K0 has no apex scan, so it is
    /// neither a row nor a calibrant.
    #[test]
    fn a_psm_without_apex_1k0_is_no_calibrant() {
        let x = fixture("noim");
        // Give the 1/K0 window bounds to every scan, then drop cid 2's apex 1/K0.
        let t = TableFile::open(&x.ms2).unwrap();
        let n = t.nrows;
        let mut cols = vec![
            Col::U32("scan_index".into(), t.u32("scan_index").unwrap()),
            Col::F64("rt_seconds".into(), t.f64("rt_seconds").unwrap()),
            Col::F64("window_lower".into(), t.f64("window_lower").unwrap()),
            Col::F64("window_upper".into(), t.f64("window_upper").unwrap()),
            Col::F64("window_target".into(), t.f64("window_target").unwrap()),
            Col::ListF32("mz".into(), t.list_f32("mz").unwrap()),
            Col::ListF32("intensity".into(), t.list_f32("intensity").unwrap()),
        ];
        cols.push(Col::OptF32("window_im_lower".into(), vec![Some(0.6); n]));
        cols.push(Col::OptF32("window_im_upper".into(), vec![Some(1.3); n]));
        drop(t);
        write_table(&x.ms2, cols).unwrap();
        let e = TableFile::open(&x.ext).unwrap();
        let mut im = e.opt_f64("apex_im").unwrap();
        im[1] = None;
        let cols = vec![
            Col::U32("candidate_id".into(), e.u32("candidate_id").unwrap()),
            Col::I32("peak_rank".into(), e.i32("peak_rank").unwrap()),
            Col::F64("precursor_mz".into(), e.f64("precursor_mz").unwrap()),
            Col::OptF64("apex_im".into(), im),
            Col::F32("predicted_irt".into(), e.f32("predicted_irt").unwrap()),
            Col::I32(
                "n_matched_fragments".into(),
                e.i32("n_matched_fragments").unwrap(),
            ),
        ];
        drop(e);
        write_table(&x.ext, cols).unwrap();
        // cid 2 has no apex scan, so it is neither an IM anchor nor a calibrant: one anchor
        // is left, short of the two needed.
        let err = write_fixture(&x, &cfg(2)).unwrap_err();
        assert!(
            format!("{err:#}").contains("has 1 target base peptides"),
            "{err:#}"
        );
    }

    #[test]
    fn too_few_calibrant_deviations_keep_the_mass_calibration_of_the_seed() {
        let x = fixture("fewdev");
        // Fragments of the confident targets that match nothing: no deviation.
        write_table(
            &x.lib_f,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::F32("mz".into(), vec![5000.0, 5000.0]),
            ],
        )
        .unwrap();
        let c = cfg(2);
        let s = write_fixture(&x, &c).unwrap();
        assert_eq!((s.n_dev, s.mass_cal), (0, false));
        let r = recalibration(&c, &x.dir, &x.seed, true, true).unwrap();
        assert_eq!(r.mass_cal, None);
    }

    #[test]
    fn recal_streaming_fragments_and_parallel_mz_matches_sequential_reference() {
        let write_rgs = |path: &str, rg_rows: usize, cols: Vec<Col>| {
            let nrows = cols.first().map_or(0, Col::len);
            let mut w = mumdia_io::table::TableWriter::new(path).with_row_group_rows(rg_rows);
            let slice_col = |c: &Col, s: usize, e: usize| -> Col {
                match c {
                    Col::U32(n, v) => Col::U32(n.clone(), v[s..e].to_vec()),
                    Col::F32(n, v) => Col::F32(n.clone(), v[s..e].to_vec()),
                    Col::F64(n, v) => Col::F64(n.clone(), v[s..e].to_vec()),
                    Col::ListF32(n, v) => Col::ListF32(n.clone(), v[s..e].to_vec()),
                    Col::LargeListF32(n, v) => Col::LargeListF32(n.clone(), v[s..e].to_vec()),
                    _ => panic!("unexpected col variant"),
                }
            };
            let mut s = 0usize;
            while s < nrows {
                let e = (s + rg_rows).min(nrows);
                w.write_cols(cols.iter().map(|c| slice_col(c, s, e)).collect())
                    .unwrap();
                s = e;
            }
            w.close().unwrap();
        };

        let d = tmp("stream_par");
        let f = |n: &str| format!("{d}/{n}");
        let n_targets = 20usize;
        // Non-contiguous candidate IDs with unwanted gaps and a sparse u32::MAX entry.
        let mut cids: Vec<u32> = (0..n_targets as u32).map(|k| 10 + k * 7).collect();
        cids[n_targets - 1] = u32::MAX - 5;

        // Multiple targets share the same apex scan (scan_row = 1, 3, 5, 7).
        let n_scans = 10usize;
        let mut ms2_mzs: Vec<Vec<f32>> = vec![vec![999.0]; n_scans];
        let mut ms2_ints: Vec<Vec<f32>> = vec![vec![1.0]; n_scans];
        let mut lib_cid_f32 = Vec::new();
        let mut lib_mz_f32 = Vec::new();
        let mut lib_cid_f64 = Vec::new();
        let mut lib_mz_f64 = Vec::new();
        let mut scan_frags: Vec<Vec<f32>> = vec![Vec::new(); n_scans];
        let mut frag_map: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        for (k, &c) in cids.iter().enumerate() {
            // Insert unwanted decoy/gap candidate rows before/after real targets.
            if k % 3 == 0 {
                let gap_c = c.saturating_sub(2);
                for g in 0..4 {
                    lib_cid_f32.push(gap_c);
                    lib_mz_f32.push(150.0 + g as f32);
                    lib_cid_f64.push(gap_c);
                    lib_mz_f64.push(150.0 + g as f64);
                }
            }
            let sr = 1 + (k % 4) * 2;
            let mut frags = Vec::with_capacity(6);
            for j in 0..6 {
                let m = 200.0 + k as f32 * 13.0 + j as f32 * 17.5;
                frags.push(m);
                lib_cid_f32.push(c);
                lib_mz_f32.push(m);
                lib_cid_f64.push(c);
                lib_mz_f64.push(m as f64);
                let ppm_off = ((k as f64 * 1.7 + j as f64 * 0.9) % 9.0) - 2.0;
                scan_frags[sr].push((m as f64 * (1.0 + ppm_off * 1e-6)) as f32);
            }
            frag_map.insert(c, frags);
        }
        for sr in 0..n_scans {
            if !scan_frags[sr].is_empty() {
                scan_frags[sr].sort_by(f32::total_cmp);
                ms2_ints[sr] = vec![10.0; scan_frags[sr].len()];
                ms2_mzs[sr] = std::mem::take(&mut scan_frags[sr]);
            }
        }
        let lib_f32 = f("lib_f32.parquet");
        let lib_f64 = f("lib_f64.parquet");
        write_rgs(
            &lib_f32,
            19,
            vec![
                Col::U32("candidate_id".into(), lib_cid_f32),
                Col::F32("mz".into(), lib_mz_f32),
            ],
        );
        write_rgs(
            &lib_f64,
            19,
            vec![
                Col::U32("candidate_id".into(), lib_cid_f64),
                Col::F64("mz".into(), lib_mz_f64),
            ],
        );

        let got_f32 = fragments(&lib_f32, &cids).unwrap();
        let got_f64 = fragments(&lib_f64, &cids).unwrap();
        assert_eq!(got_f32, got_f64);
        let got_dense = fragments(&lib_f32, &cids[..n_targets - 1]).unwrap();
        assert_eq!(got_dense, got_f32[..n_targets - 1]);
        for (slot, &c) in cids.iter().enumerate() {
            assert_eq!(got_f32[slot], frag_map[&c]);
        }

        // Write both ListF32 and LargeListF32 multi-RG MS2 fixtures.
        let ms2_list = f("ms2_list.parquet");
        let ms2_large = f("ms2_large.parquet");
        write_rgs(
            &ms2_list,
            3,
            vec![
                Col::U32("scan_index".into(), (0..n_scans as u32).collect()),
                Col::F64(
                    "rt_seconds".into(),
                    (0..n_scans).map(|i| 100.0 + i as f64).collect(),
                ),
                Col::F64("window_lower".into(), vec![400.0; n_scans]),
                Col::F64("window_upper".into(), vec![500.0; n_scans]),
                Col::F64("window_target".into(), vec![450.0; n_scans]),
                Col::ListF32("mz".into(), ms2_mzs.clone()),
                Col::ListF32("intensity".into(), ms2_ints.clone()),
            ],
        );
        write_rgs(
            &ms2_large,
            3,
            vec![
                Col::U32("scan_index".into(), (0..n_scans as u32).collect()),
                Col::F64(
                    "rt_seconds".into(),
                    (0..n_scans).map(|i| 100.0 + i as f64).collect(),
                ),
                Col::F64("window_lower".into(), vec![400.0; n_scans]),
                Col::F64("window_upper".into(), vec![500.0; n_scans]),
                Col::F64("window_target".into(), vec![450.0; n_scans]),
                Col::LargeListF32("mz".into(), ms2_mzs),
                Col::LargeListF32("intensity".into(), ms2_ints),
            ],
        );

        let scored = f("scored.parquet");
        let ext = f("ext.parquet");
        let seed = f("seed_psms.parquet");
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), cids.clone()),
                Col::Str(
                    "peptidoform".into(),
                    (0..n_targets).map(|k| format!("PEPT{k}K")).collect(),
                ),
                Col::I32("charge".into(), vec![2; n_targets]),
                Col::Str("label".into(), vec!["target".to_string(); n_targets]),
                Col::Str("protein".into(), vec!["P1".to_string(); n_targets]),
                Col::U32("base_peptide_id".into(), (0..n_targets as u32).collect()),
                Col::F64(
                    "score".into(),
                    (0..n_targets).map(|k| 10.0 + k as f64).collect(),
                ),
                Col::F64("q_value".into(), vec![0.001; n_targets]),
                Col::F64(
                    "apex_rt".into(),
                    (0..n_targets)
                        .map(|k| 100.0 + (1 + (k % 4) * 2) as f64)
                        .collect(),
                ),
                Col::I32("selected_peak_rank".into(), vec![0; n_targets]),
            ],
        )
        .unwrap();
        write_table(
            &ext,
            vec![
                Col::U32("candidate_id".into(), cids.clone()),
                Col::I32("peak_rank".into(), vec![0; n_targets]),
                Col::F64("precursor_mz".into(), vec![450.0; n_targets]),
                Col::OptF64("apex_im".into(), vec![Some(0.9); n_targets]),
                Col::F32(
                    "predicted_irt".into(),
                    (0..n_targets).map(|k| k as f32).collect(),
                ),
                Col::I32("n_matched_fragments".into(), vec![6; n_targets]),
            ],
        )
        .unwrap();
        mumdia_io::json::write_json(
            &format!("{seed}.report.json"),
            &json!({"content_hash": "abc"}),
        )
        .unwrap();
        mumdia_io::json::write_json(
            &crate::masscal::json_path(&seed),
            &json!({"frag_ppm_offset": 0.0, "frag_tol_ppm": 20.0}),
        )
        .unwrap();

        let c = cfg(2);
        let run_case = |tag: &str, lib: &str, ms2: &str, threads: usize| {
            let out_dir = f(tag);
            std::fs::create_dir_all(&out_dir).unwrap();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let summary = pool
                .install(|| {
                    write(&RecalParams {
                        cfg: &c,
                        scored: &scored,
                        psms_extracted: &ext,
                        ms2,
                        lib_f: lib,
                        seed: &seed,
                        dir: &out_dir,
                    })
                })
                .unwrap();
            let psms_bytes = std::fs::read(format!("{out_dir}/{RECAL_PSMS}")).unwrap();
            let mc_bytes = std::fs::read(crate::masscal::json_path(&format!(
                "{out_dir}/{RECAL_PSMS}"
            )))
            .ok();
            let recal_bytes = std::fs::read(format!("{out_dir}/{RECAL_JSON}")).unwrap();
            (summary, psms_bytes, mc_bytes, recal_bytes)
        };

        let r_ref = run_case("t1_f32_list", &lib_f32, &ms2_list, 1);
        assert_eq!(r_ref.0.n_dev, n_targets * 6);
        assert!(r_ref.0.mass_cal);
        for (tag, lib, ms2, nt) in [
            ("t4_f32_list", &lib_f32, &ms2_list, 4),
            ("t4_f64_large", &lib_f64, &ms2_large, 4),
            ("t1_f64_large", &lib_f64, &ms2_large, 1),
        ] {
            let r = run_case(tag, lib, ms2, nt);
            assert_eq!(r.0, r_ref.0, "{tag} summary");
            assert_eq!(r.1, r_ref.1, "{tag} recal_psms bytes");
            assert_eq!(r.2, r_ref.2, "{tag} masscal.json bytes");
            let mut j_ref: serde_json::Value = serde_json::from_slice(&r_ref.3).unwrap();
            let mut j_got: serde_json::Value = serde_json::from_slice(&r.3).unwrap();
            j_ref.as_object_mut().unwrap().remove("psms");
            j_ref.as_object_mut().unwrap().remove("mass_cal");
            j_got.as_object_mut().unwrap().remove("psms");
            j_got.as_object_mut().unwrap().remove("mass_cal");
            assert_eq!(j_got, j_ref, "{tag} recal.json");
        }
        std::fs::remove_dir_all(&d).ok();
    }
}
