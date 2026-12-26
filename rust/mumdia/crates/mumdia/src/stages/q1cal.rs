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
use arrow::array::{Array, Float32Array, Float64Array, UInt32Array};
use mumdia_core::config::interp_held;
use mumdia_core::constants::ISOTOPE_SPACING;
use mumdia_core::types::{Ms2Scan, Peak};
use mumdia_io::table::{ScanOptions, StrBatch, TableFile};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

use crate::calibrate::{percentile, Loess, MAD_TO_SIGMA};
use crate::spectra::{Ms2Run, Ms2View, ScanPeaks};
use crate::stages::extract::{Q1_MIN_OVERLAP, Q1_MIN_WINDOWS};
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
/// Most concurrent Parquet part decoders per process (matches `spectra::DECODE_PARTS_MAX`).
const DECODE_PARTS_MAX: usize = 8;
/// Total Arrow RecordBatch budget across concurrent MS2 decoders (64 MiB), capped at 8 MiB
/// per individual decoder.
const TOTAL_BATCH_BUDGET_BYTES: usize = 64 << 20;
const MAX_PART_BATCH_BYTES: usize = 8 << 20;
const MIN_SCAN_BATCH_ROWS: usize = 16;
const MAX_SCAN_BATCH_ROWS: usize = 1024;
/// Total live `Vec<Peak>` budget for cycle-streamed deconvolution across concurrent parts
/// (divided across `sched::chains_in_flight()`).
const DECONV_PEAK_BUDGET_BYTES: usize = 256 << 20;
/// Streaming batch size for `read_all_fragments`.
const FRAG_BATCH_ROWS: usize = 65_536;
/// Request chunk size for parallel lent-MS2 matching.
const LENT_REQ_CHUNK: usize = 4096;

/// Most Parquet part decoders allowed for `threads` Rayon workers and `chains` in flight.
fn decode_parts_for(threads: usize, chains: usize) -> usize {
    let per_chain = (DECODE_PARTS_MAX / chains.max(1)).max(1);
    threads.min(per_chain).max(1)
}

fn decode_parts() -> usize {
    decode_parts_for(
        rayon::current_num_threads(),
        crate::sched::chains_in_flight(),
    )
}

/// Arrow RecordBatch row count keeping concurrent MS2 decoders within the batch budget.
fn dynamic_batch_rows(bytes_per_row: usize, n_parts: usize, chains: usize) -> usize {
    if bytes_per_row == 0 {
        return MAX_SCAN_BATCH_ROWS;
    }
    let per_part_budget = (TOTAL_BATCH_BUDGET_BYTES / (n_parts.max(1) * chains.max(1)))
        .clamp(1 << 20, MAX_PART_BATCH_BYTES);
    (per_part_budget / bytes_per_row).clamp(MIN_SCAN_BATCH_ROWS, MAX_SCAN_BATCH_ROWS)
}

/// Cap concurrent MS2 decoders during cycle-streamed deconvolution so live `Vec<Peak>`
/// buffers stay within `DECONV_PEAK_BUDGET_BYTES / chains`.
fn deconv_max_parts(
    base_parts: usize,
    chains: usize,
    max_wanted_in_cycle: usize,
    avg_peak_bytes_per_row: usize,
) -> usize {
    if max_wanted_in_cycle == 0 || avg_peak_bytes_per_row == 0 {
        return base_parts.max(1);
    }
    // Factor of 2 accounts for up to 1 active interior cycle + 2 boundary half-cycles per part.
    let per_part_peak_bytes = max_wanted_in_cycle
        .saturating_mul(avg_peak_bytes_per_row)
        .saturating_mul(2);
    if per_part_peak_bytes == 0 {
        return base_parts.max(1);
    }
    let budget = (DECONV_PEAK_BUDGET_BYTES / chains.max(1)).max(64 << 20);
    base_parts.min((budget / per_part_peak_bytes).max(1)).max(1)
}

#[derive(Clone, Copy, Debug, Default)]
struct Ms2RowBytes {
    /// Max per-row-group uncompressed `mz + intensity` + list-offset bytes per scan
    /// (for `dynamic_batch_rows` so the densest LC gradient window stays within budget).
    max_rg_bytes_per_row: usize,
    /// Run-average `Peak` payload + `Vec<Peak>` header bytes per scan
    /// (for `deconv_max_parts` cycle-streaming memory budgeting).
    avg_peak_bytes_per_row: usize,
}

/// Estimate decoded MS2 payload bytes per row from the Parquet footer alone (zero data pages
/// decoded).
fn ms2_peak_bytes_estimate(path: &str) -> Result<Ms2RowBytes> {
    use parquet::file::metadata::ParquetMetaDataReader;
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let meta = ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .with_context(|| format!("reading parquet footer {path}"))?;
    let descr = meta.file_metadata().schema_descr();
    let fields = descr.root_schema().get_fields();
    let mut mz_col = None;
    let mut in_col = None;
    for c in 0..descr.num_columns() {
        let name = fields[descr.get_column_root_idx(c)].name();
        if name == "mz" {
            mz_col = Some(c);
        } else if name == "intensity" {
            in_col = Some(c);
        }
    }
    let (Some(mz_col), Some(in_col)) = (mz_col, in_col) else {
        return Ok(Ms2RowBytes::default());
    };
    let non_null_values = |rg: &parquet::file::metadata::RowGroupMetaData, col: usize| -> u64 {
        let cc = rg.column(col);
        let total = cc.num_values().max(0) as u64;
        let nulls = cc
            .statistics()
            .and_then(|s| s.null_count_opt())
            .unwrap_or(0)
            .min(total);
        total.saturating_sub(nulls)
    };
    let mut max_rg_bytes_per_row = 0usize;
    let mut total_rows = 0u64;
    let mut total_peak_bytes = 0u64;
    let vec_hdr = std::mem::size_of::<Vec<Peak>>() as u64;
    for g in 0..meta.num_row_groups() {
        let rg = meta.row_group(g);
        let rows = rg.num_rows().max(0) as u64;
        if rows == 0 {
            continue;
        }
        let mz_vals = non_null_values(rg, mz_col);
        let in_vals = non_null_values(rg, in_col);
        let rg_arrow_bytes = mz_vals
            .saturating_mul(4)
            .saturating_add(in_vals.saturating_mul(4))
            .saturating_add(rows.saturating_mul(16));
        let rg_peak_bytes = mz_vals
            .min(in_vals)
            .saturating_mul(std::mem::size_of::<Peak>() as u64)
            .saturating_add(rows.saturating_mul(vec_hdr));
        let per_row = usize::try_from(rg_arrow_bytes / rows).unwrap_or(usize::MAX);
        max_rg_bytes_per_row = max_rg_bytes_per_row.max(per_row);
        total_rows = total_rows.saturating_add(rows);
        total_peak_bytes = total_peak_bytes.saturating_add(rg_peak_bytes);
    }
    if total_rows == 0 {
        return Ok(Ms2RowBytes::default());
    }
    let avg_peak_bytes_per_row =
        usize::try_from(total_peak_bytes / total_rows).unwrap_or(usize::MAX);
    Ok(Ms2RowBytes {
        max_rg_bytes_per_row,
        avg_peak_bytes_per_row,
    })
}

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
    drop(lo);
    drop(hi);
    let width = percentile(&widths, 0.5);
    drop(widths);
    if d.len() < Q1_MIN_WINDOWS || step_mz <= 0.0 || width < Q1_MIN_OVERLAP * step_mz {
        anyhow::bail!(
            "rt_im_train.q1_calibrate calibrates a scanning quadrupole (SCIEX ZT Scan DIA read \
             with convert.isolation_half_width): at least {Q1_MIN_WINDOWS} isolation windows \
             at least {Q1_MIN_OVERLAP} times as wide as the step between their targets. {ms2} \
             has {} distinct targets, a median step of {step_mz:.4} m/z and a median width of \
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

/// Lent in-memory MS2 scans indexed by Parquet file row via `row_to_scan`.
#[derive(Clone, Copy)]
struct LentMs2<'a> {
    scans: Ms2View<'a>,
    /// For each file row `r` of `Sweep`, the index in `scans` of the matching scan.
    row_to_scan: &'a [u32],
}

impl<'a> LentMs2<'a> {
    #[inline]
    fn peaks(&self, row: u32) -> ScanPeaks<'a> {
        self.scans.peaks(self.row_to_scan[row as usize] as usize)
    }
}

/// Map each Parquet file row of `sweep` to its matching scan index in `scans` strictly by
/// `scan_index`, validating count, duplicates, missing scans, `window.target_mz` bits, and
/// absence of 1/K0.
fn map_lent_rows(sweep: &Sweep, scans: Ms2View<'_>, ms2_path: &str) -> Result<Vec<u32>> {
    let n = sweep.scan_index.len();
    if scans.len() != n {
        anyhow::bail!(
            "q1-calibrate: lent MS2 scan count ({}) does not match {ms2_path} ({n})",
            scans.len()
        );
    }
    if scans.has_im() {
        anyhow::bail!(
            "rt_im_train.q1_calibrate calibrates a scanning quadrupole, and lent MS2 for \
             {ms2_path} carries 1/K0 (diaPASEF); unset it for these spectra"
        );
    }
    // Fast path: already in file order with identical scan_index and window target bits.
    let identity = (0..n).all(|row| {
        scans.scan_index(row) == sweep.scan_index[row]
            && scans.window(row).target_mz.to_bits() == sweep.target[row].to_bits()
    });
    if identity {
        return Ok((0..n as u32).collect());
    }
    // General path: `scans` is RT-sorted (or otherwise permuted relative to file order).
    let mut by_idx: Vec<(u32, u32)> = (0..n).map(|si| (scans.scan_index(si), si as u32)).collect();
    by_idx.sort_unstable_by_key(|&(scan_index, _)| scan_index);
    if let Some(w) = by_idx.windows(2).find(|w| w[0].0 == w[1].0) {
        anyhow::bail!(
            "q1-calibrate: lent MS2 for {ms2_path} contains duplicate scan_index {}",
            w[0].0
        );
    }
    let mut row_to_scan = Vec::with_capacity(n);
    for (row, &sidx) in sweep.scan_index.iter().enumerate() {
        let Ok(pos) = by_idx.binary_search_by_key(&sidx, |&(k, _)| k) else {
            anyhow::bail!(
                "q1-calibrate: scan_index {sidx} at row {row} of {ms2_path} is missing from lent MS2"
            );
        };
        let si = by_idx[pos].1;
        let target_mz = scans.window(si as usize).target_mz;
        if target_mz.to_bits() != sweep.target[row].to_bits() {
            anyhow::bail!(
                "q1-calibrate: scan_index {sidx} at row {row} of {ms2_path} has window_target \
                 {} in file vs {} in lent MS2",
                sweep.target[row],
                target_mz
            );
        }
        row_to_scan.push(si);
    }
    Ok(row_to_scan)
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

/// The columns of `seed_psms` the calibration reads, read once for the anchors and the
/// decoys.
struct Seed {
    label: Vec<String>,
    q: Vec<f64>,
    cid: Vec<u32>,
    pm: Vec<f64>,
    z: Vec<i32>,
    rt: Vec<f64>,
    scan: Vec<u32>,
    score: Vec<f64>,
}

fn read_seed(seed: &str) -> Result<Seed> {
    let t = TableFile::open(seed)?;
    Ok(Seed {
        label: t.str("label")?,
        q: t.f64("spectrum_q")?,
        cid: t.u32("candidate_id")?,
        pm: t.f64("precursor_mz")?,
        z: t.i32("charge")?,
        rt: t.f64("observed_rt")?,
        scan: t.u32("scan_index")?,
        score: t.f64("score")?,
    })
}

/// The seed PSMs `keep` accepts (by label and `spectrum_q`) whose seed scan is in the sweep,
/// with a finite precursor m/z and a charge: one per candidate (its best score), ordered by
/// candidate, with that score.
fn read_best(seed: &Seed, sweep: &Sweep, keep: impl Fn(&str, f64) -> bool) -> Vec<(f64, Anchor)> {
    let Seed {
        label,
        q,
        cid,
        pm,
        z,
        rt,
        scan,
        score,
    } = seed;
    let sorted = sweep.scan_index.windows(2).all(|w| w[0] < w[1]);
    let row_of = |s: u32| -> Option<usize> {
        if sorted {
            sweep.scan_index.binary_search(&s).ok()
        } else {
            sweep.scan_index.iter().position(|&x| x == s)
        }
    };
    let mut best: BTreeMap<u32, (f64, Anchor)> = BTreeMap::new();
    for i in 0..cid.len() {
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
    best.into_values().collect()
}

/// The confident target seed PSMs whose seed scan is in the sweep, one per candidate, the
/// best `MAX_ANCHORS` by score, ordered by candidate.
fn read_anchors(seed: &Seed, sweep: &Sweep, q_max: f64) -> Vec<Anchor> {
    // A NaN q fails `q < q_max`.
    let mut v = read_best(seed, sweep, |label, q| label == "target" && q < q_max);
    if v.len() > MAX_ANCHORS {
        v.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.0, b.0).then(a.1.cid.cmp(&b.1.cid)));
        v.truncate(MAX_ANCHORS);
        v.sort_by_key(|a| a.1.cid);
    }
    v.into_iter().map(|(_, a)| a).collect()
}

/// Decoy seed PSMs whose seed scan is in the sweep, one per candidate (its best scan), at
/// most `max` (every k-th by candidate), ordered by candidate: the null the Q1-deconvolution
/// tolerance is learned against.
fn read_decoys(seed: &Seed, sweep: &Sweep, max: usize) -> Vec<Anchor> {
    let v: Vec<Anchor> = read_best(seed, sweep, |label, _| label == "decoy")
        .into_iter()
        .map(|(_, a)| a)
        .collect();
    let k = v.len().div_ceil(max.max(1)).max(1);
    v.into_iter().step_by(k).collect()
}

/// One library fragment of an anchor: its m/z and charge.
#[derive(Clone, Copy, Debug)]
struct Frag {
    mz: f64,
    z: i32,
}

/// The `FRAGMENTS` strongest of every anchor's library fragments `all` (by predicted
/// intensity, the earlier row on a tie), with the charge from the name as extract reads it.
fn strongest_fragments(all: &[Vec<DecisionFrag>]) -> Vec<Vec<Frag>> {
    all.iter()
        .map(|v| {
            let mut v = v.clone();
            v.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.1, b.1));
            v.truncate(FRAGMENTS);
            v.into_iter().map(|(mz, _, z)| Frag { mz, z }).collect()
        })
        .collect()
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
    lent: Option<LentMs2<'_>>,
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
    let (all, _) = match lent {
        Some(lent) => (
            gather_matches_lent(lent, &requests, &targets, tol_ppm),
            None,
        ),
        None => gather_disk(ms2, &requests, &targets, tol_ppm, None)?,
    };
    drop(requests);
    drop(targets);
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
/// `z` whose isotopes carry `w`, windows centred `delta` above their targets, into `out`.
#[allow(clippy::too_many_arguments)]
fn expected_into(
    out: &mut Vec<f64>,
    t: &[f64],
    pm: f64,
    z: i32,
    w: &[f64],
    delta: f64,
    h: f64,
    e: f64,
) {
    let sp = ISOTOPE_SPACING / z as f64;
    out.clear();
    out.extend(t.iter().map(|&tk| {
        w.iter()
            .enumerate()
            .map(|(i, wi)| wi * q1frag::transmission(pm + i as f64 * sp - (tk + delta), h, e))
            .sum::<f64>()
    }));
}

/// [`expected_into`] as a new vector.
#[cfg(test)]
fn expected(t: &[f64], pm: f64, z: i32, w: &[f64], delta: f64, h: f64, e: f64) -> Vec<f64> {
    let mut out = Vec::new();
    expected_into(&mut out, t, pm, z, w, delta, h, e);
    out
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
        self.residuals_every(off, h, e, 1)
    }

    /// [`Self::residuals`] of every `k`-th profile alone, in profile order. A profile's
    /// residual reads no other profile, so these are the values the whole list holds there.
    fn residuals_every(&self, off: OffsetFn, h: f64, e: f64, k: usize) -> Vec<Option<f64>> {
        self.profiles
            .par_iter()
            .step_by(k.max(1))
            .map_init(Vec::new, |ex, p| {
                let a = &self.anchors[p.anchor as usize];
                let t = &self.step_t[p.anchor as usize];
                expected_into(ex, t, a.pm, a.z, &p.weights, off(a, p), h, e);
                Some(centroid(&p.y, t)? - centroid(ex, t)?)
            })
            .collect()
    }

    /// The offset of every `k`-th profile under `off`, as [`Self::sse`] reads them.
    fn deltas(&self, off: OffsetFn, k: usize) -> Vec<f64> {
        self.profiles
            .iter()
            .step_by(k.max(1))
            .map(|p| off(&self.anchors[p.anchor as usize], p))
            .collect()
    }

    /// The summed profile SSE over every `k`-th profile of the window `h`, `e` centred
    /// `deltas` above the targets ([`Self::deltas`]: the offsets do not depend on the shape,
    /// so a shape grid computes them once).
    fn sse(&self, deltas: &[f64], h: f64, e: f64, k: usize) -> f64 {
        let parts: Vec<f64> = self
            .profiles
            .par_iter()
            .step_by(k.max(1))
            .zip(deltas.par_iter())
            .map_init(Vec::new, |ex, (p, &delta)| {
                let a = &self.anchors[p.anchor as usize];
                let t = &self.step_t[p.anchor as usize];
                expected_into(ex, t, a.pm, a.z, &p.weights, delta, h, e);
                profile_sse(&p.y, ex)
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
        let n_terms = off.terms.len();
        let passes = if n_terms > 1 { 2 } else { 1 };
        let mut ys_buf = Vec::new();
        for _ in 0..2 {
            // The subsample, in profile order: its variables and the target offset. Only its
            // residuals are computed.
            let r = self.residuals_every(&|a, p| off.at(a, p), h, e, k);
            let rows: Vec<(usize, f64)> = r
                .iter()
                .enumerate()
                .filter_map(|(j, x)| x.map(|v| (j * k, v)))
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
            let prepped: Vec<PreppedTerm> = off
                .terms
                .iter()
                .map(|&(t, _, _)| {
                    let xs: Vec<f64> = rows
                        .iter()
                        .map(|&(i, _)| {
                            let (a, p) = at(i);
                            var(t, a, p)
                        })
                        .collect();
                    let mut idx: Vec<usize> = (0..xs.len()).collect();
                    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
                    let sx: Vec<f64> = idx.iter().map(|&i| xs[i]).collect();
                    let (lo, hi) = xs
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
                            (a.min(x), b.max(x))
                        });
                    PreppedTerm {
                        xs,
                        idx,
                        sx,
                        lo,
                        hi,
                    }
                })
                .collect();
            for _ in 0..passes {
                for (ti, pt) in prepped.iter().enumerate() {
                    let t = off.terms[ti].0;
                    let ys: &[f64] = if n_terms == 1 {
                        &target
                    } else {
                        ys_buf.clear();
                        ys_buf.extend(rows.iter().zip(&target).map(|(&(i, _), &y)| {
                            let (a, p) = at(i);
                            let others: f64 = off
                                .terms
                                .iter()
                                .enumerate()
                                .filter(|(j, _)| *j != ti)
                                .map(|(_, (tt, g, v))| interp_held(g, v, var(*tt, a, p)))
                                .sum();
                            y - others
                        }));
                        &ys_buf
                    };
                    let (g, mut v) = smooth_presorted(&pt.xs, ys, &pt.idx, &pt.sx, pt.lo, pt.hi);
                    if ti > 0 {
                        let mean = pt.xs.iter().map(|&x| interp_held(&g, &v, x)).sum::<f64>()
                            / pt.xs.len().max(1) as f64;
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
        let o = self.deltas(&|a, p| off.at(a, p), k);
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

/// Pre-sorted independent variable buffers reused across backfitting passes of one outer round.
struct PreppedTerm {
    xs: Vec<f64>,
    idx: Vec<usize>,
    sx: Vec<f64>,
    lo: f64,
    hi: f64,
}

/// [`smooth`] reusing precomputed `idx`, `sx`, and `(lo, hi)`.
fn smooth_presorted(
    xs: &[f64],
    ys: &[f64],
    idx: &[usize],
    sx: &[f64],
    lo: f64,
    hi: f64,
) -> (Vec<f64>, Vec<f64>) {
    if xs.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let f = Loess::fit_robust_presorted(xs, ys, idx, sx, SPAN, 200, ROBUST_ITERS);
    sample(&f, lo, hi)
}

/// A robust LOESS of `ys` on `xs`, sampled on a grid over their range; an empty grid (an
/// offset of 0 everywhere) without points, which have no range to sample.
#[cfg(test)]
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
            "sse": d.sse(&d.deltas(&|_: &Anchor, _: &Profile| delta, k), hw, step, k),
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

/// Zero-allocation view over an Arrow `Float64Array` or `Float32Array` matching
/// `TableFile::f64_widening` (null reads as `f64::NAN`).
enum F64View<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
}

impl<'a> F64View<'a> {
    fn of(col: &'a arrow::array::ArrayRef, name: &str, path: &str) -> Result<Self> {
        if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            Ok(Self::F32(a))
        } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            Ok(Self::F64(a))
        } else {
            anyhow::bail!("column '{name}' is not f64 or f32 in {path}");
        }
    }

    #[inline]
    fn get(&self, i: usize) -> f64 {
        match *self {
            Self::F64(a) => {
                if a.null_count() == 0 || !a.is_null(i) {
                    a.value(i)
                } else {
                    f64::NAN
                }
            }
            Self::F32(a) => {
                if a.null_count() == 0 || !a.is_null(i) {
                    f64::from(a.value(i))
                } else {
                    f64::NAN
                }
            }
        }
    }
}

#[inline]
fn any_in_range(sorted: &[u32], lo: f64, hi: f64) -> bool {
    let at = sorted.partition_point(|&c| f64::from(c) < lo);
    at < sorted.len() && f64::from(sorted[at]) <= hi
}

#[inline]
fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// Compact open-addressed `candidate_id -> first slot` map (~1 MiB for 53k candidates vs
/// 60-812 MB dense array), plus `[min_cid, max_cid]` bounds and deduplicated sorted IDs
/// for footer `row_group_stats` pruning.
///
/// Empty slot sentinel is `slot == u32::MAX` (so `candidate_id == u32::MAX` is valid).
struct CidSlotMap {
    table: Vec<(u32, u32)>, // (cid, slot)
    mask: usize,
    min_cid: u32,
    max_cid: u32,
    sorted_cids: Vec<u32>,
}

impl CidSlotMap {
    fn build(cids: &[u32]) -> Result<(Self, Vec<(usize, u32)>)> {
        anyhow::ensure!(
            cids.len() < u32::MAX as usize,
            "q1-calibrate: too many candidates ({}) for u32 slot map",
            cids.len()
        );
        let mut sorted_cids = cids.to_vec();
        sorted_cids.sort_unstable();
        sorted_cids.dedup();
        let min_cid = sorted_cids[0];
        let max_cid = sorted_cids[sorted_cids.len() - 1];
        let cap = (sorted_cids.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = cap - 1;
        let mut table = vec![(0u32, u32::MAX); cap];
        let mut again = Vec::new();
        for (i, &c) in cids.iter().enumerate() {
            let mut pos = (mix_u32(c) as usize) & mask;
            loop {
                let entry = table[pos];
                if entry.1 == u32::MAX {
                    table[pos] = (c, i as u32);
                    break;
                }
                if entry.0 == c {
                    again.push((i, entry.1));
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Ok((
            Self {
                table,
                mask,
                min_cid,
                max_cid,
                sorted_cids,
            },
            again,
        ))
    }

    #[inline]
    fn get(&self, cid: u32) -> u32 {
        if cid < self.min_cid || cid > self.max_cid {
            return u32::MAX;
        }
        let mut pos = (mix_u32(cid) as usize) & self.mask;
        loop {
            let entry = self.table[pos];
            if entry.1 == u32::MAX {
                return u32::MAX;
            }
            if entry.0 == cid {
                return entry.1;
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

/// Every library fragment of the candidates `cids`, per candidate in the file's order (the
/// library's order, which extract's decision lists keep); the charge from the fragment name
/// (`y7^2`), 1 without one. Prunes row groups via footer `row_group_stats("candidate_id")`,
/// scans `candidate_id` first to skip non-matching row groups without decoding `mz`,
/// `predicted_intensity`, or `name`, and reads `name` through [`StrBatch`] with per-dict-key
/// memoized `frag_charge_of`.
fn read_all_fragments(path: &str, cids: &[u32]) -> Result<Vec<Vec<DecisionFrag>>> {
    let t = TableFile::open(path).with_context(|| format!("q1-calibrate: reading {path}"))?;
    if cids.is_empty() {
        return Ok(Vec::new());
    }
    let (cid_map, again) = CidSlotMap::build(cids)?;
    let rg_stats = t.row_group_stats("candidate_id")?;
    if !t.has_column("mz") {
        anyhow::bail!("column 'mz' not found in {path}");
    }
    if !t.has_column("predicted_intensity") {
        anyhow::bail!("column 'predicted_intensity' not found in {path}");
    }
    let mut kept_rgs: Vec<(usize, usize)> = Vec::with_capacity(rg_stats.len());
    let mut row_cursor = 0usize;
    for s in &rg_stats {
        let start = row_cursor;
        row_cursor += s.rows;
        if s.rows == 0 {
            continue;
        }
        if let (Some(gmin), Some(gmax)) = (s.min, s.max) {
            if gmin.is_finite()
                && gmax.is_finite()
                && !any_in_range(&cid_map.sorted_cids, gmin, gmax)
            {
                continue;
            }
        }
        kept_rgs.push((start, s.rows));
    }
    let mut per: Vec<Vec<DecisionFrag>> = vec![Vec::new(); cids.len()];
    if kept_rgs.is_empty() {
        return Ok(per);
    }
    let has_name = t.has_column("name");
    let val_proj: &[&str] = if has_name {
        &["mz", "predicted_intensity", "name"]
    } else {
        &["mz", "predicted_intensity"]
    };
    let dict_cols: &[&str] = if has_name { &["name"] } else { &[] };
    let n_parts = decode_parts().min(kept_rgs.len()).max(1);
    let chains = crate::sched::chains_in_flight();
    let scan_opts = if n_parts > 1 || chains > 1 {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    let chunk_len = kept_rgs.len().div_ceil(n_parts);
    let found: Vec<Result<Vec<(u32, DecisionFrag)>>> = kept_rgs
        .par_chunks(chunk_len)
        .map(|chunk| {
            let mut out = Vec::new();
            let mut matched: Vec<(usize, u32)> = Vec::new();
            let mut dict_charges: Vec<i32> = Vec::new();
            let (mut last_cid, mut last_slot) = (u64::MAX, u32::MAX);
            for &(start, rows) in chunk {
                let rg_span = t.span(start, rows)?;
                // Pass 1: decode only `candidate_id`; skip payload columns when no row matches.
                matched.clear();
                let cid_reader =
                    rg_span.scan(Some(&["candidate_id"]), FRAG_BATCH_ROWS, &scan_opts)?;
                let cid_idx = cid_reader
                    .schema()
                    .index_of("candidate_id")
                    .map_err(|_| anyhow::anyhow!("column 'candidate_id' not found in {path}"))?;
                let mut local_row = 0usize;
                for batch_res in cid_reader {
                    let batch = batch_res?;
                    let cid_arr = batch
                        .column(cid_idx)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            anyhow::anyhow!("column 'candidate_id' is not u32 in {path}")
                        })?;
                    mumdia_io::table::require_no_nulls(
                        cid_arr,
                        "candidate_id",
                        path,
                        start + local_row,
                    )?;
                    let cid_vals = cid_arr.values();
                    for (i, &c) in cid_vals.iter().enumerate() {
                        let cu = u64::from(c);
                        let slot = if cu == last_cid {
                            last_slot
                        } else {
                            let s = cid_map.get(c);
                            last_cid = cu;
                            last_slot = s;
                            s
                        };
                        if slot != u32::MAX {
                            matched.push((local_row + i, slot));
                        }
                    }
                    local_row += batch.num_rows();
                }
                if matched.is_empty() {
                    continue;
                }
                // Pass 2: decode `mz`, `predicted_intensity`, and optional dict-decoded `name`.
                let reader =
                    rg_span.scan_dict(Some(val_proj), FRAG_BATCH_ROWS, dict_cols, &scan_opts)?;
                let rschema = reader.schema();
                let mz_idx = rschema
                    .index_of("mz")
                    .map_err(|_| anyhow::anyhow!("column 'mz' not found in {path}"))?;
                let pi_idx = rschema.index_of("predicted_intensity").map_err(|_| {
                    anyhow::anyhow!("column 'predicted_intensity' not found in {path}")
                })?;
                let name_idx = if has_name {
                    Some(
                        rschema
                            .index_of("name")
                            .map_err(|_| anyhow::anyhow!("column 'name' not found in {path}"))?,
                    )
                } else {
                    None
                };
                let mut m_idx = 0usize;
                let mut local_row = 0usize;
                for batch_res in reader {
                    let batch = batch_res?;
                    let nrows = batch.num_rows();
                    if m_idx >= matched.len() {
                        break;
                    }
                    if matched[m_idx].0 >= local_row + nrows {
                        local_row += nrows;
                        continue;
                    }
                    let mz_view = F64View::of(batch.column(mz_idx), "mz", path)?;
                    let pi_view =
                        F64View::of(batch.column(pi_idx), "predicted_intensity", path)?;
                    let name_batch = match name_idx {
                        Some(idx) => Some(StrBatch::of(batch.column(idx)).ok_or_else(|| {
                            anyhow::anyhow!("column 'name' is not utf8 in {path}")
                        })?),
                        None => None,
                    };
                    match name_batch {
                        Some(StrBatch::Dict {
                            keys,
                            key_nulls,
                            values,
                        }) => {
                            dict_charges.clear();
                            dict_charges.resize(values.len(), 0);
                            while m_idx < matched.len() && matched[m_idx].0 < local_row + nrows {
                                let (match_row, slot) = matched[m_idx];
                                let row_in_batch = match_row - local_row;
                                if key_nulls.is_some_and(|n| n.is_null(row_in_batch)) {
                                    anyhow::bail!(
                                        "column 'name' has a null value at row {} in {path}",
                                        start + match_row
                                    );
                                }
                                let k = usize::try_from(keys[row_in_batch])
                                    .ok()
                                    .filter(|&k| k < values.len())
                                    .ok_or_else(|| {
                                        anyhow::anyhow!(
                                            "column 'name' has out-of-range dictionary key at row {} in {path}",
                                            start + match_row
                                        )
                                    })?;
                                if dict_charges[k] == 0 {
                                    if values.is_null(k) {
                                        anyhow::bail!(
                                            "column 'name' has a null value at row {} in {path}",
                                            start + match_row
                                        );
                                    }
                                    dict_charges[k] = q1frag::frag_charge_of(values.value(k));
                                }
                                out.push((
                                    slot,
                                    (
                                        mz_view.get(row_in_batch),
                                        pi_view.get(row_in_batch),
                                        dict_charges[k],
                                    ),
                                ));
                                m_idx += 1;
                            }
                        }
                        Some(StrBatch::Plain(a)) => {
                            mumdia_io::table::require_no_nulls(
                                a,
                                "name",
                                path,
                                start + local_row,
                            )?;
                            while m_idx < matched.len() && matched[m_idx].0 < local_row + nrows {
                                let (match_row, slot) = matched[m_idx];
                                let row_in_batch = match_row - local_row;
                                let z = q1frag::frag_charge_of(a.value(row_in_batch));
                                out.push((
                                    slot,
                                    (mz_view.get(row_in_batch), pi_view.get(row_in_batch), z),
                                ));
                                m_idx += 1;
                            }
                        }
                        None => {
                            while m_idx < matched.len() && matched[m_idx].0 < local_row + nrows {
                                let (match_row, slot) = matched[m_idx];
                                let row_in_batch = match_row - local_row;
                                out.push((
                                    slot,
                                    (mz_view.get(row_in_batch), pi_view.get(row_in_batch), 1),
                                ));
                                m_idx += 1;
                            }
                        }
                    }
                    local_row += nrows;
                }
            }
            Ok(out)
        })
        .collect();
    for f in found {
        for (s, fr) in f? {
            per[s as usize].push(fr);
        }
    }
    for (i, first) in again {
        per[i] = per[first as usize].clone();
    }
    Ok(per)
}

/// cycle x step -> spectrum row of the sweep, `u32::MAX` where the cycle has no scan of it.
fn cells(sweep: &Sweep) -> Vec<u32> {
    let n_steps = sweep.step_target.len();
    let mut cell = vec![u32::MAX; sweep.n_cycles() * n_steps];
    for (row, (&c, &st)) in sweep.row_cycle.iter().zip(&sweep.row_step).enumerate() {
        cell[c as usize * n_steps + st as usize] = row as u32;
    }
    cell
}

/// One anchor of the decision's learning pass: its candidate, cycles and steps.
struct DecisionSpec {
    cand: q1frag::CandQ1,
    cycles: Vec<u32>,
    s0: u32,
    ns: usize,
    start_ci: usize,
}

/// [`decision_plan`]: the anchors' specs, the requests and the fragment targets.
type DecisionPlan = (Vec<DecisionSpec>, Vec<(u32, u32)>, Vec<Vec<f64>>);

/// What [`learn_decision`] reads from the spectra: per anchor its patch, and the (row,
/// anchor) requests of [`gather_disk`] / [`gather_matches_lent`] with the anchors' fragment
/// targets. At most [`LEARN_ANCHORS`] anchors (every k-th), `frags` their library fragments.
fn decision_plan(
    sweep: &Sweep,
    cell: &[u32],
    anchors: &[Anchor],
    frags: &[Vec<DecisionFrag>],
    factor: &(dyn Fn(f64) -> f64 + Sync),
    model: &mumdia_core::config::Q1FragModel,
) -> DecisionPlan {
    let k = anchors.len().div_ceil(LEARN_ANCHORS).max(1);
    let n_cycles = sweep.n_cycles();
    let n_steps = sweep.step_target.len();
    let reach = q1frag::reach_mz(model) + q1frag::MARGIN_STEPS * model.step_mz;
    let specs: Vec<DecisionSpec> = anchors
        .iter()
        .zip(frags)
        .step_by(k)
        .map(|(a, fs)| {
            let mzs: Vec<f64> = fs.iter().map(|f| f.0).collect();
            let preds: Vec<f64> = fs.iter().map(|f| f.1).collect();
            let zs: Vec<i32> = fs.iter().map(|f| f.2).collect();
            let cand = q1frag::CandQ1::new(model, a.pm, a.z, a.rt, &mzs, &zs, &preds, factor);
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
            DecisionSpec {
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
    (specs, requests, targets)
}

/// The `fragment_decision` block: the anchors' RT x step patches of every library fragment
/// ([`decision_plan`], `matches` its requests' matches), read with the window `model`
/// describes, and the tolerances [`q1frag::learn`] finds on them.
fn learn_decision(
    sweep: &Sweep,
    specs: Vec<DecisionSpec>,
    matches: Vec<PatchMatch>,
    model: &mumdia_core::config::Q1FragModel,
) -> serde_json::Value {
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
    let (tol, out) = q1frag::learn(&learn, model);
    info!(
        anchors = learn.len(),
        offset_tol_steps = tol.offset_steps,
        centre_tol_steps = tol.centre_steps,
        corr2d_min = tol.corr2d_min,
        belong_share = %out["under_tolerances"]["belong_share"],
        interfered_share = %out["under_tolerances"]["interfered_share"],
        "q1-calibrate: per-fragment decision tolerances learned from the seed"
    );
    out
}

/// The PSMs one deconvolution pass reads (at most [`q1dec::LEARN_ANCHORS`] of `psms`, every
/// k-th, with their library fragments) and each one's steps: those of its seed-scan cycle
/// within the calibrated window's reach plus [`q1dec::LEARN_MARGIN_STEPS`] of its expected
/// centre. When `rows` is `Some`, the spectrum rows of those steps are added to it.
struct DeconvPlan<'a> {
    psms: Vec<Anchor>,
    frags: Vec<&'a [DecisionFrag]>,
    specs: Vec<(usize, usize)>,
}

fn deconvolution_plan<'a>(
    sweep: &Sweep,
    cell: &[u32],
    psms: &[Anchor],
    frags: &'a [Vec<DecisionFrag>],
    model: &mumdia_core::config::Q1FragModel,
    rows: Option<&mut Vec<u32>>,
) -> DeconvPlan<'a> {
    let k = psms.len().div_ceil(q1dec::LEARN_ANCHORS).max(1);
    let n_steps = sweep.step_target.len();
    let reach = q1frag::reach_mz(model) + q1dec::LEARN_MARGIN_STEPS * model.step_mz;
    let psms: Vec<Anchor> = psms.iter().step_by(k).copied().collect();
    let specs: Vec<(usize, usize)> = psms
        .iter()
        .map(|a| {
            let c = q1dec::expected_centre(Some(model), a.pm, a.z, a.rt);
            let s0 = sweep.step_target.partition_point(|&t| t < c - reach);
            let s1 = sweep.step_target.partition_point(|&t| t <= c + reach);
            (s0, s1)
        })
        .collect();
    if let Some(rows) = rows {
        for (a, &(s0, s1)) in psms.iter().zip(&specs) {
            for s in s0..s1 {
                let r = cell[a.c0 as usize * n_steps + s];
                if r != u32::MAX {
                    rows.push(r);
                }
            }
        }
    }
    DeconvPlan {
        psms,
        frags: frags.iter().step_by(k).map(Vec::as_slice).collect(),
        specs,
    }
}

/// Reusable `'static` buffers for cycle-streamed deconvolution (`DeconvJob::eval_cycle`).
#[derive(Default)]
struct DeconvWorkBufs {
    trace: q1dec::Q1DecScratch,
    cf: Vec<f64>,
    targets: Vec<f64>,
}

impl DeconvWorkBufs {
    fn new_small() -> Self {
        Self {
            trace: q1dec::Q1DecScratch::new_small(),
            cf: Vec::new(),
            targets: Vec::new(),
        }
    }
}

/// Reusable per-worker scratch bundle for [`eval_deconv_psm`] and [`deconvolution_offsets_lent`].
#[derive(Default)]
struct DeconvPsmBufs<'a> {
    work: DeconvWorkBufs,
    pk: Vec<ScanPeaks<'a>>,
}

#[allow(clippy::too_many_arguments)]
fn eval_deconv_psm_into<'a>(
    sweep: &Sweep,
    cell: &[u32],
    n_steps: usize,
    step: f64,
    a: &Anchor,
    (s0, s1): (usize, usize),
    fs: &[DecisionFrag],
    mut peaks_of: impl FnMut(u32) -> ScanPeaks<'a>,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    model: &mumdia_core::config::Q1FragModel,
    pk: &mut Vec<ScanPeaks<'a>>,
    work: &mut DeconvWorkBufs,
) -> Vec<f64> {
    pk.clear();
    pk.extend((s0..s1).map(|s| {
        let r = cell[a.c0 as usize * n_steps + s];
        if r == u32::MAX {
            ScanPeaks::AoS(&[])
        } else {
            peaks_of(r)
        }
    }));
    let t = &sweep.step_target[s0..s1];
    // Trace strictly within this PSM's own steps (`0..pk.len()`), matching
    // `q1dec::annotate_run_views(&pk, t, step, tol_ppm)` bit-for-bit: a trace is cut at the
    // window ends, so walking the whole cycle would move the centroids.
    work.trace.clear_cache();
    work.cf.clear();
    work.cf.extend(
        fs.iter()
            .map(|f| q1dec::fragment_centre(model, a.pm, a.z, f.0, f.2, a.rt)),
    );
    work.targets.clear();
    work.targets.extend(fs.iter().map(|f| f.0 * factor(f.0)));
    let mut d = Vec::new();
    for (si, &pks) in pk.iter().enumerate() {
        if pks.is_empty() || (t[si] - a.pm).abs() > sweep.half_width {
            continue;
        }
        for (&tg, &c) in work.targets.iter().zip(&work.cf) {
            if let Some(j) = pks.nearest_peak(tg, tol_ppm) {
                let o =
                    q1dec::peak_offset_in_run_views(pk, t, step, tol_ppm, si, j, &mut work.trace);
                let cen = t[si] + o as f64 / q1dec::UNITS_PER_STEP * step;
                d.push((cen - c) / step);
            }
        }
    }
    d
}

/// The centroid offsets (steps) of the Q1-deconvolved evidence for one PSM: over its steps,
/// traces each matched peak's centroid strictly within `s0..s1`
/// ([`q1dec::peak_offset_in_run_views`]), matching `q1dec::annotate_run_views` bit-for-bit;
/// for each library fragment, the nearest peak within the tolerance in each step whose window
/// as read covers the precursor, its centroid against the fragment's calibrated expected
/// centre ([`q1dec::fragment_centre`]), which is what extract compares.
#[allow(clippy::too_many_arguments)]
fn eval_deconv_psm<'a>(
    sweep: &Sweep,
    cell: &[u32],
    n_steps: usize,
    step: f64,
    a: &Anchor,
    spec: (usize, usize),
    fs: &[DecisionFrag],
    peaks_of: impl FnMut(u32) -> ScanPeaks<'a>,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    model: &mumdia_core::config::Q1FragModel,
    bufs: &mut DeconvPsmBufs<'a>,
) -> Vec<f64> {
    eval_deconv_psm_into(
        sweep,
        cell,
        n_steps,
        step,
        a,
        spec,
        fs,
        peaks_of,
        factor,
        tol_ppm,
        model,
        &mut bufs.pk,
        &mut bufs.work,
    )
}

/// Evaluate `plan` directly over lent in-memory MS2 scans (zero peak clones, zero Parquet I/O).
fn deconvolution_offsets_lent(
    sweep: &Sweep,
    cell: &[u32],
    plan: &DeconvPlan<'_>,
    lent: LentMs2<'_>,
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    model: &mumdia_core::config::Q1FragModel,
) -> (usize, Vec<f64>) {
    let n_steps = sweep.step_target.len();
    let step = q1dec::grid_step(&sweep.step_target);
    let per: Vec<Vec<f64>> = plan
        .psms
        .par_iter()
        .zip(plan.specs.par_iter())
        .zip(plan.frags.par_iter())
        .map_init(DeconvPsmBufs::default, |bufs, ((a, &spec), &fs)| {
            eval_deconv_psm(
                sweep,
                cell,
                n_steps,
                step,
                a,
                spec,
                fs,
                |r| lent.peaks(r),
                factor,
                tol_ppm,
                model,
                bufs,
            )
        })
        .collect();
    (plan.psms.len(), per.into_iter().flatten().collect())
}

/// Cycle-grouped deconvolution job evaluated inline inside [`gather_disk_with`] so interior
/// cycles free their `Vec<Peak>` buffers immediately after evaluation.
struct DeconvJob<'a> {
    sweep: &'a Sweep,
    cell: &'a [u32],
    anchor_plan: &'a DeconvPlan<'a>,
    decoy_plan: &'a DeconvPlan<'a>,
    /// Sorted, deduplicated file rows needed by `anchor_plan ∪ decoy_plan`.
    rows: &'a [u32],
    /// CSR offsets (len `n_cycles + 1`) into `cycle_entries`.
    cycle_offsets: Vec<usize>,
    /// `(is_decoy, plan_idx)` entries grouped by cycle `a.c0`.
    cycle_entries: Vec<(bool, u32)>,
    factor: &'a (dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    model: &'a mumdia_core::config::Q1FragModel,
    step: f64,
}

impl<'a> DeconvJob<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        sweep: &'a Sweep,
        cell: &'a [u32],
        anchor_plan: &'a DeconvPlan<'a>,
        decoy_plan: &'a DeconvPlan<'a>,
        rows: &'a [u32],
        factor: &'a (dyn Fn(f64) -> f64 + Sync),
        tol_ppm: f64,
        model: &'a mumdia_core::config::Q1FragModel,
    ) -> Self {
        let n_cycles = sweep.n_cycles();
        let mut counts = vec![0usize; n_cycles];
        for a in &anchor_plan.psms {
            counts[a.c0 as usize] += 1;
        }
        for a in &decoy_plan.psms {
            counts[a.c0 as usize] += 1;
        }
        let mut cycle_offsets = Vec::with_capacity(n_cycles + 1);
        cycle_offsets.push(0);
        let mut total = 0usize;
        for c in counts {
            total += c;
            cycle_offsets.push(total);
        }
        let mut cursor = cycle_offsets[..n_cycles].to_vec();
        let mut cycle_entries = vec![(false, 0u32); total];
        for (i, a) in anchor_plan.psms.iter().enumerate() {
            let pos = &mut cursor[a.c0 as usize];
            cycle_entries[*pos] = (false, i as u32);
            *pos += 1;
        }
        for (i, a) in decoy_plan.psms.iter().enumerate() {
            let pos = &mut cursor[a.c0 as usize];
            cycle_entries[*pos] = (true, i as u32);
            *pos += 1;
        }
        let step = q1dec::grid_step(&sweep.step_target);
        Self {
            sweep,
            cell,
            anchor_plan,
            decoy_plan,
            rows,
            cycle_offsets,
            cycle_entries,
            factor,
            tol_ppm,
            model,
            step,
        }
    }

    fn max_wanted_in_cycle(&self) -> usize {
        let n_cycles = self.sweep.n_cycles();
        let mut max_w = 0usize;
        for c in 0..n_cycles {
            if self.cycle_offsets[c] == self.cycle_offsets[c + 1] {
                continue;
            }
            let c_start = self.sweep.cycle_start[c];
            let c_end = self.sweep.cycle_start[c + 1];
            let ra = self.rows.partition_point(|&r| (r as usize) < c_start);
            let rb = self.rows.partition_point(|&r| (r as usize) < c_end);
            max_w = max_w.max(rb - ra);
        }
        max_w
    }

    fn eval_cycle<'p>(
        &self,
        c: usize,
        peaks: &'p [(u32, Vec<Peak>)],
        seq_work: &mut DeconvWorkBufs,
    ) -> Vec<(bool, u32, Vec<f64>)> {
        let entries = &self.cycle_entries[self.cycle_offsets[c]..self.cycle_offsets[c + 1]];
        if entries.is_empty() {
            return Vec::new();
        }
        let n_steps = self.sweep.step_target.len();
        let eval_one = |work: &mut DeconvWorkBufs,
                        pk: &mut Vec<ScanPeaks<'p>>,
                        &(is_decoy, pi): &(bool, u32)| {
            let plan = if is_decoy {
                self.decoy_plan
            } else {
                self.anchor_plan
            };
            let idx = pi as usize;
            let peaks_of = |r: u32| match peaks.binary_search_by_key(&r, |&(row, _)| row) {
                Ok(i) => ScanPeaks::AoS(peaks[i].1.as_slice()),
                Err(_) => ScanPeaks::AoS(&[]),
            };
            let d = eval_deconv_psm_into(
                self.sweep,
                self.cell,
                n_steps,
                self.step,
                &plan.psms[idx],
                plan.specs[idx],
                plan.frags[idx],
                peaks_of,
                self.factor,
                self.tol_ppm,
                self.model,
                pk,
                work,
            );
            (is_decoy, pi, d)
        };
        if entries.len() > 1 {
            entries
                .par_iter()
                .map_init(
                    || (DeconvWorkBufs::new_small(), Vec::<ScanPeaks<'p>>::new()),
                    |(work, pk), entry| eval_one(work, pk, entry),
                )
                .collect()
        } else {
            let mut pk = Vec::new();
            vec![eval_one(seq_work, &mut pk, &entries[0])]
        }
    }
}

struct DeconvOffsets {
    anchors: (usize, Vec<f64>),
    decoys: (usize, Vec<f64>),
}

struct PartGather {
    matches: Vec<PatchMatch>,
    deconv: Vec<(bool, u32, Vec<f64>)>,
    boundary_peaks: Vec<(u32, Vec<Peak>)>,
}

struct GatherResult {
    matches: Vec<PatchMatch>,
    deconv: Option<DeconvOffsets>,
    #[cfg(test)]
    boundary_cycles: usize,
}

/// The `deconvolution` block (`features.q1_deconvolved`): the centroid offsets of the
/// anchors' fragment peaks and of decoy seed PSMs', and the tolerance
/// [`q1dec::learn_tolerance`] separates them at.
fn learn_deconvolution(
    (na, da): (usize, Vec<f64>),
    (nd, dd): (usize, Vec<f64>),
) -> serde_json::Value {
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
    out
}

/// The `deconvolution` and `fragment_decision` blocks of a fitted `block`, each when asked
/// for. On lent MS2 scans no Parquet files are opened; on disk the deconvolution runs cycle by
/// cycle inside [`gather_disk`] so no full peak buffer survives the scan.
/// `frags` holds the library fragments of the anchors, then of the decoys.
#[allow(clippy::too_many_arguments)]
fn learn_from_spectra(
    p: &Q1CalParams,
    sweep: &Sweep,
    lent: Option<LentMs2<'_>>,
    anchors: &[Anchor],
    decoys: &[Anchor],
    frags: &[Vec<DecisionFrag>],
    factor: &(dyn Fn(f64) -> f64 + Sync),
    tol_ppm: f64,
    block: &serde_json::Value,
) -> Result<(Option<serde_json::Value>, Option<serde_json::Value>)> {
    let model = q1frag::model_from_calibration(block, false)?;
    let cell = cells(sweep);
    let (anchor_frags, decoy_frags) = frags.split_at(anchors.len());
    if let Some(lent) = lent {
        let deconv = if p.deconvolution {
            let a_plan = deconvolution_plan(sweep, &cell, anchors, anchor_frags, &model, None);
            let d_plan = deconvolution_plan(sweep, &cell, decoys, decoy_frags, &model, None);
            let da =
                deconvolution_offsets_lent(sweep, &cell, &a_plan, lent, factor, tol_ppm, &model);
            let dd =
                deconvolution_offsets_lent(sweep, &cell, &d_plan, lent, factor, tol_ppm, &model);
            drop(a_plan);
            drop(d_plan);
            Some(learn_deconvolution(da, dd))
        } else {
            None
        };
        let decision = if p.fragment_decision {
            let (specs, requests, targets) =
                decision_plan(sweep, &cell, anchors, anchor_frags, factor, &model);
            let matches = gather_matches_lent(lent, &requests, &targets, tol_ppm);
            drop(requests);
            drop(targets);
            drop(cell);
            Some(learn_decision(sweep, specs, matches, &model))
        } else {
            drop(cell);
            None
        };
        return Ok((deconv, decision));
    }

    let mut rows: Vec<u32> = Vec::new();
    let deconv_plans = p.deconvolution.then(|| {
        (
            deconvolution_plan(sweep, &cell, anchors, anchor_frags, &model, Some(&mut rows)),
            deconvolution_plan(sweep, &cell, decoys, decoy_frags, &model, Some(&mut rows)),
        )
    });
    rows.sort_unstable();
    rows.dedup();
    let decision = p
        .fragment_decision
        .then(|| decision_plan(sweep, &cell, anchors, anchor_frags, factor, &model));
    let (requests, targets): (&[(u32, u32)], &[Vec<f64>]) = match &decision {
        Some((_, r, t)) => (r, t),
        None => (&[], &[]),
    };
    let job = deconv_plans
        .as_ref()
        .map(|(a, d)| DeconvJob::new(sweep, &cell, a, d, &rows, factor, tol_ppm, &model));
    let (matches, deconv_offsets) = gather_disk(p.ms2, requests, targets, tol_ppm, job.as_ref())?;
    drop(job);
    drop(deconv_plans);
    drop(rows);
    drop(cell);
    let specs = decision.map(|(specs, requests, targets)| {
        drop(requests);
        drop(targets);
        specs
    });
    let deconv = deconv_offsets.map(|off| learn_deconvolution(off.anchors, off.decoys));
    let decision = specs.map(|s| learn_decision(sweep, s, matches, &model));
    Ok((deconv, decision))
}

/// A fragment match of the decision's patches: anchor, fragment, spectrum row, intensity.
type PatchMatch = (u32, u16, u32, f64);

/// Every (anchor, fragment, row, intensity) match of `requests` (rows ascending, each with
/// its anchor) against the anchors' fragment `targets`, read directly from lent in-memory MS2
/// scans. Sorted by `(ai, fi, row)` where `row` is the Parquet file row.
fn gather_matches_lent(
    lent: LentMs2<'_>,
    requests: &[(u32, u32)],
    targets: &[Vec<f64>],
    tol_ppm: f64,
) -> Vec<PatchMatch> {
    if requests.is_empty() {
        return Vec::new();
    }
    let chunks: Vec<Vec<PatchMatch>> = requests
        .par_chunks(LENT_REQ_CHUNK)
        .map(|chunk| {
            let mut out = Vec::new();
            for &(row, ai) in chunk {
                let peaks = lent.peaks(row);
                for (fi, &tg) in targets[ai as usize].iter().enumerate() {
                    if let Some(j) = peaks.nearest_peak(tg, tol_ppm) {
                        out.push((ai, fi as u16, row, peaks.intensity(j) as f64));
                    }
                }
            }
            out
        })
        .collect();
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total);
    for c in chunks {
        all.extend(c);
    }
    all.sort_by_key(|x| (x.0, x.1, x.2));
    all
}

/// Streaming disk pass with footer-driven part cap and batch size.
fn gather_disk(
    ms2: &str,
    requests: &[(u32, u32)],
    targets: &[Vec<f64>],
    tol_ppm: f64,
    job: Option<&DeconvJob<'_>>,
) -> Result<(Vec<PatchMatch>, Option<DeconvOffsets>)> {
    let chains = crate::sched::chains_in_flight();
    let base_parts = decode_parts();
    let est = ms2_peak_bytes_estimate(ms2)?;
    let max_parts = match job {
        Some(j) => deconv_max_parts(
            base_parts,
            chains,
            j.max_wanted_in_cycle(),
            est.avg_peak_bytes_per_row,
        ),
        None => base_parts,
    };
    let batch_rows = dynamic_batch_rows(est.max_rg_bytes_per_row, max_parts, chains);
    let res = gather_disk_with(ms2, requests, targets, tol_ppm, job, max_parts, batch_rows)?;
    Ok((res.matches, res.deconv))
}

/// Every (anchor, fragment, row, intensity) match of `requests` (rows ascending, each with
/// its anchor) against `targets`, plus cycle-streamed Q1 deconvolution when `job` is `Some`.
/// Parts with neither requested nor wanted rows are skipped without decoding. Interior cycles
/// are evaluated and cleared immediately; cycles straddling any number of part boundaries are
/// spilled into `boundary_peaks`, resolved once after the parallel scan, and dropped before
/// returning.
fn gather_disk_with(
    ms2: &str,
    requests: &[(u32, u32)],
    targets: &[Vec<f64>],
    tol_ppm: f64,
    job: Option<&DeconvJob<'_>>,
    max_parts: usize,
    batch_rows: usize,
) -> Result<GatherResult> {
    let t = TableFile::open(ms2)?;
    crate::spectra::refuse_thinned(&t)?;
    let chains = crate::sched::chains_in_flight();
    let parts = t.row_parts(max_parts.max(1))?;
    let scan_opts = if parts.len() > 1 || chains > 1 {
        ScanOptions::default().with_decode_threads(1)
    } else {
        ScanOptions::default()
    };
    let batch_rows = batch_rows.max(1);
    let mut first = Vec::with_capacity(parts.len());
    let mut acc = 0usize;
    for p in &parts {
        first.push(acc);
        acc += p.nrows;
    }
    let rows: &[u32] = match job {
        Some(j) => j.rows,
        None => &[],
    };
    let n_cycles = job.map_or(0, |j| j.sweep.n_cycles());
    let mut is_boundary = vec![false; n_cycles];
    let mut boundary_cycles = Vec::new();
    if let Some(j) = job {
        for (c, boundary_flag) in is_boundary.iter_mut().enumerate() {
            if j.cycle_offsets[c] == j.cycle_offsets[c + 1] {
                continue;
            }
            let c_start = j.sweep.cycle_start[c];
            let c_end = j.sweep.cycle_start[c + 1];
            let p_idx = first.partition_point(|&f0| f0 <= c_start).saturating_sub(1);
            if c_end > first[p_idx] + parts[p_idx].nrows {
                *boundary_flag = true;
                boundary_cycles.push(c as u32);
            }
        }
    }
    let hits: Vec<Result<PartGather>> = parts
        .par_iter()
        .zip(first.par_iter())
        .map(|(p, &f0)| {
            let a = requests.partition_point(|q| (q.0 as usize) < f0);
            let b = requests.partition_point(|q| (q.0 as usize) < f0 + p.nrows);
            let ra = rows.partition_point(|&r| (r as usize) < f0);
            let rb = rows.partition_point(|&r| (r as usize) < f0 + p.nrows);
            let mut out_matches = Vec::new();
            let mut out_deconv = Vec::new();
            let mut boundary_peaks = Vec::new();
            if a == b && ra == rb {
                return Ok(PartGather {
                    matches: out_matches,
                    deconv: out_deconv,
                    boundary_peaks,
                });
            }
            let mut cur_cycle: Option<u32> = None;
            let mut cur_peaks: Vec<(u32, Vec<Peak>)> = Vec::new();
            let mut seq_work = DeconvWorkBufs::default();
            let flush_cycle = |c: u32,
                               cur_peaks: &mut Vec<(u32, Vec<Peak>)>,
                               out_deconv: &mut Vec<(bool, u32, Vec<f64>)>,
                               boundary_peaks: &mut Vec<(u32, Vec<Peak>)>,
                               seq_work: &mut DeconvWorkBufs| {
                if is_boundary[c as usize] {
                    boundary_peaks.append(cur_peaks);
                } else if let Some(j) = job {
                    out_deconv.extend(j.eval_cycle(c as usize, cur_peaks, seq_work));
                    cur_peaks.clear();
                }
            };
            let mut k = a;
            let mut rk = ra;
            let mut row = f0;
            let reader = p.scan(Some(&["mz", "intensity"]), batch_rows, &scan_opts)?;
            for batch_res in reader {
                let batch = batch_res?;
                let mza = crate::spectra::list_col(&batch, "mz")?;
                let ina = crate::spectra::list_col(&batch, "intensity")?;
                for i in 0..mza.len() {
                    let wanted = rk < rb && rows[rk] as usize == row;
                    if wanted || (k < b && requests[k].0 as usize == row) {
                        let (mz, inten) = (mza.row_slice(i, "mz")?, ina.row_slice(i, "intensity")?);
                        let n = mz.len().min(inten.len());
                        while k < b && (requests[k].0 as usize) == row {
                            let ai = requests[k].1;
                            for (fi, &tg) in targets[ai as usize].iter().enumerate() {
                                if let Some(j) = crate::spectra::nearest_mz(&mz[..n], tg, tol_ppm) {
                                    out_matches.push((ai, fi as u16, row as u32, inten[j] as f64));
                                }
                            }
                            k += 1;
                        }
                        if wanted {
                            if let Some(j) = job {
                                let c = j.sweep.row_cycle[row];
                                if let Some(prev) = cur_cycle {
                                    if prev != c {
                                        flush_cycle(
                                            prev,
                                            &mut cur_peaks,
                                            &mut out_deconv,
                                            &mut boundary_peaks,
                                            &mut seq_work,
                                        );
                                    }
                                }
                                cur_cycle = Some(c);
                                cur_peaks.push((
                                    row as u32,
                                    mz[..n]
                                        .iter()
                                        .zip(&inten[..n])
                                        .map(|(&mz, &intensity)| Peak { mz, intensity })
                                        .collect(),
                                ));
                            }
                            rk += 1;
                        }
                    }
                    row += 1;
                }
                if let (Some(j), Some(prev)) = (job, cur_cycle) {
                    if row >= j.sweep.cycle_start[prev as usize + 1] {
                        flush_cycle(
                            prev,
                            &mut cur_peaks,
                            &mut out_deconv,
                            &mut boundary_peaks,
                            &mut seq_work,
                        );
                        cur_cycle = None;
                    }
                }
            }
            if let Some(prev) = cur_cycle {
                flush_cycle(
                    prev,
                    &mut cur_peaks,
                    &mut out_deconv,
                    &mut boundary_peaks,
                    &mut seq_work,
                );
            }
            Ok(PartGather {
                matches: out_matches,
                deconv: out_deconv,
                boundary_peaks,
            })
        })
        .collect();
    let mut all_matches = Vec::new();
    let mut anchor_per: Vec<Vec<f64>> =
        vec![Vec::new(); job.map_or(0, |j| j.anchor_plan.psms.len())];
    let mut decoy_per: Vec<Vec<f64>> = vec![Vec::new(); job.map_or(0, |j| j.decoy_plan.psms.len())];
    let mut all_boundary_peaks: Vec<(u32, Vec<Peak>)> = Vec::new();
    for h in hits {
        let part = h?;
        all_matches.extend(part.matches);
        for (is_decoy, pi, d) in part.deconv {
            if is_decoy {
                decoy_per[pi as usize] = d;
            } else {
                anchor_per[pi as usize] = d;
            }
        }
        all_boundary_peaks.extend(part.boundary_peaks);
    }
    all_matches.sort_by_key(|x| (x.0, x.1, x.2));
    #[cfg(test)]
    let boundary_cycles_evaluated = boundary_cycles.len();
    let deconv = match job {
        Some(j) => {
            if !boundary_cycles.is_empty() {
                let resolved: Vec<Vec<(bool, u32, Vec<f64>)>> = boundary_cycles
                    .par_iter()
                    .map_init(DeconvWorkBufs::default, |seq_work, &c| {
                        j.eval_cycle(c as usize, &all_boundary_peaks, seq_work)
                    })
                    .collect();
                drop(all_boundary_peaks);
                for batch in resolved {
                    for (is_decoy, pi, d) in batch {
                        if is_decoy {
                            decoy_per[pi as usize] = d;
                        } else {
                            anchor_per[pi as usize] = d;
                        }
                    }
                }
            } else {
                drop(all_boundary_peaks);
            }
            Some(DeconvOffsets {
                anchors: (
                    j.anchor_plan.psms.len(),
                    anchor_per.into_iter().flatten().collect(),
                ),
                decoys: (
                    j.decoy_plan.psms.len(),
                    decoy_per.into_iter().flatten().collect(),
                ),
            })
        }
        None => {
            drop(all_boundary_peaks);
            None
        }
    };
    Ok(GatherResult {
        matches: all_matches,
        deconv,
        #[cfg(test)]
        boundary_cycles: boundary_cycles_evaluated,
    })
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
    run_with_lent_ms2(p, None)
}

/// Run the Q1 calibration, reading MS2 peaks from `lent_ms2` when provided (zero Parquet
/// peak-list I/O) or streaming from `p.ms2` when `None`, and add `q1_calibration` to
/// `p.out_cal`.
pub fn run_with_lent_ms2(p: Q1CalParams, lent_ms2: Option<&[Ms2Scan]>) -> Result<()> {
    run_with_lent_ms2_view(p, lent_ms2.map(Ms2View::Scans))
}

/// Run the Q1 calibration, reading MS2 peaks from a flat SoA `Ms2Run` when provided (zero
/// Parquet peak-list I/O) or streaming from `p.ms2` when `None`, and add `q1_calibration` to
/// `p.out_cal`.
pub fn run_with_lent_ms2_run(p: Q1CalParams, lent_ms2: Option<&Ms2Run>) -> Result<()> {
    run_with_lent_ms2_view(p, lent_ms2.map(Ms2View::Run))
}

fn run_with_lent_ms2_view(p: Q1CalParams, lent_ms2: Option<Ms2View<'_>>) -> Result<()> {
    let t0 = std::time::Instant::now();
    let sweep = read_sweep(p.ms2)?;
    let row_to_scan = lent_ms2
        .map(|scans| map_lent_rows(&sweep, scans, p.ms2))
        .transpose()?;
    let lent = match (lent_ms2, row_to_scan.as_deref()) {
        (Some(scans), Some(map)) => Some(LentMs2 {
            scans,
            row_to_scan: map,
        }),
        _ => None,
    };
    let seed = read_seed(p.seed_psms)?;
    let anchors = read_anchors(&seed, &sweep, p.q_max);
    // The decoys of the deconvolution tolerance are read with the anchors, so that the
    // library's fragments are scanned once for both.
    let decoys = if p.deconvolution {
        read_decoys(&seed, &sweep, q1dec::LEARN_ANCHORS)
    } else {
        Vec::new()
    };
    drop(seed);
    let cids: Vec<u32> = anchors.iter().chain(&decoys).map(|a| a.cid).collect();
    let all_frags = read_all_fragments(p.library_fragments, &cids)?;
    drop(cids);
    let frags = strongest_fragments(&all_frags[..anchors.len()]);
    let (mass_off, tol) = crate::masscal::read_mass_cal(p.mass_cal, p.frag_tol_fallback_ppm)?;
    let factor = |mz: f64| mass_off.factor_at(mz);
    let (step_t, profiles) = read_profiles(p.ms2, &sweep, lent, &anchors, &frags, &factor, tol)?;
    drop(frags);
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
    drop(profiles);
    drop(step_t);
    if (p.deconvolution || p.fragment_decision) && block["status"] == "fitted" {
        let (deconvolution, decision) = learn_from_spectra(
            &p, &sweep, lent, &anchors, &decoys, &all_frags, &factor, tol, &block,
        )?;
        if let Some(obj) = block.as_object_mut() {
            if let Some(d) = deconvolution {
                obj.insert("deconvolution".into(), d);
            }
            if let Some(d) = decision {
                obj.insert("fragment_decision".into(), d);
            }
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

    /// The merged passes read what the separate ones read: a subsample's residuals and SSE are
    /// the whole list's values at its profiles, bit for bit; the whole rows `gather` returns
    /// are `read_ms2_rows`'s and leave its matches alone; and a candidate listed twice gets
    /// its fragments in both places.
    #[test]
    fn the_merged_passes_read_the_same_values() {
        let fx = Fixture::write("merged", 0.001, false);
        let sweep = read_sweep(&fx.ms2).unwrap();
        let anchors = read_anchors(&read_seed(&fx.seed).unwrap(), &sweep, 0.01);
        let cids: Vec<u32> = anchors.iter().map(|a| a.cid).collect();
        let all = read_all_fragments(&fx.frags, &cids).unwrap();
        assert!(!all[0].is_empty() && all[0] != all[1]);
        let twice = read_all_fragments(&fx.frags, &[cids[0], cids[1], cids[0]]).unwrap();
        assert_eq!(twice, [all[0].clone(), all[1].clone(), all[0].clone()]);

        let frags = strongest_fragments(&all);
        let factor = |_: f64| 1.0;
        let (step_t, profiles) =
            read_profiles(&fx.ms2, &sweep, None, &anchors, &frags, &factor, 10.0).unwrap();
        let d = Data {
            anchors: &anchors,
            step_t: &step_t,
            profiles: &profiles,
        };
        let off = |a: &Anchor, p: &Profile| 1e-3 * (a.pm - 400.0) + 1e-4 * p.fmz;
        let full = d.residuals(&off, HW, STEP);
        assert!(full.iter().flatten().count() > 100);
        for k in [1usize, 3, 7] {
            let want: Vec<Option<f64>> = full.iter().step_by(k).copied().collect();
            assert_eq!(d.residuals_every(&off, HW, STEP, k), want, "every {k}th");
            let direct: f64 = profiles
                .iter()
                .step_by(k)
                .map(|p| {
                    let a = &anchors[p.anchor as usize];
                    let t = &step_t[p.anchor as usize];
                    profile_sse(
                        &p.y,
                        &expected(t, a.pm, a.z, &p.weights, off(a, p), HW, STEP),
                    )
                })
                .sum();
            let sse = d.sse(&d.deltas(&off, k), HW, STEP, k);
            assert_eq!(sse.to_bits(), direct.to_bits(), "every {k}th");
        }

        let block = fit(&sweep, &d);
        let model = q1frag::model_from_calibration(&block, false).unwrap();
        let cell = cells(&sweep);
        let mut rows = vec![0u32, 5, 700, (N_STEPS * N_CYCLES - 1) as u32];
        let a_plan = deconvolution_plan(
            &sweep,
            &cell,
            &anchors[..4],
            &all[..4],
            &model,
            Some(&mut rows),
        );
        let d_plan = deconvolution_plan(&sweep, &cell, &[], &[], &model, Some(&mut rows));
        rows.sort_unstable();
        rows.dedup();
        let job = DeconvJob::new(
            &sweep, &cell, &a_plan, &d_plan, &rows, &factor, 10.0, &model,
        );
        let requests = [(5u32, 0u32), (6, 1), (700, 0)];
        let targets: Vec<Vec<f64>> = all[..2]
            .iter()
            .map(|f| f.iter().map(|x| x.0).collect())
            .collect();
        let (alone, none) = gather_disk(&fx.ms2, &requests, &targets, 10.0, None).unwrap();
        let (with, some) = gather_disk(&fx.ms2, &requests, &targets, 10.0, Some(&job)).unwrap();
        assert!(none.is_none());
        assert_eq!(with, alone);
        let deconv = some.unwrap();
        assert_eq!(deconv.anchors.0, 4);
        assert_eq!(deconv.decoys.0, 0);
        let read = crate::spectra::read_ms2_rows(&fx.ms2, &rows).unwrap();
        assert!(read.iter().any(|r| !r.is_empty()));
        let step = q1dec::grid_step(&sweep.step_target);
        let n_steps = sweep.step_target.len();
        let mut ref_bufs = DeconvPsmBufs::default();
        let ref_anchors: Vec<f64> = a_plan
            .psms
            .iter()
            .zip(&a_plan.specs)
            .zip(&a_plan.frags)
            .flat_map(|((a, &spec), &fs)| {
                eval_deconv_psm(
                    &sweep,
                    &cell,
                    n_steps,
                    step,
                    a,
                    spec,
                    fs,
                    |r| {
                        let idx = rows.binary_search(&r).unwrap();
                        ScanPeaks::AoS(read[idx].as_slice())
                    },
                    &factor,
                    10.0,
                    &model,
                    &mut ref_bufs,
                )
            })
            .collect();
        assert!(!ref_anchors.is_empty());
        assert_vec_bits_eq(&deconv.anchors.1, &ref_anchors, "streamed anchors vs ref");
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
                library: None,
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

    /// A sweep as coarse as a method of stepped windows (a 9.8 m/z ZT Scan method steps
    /// 1.9638 m/z) is read when its windows overlap, and refused when they abut: the step is
    /// not what tells the two apart.
    #[test]
    fn a_coarse_sweep_is_read_and_abutting_windows_are_refused() {
        use mumdia_io::table::{write_table, Col};
        let dir = std::env::temp_dir().join(format!("mumdia_q1cal_coarse_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (step, n) = (1.9638, 60usize);
        let write = |name: &str, hw: f64| -> String {
            let p = dir.join(name).to_string_lossy().to_string();
            let wt: Vec<f64> = (0..2 * n).map(|i| 400.0 + step * (i % n) as f64).collect();
            write_table(
                &p,
                vec![
                    Col::U32("scan_index".into(), (0..2 * n as u32).collect()),
                    Col::F64("window_lower".into(), wt.iter().map(|t| t - hw).collect()),
                    Col::F64("window_upper".into(), wt.iter().map(|t| t + hw).collect()),
                    Col::F64("window_target".into(), wt),
                ],
            )
            .unwrap();
            p
        };
        let sweep = read_sweep(&write("sliding.parquet", 4.9)).unwrap();
        assert!(
            (sweep.step_mz - step).abs() < 1e-6,
            "step {}",
            sweep.step_mz
        );
        assert!(
            (sweep.half_width - 4.9).abs() < 1e-6,
            "h {}",
            sweep.half_width
        );
        assert_eq!(sweep.cycle_start, vec![0, n, 2 * n]);
        let e = read_sweep(&write("stepped.parquet", 0.5 * step))
            .err()
            .unwrap();
        assert!(e.to_string().contains("times as wide as the step"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn assert_vec_bits_eq(got: &[f64], want: &[f64], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{ctx}: index {i}: {a} vs {b}");
        }
    }

    fn write_fresh_cal(path: &str) {
        mumdia_io::json::write_json(path, &json!({"method": "loess"})).unwrap();
    }

    /// Copy `fx.seed` and `fx.frags` and append 20 decoy seed PSMs whose fragments match real
    /// peaks inside cycle 6 so `q1dec::learn_tolerance` takes the `"anchor_minus_decoy"` branch.
    fn write_seed_and_frags_with_decoys(fx: &Fixture, tag: &str) -> (String, String) {
        use mumdia_io::table::{write_table, Col};
        let st = TableFile::open(&fx.seed).unwrap();
        let mut scid = st.u32("candidate_id").unwrap();
        let mut slabel = st.str("label").unwrap();
        let mut sq = st.f64("spectrum_q").unwrap();
        let mut spm = st.f64("precursor_mz").unwrap();
        let mut sz = st.i32("charge").unwrap();
        let mut srt = st.f64("observed_rt").unwrap();
        let mut sscan = st.u32("scan_index").unwrap();
        let mut sscore = st.f64("score").unwrap();

        let ft = TableFile::open(&fx.frags).unwrap();
        let mut fcid = ft.u32("candidate_id").unwrap();
        let mut fmz = ft.f64("mz").unwrap();
        let mut fpi = ft.f32("predicted_intensity").unwrap();
        let mut fname = ft.str("name").unwrap();

        for i in 0..20usize {
            let y3_pos = (0..fcid.len())
                .find(|&r| fcid[r] == i as u32 && fname[r] == "y3")
                .unwrap();
            let decoy_cid = (2 * N_PREC + i) as u32;
            let pm_d = (spm[i] + 1.4).clamp(405.0, 485.0);
            let k = (((pm_d - 400.0) / STEP).round() as usize).min(N_STEPS - 1);
            scid.push(decoy_cid);
            slabel.push("decoy".to_string());
            sq.push(0.2);
            spm.push(pm_d);
            sz.push(2);
            srt.push(6.0);
            sscan.push((6 * N_STEPS + k) as u32);
            sscore.push(0.5);

            fcid.push(decoy_cid);
            fmz.push(fmz[y3_pos]);
            fpi.push(1.0);
            fname.push("y3".to_string());
        }

        let seed_path = fx.path(&format!("seed_{tag}.parquet"));
        let frags_path = fx.path(&format!("frags_{tag}.parquet"));
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), scid),
                Col::Str("label".into(), slabel),
                Col::F64("spectrum_q".into(), sq),
                Col::F64("precursor_mz".into(), spm),
                Col::I32("charge".into(), sz),
                Col::F64("observed_rt".into(), srt),
                Col::U32("scan_index".into(), sscan),
                Col::F64("score".into(), sscore),
            ],
        )
        .unwrap();
        write_table(
            &frags_path,
            vec![
                Col::U32("candidate_id".into(), fcid),
                Col::F64("mz".into(), fmz),
                Col::F32("predicted_intensity".into(), fpi),
                Col::Str("name".into(), fname),
            ],
        )
        .unwrap();
        (seed_path, frags_path)
    }

    #[test]
    fn run_with_lent_ms2_matches_disk_bit_for_bit() {
        for (tag, for_extract) in [("v1", false), ("v3", true)] {
            let fx = Fixture::write(&format!("lent_{tag}"), 0.001, for_extract);
            let (seed, frags) = write_seed_and_frags_with_decoys(&fx, tag);
            let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
            let cal_disk = fx.path(&format!("cal_disk_{tag}.json"));
            let cal_lent = fx.path(&format!("cal_lent_{tag}.json"));
            write_fresh_cal(&cal_disk);
            write_fresh_cal(&cal_lent);
            run_with_lent_ms2(
                Q1CalParams {
                    seed_psms: &seed,
                    ms2: &fx.ms2,
                    library_fragments: &frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_disk,
                    fragment_decision: true,
                    deconvolution: true,
                },
                None,
            )
            .unwrap();
            run_with_lent_ms2(
                Q1CalParams {
                    seed_psms: &seed,
                    ms2: &fx.ms2,
                    library_fragments: &frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_lent,
                    fragment_decision: true,
                    deconvolution: true,
                },
                Some(&scans),
            )
            .unwrap();
            assert_eq!(
                std::fs::read(&cal_disk).unwrap(),
                std::fs::read(&cal_lent).unwrap(),
                "{tag}: cal.json bytes differ between disk and lent MS2"
            );
            let cal: serde_json::Value = mumdia_io::json::read_json(&cal_disk).unwrap();
            let q = &cal["q1_calibration"];
            assert_eq!(q["status"], "fitted", "{tag}: {q}");
            assert_eq!(
                q["deconvolution"]["rule"], "anchor_minus_decoy",
                "{tag}: {q}"
            );
            assert!(
                q["fragment_decision"]["tolerances"].is_object(),
                "{tag}: {q}"
            );
        }

        let fx = Fixture::write("lent_blank", 0.5, false);
        let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
        let cal_disk = fx.path("cal_blank_disk.json");
        let cal_lent = fx.path("cal_blank_lent.json");
        write_fresh_cal(&cal_disk);
        write_fresh_cal(&cal_lent);
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &fx.seed,
                ms2: &fx.ms2,
                library_fragments: &fx.frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_disk,
                fragment_decision: true,
                deconvolution: true,
            },
            None,
        )
        .unwrap();
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &fx.seed,
                ms2: &fx.ms2,
                library_fragments: &fx.frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_lent,
                fragment_decision: true,
                deconvolution: true,
            },
            Some(&scans),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&cal_disk).unwrap(),
            std::fs::read(&cal_lent).unwrap(),
            "blank run: cal.json bytes differ between disk and lent MS2"
        );
        let cal: serde_json::Value = mumdia_io::json::read_json(&cal_disk).unwrap();
        assert_eq!(cal["q1_calibration"]["status"], "nominal");
    }

    #[test]
    fn lent_ms2_rt_reordered_and_gapped_scans_match_disk_bit_for_bit() {
        use mumdia_io::table::{write_table, Col};
        let fx = Fixture::write("lent_gap", 0.001, true);
        let (seed_src, frags) = write_seed_and_frags_with_decoys(&fx, "gap");

        let mt = TableFile::open(&fx.ms2).unwrap();
        let wt = mt.f64("window_target").unwrap();
        let wl = mt.f64("window_lower").unwrap();
        let wu = mt.f64("window_upper").unwrap();
        let mzs = mt.list_f32("mz").unwrap();
        let ints = mt.list_f32("intensity").unwrap();
        let qc = mt.u32("q1_cycle").unwrap();
        let qs = mt.u32("q1_step").unwrap();
        let nrows = wt.len();
        let gapped_si: Vec<u32> = (0..nrows as u32).map(|r| 10 + 2 * r).collect();
        let rt: Vec<f64> = (0..nrows)
            .map(|r| {
                let c = qc[r] as usize;
                let k = qs[r] as usize;
                (((N_CYCLES - 1 - c) / 2) * 2) as f64 + 0.001 * (N_STEPS - 1 - k) as f64
            })
            .collect();
        let ms2_gap = fx.path("ms2_gap.parquet");
        write_table(
            &ms2_gap,
            vec![
                Col::U32("scan_index".into(), gapped_si),
                Col::F64("rt_seconds".into(), rt),
                Col::F64("window_target".into(), wt),
                Col::F64("window_lower".into(), wl),
                Col::F64("window_upper".into(), wu),
                Col::LargeListF32("mz".into(), mzs),
                Col::LargeListF32("intensity".into(), ints),
                Col::U32("q1_cycle".into(), qc),
                Col::U32("q1_step".into(), qs),
            ],
        )
        .unwrap();

        let st = TableFile::open(&seed_src).unwrap();
        let orig_scan = st.u32("scan_index").unwrap();
        let seed_gap = fx.path("seed_gap.parquet");
        write_table(
            &seed_gap,
            vec![
                Col::U32("candidate_id".into(), st.u32("candidate_id").unwrap()),
                Col::Str("label".into(), st.str("label").unwrap()),
                Col::F64("spectrum_q".into(), st.f64("spectrum_q").unwrap()),
                Col::F64("precursor_mz".into(), st.f64("precursor_mz").unwrap()),
                Col::I32("charge".into(), st.i32("charge").unwrap()),
                Col::F64("observed_rt".into(), st.f64("observed_rt").unwrap()),
                Col::U32(
                    "scan_index".into(),
                    orig_scan.into_iter().map(|r| 10 + 2 * r).collect(),
                ),
                Col::F64("score".into(), st.f64("score").unwrap()),
            ],
        )
        .unwrap();

        let sweep = read_sweep(&ms2_gap).unwrap();
        let scans = crate::spectra::load_ms2(&ms2_gap).unwrap();
        assert!(
            scans
                .iter()
                .enumerate()
                .any(|(i, s)| s.scan_index != sweep.scan_index[i]),
            "expected RT-sorted load_ms2 to differ from Parquet file order"
        );
        let rev_scans: Vec<Ms2Scan> = scans.iter().rev().cloned().collect();

        let cal_disk = fx.path("cal_gap_disk.json");
        let cal_rt = fx.path("cal_gap_rt.json");
        let cal_rev = fx.path("cal_gap_rev.json");
        for p in [&cal_disk, &cal_rt, &cal_rev] {
            write_fresh_cal(p);
        }
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &seed_gap,
                ms2: &ms2_gap,
                library_fragments: &frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_disk,
                fragment_decision: true,
                deconvolution: true,
            },
            None,
        )
        .unwrap();
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &seed_gap,
                ms2: &ms2_gap,
                library_fragments: &frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_rt,
                fragment_decision: true,
                deconvolution: true,
            },
            Some(&scans),
        )
        .unwrap();
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &seed_gap,
                ms2: &ms2_gap,
                library_fragments: &frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_rev,
                fragment_decision: true,
                deconvolution: true,
            },
            Some(&rev_scans),
        )
        .unwrap();
        let disk_bytes = std::fs::read(&cal_disk).unwrap();
        assert_eq!(disk_bytes, std::fs::read(&cal_rt).unwrap());
        assert_eq!(disk_bytes, std::fs::read(&cal_rev).unwrap());

        assert!(
            map_lent_rows(&sweep, Ms2View::Scans(&scans[..scans.len() - 1]), &ms2_gap).is_err()
        );
        let mut missing = scans.clone();
        missing[0].scan_index = 999_999;
        assert!(map_lent_rows(&sweep, Ms2View::Scans(&missing), &ms2_gap).is_err());
        let mut dup = scans.clone();
        dup[1].scan_index = dup[0].scan_index;
        assert!(map_lent_rows(&sweep, Ms2View::Scans(&dup), &ms2_gap).is_err());
        let mut bad_target = scans.clone();
        bad_target[0].window.target_mz += 1.0;
        assert!(map_lent_rows(&sweep, Ms2View::Scans(&bad_target), &ms2_gap).is_err());
        let mut with_im = scans.clone();
        with_im[0].im = Some(vec![0.8; with_im[0].peaks.len()]);
        assert!(map_lent_rows(&sweep, Ms2View::Scans(&with_im), &ms2_gap).is_err());
    }

    #[test]
    fn streamed_deconvolution_spans_multi_row_group_and_part_boundaries() {
        use mumdia_io::table::{Col, TableWriter};
        let fx = Fixture::write("stream_bound", 0.001, true);
        let mt = TableFile::open(&fx.ms2).unwrap();
        let si_all = mt.u32("scan_index").unwrap();
        let rt_all = mt.f64("rt_seconds").unwrap();
        let wt_all = mt.f64("window_target").unwrap();
        let wl_all = mt.f64("window_lower").unwrap();
        let wu_all = mt.f64("window_upper").unwrap();
        let mzs_all = mt.list_f32("mz").unwrap();
        let ints_all = mt.list_f32("intensity").unwrap();
        let qc_all = mt.u32("q1_cycle").unwrap();
        let qs_all = mt.u32("q1_step").unwrap();

        // Omit one step inside active cycle 6 so `cell == u32::MAX` is exercised.
        let keep: Vec<usize> = (0..si_all.len())
            .filter(|&r| !(qc_all[r] == 6 && qs_all[r] == 30))
            .collect();
        let ms2_rg = fx.path("ms2_rg50.parquet");
        let mut w = TableWriter::new(&ms2_rg).with_row_group_rows(50);
        for chunk in keep.chunks(50) {
            w.write_cols(vec![
                Col::U32(
                    "scan_index".into(),
                    chunk.iter().map(|&r| si_all[r]).collect(),
                ),
                Col::F64(
                    "rt_seconds".into(),
                    chunk.iter().map(|&r| rt_all[r]).collect(),
                ),
                Col::F64(
                    "window_target".into(),
                    chunk.iter().map(|&r| wt_all[r]).collect(),
                ),
                Col::F64(
                    "window_lower".into(),
                    chunk.iter().map(|&r| wl_all[r]).collect(),
                ),
                Col::F64(
                    "window_upper".into(),
                    chunk.iter().map(|&r| wu_all[r]).collect(),
                ),
                Col::LargeListF32(
                    "mz".into(),
                    chunk.iter().map(|&r| mzs_all[r].clone()).collect(),
                ),
                Col::LargeListF32(
                    "intensity".into(),
                    chunk.iter().map(|&r| ints_all[r].clone()).collect(),
                ),
                Col::U32(
                    "q1_cycle".into(),
                    chunk.iter().map(|&r| qc_all[r]).collect(),
                ),
                Col::U32("q1_step".into(), chunk.iter().map(|&r| qs_all[r]).collect()),
            ])
            .unwrap();
        }
        w.close().unwrap();

        let sweep = read_sweep(&ms2_rg).unwrap();
        let cell = cells(&sweep);
        assert_eq!(cell[6 * N_STEPS + 30], u32::MAX);

        let st = TableFile::open(&fx.seed).unwrap();
        let orig_pm = st.f64("precursor_mz").unwrap();
        let cids: Vec<u32> = (0..120u32).collect();
        let all_frags = read_all_fragments(&fx.frags, &cids).unwrap();
        let anchors: Vec<Anchor> = (0..120usize)
            .map(|i| {
                let pm = orig_pm[i];
                let c0 = if (421.0..425.0).contains(&pm) {
                    6
                } else {
                    (i % N_CYCLES) as u32
                };
                Anchor {
                    cid: i as u32,
                    pm,
                    z: 2,
                    rt: 6.0,
                    c0,
                }
            })
            .collect();
        let decoys: Vec<Anchor> = (0..36usize)
            .map(|i| Anchor {
                cid: i as u32,
                pm: orig_pm[i] + 1.0,
                z: 2,
                rt: 6.0,
                c0: (i % N_CYCLES) as u32,
            })
            .collect();
        let params = Q1CalParams {
            seed_psms: &fx.seed,
            ms2: &ms2_rg,
            library_fragments: &fx.frags,
            mass_cal: None,
            q_max: 0.01,
            frag_tol_fallback_ppm: 10.0,
            out_cal: &fx.cal,
            fragment_decision: false,
            deconvolution: false,
        };
        let nom = nominal(&sweep, anchors.len(), 0, &params);
        let model = q1frag::model_from_calibration(&nom, false).unwrap();
        let factor = |_: f64| 1.0;

        let mut rows = Vec::new();
        let a_plan =
            deconvolution_plan(&sweep, &cell, &anchors, &all_frags, &model, Some(&mut rows));
        let d_plan = deconvolution_plan(
            &sweep,
            &cell,
            &decoys,
            &all_frags[..decoys.len()],
            &model,
            Some(&mut rows),
        );
        assert!(
            a_plan
                .psms
                .iter()
                .zip(&a_plan.specs)
                .any(|(a, &(s0, s1))| a.c0 == 6 && (s0..s1).contains(&30)),
            "expected at least one cycle-6 anchor to span the missing step 30"
        );
        rows.sort_unstable();
        rows.dedup();
        let (_, requests, targets) = decision_plan(
            &sweep,
            &cell,
            &anchors[..20],
            &all_frags[..20],
            &factor,
            &model,
        );
        let job = DeconvJob::new(
            &sweep, &cell, &a_plan, &d_plan, &rows, &factor, 10.0, &model,
        );

        let ref_peaks = crate::spectra::read_ms2_rows(&ms2_rg, &rows).unwrap();
        let step = q1dec::grid_step(&sweep.step_target);
        let n_steps = sweep.step_target.len();
        let eval_ref = |plan: &DeconvPlan<'_>| -> Vec<f64> {
            let mut bufs = DeconvPsmBufs::default();
            plan.psms
                .iter()
                .zip(&plan.specs)
                .zip(&plan.frags)
                .flat_map(|((a, &spec), &fs)| {
                    eval_deconv_psm(
                        &sweep,
                        &cell,
                        n_steps,
                        step,
                        a,
                        spec,
                        fs,
                        |r| {
                            let idx = rows.binary_search(&r).unwrap();
                            ScanPeaks::AoS(ref_peaks[idx].as_slice())
                        },
                        &factor,
                        10.0,
                        &model,
                        &mut bufs,
                    )
                })
                .collect()
        };
        let ref_a = eval_ref(&a_plan);
        let ref_d = eval_ref(&d_plan);
        assert!(!ref_a.is_empty() && !ref_d.is_empty());

        let scans = crate::spectra::load_ms2(&ms2_rg).unwrap();
        let row_to_scan = map_lent_rows(&sweep, Ms2View::Scans(&scans), &ms2_rg).unwrap();
        let lent = LentMs2 {
            scans: Ms2View::Scans(&scans),
            row_to_scan: &row_to_scan,
        };
        let lent_matches = gather_matches_lent(lent, &requests, &targets, 10.0);
        let lent_a =
            deconvolution_offsets_lent(&sweep, &cell, &a_plan, lent, &factor, 10.0, &model);
        let lent_d =
            deconvolution_offsets_lent(&sweep, &cell, &d_plan, lent, &factor, 10.0, &model);
        assert_vec_bits_eq(&lent_a.1, &ref_a, "lent anchors vs ref");
        assert_vec_bits_eq(&lent_d.1, &ref_d, "lent decoys vs ref");

        for (max_parts, batch_rows) in [(1usize, 1024usize), (4, 17), (8, 13)] {
            let res = gather_disk_with(
                &ms2_rg,
                &requests,
                &targets,
                10.0,
                Some(&job),
                max_parts,
                batch_rows,
            )
            .unwrap();
            assert_eq!(
                res.matches, lent_matches,
                "parts={max_parts} batch={batch_rows}"
            );
            let off = res.deconv.unwrap();
            assert_eq!(off.anchors.0, a_plan.psms.len());
            assert_eq!(off.decoys.0, d_plan.psms.len());
            assert_vec_bits_eq(
                &off.anchors.1,
                &ref_a,
                &format!("anchors parts={max_parts} batch={batch_rows}"),
            );
            assert_vec_bits_eq(
                &off.decoys.1,
                &ref_d,
                &format!("decoys parts={max_parts} batch={batch_rows}"),
            );
            if max_parts > 1 {
                assert!(
                    res.boundary_cycles > 0,
                    "expected boundary cycles for max_parts={max_parts}"
                );
            }
        }
    }

    #[test]
    fn decoder_caps_dynamic_batch_rows_and_peak_budget_stay_bounded() {
        for ((threads, chains), want) in [
            ((1usize, 1usize), 1usize),
            ((4, 1), 4),
            ((64, 1), 8),
            ((128, 1), 8),
            ((16, 4), 2),
            ((16, 8), 1),
            ((16, 16), 1),
        ] {
            let got = decode_parts_for(threads, chains);
            assert_eq!(got, want, "threads={threads} chains={chains}");
            assert!(
                (1..=(DECODE_PARTS_MAX / chains).max(1)).contains(&got),
                "got={got} chains={chains}"
            );
        }

        assert_eq!(dynamic_batch_rows(400, 8, 1), 1024);
        assert_eq!(dynamic_batch_rows(28_000, 8, 1), 299);
        let ultra = dynamic_batch_rows(400_000, 8, 1);
        assert!((16..=20).contains(&ultra), "ultra={ultra}");
        assert_eq!(dynamic_batch_rows(1_000_000, 8, 1), 16);
        assert_eq!(dynamic_batch_rows(0, 8, 1), 1024);
        assert_eq!(dynamic_batch_rows(28_000, 8, 2), 149);

        assert_eq!(deconv_max_parts(8, 1, 200, 40_000), 8);
        assert_eq!(deconv_max_parts(8, 1, 0, 40_000), 8);
        assert_eq!(deconv_max_parts(8, 1, 200, 0), 8);
        for chains in [1usize, 2, 4] {
            let budget = (DECONV_PEAK_BUDGET_BYTES / chains).max(64 << 20);
            for (max_wanted, bpr) in [(500usize, 100_000usize), (1000, 200_000), (200, 40_000)] {
                let parts = deconv_max_parts(8, chains, max_wanted, bpr);
                assert!((1..=8).contains(&parts));
                if parts > 1 {
                    assert!(
                        2 * max_wanted * bpr * parts <= budget,
                        "chains={chains} wanted={max_wanted} bpr={bpr} parts={parts} budget={budget}"
                    );
                }
            }
        }
        assert_eq!(deconv_max_parts(8, 1, 500, 100_000), 2);

        let fx = Fixture::write("footer_est", 0.001, true);
        let est = ms2_peak_bytes_estimate(&fx.ms2).unwrap();
        assert!(est.max_rg_bytes_per_row > 16, "{est:?}");
        assert!(
            est.avg_peak_bytes_per_row > std::mem::size_of::<Vec<Peak>>(),
            "{est:?}"
        );
        let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
        let total_peaks: usize = scans.iter().map(|s| s.peaks.len()).sum();
        let exact_avg = total_peaks * std::mem::size_of::<Peak>() / scans.len()
            + std::mem::size_of::<Vec<Peak>>();
        assert!(
            est.avg_peak_bytes_per_row >= exact_avg,
            "est={est:?} exact_avg={exact_avg}"
        );
    }

    #[test]
    fn single_flag_and_empty_plan_modes_match_lent_vs_disk() {
        use mumdia_io::table::{write_table, Col};
        let fx = Fixture::write("flags", 0.001, true);
        let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
        assert!(read_all_fragments(&fx.frags, &[]).unwrap().is_empty());

        for (fd, dec) in [(false, false), (true, false), (false, true), (true, true)] {
            let cal_disk = fx.path(&format!("cal_d_{fd}_{dec}.json"));
            let cal_lent = fx.path(&format!("cal_l_{fd}_{dec}.json"));
            write_fresh_cal(&cal_disk);
            write_fresh_cal(&cal_lent);
            run_with_lent_ms2(
                Q1CalParams {
                    seed_psms: &fx.seed,
                    ms2: &fx.ms2,
                    library_fragments: &fx.frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_disk,
                    fragment_decision: fd,
                    deconvolution: dec,
                },
                None,
            )
            .unwrap();
            run_with_lent_ms2(
                Q1CalParams {
                    seed_psms: &fx.seed,
                    ms2: &fx.ms2,
                    library_fragments: &fx.frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_lent,
                    fragment_decision: fd,
                    deconvolution: dec,
                },
                Some(&scans),
            )
            .unwrap();
            assert_eq!(
                std::fs::read(&cal_disk).unwrap(),
                std::fs::read(&cal_lent).unwrap(),
                "flags ({fd}, {dec}): cal.json mismatch"
            );
        }

        // Anchor with 0 library fragments + 0 decoys.
        let st = TableFile::open(&fx.seed).unwrap();
        let mut scid = st.u32("candidate_id").unwrap();
        let mut slabel = st.str("label").unwrap();
        let mut sq = st.f64("spectrum_q").unwrap();
        let mut spm = st.f64("precursor_mz").unwrap();
        let mut sz = st.i32("charge").unwrap();
        let mut srt = st.f64("observed_rt").unwrap();
        let mut sscan = st.u32("scan_index").unwrap();
        let mut sscore = st.f64("score").unwrap();
        scid.push((2 * N_PREC + 99) as u32);
        slabel.push("target".to_string());
        sq.push(0.001);
        spm.push(440.0);
        sz.push(2);
        srt.push(6.0);
        sscan.push((6 * N_STEPS + 52) as u32);
        sscore.push(1.0);
        let seed_empty_frag = fx.path("seed_empty_frag.parquet");
        write_table(
            &seed_empty_frag,
            vec![
                Col::U32("candidate_id".into(), scid),
                Col::Str("label".into(), slabel),
                Col::F64("spectrum_q".into(), sq),
                Col::F64("precursor_mz".into(), spm),
                Col::I32("charge".into(), sz),
                Col::F64("observed_rt".into(), srt),
                Col::U32("scan_index".into(), sscan),
                Col::F64("score".into(), sscore),
            ],
        )
        .unwrap();
        let cal_disk = fx.path("cal_empty_d.json");
        let cal_lent = fx.path("cal_empty_l.json");
        write_fresh_cal(&cal_disk);
        write_fresh_cal(&cal_lent);
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &seed_empty_frag,
                ms2: &fx.ms2,
                library_fragments: &fx.frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_disk,
                fragment_decision: true,
                deconvolution: true,
            },
            None,
        )
        .unwrap();
        run_with_lent_ms2(
            Q1CalParams {
                seed_psms: &seed_empty_frag,
                ms2: &fx.ms2,
                library_fragments: &fx.frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_lent,
                fragment_decision: true,
                deconvolution: true,
            },
            Some(&scans),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&cal_disk).unwrap(),
            std::fs::read(&cal_lent).unwrap(),
            "empty-fragment anchor + zero decoys: cal.json mismatch"
        );
    }

    #[test]
    fn run_with_lent_ms2_run_matches_lent_scans_and_disk_bit_for_bit() {
        use mumdia_io::table::{write_table, Col};

        fn assert_matches(
            tag: &str,
            fx: &Fixture,
            seed: &str,
            ms2: &str,
            frags: &str,
            scans: &[Ms2Scan],
            ms2_run: &Ms2Run,
        ) {
            let cal_disk = fx.path(&format!("cal_{tag}_disk.json"));
            let cal_scans = fx.path(&format!("cal_{tag}_scans.json"));
            let cal_run = fx.path(&format!("cal_{tag}_run.json"));
            for p in [&cal_disk, &cal_scans, &cal_run] {
                write_fresh_cal(p);
            }
            run(Q1CalParams {
                seed_psms: seed,
                ms2,
                library_fragments: frags,
                mass_cal: None,
                q_max: 0.01,
                frag_tol_fallback_ppm: 10.0,
                out_cal: &cal_disk,
                fragment_decision: true,
                deconvolution: true,
            })
            .unwrap();
            run_with_lent_ms2(
                Q1CalParams {
                    seed_psms: seed,
                    ms2,
                    library_fragments: frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_scans,
                    fragment_decision: true,
                    deconvolution: true,
                },
                Some(scans),
            )
            .unwrap();
            run_with_lent_ms2_run(
                Q1CalParams {
                    seed_psms: seed,
                    ms2,
                    library_fragments: frags,
                    mass_cal: None,
                    q_max: 0.01,
                    frag_tol_fallback_ppm: 10.0,
                    out_cal: &cal_run,
                    fragment_decision: true,
                    deconvolution: true,
                },
                Some(ms2_run),
            )
            .unwrap();
            let disk_bytes = std::fs::read(&cal_disk).unwrap();
            let scans_bytes = std::fs::read(&cal_scans).unwrap();
            let run_bytes = std::fs::read(&cal_run).unwrap();
            assert_eq!(
                disk_bytes, scans_bytes,
                "{tag}: cal.json differs between disk and lent Ms2Scan slice"
            );
            assert_eq!(
                disk_bytes, run_bytes,
                "{tag}: cal.json differs between disk and lent Ms2Run"
            );
            assert_eq!(
                scans_bytes, run_bytes,
                "{tag}: cal.json differs between lent Ms2Scan slice and lent Ms2Run"
            );
            let cal: serde_json::Value = mumdia_io::json::read_json(&cal_run).unwrap();
            let q = &cal["q1_calibration"];
            assert_eq!(q["status"], "fitted", "{tag}: {q}");
            assert_eq!(
                q["deconvolution"]["rule"], "anchor_minus_decoy",
                "{tag}: {q}"
            );
            assert!(
                q["fragment_decision"]["tolerances"].is_object(),
                "{tag}: {q}"
            );
        }

        // File-order run (exercises `map_lent_rows` fast path).
        let fx = Fixture::write("lent_run", 0.001, true);
        let (seed, frags) = write_seed_and_frags_with_decoys(&fx, "run");
        let sweep = read_sweep(&fx.ms2).unwrap();
        let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
        assert!(
            scans
                .iter()
                .zip(&sweep.scan_index)
                .all(|(s, &idx)| s.scan_index == idx),
            "expected file-order fixture to stay in Parquet row order"
        );
        let ms2_run = Ms2Run::from_scans(&scans);
        assert_matches("file", &fx, &seed, &fx.ms2, &frags, &scans, &ms2_run);

        // RT-permuted and gapped run (exercises `map_lent_rows` general path).
        let mt = TableFile::open(&fx.ms2).unwrap();
        let wt = mt.f64("window_target").unwrap();
        let wl = mt.f64("window_lower").unwrap();
        let wu = mt.f64("window_upper").unwrap();
        let mzs = mt.list_f32("mz").unwrap();
        let ints = mt.list_f32("intensity").unwrap();
        let qc = mt.u32("q1_cycle").unwrap();
        let qs = mt.u32("q1_step").unwrap();
        let nrows = wt.len();
        let gapped_si: Vec<u32> = (0..nrows as u32).map(|r| 10 + 2 * r).collect();
        let rt: Vec<f64> = (0..nrows)
            .map(|r| {
                let c = qc[r] as usize;
                let k = qs[r] as usize;
                (((N_CYCLES - 1 - c) / 2) * 2) as f64 + 0.001 * (N_STEPS - 1 - k) as f64
            })
            .collect();
        let ms2_gap = fx.path("ms2_run_gap.parquet");
        write_table(
            &ms2_gap,
            vec![
                Col::U32("scan_index".into(), gapped_si),
                Col::F64("rt_seconds".into(), rt),
                Col::F64("window_target".into(), wt),
                Col::F64("window_lower".into(), wl),
                Col::F64("window_upper".into(), wu),
                Col::LargeListF32("mz".into(), mzs),
                Col::LargeListF32("intensity".into(), ints),
                Col::U32("q1_cycle".into(), qc),
                Col::U32("q1_step".into(), qs),
            ],
        )
        .unwrap();

        let st = TableFile::open(&seed).unwrap();
        let orig_scan = st.u32("scan_index").unwrap();
        let seed_gap = fx.path("seed_run_gap.parquet");
        write_table(
            &seed_gap,
            vec![
                Col::U32("candidate_id".into(), st.u32("candidate_id").unwrap()),
                Col::Str("label".into(), st.str("label").unwrap()),
                Col::F64("spectrum_q".into(), st.f64("spectrum_q").unwrap()),
                Col::F64("precursor_mz".into(), st.f64("precursor_mz").unwrap()),
                Col::I32("charge".into(), st.i32("charge").unwrap()),
                Col::F64("observed_rt".into(), st.f64("observed_rt").unwrap()),
                Col::U32(
                    "scan_index".into(),
                    orig_scan.into_iter().map(|r| 10 + 2 * r).collect(),
                ),
                Col::F64("score".into(), st.f64("score").unwrap()),
            ],
        )
        .unwrap();

        let sweep_gap = read_sweep(&ms2_gap).unwrap();
        let scans_gap = crate::spectra::load_ms2(&ms2_gap).unwrap();
        assert!(
            scans_gap
                .iter()
                .zip(&sweep_gap.scan_index)
                .any(|(s, &idx)| s.scan_index != idx),
            "expected RT-sorted load_ms2 to differ from Parquet file order"
        );
        let run_gap = Ms2Run::from_scans(&scans_gap);
        assert_matches(
            "perm", &fx, &seed_gap, &ms2_gap, &frags, &scans_gap, &run_gap,
        );

        let short_run = Ms2Run::from_scans(&scans_gap[..scans_gap.len() - 1]);
        assert!(map_lent_rows(&sweep_gap, Ms2View::Run(&short_run), &ms2_gap).is_err());
        let mut with_im = scans_gap.clone();
        with_im[0].im = Some(vec![0.8; with_im[0].peaks.len()]);
        let run_with_im = Ms2Run::from_scans(&with_im);
        assert!(map_lent_rows(&sweep_gap, Ms2View::Run(&run_with_im), &ms2_gap).is_err());
    }

    #[test]
    fn read_all_fragments_prunes_rgs_handles_sparse_u32_max_dict_and_plain() {
        use mumdia_io::table::{Col, TableWriter};
        let fx = Fixture::write("frag_prune", 0.001, false);

        // Verify CidSlotMap against a naive linear lookup on duplicate, 0, boundary, and u32::MAX keys.
        let sample_cids = vec![150u32, 0, 150, u32::MAX, 42, u32::MAX - 1, 0, 42];
        let (slot_map, again) = CidSlotMap::build(&sample_cids).unwrap();
        let mut expected_again = Vec::new();
        for (i, &c) in sample_cids.iter().enumerate() {
            let first = sample_cids.iter().position(|&x| x == c).unwrap();
            if first != i {
                expected_again.push((i, first as u32));
            }
        }
        assert_eq!(again, expected_again);
        for probe in [
            0u32,
            1,
            41,
            42,
            150,
            151,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ] {
            let want = sample_cids
                .iter()
                .position(|&x| x == probe)
                .map_or(u32::MAX, |p| p as u32);
            assert_eq!(slot_map.get(probe), want, "probe={probe}");
        }

        // 4 row groups x 20 rows:
        // RG 0: unwanted 10..19 (pruned by footer row_group_stats).
        // RG 1: [100, 200] brackets wanted 150 with zero actual rows (skipped by candidate_id-first).
        // RG 2: matches for 150 and u32::MAX plus unwanted 500.
        // RG 3: matches for 0 and u32::MAX (verifies multi-RG ordering and cid == 0).
        let lib_path = fx.path("lib_rgs.parquet");
        let mut w = TableWriter::new(&lib_path).with_row_group_rows(20);
        // RG 0
        w.write_cols(vec![
            Col::U32("candidate_id".into(), (10..30).collect()),
            Col::F64("mz".into(), (0..20).map(|i| 100.0 + i as f64).collect()),
            Col::F64("predicted_intensity".into(), vec![0.5; 20]),
            Col::Str("name".into(), vec!["y1".to_string(); 20]),
        ])
        .unwrap();
        // RG 1
        let rg1_cids: Vec<u32> = (0..20).map(|i| if i < 10 { 100 } else { 200 }).collect();
        w.write_cols(vec![
            Col::U32("candidate_id".into(), rg1_cids),
            Col::F64("mz".into(), vec![200.0; 20]),
            Col::F64("predicted_intensity".into(), vec![0.2; 20]),
            Col::Str("name".into(), vec!["y2".to_string(); 20]),
        ])
        .unwrap();
        // RG 2
        let mut rg2_cids = vec![500u32; 20];
        let mut rg2_mz = vec![999.0f64; 20];
        let mut rg2_pi = vec![0.01f64; 20];
        let mut rg2_name = vec!["b1".to_string(); 20];
        let rg2_entries = [
            (2usize, 150u32, 301.0f64, 0.9f64, "y7^2"),
            (5, 150, 302.0, 0.8, "b3^3"),
            (8, 150, 303.0, 0.7, "y4"),
            (11, 150, 304.0, 0.6, "y5^0"),
            (14, u32::MAX, 401.0, 0.5, "y6^2"),
            (17, u32::MAX, 402.0, 0.4, "b2"),
        ];
        for (pos, cid, mz, pi, name) in rg2_entries {
            rg2_cids[pos] = cid;
            rg2_mz[pos] = mz;
            rg2_pi[pos] = pi;
            rg2_name[pos] = name.to_string();
        }
        w.write_cols(vec![
            Col::U32("candidate_id".into(), rg2_cids),
            Col::F64("mz".into(), rg2_mz),
            Col::F64("predicted_intensity".into(), rg2_pi),
            Col::Str("name".into(), rg2_name),
        ])
        .unwrap();
        // RG 3
        let mut rg3_cids = vec![700u32; 20];
        let mut rg3_mz = vec![888.0f64; 20];
        let mut rg3_pi = vec![0.05f64; 20];
        let mut rg3_name = vec!["y3".to_string(); 20];
        rg3_cids[3] = 0;
        rg3_mz[3] = 501.0;
        rg3_pi[3] = 0.3;
        rg3_name[3] = "b4^2".to_string();
        rg3_cids[12] = u32::MAX;
        rg3_mz[12] = 403.0;
        rg3_pi[12] = 0.25;
        rg3_name[12] = "y8".to_string();
        w.write_cols(vec![
            Col::U32("candidate_id".into(), rg3_cids),
            Col::F64("mz".into(), rg3_mz),
            Col::F64("predicted_intensity".into(), rg3_pi),
            Col::Str("name".into(), rg3_name),
        ])
        .unwrap();
        w.close().unwrap();

        let got = read_all_fragments(&lib_path, &[150, 0, 150, u32::MAX, 9999]).unwrap();
        assert_eq!(got.len(), 5);
        assert_eq!(
            got[0],
            vec![
                (301.0, 0.9, 2),
                (302.0, 0.8, 3),
                (303.0, 0.7, 1),
                (304.0, 0.6, 1),
            ]
        );
        assert_eq!(got[1], vec![(501.0, 0.3, 2)]);
        assert_eq!(got[2], got[0]);
        assert_eq!(
            got[3],
            vec![(401.0, 0.5, 2), (402.0, 0.4, 1), (403.0, 0.25, 1)]
        );
        assert!(got[4].is_empty());

        // f32 mz/predicted_intensity with nulls (-> NaN) and missing `name` column (-> z = 1).
        let f32_path = fx.path("lib_f32_noname.parquet");
        let mut wf = TableWriter::new(&f32_path).with_row_group_rows(4);
        wf.write_cols(vec![
            Col::U32("candidate_id".into(), vec![5, 5, 6, 6]),
            Col::OptF32(
                "mz".into(),
                vec![Some(100.5), None, Some(200.0), Some(201.0)],
            ),
            Col::OptF32(
                "predicted_intensity".into(),
                vec![Some(0.75), Some(0.25), None, Some(0.5)],
            ),
        ])
        .unwrap();
        wf.close().unwrap();
        let gf = read_all_fragments(&f32_path, &[5, 6]).unwrap();
        assert_eq!(gf[0].len(), 2);
        assert_eq!(gf[0][0], (100.5, 0.75, 1));
        assert!(gf[0][1].0.is_nan());
        assert_eq!(gf[0][1].1, 0.25);
        assert_eq!(gf[0][1].2, 1);
        assert_eq!(gf[1][0].0, 200.0);
        assert!(gf[1][0].1.is_nan());

        // Null `name` on a matching row must error; null `name` only on non-matching row is skipped.
        let null_name_path = fx.path("lib_null_name.parquet");
        let mut wn = TableWriter::new(&null_name_path).with_row_group_rows(4);
        wn.write_cols(vec![
            Col::U32("candidate_id".into(), vec![7, 8, 8, 9]),
            Col::F64("mz".into(), vec![100.0, 200.0, 201.0, 300.0]),
            Col::F64("predicted_intensity".into(), vec![0.5, 0.5, 0.5, 0.5]),
            Col::OptStr(
                "name".into(),
                vec![
                    Some("y1".into()),
                    None,
                    Some("y2^2".into()),
                    Some("y3".into()),
                ],
            ),
        ])
        .unwrap();
        wn.close().unwrap();
        assert!(read_all_fragments(&null_name_path, &[8]).is_err());
        let ok_nonmatch = read_all_fragments(&null_name_path, &[7, 9]).unwrap();
        assert_eq!(
            ok_nonmatch,
            vec![vec![(100.0, 0.5, 1)], vec![(300.0, 0.5, 1)]]
        );
    }

    /// Reference `Data::fit_offset` matching the pre-`ZTS-19` 2-pass `Loess::fit_robust` loop.
    fn fit_offset_legacy_ref(d: &Data, terms: &[Term], start: &Offset, h: f64, e: f64) -> Offset {
        let k = d.profiles.len().div_ceil(LOESS_PROFILES).max(1);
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
            let r = d.residuals_every(&|a, p| off.at(a, p), h, e, k);
            let rows: Vec<(usize, f64)> = r
                .iter()
                .enumerate()
                .filter_map(|(j, x)| x.map(|v| (j * k, v)))
                .collect();
            let at = |i: usize| -> (&Anchor, &Profile) {
                let p = &d.profiles[i];
                (&d.anchors[p.anchor as usize], p)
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

    #[test]
    fn fit_offset_single_term_skip_and_presorted_match_legacy_bits() {
        let fx = Fixture::write("fit_off_bits", 0.001, false);
        let sweep = read_sweep(&fx.ms2).unwrap();
        let anchors = read_anchors(&read_seed(&fx.seed).unwrap(), &sweep, 0.01);
        let cids: Vec<u32> = anchors.iter().map(|a| a.cid).collect();
        let all = read_all_fragments(&fx.frags, &cids).unwrap();
        let frags = strongest_fragments(&all);
        let factor = |_: f64| 1.0;
        let (step_t, profiles) =
            read_profiles(&fx.ms2, &sweep, None, &anchors, &frags, &factor, 10.0).unwrap();
        let d = Data {
            anchors: &anchors,
            step_t: &step_t,
            profiles: &profiles,
        };
        let empty = Data {
            anchors: &[],
            step_t: &[],
            profiles: &[],
        };
        let term_sets: &[&[Term]] = &[
            &[Term::PrecursorMz],
            &[Term::PrecursorMz, Term::FragmentMz],
            &[Term::PrecursorMz, Term::FragmentMz, Term::Rt],
        ];
        for (name, data) in [("fixture", &d), ("empty", &empty)] {
            let mut prev_got = Offset::default();
            let mut prev_want = Offset::default();
            for &terms in term_sets {
                let got = data.fit_offset(terms, &prev_got, HW, STEP);
                let want = fit_offset_legacy_ref(data, terms, &prev_want, HW, STEP);
                assert_eq!(got.terms.len(), want.terms.len(), "{name} {terms:?}");
                for ((gt, gg, gv), (wt, wg, wv)) in got.terms.iter().zip(&want.terms) {
                    assert_eq!(gt, wt, "{name} {terms:?}");
                    assert_vec_bits_eq(gg, wg, &format!("{name} {terms:?} grid {gt:?}"));
                    assert_vec_bits_eq(gv, wv, &format!("{name} {terms:?} offset {gt:?}"));
                }
                let sd_got = data.spread(&got, HW, STEP);
                let sd_want = data.spread(&want, HW, STEP);
                assert_eq!(sd_got.to_bits(), sd_want.to_bits(), "{name} {terms:?} sd");
                prev_got = got;
                prev_want = want;
            }
        }
    }

    /// Reference `eval_deconv_psm` using `q1dec::annotate_run_views` directly.
    #[allow(clippy::too_many_arguments)]
    fn eval_deconv_psm_ref<'a>(
        sweep: &Sweep,
        cell: &[u32],
        n_steps: usize,
        step: f64,
        a: &Anchor,
        (s0, s1): (usize, usize),
        fs: &[DecisionFrag],
        mut peaks_of: impl FnMut(u32) -> ScanPeaks<'a>,
        factor: &(dyn Fn(f64) -> f64 + Sync),
        tol_ppm: f64,
        model: &mumdia_core::config::Q1FragModel,
    ) -> Vec<f64> {
        let rr: Vec<u32> = (s0..s1)
            .map(|s| cell[a.c0 as usize * n_steps + s])
            .collect();
        let pk: Vec<ScanPeaks<'a>> = rr
            .iter()
            .map(|&r| {
                if r == u32::MAX {
                    ScanPeaks::AoS(&[])
                } else {
                    peaks_of(r)
                }
            })
            .collect();
        let t = &sweep.step_target[s0..s1];
        let off = q1dec::annotate_run_views(&pk, t, step, tol_ppm);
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
                if let Some(j) = pk[si].nearest_peak(target, tol_ppm) {
                    let cen = t[si] + off[si][j] as f64 / q1dec::UNITS_PER_STEP * step;
                    d.push((cen - c) / step);
                }
            }
        }
        d
    }

    #[test]
    fn eval_deconv_psm_on_demand_matches_annotate_run_views_ref_bits() {
        let fx = Fixture::write("deconv_ref_bits", 0.001, true);
        let (seed, frags_path) = write_seed_and_frags_with_decoys(&fx, "ref");
        let sweep = read_sweep(&fx.ms2).unwrap();
        let cell = cells(&sweep);
        let scans = crate::spectra::load_ms2(&fx.ms2).unwrap();
        let row_to_scan = map_lent_rows(&sweep, Ms2View::Scans(&scans), &fx.ms2).unwrap();
        let lent = LentMs2 {
            scans: Ms2View::Scans(&scans),
            row_to_scan: &row_to_scan,
        };
        let seed_data = read_seed(&seed).unwrap();
        let anchors = read_anchors(&seed_data, &sweep, 0.01);
        let decoys = read_decoys(&seed_data, &sweep, q1dec::LEARN_ANCHORS);
        let mut cids: Vec<u32> = anchors.iter().map(|a| a.cid).collect();
        cids.extend(decoys.iter().map(|a| a.cid));
        let all_frags = read_all_fragments(&frags_path, &cids).unwrap();
        let (a_frags, d_frags) = all_frags.split_at(anchors.len());
        let nom = nominal(&sweep, anchors.len(), 0, &fx.params());
        let model = q1frag::model_from_calibration(&nom, false).unwrap();
        let factor = |mz: f64| 1.0 + 1e-6 * (mz - 500.0);
        let mut rows = Vec::new();
        let a_plan = deconvolution_plan(&sweep, &cell, &anchors, a_frags, &model, Some(&mut rows));
        let d_plan = deconvolution_plan(&sweep, &cell, &decoys, d_frags, &model, Some(&mut rows));
        rows.sort_unstable();
        rows.dedup();
        let n_steps = sweep.step_target.len();
        let step = q1dec::grid_step(&sweep.step_target);

        let eval_ref_lent = |plan: &DeconvPlan<'_>| -> Vec<f64> {
            plan.psms
                .iter()
                .zip(&plan.specs)
                .zip(&plan.frags)
                .flat_map(|((a, &spec), &fs)| {
                    eval_deconv_psm_ref(
                        &sweep,
                        &cell,
                        n_steps,
                        step,
                        a,
                        spec,
                        fs,
                        |r| lent.peaks(r),
                        &factor,
                        10.0,
                        &model,
                    )
                })
                .collect()
        };
        let ref_a = eval_ref_lent(&a_plan);
        let ref_d = eval_ref_lent(&d_plan);
        let lent_a =
            deconvolution_offsets_lent(&sweep, &cell, &a_plan, lent, &factor, 10.0, &model);
        let lent_d =
            deconvolution_offsets_lent(&sweep, &cell, &d_plan, lent, &factor, 10.0, &model);
        assert_vec_bits_eq(&lent_a.1, &ref_a, "lent anchors vs annotate_run_views ref");
        assert_vec_bits_eq(&lent_d.1, &ref_d, "lent decoys vs annotate_run_views ref");

        // Also assert the disk `DeconvJob` path matches `eval_deconv_psm_ref` bit-for-bit.
        let job = DeconvJob::new(
            &sweep, &cell, &a_plan, &d_plan, &rows, &factor, 10.0, &model,
        );
        let disk_res = gather_disk_with(&fx.ms2, &[], &[], 10.0, Some(&job), 4, 17).unwrap();
        let disk_off = disk_res.deconv.unwrap();
        assert_vec_bits_eq(
            &disk_off.anchors.1,
            &ref_a,
            "disk anchors vs annotate_run_views ref",
        );
        assert_vec_bits_eq(
            &disk_off.decoys.1,
            &ref_d,
            "disk decoys vs annotate_run_views ref",
        );

        // Halo-truncation case: peak at s0 - 1 outside window [1..6) must NOT leak into centroids.
        let halo_step = 0.76;
        let prof = [100.0f32, 7.0, 4.0, 20.0, 30.0, 50.0];
        let step_target: Vec<f64> = (0..prof.len())
            .map(|s| 500.0 + s as f64 * halo_step)
            .collect();
        let halo_sweep = Sweep {
            scan_index: (0..prof.len() as u32).collect(),
            target: step_target.clone(),
            cycle_start: vec![0, prof.len()],
            row_cycle: vec![0; prof.len()],
            step_mz: halo_step,
            half_width: 2.5,
            recorded: true,
            step_target,
            row_step: (0..prof.len() as u32).collect(),
        };
        let halo_cell: Vec<u32> = (0..prof.len() as u32).collect();
        let halo_peaks: Vec<Vec<Peak>> = prof
            .iter()
            .map(|&inten| {
                vec![Peak {
                    mz: 450.0,
                    intensity: inten,
                }]
            })
            .collect();
        let halo_anchor = Anchor {
            cid: 0,
            pm: 502.5,
            z: 2,
            rt: 1.0,
            c0: 0,
        };
        let halo_frags: &[DecisionFrag] = &[(450.0, 1.0, 1)];
        let halo_model = mumdia_core::config::Q1FragModel {
            step_mz: halo_step,
            half_width_mz: 2.5,
            edge_width_mz: halo_step,
            offset_terms: Vec::new(),
            tolerances: Default::default(),
        };
        let mut bufs = DeconvPsmBufs::default();
        let unit = |_: f64| 1.0;
        let got_halo = eval_deconv_psm(
            &halo_sweep,
            &halo_cell,
            prof.len(),
            halo_step,
            &halo_anchor,
            (1, prof.len()),
            halo_frags,
            |r| ScanPeaks::AoS(halo_peaks[r as usize].as_slice()),
            &unit,
            20.0,
            &halo_model,
            &mut bufs,
        );
        let want_halo = eval_deconv_psm_ref(
            &halo_sweep,
            &halo_cell,
            prof.len(),
            halo_step,
            &halo_anchor,
            (1, prof.len()),
            halo_frags,
            |r| ScanPeaks::AoS(halo_peaks[r as usize].as_slice()),
            &unit,
            20.0,
            &halo_model,
        );
        assert!(!want_halo.is_empty());
        assert_vec_bits_eq(&got_halo, &want_halo, "halo truncated window vs ref");

        // Empty-fragment, empty-window, and 0-match PSMs.
        assert!(eval_deconv_psm(
            &halo_sweep,
            &halo_cell,
            prof.len(),
            halo_step,
            &halo_anchor,
            (1, prof.len()),
            &[],
            |r| ScanPeaks::AoS(halo_peaks[r as usize].as_slice()),
            &unit,
            20.0,
            &halo_model,
            &mut bufs,
        )
        .is_empty());
        assert!(eval_deconv_psm(
            &halo_sweep,
            &halo_cell,
            prof.len(),
            halo_step,
            &halo_anchor,
            (2, 2),
            halo_frags,
            |r| ScanPeaks::AoS(halo_peaks[r as usize].as_slice()),
            &unit,
            20.0,
            &halo_model,
            &mut bufs,
        )
        .is_empty());
        assert!(eval_deconv_psm(
            &halo_sweep,
            &halo_cell,
            prof.len(),
            halo_step,
            &halo_anchor,
            (1, prof.len()),
            &[(999.0, 1.0, 1)],
            |r| ScanPeaks::AoS(halo_peaks[r as usize].as_slice()),
            &unit,
            20.0,
            &halo_model,
            &mut bufs,
        )
        .is_empty());
    }
}
