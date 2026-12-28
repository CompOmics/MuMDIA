//! Chromatogram traces rebuilt from the raw timsTOF events (`retrace`, diaPASEF only;
//! docs/35_diapasef.md section 6, docs/09_extract.md section 9).
//!
//! Extract's trace point is the intensity of one centroid, and convert's centroiding drops
//! or merges weak signal (single-linkage m/z chaining, `convert.tdf_min_points`, the scan
//! gap). Here every point of a fragment trace becomes the sum of all raw events in the grid
//! point's frame, in the quad slots whose isolation window holds the precursor, within the
//! learned fragment tolerance of the calibrated fragment m/z and inside the candidate's
//! 1/K0 band `apex_im +/- retrace.im_half_width`; the point's 1/K0 is their
//! intensity-weighted 1/K0. The MS1 isotope traces (`ms1_mono`, `ms1_iso1`, `ms1_iso2`) are
//! rebuilt from the MS1 frames extract samples (`extract::ms1_neighbours`), within
//! `extract.prec_tol_ppm` of the MS1 row's own m/z and inside the same band. Every other
//! row and column is copied, the rows keep their order and the table keeps its layout, so
//! features (which joins the chromatograms by stream order) and quant read the result
//! unchanged. Label-blind.
//!
//! Three things follow the raw events as well. A fragment row extract left without a trace
//! (no centroid for it anywhere in the window, common where `convert.tdf_min_points` drops
//! single-ion centroids) is rebuilt on the grid its candidate's other rows share, and keeps
//! the trace when the raw events have signal inside the RT window; otherwise it stays the
//! empty row it was. `frag_obs_mz` of a rebuilt fragment row becomes the intensity-weighted
//! m/z of its raw events around the apex (`APEX_MZ_HALF_POINTS`); extract's value, the
//! centroid average over the whole window, stays where there are none. And the rows of one
//! candidate are always rebuilt together, whatever row group they were read from.
//!
//! Under `retrace.repick` the apex retention time and 1/K0 centre of every candidate are
//! first chosen again on the raw events, among extract's apex and the peaks of the
//! `extract.retain_top_peaks` sidecar (`joint_score`), and the traces are rebuilt around
//! the chosen centre.
//!
//! Retrace then patches `psms_extracted` once, in place: `apex_rt` and `apex_im` of a
//! re-picked candidate, the apex scalars read from the rebuilt traces (`apex_intensity`,
//! `n_matched_fragments`, `ms1_mono`, `ms1_iso1`, `ms1_iso2`), and `ms1_isom1`, summed at
//! the apex in the band and frames the `ms1_mono` point there reads, so the M-1 ratio
//! compares two sums of one band. A re-picked candidate also gets `apex_im_mad` and
//! `ms1_apex_im` from the raw events at its new apex: extract's values describe the apex
//! and the 1/K0 the re-pick left. The table keeps its schema version (v4).
//!
//! The chromatograms are streamed one row group at a time, holding the frames
//! (`convert::tims_frames::TofFrame`) of the isolation windows the current rows need and,
//! up to a budget, the other slots those frames were decoded with ([`SlotPark`]), so memory
//! does not grow with the number of trace points.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, Int32Array, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{Config, ExtractConfig, RetraceConfig};
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    write_table, BatchWriter, Col, ListF32, ScanOptions, StrBatch, StrInterner, TableFile,
    WriteOptions,
};
use rayon::prelude::*;
use serde_json::json;
use timsrust::readers::{DecodedFrame, FrameScratch};
use timsrust::QuadrupoleSettings;
use tracing::{info, warn};

#[cfg(test)]
use crate::chromatograms::Rows;
use crate::chromatograms::{self, Layout, Optional};
use crate::masscal::{read_mass_cal, MassOffset};
use crate::sched::DecoderLease;
use crate::stages::convert::ms1_denoise::Ms1Denoise;
use crate::stages::convert::tims_frames::{
    raw_of_spectra, scan_band, slot_scans_small, sum_events, sum_events_inten_n, sum_events_no_tof,
    sum_events_tof_n, tof_window, FrameIndex, SmallScans, Sum, TofFrame, MAX_TOF,
};
use crate::stages::convert::RawTdf;
use crate::stages::extract::{ms1_neighbours, nearest_index};

/// The file extract writes its centroid traces to when retrace runs after it, beside
/// `chromatograms.parquet`. Deleted once retrace has written the rebuilt table.
pub const CENTROID_NAME: &str = "chromatograms.centroid.parquet";

/// Frames within this of the candidates' RT range are decoded (the nearest MS1 frame of an
/// edge grid point can lie just outside it).
const RT_MARGIN_S: f64 = 5.0;
/// A fragment grid point must sit on an MS2 frame's RT within this (f32 rounding of the
/// frame RT is ~1e-4 s at the end of a gradient; frames are ~60 ms apart).
const RT_MATCH_S: f64 = 1e-3;

/// `frag_obs_mz` of a rebuilt fragment row is read from the raw events of the grid point
/// nearest the apex and this many points either side: the five scans the window-mean gate
/// sums. Extract's value averages every centroid of the RT window, the interferents away from
/// the peak included.
const APEX_MZ_HALF_POINTS: usize = 2;

/// Chromatogram readers a call takes beyond its first: up to its row-group count and its
/// thread pool allow, so `--threads 1` reads on one thread; 1 + 2 bounds concurrent reader
/// memory and avoids saturating the shared codec pool.
const READER_EXTRAS: usize = 2;

/// Extra readers of the process-wide pool not currently leased. Bounded at
/// [`READER_EXTRAS`] (`2`): concurrent chains divide the three readers evenly via
/// [`readers_for_chains`] so memory stays capped under `experiment.parallel_runs`. The
/// writer's in-flight row groups are not divided: the codec pool admits at most its thread
/// count of them, and 1 GiB, over the whole process.
static READER_BUDGET: crate::sched::BudgetPool = crate::sched::BudgetPool::new(READER_EXTRAS);

/// Readers a retrace call requests, dividing `1 + READER_EXTRAS` evenly across concurrent
/// chains while staying within the span count, thread pool, and at least one reader.
fn readers_for_chains(n_spans: usize, threads: usize, chains: usize) -> usize {
    let per_chain = ((1 + READER_EXTRAS) / chains.max(1)).max(1);
    n_spans.min(per_chain).min(threads).max(1)
}

/// Kept as a no-op so `run_experiment` compiles unchanged while [`READER_BUDGET`] stays
/// strictly bounded at [`READER_EXTRAS`] and concurrent chains scale via
/// [`readers_for_chains`].
pub(crate) fn grow_readers_for_chains(_chains: usize) -> Option<crate::sched::BudgetGrowth> {
    None
}

// `retrace.repick`: the 1/K0 profile of each candidate peak is binned at REPICK_BIN over the
// run_windows 1/K0 window and scored in bands of 2 * REPICK_BAND_BINS + 1 bins (+/- 0.015),
// over the MS2 frames within REPICK_RT_HW_S of the peak's apex.
const REPICK_BIN: f64 = 0.002;
const REPICK_BAND_BINS: usize = 7;
const REPICK_RT_HW_S: f64 = 1.5;

const DEFAULT_MS1_SLAB_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB
const MIN_MS1_SLAB_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const MAX_MS1_SLAB_BYTES: u64 = 4 * DEFAULT_MS1_SLAB_BYTES;
const MAX_PARK_BYTES: u64 = 2 * DEFAULT_MS1_SLAB_BYTES;
const MAX_MS1_SLABS: usize = 16;
const MS1_SAMPLE_FRAMES: usize = 16;
const MAX_WINDOWS_PER_SUBSPAN: usize = 2;
const DECODE_CHUNK: usize = 256;
const APEX_MZ_SLOTS: usize = 2 * APEX_MZ_HALF_POINTS + 1;

pub struct RetraceParams<'a> {
    /// The diaPASEF `.d` the run was converted from.
    pub raw: &'a str,
    /// Extract's chromatograms (centroid traces), in either layout, with the per-point
    /// 1/K0 list.
    pub chromatograms: &'a str,
    /// Extract's `psms_extracted`, with its top-K peak sidecar beside it under
    /// `retrace.repick`.
    pub psms_extracted: &'a str,
    /// Where the patched `psms_extracted` goes: the input itself in the orchestrators (a
    /// patch in place), another path for a standalone call that keeps its input.
    pub out_psms: &'a str,
    pub run_windows: &'a str,
    pub library_precursors: &'a str,
    /// search-seed `masscal.json`; without one, `extract.frag_tol_ppm` and no offset.
    pub mass_cal: Option<&'a str>,
    /// The extraction settings the centroid traces were built with: `frag_tol_ppm` (the
    /// fallback tolerance), `prec_tol_ppm` and `ms1_scan_halfwidth`.
    pub extract: &'a ExtractConfig,
    /// The rebuilt chromatograms.
    pub out: &'a str,
    pub cfg: &'a RetraceConfig,
    pub config_hash: &'a str,
    /// `convert.tdf_ms1_denoise`: the MS1 frames held here pass the MS1 noise filter convert
    /// applied, so the rebuilt MS1 traces read the same MS1 events as extract's.
    pub ms1_denoise: bool,
    /// Empirical Pass-2 RT prior scale (seconds) applied during `retrace.repick`; `0.0`
    /// disables the RT prior. Passed explicitly by the second-pass chain so manual Pass-1
    /// `extract.apex_rt_prior_s` settings do not affect `retrace.repick`.
    pub repick_rt_prior_sigma: f64,
    /// Empirical Pass-2 1/K0 prior scale (`2 * sigma_mad_im`, clamped to `[0.005, 0.015]`)
    /// applied alongside the RT prior during `retrace.repick`; `0.0` disables the 1/K0 prior.
    pub repick_im_prior_sigma: f64,
}

/// The two tables retrace wrote, with the hashes their reports carry.
pub struct RetraceWritten {
    pub chromatograms: Written,
    pub psms_extracted: Written,
}

/// The `.d` the spectra artifact `ms2_spectra` was converted from, by the native reader.
/// Retrace sums raw events, so a run whose spectra came from any other reader (an mzML,
/// including a timsTOF mzML written by msconvert) is refused with the reason.
pub fn raw_input(ms2_spectra: &str) -> Result<String> {
    raw_of_spectra(ms2_spectra).map_err(|e| {
        anyhow!(
            "retrace.enabled sums the raw events of the .d: {e}. Set retrace.enabled = false \
             for this input (docs/35_diapasef.md section 6)"
        )
    })
}

/// Refuse `retrace.enabled` before any stage runs when an input will not be read natively
/// from a diaPASEF `.d` (the raw dispatch, `instrument::input_has_im`, which decides the
/// library build as well), so a run does not fail at its first retrace after the search.
pub fn refuse_inputs_without_raw_events<S: AsRef<str>>(cfg: &Config, inputs: &[S]) -> Result<()> {
    if !cfg.retrace.enabled {
        return Ok(());
    }
    for input in inputs {
        let input = input.as_ref();
        if !crate::instrument::input_has_im(input) {
            bail!(
                "retrace.enabled needs every input to be a diaPASEF .d read by the native \
                 timsTOF reader, and {input} is not (an mzML, including a timsTOF mzML \
                 converted by msconvert, has no raw events to sum). Set retrace.enabled = \
                 false for this input (docs/35_diapasef.md section 6)"
            );
        }
    }
    Ok(())
}

/// The orchestrators' first hook: the `.d` to retrace when `retrace.enabled` and the pass
/// allows it (`allowed`; the RT bootstrap pass does not), `None` otherwise. Called before
/// extract, because extract then writes its centroid traces to [`CENTROID_NAME`] with their
/// per-point 1/K0.
pub fn raw_if_enabled(cfg: &Config, allowed: bool, ms2_spectra: &str) -> Result<Option<String>> {
    if !(allowed && cfg.retrace.enabled) {
        return Ok(None);
    }
    raw_input(ms2_spectra).map(Some)
}

/// The paths of one run's chain that retrace reads and writes.
pub struct ChainFiles<'a> {
    /// Extract's centroid chromatograms ([`CENTROID_NAME`]); deleted after success.
    pub centroid: &'a str,
    pub psms_extracted: &'a str,
    pub run_windows: &'a str,
    pub library_precursors: &'a str,
    pub mass_cal: &'a str,
    /// `chromatograms.parquet`.
    pub out: &'a str,
    /// Empirical Pass-2 RT prior scale for `retrace.repick` (`0.0` disables).
    pub repick_rt_prior_sigma: f64,
    /// Empirical Pass-2 1/K0 prior scale for `retrace.repick` (`0.0` disables).
    pub repick_im_prior_sigma: f64,
}

/// The orchestrators' second hook, after extract and before features: rebuild the traces
/// when [`raw_if_enabled`] returned a `.d`, then delete the centroid intermediate. `None`
/// when retrace does not run in this pass.
pub fn run_if_enabled(
    raw: Option<&str>,
    cfg: &Config,
    extract: &ExtractConfig,
    config_hash: &str,
    f: ChainFiles,
) -> Result<Option<RetraceWritten>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    info!(stage = %"retrace", "run: stage start");
    let w = run_hashed(RetraceParams {
        raw,
        chromatograms: f.centroid,
        psms_extracted: f.psms_extracted,
        out_psms: f.psms_extracted,
        run_windows: f.run_windows,
        library_precursors: f.library_precursors,
        mass_cal: Some(f.mass_cal),
        extract,
        out: f.out,
        cfg: &cfg.retrace,
        config_hash,
        ms1_denoise: cfg.convert.tdf_ms1_denoise,
        repick_rt_prior_sigma: f.repick_rt_prior_sigma,
        repick_im_prior_sigma: f.repick_im_prior_sigma,
    })?;
    // The centroid table is read by nothing once the rebuilt one is written (12-17 GB per
    // HYE diaPASEF run).
    let (files, bytes) = crate::stages::delete_intermediate(f.centroid, "retrace intermediate")?;
    info!(
        files,
        bytes, "retrace: deleted the centroid chromatograms it rebuilt"
    );
    Ok(Some(w))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Copy,
    Frag,
    Ms1,
}

/// How retrace treats one chromatogram row: rebuilt from the raw events as a fragment or an
/// MS1 isotope trace, or copied as extract wrote it. A row is rebuilt when it has a grid,
/// its precursor and its own m/z are finite, its candidate has a finite 1/K0 centre, and it
/// is an MS1 row under `retrace.ms1` or a fragment with a positive prediction. Extract
/// evaluates the same rule when it writes a skeleton table ([`Skeleton`]), so a row it
/// leaves as zeros is one this stage rebuilds. A fragment row without a grid of its own is
/// asked about with its candidate's shared grid ([`shared_grid_id`]), which extract never
/// zeroes: it wrote no trace there.
fn row_kind(
    has_points: bool,
    precursor_mz: f64,
    centre: f64,
    row_mz: f64,
    name: &str,
    predicted_intensity: f32,
    ms1: bool,
) -> Kind {
    let ok = has_points && precursor_mz.is_finite() && centre.is_finite() && row_mz.is_finite();
    match (ok, name.starts_with("ms1_")) {
        (true, true) if ms1 => Kind::Ms1,
        (true, false) if predicted_intensity > 0.0 => Kind::Frag,
        _ => Kind::Copy,
    }
}

/// A centroid table written for this stage to rebuild (`ExtractParams::retrace_skeleton`):
/// the traces of the rows retrace rebuilds from raw events are left as zeros on their axis,
/// because retrace reads only the axis and the keys of those rows, and decoding centroid
/// values it then discards was most of its read time (95% of the decode on a HYE diaPASEF
/// run). `ms1`: whether the MS1 isotope rows were among them (`retrace.ms1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Skeleton {
    pub ms1: bool,
}

impl Skeleton {
    /// The report parameter of a skeleton centroid table: `{"ms1": bool, "rows": n}`.
    pub const PARAM: &'static str = "retrace_skeleton";

    /// Whether extract leaves the row as zeros: exactly the rows `row_kind` rebuilds.
    pub fn zeroes(
        &self,
        has_points: bool,
        precursor_mz: f64,
        centre: f64,
        row_mz: f64,
        name: &str,
        predicted_intensity: f32,
    ) -> bool {
        row_kind(
            has_points,
            precursor_mz,
            centre,
            row_mz,
            name,
            predicted_intensity,
            self.ms1,
        ) != Kind::Copy
    }

    /// The skeleton a centroid table records in its report, if any.
    pub fn recorded(path: &str) -> Result<Option<Skeleton>> {
        let Ok(text) = std::fs::read_to_string(format!("{path}.report.json")) else {
            return Ok(None);
        };
        let v: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("{path}.report.json is not valid JSON"))?;
        match v.get("params").and_then(|p| p.get(Skeleton::PARAM)) {
            None => Ok(None),
            Some(s) => {
                let ms1 = s.get("ms1").and_then(|x| x.as_bool()).ok_or_else(|| {
                    anyhow!(
                        "{path}.report.json: {} without a boolean 'ms1'",
                        Skeleton::PARAM
                    )
                })?;
                Ok(Some(Skeleton { ms1 }))
            }
        }
    }
}

/// One rebuilt row: its kind, its intensity and 1/K0 lists, the raw events summed, the
/// grid points without a decoded frame, and for a rebuilt `ms1_mono` row the
/// intensity-weighted ppm residual of its raw events against the row's m/z.
#[cfg(test)]
struct RowOut {
    kind: Kind,
    /// The grid of a fragment row that had none and got a trace (its candidate's shared
    /// grid); `None` for every row that keeps its own axis.
    rt: Option<Vec<f32>>,
    int: Vec<f32>,
    im: Vec<f32>,
    events: u64,
    misses: u64,
    ms1_residual_ppm: Option<f64>,
    /// The raw sum of the grid point nearest the apex; empty for a copied row.
    at_apex: Sum,
    /// A rebuilt fragment row's m/z from its raw events around the apex (`frag_obs_mz`).
    obs_mz: Option<f64>,
}

#[cfg(test)]
impl RowOut {
    /// A row written as extract wrote it.
    fn copied(int: Vec<f32>, im: Vec<f32>) -> RowOut {
        RowOut {
            kind: Kind::Copy,
            rt: None,
            int,
            im,
            events: 0,
            misses: 0,
            ms1_residual_ppm: None,
            at_apex: Sum::default(),
            obs_mz: None,
        }
    }
}

/// What one rebuilt row reads off the raw events of its planned grid points.
#[cfg(test)]
struct RawTrace {
    int: Vec<f32>,
    /// Per-point intensity-weighted 1/K0, `+0.0` wherever the trace is `+0.0`, as extract
    /// writes it, so both layouts decode to the same list. Empty for MS1 rows.
    im: Vec<f32>,
    events: u64,
    /// Grid points without a decoded frame.
    misses: u64,
    /// The sum of the point `k_apex`.
    at_apex: Sum,
    /// Summed intensity and intensity-weighted TOF index of the points [`sum_row`] was asked
    /// to average.
    w: f64,
    tofw: f64,
}

/// The raw trace of one row over its planned `points`, in the TOF window `tof`. A fragment
/// point has one frame; an MS1 point takes the largest sum over its frames (`ms1`, through
/// [`Ms1Seen`]). `w`/`tofw` average the raw TOF index over the points within `tof_half` of
/// `k_apex` (`None` for `tof_half`: every point, the MS1 mass residual's rule), and are
/// empty without an apex point.
#[cfg(test)]
fn sum_row(
    points: &[Point],
    tof: (u32, u32),
    scan_im: &[f64],
    ms1: bool,
    k_apex: Option<usize>,
    tof_half: Option<usize>,
) -> RawTrace {
    let mut t = RawTrace {
        int: Vec::with_capacity(points.len()),
        im: if ms1 {
            Vec::new()
        } else {
            Vec::with_capacity(points.len())
        },
        events: 0,
        misses: 0,
        at_apex: Sum::default(),
        w: 0.0,
        tofw: 0.0,
    };
    let mut seen = Ms1Seen::default();
    for (i, (fs, scans)) in points.iter().enumerate() {
        t.misses += fs.is_empty() as u64;
        let sum = if ms1 {
            seen.point_sum(fs, scans, tof, scan_im)
        } else {
            point_sum(fs, scans, tof, scan_im)
        };
        t.events += sum.n as u64;
        let hit = sum.inten > 0.0;
        t.int.push(if hit { sum.inten as f32 } else { 0.0 });
        if !ms1 {
            t.im.push(if hit {
                (sum.imw / sum.inten) as f32
            } else {
                0.0
            });
        }
        if k_apex == Some(i) {
            t.at_apex = sum;
        }
        let averaged = match (tof_half, k_apex) {
            (None, _) => true,
            (Some(h), Some(k)) => i.abs_diff(k) <= h,
            (Some(_), None) => false,
        };
        if hit && averaged {
            t.w += sum.inten;
            t.tofw += sum.tofw;
        }
    }
    t
}

/// The one retention-time grid every row of a candidate with a grid carries (window-grid
/// mode: its observed fragments and its MS1 rows), which a fragment row without a trace is
/// rebuilt on. `None` when no row has a grid, or when the rows' axes differ (sparse mode,
/// where an axis lists one fragment's own centroids and is no grid).
#[cfg(test)]
fn shared_grid(rts: &[Vec<f32>]) -> Option<&[f32]> {
    let mut grids = rts.iter().map(|g| &g[..]).filter(|g| !g.is_empty());
    let first = grids.next()?;
    grids.all(|g| g == first).then_some(first)
}

/// Sentinel `axis_id` for a row with an empty retention-time axis.
const AXIS_EMPTY: u32 = u32::MAX;

/// Whether two axes hold the same IEEE-754 bit patterns (distinguishing `-0.0` from `+0.0`
/// and matching identical NaN payloads).
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ms1Role {
    Mono,
    Iso1,
    Iso2,
    Other,
}

fn ms1_role_of(name: &str) -> Ms1Role {
    match name {
        "ms1_mono" => Ms1Role::Mono,
        "ms1_iso1" => Ms1Role::Iso1,
        "ms1_iso2" => Ms1Role::Iso2,
        _ => Ms1Role::Other,
    }
}

#[inline]
fn bit_set(bits: &mut [u64], i: usize) {
    bits[i >> 6] |= 1u64 << (i & 63);
}

#[inline]
fn bit_get(bits: &[u64], i: usize) -> bool {
    let w = i >> 6;
    w < bits.len() && (bits[w] & (1u64 << (i & 63))) != 0
}

/// Append dense slice `lo..hi` of a trace whose non-`+0.0` stored run starts at `in_off`,
/// padding outside `in_off..in_off + stored.len()` with `+0.0`.
fn append_dense_slice(stored: &[f32], in_off: usize, lo: usize, hi: usize, out: &mut Vec<f32>) {
    if lo >= hi {
        return;
    }
    let in_end = in_off + stored.len();
    let ov_lo = lo.max(in_off);
    let ov_hi = hi.min(in_end);
    if ov_lo >= ov_hi {
        out.resize(out.len() + (hi - lo), 0.0);
    } else {
        out.resize(out.len() + (ov_lo - lo), 0.0);
        out.extend_from_slice(&stored[ov_lo - in_off..ov_hi - in_off]);
        out.resize(out.len() + (hi - ov_hi), 0.0);
    }
}

/// One planned grid point: the decoded frames to sum in (none: no frame at that RT; one for
/// a fragment point; the [`ms1_neighbours`] for an MS1 point) and the scan ranges to sum.
#[cfg(test)]
type Point<'a> = (Vec<&'a TofFrame>, Vec<(usize, usize)>);

/// Zero-copy output of [`SpanIn::whole_candidates`]: the completed candidate carried from
/// the preceding span (`head`, if any) plus the live slice `body_start..body_end` of `read`.
struct WholeSpan {
    /// Completed candidate carried from the previous span (~15 rows), if any.
    head: Option<SpanIn>,
    /// Uncopied `read` buffer; live rows are `body_start..body_end`.
    body: SpanIn,
    body_start: usize,
    body_end: usize,
}

impl WholeSpan {
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.head.as_ref().is_none_or(SpanIn::is_empty) && self.body_start >= self.body_end
    }
}

/// One row group of the input chromatograms in flat skeleton-aware CSR form.
#[derive(Default)]
struct SpanIn {
    cid: Vec<u32>,
    /// Interned fragment-name index into `names`.
    name_id: Vec<u32>,
    names: Vec<String>,
    /// Precomputed `names[id].starts_with("ms1_")` (exact rule for `row_kind` and `lent`).
    name_is_ms1_prefix: Vec<bool>,
    /// Precomputed `names[id].starts_with("ms1")` (exact rule for `Apex` and `repick_subspan`).
    name_is_ms1_broad: Vec<bool>,
    /// Precomputed `Ms1Role` (`Mono`/`Iso1`/`Iso2`/`Other`).
    name_ms1_role: Vec<Ms1Role>,
    fmz: Vec<f64>,
    obs: Vec<f64>,
    pint: Vec<f32>,
    /// Index into `rt_offs`, or `AXIS_EMPTY` (`u32::MAX`) when row has no RT axis.
    axis_id: Vec<u32>,
    /// Flat deduplicated RT axes: axis `a` is `&rt_vals[rt_offs[a]..rt_offs[a + 1]]`.
    rt_offs: Vec<usize>,
    rt_vals: Vec<f32>,
    /// Precomputed per-axis flag: `true` if `axis(a)` contains any NaN (for O(1) `shared_grid_id`).
    rt_has_nan: Vec<bool>,
    /// Compact (unexpanded) stored intensity & IM runs per row:
    /// `stored_int(r) = &int_vals[int_offs[r]..int_offs[r + 1]]`,
    /// `stored_im(r)  = &im_vals[im_offs[r]..im_offs[r + 1]]`.
    /// Separate `im_offs` keeps v1 inputs valid even if a synthetic v1 table has empty `im`.
    int_offs: Vec<usize>,
    int_vals: Vec<f32>,
    im_offs: Vec<usize>,
    im_vals: Vec<f32>,
    /// v2 `trace_offset` / `trace_len` (v1: `0` and `int_slice.len() as u32`).
    trace_offset: Vec<u32>,
    trace_len: Vec<u32>,
}

/// The one retention-time axis ID every non-empty row of `range` shares, matching
/// `shared_grid` semantics (including `-0.0 == 0.0` fallback and `NaN != NaN` rejection).
fn shared_grid_id(span: &SpanIn, range: std::ops::Range<usize>) -> Option<u32> {
    let mut first_aid = AXIS_EMPTY;
    let mut n_non_empty = 0usize;
    let mut all_same_id = true;
    for r in range.clone() {
        let aid = span.axis_id[r];
        if aid == AXIS_EMPTY {
            continue;
        }
        n_non_empty += 1;
        if first_aid == AXIS_EMPTY {
            first_aid = aid;
        } else if aid != first_aid {
            all_same_id = false;
        }
    }
    if first_aid == AXIS_EMPTY {
        return None;
    }
    if all_same_id {
        return (!span.rt_has_nan[first_aid as usize] || n_non_empty == 1).then_some(first_aid);
    }
    let first = span.axis(first_aid);
    for r in range {
        let aid = span.axis_id[r];
        if aid != AXIS_EMPTY && aid != first_aid && span.axis(aid) != first {
            return None;
        }
    }
    Some(first_aid)
}

impl SpanIn {
    #[inline]
    fn len(&self) -> usize {
        self.cid.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.cid.is_empty()
    }

    #[inline]
    fn name(&self, r: usize) -> &str {
        &self.names[self.name_id[r] as usize]
    }

    #[inline]
    fn is_ms1_prefix(&self, r: usize) -> bool {
        self.name_is_ms1_prefix[self.name_id[r] as usize]
    }

    #[inline]
    fn is_ms1_broad(&self, r: usize) -> bool {
        self.name_is_ms1_broad[self.name_id[r] as usize]
    }

    #[inline]
    fn ms1_role(&self, r: usize) -> Ms1Role {
        self.name_ms1_role[self.name_id[r] as usize]
    }

    #[inline]
    fn axis(&self, aid: u32) -> &[f32] {
        if aid == AXIS_EMPTY {
            &[]
        } else {
            let a = aid as usize;
            &self.rt_vals[self.rt_offs[a]..self.rt_offs[a + 1]]
        }
    }

    #[inline]
    fn rt_slice(&self, r: usize) -> &[f32] {
        self.axis(self.axis_id[r])
    }

    #[inline]
    fn stored_int(&self, r: usize) -> &[f32] {
        &self.int_vals[self.int_offs[r]..self.int_offs[r + 1]]
    }

    #[inline]
    fn stored_im(&self, r: usize) -> &[f32] {
        &self.im_vals[self.im_offs[r]..self.im_offs[r + 1]]
    }

    fn push_axis(&mut self, axis: &[f32]) -> u32 {
        if axis.is_empty() {
            return AXIS_EMPTY;
        }
        if self.rt_offs.is_empty() {
            self.rt_offs.push(0);
        }
        let aid = u32::try_from(self.rt_has_nan.len()).expect("fewer than 2^32 distinct axes");
        self.rt_vals.extend_from_slice(axis);
        self.rt_offs.push(self.rt_vals.len());
        self.rt_has_nan.push(axis.iter().any(|x| x.is_nan()));
        aid
    }

    #[cfg(test)]
    fn intern_name(&mut self, map: &mut HashMap<String, u32>, s: &str) -> u32 {
        if let Some(&id) = map.get(s) {
            return id;
        }
        let id = u32::try_from(self.names.len()).expect("fewer than 2^32 distinct fragment names");
        map.insert(s.to_owned(), id);
        self.names.push(s.to_owned());
        self.name_is_ms1_prefix.push(s.starts_with("ms1_"));
        self.name_is_ms1_broad.push(s.starts_with("ms1"));
        self.name_ms1_role.push(ms1_role_of(s));
        id
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn push_test_row(
        &mut self,
        name_map: &mut HashMap<String, u32>,
        cid: u32,
        name: &str,
        fmz: f64,
        obs: f64,
        pint: f32,
        rt: &[f32],
        int_stored: &[f32],
        im_stored: &[f32],
        trace_offset: u32,
        trace_len: u32,
    ) {
        if self.int_offs.is_empty() {
            self.int_offs.push(0);
            self.im_offs.push(0);
        }
        let nid = self.intern_name(name_map, name);
        let aid = if rt.is_empty() {
            AXIS_EMPTY
        } else if let Some(last) = self.rt_has_nan.len().checked_sub(1) {
            if same_bits(self.axis(last as u32), rt) {
                last as u32
            } else {
                self.push_axis(rt)
            }
        } else {
            self.push_axis(rt)
        };
        self.cid.push(cid);
        self.name_id.push(nid);
        self.fmz.push(fmz);
        self.obs.push(obs);
        self.pint.push(pint);
        self.axis_id.push(aid);
        self.int_vals.extend_from_slice(int_stored);
        self.int_offs.push(self.int_vals.len());
        self.im_vals.extend_from_slice(im_stored);
        self.im_offs.push(self.im_vals.len());
        self.trace_offset.push(trace_offset);
        self.trace_len.push(trace_len);
    }

    /// The rows `[first, first + n)`, a whole row group, kept compact without expanding v2
    /// traces or allocating per-row `String` / `Vec<f32>` values. Uses a single decode thread
    /// and keeps `frag_name` dictionary-encoded so reader threads never touch the codec pool.
    fn read(
        ch: &TableFile,
        first: usize,
        n: usize,
        layout: Layout,
        opt: Optional,
    ) -> Result<SpanIn> {
        if n == 0 {
            return Ok(SpanIn::default());
        }
        let t = ch.span(first, n)?;
        let mut cols = vec!["candidate_id", "frag_name", "predicted_intensity"];
        if opt.frag_mz {
            cols.push("frag_mz");
        }
        if opt.frag_obs_mz {
            cols.push("frag_obs_mz");
        }
        cols.extend_from_slice(layout.trace_columns());
        if opt.im {
            cols.push(layout.im_column());
        }
        let (rt_col_name, int_col_name, im_col_name) = (
            layout.rt_column(),
            layout.intensity_column(),
            layout.im_column(),
        );
        let reader = t.scan_dict(
            Some(&cols),
            1 << 12,
            &["frag_name"],
            &ScanOptions::default().with_decode_threads(1),
        )?;
        let mut s = SpanIn {
            cid: Vec::with_capacity(n),
            name_id: Vec::with_capacity(n),
            fmz: Vec::with_capacity(n),
            obs: Vec::with_capacity(n),
            pint: Vec::with_capacity(n),
            axis_id: Vec::with_capacity(n),
            rt_offs: Vec::with_capacity((n / 12).max(16) + 1),
            int_offs: Vec::with_capacity(n + 1),
            im_offs: Vec::with_capacity(n + 1),
            trace_offset: Vec::with_capacity(n),
            trace_len: Vec::with_capacity(n),
            ..SpanIn::default()
        };
        s.rt_offs.push(0);
        s.int_offs.push(0);
        s.im_offs.push(0);
        let mut dec = chromatograms::Decoder::new();
        let mut interner = StrInterner::new();
        let mut open_cid: Option<u32> = None;
        let mut open_axis_id: u32 = AXIS_EMPTY;
        for b in reader {
            let b = b?;
            let get_col = |name: &str| -> Result<&ArrayRef> {
                let i = b
                    .schema()
                    .index_of(name)
                    .map_err(|_| anyhow!("chromatograms batch has no column '{name}'"))?;
                Ok(b.column(i))
            };
            let cid = get_col("candidate_id")?
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("chromatograms column 'candidate_id' is not u32"))?;
            let name_view = StrBatch::of(get_col("frag_name")?)
                .ok_or_else(|| anyhow!("chromatograms column 'frag_name' is not utf8"))?;
            interner.begin(&name_view);
            let fmz_col = if opt.frag_mz {
                Some(
                    get_col("frag_mz")?
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| anyhow!("chromatograms column 'frag_mz' is not f64"))?,
                )
            } else {
                None
            };
            let obs_col = if opt.frag_obs_mz {
                Some(
                    get_col("frag_obs_mz")?
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| anyhow!("chromatograms column 'frag_obs_mz' is not f64"))?,
                )
            } else {
                None
            };
            let pint = get_col("predicted_intensity")?
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow!("chromatograms column 'predicted_intensity' is not f32"))?;
            let rt = ListF32::of(get_col(rt_col_name)?, rt_col_name)?;
            let int = ListF32::of(get_col(int_col_name)?, int_col_name)?;
            let im = if opt.im {
                Some(ListF32::of(get_col(im_col_name)?, im_col_name)?)
            } else {
                None
            };
            let trace = match layout {
                Layout::V1 => None,
                Layout::V2 => Some(chromatograms::TraceCols::of(&b)?),
            };
            for k in 0..b.num_rows() {
                let c = cid.value(k);
                let nid = interner
                    .row(&name_view, k)
                    .unwrap_or_else(|| interner.intern(""));
                if nid as usize == s.name_is_ms1_prefix.len() {
                    let nm = &interner.values()[nid as usize];
                    s.name_is_ms1_prefix.push(nm.starts_with("ms1_"));
                    s.name_is_ms1_broad.push(nm.starts_with("ms1"));
                    s.name_ms1_role.push(ms1_role_of(nm));
                }
                let rt_k = rt.row_slice(k, rt_col_name)?;
                let int_k = int.row_slice(k, int_col_name)?;
                let im_k = match &im {
                    Some(a) => Some(a.row_slice(k, im_col_name)?),
                    None => None,
                };
                let (aid, off, len) = match &trace {
                    Some(tr) => {
                        let (off, len) = (tr.offset(k), tr.len(k));
                        if let Some(im_slice) = im_k {
                            if im_slice.len() != int_k.len() {
                                bail!(
                                    "chromatogram row for candidate_id {c} stores {} mobility \
                                     values beside {} intensity values",
                                    im_slice.len(),
                                    int_k.len()
                                );
                            }
                        }
                        let axis = dec.axis(c, rt_k, int_k, off, len)?;
                        let aid = if len == 0 {
                            AXIS_EMPTY
                        } else if rt_k.is_empty()
                            || (open_cid == Some(c)
                                && open_axis_id != AXIS_EMPTY
                                && same_bits(s.axis(open_axis_id), axis))
                        {
                            debug_assert_eq!(open_cid, Some(c));
                            debug_assert_ne!(open_axis_id, AXIS_EMPTY);
                            open_axis_id
                        } else {
                            let a = s.push_axis(axis);
                            open_cid = Some(c);
                            open_axis_id = a;
                            a
                        };
                        (aid, off, len)
                    }
                    None => {
                        let aid = if rt_k.is_empty() {
                            AXIS_EMPTY
                        } else if open_cid == Some(c)
                            && open_axis_id != AXIS_EMPTY
                            && same_bits(s.axis(open_axis_id), rt_k)
                        {
                            open_axis_id
                        } else {
                            let a = s.push_axis(rt_k);
                            open_cid = Some(c);
                            open_axis_id = a;
                            a
                        };
                        let len = u32::try_from(int_k.len()).map_err(|_| {
                            anyhow!(
                                "chromatogram row for candidate_id {c} has {} points, above u32",
                                int_k.len()
                            )
                        })?;
                        (aid, 0, len)
                    }
                };
                s.cid.push(c);
                s.name_id.push(nid);
                s.fmz.push(fmz_col.map_or(f64::NAN, |a| a.value(k)));
                s.obs.push(obs_col.map_or(0.0, |a| a.value(k)));
                s.pint.push(pint.value(k));
                s.axis_id.push(aid);
                s.int_vals.extend_from_slice(int_k);
                s.int_offs.push(s.int_vals.len());
                s.im_vals.extend_from_slice(im_k.unwrap_or(&[]));
                s.im_offs.push(s.im_vals.len());
                s.trace_offset.push(off);
                s.trace_len.push(len);
            }
        }
        s.names = interner.into_values();
        if s.cid.len() != n {
            bail!(
                "{}: rows {first}..{} read back as {} rows",
                ch.path(),
                first + n,
                s.cid.len()
            );
        }
        Ok(s)
    }

    /// Append rows `range` from `src`, remapping interned fragment names and axes.
    /// Used only for the ~1..16 rows of a candidate split across a row-group seam.
    fn append_rows_from(&mut self, src: &SpanIn, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        if self.int_offs.is_empty() {
            self.int_offs.push(0);
            self.im_offs.push(0);
        }
        let mut name_remap: Vec<(u32, u32)> = Vec::new();
        let mut axis_remap: Vec<(u32, u32)> = Vec::new();
        for r in range {
            self.cid.push(src.cid[r]);
            let src_nid = src.name_id[r];
            let dst_nid = match name_remap.iter().find(|&&(k, _)| k == src_nid) {
                Some(&(_, v)) => v,
                None => {
                    let nm = &src.names[src_nid as usize];
                    let v = match self.names.iter().position(|x| x == nm) {
                        Some(pos) => pos as u32,
                        None => {
                            let pos = u32::try_from(self.names.len())
                                .expect("fewer than 2^32 distinct fragment names");
                            self.names.push(nm.clone());
                            self.name_is_ms1_prefix
                                .push(src.name_is_ms1_prefix[src_nid as usize]);
                            self.name_is_ms1_broad
                                .push(src.name_is_ms1_broad[src_nid as usize]);
                            self.name_ms1_role.push(src.name_ms1_role[src_nid as usize]);
                            pos
                        }
                    };
                    name_remap.push((src_nid, v));
                    v
                }
            };
            self.name_id.push(dst_nid);
            self.fmz.push(src.fmz[r]);
            self.obs.push(src.obs[r]);
            self.pint.push(src.pint[r]);
            let src_aid = src.axis_id[r];
            let dst_aid = if src_aid == AXIS_EMPTY {
                AXIS_EMPTY
            } else {
                match axis_remap.iter().find(|&&(k, _)| k == src_aid) {
                    Some(&(_, v)) => v,
                    None => {
                        let ax = src.axis(src_aid);
                        let v = if let Some(last) = self.rt_has_nan.len().checked_sub(1) {
                            if same_bits(self.axis(last as u32), ax) {
                                last as u32
                            } else {
                                self.push_axis(ax)
                            }
                        } else {
                            self.push_axis(ax)
                        };
                        axis_remap.push((src_aid, v));
                        v
                    }
                }
            };
            self.axis_id.push(dst_aid);
            self.int_vals.extend_from_slice(src.stored_int(r));
            self.int_offs.push(self.int_vals.len());
            self.im_vals.extend_from_slice(src.stored_im(r));
            self.im_offs.push(self.im_vals.len());
            self.trace_offset.push(src.trace_offset[r]);
            self.trace_len.push(src.trace_len[r]);
        }
    }

    /// The rows to rebuild now without copying the body of `read`: the carried candidate
    /// (completed with the matching prefix of `read`, if any) becomes `head`, the trailing
    /// partial candidate (unless `last`) is copied into `carry`, and the remaining whole
    /// candidates stay in place inside `body[body_start..body_end]`.
    fn whole_candidates(carry: &mut SpanIn, read: SpanIn, last: bool) -> WholeSpan {
        if read.is_empty() {
            let head = (last && !carry.is_empty()).then(|| std::mem::take(carry));
            return WholeSpan {
                head,
                body: read,
                body_start: 0,
                body_end: 0,
            };
        }
        let k = if carry.is_empty() {
            0
        } else {
            let c0 = carry.cid[0];
            read.cid.iter().position(|&c| c != c0).unwrap_or(read.len())
        };
        if k == read.len() {
            carry.append_rows_from(&read, 0..k);
            let head = last.then(|| std::mem::take(carry));
            return WholeSpan {
                head,
                body: SpanIn::default(),
                body_start: 0,
                body_end: 0,
            };
        }
        let head = if !carry.is_empty() {
            carry.append_rows_from(&read, 0..k);
            Some(std::mem::take(carry))
        } else {
            None
        };
        if last {
            let end = read.len();
            return WholeSpan {
                head,
                body: read,
                body_start: k,
                body_end: end,
            };
        }
        let last_cid = *read.cid.last().expect("read non-empty");
        let tail_start = read
            .cid
            .iter()
            .rposition(|&c| c != last_cid)
            .map_or(0, |i| i + 1);
        if k == 0 && tail_start == 0 {
            *carry = read;
            WholeSpan {
                head,
                body: SpanIn::default(),
                body_start: 0,
                body_end: 0,
            }
        } else if tail_start <= k {
            carry.append_rows_from(&read, tail_start..read.len());
            WholeSpan {
                head,
                body: SpanIn::default(),
                body_start: 0,
                body_end: 0,
            }
        } else {
            carry.append_rows_from(&read, tail_start..read.len());
            WholeSpan {
                head,
                body: read,
                body_start: k,
                body_end: tail_start,
            }
        }
    }
}

/// The apex record of one candidate from its rebuilt rows. A candidate can straddle two
/// input row groups, so partial records are merged ([`Apex::merge`]) before
/// [`Apex::finish`].
struct Apex {
    cid: u32,
    /// Fragment rows rebuilt from raw events. With none, extract's fragment scalars stay.
    rebuilt: u32,
    /// Sum over fragment rows of the trace point nearest the apex (`apex_intensity`).
    inten: f64,
    /// Fragment rows with any signal in the trace (`n_matched_fragments`).
    n_matched: i32,
    /// `ms1_mono`, `ms1_iso1`, `ms1_iso2` at the point nearest the apex, from a rebuilt MS1
    /// row; `None` where that row was not rebuilt, and extract's value stays.
    ms1: [Option<f64>; 3],
    /// Over the rebuilt fragment rows with raw signal at the apex point: their summed
    /// intensity, and the sum of intensity x |the point's 1/K0 - the band centre|
    /// (`apex_im_mad` is the ratio).
    im_w: f64,
    im_dev: f64,
    /// The intensity-weighted 1/K0 of the raw `ms1_mono` events at the apex point
    /// (`ms1_apex_im`); `None` without signal there or without a rebuilt `ms1_mono` row.
    ms1_im: Option<f64>,
    /// The raw M-1 sum at the apex (`ms1_isom1`); `None` where it was not summed.
    ms1_m1: Option<f64>,
}

/// A finished candidate: id, the fragment scalars (`None`: not refreshed), the MS1 apex
/// values, and the raw 1/K0 evidence at the apex (`im_mad` and `ms1_im`, each `None` without
/// raw signal there).
const APEX_HAS_FRAG: u8 = 1 << 0;
const APEX_HAS_MS1_0: u8 = 1 << 1;
const APEX_HAS_MS1_1: u8 = 1 << 2;
const APEX_HAS_MS1_2: u8 = 1 << 3;
const APEX_HAS_IM_MAD: u8 = 1 << 4;
const APEX_HAS_MS1_IM: u8 = 1 << 5;
const APEX_HAS_MS1_M1: u8 = 1 << 6;
const APEX_MS1_FLAGS: [u8; 3] = [APEX_HAS_MS1_0, APEX_HAS_MS1_1, APEX_HAS_MS1_2];

/// A finished candidate packed into 64 bytes exact via presence bitmask `flags`.
/// Inactive float slots store `0.0` for canonical `PartialEq`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ApexRow {
    ms1: [f64; 3],       // 24 B
    im_mad: f64,         //  8 B
    ms1_im: f64,         //  8 B
    ms1_m1: f64,         //  8 B
    cid: u32,            //  4 B
    frag_inten: f32,     //  4 B
    frag_n_matched: i32, //  4 B
    flags: u8,           //  1 B + 3 B pad => 64 B exact
}

impl ApexRow {
    fn from_opts(
        cid: u32,
        frag: Option<(f32, i32)>,
        ms1_opt: [Option<f64>; 3],
        im_mad: Option<f64>,
        ms1_im: Option<f64>,
        ms1_m1: Option<f64>,
    ) -> Self {
        let mut flags = 0u8;
        let (frag_inten, frag_n_matched) = match frag {
            Some((a, k)) => {
                flags |= APEX_HAS_FRAG;
                (a, k)
            }
            None => (0.0, 0),
        };
        let mut ms1 = [0.0f64; 3];
        for (j, v) in ms1_opt.into_iter().enumerate() {
            if let Some(x) = v {
                flags |= APEX_MS1_FLAGS[j];
                ms1[j] = x;
            }
        }
        let im_mad = match im_mad {
            Some(x) => {
                flags |= APEX_HAS_IM_MAD;
                x
            }
            None => 0.0,
        };
        let ms1_im = match ms1_im {
            Some(x) => {
                flags |= APEX_HAS_MS1_IM;
                x
            }
            None => 0.0,
        };
        let ms1_m1 = match ms1_m1 {
            Some(x) => {
                flags |= APEX_HAS_MS1_M1;
                x
            }
            None => 0.0,
        };
        Self {
            ms1,
            im_mad,
            ms1_im,
            ms1_m1,
            cid,
            frag_inten,
            frag_n_matched,
            flags,
        }
    }

    #[inline]
    fn frag(&self) -> Option<(f32, i32)> {
        ((self.flags & APEX_HAS_FRAG) != 0).then_some((self.frag_inten, self.frag_n_matched))
    }

    #[inline]
    fn ms1(&self, i: usize) -> Option<f64> {
        ((self.flags & APEX_MS1_FLAGS[i]) != 0).then_some(self.ms1[i])
    }

    #[inline]
    fn im_mad(&self) -> Option<f64> {
        ((self.flags & APEX_HAS_IM_MAD) != 0).then_some(self.im_mad)
    }

    #[inline]
    fn ms1_im(&self) -> Option<f64> {
        ((self.flags & APEX_HAS_MS1_IM) != 0).then_some(self.ms1_im)
    }

    #[inline]
    fn ms1_m1(&self) -> Option<f64> {
        ((self.flags & APEX_HAS_MS1_M1) != 0).then_some(self.ms1_m1)
    }
}

impl Apex {
    fn new(cid: u32) -> Apex {
        Apex {
            cid,
            rebuilt: 0,
            inten: 0.0,
            n_matched: 0,
            ms1: [None; 3],
            im_w: 0.0,
            im_dev: 0.0,
            ms1_im: None,
            ms1_m1: None,
        }
    }

    /// Count the raw apex point `at` of one rebuilt fragment row towards `apex_im_mad`,
    /// around the band centre `centre` (the candidate's final `apex_im`): extract's
    /// definition, the intensity-weighted mean absolute deviation of the fragments' 1/K0
    /// (`stats::weighted_mean_abs_dev`), on the raw events the traces are rebuilt from.
    fn add_fragment_im(&mut self, at: Sum, centre: f64) {
        if at.inten > 0.0 && centre.is_finite() {
            self.im_w += at.inten;
            self.im_dev += at.inten * (at.imw / at.inten - centre).abs();
        }
    }

    fn finish(self) -> ApexRow {
        ApexRow::from_opts(
            self.cid,
            (self.rebuilt > 0).then_some((self.inten as f32, self.n_matched)),
            self.ms1,
            (self.im_w > 0.0).then(|| self.im_dev / self.im_w),
            self.ms1_im,
            self.ms1_m1,
        )
    }

    fn merge(&mut self, o: Apex) {
        self.rebuilt += o.rebuilt;
        self.inten += o.inten;
        self.n_matched += o.n_matched;
        self.im_w += o.im_w;
        self.im_dev += o.im_dev;
        for (a, b) in self.ms1.iter_mut().zip(o.ms1) {
            if a.is_none() {
                *a = b;
            }
        }
        self.ms1_im = self.ms1_im.or(o.ms1_im);
        self.ms1_m1 = self.ms1_m1.or(o.ms1_m1);
    }
}

/// One candidate peak on the raw events: over the 1/K0 bands of `[a, b]`, the band with the
/// best `cos x sqrt(I / I_max)`, where `cos` is the cosine of the square-rooted band sums of
/// the fragments against the square-rooted predictions and `I` the prediction-weighted
/// band intensity. Returns that band's `cos x ln(1 + I)` and its centre; (0, NaN) without
/// signal. `wins` holds each fragment's TOF window, `pred` its predicted intensity.
#[cfg(test)]
fn joint_score(
    fl: &[(&TofFrame, SmallScans)],
    wins: &[(u32, u32)],
    pred: &[f64],
    scan_im: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64) {
    let nb = ((b - a) / REPICK_BIN).ceil().max(1.0) as usize;
    let nf = wins.len();
    let mut prof = vec![0.0f64; nf * nb];
    let mut one_buf = [(0usize, 0usize); 1];
    for (fr, scans) in fl {
        let sc_slice = scans.as_slice(&mut one_buf);
        for (f, &(t_lo, t_hi)) in wins.iter().enumerate() {
            let row = &mut prof[f * nb..(f + 1) * nb];
            fr.visit(sc_slice, t_lo, t_hi, scan_im.len(), |sc, _, w| {
                let k = ((scan_im[sc] - a) / REPICK_BIN) as isize;
                row[k.clamp(0, nb as isize - 1) as usize] += w;
            });
        }
    }
    // Band sums, fragment-major.
    let k = REPICK_BAND_BINS;
    let mut band = vec![0.0f64; nf * nb];
    for f in 0..nf {
        let row = &prof[f * nb..(f + 1) * nb];
        for i in 0..nb {
            band[f * nb + i] = row[i.saturating_sub(k)..(i + k + 1).min(nb)].iter().sum();
        }
    }
    let inten: Vec<f64> = (0..nb)
        .map(|i| (0..nf).map(|f| pred[f] * band[f * nb + i]).sum())
        .collect();
    let mx = inten.iter().cloned().fold(0.0, f64::max);
    if mx <= 0.0 {
        return (0.0, f64::NAN);
    }
    let norm_p = pred.iter().sum::<f64>().sqrt();
    let cos = |i: usize| {
        let (mut dot, mut n2) = (0.0, 0.0);
        for f in 0..nf {
            let w = band[f * nb + i];
            dot += pred[f].sqrt() * w.sqrt();
            n2 += w;
        }
        dot / (norm_p * n2.sqrt() + 1e-12)
    };
    let (mut bi, mut bkey, mut bcos) = (0usize, f64::NEG_INFINITY, 0.0);
    for (i, &v) in inten.iter().enumerate() {
        let c = cos(i);
        let key = c * (v / mx).sqrt();
        if key > bkey {
            (bi, bkey, bcos) = (i, key, c);
        }
    }
    // An ion is narrower than the band, so the score is flat wherever the band holds all of
    // it and the first maximum sits at that plateau's low-1/K0 end. The centre is therefore
    // the prediction-weighted 1/K0 centroid of the profile inside the winning band.
    let (j0, j1) = (bi.saturating_sub(k), (bi + k + 1).min(nb));
    let (mut sw, mut sx) = (0.0, 0.0);
    for j in j0..j1 {
        let v: f64 = (0..nf).map(|f| pred[f] * prof[f * nb + j]).sum();
        sw += v;
        sx += v * (a + (j as f64 + 0.5) * REPICK_BIN);
    }
    (bcos * inten[bi].ln_1p(), sx / sw)
}

/// Largest integer exactly representable in IEEE-754 `f64` (`2^53`). Prefix-sum band
/// differences are exact (0 ULP) whenever the row total stays at or below this bound.
const EXACT_F64_INT: f64 = (1u64 << 53) as f64;

#[derive(Default)]
struct RepickScratch {
    wins: Vec<(u32, u32)>,
    pred: Vec<f64>,
    sqrt_pred: Vec<f64>,
    prof: Vec<f64>,
    band: Vec<f64>,
    pref: Vec<f64>,
    inten: Vec<f64>,
    active_frags: Vec<usize>,
    fl: Vec<(usize, u32)>,
    quad_cache: Vec<SmallScans>,
    quad_gen: Vec<u32>,
    gen: u32,
}

#[inline]
fn band_sums_into(row: &[f64], k: usize, pref: &mut Vec<f64>, brow: &mut [f64]) {
    let nb = row.len();
    pref.clear();
    pref.resize(nb + 1, 0.0);
    let mut acc = 0.0f64;
    for (j, &w) in row.iter().enumerate() {
        acc += w;
        pref[j + 1] = acc;
    }
    if acc <= EXACT_F64_INT {
        for (i, slot) in brow.iter_mut().enumerate() {
            let lo = i.saturating_sub(k);
            let hi = (i + k + 1).min(nb);
            *slot = pref[hi] - pref[lo];
        }
    } else {
        for (i, slot) in brow.iter_mut().enumerate() {
            let lo = i.saturating_sub(k);
            let hi = (i + k + 1).min(nb);
            *slot = row[lo..hi].iter().sum();
        }
    }
}

/// Optimized, bit-identical counterpart to `joint_score` reusing per-thread scratch buffers,
/// skipping TOF reconstruction via `TofFrame::visit_no_tof`, skipping inactive fragments,
/// using exact integer prefix sums (falling back to direct sums above `2^53`), and skipping
/// zero-intensity bins and zero-band square roots.
fn joint_score_scratch(
    sc: &mut RepickScratch,
    frames: &[Option<TofFrame>],
    norm_p: f64,
    scan_im: &[f64],
    a: f64,
    b: f64,
) -> (f64, f64) {
    let nb = ((b - a) / REPICK_BIN).ceil().max(1.0) as usize;
    let nf = sc.wins.len();
    let total = nf * nb;
    sc.prof.clear();
    sc.prof.resize(total, 0.0);
    let mut one_buf = [(0usize, 0usize); 1];
    for &(fi, qid) in &sc.fl {
        let fr = frames[fi].as_ref().expect("checked before push");
        let sc_slice = sc.quad_cache[qid as usize].as_slice(&mut one_buf);
        for (f, &(t_lo, t_hi)) in sc.wins.iter().enumerate() {
            let row = &mut sc.prof[f * nb..(f + 1) * nb];
            fr.visit_no_tof(sc_slice, t_lo, t_hi, scan_im.len(), |scan, w| {
                let k = ((scan_im[scan] - a) / REPICK_BIN) as isize;
                row[k.clamp(0, nb as isize - 1) as usize] += w;
            });
        }
    }
    sc.active_frags.clear();
    for f in 0..nf {
        if sc.prof[f * nb..(f + 1) * nb].iter().any(|&w| w > 0.0) {
            sc.active_frags.push(f);
        }
    }
    if sc.active_frags.is_empty() {
        return (0.0, f64::NAN);
    }
    let k = REPICK_BAND_BINS;
    let active_nf = sc.active_frags.len();
    sc.band.clear();
    sc.band.resize(active_nf * nb, 0.0);
    for (ai, &f) in sc.active_frags.iter().enumerate() {
        let row = &sc.prof[f * nb..(f + 1) * nb];
        let brow = &mut sc.band[ai * nb..(ai + 1) * nb];
        band_sums_into(row, k, &mut sc.pref, brow);
    }
    sc.inten.clear();
    sc.inten.resize(nb, 0.0);
    for (ai, &f) in sc.active_frags.iter().enumerate() {
        let pf = sc.pred[f];
        let brow = &sc.band[ai * nb..(ai + 1) * nb];
        for (i, slot) in sc.inten.iter_mut().enumerate() {
            *slot += pf * brow[i];
        }
    }
    let mx = sc.inten.iter().copied().fold(0.0, f64::max);
    if mx <= 0.0 {
        return (0.0, f64::NAN);
    }
    let (mut bi, mut bkey, mut bcos) = (0usize, 0.0f64, 0.0f64);
    for (i, &v) in sc.inten.iter().enumerate() {
        if v <= 0.0 {
            continue;
        }
        let (mut dot, mut n2) = (0.0f64, 0.0f64);
        for (ai, &f) in sc.active_frags.iter().enumerate() {
            let w = sc.band[ai * nb + i];
            if w > 0.0 {
                dot += sc.sqrt_pred[f] * w.sqrt();
                n2 += w;
            }
        }
        let c = dot / (norm_p * n2.sqrt() + 1e-12);
        let key = c * (v / mx).sqrt();
        if key > bkey {
            (bi, bkey, bcos) = (i, key, c);
        }
    }
    let (j0, j1) = (bi.saturating_sub(k), (bi + k + 1).min(nb));
    let (mut sw, mut sx) = (0.0f64, 0.0f64);
    for j in j0..j1 {
        let mut v = 0.0f64;
        for &f in &sc.active_frags {
            v += sc.pred[f] * sc.prof[f * nb + j];
        }
        sw += v;
        sx += v * (a + (j as f64 + 0.5) * REPICK_BIN);
    }
    (bcos * sc.inten[bi].ln_1p(), sx / sw)
}

/// Monotonic-cursor counterpart to [`extract::nearest_index`], returning the exact same
/// index for any query sequence (ascending, descending, out-of-range, ties, or NaN).
fn nearest_index_cursor(rts: &[f64], t: f64, cursor: &mut usize) -> usize {
    let n = rts.len();
    if n == 0 {
        *cursor = 0;
        return 0;
    }
    let cur = (*cursor).min(n);
    let p = if cur == 0 || rts[cur - 1] < t {
        let mut lo = cur;
        if lo < n && rts[lo] < t {
            let mut step = 1usize;
            while let Some(next) = lo.checked_add(step) {
                if next < n && rts[next] < t {
                    lo = next;
                    step = step.saturating_mul(2);
                } else {
                    break;
                }
            }
            let hi = lo.saturating_add(step).min(n);
            lo + 1 + rts[lo + 1..hi].partition_point(|&r| r < t)
        } else {
            lo
        }
    } else {
        rts.partition_point(|&r| r < t)
    };
    *cursor = p;
    if p == 0 {
        0
    } else if p >= n {
        n - 1
    } else if (t - rts[p - 1]).abs() <= (rts[p] - t).abs() {
        p - 1
    } else {
        p
    }
}

/// Index of the trace point nearest `t` (the first on a tie); `None` for an empty trace or
/// a non-finite `t`.
fn nearest_at(rt: &[f32], t: f64) -> Option<usize> {
    if rt.is_empty() || !t.is_finite() {
        return None;
    }
    let p = rt.partition_point(|&r| (r as f64) < t);
    let best = if p == 0 {
        0
    } else if p >= rt.len() {
        rt.len() - 1
    } else if (rt[p - 1] as f64 - t).abs() <= (rt[p] as f64 - t).abs() {
        p - 1
    } else {
        p
    };
    let mut k = best;
    while k > 0 && rt[k - 1] == rt[best] {
        k -= 1;
    }
    Some(k)
}

/// The value of the trace point nearest `t` (the first on a tie), 0 for an empty trace.
#[cfg(test)]
fn nearest_point(rt: &[f32], int: &[f32], t: f64) -> f64 {
    nearest_at(rt, t)
        .and_then(|k| int.get(k))
        .map_or(0.0, |&v| v as f64)
}

/// The m/z of the M-1 isotope from the `ms1_mono` and `ms1_iso1` rows' m/z. Both carry
/// extract's MS1 offset and the isotopes are evenly spaced, so this is extract's
/// `(precursor_mz - spacing / z) x offset` without the charge or the offset being read here.
fn isom1_mz(mono_mz: f64, iso1_mz: f64) -> f64 {
    2.0 * mono_mz - iso1_mz
}

/// The decoded MS1 frames an MS1 grid point at `t` sums: the frame nearest `t` and its
/// `half` neighbours either side ([`ms1_neighbours`], extract's `ms1_scan_halfwidth`),
/// those that were decoded. `half = 0` is the nearest frame alone.
#[cfg(test)]
fn ms1_frames<'a>(
    t: f64,
    half: usize,
    ms1_rt: &[f64],
    ms1_fi: &[usize],
    frames: &'a [Option<TofFrame>],
) -> Vec<&'a TofFrame> {
    ms1_neighbours(nearest_index(ms1_rt, t), half, ms1_rt.len())
        .filter_map(|k| frames[ms1_fi[k]].as_ref())
        .collect()
}

/// The raw sum of one grid point: per frame the events in the TOF window and `scans`, and
/// the frame with the largest sum kept (the first on a tie), as extract's MS1 read takes
/// the maximum over its scans. A fragment point has one frame.
#[cfg(test)]
fn point_sum(
    frames: &[&TofFrame],
    scans: &[(usize, usize)],
    tof: (u32, u32),
    scan_im: &[f64],
) -> Sum {
    let mut best = Sum::default();
    for f in frames {
        let s = sum_events(f, scans, tof.0, tof.1, scan_im);
        if s.inten > best.inten {
            best = s;
        }
    }
    best
}

/// The frame sums of one MS1 row, kept while its grid is walked. An MS1 grid point takes the
/// largest sum over its nearest MS1 frame and `extract.ms1_scan_halfwidth` neighbours either
/// side, and consecutive points of a row share all of those frames but one, so each MS1
/// frame of a row was summed `2 * halfwidth + 1` times (3 at the default): about two thirds
/// of retrace's MS1 lookups. Every point of a row sums the same TOF window in the same scans,
/// so a frame's sum does not depend on the point that asks, and [`Ms1Seen::point_sum`]
/// returns bit for bit what [`point_sum`] returns.
#[cfg(test)]
#[derive(Default)]
struct Ms1Seen {
    /// (frame address, its sum), oldest first.
    sums: Vec<(usize, Sum)>,
}

#[cfg(test)]
impl Ms1Seen {
    /// The grid walks forward in retention time, so only the last few frames come back.
    const KEEP: usize = 16;

    fn point_sum(
        &mut self,
        frames: &[&TofFrame],
        scans: &[(usize, usize)],
        tof: (u32, u32),
        scan_im: &[f64],
    ) -> Sum {
        let mut best = Sum::default();
        for f in frames {
            let key = *f as *const TofFrame as usize;
            let s = match self.sums.iter().rev().find(|(k, _)| *k == key) {
                Some(&(_, s)) => s,
                None => {
                    let s = sum_events(f, scans, tof.0, tof.1, scan_im);
                    if self.sums.len() == Self::KEEP {
                        self.sums.remove(0);
                    }
                    self.sums.push((key, s));
                    s
                }
            };
            if s.inten > best.inten {
                best = s;
            }
        }
        best
    }
}

/// `rows` (raw v1 traces) in `layout`: unchanged for v1, through `enc` for v2.
#[cfg(test)]
fn encode_rows(enc: &mut chromatograms::Encoder, mut rows: Rows, layout: Layout) -> Result<Rows> {
    if layout == Layout::V1 {
        return Ok(rows);
    }
    let (rt, ints, ims) = (
        std::mem::take(&mut rows.rt),
        std::mem::take(&mut rows.intensity),
        std::mem::take(&mut rows.im),
    );
    for (k, ((rt_k, int_k), im_k)) in rt.into_iter().zip(ints).zip(ims).enumerate() {
        let e = enc.encode_im(rows.cid[k], rt_k, int_k, Some(im_k))?;
        rows.rt.push(e.rt);
        rows.intensity.push(e.intensity);
        rows.trace_offset.push(e.trace_offset);
        rows.trace_len.push(e.trace_len);
        rows.im.push(e.im);
    }
    Ok(rows)
}

/// Per-candidate lookups indexed by `candidate_id`, NaN where absent.
fn by_candidate(ids: &[u32], vals: impl Iterator<Item = f64>, n: usize) -> Vec<f64> {
    let mut v = vec![f64::NAN; n];
    for (&c, x) in ids.iter().zip(vals) {
        if let Some(slot) = v.get_mut(c as usize) {
            *slot = x;
        }
    }
    v
}

/// Zero-copy fast path for `precursor_mz` when `lib_cid` is dense `0..n_cand`: drops
/// `lib_cid` before allocating `precursor_mz`, falling back to [`by_candidate`] otherwise.
fn load_pmz(lib: &TableFile, lib_cid: Vec<u32>) -> Result<(usize, Vec<f64>)> {
    let dense = lib_cid.iter().enumerate().all(|(i, &c)| c as usize == i);
    if dense {
        let n_cand = lib_cid.len();
        drop(lib_cid);
        let pmz = lib.f64("precursor_mz")?;
        if pmz.len() != n_cand {
            bail!(
                "{}: candidate_id has {n_cand} rows but precursor_mz has {}",
                lib.path(),
                pmz.len()
            );
        }
        Ok((n_cand, pmz))
    } else {
        let n_cand = lib_cid.iter().map(|&c| c as usize + 1).max().unwrap_or(0);
        let pmz = by_candidate(&lib_cid, lib.f64("precursor_mz")?.into_iter(), n_cand);
        Ok((n_cand, pmz))
    }
}

/// What the re-pick reads once per call of the stage (`retrace.repick`): extract's top-K
/// peak sidecar `(candidate, rank, apex RT)` sorted by `(candidate, rank)`. Fragment rows
/// are read directly from each span's flat CSR `SpanIn`.
struct RepickData {
    alt: Vec<(u32, i32, f64)>,
}

/// A re-pick: candidate, apex RT, 1/K0 centre.
type Pick = (u32, f64, f64);
/// One scored peak of the re-pick dump: candidate, order (0 = extract's apex, then the
/// sidecar ranks), apex RT, score.
type ScoredPeak = (u32, u32, f64, f64);

impl RepickData {
    fn load(p: &RetraceParams) -> Result<RepickData> {
        let pk_path = format!("{}.peaks.parquet", p.psms_extracted);
        let pk = TableFile::open(&pk_path).with_context(|| {
            format!(
                "retrace.repick needs extract's top-K peak sidecar {pk_path} \
                 (extract.retain_top_peaks >= 2)"
            )
        })?;
        let mut alt: Vec<(u32, i32, f64)> = pk
            .u32("candidate_id")?
            .into_iter()
            .zip(pk.i32("peak_rank")?)
            .zip(pk.f64("apex_rt")?)
            .map(|((c, r), t)| (c, r, t))
            .collect();
        alt.sort_by_key(|x| (x.0, x.1));
        Ok(RepickData { alt })
    }
}

const REPICK_RT_PRIOR_FLOOR: f64 = 0.25;
const REPICK_RT_PRIOR_SIGMA_MULT: f64 = 1.5;
const REPICK_IM_PRIOR_FLOOR: f64 = 0.20;

/// Floor-protected second-pass RT and 1/K0 prior multiplier for `retrace.repick`.
///
/// Active whenever positive empirical RT/1/K0 prior scales are passed by the second-pass
/// chain. The non-zero floors prevent distant real peaks from being zeroed out while
/// steering ambiguous ties toward the calibrated RT and 1/K0.
#[inline]
fn repick_prior_weight(
    dt: f64,
    rt_prior_sigma: f64,
    d_im: Option<f64>,
    im_prior_sigma: f64,
) -> f64 {
    let mut w = 1.0;
    if rt_prior_sigma > 0.0 && dt.is_finite() {
        let u = dt / (rt_prior_sigma * REPICK_RT_PRIOR_SIGMA_MULT);
        w *= REPICK_RT_PRIOR_FLOOR + (1.0 - REPICK_RT_PRIOR_FLOOR) * (-0.5 * u * u).exp();
    }
    if im_prior_sigma > 0.0 {
        if let Some(di) = d_im.filter(|v| v.is_finite()) {
            let u = di / im_prior_sigma;
            w *= REPICK_IM_PRIOR_FLOOR
                + (1.0 - REPICK_IM_PRIOR_FLOOR) * (1.0 + 0.5 * u * u).powf(-1.5);
        }
    }
    w
}

/// Re-choose the apex RT and 1/K0 centre of the rank-0 candidates in `sub_groups` directly
/// from `span`, reusing per-thread scratch buffers and per-candidate `quad_id` caches.
#[allow(clippy::too_many_arguments)]
fn repick_subspan(
    span: &SpanIn,
    sub_groups: &[(usize, usize)],
    data: &RepickData,
    frag_tol: f64,
    mass_off: &MassOffset,
    rank0_bits: &[u64],
    apex_rt: &[f64],
    pmz: &[f64],
    (im_lo, im_hi): (&[f32], &[f32]),
    rt_cal: &[f64],
    im_cal: Option<&[f64]>,
    rt_prior_sigma: f64,
    im_prior_sigma: f64,
    ms2_rt: &[f64],
    ms2_fi: &[usize],
    ms2_quad_id: &[u32],
    quad_table: &[Arc<QuadrupoleSettings>],
    frames: &[Option<TofFrame>],
    scan_im: &[f64],
    tof_win: &(impl Fn(f64, f64) -> (u32, u32) + Sync),
    dump: bool,
) -> (Vec<Pick>, Vec<ScoredPeak>) {
    let alt = &data.alt;
    let n_cand = pmz.len();
    let n_quads = quad_table.len();
    let tol = frag_tol * 1e-6;
    type Scored = (Option<Pick>, Vec<ScoredPeak>);
    let scored: Vec<Scored> = sub_groups
        .par_iter()
        .map_init(RepickScratch::default, |sc, &(g0, g1)| {
            let c = span.cid[g0];
            let ci = c as usize;
            if ci >= n_cand || !bit_get(rank0_bits, ci) {
                return (None, Vec::new());
            }
            let (a, b) = (im_lo[ci] as f64, im_hi[ci] as f64);
            let pmz_c = pmz[ci];
            if !(a.is_finite() && b > a && pmz_c.is_finite()) {
                return (None, Vec::new());
            }
            sc.wins.clear();
            sc.pred.clear();
            sc.sqrt_pred.clear();
            for r in g0..g1 {
                if span.pint[r] > 0.0 && !span.is_ms1_broad(r) {
                    let m = span.fmz[r] * mass_off.factor_at(span.fmz[r]);
                    let pv = span.pint[r] as f64;
                    sc.wins.push(tof_win(m * (1.0 - tol), m * (1.0 + tol)));
                    sc.pred.push(pv);
                    sc.sqrt_pred.push(pv.sqrt());
                }
            }
            if sc.wins.is_empty() {
                return (None, Vec::new());
            }
            if sc.quad_gen.len() < n_quads {
                sc.quad_cache.resize(n_quads, SmallScans::Empty);
                sc.quad_gen.resize(n_quads, 0);
            }
            sc.gen = sc.gen.wrapping_add(1);
            if sc.gen == 0 {
                sc.quad_gen.fill(0);
                sc.gen = 1;
            }
            let gen = sc.gen;
            let norm_p = sc.pred.iter().sum::<f64>().sqrt();
            let band = scan_band(scan_im, a, b);
            let alt_lo = alt.partition_point(|x| x.0 < c);
            let alt_hi = alt.partition_point(|x| x.0 <= c);
            let peaks = std::iter::once(apex_rt[ci]).chain(alt[alt_lo..alt_hi].iter().map(|x| x.2));
            let rcal = rt_cal.get(ci).copied().unwrap_or(f64::NAN);
            let ical = im_cal
                .and_then(|v| v.get(ci).copied())
                .filter(|v| v.is_finite());
            let mut dumped = Vec::new();
            let mut best = (0.0f64, f64::NAN, f64::NAN);
            for (order, t0) in peaks.enumerate().filter(|(_, t)| t.is_finite()) {
                let lo = ms2_rt.partition_point(|&t| t < t0 - REPICK_RT_HW_S);
                let hi = ms2_rt.partition_point(|&t| t < t0 + REPICK_RT_HW_S);
                sc.fl.clear();
                for j in lo..hi {
                    if frames[ms2_fi[j]].is_none() {
                        continue;
                    }
                    let qid = ms2_quad_id[j];
                    let qi = qid as usize;
                    if sc.quad_gen[qi] != gen {
                        sc.quad_cache[qi] = slot_scans_small(&quad_table[qi], pmz_c, band);
                        sc.quad_gen[qi] = gen;
                    }
                    if !sc.quad_cache[qi].is_empty() {
                        sc.fl.push((ms2_fi[j], qid));
                    }
                }
                let (mut score, cen) = joint_score_scratch(sc, frames, norm_p, scan_im, a, b);
                if score > 0.0 {
                    let dt = if rcal.is_finite() {
                        t0 - rcal
                    } else {
                        f64::NAN
                    };
                    let d_im = ical.and_then(|ic| cen.is_finite().then_some(cen - ic));
                    score *= repick_prior_weight(dt, rt_prior_sigma, d_im, im_prior_sigma);
                }
                if dump {
                    dumped.push((c, order as u32, t0, score));
                }
                if score > best.0 {
                    best = (score, t0, cen);
                }
            }
            ((best.0 > 0.0).then_some((c, best.1, best.2)), dumped)
        })
        .collect();
    let mut picks = Vec::new();
    let mut dumped = Vec::new();
    for (pick, rows) in scored {
        picks.extend(pick);
        if dump {
            dumped.extend(rows);
        }
    }
    (picks, dumped)
}

/// The windows whose (inclusive) m/z bounds reach any precursor in candidates `lo..hi`
/// (per candidate, not the `[min_pmz, max_pmz]` bounding box), widened by a hair so a
/// precursor on a window edge never misses its window.
#[cfg(test)]
fn windows_reaching(win_bounds: &[(f64, f64)], pmz: &[f64], lo: usize, hi: usize) -> Vec<bool> {
    const EDGE: f64 = 1e-6;
    let mut want = vec![false; win_bounds.len()];
    for &m in &pmz[lo.min(pmz.len())..hi.min(pmz.len())] {
        if m.is_finite() {
            for (w, &(l, u)) in win_bounds.iter().enumerate() {
                if (l - EDGE..=u + EDGE).contains(&m) {
                    want[w] = true;
                }
            }
        }
    }
    want
}

/// The windows whose (inclusive) m/z bounds contain `pmz[c]` for the given candidate IDs,
/// skipping consecutive duplicate IDs.
fn windows_for_cids(
    win_bounds: &[(f64, f64)],
    pmz: &[f64],
    cids: impl IntoIterator<Item = u32>,
) -> Vec<bool> {
    const EDGE: f64 = 1e-6;
    let mut want = vec![false; win_bounds.len()];
    let mut prev: Option<u32> = None;
    for c in cids {
        if prev == Some(c) {
            continue;
        }
        prev = Some(c);
        if let Some(&m) = pmz.get(c as usize) {
            if m.is_finite() {
                for (w, &(l, u)) in win_bounds.iter().enumerate() {
                    if (l - EDGE..=u + EDGE).contains(&m) {
                        want[w] = true;
                    }
                }
            }
        }
    }
    want
}

fn split_cids_by_windows(
    n: usize,
    cid_at: impl Fn(usize) -> u32,
    win_bounds: &[(f64, f64)],
    pmz: &[f64],
    max_wins: usize,
) -> Vec<std::ops::Range<usize>> {
    const EDGE: f64 = 1e-6;
    if n == 0 {
        return Vec::new();
    }
    let max_wins = max_wins.max(1);
    let mut out = Vec::new();
    let mut active = vec![false; win_bounds.len()];
    let mut active_count = 0usize;
    let mut sub_start = 0usize;
    let mut hits = Vec::new();
    for idx in 0..n {
        hits.clear();
        if let Some(&m) = pmz.get(cid_at(idx) as usize) {
            if m.is_finite() {
                for (w, &(l, u)) in win_bounds.iter().enumerate() {
                    if (l - EDGE..=u + EDGE).contains(&m) {
                        hits.push(w);
                    }
                }
            }
        }
        let added = hits.iter().filter(|&&w| !active[w]).count();
        if idx > sub_start && active_count + added > max_wins {
            out.push(sub_start..idx);
            active.fill(false);
            active_count = 0;
            for &w in &hits {
                active[w] = true;
                active_count += 1;
            }
            sub_start = idx;
        } else {
            for &w in &hits {
                if !active[w] {
                    active[w] = true;
                    active_count += 1;
                }
            }
        }
    }
    out.push(sub_start..n);
    out
}

/// Partition candidate `groups` into sub-spans covering at most `max_wins` isolation
/// windows each (a single candidate straddling more than `max_wins` overlapping windows
/// is never split). Returns index ranges into `groups`.
fn split_groups_by_windows(
    groups: &[(usize, usize)],
    span_cid: &[u32],
    win_bounds: &[(f64, f64)],
    pmz: &[f64],
    max_wins: usize,
) -> Vec<(usize, usize)> {
    split_cids_by_windows(
        groups.len(),
        |i| span_cid[groups[i].0],
        win_bounds,
        pmz,
        max_wins,
    )
    .into_iter()
    .map(|r| (r.start, r.end))
    .collect()
}

/// The candidates of a span whose rows carry `cid`, given `next_lo`, one past the previous
/// span's last: `lo..hi` need their windows' frames held and `next_lo..hi` are re-picked. A
/// candidate split across the row-group boundary starts the span at `next_lo - 1`; its
/// remaining rows are rebuilt here, so its windows are wanted too.
#[cfg(test)]
fn span_candidates(cid: &[u32], next_lo: usize) -> (usize, usize) {
    let hi = cid.last().map_or(next_lo, |&c| c as usize + 1).max(next_lo);
    let lo = cid.first().map_or(next_lo, |&c| (c as usize).min(next_lo));
    (lo, hi)
}

/// What one retrace call may hold beyond the frames its current span needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameBudgets {
    /// One TOF slab of the run's MS1 frames ([`Ms1SlabManager`]).
    ms1_slab: u64,
    /// Decoded MS2 slots no current window wants ([`SlotPark`]).
    park: u64,
}

impl FrameBudgets {
    fn for_this_chain() -> Self {
        // Without a reading of the free memory, half of the installed memory is assumed free.
        let available = crate::sched::memory_reading()
            .map(|m| m.available)
            .or_else(|| crate::memlog::total_memory().map(|t| t / 2));
        Self::of(available, crate::sched::chains_in_flight() as u64)
    }

    /// Budgets of one of `chains` chains sharing `available` bytes. The slab passes 1 GiB only
    /// above 16 GiB per chain, so a small machine is not asked for more by its larger maximum.
    fn of(available: Option<u64>, chains: u64) -> Self {
        match available.map(|b| b / chains) {
            Some(b) => Self {
                ms1_slab: (b / 4)
                    .clamp(MIN_MS1_SLAB_BYTES, DEFAULT_MS1_SLAB_BYTES)
                    .max((b / 16).min(MAX_MS1_SLAB_BYTES)),
                park: (b / 8).min(MAX_PARK_BYTES),
            },
            None => Self {
                ms1_slab: DEFAULT_MS1_SLAB_BYTES,
                park: DEFAULT_MS1_SLAB_BYTES / chains,
            },
        }
    }
}

/// Decodes frames of the `.d` into reused buffers, one set per concurrent caller.
struct FrameDecoder<'a> {
    raw: &'a RawTdf,
    path: &'a str,
    scratch: Mutex<Vec<FrameScratch>>,
}

impl<'a> FrameDecoder<'a> {
    fn new(raw: &'a RawTdf, path: &'a str) -> Self {
        Self {
            raw,
            path,
            scratch: Mutex::new(Vec::new()),
        }
    }

    fn with<R>(&self, fi: usize, f: impl FnOnce(&DecodedFrame) -> Result<R>) -> Result<R> {
        let pool = || self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut scratch = pool().pop().unwrap_or_default();
        let r = self
            .raw
            .decode_into(fi, &mut scratch)
            .map_err(anyhow::Error::from)
            .and_then(|d| f(&d))
            .map_err(|e| anyhow!("{}: frame {fi}: {e}", self.path));
        pool().push(scratch);
        r
    }

    /// One [`TofFrame`] per scan set of `slots`, from a single decode of frame `fi`.
    fn slots(&self, fi: usize, slots: &[Vec<(usize, usize)>]) -> Result<Vec<TofFrame>> {
        self.with(fi, |d| {
            slots
                .iter()
                .map(|scans| TofFrame::new_for_scans(d, scans))
                .collect()
        })
    }
}

enum Ms1Mode {
    /// `retrace.ms1 == false` or no active MS1 frames in `rt_min..=rt_max`.
    Disabled,
    /// `p.ms1_denoise == true`: denoised MS1 is non-local in TOF and decoded once upfront.
    DenoisedWholeRun,
    /// Default (`!p.ms1_denoise`): on-demand quantile TOF-slabbed MS1 streaming.
    Slabbed {
        active_ms1: Vec<usize>,
        global_tof_lo: u32,
        /// Quantile upper TOF boundaries `[q_1, q_2, ..., global_tof_hi]`.
        slab_ends: Vec<u32>,
        loaded: Option<(u32, u32)>,
        slabs_loaded: usize,
    },
}

struct Ms1SlabManager {
    mode: Ms1Mode,
}

impl Ms1SlabManager {
    #[allow(clippy::too_many_arguments)]
    fn init(
        frames: &mut [Option<TofFrame>],
        ms1_fi: &[usize],
        ms1_rt: &[f64],
        (rt_min, rt_max): (f64, f64),
        ms1_enabled: bool,
        ms1_denoise: Option<&Ms1Denoise>,
        (pmz_min, pmz_max): (f64, f64),
        n_scans: usize,
        slab_budget: u64,
        raw: &RawTdf,
        path: &str,
    ) -> Result<(Self, usize)> {
        let active_ms1: Vec<usize> = ms1_fi
            .iter()
            .enumerate()
            .filter(|&(k, _)| (rt_min..=rt_max).contains(&ms1_rt[k]))
            .map(|(_, &fi)| fi)
            .collect();
        if !ms1_enabled || active_ms1.is_empty() {
            return Ok((
                Self {
                    mode: Ms1Mode::Disabled,
                },
                0,
            ));
        }
        if let Some(d) = ms1_denoise {
            let decoded: Vec<(usize, TofFrame)> = active_ms1
                .par_iter()
                .map(|&fi| -> Result<(usize, TofFrame)> {
                    let mut f = raw
                        .frame(fi)
                        .map_err(|e| anyhow!("{path}: frame {fi}: {e}"))?;
                    d.apply_to_frame(&mut f);
                    Ok((fi, TofFrame::new(f)?))
                })
                .collect::<Result<_>>()?;
            let n = decoded.len();
            for (fi, tf) in decoded {
                frames[fi] = Some(tf);
            }
            return Ok((
                Self {
                    mode: Ms1Mode::DenoisedWholeRun,
                },
                n,
            ));
        }
        let (global_tof_lo, global_tof_hi) = if pmz_min <= pmz_max {
            let iso = mumdia_core::constants::ISOTOPE_SPACING;
            let lo_mz = (pmz_min - iso - 1.0).max(0.0);
            let hi_mz = pmz_max + 2.0 * iso + 1.0;
            let (t0, t1) = tof_window(raw, lo_mz, hi_mz);
            if t0 <= t1 {
                (t0, t1.min(MAX_TOF))
            } else {
                (0, MAX_TOF)
            }
        } else {
            (0, MAX_TOF)
        };
        let sampled_fis: Vec<usize> = if active_ms1.len() <= MS1_SAMPLE_FRAMES {
            active_ms1.clone()
        } else {
            (0..MS1_SAMPLE_FRAMES)
                .map(|i| active_ms1[(i * active_ms1.len()) / MS1_SAMPLE_FRAMES])
                .collect()
        };
        let samples: Vec<(usize, Vec<u32>)> = sampled_fis
            .par_iter()
            .map(|&fi| -> Result<(usize, Vec<u32>)> {
                let f = raw
                    .frame(fi)
                    .map_err(|e| anyhow!("{path}: frame {fi}: {e}"))?;
                let n_ev = f.tof_indices.len();
                let mut sub = Vec::with_capacity(n_ev / 16 + 1);
                for &t in f.tof_indices.iter().step_by(16) {
                    if (global_tof_lo..=global_tof_hi).contains(&t) {
                        sub.push(t);
                    }
                }
                Ok((n_ev, sub))
            })
            .collect::<Result<_>>()?;
        let sampled_count = samples.len();
        let mut total_sampled_events = 0usize;
        let mut sample_tofs = Vec::new();
        for (n_ev, mut sub) in samples {
            total_sampled_events += n_ev;
            sample_tofs.append(&mut sub);
        }
        let mean_events = total_sampled_events / sampled_count.max(1);
        let event_bytes = if n_scans <= 1024 { 4u64 } else { 8u64 };
        let est_ms1_bytes = active_ms1.len() as u64 * mean_events as u64 * event_bytes;
        let n_slabs = (est_ms1_bytes.div_ceil(slab_budget) as usize).clamp(1, MAX_MS1_SLABS);
        sample_tofs.sort_unstable();
        let mut slab_ends = Vec::with_capacity(n_slabs);
        if n_slabs > 1 && !sample_tofs.is_empty() {
            for s in 1..n_slabs {
                slab_ends.push(sample_tofs[(s * sample_tofs.len()) / n_slabs]);
            }
        }
        slab_ends.push(global_tof_hi);
        slab_ends.dedup();
        Ok((
            Self {
                mode: Ms1Mode::Slabbed {
                    active_ms1,
                    global_tof_lo,
                    slab_ends,
                    loaded: None,
                    slabs_loaded: 0,
                },
            },
            sampled_count,
        ))
    }

    fn ensure_range(
        &mut self,
        frames: &mut [Option<TofFrame>],
        need: (u32, u32),
        dec: &FrameDecoder,
    ) -> Result<usize> {
        if need.0 > need.1 {
            return Ok(0);
        }
        let Ms1Mode::Slabbed {
            active_ms1,
            global_tof_lo,
            slab_ends,
            loaded,
            slabs_loaded,
        } = &mut self.mode
        else {
            return Ok(0);
        };
        if let Some((lo, hi)) = *loaded {
            if need.0 >= lo && need.1 <= hi {
                return Ok(0);
            }
        }
        // Drop old MS1 frames in parallel before decoding the new slab (strict 1x peak RAM).
        let old: Vec<TofFrame> = active_ms1
            .iter()
            .filter_map(|&fi| frames[fi].take())
            .collect();
        if !old.is_empty() {
            old.into_par_iter().for_each(drop);
        }
        let (new_lo, new_hi) = if slab_ends.len() == 1 {
            (need.0.min(*global_tof_lo), need.1.max(slab_ends[0]))
        } else {
            let idx = slab_ends.partition_point(|&q| q < need.1);
            let hi = slab_ends.get(idx).copied().unwrap_or(u32::MAX).max(need.1);
            (need.0, hi)
        };
        let decoded: Vec<(usize, TofFrame)> = active_ms1
            .par_iter()
            .map(|&fi| -> Result<(usize, TofFrame)> {
                dec.with(fi, |d| Ok((fi, TofFrame::new_tof_band(d, new_lo, new_hi)?)))
            })
            .collect::<Result<_>>()?;
        let n = decoded.len();
        for (fi, tf) in decoded {
            frames[fi] = Some(tf);
        }
        *loaded = Some((new_lo, new_hi));
        *slabs_loaded += 1;
        Ok(n)
    }

    fn slabs_loaded(&self) -> usize {
        match &self.mode {
            Ms1Mode::Slabbed { slabs_loaded, .. } => *slabs_loaded,
            _ => 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn subspan_ms1_tof_bounds_with(
    span: &SpanIn,
    sub_groups: &[(usize, usize)],
    pmz: &[f64],
    centre: &[f64],
    apex_rt: &[f64],
    tof_win: impl Fn(f64, f64) -> (u32, u32),
    prec_tol: f64,
    retrace_ms1: bool,
) -> (u32, u32) {
    if !retrace_ms1 {
        return (1, 0);
    }
    let (mut need_lo, mut need_hi) = (u32::MAX, 0u32);
    let mut found = false;
    for &(g0, g1) in sub_groups {
        let c0 = span.cid[g0] as usize;
        let t_apex = apex_rt.get(c0).copied().unwrap_or(f64::NAN);
        let (mut mono, mut iso1) = (None, None);
        for r in g0..g1 {
            let c = span.cid[r] as usize;
            let kind = if c < pmz.len() {
                row_kind(
                    !span.rt_slice(r).is_empty(),
                    pmz[c],
                    centre[c],
                    span.fmz[r],
                    span.name(r),
                    span.pint[r],
                    retrace_ms1,
                )
            } else {
                Kind::Copy
            };
            if kind != Kind::Ms1 {
                continue;
            }
            let m = span.fmz[r];
            let (t0, t1) = tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol));
            if t0 <= t1 {
                need_lo = need_lo.min(t0);
                need_hi = need_hi.max(t1);
                found = true;
            }
            match span.ms1_role(r) {
                Ms1Role::Mono => mono = Some(r),
                Ms1Role::Iso1 => iso1 = Some(r),
                _ => {}
            }
        }
        if t_apex.is_finite() {
            if let (Some(rm), Some(ri)) = (mono, iso1) {
                if nearest_at(span.rt_slice(rm), t_apex).is_some() {
                    let m = isom1_mz(span.fmz[rm], span.fmz[ri]);
                    let (t0, t1) = tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol));
                    if t0 <= t1 {
                        need_lo = need_lo.min(t0);
                        need_hi = need_hi.max(t1);
                        found = true;
                    }
                }
            }
        }
    }
    if found {
        (need_lo, need_hi)
    } else {
        (1, 0)
    }
}

#[allow(clippy::too_many_arguments)]
fn subspan_ms1_tof_bounds(
    span: &SpanIn,
    sub_groups: &[(usize, usize)],
    pmz: &[f64],
    centre: &[f64],
    apex_rt: &[f64],
    raw: &RawTdf,
    prec_tol: f64,
    retrace_ms1: bool,
) -> (u32, u32) {
    subspan_ms1_tof_bounds_with(
        span,
        sub_groups,
        pmz,
        centre,
        apex_rt,
        |lo, hi| tof_window(raw, lo, hi),
        prec_tol,
        retrace_ms1,
    )
}

fn merge_scan_ranges(mut r: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    r.retain(|&(a, b)| a < b);
    if r.len() <= 1 {
        return r;
    }
    r.sort_unstable();
    let mut write = 0usize;
    for i in 1..r.len() {
        let (x, y) = r[i];
        if x <= r[write].1 {
            r[write].1 = r[write].1.max(y);
        } else {
            write += 1;
            r[write] = (x, y);
        }
    }
    r.truncate(write + 1);
    r
}

#[derive(Hash, PartialEq, Eq)]
struct QuadKey {
    scan_starts: Vec<usize>,
    scan_ends: Vec<usize>,
    isolation_mz_bits: Vec<u64>,
    isolation_width_bits: Vec<u64>,
}

struct Ms2FrameMeta {
    /// Distinct window IDs isolated by this MS2 frame, sorted ascending.
    wins: Vec<u16>,
    /// Merged scan ranges for each window in `wins` (parallel to `wins`).
    win_scans: Vec<Vec<(usize, usize)>>,
    /// True iff `wins.len() <= 64` and distinct windows have pairwise disjoint scan ranges.
    can_park: bool,
    /// Structural index into `quad_table` returned by [`build_ms2_meta_from_quads`].
    quad_id: u32,
}

type WinBoundsAndMeta = (
    Vec<(f64, f64)>,
    Vec<Ms2FrameMeta>,
    Vec<Arc<QuadrupoleSettings>>,
);
type FallbackDecoded = (usize, usize, Vec<(usize, usize)>, TofFrame);

fn build_ms2_meta_from_quads(
    quads: &[Arc<QuadrupoleSettings>],
    path: &str,
) -> Result<WinBoundsAndMeta> {
    let mut win_of: BTreeMap<(u64, u64), u16> = BTreeMap::new();
    let mut win_bounds: Vec<(f64, f64)> = Vec::new();
    let mut quad_ptr_map: HashMap<usize, u32> = HashMap::new();
    let mut quad_key_map: HashMap<QuadKey, u32> = HashMap::new();
    let mut quad_table: Vec<Arc<QuadrupoleSettings>> = Vec::new();
    let mut meta: Vec<Ms2FrameMeta> = Vec::with_capacity(quads.len());
    for q in quads {
        let ptr = Arc::as_ptr(q) as usize;
        let quad_id = if let Some(&qid) = quad_ptr_map.get(&ptr) {
            qid
        } else {
            let key = QuadKey {
                scan_starts: q.scan_starts.clone(),
                scan_ends: q.scan_ends.clone(),
                isolation_mz_bits: q.isolation_mz.iter().map(|v| v.to_bits()).collect(),
                isolation_width_bits: q.isolation_width.iter().map(|v| v.to_bits()).collect(),
            };
            let qid = match quad_key_map.get(&key) {
                Some(&qid) => qid,
                None => {
                    let qid = u32::try_from(quad_table.len())
                        .map_err(|_| anyhow!("{path}: more than 2^32 distinct quad settings"))?;
                    quad_table.push(q.clone());
                    quad_key_map.insert(key, qid);
                    qid
                }
            };
            quad_ptr_map.insert(ptr, qid);
            qid
        };
        let mut slot_wins: Vec<(u16, usize, usize)> = Vec::with_capacity(q.len());
        let mut wins: Vec<u16> = Vec::with_capacity(q.len());
        for k in 0..q.len() {
            let key = (q.isolation_mz[k].to_bits(), q.isolation_width[k].to_bits());
            let w = match win_of.get(&key) {
                Some(&w) => w,
                None => {
                    let half = q.isolation_width[k] / 2.0;
                    win_bounds.push((q.isolation_mz[k] - half, q.isolation_mz[k] + half));
                    let w = u16::try_from(win_bounds.len() - 1)
                        .map_err(|_| anyhow!("{path}: more than 65,535 isolation windows"))?;
                    win_of.insert(key, w);
                    w
                }
            };
            wins.push(w);
            if q.scan_starts[k] < q.scan_ends[k] {
                slot_wins.push((w, q.scan_starts[k], q.scan_ends[k]));
            }
        }
        wins.sort_unstable();
        wins.dedup();
        let mut win_scans: Vec<Vec<(usize, usize)>> = vec![Vec::new(); wins.len()];
        for (w, a, b) in slot_wins {
            if let Ok(p) = wins.binary_search(&w) {
                win_scans[p].push((a, b));
            }
        }
        let mut intervals: Vec<(usize, usize)> = Vec::new();
        for sr in &mut win_scans {
            let merged = merge_scan_ranges(std::mem::take(sr));
            intervals.extend_from_slice(&merged);
            *sr = merged;
        }
        intervals.sort_unstable();
        let can_park = wins.len() <= 64 && intervals.windows(2).all(|w| w[0].1 <= w[1].0);
        meta.push(Ms2FrameMeta {
            wins,
            win_scans,
            can_park,
            quad_id,
        });
    }
    Ok((win_bounds, meta, quad_table))
}

/// Slots of decoded MS2 frames that no current window wants, kept so that a later window
/// does not decode their frame again. A slot that does not fit the budget is dropped, and
/// its frame is decoded again when the slot is wanted.
struct SlotPark {
    /// The parked slots of each MS2 frame, as bits over `Ms2FrameMeta::wins`.
    mask: Vec<u64>,
    slots: HashMap<(usize, usize), TofFrame>,
    /// The isolation windows some candidate of the run needs; no other slot is parked.
    needed: Vec<bool>,
    bytes: u64,
    budget: u64,
    /// A slot was refused since one was last taken: building more would be wasted.
    full: bool,
}

impl SlotPark {
    fn new(n_ms2: usize, budget: u64, needed: Vec<bool>) -> Self {
        Self {
            mask: vec![0; n_ms2],
            slots: HashMap::new(),
            needed,
            bytes: 0,
            budget,
            full: budget == 0,
        }
    }

    fn put(&mut self, j: usize, p: usize, tf: TofFrame) {
        let bytes = tf.heap_bytes();
        if self.bytes + bytes > self.budget {
            self.full = true;
            return;
        }
        self.bytes += bytes;
        self.mask[j] |= 1u64 << p;
        self.slots.insert((j, p), tf);
    }

    fn take(&mut self, j: usize, p: usize) -> Option<TofFrame> {
        let tf = self.slots.remove(&(j, p))?;
        self.bytes -= tf.heap_bytes();
        self.mask[j] &= !(1u64 << p);
        self.full = false;
        Some(tf)
    }
}

struct Ms2FrameState {
    loaded_mask: Vec<u64>,
    fallback_scans: HashMap<usize, Vec<(usize, usize)>>,
    park: SlotPark,
}

impl Ms2FrameState {
    fn new(n_ms2: usize, park_budget: u64, needed: Vec<bool>) -> Self {
        Self {
            loaded_mask: vec![0; n_ms2],
            fallback_scans: HashMap::new(),
            park: SlotPark::new(n_ms2, park_budget, needed),
        }
    }
}

struct DecodedMs2 {
    j: usize,
    need_mask: u64,
    active: TofFrame,
    parked: Vec<(usize, TofFrame)>,
}

fn combined_win_scans(m: &Ms2FrameMeta, mask: u64) -> Vec<(usize, usize)> {
    let mut scans = Vec::new();
    for p in 0..m.wins.len() {
        if (mask & (1u64 << p)) != 0 {
            scans.extend_from_slice(&m.win_scans[p]);
        }
    }
    scans
}

/// Hold the MS2 frames isolating any window in `want` (within `rt_min..=rt_max`). A frame
/// decoded for one window parks the slots later windows will want ([`SlotPark`]), so a
/// frame with disjoint slots is decoded once while the budget lasts. `decode_slots` decodes
/// a frame into one [`TofFrame`] per scan set. Returns the number of its calls.
#[allow(clippy::too_many_arguments)]
fn hold_window_frames(
    frames: &mut [Option<TofFrame>],
    want: &[bool],
    win_bounds: &[(f64, f64)],
    meta: &[Ms2FrameMeta],
    state: &mut Ms2FrameState,
    ms2_fi: &[usize],
    ms2_rt: &[f64],
    (rt_min, rt_max): (f64, f64),
    decode_slots: &(impl Fn(usize, &[Vec<(usize, usize)>]) -> Result<Vec<TofFrame>> + Sync),
) -> Result<usize> {
    // The candidates ascend in precursor m/z, so only windows above the lowest wanted one
    // are still to come.
    let floor = win_bounds
        .iter()
        .zip(want)
        .filter(|(_, &w)| w)
        .fold(f64::INFINITY, |m, (b, _)| m.min(b.0));
    let mut evicted: Vec<TofFrame> = Vec::new();
    let mut to_decode: Vec<(usize, u64)> = Vec::new();
    let mut to_decode_fallback: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut from_park: Vec<(usize, u64)> = Vec::new();
    for (j, m) in meta.iter().enumerate() {
        let fi = ms2_fi[j];
        let in_rt = (rt_min..=rt_max).contains(&ms2_rt[j]);
        if !in_rt {
            if let Some(old) = frames[fi].take() {
                evicted.push(old);
            }
            state.loaded_mask[j] = 0;
            state.fallback_scans.remove(&j);
            continue;
        }
        if m.can_park {
            let mut need_mask = 0u64;
            for (p, &w) in m.wins.iter().enumerate() {
                if want[w as usize] {
                    need_mask |= 1u64 << p;
                }
            }
            if need_mask == 0 {
                if let Some(old) = frames[fi].take() {
                    evicted.push(old);
                }
                state.loaded_mask[j] = 0;
            } else if frames[fi].is_some() && (state.loaded_mask[j] & need_mask) == need_mask {
                // Resident hit.
            } else {
                let resident = if frames[fi].is_some() {
                    state.loaded_mask[j]
                } else {
                    0
                };
                let missing = need_mask & !resident;
                if (state.park.mask[j] & missing) == missing {
                    if (resident & need_mask) == 0 {
                        if let Some(old) = frames[fi].take() {
                            evicted.push(old);
                        }
                        state.loaded_mask[j] = 0;
                    }
                    from_park.push((j, missing));
                } else {
                    if let Some(old) = frames[fi].take() {
                        evicted.push(old);
                    }
                    state.loaded_mask[j] = 0;
                    for p in 0..m.wins.len() {
                        if (need_mask & (1u64 << p)) != 0 {
                            state.park.take(j, p);
                        }
                    }
                    to_decode.push((j, need_mask));
                }
            }
        } else {
            let mut scans = Vec::new();
            let mut any_wanted = false;
            for (p, &w) in m.wins.iter().enumerate() {
                if want[w as usize] {
                    any_wanted = true;
                    scans.extend_from_slice(&m.win_scans[p]);
                }
            }
            if !any_wanted {
                if let Some(old) = frames[fi].take() {
                    evicted.push(old);
                }
                state.loaded_mask[j] = 0;
                state.fallback_scans.remove(&j);
            } else {
                let merged = merge_scan_ranges(scans);
                if frames[fi].is_some() && state.fallback_scans.get(&j) == Some(&merged) {
                    // Resident hit.
                } else {
                    if let Some(old) = frames[fi].take() {
                        evicted.push(old);
                    }
                    state.loaded_mask[j] = 0;
                    state.fallback_scans.remove(&j);
                    to_decode_fallback.push((j, merged));
                }
            }
        }
    }
    if !evicted.is_empty() {
        evicted.into_par_iter().for_each(drop);
    }

    // Before the decodes, so that what is taken makes room for what they park.
    for (j, missing) in from_park {
        let fi = ms2_fi[j];
        for p in (0..meta[j].wins.len()).filter(|p| (missing & (1u64 << p)) != 0) {
            if let Some(tf) = state.park.take(j, p) {
                frames[fi] = Some(match frames[fi].take() {
                    Some(existing) => TofFrame::merge(existing, tf),
                    None => tf,
                });
                state.loaded_mask[j] |= 1u64 << p;
            }
        }
    }

    let mut decoded_count = 0usize;
    for chunk in to_decode.chunks(DECODE_CHUNK) {
        let park = &state.park;
        let items: Vec<DecodedMs2> = chunk
            .par_iter()
            .map(|&(j, need_mask)| -> Result<DecodedMs2> {
                let m = &meta[j];
                let mut slots = vec![combined_win_scans(m, need_mask)];
                let mut extra = Vec::new();
                for (p, &w) in m.wins.iter().enumerate() {
                    let held = need_mask | park.mask[j];
                    let w = w as usize;
                    let ahead = park.needed[w] && win_bounds[w].0 > floor;
                    if !park.full && ahead && (held & (1u64 << p)) == 0 {
                        extra.push(p);
                        slots.push(m.win_scans[p].clone());
                    }
                }
                let mut built = decode_slots(ms2_fi[j], &slots)?.into_iter();
                let active = built
                    .next()
                    .ok_or_else(|| anyhow!("retrace: a frame decode returned no slot"))?;
                Ok(DecodedMs2 {
                    j,
                    need_mask,
                    active,
                    parked: extra.into_iter().zip(built).collect(),
                })
            })
            .collect::<Result<_>>()?;
        decoded_count += items.len();
        for item in items {
            for (p, tf) in item.parked {
                state.park.put(item.j, p, tf);
            }
            frames[ms2_fi[item.j]] = Some(item.active);
            state.loaded_mask[item.j] = item.need_mask;
        }
    }

    if !to_decode_fallback.is_empty() {
        let items: Vec<FallbackDecoded> = to_decode_fallback
            .into_par_iter()
            .map(|(j, merged)| -> Result<FallbackDecoded> {
                let fi = ms2_fi[j];
                let tf = decode_slots(fi, std::slice::from_ref(&merged))?
                    .pop()
                    .ok_or_else(|| anyhow!("retrace: a frame decode returned no slot"))?;
                Ok((j, fi, merged, tf))
            })
            .collect::<Result<_>>()?;
        decoded_count += items.len();
        for (j, fi, merged, tf) in items {
            frames[fi] = Some(tf);
            state.fallback_scans.insert(j, merged);
        }
    }

    Ok(decoded_count)
}

#[derive(Default)]
struct FrameMajorScratch {
    ms2_counts: Vec<u32>,
    ms2_slot: Vec<u32>,
    ms1_counts: Vec<u32>,
    ms1_slot: Vec<u32>,
    frag_pt_off: Vec<usize>,
    frag_int_vals: Vec<f32>,
    frag_im_vals: Vec<f32>,
    frag_events: Vec<u64>,
    frag_apex: Vec<[Sum; APEX_MZ_SLOTS]>,
    mono_sums: Vec<Sum>,
    iso1_sums: Vec<(f64, u32)>,
    iso2_sums: Vec<(f64, u32)>,
    isom1_vals: Vec<f64>,
    extra_sums: Vec<Sum>,
}

#[derive(Default)]
struct Phase4Scratch {
    ms1_int_buf: Vec<f32>,
    ms1_ranges: Vec<(usize, usize)>,
}

struct RowMeta {
    kind: Kind,
    out_axis_id: u32,
    trace_offset: u32,
    trace_len: u32,
    stored_len: u32,
    im_stored_len: u32,
    obs_mz: Option<f64>,
    ms1_residual_ppm: Option<f64>,
    events: u64,
    misses: u64,
    recovered: bool,
}

struct CandOut {
    rows: Vec<RowMeta>,
    int_vals: Vec<f32>,
    im_vals: Vec<f32>,
    apex: Apex,
}

struct SpanOutPart {
    span: SpanIn,
    start: usize,
    end: usize,
    cands: Vec<CandOut>,
}

struct SpanOut {
    parts: Vec<SpanOutPart>,
}

/// Streaming v2 `rt_axis` deduplicator writing pre-trimmed Phase 4 buffers directly into
/// `Col::LargeListF32Flat` columns without per-row `Vec<f32>` allocations.
struct FlatAxisEncoder {
    row_group_rows: u64,
    row: u64,
    open_cid: Option<u32>,
    open_part_aid: Option<(usize, u32)>,
    open_axis: Vec<f32>,
}

impl FlatAxisEncoder {
    fn new(row_group_rows: usize) -> Self {
        Self {
            row_group_rows: row_group_rows.max(1) as u64,
            row: 0,
            open_cid: None,
            open_part_aid: None,
            open_axis: Vec::new(),
        }
    }

    fn encode_span(
        &mut self,
        span_out: SpanOut,
        layout: Layout,
        opt: Optional,
    ) -> Result<Vec<Col>> {
        self.open_part_aid = None;
        let mut n_rows = 0usize;
        let mut total_rt = 0usize;
        let mut total_int = 0usize;
        let mut total_im = 0usize;
        let mut est_row = self.row;
        let mut est_open_cid = self.open_cid;
        let mut est_open_part_aid: Option<(usize, u32)> = None;
        for (part_idx, part) in span_out.parts.iter().enumerate() {
            let mut row = part.start;
            for cand in &part.cands {
                n_rows += cand.rows.len();
                total_int += cand.int_vals.len();
                if opt.im {
                    total_im += cand.im_vals.len();
                }
                for rm in &cand.rows {
                    let ax_len = part.span.axis(rm.out_axis_id).len();
                    if layout == Layout::V1 {
                        total_rt += ax_len;
                    } else {
                        if est_row.is_multiple_of(self.row_group_rows) {
                            est_open_cid = None;
                            est_open_part_aid = None;
                        }
                        est_row += 1;
                        if rm.trace_len > 0 {
                            let c = part.span.cid[row];
                            if est_open_cid != Some(c)
                                || est_open_part_aid != Some((part_idx, rm.out_axis_id))
                            {
                                total_rt += ax_len;
                                est_open_cid = Some(c);
                                est_open_part_aid = Some((part_idx, rm.out_axis_id));
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
        let mut cid = Vec::with_capacity(n_rows);
        let mut name = Vec::with_capacity(n_rows);
        let mut fmz = if opt.frag_mz {
            Vec::with_capacity(n_rows)
        } else {
            Vec::new()
        };
        let mut obs = if opt.frag_obs_mz {
            Vec::with_capacity(n_rows)
        } else {
            Vec::new()
        };
        let mut pint = Vec::with_capacity(n_rows);
        let mut rt_offsets = Vec::with_capacity(n_rows + 1);
        rt_offsets.push(0i64);
        let mut rt_values = Vec::with_capacity(total_rt);
        let mut int_offsets = Vec::with_capacity(n_rows + 1);
        int_offsets.push(0i64);
        let mut int_values = Vec::with_capacity(total_int);
        let mut trace_offset = if layout == Layout::V2 {
            Vec::with_capacity(n_rows)
        } else {
            Vec::new()
        };
        let mut trace_len = if layout == Layout::V2 {
            Vec::with_capacity(n_rows)
        } else {
            Vec::new()
        };
        let mut im_offsets = if opt.im {
            let mut v = Vec::with_capacity(n_rows + 1);
            v.push(0i64);
            v
        } else {
            Vec::new()
        };
        let mut im_values = if opt.im {
            Vec::with_capacity(total_im)
        } else {
            Vec::new()
        };

        for (part_idx, part) in span_out.parts.iter().enumerate() {
            let mut row = part.start;
            for cand in &part.cands {
                let mut int_pos = 0usize;
                let mut im_pos = 0usize;
                for rm in &cand.rows {
                    let c = part.span.cid[row];
                    cid.push(c);
                    name.push(part.span.name(row).to_string());
                    if opt.frag_mz {
                        fmz.push(part.span.fmz[row]);
                    }
                    if opt.frag_obs_mz {
                        obs.push(part.span.obs[row]);
                    }
                    pint.push(part.span.pint[row]);
                    let int_end = int_pos + rm.stored_len as usize;
                    int_values.extend_from_slice(&cand.int_vals[int_pos..int_end]);
                    int_offsets.push(int_values.len() as i64);
                    int_pos = int_end;
                    if opt.im {
                        let im_end = im_pos + rm.im_stored_len as usize;
                        im_values.extend_from_slice(&cand.im_vals[im_pos..im_end]);
                        im_offsets.push(im_values.len() as i64);
                        im_pos = im_end;
                    }
                    let ax = part.span.axis(rm.out_axis_id);
                    if layout == Layout::V1 {
                        rt_values.extend_from_slice(ax);
                        rt_offsets.push(rt_values.len() as i64);
                    } else {
                        if self.row.is_multiple_of(self.row_group_rows) {
                            self.open_cid = None;
                            self.open_part_aid = None;
                        }
                        self.row += 1;
                        let n = rm.trace_len as usize;
                        if ax.len() != n {
                            bail!(
                                "chromatogram row for candidate_id {c} has {} retention-time \
                                 points but {} intensity points; the v2 layout stores one trace \
                                 length for both",
                                ax.len(),
                                rm.trace_len
                            );
                        }
                        if n == 0
                            || (self.open_cid == Some(c)
                                && self.open_part_aid == Some((part_idx, rm.out_axis_id)))
                        {
                            rt_offsets.push(rt_values.len() as i64);
                        } else if self.open_cid == Some(c) && same_bits(&self.open_axis, ax) {
                            self.open_part_aid = Some((part_idx, rm.out_axis_id));
                            rt_offsets.push(rt_values.len() as i64);
                        } else {
                            self.open_cid = Some(c);
                            self.open_part_aid = Some((part_idx, rm.out_axis_id));
                            self.open_axis.clear();
                            self.open_axis.extend_from_slice(ax);
                            rt_values.extend_from_slice(ax);
                            rt_offsets.push(rt_values.len() as i64);
                        }
                        trace_offset.push(rm.trace_offset);
                        trace_len.push(rm.trace_len);
                    }
                    row += 1;
                }
            }
            debug_assert_eq!(row, part.end);
        }

        let mut cols = vec![
            Col::U32("candidate_id".into(), cid),
            Col::Str("frag_name".into(), name),
        ];
        if opt.frag_mz {
            cols.push(Col::F64("frag_mz".into(), fmz));
        }
        if opt.frag_obs_mz {
            cols.push(Col::F64("frag_obs_mz".into(), obs));
        }
        cols.extend([
            Col::F32("predicted_intensity".into(), pint),
            Col::LargeListF32Flat(layout.rt_column().into(), rt_offsets, rt_values),
            Col::LargeListF32Flat(layout.intensity_column().into(), int_offsets, int_values),
        ]);
        if layout == Layout::V2 {
            cols.push(Col::U32(chromatograms::TRACE_OFFSET.into(), trace_offset));
            cols.push(Col::U32(chromatograms::TRACE_LEN.into(), trace_len));
        }
        if opt.im {
            cols.push(Col::LargeListF32Flat(
                layout.im_column().into(),
                im_offsets,
                im_values,
            ));
        }
        Ok(cols)
    }
}

struct SpanReorderInner {
    next_claim: usize,
    next_consume: usize,
    n_spans: usize,
    slots: Vec<Option<Result<SpanIn>>>,
    aborted: bool,
}

/// Bounded work-stealing reorder buffer eliminating head-of-line round-robin reader stalls.
/// Each claimed `idx` satisfies `next_consume <= idx < next_consume + cap`, so `idx % cap`
/// is strictly injective and `finish` can never block or collide.
struct SpanReorder {
    inner: Mutex<SpanReorderInner>,
    cv_space: Condvar,
    cv_ready: Condvar,
    cap: usize,
}

impl SpanReorder {
    fn new(n_spans: usize, n_readers: usize) -> Self {
        let cap = (n_readers + 1).max(2);
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        Self {
            inner: Mutex::new(SpanReorderInner {
                next_claim: 0,
                next_consume: 0,
                n_spans,
                slots,
                aborted: false,
            }),
            cv_space: Condvar::new(),
            cv_ready: Condvar::new(),
            cap,
        }
    }

    fn claim(&self) -> Option<usize> {
        let mut g = self.inner.lock().expect("SpanReorder mutex poisoned");
        loop {
            if g.aborted || g.next_claim >= g.n_spans {
                return None;
            }
            if g.next_claim < g.next_consume + self.cap {
                let idx = g.next_claim;
                g.next_claim += 1;
                return Some(idx);
            }
            g = self.cv_space.wait(g).expect("SpanReorder mutex poisoned");
        }
    }

    fn finish(&self, idx: usize, res: Result<SpanIn>) {
        let mut g = self.inner.lock().expect("SpanReorder mutex poisoned");
        let slot = idx % self.cap;
        debug_assert!(g.slots[slot].is_none());
        g.slots[slot] = Some(res);
        if idx == g.next_consume {
            self.cv_ready.notify_one();
        }
    }

    fn recv(&self, idx: usize) -> Result<SpanIn> {
        let mut g = self.inner.lock().expect("SpanReorder mutex poisoned");
        let slot = idx % self.cap;
        loop {
            debug_assert_eq!(g.next_consume, idx);
            if let Some(res) = g.slots[slot].take() {
                g.next_consume += 1;
                self.cv_space.notify_one();
                return res;
            }
            if g.aborted {
                bail!("retrace: reader aborted");
            }
            g = self.cv_ready.wait(g).expect("SpanReorder mutex poisoned");
        }
    }

    fn abort(&self) {
        let mut g = self.inner.lock().expect("SpanReorder mutex poisoned");
        g.aborted = true;
        self.cv_space.notify_all();
        self.cv_ready.notify_all();
    }
}

enum RowPlan {
    Copy,
    Frag {
        local_group_idx: usize,
        idx_in_group: usize,
    },
    Ms1 {
        local_ms1_idx: usize,
    },
}

struct FragPlan {
    row_idx: usize,
    tof: (u32, u32),
    lent: bool,
    k_apex: Option<usize>,
    apex_lo: usize,
    apex_hi: usize,
    pts_len: usize,
}

struct LocalFragGroup {
    grid_misses: u64,
    visits: Vec<(u32, u32, bool)>,
    single_scans: Option<SmallScans>,
    frags: Vec<FragPlan>,
}

struct Ms1RowPlan {
    row_idx: usize,
    role: Ms1Role,
    tof: (u32, u32),
    k_apex: Option<usize>,
    extra_idx: Option<usize>,
}

struct LocalMs1Cand {
    uniq_ms1: Vec<u32>,
    need_flags: Vec<u8>,
    mono_tof: Option<(u32, u32)>,
    iso1_tof: Option<(u32, u32)>,
    iso2_tof: Option<(u32, u32)>,
    isom1_plan: Option<(usize, usize, (u32, u32))>,
    extra_tofs: Vec<(u32, u32)>,
    rows: Vec<Ms1RowPlan>,
    mono_row_pos: Option<usize>,
    iso1_row_pos: Option<usize>,
    iso2_row_pos: Option<usize>,
}

struct CandPlan {
    g0: usize,
    g1: usize,
    c0: usize,
    t_apex: f64,
    centre_c: f64,
    band: (usize, usize),
    shared_axis_id: Option<u32>,
    grid_k_apex: Option<usize>,
    row_plans: Vec<RowPlan>,
    frag_groups: Vec<LocalFragGroup>,
    frag_base: usize,
    ms1_base: usize,
    ms1_extra_base: usize,
    ms1: Option<LocalMs1Cand>,
}

struct FragGridGroup {
    frag_lo: usize,
    frag_hi: usize,
    pmz: f64,
    band: (usize, usize),
    single_scans: Option<SmallScans>,
}

struct FragMeta {
    tof: (u32, u32),
    apex_lo: usize,
}

struct Ms2Visit {
    group_id: u32,
    point_idx: u32,
    need_tof: bool,
}

struct FragPointHit {
    frag_id: u32,
    point_idx: u32,
    int: f32,
    im: f32,
    n: u32,
}

struct FragApexHit {
    frag_id: u32,
    slot: u8,
    sum: Sum,
}

struct Ms2WorkerOut {
    pts: Vec<FragPointHit>,
    apex: Vec<FragApexHit>,
}

struct Ms1CandMeta {
    band: (usize, usize),
    mono_tof: Option<(u32, u32)>,
    iso1_tof: Option<(u32, u32)>,
    iso2_tof: Option<(u32, u32)>,
    isom1_tof: Option<(u32, u32)>,
    extra_tofs: Vec<(usize, (u32, u32))>,
    global_base: usize,
}

struct Ms1Visit {
    cand_ms1_id: u32,
    local_idx: u32,
    flags: u8,
}

struct Ms1MonoHit {
    global_idx: u32,
    n: u32,
    inten: f64,
    imw: f64,
    tofw: f64,
}

struct Ms1IsoHit {
    global_idx: u32,
    which: u8, // 1 = iso1, 2 = iso2, 3 = isom1
    inten: f64,
    n: u32,
}

struct Ms1ExtraHit {
    extra_global_idx: u32,
    sum: Sum,
}

struct Ms1WorkerOut {
    mono: Vec<Ms1MonoHit>,
    iso: Vec<Ms1IsoHit>,
    extra: Vec<Ms1ExtraHit>,
}

#[allow(clippy::too_many_arguments)]
fn emit_copy_row(
    span: &SpanIn,
    r: usize,
    pl: &CandPlan,
    layout: Layout,
    pad_win: Option<&(Vec<f64>, Vec<f64>)>,
    shared_win_span: &std::ops::Range<usize>,
    cand_int_vals: &mut Vec<f32>,
    cand_im_vals: &mut Vec<f32>,
    apex: &mut Apex,
    rows: &mut Vec<RowMeta>,
) {
    let stored = span.stored_int(r);
    let stored_im = span.stored_im(r);
    let in_off = span.trace_offset[r];
    let tlen = span.trace_len[r];
    let (out_off, stored_len, im_stored_len) = match layout {
        Layout::V1 => {
            cand_int_vals.extend_from_slice(stored);
            cand_im_vals.extend_from_slice(stored_im);
            (0, stored.len() as u32, stored_im.len() as u32)
        }
        Layout::V2 => {
            let (sub_lo, sub_hi) = chromatograms::stored_run(stored);
            let out_off = if sub_lo == sub_hi {
                0
            } else {
                in_off + sub_lo as u32
            };
            cand_int_vals.extend_from_slice(&stored[sub_lo..sub_hi]);
            let im_len = if !stored_im.is_empty() {
                cand_im_vals.extend_from_slice(&stored_im[sub_lo..sub_hi]);
                (sub_hi - sub_lo) as u32
            } else {
                0
            };
            (out_off, (sub_hi - sub_lo) as u32, im_len)
        }
    };
    if pl.t_apex.is_finite() && !span.is_ms1_broad(r) {
        let row_aid = span.axis_id[r];
        let rt_r = span.axis(row_aid);
        let k_apex = if row_aid != AXIS_EMPTY && Some(row_aid) == pl.shared_axis_id {
            pl.grid_k_apex
        } else {
            nearest_at(rt_r, pl.t_apex)
        };
        let in_off_usize = in_off as usize;
        let v = k_apex
            .filter(|&k| k >= in_off_usize && k < in_off_usize + stored.len())
            .map_or(0.0, |k| stored[k - in_off_usize] as f64);
        apex.inten += v;
        let has_pos = match pad_win {
            Some((lo, hi)) if tlen as usize == rt_r.len() && pl.c0 < lo.len() => {
                let sp = if row_aid != AXIS_EMPTY && Some(row_aid) == pl.shared_axis_id {
                    shared_win_span.clone()
                } else {
                    chromatograms::window_span(rt_r, lo[pl.c0], hi[pl.c0])
                };
                let ov_lo = sp.start.max(in_off_usize);
                let ov_hi = sp.end.min(in_off_usize + stored.len());
                ov_lo < ov_hi
                    && stored[ov_lo - in_off_usize..ov_hi - in_off_usize]
                        .iter()
                        .any(|&x| x > 0.0)
            }
            _ => stored.iter().any(|&x| x > 0.0),
        };
        apex.n_matched += has_pos as i32;
    }
    rows.push(RowMeta {
        kind: Kind::Copy,
        out_axis_id: span.axis_id[r],
        trace_offset: out_off,
        trace_len: tlen,
        stored_len,
        im_stored_len,
        obs_mz: None,
        ms1_residual_ppm: None,
        events: 0,
        misses: 0,
        recovered: false,
    });
}

#[allow(clippy::too_many_arguments)]
fn sum_subspan_frame_major_with(
    span: &SpanIn,
    sub_groups: &[(usize, usize)],
    frames: &[Option<TofFrame>],
    ms1_rt: &[f64],
    ms1_fi: &[usize],
    ms2_rt: &[f64],
    ms2_fi: &[usize],
    ms2_quad_id: &[u32],
    quad_table: &[Arc<QuadrupoleSettings>],
    scan_im: &[f64],
    pmz: &[f64],
    centre: &[f64],
    apex_rt: &[f64],
    tof_win: &(impl Fn(f64, f64) -> (u32, u32) + Sync),
    mz_of: &(impl Fn(f64) -> f64 + Sync),
    mass_off: &MassOffset,
    ftol: f64,
    prec_tol: f64,
    hw: f64,
    half1: usize,
    retrace_ms1: bool,
    layout: Layout,
    skeleton: Option<Skeleton>,
    lost_skeleton_rows: &AtomicU64,
    pad_win: Option<&(Vec<f64>, Vec<f64>)>,
    scratch: &mut FrameMajorScratch,
) -> Vec<CandOut> {
    if sub_groups.is_empty() {
        return Vec::new();
    }
    let n_scans = scan_im.len();

    // Phase 1: Parallel candidate planning.
    let mut plans: Vec<CandPlan> = sub_groups
        .par_iter()
        .map(|&(g0, g1)| {
            let c0 = span.cid[g0] as usize;
            let pmz_c = if c0 < pmz.len() { pmz[c0] } else { f64::NAN };
            let t_apex = apex_rt.get(c0).copied().unwrap_or(f64::NAN);
            let centre_c = centre.get(c0).copied().unwrap_or(f64::NAN);
            let band = if centre_c.is_finite() {
                scan_band(scan_im, centre_c - hw, centre_c + hw)
            } else {
                (0, 0)
            };
            let shared_axis_id = shared_grid_id(span, g0..g1);
            let grid_k_apex = shared_axis_id.and_then(|aid| nearest_at(span.axis(aid), t_apex));
            let mut row_plans = Vec::with_capacity(g1 - g0);
            let mut local_group_aids: Vec<u32> = Vec::new();
            let mut frag_groups: Vec<LocalFragGroup> = Vec::new();
            let mut ms1_rows: Vec<Ms1RowPlan> = Vec::new();
            let mut mono_row_pos: Option<usize> = None;
            let mut iso1_row_pos: Option<usize> = None;
            let mut iso2_row_pos: Option<usize> = None;

            for r in g0..g1 {
                let own_aid = span.axis_id[r];
                let own = span.axis(own_aid);
                let c = span.cid[r] as usize;
                let is_ms1_name = span.is_ms1_prefix(r);
                let lent = own_aid == AXIS_EMPTY && !is_ms1_name;
                let pts_aid = match shared_axis_id {
                    Some(gaid) if lent => gaid,
                    _ => own_aid,
                };
                let pts = span.axis(pts_aid);
                let kind = if c < pmz.len() {
                    row_kind(
                        pts_aid != AXIS_EMPTY,
                        pmz[c],
                        centre[c],
                        span.fmz[r],
                        span.name(r),
                        span.pint[r],
                        retrace_ms1,
                    )
                } else {
                    Kind::Copy
                };
                match kind {
                    Kind::Copy => {
                        if skeleton.is_some()
                            && !own.is_empty()
                            && !is_ms1_name
                            && span.stored_int(r).iter().all(|&x| x == 0.0)
                        {
                            lost_skeleton_rows.fetch_add(1, Ordering::Relaxed);
                        }
                        row_plans.push(RowPlan::Copy);
                    }
                    Kind::Frag => {
                        let m = span.fmz[r] * mass_off.factor_at(span.fmz[r]);
                        let tof = tof_win(m * (1.0 - ftol), m * (1.0 + ftol));
                        let k_apex = if shared_axis_id == Some(pts_aid) {
                            grid_k_apex
                        } else {
                            nearest_at(pts, t_apex)
                        };
                        let apex_lo = k_apex.map_or(0, |k| k.saturating_sub(APEX_MZ_HALF_POINTS));
                        let apex_hi =
                            k_apex.map_or(0, |k| (k + APEX_MZ_HALF_POINTS + 1).min(pts.len()));
                        let group_idx = match local_group_aids.iter().position(|&g| g == pts_aid) {
                            Some(gi) => gi,
                            None => {
                                let gi = frag_groups.len();
                                local_group_aids.push(pts_aid);
                                let mut scan_first: Option<(u32, SmallScans)> = None;
                                let mut scan_more: Vec<(u32, SmallScans)> = Vec::new();
                                let mut single_scans: Option<SmallScans> = None;
                                let mut same_scans = true;
                                let mut grid_misses = 0u64;
                                let mut visits = Vec::with_capacity(pts.len());
                                let mut ms2_cur = 0usize;
                                for (p, &tf) in pts.iter().enumerate() {
                                    let t = tf as f64;
                                    let j = nearest_index_cursor(ms2_rt, t, &mut ms2_cur);
                                    if (ms2_rt[j] - t).abs() <= RT_MATCH_S
                                        && frames[ms2_fi[j]].is_some()
                                    {
                                        let qid = ms2_quad_id[j];
                                        let scans_ref = if let Some((fq, ref fs)) = scan_first {
                                            if fq == qid {
                                                fs
                                            } else if let Some(pos) =
                                                scan_more.iter().position(|(k, _)| *k == qid)
                                            {
                                                &scan_more[pos].1
                                            } else {
                                                let sc = slot_scans_small(
                                                    &quad_table[qid as usize],
                                                    pmz_c,
                                                    band,
                                                );
                                                scan_more.push((qid, sc));
                                                &scan_more.last().expect("pushed").1
                                            }
                                        } else {
                                            let sc = slot_scans_small(
                                                &quad_table[qid as usize],
                                                pmz_c,
                                                band,
                                            );
                                            scan_first = Some((qid, sc));
                                            &scan_first.as_ref().expect("set").1
                                        };
                                        if !scans_ref.is_empty() {
                                            match &single_scans {
                                                None => single_scans = Some(scans_ref.clone()),
                                                Some(prev) if same_scans && prev != scans_ref => {
                                                    same_scans = false;
                                                }
                                                _ => {}
                                            }
                                            let need_tof = k_apex.is_some_and(|k| {
                                                p.abs_diff(k) <= APEX_MZ_HALF_POINTS
                                            });
                                            visits.push((j as u32, p as u32, need_tof));
                                        }
                                    } else {
                                        grid_misses += 1;
                                    }
                                }
                                if !same_scans {
                                    single_scans = None;
                                }
                                frag_groups.push(LocalFragGroup {
                                    grid_misses,
                                    visits,
                                    single_scans,
                                    frags: Vec::new(),
                                });
                                gi
                            }
                        };
                        let idx_in_group = frag_groups[group_idx].frags.len();
                        frag_groups[group_idx].frags.push(FragPlan {
                            row_idx: r,
                            tof,
                            lent,
                            k_apex,
                            apex_lo,
                            apex_hi,
                            pts_len: pts.len(),
                        });
                        row_plans.push(RowPlan::Frag {
                            local_group_idx: group_idx,
                            idx_in_group,
                        });
                    }
                    Kind::Ms1 => {
                        let role = span.ms1_role(r);
                        let m = span.fmz[r];
                        let tof = tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol));
                        let k_apex = if shared_axis_id == Some(pts_aid) {
                            grid_k_apex
                        } else {
                            nearest_at(pts, t_apex)
                        };
                        let local_ms1_idx = ms1_rows.len();
                        match role {
                            Ms1Role::Mono => mono_row_pos = Some(local_ms1_idx),
                            Ms1Role::Iso1 => iso1_row_pos = Some(local_ms1_idx),
                            Ms1Role::Iso2 => iso2_row_pos = Some(local_ms1_idx),
                            Ms1Role::Other => {}
                        }
                        ms1_rows.push(Ms1RowPlan {
                            row_idx: r,
                            role,
                            tof,
                            k_apex,
                            extra_idx: None,
                        });
                        row_plans.push(RowPlan::Ms1 { local_ms1_idx });
                    }
                }
            }

            let ms1 = if ms1_rows.is_empty() {
                None
            } else {
                let isom1_plan = if t_apex.is_finite() {
                    if let (Some(mi), Some(ii)) = (mono_row_pos, iso1_row_pos) {
                        let rm = ms1_rows[mi].row_idx;
                        let ri = ms1_rows[ii].row_idx;
                        ms1_rows[mi].k_apex.map(|k| {
                            let m = isom1_mz(span.fmz[rm], span.fmz[ri]);
                            let tof = tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol));
                            (k, rm, tof)
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut uniq_ms1: Vec<u32> = Vec::new();
                let mut last_aid: u32 = AXIS_EMPTY;
                for mr in &ms1_rows {
                    let aid = span.axis_id[mr.row_idx];
                    if aid != last_aid {
                        last_aid = aid;
                        let mut ms1_cur = 0usize;
                        for &tf in span.axis(aid) {
                            for k in ms1_neighbours(
                                nearest_index_cursor(ms1_rt, tf as f64, &mut ms1_cur),
                                half1,
                                ms1_rt.len(),
                            ) {
                                if frames[ms1_fi[k]].is_some() {
                                    uniq_ms1.push(k as u32);
                                }
                            }
                        }
                    }
                }
                if let Some((k_m1, rm, _)) = isom1_plan {
                    for k in ms1_neighbours(
                        nearest_index(ms1_rt, span.rt_slice(rm)[k_m1] as f64),
                        half1,
                        ms1_rt.len(),
                    ) {
                        if frames[ms1_fi[k]].is_some() {
                            uniq_ms1.push(k as u32);
                        }
                    }
                }
                uniq_ms1.sort_unstable();
                uniq_ms1.dedup();
                let mut need_flags = vec![0u8; uniq_ms1.len()];
                if let Some(mi) = mono_row_pos {
                    if let Some(ka) = ms1_rows[mi].k_apex {
                        let rm = ms1_rows[mi].row_idx;
                        for k in ms1_neighbours(
                            nearest_index(ms1_rt, span.rt_slice(rm)[ka] as f64),
                            half1,
                            ms1_rt.len(),
                        ) {
                            if let Ok(li) = uniq_ms1.binary_search(&(k as u32)) {
                                need_flags[li] |= 1;
                            }
                        }
                    }
                }
                if let Some((k_m1, rm, _)) = isom1_plan {
                    for k in ms1_neighbours(
                        nearest_index(ms1_rt, span.rt_slice(rm)[k_m1] as f64),
                        half1,
                        ms1_rt.len(),
                    ) {
                        if let Ok(li) = uniq_ms1.binary_search(&(k as u32)) {
                            need_flags[li] |= 2;
                        }
                    }
                }
                let mono_tof = mono_row_pos.map(|i| ms1_rows[i].tof);
                let iso1_tof = iso1_row_pos.map(|i| ms1_rows[i].tof);
                let iso2_tof = iso2_row_pos.map(|i| ms1_rows[i].tof);
                let mut extra_tofs = Vec::new();
                for (pos, mr) in ms1_rows.iter_mut().enumerate() {
                    if Some(pos) != mono_row_pos
                        && Some(pos) != iso1_row_pos
                        && Some(pos) != iso2_row_pos
                    {
                        mr.extra_idx = Some(extra_tofs.len());
                        extra_tofs.push(mr.tof);
                    }
                }
                Some(LocalMs1Cand {
                    uniq_ms1,
                    need_flags,
                    mono_tof,
                    iso1_tof,
                    iso2_tof,
                    isom1_plan,
                    extra_tofs,
                    rows: ms1_rows,
                    mono_row_pos,
                    iso1_row_pos,
                    iso2_row_pos,
                })
            };

            CandPlan {
                g0,
                g1,
                c0,
                t_apex,
                centre_c,
                band,
                shared_axis_id,
                grid_k_apex,
                row_plans,
                frag_groups,
                frag_base: 0,
                ms1_base: 0,
                ms1_extra_base: 0,
                ms1,
            }
        })
        .collect();

    // Prefix-sum global fragment groups, fragments, and MS1 slots into flat scratch buffers.
    let mut frag_groups: Vec<FragGridGroup> = Vec::new();
    let mut frag_meta: Vec<FragMeta> = Vec::new();
    scratch.frag_pt_off.clear();
    scratch.frag_pt_off.push(0);
    let mut total_frag_pts = 0usize;

    scratch.ms2_counts.clear();
    scratch.ms2_counts.resize(ms2_fi.len(), 0);
    scratch.ms2_slot.clear();
    scratch.ms2_slot.resize(ms2_fi.len(), u32::MAX);
    let mut total_ms2_visits = 0usize;

    for pl in &mut plans {
        pl.frag_base = frag_meta.len();
        let pmz_c = if pl.c0 < pmz.len() {
            pmz[pl.c0]
        } else {
            f64::NAN
        };
        for lfg in &mut pl.frag_groups {
            let frag_lo = frag_meta.len();
            for fp in &lfg.frags {
                frag_meta.push(FragMeta {
                    tof: fp.tof,
                    apex_lo: fp.apex_lo,
                });
                total_frag_pts += fp.pts_len;
                scratch.frag_pt_off.push(total_frag_pts);
            }
            let frag_hi = frag_meta.len();
            frag_groups.push(FragGridGroup {
                frag_lo,
                frag_hi,
                pmz: pmz_c,
                band: pl.band,
                single_scans: lfg.single_scans.take(),
            });
            for &(j, _, _) in &lfg.visits {
                scratch.ms2_counts[j as usize] += 1;
                total_ms2_visits += 1;
            }
        }
    }
    let total_frags = frag_meta.len();
    scratch.frag_int_vals.clear();
    scratch.frag_int_vals.resize(total_frag_pts, 0.0);
    scratch.frag_im_vals.clear();
    scratch.frag_im_vals.resize(total_frag_pts, 0.0);
    scratch.frag_events.clear();
    scratch.frag_events.resize(total_frags, 0);
    scratch.frag_apex.clear();
    scratch
        .frag_apex
        .resize(total_frags, [Sum::default(); APEX_MZ_SLOTS]);

    // Phase 2: Frame-major MS2 pass.
    if total_ms2_visits > 0 && !frag_groups.is_empty() {
        let mut active_ms2: Vec<usize> = Vec::new();
        let mut ms2_offsets: Vec<usize> = Vec::new();
        let mut acc = 0usize;
        for (j, &cnt) in scratch.ms2_counts.iter().enumerate() {
            if cnt > 0 {
                scratch.ms2_slot[j] = active_ms2.len() as u32;
                active_ms2.push(j);
                ms2_offsets.push(acc);
                acc += cnt as usize;
            }
        }
        ms2_offsets.push(acc);
        let mut ms2_cursor = ms2_offsets[..active_ms2.len()].to_vec();
        let mut ms2_visits: Vec<Ms2Visit> = Vec::with_capacity(acc);
        ms2_visits.resize_with(acc, || Ms2Visit {
            group_id: 0,
            point_idx: 0,
            need_tof: false,
        });
        let mut gid = 0u32;
        for pl in &plans {
            for lfg in &pl.frag_groups {
                for &(j, p, need_tof) in &lfg.visits {
                    let s = scratch.ms2_slot[j as usize] as usize;
                    let pos = ms2_cursor[s];
                    ms2_visits[pos] = Ms2Visit {
                        group_id: gid,
                        point_idx: p,
                        need_tof,
                    };
                    ms2_cursor[s] = pos + 1;
                }
                gid += 1;
            }
        }
        let ms2_hits: Vec<Ms2WorkerOut> = (0..active_ms2.len())
            .into_par_iter()
            .map(|a| {
                let j = active_ms2[a];
                let frame = frames[ms2_fi[j]].as_ref().expect("checked in Phase 1");
                let mut one_buf = [(0usize, 0usize); 1];
                let mut pts = Vec::new();
                let mut apex = Vec::new();
                for v in &ms2_visits[ms2_offsets[a]..ms2_offsets[a + 1]] {
                    let fg = &frag_groups[v.group_id as usize];
                    let dynamic_scans = if fg.single_scans.is_none() {
                        Some(slot_scans_small(frame.quad(), fg.pmz, fg.band))
                    } else {
                        None
                    };
                    let scans_ref = fg
                        .single_scans
                        .as_ref()
                        .or(dynamic_scans.as_ref())
                        .expect("one set");
                    if scans_ref.is_empty() {
                        continue;
                    }
                    let sc = scans_ref.as_slice(&mut one_buf);
                    for (off, fm) in frag_meta[fg.frag_lo..fg.frag_hi].iter().enumerate() {
                        let fid = fg.frag_lo + off;
                        if v.need_tof {
                            let s = sum_events(frame, sc, fm.tof.0, fm.tof.1, scan_im);
                            if s.inten > 0.0 {
                                pts.push(FragPointHit {
                                    frag_id: fid as u32,
                                    point_idx: v.point_idx,
                                    int: s.inten as f32,
                                    im: (s.imw / s.inten) as f32,
                                    n: s.n,
                                });
                                apex.push(FragApexHit {
                                    frag_id: fid as u32,
                                    slot: (v.point_idx as usize - fm.apex_lo) as u8,
                                    sum: s,
                                });
                            }
                        } else {
                            let s = sum_events_no_tof(frame, sc, fm.tof.0, fm.tof.1, scan_im);
                            if s.inten > 0.0 {
                                pts.push(FragPointHit {
                                    frag_id: fid as u32,
                                    point_idx: v.point_idx,
                                    int: s.inten as f32,
                                    im: (s.imw / s.inten) as f32,
                                    n: s.n,
                                });
                            }
                        }
                    }
                }
                Ms2WorkerOut { pts, apex }
            })
            .collect();
        for out in ms2_hits {
            for h in out.pts {
                let fid = h.frag_id as usize;
                let idx = scratch.frag_pt_off[fid] + h.point_idx as usize;
                scratch.frag_int_vals[idx] = h.int;
                scratch.frag_im_vals[idx] = h.im;
                scratch.frag_events[fid] += h.n as u64;
            }
            for h in out.apex {
                scratch.frag_apex[h.frag_id as usize][h.slot as usize] = h.sum;
            }
        }
    }

    // Phase 3: Frame-major MS1 pass.
    scratch.ms1_counts.clear();
    scratch.ms1_counts.resize(ms1_fi.len(), 0);
    scratch.ms1_slot.clear();
    scratch.ms1_slot.resize(ms1_fi.len(), u32::MAX);
    let mut ms1_metas: Vec<Ms1CandMeta> = Vec::new();
    let mut total_ms1_slots = 0usize;
    let mut total_extra_slots = 0usize;
    let mut total_ms1_visits = 0usize;
    for pl in &mut plans {
        if let Some(m) = &pl.ms1 {
            let uniq_len = m.uniq_ms1.len();
            let global_base = total_ms1_slots;
            pl.ms1_base = global_base;
            pl.ms1_extra_base = total_extra_slots;
            total_ms1_slots += uniq_len;
            let mut extra_tofs = Vec::with_capacity(m.extra_tofs.len());
            for &tof in &m.extra_tofs {
                extra_tofs.push((total_extra_slots, tof));
                total_extra_slots += uniq_len;
            }
            for &k in &m.uniq_ms1 {
                scratch.ms1_counts[k as usize] += 1;
                total_ms1_visits += 1;
            }
            ms1_metas.push(Ms1CandMeta {
                band: pl.band,
                mono_tof: m.mono_tof,
                iso1_tof: m.iso1_tof,
                iso2_tof: m.iso2_tof,
                isom1_tof: m.isom1_plan.map(|x| x.2),
                extra_tofs,
                global_base,
            });
        }
    }
    scratch.mono_sums.clear();
    scratch.mono_sums.resize(total_ms1_slots, Sum::default());
    scratch.iso1_sums.clear();
    scratch.iso1_sums.resize(total_ms1_slots, (0.0, 0));
    scratch.iso2_sums.clear();
    scratch.iso2_sums.resize(total_ms1_slots, (0.0, 0));
    scratch.isom1_vals.clear();
    scratch.isom1_vals.resize(total_ms1_slots, 0.0);
    scratch.extra_sums.clear();
    scratch.extra_sums.resize(total_extra_slots, Sum::default());

    if total_ms1_visits > 0 && !ms1_metas.is_empty() {
        let mut active_ms1: Vec<usize> = Vec::new();
        let mut ms1_offsets: Vec<usize> = Vec::new();
        let mut acc = 0usize;
        for (k, &cnt) in scratch.ms1_counts.iter().enumerate() {
            if cnt > 0 {
                scratch.ms1_slot[k] = active_ms1.len() as u32;
                active_ms1.push(k);
                ms1_offsets.push(acc);
                acc += cnt as usize;
            }
        }
        ms1_offsets.push(acc);
        let mut ms1_cursor = ms1_offsets[..active_ms1.len()].to_vec();
        let mut ms1_visits: Vec<Ms1Visit> = Vec::with_capacity(acc);
        ms1_visits.resize_with(acc, || Ms1Visit {
            cand_ms1_id: 0,
            local_idx: 0,
            flags: 0,
        });
        let mut cid_ms1 = 0u32;
        for pl in &plans {
            if let Some(m) = &pl.ms1 {
                for (li, (&k, &flags)) in m.uniq_ms1.iter().zip(&m.need_flags).enumerate() {
                    let s = scratch.ms1_slot[k as usize] as usize;
                    let pos = ms1_cursor[s];
                    ms1_visits[pos] = Ms1Visit {
                        cand_ms1_id: cid_ms1,
                        local_idx: li as u32,
                        flags,
                    };
                    ms1_cursor[s] = pos + 1;
                }
                cid_ms1 += 1;
            }
        }
        let ms1_hits: Vec<Ms1WorkerOut> = (0..active_ms1.len())
            .into_par_iter()
            .map(|a| {
                let k = active_ms1[a];
                let frame = frames[ms1_fi[k]].as_ref().expect("checked in Phase 1");
                let mut mono = Vec::new();
                let mut iso = Vec::new();
                let mut extra = Vec::new();
                for v in &ms1_visits[ms1_offsets[a]..ms1_offsets[a + 1]] {
                    let cm = &ms1_metas[v.cand_ms1_id as usize];
                    let band = [cm.band];
                    let global_idx = (cm.global_base + v.local_idx as usize) as u32;
                    if let Some(tof) = cm.mono_tof {
                        if (v.flags & 1) != 0 {
                            let s = sum_events(frame, &band, tof.0, tof.1, scan_im);
                            if s.inten > 0.0 {
                                mono.push(Ms1MonoHit {
                                    global_idx,
                                    n: s.n,
                                    inten: s.inten,
                                    imw: s.imw,
                                    tofw: s.tofw,
                                });
                            }
                        } else {
                            let (inten, tofw, n) =
                                sum_events_tof_n(frame, &band, tof.0, tof.1, n_scans);
                            if inten > 0.0 {
                                mono.push(Ms1MonoHit {
                                    global_idx,
                                    n,
                                    inten,
                                    imw: 0.0,
                                    tofw,
                                });
                            }
                        }
                    }
                    if let Some(tof) = cm.iso1_tof {
                        let (inten, n) = sum_events_inten_n(frame, &band, tof.0, tof.1, n_scans);
                        if inten > 0.0 {
                            iso.push(Ms1IsoHit {
                                global_idx,
                                which: 1,
                                inten,
                                n,
                            });
                        }
                    }
                    if let Some(tof) = cm.iso2_tof {
                        let (inten, n) = sum_events_inten_n(frame, &band, tof.0, tof.1, n_scans);
                        if inten > 0.0 {
                            iso.push(Ms1IsoHit {
                                global_idx,
                                which: 2,
                                inten,
                                n,
                            });
                        }
                    }
                    if (v.flags & 2) != 0 {
                        if let Some(tof) = cm.isom1_tof {
                            let (inten, _) =
                                sum_events_inten_n(frame, &band, tof.0, tof.1, n_scans);
                            if inten > 0.0 {
                                iso.push(Ms1IsoHit {
                                    global_idx,
                                    which: 3,
                                    inten,
                                    n: 0,
                                });
                            }
                        }
                    }
                    for &(extra_base, tof) in &cm.extra_tofs {
                        let s = sum_events(frame, &band, tof.0, tof.1, scan_im);
                        if s.inten > 0.0 {
                            extra.push(Ms1ExtraHit {
                                extra_global_idx: (extra_base + v.local_idx as usize) as u32,
                                sum: s,
                            });
                        }
                    }
                }
                Ms1WorkerOut { mono, iso, extra }
            })
            .collect();
        for out in ms1_hits {
            for h in out.mono {
                scratch.mono_sums[h.global_idx as usize] = Sum {
                    inten: h.inten,
                    imw: h.imw,
                    tofw: h.tofw,
                    n: h.n,
                };
            }
            for h in out.iso {
                let gi = h.global_idx as usize;
                match h.which {
                    1 => scratch.iso1_sums[gi] = (h.inten, h.n),
                    2 => scratch.iso2_sums[gi] = (h.inten, h.n),
                    3 => scratch.isom1_vals[gi] = h.inten,
                    _ => {}
                }
            }
            for h in out.extra {
                scratch.extra_sums[h.extra_global_idx as usize] = h.sum;
            }
        }
    }

    // Phase 4: Parallel candidate finalization & v2 trimming borrowing flat scratch buffers.
    let frag_pt_off = &scratch.frag_pt_off;
    let frag_int_vals = &scratch.frag_int_vals;
    let frag_im_vals = &scratch.frag_im_vals;
    let frag_events = &scratch.frag_events;
    let frag_apex = &scratch.frag_apex;
    let mono_sums = &scratch.mono_sums;
    let iso1_sums = &scratch.iso1_sums;
    let iso2_sums = &scratch.iso2_sums;
    let isom1_vals = &scratch.isom1_vals;
    let extra_sums = &scratch.extra_sums;

    plans
        .par_iter()
        .map_init(Phase4Scratch::default, |ps, pl| {
            let shared_win_span = match (pad_win, pl.shared_axis_id) {
                (Some((lo, hi)), Some(aid)) if pl.c0 < lo.len() => {
                    chromatograms::window_span(span.axis(aid), lo[pl.c0], hi[pl.c0])
                }
                _ => 0..0,
            };
            let mut local_fg_base = Vec::with_capacity(pl.frag_groups.len());
            let mut off = 0usize;
            for lfg in &pl.frag_groups {
                local_fg_base.push(off);
                off += lfg.frags.len();
            }
            let mut rows = Vec::with_capacity(pl.g1 - pl.g0);
            let mut cand_int_vals = Vec::new();
            let mut cand_im_vals = Vec::new();
            let mut apex = Apex::new(span.cid[pl.g0]);
            let mut mono_found = false;
            let mut iso1_found = false;
            let mut ms1_ranges_aid: u32 = AXIS_EMPTY;

            for rp in &pl.row_plans {
                match *rp {
                    RowPlan::Copy => {
                        let r = pl.g0 + rows.len();
                        emit_copy_row(
                            span,
                            r,
                            pl,
                            layout,
                            pad_win,
                            &shared_win_span,
                            &mut cand_int_vals,
                            &mut cand_im_vals,
                            &mut apex,
                            &mut rows,
                        );
                    }
                    RowPlan::Frag {
                        local_group_idx,
                        idx_in_group,
                    } => {
                        let lfg = &pl.frag_groups[local_group_idx];
                        let fp = &lfg.frags[idx_in_group];
                        let fid = pl.frag_base + local_fg_base[local_group_idx] + idx_in_group;
                        let (pt0, pt1) = (frag_pt_off[fid], frag_pt_off[fid + 1]);
                        let f_int = &frag_int_vals[pt0..pt1];
                        let f_im = &frag_im_vals[pt0..pt1];
                        if fp.lent {
                            let inside = match pad_win {
                                Some((lo, _)) if pl.c0 < lo.len() => {
                                    &f_int[shared_win_span.clone()]
                                }
                                _ => f_int,
                            };
                            if !inside.iter().any(|&x| x > 0.0) {
                                emit_copy_row(
                                    span,
                                    fp.row_idx,
                                    pl,
                                    layout,
                                    pad_win,
                                    &shared_win_span,
                                    &mut cand_int_vals,
                                    &mut cand_im_vals,
                                    &mut apex,
                                    &mut rows,
                                );
                                continue;
                            }
                        }
                        let out_aid = if fp.lent {
                            pl.shared_axis_id.expect("lent requires shared grid")
                        } else {
                            span.axis_id[fp.row_idx]
                        };
                        let pts = span.axis(out_aid);
                        let (mut w, mut tofw) = (0.0f64, 0.0f64);
                        let mut at_apex = Sum::default();
                        if let Some(k_apex) = fp.k_apex {
                            let apex_arr = &frag_apex[fid];
                            for (slot, &s) in
                                apex_arr.iter().enumerate().take(fp.apex_hi - fp.apex_lo)
                            {
                                if s.inten > 0.0 {
                                    w += s.inten;
                                    tofw += s.tofw;
                                }
                                if fp.apex_lo + slot == k_apex {
                                    at_apex = s;
                                }
                            }
                        }
                        let raw_mz = (w > 0.0).then(|| mz_of(tofw / w));
                        if pl.t_apex.is_finite() && !span.is_ms1_broad(fp.row_idx) {
                            let v = fp
                                .k_apex
                                .and_then(|k| f_int.get(k))
                                .map_or(0.0, |&x| x as f64);
                            apex.rebuilt += 1;
                            apex.inten += v;
                            apex.add_fragment_im(at_apex, pl.centre_c);
                            let has_pos = match pad_win {
                                Some((lo, hi)) if pl.c0 < lo.len() => {
                                    let sp = if Some(out_aid) == pl.shared_axis_id {
                                        shared_win_span.clone()
                                    } else {
                                        chromatograms::window_span(pts, lo[pl.c0], hi[pl.c0])
                                    };
                                    f_int[sp].iter().any(|&x| x > 0.0)
                                }
                                _ => f_int.iter().any(|&x| x > 0.0),
                            };
                            apex.n_matched += has_pos as i32;
                        }
                        let (trace_offset, trace_len, stored_len, im_stored_len) = match layout {
                            Layout::V1 => {
                                cand_int_vals.extend_from_slice(f_int);
                                cand_im_vals.extend_from_slice(f_im);
                                (0, pts.len() as u32, f_int.len() as u32, f_im.len() as u32)
                            }
                            Layout::V2 => {
                                let (lo, hi) = chromatograms::stored_run(f_int);
                                cand_int_vals.extend_from_slice(&f_int[lo..hi]);
                                cand_im_vals.extend_from_slice(&f_im[lo..hi]);
                                let slen = (hi - lo) as u32;
                                (lo as u32, pts.len() as u32, slen, slen)
                            }
                        };
                        rows.push(RowMeta {
                            kind: Kind::Frag,
                            out_axis_id: out_aid,
                            trace_offset,
                            trace_len,
                            stored_len,
                            im_stored_len,
                            obs_mz: raw_mz.filter(|m| m.is_finite()),
                            ms1_residual_ppm: None,
                            events: frag_events[fid],
                            misses: lfg.grid_misses,
                            recovered: fp.lent,
                        });
                    }
                    RowPlan::Ms1 { local_ms1_idx } => {
                        let m = pl.ms1.as_ref().expect("Ms1 row requires Ms1 plan");
                        let mr = &m.rows[local_ms1_idx];
                        let aid = span.axis_id[mr.row_idx];
                        let pts = span.axis(aid);
                        let uniq = &m.uniq_ms1;
                        let ul = uniq.len();
                        let is_mono_slot = m.mono_row_pos == Some(local_ms1_idx);
                        let is_iso1_slot = m.iso1_row_pos == Some(local_ms1_idx);
                        let is_iso2_slot = m.iso2_row_pos == Some(local_ms1_idx);
                        if aid != ms1_ranges_aid {
                            ps.ms1_ranges.clear();
                            ps.ms1_ranges.reserve(pts.len());
                            let mut rt_cur = 0usize;
                            let mut row_cursor = 0usize;
                            for &tf in pts {
                                let nb = ms1_neighbours(
                                    nearest_index_cursor(ms1_rt, tf as f64, &mut rt_cur),
                                    half1,
                                    ms1_rt.len(),
                                );
                                if nb.is_empty() {
                                    ps.ms1_ranges.push((0, 0));
                                } else {
                                    let (nb_lo, nb_hi) = (*nb.start(), *nb.end());
                                    let mut pos = if row_cursor < ul
                                        && (uniq[row_cursor] as usize) <= nb_lo
                                    {
                                        let mut idx = row_cursor;
                                        while idx < ul && (uniq[idx] as usize) < nb_lo {
                                            idx += 1;
                                        }
                                        idx
                                    } else {
                                        uniq.partition_point(|&k| (k as usize) < nb_lo)
                                    };
                                    row_cursor = pos;
                                    let start = pos;
                                    while pos < ul && (uniq[pos] as usize) <= nb_hi {
                                        pos += 1;
                                    }
                                    ps.ms1_ranges.push((start, pos));
                                }
                            }
                            ms1_ranges_aid = aid;
                        }
                        let ms_mono = &mono_sums[pl.ms1_base..pl.ms1_base + ul];
                        let ms_iso1 = &iso1_sums[pl.ms1_base..pl.ms1_base + ul];
                        let ms_iso2 = &iso2_sums[pl.ms1_base..pl.ms1_base + ul];
                        let ms_extra = &extra_sums
                            [pl.ms1_extra_base..pl.ms1_extra_base + m.extra_tofs.len() * ul];
                        ps.ms1_int_buf.clear();
                        ps.ms1_int_buf.reserve(pts.len());
                        let mut events = 0u64;
                        let (mut w, mut tofw) = (0.0f64, 0.0f64);
                        let mut at_apex = Sum::default();
                        for (p, &(pos_start, pos_end)) in ps.ms1_ranges.iter().enumerate() {
                            let mut best_inten = 0.0f64;
                            let mut best_n = 0u32;
                            let mut best_tofw = 0.0f64;
                            let mut best_imw = 0.0f64;
                            for pos in pos_start..pos_end {
                                let (inten, n, tw, iw) = if is_mono_slot {
                                    let s = ms_mono[pos];
                                    (s.inten, s.n, s.tofw, s.imw)
                                } else if is_iso1_slot {
                                    let (i, n) = ms_iso1[pos];
                                    (i, n, 0.0, 0.0)
                                } else if is_iso2_slot {
                                    let (i, n) = ms_iso2[pos];
                                    (i, n, 0.0, 0.0)
                                } else {
                                    let ei = mr.extra_idx.expect("extra row idx");
                                    let s = ms_extra[ei * ul + pos];
                                    (s.inten, s.n, s.tofw, s.imw)
                                };
                                if inten > best_inten {
                                    best_inten = inten;
                                    best_n = n;
                                    best_tofw = tw;
                                    best_imw = iw;
                                }
                            }
                            events += best_n as u64;
                            let hit = best_inten > 0.0;
                            ps.ms1_int_buf
                                .push(if hit { best_inten as f32 } else { 0.0 });
                            if mr.k_apex == Some(p) {
                                at_apex = Sum {
                                    inten: best_inten,
                                    imw: best_imw,
                                    tofw: best_tofw,
                                    n: best_n,
                                };
                            }
                            if hit {
                                w += best_inten;
                                tofw += best_tofw;
                            }
                        }
                        if pl.t_apex.is_finite() {
                            let v = mr
                                .k_apex
                                .and_then(|k| ps.ms1_int_buf.get(k))
                                .map_or(0.0, |&x| x as f64);
                            match mr.role {
                                Ms1Role::Mono => {
                                    apex.ms1[0] = Some(v);
                                    apex.ms1_im =
                                        (at_apex.inten > 0.0).then(|| at_apex.imw / at_apex.inten);
                                    mono_found = true;
                                }
                                Ms1Role::Iso1 => {
                                    apex.ms1[1] = Some(v);
                                    iso1_found = true;
                                }
                                Ms1Role::Iso2 => apex.ms1[2] = Some(v),
                                Ms1Role::Other => {}
                            }
                        }
                        let raw_mz = (w > 0.0).then(|| mz_of(tofw / w));
                        let ms1_residual_ppm = raw_mz
                            .filter(|_| mr.role == Ms1Role::Mono)
                            .map(|mz| (mz - span.fmz[mr.row_idx]) / span.fmz[mr.row_idx] * 1e6);
                        let stored_im = span.stored_im(mr.row_idx);
                        let (trace_offset, trace_len, stored_len, im_stored_len) = match layout {
                            Layout::V1 => {
                                cand_int_vals.extend_from_slice(&ps.ms1_int_buf);
                                cand_im_vals.extend_from_slice(stored_im);
                                (
                                    0,
                                    pts.len() as u32,
                                    ps.ms1_int_buf.len() as u32,
                                    stored_im.len() as u32,
                                )
                            }
                            Layout::V2 => {
                                let (lo, hi) = chromatograms::stored_run(&ps.ms1_int_buf);
                                cand_int_vals.extend_from_slice(&ps.ms1_int_buf[lo..hi]);
                                let in_off = span.trace_offset[mr.row_idx] as usize;
                                let im_len = if lo < hi {
                                    append_dense_slice(
                                        stored_im,
                                        in_off,
                                        lo,
                                        hi,
                                        &mut cand_im_vals,
                                    );
                                    (hi - lo) as u32
                                } else {
                                    0
                                };
                                (lo as u32, pts.len() as u32, (hi - lo) as u32, im_len)
                            }
                        };
                        rows.push(RowMeta {
                            kind: Kind::Ms1,
                            out_axis_id: aid,
                            trace_offset,
                            trace_len,
                            stored_len,
                            im_stored_len,
                            obs_mz: None,
                            ms1_residual_ppm,
                            events,
                            misses: 0,
                            recovered: false,
                        });
                    }
                }
            }

            if pl.t_apex.is_finite() && mono_found && iso1_found {
                if let Some(m) = &pl.ms1 {
                    if let Some((k_m1, rm, _)) = m.isom1_plan {
                        let ul = m.uniq_ms1.len();
                        let nb = ms1_neighbours(
                            nearest_index(ms1_rt, span.rt_slice(rm)[k_m1] as f64),
                            half1,
                            ms1_rt.len(),
                        );
                        let mut best = 0.0f64;
                        if !nb.is_empty() {
                            let (nb_lo, nb_hi) = (*nb.start(), *nb.end());
                            let mut pos = m.uniq_ms1.partition_point(|&k| (k as usize) < nb_lo);
                            let ms_isom1 = &isom1_vals[pl.ms1_base..pl.ms1_base + ul];
                            while pos < ul && (m.uniq_ms1[pos] as usize) <= nb_hi {
                                let val = ms_isom1[pos];
                                if val > best {
                                    best = val;
                                }
                                pos += 1;
                            }
                        }
                        apex.ms1_m1 = Some(best);
                    }
                }
            }

            CandOut {
                rows,
                int_vals: cand_int_vals,
                im_vals: cand_im_vals,
                apex,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn sum_subspan_frame_major(
    span: &SpanIn,
    sub_groups: &[(usize, usize)],
    frames: &[Option<TofFrame>],
    ms1_rt: &[f64],
    ms1_fi: &[usize],
    ms2_rt: &[f64],
    ms2_fi: &[usize],
    ms2_quad_id: &[u32],
    quad_table: &[Arc<QuadrupoleSettings>],
    scan_im: &[f64],
    pmz: &[f64],
    centre: &[f64],
    apex_rt: &[f64],
    raw: &RawTdf,
    mass_off: &MassOffset,
    ftol: f64,
    prec_tol: f64,
    hw: f64,
    half1: usize,
    retrace_ms1: bool,
    layout: Layout,
    skeleton: Option<Skeleton>,
    lost_skeleton_rows: &AtomicU64,
    pad_win: Option<&(Vec<f64>, Vec<f64>)>,
    scratch: &mut FrameMajorScratch,
) -> Vec<CandOut> {
    sum_subspan_frame_major_with(
        span,
        sub_groups,
        frames,
        ms1_rt,
        ms1_fi,
        ms2_rt,
        ms2_fi,
        ms2_quad_id,
        quad_table,
        scan_im,
        pmz,
        centre,
        apex_rt,
        &|lo, hi| tof_window(raw, lo, hi),
        &|t| raw.mz_of(t),
        mass_off,
        ftol,
        prec_tol,
        hw,
        half1,
        retrace_ms1,
        layout,
        skeleton,
        lost_skeleton_rows,
        pad_win,
        scratch,
    )
}

/// What [`patch_psms`] changed.
#[derive(Default)]
struct PatchStats {
    rows: u64,
    repicked: u64,
    moved: u64,
    refreshed_fragment_scalars: u64,
    refreshed_ms1_scalars: u64,
    /// Re-picked rows whose `apex_im_mad` or `ms1_apex_im` was read again at the new apex.
    refreshed_im_scalars: u64,
    refreshed_isom1: u64,
    without_record: u64,
}

/// The column `name` of `batch` as `T`.
fn col<'b, T: 'static>(batch: &'b RecordBatch, name: &str) -> Result<&'b T> {
    let i = batch
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("psms_extracted has no column '{name}'"))?;
    batch
        .column(i)
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| anyhow!("psms_extracted column '{name}' has an unexpected type"))
}

/// Patch `psms_extracted` (`input`, written to `output`, which may be `input` itself),
/// once: `apex_rt` and `apex_im` of the re-picked
/// candidates (`picks`), the apex scalars of every rank-0 row whose candidate has an apex
/// record (`apex`). Every other value, the columns' order and the rows' order are kept. A rank-0 row without an
/// apex record keeps extract's values (counted, and warned about by the caller).
///
/// The null rule of the MS1 scalars: a value refreshed from a rebuilt row is written, and
/// stays null only where extract had none and the raw trace has no signal there either.
/// `ms1_isom1` follows it, from the raw M-1 sum.
///
/// The 1/K0 evidence of a re-picked row is read at its new apex: `apex_im_mad` where its
/// fragment rows were rebuilt and `ms1_apex_im` where its `ms1_mono` row was, each null
/// without raw signal at the apex point, as extract writes null without a matched peak. A
/// row that was not re-picked keeps both: extract read them at the apex and around the
/// `apex_im` the row still has. `apex_im_mad`, `ms1_apex_im` and `ms1_isom1` are patched
/// where the table has them (an older table may not).
fn patch_psms(
    input: &str,
    output: &str,
    picks: &[(u32, f64, f64)],
    apex: &[ApexRow],
) -> Result<(Written, PatchStats)> {
    let tf = TableFile::open(input)?;
    let rg = tf
        .row_group_rows()
        .first()
        .copied()
        .unwrap_or(1 << 16)
        .max(1);
    let mut reader = tf.batches(None, 1 << 16)?;
    let schema = reader.schema();
    let mut w = BatchWriter::with_options(
        output,
        schema.clone(),
        WriteOptions::new().row_group_rows(rg).content_hash(),
    )?;
    let pick_of = |c: u32| -> Option<(f64, f64)> {
        picks
            .binary_search_by_key(&c, |x| x.0)
            .ok()
            .map(|i| (picks[i].1, picks[i].2))
    };
    let apex_of = |c: u32| -> Option<&ApexRow> {
        apex.binary_search_by_key(&c, |x| x.cid)
            .ok()
            .map(|i| &apex[i])
    };
    let mut st = PatchStats::default();
    for batch in &mut reader {
        let batch = batch?;
        let n = batch.num_rows();
        let cid = col::<UInt32Array>(&batch, "candidate_id")?;
        let rank = col::<Int32Array>(&batch, "peak_rank")?;
        let rt = col::<Float64Array>(&batch, "apex_rt")?;
        let im = col::<Float64Array>(&batch, "apex_im")?;
        let ai = col::<Float32Array>(&batch, "apex_intensity")?;
        let nm = col::<Int32Array>(&batch, "n_matched_fragments")?;
        let ms1: Vec<&Float64Array> = ["ms1_mono", "ms1_iso1", "ms1_iso2"]
            .iter()
            .map(|c| col::<Float64Array>(&batch, c))
            .collect::<Result<_>>()?;
        // `apex_im_mad`, `ms1_apex_im`, `ms1_isom1`: patched where the table has them.
        const EXTRA: [&str; 3] = ["apex_im_mad", "ms1_apex_im", "ms1_isom1"];
        let extra: Vec<Option<&Float64Array>> = EXTRA
            .iter()
            .map(|c| match schema.index_of(c) {
                Ok(_) => col::<Float64Array>(&batch, c).map(Some),
                Err(_) => Ok(None),
            })
            .collect::<Result<_>>()?;
        let (mut new_rt, mut new_im, mut new_ai, mut new_nm) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut new_ms1: [Vec<Option<f64>>; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
        let mut new_extra: [Vec<Option<f64>>; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
        for r in 0..n {
            let c = cid.value(r);
            let old_im = im.is_valid(r).then(|| im.value(r));
            let old_ms1: [Option<f64>; 3] =
                std::array::from_fn(|j| ms1[j].is_valid(r).then(|| ms1[j].value(r)));
            let (mut t, mut m) = (rt.value(r), old_im);
            let (mut a, mut k) = (ai.value(r), nm.value(r));
            let mut v_ms1 = old_ms1;
            // [apex_im_mad, ms1_apex_im, ms1_isom1], extract's unless patched below.
            let mut v_extra: [Option<f64>; 3] = std::array::from_fn(|j| {
                extra[j].and_then(|arr| arr.is_valid(r).then(|| arr.value(r)))
            });
            if rank.value(r) == 0 {
                let picked = pick_of(c);
                if let Some((pt, pm)) = picked {
                    st.repicked += 1;
                    st.moved += (pt != t) as u64;
                    (t, m) = (pt, Some(pm));
                }
                match apex_of(c) {
                    Some(rec) => {
                        let rec_frag = rec.frag();
                        let rec_ms1_0 = rec.ms1(0);
                        if picked.is_some() {
                            if rec_frag.is_some() {
                                v_extra[0] = rec.im_mad();
                            }
                            if rec_ms1_0.is_some() {
                                v_extra[1] = rec.ms1_im();
                            }
                            st.refreshed_im_scalars +=
                                (rec_frag.is_some() || rec_ms1_0.is_some()) as u64;
                        }
                        if let Some(x) = rec.ms1_m1() {
                            st.refreshed_isom1 += 1;
                            if v_extra[2].is_some() || x > 0.0 {
                                v_extra[2] = Some(x);
                            }
                        }
                        if let Some((ra, rk)) = rec_frag {
                            (a, k) = (ra, rk);
                            st.refreshed_fragment_scalars += 1;
                        }
                        let mut any = false;
                        for (j, slot) in v_ms1.iter_mut().enumerate() {
                            if let Some(x) = rec.ms1(j) {
                                any = true;
                                if old_ms1[j].is_some() || x > 0.0 {
                                    *slot = Some(x);
                                }
                            }
                        }
                        st.refreshed_ms1_scalars += any as u64;
                    }
                    None => st.without_record += 1,
                }
            }
            new_rt.push(t);
            new_im.push(m);
            new_ai.push(a);
            new_nm.push(k);
            for (dst, v) in new_ms1.iter_mut().zip(v_ms1) {
                dst.push(v);
            }
            for (dst, v) in new_extra.iter_mut().zip(v_extra) {
                dst.push(v);
            }
        }
        let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
        let set = |cols: &mut Vec<ArrayRef>, name: &str, a: ArrayRef| -> Result<()> {
            let i = schema
                .index_of(name)
                .map_err(|_| anyhow!("psms_extracted has no column '{name}'"))?;
            cols[i] = a;
            Ok(())
        };
        set(&mut cols, "apex_rt", Arc::new(Float64Array::from(new_rt)))?;
        set(&mut cols, "apex_im", Arc::new(Float64Array::from(new_im)))?;
        set(
            &mut cols,
            "apex_intensity",
            Arc::new(Float32Array::from(new_ai)),
        )?;
        set(
            &mut cols,
            "n_matched_fragments",
            Arc::new(Int32Array::from(new_nm)),
        )?;
        for (name, v) in ["ms1_mono", "ms1_iso1", "ms1_iso2"].iter().zip(new_ms1) {
            set(&mut cols, name, Arc::new(Float64Array::from(v)))?;
        }
        for ((name, v), has) in EXTRA.iter().zip(new_extra).zip(&extra) {
            if has.is_some() {
                set(&mut cols, name, Arc::new(Float64Array::from(v)))?;
            }
        }
        w.write(&RecordBatch::try_new(schema.clone(), cols)?)?;
        st.rows += n as u64;
    }
    // Every handle on the input goes before the new file takes its place.
    drop(reader);
    drop(tf);
    Ok((w.close_hashed()?, st))
}

enum F64Col<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
}

impl<'a> F64Col<'a> {
    fn of(batch: &'a RecordBatch, name: &str) -> Result<Self> {
        let i = batch
            .schema()
            .index_of(name)
            .map_err(|_| anyhow!("run_windows has no column '{name}'"))?;
        let col = batch.column(i);
        if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            Ok(F64Col::F64(a))
        } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            Ok(F64Col::F32(a))
        } else {
            bail!("run_windows column '{name}' is neither f64 nor f32")
        }
    }

    #[inline]
    fn get_req(&self, k: usize) -> f64 {
        match self {
            F64Col::F64(a) if !a.is_null(k) => a.value(k),
            F64Col::F32(a) if !a.is_null(k) => f64::from(a.value(k)),
            _ => f64::NAN,
        }
    }

    #[inline]
    fn get_opt(&self, k: usize) -> Option<f64> {
        match self {
            F64Col::F64(a) if !a.is_null(k) => Some(a.value(k)),
            F64Col::F32(a) if !a.is_null(k) => Some(f64::from(a.value(k))),
            _ => None,
        }
    }
}

struct RetraceWindows {
    rt_min: f64,
    rt_max: f64,
    pad_win: Option<(Vec<f64>, Vec<f64>)>,
    centre_own: Vec<f64>,
    im_bounds: Option<(Vec<f32>, Vec<f32>)>,
    rt_cal: Vec<f64>,
}

/// Stream `run_windows.parquet` directly without decoding `rt_pred_cal`, allocating `rt_lo`/
/// `rt_hi` only when `keep_rt_bounds` (`trace_pad > 0.0`) and `im_lo`/`im_hi` only when
/// `keep_im_bounds` (`retrace.repick`). Preserves `f32` widening, duplicate last-row-wins,
/// and NaN bound error checks.
#[allow(clippy::too_many_arguments)]
fn read_retrace_windows(
    path: &str,
    n_cand: usize,
    ex_bits: &[u64],
    unique_ex_in_range: usize,
    any_ex_oob: bool,
    keep_rt_bounds: bool,
    keep_im_bounds: bool,
    keep_rt_cal: bool,
) -> Result<RetraceWindows> {
    let rw = TableFile::open(path)?;
    let has_im_cols =
        rw.has_column("im_lo") && rw.has_column("im_hi") && rw.has_column("im_pred_cal");
    let has_rt_cal = keep_rt_cal && rw.has_column("rt_pred_cal");
    let mut cols = vec!["candidate_id", "rt_lo", "rt_hi"];
    if has_rt_cal {
        cols.push("rt_pred_cal");
    }
    if has_im_cols {
        cols.extend(["im_lo", "im_hi", "im_pred_cal"]);
    }
    let (mut rt_lo, mut rt_hi) = if keep_rt_bounds {
        (vec![f64::NEG_INFINITY; n_cand], vec![f64::INFINITY; n_cand])
    } else {
        (Vec::new(), Vec::new())
    };
    let mut seen_bits = if !keep_rt_bounds {
        vec![0u64; n_cand.div_ceil(64)]
    } else {
        Vec::new()
    };
    let mut seen_ex = 0usize;
    let mut dup_ex = false;
    let (mut stream_rt_min, mut stream_rt_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut centre_own = vec![f64::NAN; n_cand];
    let mut any_im_window = false;
    let (mut im_lo, mut im_hi) = if has_im_cols && keep_im_bounds {
        (vec![f32::NEG_INFINITY; n_cand], vec![f32::INFINITY; n_cand])
    } else {
        (Vec::new(), Vec::new())
    };
    let mut rt_cal = if has_rt_cal {
        vec![f64::NAN; n_cand]
    } else {
        Vec::new()
    };
    let mut row_base = 0usize;
    for b in rw.batches(Some(&cols), 1 << 16)? {
        let b = b?;
        let cid_idx = b
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow!("run_windows has no column 'candidate_id'"))?;
        let cid_col = b
            .column(cid_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("run_windows column 'candidate_id' is not u32"))?;
        if cid_col.null_count() > 0 {
            let r = (0..cid_col.len())
                .find(|&k| cid_col.is_null(k))
                .unwrap_or(0);
            bail!(
                "column 'candidate_id' in {path} has a null at row {}",
                row_base + r
            );
        }
        let lo_col = F64Col::of(&b, "rt_lo")?;
        let hi_col = F64Col::of(&b, "rt_hi")?;
        let rcal_col = if has_rt_cal {
            Some(F64Col::of(&b, "rt_pred_cal")?)
        } else {
            None
        };
        let (ilo_col, ihi_col, ipred_col) = if has_im_cols {
            (
                Some(F64Col::of(&b, "im_lo")?),
                Some(F64Col::of(&b, "im_hi")?),
                Some(F64Col::of(&b, "im_pred_cal")?),
            )
        } else {
            (None, None, None)
        };
        for k in 0..b.num_rows() {
            let i = row_base + k;
            let c = cid_col.value(k) as usize;
            let (ilv, ihv) = match (ilo_col.as_ref(), ihi_col.as_ref()) {
                (Some(il), Some(ih)) => {
                    let pair = (il.get_opt(k), ih.get_opt(k));
                    if pair.0.is_some() && pair.1.is_some() {
                        any_im_window = true;
                    }
                    pair
                }
                _ => (None, None),
            };
            if c >= n_cand {
                continue;
            }
            let rlo = lo_col.get_req(k);
            let rhi = hi_col.get_req(k);
            if rlo.is_nan() || rhi.is_nan() {
                bail!(
                    "run_windows row {i} (candidate_id {c}) has a NaN RT bound \
                     (rt_lo={rlo}, rt_hi={rhi}); an unbounded window must be written as \
                     -inf/+inf, because a NaN bound silently matches every scan instead \
                     of being rejected. Re-run rt-im-train to regenerate {path}"
                );
            }
            if keep_rt_bounds {
                rt_lo[c] = rlo;
                rt_hi[c] = rhi;
            } else if bit_get(ex_bits, c) {
                if !bit_get(&seen_bits, c) {
                    bit_set(&mut seen_bits, c);
                    seen_ex += 1;
                } else {
                    dup_ex = true;
                }
                if rlo.is_finite() && rhi.is_finite() {
                    stream_rt_min = stream_rt_min.min(rlo);
                    stream_rt_max = stream_rt_max.max(rhi);
                } else {
                    stream_rt_min = f64::NEG_INFINITY;
                    stream_rt_max = f64::INFINITY;
                }
            }
            if let Some(rc) = rcal_col.as_ref() {
                rt_cal[c] = rc.get_opt(k).unwrap_or(f64::NAN);
            }
            if let Some(ip) = ipred_col.as_ref() {
                centre_own[c] = ip.get_opt(k).unwrap_or(f64::NAN);
            }
            if let (Some(l), Some(h)) = (ilv, ihv) {
                if l.is_nan() || h.is_nan() {
                    bail!(
                        "run_windows row {i} (candidate_id {c}) has a NaN 1/K0 bound (im_lo={l}, \
                         im_hi={h}); re-run rt-im-train to regenerate {path}"
                    );
                }
                if keep_im_bounds {
                    im_lo[c] = l as f32;
                    im_hi[c] = h as f32;
                }
            }
        }
        row_base += b.num_rows();
    }
    let (rt_min, rt_max) = if keep_rt_bounds {
        if any_ex_oob {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            let (mut rmin, mut rmax) = (f64::INFINITY, f64::NEG_INFINITY);
            'outer: for (wi, &word) in ex_bits.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let c = (wi << 6) + tz;
                    let (lo, hi) = (rt_lo[c], rt_hi[c]);
                    if lo.is_finite() && hi.is_finite() {
                        rmin = rmin.min(lo);
                        rmax = rmax.max(hi);
                    } else {
                        (rmin, rmax) = (f64::NEG_INFINITY, f64::INFINITY);
                        break 'outer;
                    }
                }
            }
            (rmin, rmax)
        }
    } else if any_ex_oob || seen_ex < unique_ex_in_range {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else if dup_ex {
        let mut map: HashMap<usize, (f64, f64)> = HashMap::with_capacity(unique_ex_in_range);
        for b in rw.batches(Some(&["candidate_id", "rt_lo", "rt_hi"]), 1 << 16)? {
            let b = b?;
            let cid_idx = b
                .schema()
                .index_of("candidate_id")
                .map_err(|_| anyhow!("run_windows has no column 'candidate_id'"))?;
            let cid_col = b
                .column(cid_idx)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("run_windows column 'candidate_id' is not u32"))?;
            let lo_col = F64Col::of(&b, "rt_lo")?;
            let hi_col = F64Col::of(&b, "rt_hi")?;
            for k in 0..b.num_rows() {
                let c = cid_col.value(k) as usize;
                if c < n_cand && bit_get(ex_bits, c) {
                    map.insert(c, (lo_col.get_req(k), hi_col.get_req(k)));
                }
            }
        }
        let (mut rmin, mut rmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(lo, hi) in map.values() {
            if lo.is_finite() && hi.is_finite() {
                rmin = rmin.min(lo);
                rmax = rmax.max(hi);
            } else {
                (rmin, rmax) = (f64::NEG_INFINITY, f64::INFINITY);
                break;
            }
        }
        (rmin, rmax)
    } else {
        (stream_rt_min, stream_rt_max)
    };
    let pad_win = keep_rt_bounds.then_some((rt_lo, rt_hi));
    let im_bounds = if has_im_cols && any_im_window && keep_im_bounds {
        Some((im_lo, im_hi))
    } else {
        if !any_im_window {
            centre_own.fill(f64::NAN);
        }
        None
    };
    Ok(RetraceWindows {
        rt_min,
        rt_max,
        pad_win,
        centre_own,
        im_bounds,
        rt_cal,
    })
}

/// Rebuild the chromatograms of one run from its raw events, and patch its
/// `psms_extracted` (module docs). Returns both tables with their hashes.
pub fn run_hashed(p: RetraceParams) -> Result<RetraceWritten> {
    run_budgeted(p, None)
}

/// [`run_hashed`] under `budgets`, or under this chain's share of the memory.
fn run_budgeted(p: RetraceParams, budgets: Option<FrameBudgets>) -> Result<RetraceWritten> {
    let t0 = Instant::now();
    mumdia_io::refuse_output_over_input(
        p.out,
        &[
            ("--chromatograms", p.chromatograms),
            ("--psms-extracted", p.psms_extracted),
            ("--out-psms", p.out_psms),
        ],
    )?;
    mumdia_io::refuse_output_over_input(p.out_psms, &[("--chromatograms", p.chromatograms)])?;
    let raw = RawTdf::open(p.raw)?;
    let (mass_off, frag_tol) = read_mass_cal(p.mass_cal, p.extract.frag_tol_ppm)?;

    // Frame index without decoding: RT, MS level, quad settings.
    let fx = FrameIndex::read(&raw, p.raw)?;
    let scan_im = fx.scan_im(&raw, p.raw)?;
    let FrameIndex {
        heads,
        ms1: ms1_fi,
        ms1_rt,
        ms2: ms2_fi,
        ms2_rt,
    } = fx;
    // Per-MS2-frame isolation window metadata, structural `quad_id` table, and disjointness
    // check for parking the slots a frame is decoded with (`SlotPark`).
    let ms2_quads: Vec<Arc<QuadrupoleSettings>> = ms2_fi
        .iter()
        .map(|&i| heads[i].quadrupole_settings.clone())
        .collect();
    let (win_bounds, ms2_meta, quad_table) = build_ms2_meta_from_quads(&ms2_quads, p.raw)?;
    let ms2_quad_id: Vec<u32> = ms2_meta.iter().map(|m| m.quad_id).collect();
    drop(ms2_quads);
    // The MS1 noise filter convert applied (`convert.tdf_ms1_denoise`), on the MS1 frames
    // held here as well, built from the run's diaPASEF windows.
    let ms1_denoise = (p.ms1_denoise && p.cfg.ms1).then(|| {
        let windows = raw.reader.get_dia_windows().unwrap_or_default();
        Ms1Denoise::new(
            &windows,
            scan_im.len(),
            |m| raw.tof_of(m),
            |s| raw.im_of_scan(s),
        )
    });

    // Per candidate: precursor m/z (zero-copy when `candidate_id` is dense `0..n_cand`).
    let lib = TableFile::open(p.library_precursors)?;
    let lib_cid = lib.u32("candidate_id")?;
    let (n_cand, pmz) = load_pmz(&lib, lib_cid)?;
    drop(lib);

    // Read `psms_extracted` before `run_windows` so `ex_*` can be dropped immediately after
    // streaming windows and before decoding frames.
    let ex = TableFile::open(p.psms_extracted)?;
    let (ex_cid, ex_rank, ex_im, ex_rt) = (
        ex.u32("candidate_id")?,
        ex.i32("peak_rank")?,
        ex.opt_f64("apex_im")?,
        ex.f64("apex_rt")?,
    );
    drop(ex);
    let mut apex_own = vec![f64::NAN; n_cand];
    let mut ex_im_overrides: Vec<(u32, f64)> = Vec::new();
    let mut ex_bits = vec![0u64; n_cand.div_ceil(64)];
    let mut unique_ex_in_range = 0usize;
    let mut any_ex_oob = false;
    let mut rank0_bits = if p.cfg.repick {
        vec![0u64; n_cand.div_ceil(64)]
    } else {
        Vec::new()
    };
    let mut n_rank0 = 0usize;
    let (mut pmz_min, mut pmz_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..ex_cid.len() {
        let ci = ex_cid[i] as usize;
        if ci < n_cand {
            if !bit_get(&ex_bits, ci) {
                bit_set(&mut ex_bits, ci);
                unique_ex_in_range += 1;
            }
            let m = pmz[ci];
            if m.is_finite() {
                pmz_min = pmz_min.min(m);
                pmz_max = pmz_max.max(m);
            }
        } else {
            any_ex_oob = true;
        }
        if ex_rank[i] == 0 {
            n_rank0 += 1;
            if ci < n_cand {
                apex_own[ci] = ex_rt[i];
                if let Some(v) = ex_im[i].filter(|v| v.is_finite()) {
                    ex_im_overrides.push((ex_cid[i], v));
                }
                if p.cfg.repick {
                    bit_set(&mut rank0_bits, ci);
                }
            }
        }
    }
    let needed_wins = windows_for_cids(&win_bounds, &pmz, ex_cid.iter().copied());
    drop((ex_cid, ex_rank, ex_im, ex_rt));

    // Traces padded beyond the windows for quantification (`extract::TracePad`, recorded in
    // the centroid table's report) reach this much further, and their points are rebuilt
    // like any other.
    let trace_pad = chromatograms::recorded_trace_pad(p.chromatograms);
    let repick_rt_sigma = p.repick_rt_prior_sigma;
    let repick_im_sigma = p.repick_im_prior_sigma;
    let win = read_retrace_windows(
        p.run_windows,
        n_cand,
        &ex_bits,
        unique_ex_in_range,
        any_ex_oob,
        trace_pad > 0.0,
        p.cfg.repick,
        p.cfg.repick && repick_rt_sigma > 0.0,
    )?;
    // Owned here and lent to each span in turn: the re-pick of a span's candidates moves
    // their apex and centre just before their rows are rebuilt. Preserve the un-overridden
    // `run_windows.im_pred_cal` only when the Pass-2 repick IM prior is active.
    let im_cal_own: Option<Vec<f64>> =
        (p.cfg.repick && repick_im_sigma > 0.0 && win.im_bounds.is_some())
            .then(|| win.centre_own.clone());
    let rt_cal_own = win.rt_cal;
    let mut centre_own = win.centre_own;
    for (c, v) in ex_im_overrides {
        centre_own[c as usize] = v;
    }
    drop(ex_bits);
    let (rt_min, rt_max) = (
        win.rt_min - RT_MARGIN_S - trace_pad,
        win.rt_max + RT_MARGIN_S + trace_pad,
    );
    let pad_win = win.pad_win;

    let ch = TableFile::open(p.chromatograms)?;
    let layout = Layout::of(&ch)?;
    let opt = Optional::of(&ch);
    // A skeleton table holds zeros where this stage rebuilds; one written for MS1 rows can
    // only be read with them rebuilt.
    let skeleton = Skeleton::recorded(p.chromatograms)?;
    if skeleton.is_some_and(|k| k.ms1) && !p.cfg.ms1 {
        bail!(
            "{}: extract left its MS1 isotope traces for retrace to rebuild ({} with ms1 \
             true), and retrace.ms1 is false here, so they would be published as zeros; run \
             retrace with retrace.ms1 = true or extract this run again",
            p.chromatograms,
            Skeleton::PARAM
        );
    }
    let lost_skeleton_rows = AtomicU64::new(0);
    if !opt.im {
        bail!(
            "{}: no per-point 1/K0 list; retrace needs the chromatograms of a diaPASEF run \
             extracted with the list on (run and run-experiment turn it on under retrace)",
            p.chromatograms
        );
    }
    if !opt.frag_mz {
        bail!(
            "{}: no frag_mz column; retrace sums raw events around each row's m/z",
            p.chromatograms
        );
    }

    // Initialize MS1 streaming (`Ms1SlabManager`): denoised runs decode once upfront;
    // default runs sample up to 16 frames to build quantile TOF slabs loaded on demand.
    let mut frames_own: Vec<Option<TofFrame>> =
        std::iter::repeat_with(|| None).take(heads.len()).collect();
    drop(heads);
    let budgets = budgets.unwrap_or_else(FrameBudgets::for_this_chain);
    let (mut ms1_slab_mgr, mut decoded) = Ms1SlabManager::init(
        &mut frames_own,
        &ms1_fi,
        &ms1_rt,
        (rt_min, rt_max),
        p.cfg.ms1,
        ms1_denoise.as_ref(),
        (pmz_min, pmz_max),
        scan_im.len(),
        budgets.ms1_slab,
        &raw,
        p.raw,
    )?;
    drop(ms1_denoise);
    info!(
        ms1_frames_init = decoded,
        rt_min, rt_max, "retrace: MS1 manager initialized"
    );
    let t_decoded = t0.elapsed().as_millis();

    // `retrace.repick`: each candidate's apex RT and 1/K0 centre are chosen again on the raw
    // events directly from the span's fragment rows, among extract's apex and the top-K
    // sidecar peaks, before its rows are rebuilt.
    let repick_data = match (p.cfg.repick, &win.im_bounds) {
        (false, _) => None,
        (true, Some(_)) => Some(RepickData::load(&p)?),
        (true, None) => {
            warn!(
                run_windows = p.run_windows,
                "retrace: retrace.repick needs the 1/K0 windows of run_windows, and this run \
                 has none; extract's apex is kept"
            );
            None
        }
    };
    let (im_lo_own, im_hi_own) = win.im_bounds.unwrap_or_default();
    let dump_path = std::env::var("MUMDIA_REPICK_DUMP").ok();
    let mut picks: Vec<(u32, f64, f64)> = Vec::new();
    let mut dumped: Vec<(u32, u32, f64, f64)> = Vec::new();
    let mut t_repick = 0u128;
    let mut t_windows = 0u128;
    let mut ms2_state = Ms2FrameState::new(ms2_fi.len(), budgets.park, needed_wins);
    let mut scratch = FrameMajorScratch::default();
    let (win_bounds, ms2_meta, ms2_quad_id, quad_table) =
        (&win_bounds, &ms2_meta, &ms2_quad_id, &quad_table);
    let rank0_bits_ref = &rank0_bits;

    let hw = p.cfg.im_half_width;
    let half1 = p.extract.ms1_scan_halfwidth;
    // Retrace reads only a diaPASEF .d, so an unset tolerance is the 1/K0 one.
    let prec_tol = p.extract.prec_tol_ppm_for(true) * 1e-6;
    let ftol = frag_tol * 1e-6;
    let (ms1_rt, ms1_fi, ms2_rt, ms2_fi) = (&ms1_rt, &ms1_fi, &ms2_rt, &ms2_fi);
    let (scan_im, raw, mass_off) = (&scan_im, &raw, &mass_off);
    let dec = FrameDecoder::new(raw, p.raw);
    let pmz = &pmz;
    let pad_win = &pad_win;

    // The input's actual row groups: each is read whole, so a v2 table is always read from
    // the start of a row group.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut first = 0usize;
    for n in ch.row_group_rows() {
        if n > 0 {
            spans.push((first, n));
        }
        first += n;
    }
    let n_spans = spans.len();
    let rg_rows = chromatograms::row_group_rows();
    let chains = crate::sched::chains_in_flight();
    let want_readers = readers_for_chains(n_spans, rayon::current_num_threads(), chains);
    let lease = DecoderLease::take_from(&READER_BUDGET, want_readers - 1);
    let n_readers = 1 + lease.granted();

    let (mut n_frag, mut n_ms1, mut unmatched, mut events) = (0u64, 0u64, 0u64, 0u64);
    let (mut n_recovered, mut n_obs_mz) = (0u64, 0u64);
    let mut residuals: Vec<f64> = Vec::new();
    let mut t_sum = 0u128;
    let (mut pending, mut apex_done): (Option<Apex>, Vec<ApexRow>) =
        (None, Vec::with_capacity(n_rank0));
    let writer_path = p.out.to_string();
    let tof_win = |lo: f64, hi: f64| tof_window(raw, lo, hi);
    // Four stages joined by bounded channels so read, sum, encode and write overlap:
    // work-stealing readers behind `SpanReorder`, the parallel sum on this thread's pool,
    // `FlatAxisEncoder`, and `TableWriter`. The writer publishes only on the explicit end
    // marker (`None`).
    let reorder = SpanReorder::new(n_spans, n_readers);
    let (written, t_read, t_write) = std::thread::scope(|sc| -> Result<(Written, u128, u128)> {
        let ch = &ch;
        let spans = &spans;
        let reorder_ref = &reorder;
        let mut readers = Vec::with_capacity(n_readers);
        for _ in 0..n_readers {
            readers.push(sc.spawn(move || {
                let mut t_read = 0u128;
                while let Some(idx) = reorder_ref.claim() {
                    let (a, n) = spans[idx];
                    let tp = Instant::now();
                    let span = SpanIn::read(ch, a, n, layout, opt);
                    t_read += tp.elapsed().as_millis();
                    let is_err = span.is_err();
                    reorder_ref.finish(idx, span);
                    if is_err {
                        break;
                    }
                }
                t_read
            }));
        }
        let (tx_out, rx_raw) = std::sync::mpsc::sync_channel::<Option<SpanOut>>(1);
        let (tx_enc, rx_out) = std::sync::mpsc::sync_channel::<Option<Vec<Col>>>(1);
        let encoder = sc.spawn(move || -> Result<()> {
            let mut enc = FlatAxisEncoder::new(rg_rows);
            while let Ok(item) = rx_raw.recv() {
                let cols = match item {
                    Some(so) => Some(enc.encode_span(so, layout, opt)?),
                    None => None,
                };
                if tx_enc.send(cols).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let writer = sc.spawn(move || -> Result<Option<(Written, u128)>> {
            let mut w = chromatograms::writer(&writer_path, rg_rows, layout)
                .with_row_groups_in_flight(chromatograms::ROW_GROUPS_IN_FLIGHT)
                .with_content_hash();
            let mut t_write = 0u128;
            loop {
                match rx_out.recv() {
                    Ok(Some(cols)) => {
                        let tp = Instant::now();
                        w.write_cols(cols)?;
                        t_write += tp.elapsed().as_millis();
                    }
                    Ok(None) => {
                        let tp = Instant::now();
                        let done = w.close_hashed()?;
                        return Ok(Some((done, t_write + tp.elapsed().as_millis())));
                    }
                    // Aborted upstream: publish nothing.
                    Err(_) => return Ok(None),
                }
            }
        });

        let loop_res = (|| -> Result<bool> {
            let mut sent_all = true;
            let mut carry = SpanIn::default();
            for i in 0..n_spans {
                let read = reorder_ref.recv(i)?;
                let ws = SpanIn::whole_candidates(&mut carry, read, i + 1 == n_spans);
                let mut segs: Vec<(SpanIn, usize, usize)> = Vec::with_capacity(2);
                if let Some(h) = ws.head {
                    if !h.is_empty() {
                        let hlen = h.len();
                        segs.push((h, 0, hlen));
                    }
                }
                if ws.body_start < ws.body_end {
                    segs.push((ws.body, ws.body_start, ws.body_end));
                }
                if segs.is_empty() {
                    continue;
                }
                let mut parts: Vec<SpanOutPart> = Vec::with_capacity(segs.len());
                for (mut part_span, start, end) in segs {
                    let mut groups: Vec<(usize, usize)> = Vec::new();
                    for r in start..end {
                        match groups.last_mut() {
                            Some(g) if part_span.cid[g.0] == part_span.cid[r] => g.1 = r + 1,
                            _ => groups.push((r, r + 1)),
                        }
                    }
                    let sub_ranges = split_groups_by_windows(
                        &groups,
                        &part_span.cid,
                        win_bounds,
                        pmz,
                        MAX_WINDOWS_PER_SUBSPAN,
                    );
                    let mut cands: Vec<CandOut> = Vec::with_capacity(groups.len());
                    for (sg0, sg1) in sub_ranges {
                        let sub_groups = &groups[sg0..sg1];
                        let sub_want = windows_for_cids(
                            win_bounds,
                            pmz,
                            sub_groups.iter().map(|&(g0, _)| part_span.cid[g0]),
                        );
                        let tw = Instant::now();
                        decoded += hold_window_frames(
                            &mut frames_own,
                            &sub_want,
                            win_bounds,
                            ms2_meta,
                            &mut ms2_state,
                            ms2_fi,
                            ms2_rt,
                            (rt_min, rt_max),
                            &|fi, slots| dec.slots(fi, slots),
                        )?;
                        t_windows += tw.elapsed().as_millis();
                        if let Some(data) = &repick_data {
                            let tr = Instant::now();
                            let (pk, rows) = repick_subspan(
                                &part_span,
                                sub_groups,
                                data,
                                frag_tol,
                                mass_off,
                                rank0_bits_ref,
                                &apex_own,
                                pmz,
                                (&im_lo_own, &im_hi_own),
                                &rt_cal_own,
                                im_cal_own.as_deref(),
                                repick_rt_sigma,
                                repick_im_sigma,
                                ms2_rt,
                                ms2_fi,
                                ms2_quad_id,
                                quad_table,
                                &frames_own,
                                scan_im,
                                &tof_win,
                                dump_path.is_some(),
                            );
                            for &(c, t, im) in &pk {
                                apex_own[c as usize] = t;
                                centre_own[c as usize] = im;
                            }
                            picks.extend(pk);
                            if dump_path.is_some() {
                                dumped.extend(rows);
                            }
                            t_repick += tr.elapsed().as_millis();
                        }
                        // Ensure the resident MS1 TOF slab covers every MS1 query in this sub-span
                        // (including `ms1_isom1` after re-pick has finalized `apex_own`/`centre_own`).
                        let ms1_need = subspan_ms1_tof_bounds(
                            &part_span,
                            sub_groups,
                            pmz,
                            &centre_own,
                            &apex_own,
                            raw,
                            prec_tol,
                            p.cfg.ms1,
                        );
                        let tw_ms1 = Instant::now();
                        decoded += ms1_slab_mgr.ensure_range(&mut frames_own, ms1_need, &dec)?;
                        t_windows += tw_ms1.elapsed().as_millis();

                        let tp = Instant::now();
                        let sub_done = sum_subspan_frame_major(
                            &part_span,
                            sub_groups,
                            &frames_own,
                            ms1_rt,
                            ms1_fi,
                            ms2_rt,
                            ms2_fi,
                            ms2_quad_id,
                            quad_table,
                            scan_im,
                            pmz,
                            &centre_own,
                            &apex_own,
                            raw,
                            mass_off,
                            ftol,
                            prec_tol,
                            hw,
                            half1,
                            p.cfg.ms1,
                            layout,
                            skeleton,
                            &lost_skeleton_rows,
                            pad_win.as_ref(),
                            &mut scratch,
                        );
                        cands.extend(sub_done);
                        t_sum += tp.elapsed().as_millis();
                    }
                    let tp_asm = Instant::now();
                    let mut row = start;
                    for cand in &mut cands {
                        for rm in &cand.rows {
                            match rm.kind {
                                Kind::Frag => n_frag += 1,
                                Kind::Ms1 => n_ms1 += 1,
                                Kind::Copy => {}
                            }
                            events += rm.events;
                            unmatched += rm.misses;
                            if let Some(x) = rm.ms1_residual_ppm {
                                residuals.push(x);
                            }
                            if rm.recovered {
                                n_recovered += 1;
                            }
                            if let Some(m) = rm.obs_mz {
                                part_span.obs[row] = m;
                                n_obs_mz += 1;
                            }
                            row += 1;
                        }
                        let a = std::mem::replace(&mut cand.apex, Apex::new(0));
                        if apex_own.get(a.cid as usize).is_some_and(|t| t.is_finite()) {
                            match pending.as_mut() {
                                Some(pa) if pa.cid == a.cid => pa.merge(a),
                                _ => {
                                    if let Some(pa) = pending.replace(a) {
                                        apex_done.push(pa.finish());
                                    }
                                }
                            }
                        }
                    }
                    debug_assert_eq!(row, end);
                    t_sum += tp_asm.elapsed().as_millis();
                    parts.push(SpanOutPart {
                        span: part_span,
                        start,
                        end,
                        cands,
                    });
                }
                if tx_out.send(Some(SpanOut { parts })).is_err() {
                    sent_all = false;
                    break;
                }
            }
            // A skeleton row this stage did not rebuild would be published as zeros: nothing is
            // published then (the writer drops its file without the end marker).
            let lost = lost_skeleton_rows.load(Ordering::Relaxed);
            if lost > 0 {
                sent_all = false;
            }
            // The chunk that fixes the schema of a table without rows (empty otherwise), then
            // the end marker.
            if sent_all {
                sent_all = tx_out.send(Some(SpanOut { parts: Vec::new() })).is_ok()
                    && tx_out.send(None).is_ok();
            }
            Ok(sent_all)
        })();
        if !matches!(loop_res, Ok(true)) {
            reorder_ref.abort();
        }
        drop(tx_out);
        let mut t_read = 0u128;
        for r in readers {
            t_read += r
                .join()
                .map_err(|_| anyhow!("retrace: a reader panicked"))?;
        }
        encoder
            .join()
            .map_err(|_| anyhow!("retrace: the encoder panicked"))??;
        let written = writer
            .join()
            .map_err(|_| anyhow!("retrace: the writer panicked"))??;
        let sent_all = loop_res?;
        let lost = lost_skeleton_rows.load(Ordering::Relaxed);
        match (sent_all, written) {
            (true, Some((written, t_write))) => Ok((written, t_read, t_write)),
            _ if lost > 0 => bail!(
                "{}: {lost} fragment rows that extract left as zeros for retrace to rebuild \
                 were not rebuilt, so the skeleton and this retrace disagree (other run \
                 windows, psms_extracted or retrace settings than the extract that wrote it); \
                 nothing published",
                p.chromatograms
            ),
            _ => bail!("retrace: the writer stopped before the end; nothing published"),
        }
    })?;
    drop(lease);
    drop((ms2_state, dec));
    drop(frames_own);
    let ms1_slabs_loaded = ms1_slab_mgr.slabs_loaded();
    drop(ms1_slab_mgr);
    picks.sort_by_key(|x| x.0);
    if repick_data.is_some() {
        info!(
            picked = picks.len(),
            "retrace: apex re-picked on the raw events"
        );
    }
    if let Some(path) = &dump_path {
        write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), dumped.iter().map(|x| x.0).collect()),
                Col::U32("order".into(), dumped.iter().map(|x| x.1).collect()),
                Col::F64("apex_rt".into(), dumped.iter().map(|x| x.2).collect()),
                Col::F64("score".into(), dumped.iter().map(|x| x.3).collect()),
            ],
        )?;
        info!(rows = dumped.len(), path, "retrace: re-pick scores dumped");
    }
    drop((repick_data, im_lo_own, im_hi_own, dumped, rank0_bits));
    apex_done.extend(pending.map(Apex::finish));
    apex_done.sort_by_key(|a| a.cid);
    if unmatched > 0 {
        warn!(
            points = unmatched,
            "retrace: fragment grid points without a decoded frame at their RT; set to 0"
        );
    }

    // The raw MS1 mass residual against the m/z extract wrote for the MS1 rows, which
    // carries extract's MS1 offset: near 0 when the inherited offset fits the raw events.
    let residual_rows = residuals.len();
    let ms1_residual = super::quant_pattern::median(&mut residuals);
    if ms1_residual.is_finite() && ms1_residual.abs() > 0.5 * p.extract.prec_tol_ppm_for(true) {
        warn!(
            median_ppm = ms1_residual,
            rows = residual_rows,
            prec_tol_ppm = p.extract.prec_tol_ppm_for(true),
            "retrace: the raw MS1 events sit off the MS1 rows' m/z by more than half the \
             precursor tolerance; the MS1 offset extract applied does not fit the raw events"
        );
    }

    // The chromatograms report: extract's record of the centroid table (its parameters,
    // the instrument and the reader, which a stage reading only this table resolves the
    // TIMS predicate from) with retrace's own block.
    let elapsed = t0.elapsed().as_millis();
    let centroid_report: Option<ArtifactReport> =
        mumdia_io::json::read_json(&format!("{}.report.json", p.chromatograms)).ok();
    let mut params = centroid_report
        .as_ref()
        .map(|r| r.params.clone())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({}));
    let retrace_params = json!({
        "trace_source": "raw_tdf",
        "raw": p.raw,
        "im_half_width": hw,
        "ms1": p.cfg.ms1,
        "repick": p.cfg.repick,
        // Removed in 0.15.0; kept so the report of a retraced run stays as it was.
        "apex_features": false,
        "frag_tol_ppm": frag_tol,
        "prec_tol_ppm": p.extract.prec_tol_ppm_for(true),
        "ms1_scan_halfwidth": half1,
        "config_hash": p.config_hash,
    });
    if let Some(obj) = params.as_object_mut() {
        obj.insert("reader".into(), json!(crate::instrument::READER_TIMSRUST));
        obj.insert("retrace".into(), retrace_params.clone());
    }
    let mut stats = std::collections::BTreeMap::new();
    let rows = written.rows;
    stats.insert("rows".to_string(), json!(rows));
    stats.insert("rebuilt_fragment_rows".to_string(), json!(n_frag));
    // Fragment rows extract left without a trace that got one from the raw events, and
    // rebuilt fragment rows whose `frag_obs_mz` is the raw one.
    stats.insert("recovered_fragment_rows".to_string(), json!(n_recovered));
    stats.insert("raw_obs_mz_fragment_rows".to_string(), json!(n_obs_mz));
    stats.insert("rebuilt_ms1_rows".to_string(), json!(n_ms1));
    stats.insert("copied_rows".to_string(), json!(rows - n_frag - n_ms1));
    // Frame decodes: a sample of the MS1 frames, the MS1 frames once per TOF slab, and each
    // MS2 frame once plus once per slot that did not fit the park. Follows the memory budgets.
    stats.insert("frames_decoded".to_string(), json!(decoded));
    stats.insert("readers".to_string(), json!(n_readers));
    stats.insert("ms_setup_and_decode".to_string(), json!(t_decoded));
    stats.insert("ms_window_frames".to_string(), json!(t_windows));
    stats.insert("ms_repick".to_string(), json!(t_repick));
    stats.insert("ms_read".to_string(), json!(t_read));
    stats.insert("ms_sum".to_string(), json!(t_sum));
    stats.insert("ms_write".to_string(), json!(t_write));
    stats.insert("raw_events_summed".to_string(), json!(events));
    stats.insert("unmatched_fragment_points".to_string(), json!(unmatched));
    stats.insert("ms1_mass_residual_rows".to_string(), json!(residual_rows));
    if ms1_residual.is_finite() {
        stats.insert(
            "ms1_mass_residual_ppm_median".to_string(),
            json!(ms1_residual),
        );
    }
    let schema = mumdia_core::schema::artifact::chromatograms(layout.version(), opt.im);
    let report = ArtifactReport {
        logical_name: schema.0.to_string(),
        schema_name: schema.0.to_string(),
        schema_version: schema.1,
        stage: "retrace".to_string(),
        rows,
        content_hash: written.content_hash.clone(),
        params,
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    // The one patch of psms_extracted, with its provenance in the table's report.
    let (psms_written, st) = patch_psms(p.psms_extracted, p.out_psms, &picks, &apex_done)?;
    if st.without_record > 0 {
        warn!(
            rows = st.without_record,
            psms = p.psms_extracted,
            "retrace: psms_extracted rows without a retrace apex record keep extract's values"
        );
    }
    let report_path = format!("{}.report.json", p.psms_extracted);
    let mut psms_report: ArtifactReport = mumdia_io::json::read_json(&report_path)
        .with_context(|| format!("retrace: reading {report_path} to record the patch"))?;
    psms_report.rows = psms_written.rows;
    psms_report.content_hash = psms_written.content_hash.clone();
    let mut patched = vec!["apex_intensity", "n_matched_fragments"];
    if p.cfg.ms1 {
        patched.extend(["ms1_mono", "ms1_iso1", "ms1_iso2", "ms1_isom1"]);
    }
    if p.cfg.repick {
        patched.extend(["apex_rt", "apex_im", "apex_im_mad"]);
        if p.cfg.ms1 {
            patched.push("ms1_apex_im");
        }
    }
    let provenance = json!({
        "stage": "retrace",
        "chromatograms": p.out,
        "patched_columns": patched,
        "rows_repicked": st.repicked,
        "rows_moved": st.moved,
        "rows_fragment_scalars_refreshed": st.refreshed_fragment_scalars,
        "rows_ms1_scalars_refreshed": st.refreshed_ms1_scalars,
        "rows_im_scalars_refreshed": st.refreshed_im_scalars,
        "rows_isom1_refreshed": st.refreshed_isom1,
        "rows_without_apex_record": st.without_record,
        "params": retrace_params,
    });
    match psms_report.params.as_object_mut() {
        Some(obj) => {
            obj.insert("retrace".into(), provenance);
        }
        None => psms_report.params = json!({ "retrace": provenance }),
    }
    psms_report.write_for(p.out_psms)?;
    info!(
        rows,
        fragment_rows = n_frag,
        ms1_rows = n_ms1,
        frames = decoded,
        ms1_slabs_loaded,
        park_budget_bytes = budgets.park,
        readers = n_readers,
        ms_setup_and_decode = t_decoded as u64,
        ms_window_frames = t_windows as u64,
        ms_repick = t_repick as u64,
        ms_read = t_read as u64,
        ms_sum = t_sum as u64,
        ms_write = t_write as u64,
        repicked = st.repicked,
        moved = st.moved,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "retrace: done"
    );
    Ok(RetraceWritten {
        chromatograms: written,
        psms_extracted: psms_report.written(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::convert::tims_frames::tests::frame;
    use timsrust::QuadrupoleSettings;

    #[test]
    fn an_apex_split_over_two_spans_merges_as_the_whole() {
        let rec = || Apex {
            rebuilt: 1,
            inten: 1.0,
            n_matched: 1,
            ms1: [None, Some(2.0), None],
            im_w: 4.0,
            im_dev: 0.02,
            ..Apex::new(7)
        };
        let mut a = rec();
        let mut b = rec();
        b.ms1 = [Some(3.0), Some(9.0), None];
        (b.ms1_im, b.ms1_m1) = (Some(0.9), Some(5.0));
        a.merge(b);
        assert_eq!((a.inten, a.n_matched, a.rebuilt), (2.0, 2, 2));
        assert_eq!(a.ms1, [Some(3.0), Some(2.0), None]);
        // The 1/K0 deviation sums add, so the merged ratio is the whole candidate's.
        assert_eq!((a.im_w, a.im_dev), (8.0, 0.04));
        assert_eq!((a.ms1_im, a.ms1_m1), (Some(0.9), Some(5.0)));
        assert_eq!(a.finish().im_mad(), Some(0.005));
        // Without a rebuilt fragment row the fragment scalars are not refreshed.
        let mut none = rec();
        none.rebuilt = 0;
        assert_eq!(none.finish().frag(), None);
    }

    #[test]
    fn joint_score_finds_the_band_that_matches_the_library() {
        // 60 scans at 1/K0 1.30 - 0.002 s (strictly decreasing); window [1.18, 1.30].
        let im: Vec<f64> = (0..60).map(|s| 1.30 - 0.002 * s as f64).collect();
        // Two fragments (TOF 100 and 200), predicted 4:1. Scans 10-12 (1/K0 ~1.278) carry
        // them 4:1; scans 40-42 (1/K0 ~1.218) carry a brighter 1:4 ion.
        let mut f = timsrust::Frame::default();
        let mut off = vec![0usize];
        for s in 0..60u32 {
            let (a, b) = match s {
                10..=12 => (400, 100),
                40..=42 => (200, 800),
                _ => (0, 0),
            };
            for (t, i) in [(100u32, a), (200, b)] {
                if i > 0 {
                    f.tof_indices.push(t);
                    f.intensities.push(i);
                }
            }
            off.push(f.tof_indices.len());
        }
        f.scan_offsets = off;
        f.quadrupole_settings = Arc::new(QuadrupoleSettings::default());
        let fr = TofFrame::new(f).unwrap();
        let fl = vec![(&fr, SmallScans::One(0usize, 60usize))];
        let (s, c) = joint_score(&fl, &[(100, 100), (200, 200)], &[4.0, 1.0], &im, 1.18, 1.30);
        assert!(s > 0.0);
        assert!((c - 1.278).abs() < 0.004, "centre {c}");
        // No signal: no score, no centre.
        let (s0, c0) = joint_score(&fl, &[(900, 900)], &[1.0], &im, 1.18, 1.30);
        assert_eq!(s0, 0.0);
        assert!(c0.is_nan());
    }

    #[test]
    fn nearest_point_takes_the_first_of_a_tie_and_zero_when_empty() {
        assert_eq!(nearest_point(&[1.0, 2.0, 3.0], &[5.0, 6.0, 7.0], 2.5), 6.0);
        assert_eq!(nearest_point(&[], &[], 2.5), 0.0);
    }

    /// The MS1 frames of a grid point follow extract's MS1 read: the nearest frame and its
    /// `ms1_scan_halfwidth` neighbours, the largest sum kept. A half-width of 0 is the
    /// nearest frame alone, the IM branch's rule.
    #[test]
    fn ms1_frames_follow_extracts_selection_and_keep_the_largest_sum() {
        // Three MS1 frames at 10, 11 and 12 s; frame k scales every intensity by 1 + 2k,
        // except the middle one, which is the faintest.
        let scale = [3u32, 1, 5];
        let frames: Vec<Option<TofFrame>> = scale
            .iter()
            .map(|&m| {
                let mut f = frame();
                for x in f.intensities.iter_mut() {
                    *x *= m;
                }
                Some(TofFrame::new(f).unwrap())
            })
            .collect();
        let (rt, fi) = (vec![10.0, 11.0, 12.0], vec![0usize, 1, 2]);
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        let sum_at = |t: f64, half: usize| {
            let fs = ms1_frames(t, half, &rt, &fi, &frames);
            (fs.len(), point_sum(&fs, &[(0, 8)], (200, 200), &im).inten)
        };
        // The scans' intensities 1..=8 sum to 36 per frame before scaling.
        assert_eq!(sum_at(11.1, 0), (1, 36.0));
        assert_eq!(sum_at(11.1, 1), (3, 180.0));
        assert_eq!(sum_at(9.0, 1), (2, 108.0));
        // A frame that was not decoded is skipped, not summed as zero.
        let partial = vec![
            None,
            frames[1].as_ref().map(|_| TofFrame::new(frame()).unwrap()),
            None,
        ];
        assert_eq!(ms1_frames(11.0, 1, &rt, &fi, &partial).len(), 1);
        assert!(ms1_frames(10.0, 0, &rt, &fi, &partial).is_empty());
    }

    /// Extract zeroes exactly the rows retrace rebuilds: the skeleton rule is `row_kind`,
    /// for fragment and MS1 rows, with and without `retrace.ms1`, at every non-finite input.
    #[test]
    fn a_skeleton_zeroes_exactly_the_rows_retrace_rebuilds() {
        let nan = f64::NAN;
        for ms1 in [false, true] {
            let k = Skeleton { ms1 };
            for has in [false, true] {
                for pmz in [500.0, nan] {
                    for centre in [1.0, nan] {
                        for mz in [300.0, nan] {
                            for (name, pi) in [
                                ("y5", 0.4f32),
                                ("b3", 0.0),
                                ("ms1_mono", 0.0),
                                ("ms1_iso2", 0.0),
                            ] {
                                let kind = row_kind(has, pmz, centre, mz, name, pi, ms1);
                                assert_eq!(
                                    k.zeroes(has, pmz, centre, mz, name, pi),
                                    kind != Kind::Copy,
                                    "{name} ms1={ms1} has={has} pmz={pmz} centre={centre} mz={mz}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // The rule itself: a fragment needs a prediction, an MS1 row needs retrace.ms1.
        assert!(row_kind(true, 500.0, 1.0, 300.0, "y5", 0.4, false) == Kind::Frag);
        assert!(row_kind(true, 500.0, 1.0, 300.0, "y5", 0.0, true) == Kind::Copy);
        assert!(row_kind(true, 500.0, 1.0, 500.0, "ms1_mono", 0.0, true) == Kind::Ms1);
        assert!(row_kind(true, 500.0, 1.0, 500.0, "ms1_mono", 0.0, false) == Kind::Copy);
        assert!(row_kind(true, 500.0, nan, 300.0, "y5", 0.4, true) == Kind::Copy);
    }

    /// The marker a skeleton table carries in its report, absent on an ordinary table and
    /// refused when malformed.
    #[test]
    fn a_skeleton_is_read_from_the_table_report() {
        let dir = std::env::temp_dir().join(format!("mumdia_skeleton_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chrom.parquet").to_str().unwrap().to_string();
        let report = format!("{path}.report.json");
        assert_eq!(Skeleton::recorded(&path).unwrap(), None);
        std::fs::write(&report, r#"{"params":{"trace_pad_s":2.0}}"#).unwrap();
        assert_eq!(Skeleton::recorded(&path).unwrap(), None);
        std::fs::write(
            &report,
            r#"{"params":{"retrace_skeleton":{"ms1":true,"rows":7}}}"#,
        )
        .unwrap();
        assert_eq!(
            Skeleton::recorded(&path).unwrap(),
            Some(Skeleton { ms1: true })
        );
        std::fs::write(&report, r#"{"params":{"retrace_skeleton":{"rows":7}}}"#).unwrap();
        assert!(Skeleton::recorded(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An MS1 row walked with the frame sums kept gives every point the same sum, bit for
    /// bit, as summing each point's frames afresh: at every half-width, with ties (equal
    /// frames), a frame that was not decoded, and points that share their nearest frame.
    #[test]
    fn ms1_seen_equals_summing_every_point_afresh() {
        let scale = [3u32, 1, 5, 5, 2, 7, 1, 4, 4, 6];
        let mut frames: Vec<Option<TofFrame>> = scale
            .iter()
            .map(|&m| {
                let mut f = frame();
                for x in f.intensities.iter_mut() {
                    *x *= m;
                }
                Some(TofFrame::new(f).unwrap())
            })
            .collect();
        frames[6] = None;
        let rt: Vec<f64> = (0..scale.len()).map(|k| 10.0 + k as f64).collect();
        let fi: Vec<usize> = (0..scale.len()).collect();
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        // Grid points every 0.6 s: some share their nearest MS1 frame.
        let grid: Vec<f64> = (0..15).map(|p| 9.7 + 0.6 * p as f64).collect();
        for half in 0..4 {
            for (scans, tof) in [(vec![(0, 8)], (200, 200)), (vec![(2, 5)], (100, 300))] {
                let mut seen = Ms1Seen::default();
                for &t in &grid {
                    let fs = ms1_frames(t, half, &rt, &fi, &frames);
                    let want = point_sum(&fs, &scans, tof, &im);
                    let got = seen.point_sum(&fs, &scans, tof, &im);
                    assert_eq!(got, want, "half {half} t {t} scans {scans:?}");
                }
            }
        }
    }

    /// The one patch of psms_extracted: re-picked apexes, refreshed scalars under the null
    /// rule, extract's values kept without a record, every column and the row order kept.
    #[test]
    fn the_psms_patch_writes_each_rule_once() {
        let dir = std::env::temp_dir().join(format!("mumdia_retrace_patch_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("psms.parquet").to_str().unwrap().to_string();
        let out = dir.join("psms_out.parquet").to_str().unwrap().to_string();
        write_table(
            &path,
            vec![
                Col::U32("candidate_id".into(), vec![3, 5, 9, 9]),
                Col::I32("peak_rank".into(), vec![0, 0, 0, 1]),
                Col::F64("apex_rt".into(), vec![10.0, 20.0, 30.0, 31.0]),
                Col::OptF64(
                    "apex_im".into(),
                    vec![Some(0.9), None, Some(1.1), Some(1.2)],
                ),
                Col::F32("apex_intensity".into(), vec![1.0, 2.0, 3.0, 4.0]),
                Col::I32("n_matched_fragments".into(), vec![3, 4, 5, 6]),
                Col::Str(
                    "label".into(),
                    vec![
                        "target".into(),
                        "decoy".into(),
                        "target".into(),
                        "target".into(),
                    ],
                ),
                Col::OptF64("ms1_mono".into(), vec![Some(7.0), None, None, Some(1.0)]),
                Col::OptF64("ms1_iso1".into(), vec![Some(8.0), None, Some(2.0), None]),
                Col::OptF64("ms1_iso2".into(), vec![None, None, None, None]),
            ],
        )
        .unwrap();
        let picks = vec![(5u32, 22.5, 0.95)];
        let apex = vec![
            ApexRow::from_opts(
                3,
                Some((11.0, 7)),
                // A refreshed zero stays null where extract had none, and becomes 0.0 where
                // it had a value.
                [Some(0.0), Some(4.0), Some(0.0)],
                Some(0.004),
                Some(0.93),
                Some(2.0),
            ),
            ApexRow::from_opts(5, None, [None, None, None], None, None, None),
        ];
        let (w, st) = patch_psms(&path, &out, &picks, &apex).unwrap();
        assert_eq!(w.rows, 4);
        assert_eq!(
            (st.repicked, st.moved, st.without_record),
            (1, 1, 1),
            "candidate 9 has no record"
        );
        assert_eq!(
            (st.refreshed_fragment_scalars, st.refreshed_ms1_scalars),
            (1, 1)
        );
        let t = TableFile::open(&out).unwrap();
        assert_eq!(
            t.column_names(),
            TableFile::open(&path).unwrap().column_names()
        );
        assert_eq!(t.f64("apex_rt").unwrap(), vec![10.0, 22.5, 30.0, 31.0]);
        assert_eq!(
            t.opt_f64("apex_im").unwrap(),
            vec![Some(0.9), Some(0.95), Some(1.1), Some(1.2)]
        );
        assert_eq!(t.f32("apex_intensity").unwrap(), vec![11.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.i32("n_matched_fragments").unwrap(), vec![7, 4, 5, 6]);
        assert_eq!(
            t.opt_f64("ms1_mono").unwrap(),
            vec![Some(0.0), None, None, Some(1.0)]
        );
        assert_eq!(
            t.opt_f64("ms1_iso1").unwrap(),
            vec![Some(4.0), None, Some(2.0), None]
        );
        assert_eq!(t.opt_f64("ms1_iso2").unwrap(), vec![None, None, None, None]);
        assert_eq!(
            t.str("label").unwrap(),
            vec!["target", "decoy", "target", "target"]
        );
        drop(t);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The 1/K0 evidence and `ms1_isom1` in the patch: a re-picked row reads them at its new
    /// apex (null without raw signal there), any other row keeps extract's, `ms1_isom1`
    /// follows the MS1 null rule, and a table without the columns is patched as before
    /// (`the_psms_patch_writes_each_rule_once` has none of the three).
    #[test]
    fn the_psms_patch_reads_the_mobility_evidence_at_the_repicked_apex() {
        let dir = std::env::temp_dir().join(format!("mumdia_retrace_im_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("psms.parquet").to_str().unwrap().to_string();
        let out = dir.join("psms_out.parquet").to_str().unwrap().to_string();
        write_table(
            &path,
            vec![
                Col::U32("candidate_id".into(), vec![3, 5, 9, 11]),
                Col::I32("peak_rank".into(), vec![0; 4]),
                Col::F64("apex_rt".into(), vec![10.0, 20.0, 30.0, 40.0]),
                Col::OptF64("apex_im".into(), vec![Some(0.90); 4]),
                Col::OptF64(
                    "apex_im_mad".into(),
                    vec![Some(0.02), Some(0.03), Some(0.04), None],
                ),
                Col::OptF64(
                    "ms1_apex_im".into(),
                    vec![Some(0.90), Some(0.91), Some(0.92), None],
                ),
                Col::F32("apex_intensity".into(), vec![1.0; 4]),
                Col::I32("n_matched_fragments".into(), vec![3; 4]),
                Col::OptF64("ms1_isom1".into(), vec![Some(5.0), None, Some(6.0), None]),
                Col::OptF64("ms1_mono".into(), vec![Some(7.0); 4]),
                Col::OptF64("ms1_iso1".into(), vec![Some(8.0); 4]),
                Col::OptF64("ms1_iso2".into(), vec![None; 4]),
            ],
        )
        .unwrap();
        // Candidate 3 is re-picked onto its own apex RT, candidate 5 is moved.
        let picks = vec![(3u32, 10.0, 0.95), (5, 22.5, 0.96)];
        let row = |cid, frag: bool, mono: bool, im_mad, ms1_im, ms1_m1| {
            ApexRow::from_opts(
                cid,
                frag.then_some((1.0, 3)),
                [mono.then_some(7.0), None, None],
                im_mad,
                ms1_im,
                ms1_m1,
            )
        };
        let apex = vec![
            // Re-picked and rebuilt: the raw dispersion, no raw MS1 signal at the new apex
            // (null, not extract's value), and a raw M-1 of zero over extract's value.
            row(3, true, true, Some(0.004), None, Some(0.0)),
            // Re-picked, nothing rebuilt: extract's 1/K0 evidence stays; M-1 appears.
            row(5, false, false, None, None, Some(7.0)),
            // Not re-picked: extract read both at the apex this row still has.
            row(9, true, true, Some(0.001), Some(0.5), None),
            // A raw M-1 of zero where extract had none stays null.
            row(11, true, true, Some(0.001), Some(0.5), Some(0.0)),
        ];
        let (_, st) = patch_psms(&path, &out, &picks, &apex).unwrap();
        assert_eq!((st.repicked, st.moved), (2, 1));
        assert_eq!((st.refreshed_im_scalars, st.refreshed_isom1), (1, 3));
        let t = TableFile::open(&out).unwrap();
        assert_eq!(
            t.column_names(),
            TableFile::open(&path).unwrap().column_names()
        );
        assert_eq!(
            t.opt_f64("apex_im").unwrap(),
            vec![Some(0.95), Some(0.96), Some(0.90), Some(0.90)]
        );
        assert_eq!(
            t.opt_f64("apex_im_mad").unwrap(),
            vec![Some(0.004), Some(0.03), Some(0.04), None]
        );
        assert_eq!(
            t.opt_f64("ms1_apex_im").unwrap(),
            vec![None, Some(0.91), Some(0.92), None]
        );
        assert_eq!(
            t.opt_f64("ms1_isom1").unwrap(),
            vec![Some(0.0), Some(7.0), Some(6.0), None]
        );
        drop(t);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `apex_im_mad` from the raw apex points is extract's statistic: the intensity-weighted
    /// mean absolute deviation of the fragments' 1/K0 from the band centre.
    #[test]
    fn the_raw_apex_dispersion_is_the_weighted_mean_absolute_deviation() {
        let pts = [(1.02, 30.0), (0.98, 10.0), (1.00, 60.0)];
        let mut a = Apex::new(1);
        for &(im, w) in &pts {
            let at = Sum {
                inten: w,
                imw: w * im,
                tofw: 0.0,
                n: 1,
            };
            a.add_fragment_im(at, 1.0);
        }
        // A fragment without raw signal at the apex point, and a centre that is not finite,
        // add nothing.
        a.add_fragment_im(Sum::default(), 1.0);
        a.add_fragment_im(
            Sum {
                inten: 5.0,
                imw: 5.0,
                tofw: 0.0,
                n: 1,
            },
            f64::NAN,
        );
        let want = crate::stats::weighted_mean_abs_dev(&pts, 1.0).unwrap();
        assert!((want - 0.008).abs() < 1e-12, "{want}");
        assert!((a.finish().im_mad().unwrap() - want).abs() < 1e-12);
        assert_eq!(Apex::new(2).finish().im_mad(), None);
    }

    /// One rebuilt row off the raw events: the trace and its per-point 1/K0, the sum of the
    /// apex point (`apex_im_mad`, `ms1_apex_im`), and the raw TOF average around the apex
    /// (`frag_obs_mz`), which a bright interferent away from the peak does not move.
    #[test]
    fn a_row_sum_reads_the_apex_point_and_the_raw_mz_around_it() {
        // Six frames; frame k scales every intensity. The last, brightest one holds its
        // third ion at TOF 260 instead of 300: another ion inside the tolerance.
        let scale = [1u32, 2, 4, 2, 1, 8];
        let frames: Vec<TofFrame> = scale
            .iter()
            .enumerate()
            .map(|(k, &m)| {
                let mut f = frame();
                for x in f.intensities.iter_mut() {
                    *x *= m;
                }
                if k == 5 {
                    for t in f.tof_indices.iter_mut().filter(|t| **t == 300) {
                        *t = 260;
                    }
                }
                TofFrame::new(f).unwrap()
            })
            .collect();
        let im: Vec<f64> = (0..8).map(|s| 1.5 - 0.1 * s as f64).collect();
        // One frame per fragment point over scans 1..3, and a last point without a frame.
        let mut points: Vec<Point> = frames.iter().map(|f| (vec![f], vec![(1, 3)])).collect();
        points.push((Vec::new(), Vec::new()));
        // TOF 150..=300 in scans 1 and 2: 2 * 2 + 2 * 3 = 10 per unit of scale.
        let t = sum_row(&points, (150, 300), &im, false, Some(2), Some(1));
        assert_eq!(t.int, vec![10.0, 20.0, 40.0, 20.0, 10.0, 80.0, 0.0]);
        assert_eq!((t.events, t.misses), (24, 1));
        assert!(t.im[..6].iter().all(|&x| (x - 1.34).abs() < 1e-6));
        assert_eq!(t.im[6].to_bits(), 0, "+0.0 wherever the trace is +0.0");
        assert_eq!(t.at_apex.inten, 40.0);
        assert!((t.at_apex.imw / t.at_apex.inten - 1.34).abs() < 1e-12);
        // The apex point and one either side, 20 + 40 + 20, at TOF 200 and 300.
        assert_eq!(t.w, 80.0);
        assert!((t.tofw / t.w - 250.0).abs() < 1e-9);
        // Over the whole trace the interferent pulls the average off (230 in its frame).
        let whole = sum_row(&points, (150, 300), &im, false, Some(2), None);
        assert_eq!(whole.w, 180.0);
        assert!((whole.tofw / whole.w - (100.0 * 250.0 + 80.0 * 230.0) / 180.0).abs() < 1e-9);
        // Without an apex point there is no raw m/z, and extract's value stays.
        let none = sum_row(&points, (150, 300), &im, false, None, Some(1));
        assert_eq!((none.w, none.at_apex), (0.0, Sum::default()));
        assert_eq!(none.int, t.int);
        // An apex at the edge averages the points that exist.
        let edge = sum_row(&points, (150, 300), &im, false, Some(0), Some(1));
        assert_eq!(edge.w, 30.0);
        // An MS1 row keeps the largest sum over each point's frames.
        let ms1_points: Vec<Point> = (1..5)
            .map(|k| (frames[k - 1..=k + 1].iter().collect(), vec![(0, 8)]))
            .collect();
        let m = sum_row(&ms1_points, (200, 200), &im, true, Some(1), None);
        let want: Vec<f32> = ms1_points
            .iter()
            .map(|(fs, sc)| point_sum(fs, sc, (200, 200), &im).inten as f32)
            .collect();
        assert_eq!(m.int, want);
        assert_eq!(m.int, vec![144.0, 144.0, 144.0, 288.0]);
        assert_eq!(m.at_apex.inten, 144.0);
    }

    #[test]
    fn nearest_at_is_the_first_nearest_point_and_none_without_one() {
        assert_eq!(nearest_at(&[1.0, 2.0, 3.0], 2.5), Some(1));
        assert_eq!(nearest_at(&[1.0, 2.0, 3.0], 99.0), Some(2));
        assert_eq!(nearest_at(&[], 2.5), None);
        assert_eq!(nearest_at(&[1.0, 2.0], f64::NAN), None);
    }

    /// The M-1 m/z from the MS1 rows is extract's `(precursor_mz - spacing / z) x offset`.
    #[test]
    fn the_isom1_mz_is_one_isotope_spacing_below_the_mono_row() {
        let (pmz, shift) = (642.3371, 1.0 + 4.2e-6);
        for z in [1.0, 2.0, 3.0] {
            let sp = mumdia_core::constants::ISOTOPE_SPACING / z;
            let got = isom1_mz(pmz * shift, (pmz + sp) * shift);
            assert!((got - (pmz - sp) * shift).abs() < 1e-9, "z {z}: {got}");
        }
    }

    /// The grid an unobserved fragment row is rebuilt on is the one its candidate's rows
    /// share; rows with differing axes (sparse mode) lend none.
    #[test]
    fn an_unobserved_fragment_takes_the_grid_its_candidate_shares() {
        let g = vec![1.0f32, 2.0, 3.0];
        let rows = vec![vec![], g.clone(), vec![], g.clone()];
        assert_eq!(shared_grid(&rows), Some(&g[..]));
        assert_eq!(shared_grid(&[vec![], vec![]]), None);
        assert_eq!(shared_grid(&[]), None);
        assert_eq!(shared_grid(&[g.clone(), vec![1.0, 2.0]]), None);
        assert_eq!(shared_grid(&[g.clone(), vec![1.0, 2.0, 3.5]]), None);
    }

    fn span_of(cids: &[u32], first: usize) -> SpanIn {
        let mut s = SpanIn::default();
        let mut map = HashMap::new();
        for (i, &c) in cids.iter().enumerate() {
            let k = first + i;
            let nm = format!("y{k}");
            let rt = [k as f32];
            s.push_test_row(
                &mut map,
                c,
                &nm,
                k as f64,
                k as f64,
                1.0,
                &rt,
                &[0.0],
                &[0.0],
                0,
                1,
            );
        }
        s
    }

    /// Wherever the row groups cut the table, every candidate is rebuilt whole and once, and
    /// the rows keep their order and per-span combined batch size: what a row gets (its
    /// siblings' grid, the M-1 sum) and Parquet batch boundaries cannot depend on
    /// `MUMDIA_CHROM_ROW_GROUP_ROWS` or `WholeSpan`.
    #[test]
    fn a_candidate_is_rebuilt_whole_wherever_the_row_groups_cut_it() {
        let all = [1u32, 1, 2, 2, 2, 3, 5, 5];
        // Every way of cutting the rows into row groups of `rg` rows, down to one row each.
        for rg in 1..=all.len() {
            let parts: Vec<&[u32]> = all.chunks(rg).collect();
            let mut carry = SpanIn::default();
            let mut ref_carry: Vec<u32> = Vec::new();
            let (mut seen, mut names, mut first) = (Vec::new(), Vec::new(), 0);
            for (i, part) in parts.iter().enumerate() {
                let last = i + 1 == parts.len();
                let read = span_of(part, first);
                first += part.len();
                let ws = SpanIn::whole_candidates(&mut carry, read, last);
                // Legacy batch-size reference.
                ref_carry.extend_from_slice(part);
                let ref_batch = if last {
                    std::mem::take(&mut ref_carry)
                } else {
                    let at = match ref_carry.last() {
                        Some(&c) => ref_carry.iter().rposition(|&x| x != c).map_or(0, |j| j + 1),
                        None => 0,
                    };
                    let tail = ref_carry.split_off(at);
                    std::mem::replace(&mut ref_carry, tail)
                };
                let mut chunk_cids = Vec::new();
                if let Some(h) = ws.head.as_ref() {
                    for r in 0..h.len() {
                        chunk_cids.push(h.cid[r]);
                        names.push(h.name(r).to_string());
                    }
                    assert_eq!(h.name_id.len(), h.len());
                    assert_eq!(h.axis_id.len(), h.len());
                    assert_eq!(h.int_offs.len(), h.len() + 1);
                    assert_eq!(h.im_offs.len(), h.len() + 1);
                    assert_eq!(h.fmz.len() + h.obs.len(), 2 * h.pint.len());
                }
                for r in ws.body_start..ws.body_end {
                    chunk_cids.push(ws.body.cid[r]);
                    names.push(ws.body.name(r).to_string());
                }
                assert_eq!(
                    chunk_cids.len(),
                    ref_batch.len(),
                    "rg {rg} span {i} batch len"
                );
                assert_eq!(chunk_cids, ref_batch, "rg {rg} span {i} batch cids");
                if ws.is_empty() {
                    assert!(ref_batch.is_empty());
                }
                seen.push(chunk_cids);
            }
            assert!(carry.is_empty(), "rg {rg}: nothing is left behind");
            assert_eq!(seen.concat(), all, "rg {rg}");
            let want: Vec<String> = (0..all.len()).map(|k| format!("y{k}")).collect();
            assert_eq!(names, want, "rg {rg}");
            for &c in &[1u32, 2, 3, 5] {
                let chunks = seen.iter().filter(|s| s.contains(&c)).count();
                assert_eq!(chunks, 1, "rg {rg}: candidate {c} in {chunks} chunks");
            }
        }
        // Trailing empty read flushes `carry` only when `last == true`.
        let mut carry = span_of(&[9, 9], 0);
        let mid = SpanIn::whole_candidates(&mut carry, SpanIn::default(), false);
        assert!(mid.is_empty());
        assert_eq!(carry.len(), 2);
        let end = SpanIn::whole_candidates(&mut carry, SpanIn::default(), true);
        assert_eq!(end.head.as_ref().unwrap().cid, vec![9, 9]);
        assert!(carry.is_empty());
    }

    /// A recovered row in the v2 layout: it carries its candidate's axis like any observed
    /// row (written once per candidate and row group), the row that stayed empty keeps
    /// `trace_len` 0, and the three decode back to what was encoded.
    #[test]
    fn a_recovered_row_keeps_the_v2_axis_rule() {
        let grid = vec![1.0f32, 2.0, 3.0];
        let want = [
            (vec![], vec![], vec![]),
            (grid.clone(), vec![0.0f32, 5.0, 0.0], vec![0.0f32, 0.9, 0.0]),
            (grid.clone(), vec![1.0, 2.0, 3.0], vec![0.9, 0.9, 0.9]),
        ];
        let mut rows = Rows::default();
        for (rt, int, im) in want.iter().cloned() {
            rows.cid.push(4);
            rows.rt.push(rt);
            rows.intensity.push(int);
            rows.im.push(im);
        }
        let mut enc = chromatograms::Encoder::new(8);
        let e = encode_rows(&mut enc, rows, Layout::V2).unwrap();
        assert_eq!(e.trace_len, vec![0, 3, 3]);
        assert_eq!(e.rt[1], grid, "the recovered row is the first with an axis");
        assert!(e.rt[2].is_empty(), "its observed sibling refers to it");
        assert_eq!((e.trace_offset[1], &e.intensity[1][..]), (1, &[5.0f32][..]));
        let mut d = chromatograms::Decoder::new();
        for (k, (rt, int, im)) in want.iter().enumerate() {
            let got = d
                .row_im(
                    4,
                    &e.rt[k],
                    &e.intensity[k],
                    &e.im[k],
                    e.trace_offset[k],
                    e.trace_len[k],
                )
                .unwrap();
            assert_eq!(
                (got.0, got.1, got.2),
                (&rt[..], &int[..], &im[..]),
                "row {k}"
            );
        }
    }

    /// `retrace.enabled` on an mzML input is refused before any stage runs, and the
    /// default configuration passes any input.
    #[test]
    fn retrace_on_an_mzml_input_is_refused_up_front() {
        let off = Config::default();
        refuse_inputs_without_raw_events(&off, &["run.mzML"]).unwrap();
        let on = Config::from_json(r#"{"retrace":{"enabled":true}}"#).unwrap();
        let err = refuse_inputs_without_raw_events(&on, &["a.d", "run.mzML"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("a.d") || err.contains("run.mzML"), "{err}");
        assert!(err.contains("retrace.enabled = false"), "{err}");
        // The chain's own check names the spectra artifact the same way.
        assert!(raw_input("no/such/spectra_ms2.parquet").is_err());
    }

    #[test]
    fn a_candidate_split_across_row_groups_keeps_the_frames_of_its_window() {
        // Candidate 0 sits in [400, 425] only, candidate 1 in [425, 450] only, and the span
        // starts with the last rows of candidate 0, re-picked in the previous span.
        let win_bounds = [(400.0, 425.0), (425.0, 450.0)];
        let pmz = [424.9995, 425.0005];
        let (lo, hi) = span_candidates(&[0, 0, 1, 1], 1);
        assert_eq!((lo, hi), (0, 2));
        assert_eq!(windows_reaching(&win_bounds, &pmz, lo, hi), [true, true]);
        // Wanted from `next_lo` alone, the frames of [400, 425] were dropped and those rows
        // were rebuilt as zeros.
        assert_eq!(windows_reaching(&win_bounds, &pmz, 1, hi), [false, true]);
        // A span that opens on a new candidate, or holds none, starts at `next_lo`.
        assert_eq!(span_candidates(&[3, 4], 1), (1, 5));
        assert_eq!(span_candidates(&[], 2), (2, 2));
    }

    #[test]
    fn windows_reaching_and_split_groups_avoid_bounding_box_blowup() {
        let win_bounds: Vec<(f64, f64)> = (0..10)
            .map(|w| (400.0 + 25.0 * w as f64, 425.0 + 25.0 * w as f64))
            .collect();
        let pmz = [410.0, 610.0];
        let want = windows_reaching(&win_bounds, &pmz, 0, 2);
        let mut expect = vec![false; 10];
        expect[0] = true;
        expect[8] = true;
        assert_eq!(want, expect);
        assert_eq!(windows_for_cids(&win_bounds, &pmz, [0, 0, 1, 1]), expect);

        // Candidates spanning 6 distinct windows split into 3 sub-spans of <= 2 windows each.
        let pmz6: Vec<f64> = (0..6).map(|i| 412.0 + 25.0 * i as f64).collect();
        let span_cid = vec![0u32, 0, 1, 2, 3, 4, 4, 5];
        let groups = vec![(0, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 8)];
        let subs = split_groups_by_windows(&groups, &span_cid, &win_bounds, &pmz6, 2);
        assert_eq!(subs, vec![(0, 2), (2, 4), (4, 6)]);
        // Row order preserved across sub-spans.
        let flat: Vec<(usize, usize)> = subs
            .iter()
            .flat_map(|&(a, b)| groups[a..b].iter().copied())
            .collect();
        assert_eq!(flat, groups);

        // A single candidate straddling 3 overlapping windows is never split.
        let overlap = [
            (400.0, 460.0),
            (420.0, 480.0),
            (440.0, 500.0),
            (500.0, 550.0),
        ];
        let pmz_ov = [450.0, 520.0];
        let cid_ov = [0u32, 0, 1];
        let grp_ov = [(0, 2), (2, 3)];
        assert_eq!(
            split_groups_by_windows(&grp_ov, &cid_ov, &overlap, &pmz_ov, 2),
            vec![(0, 1), (1, 2)]
        );
    }

    /// Whatever windows are asked for, in any order, and whatever the park may hold, the held
    /// frames are the ones built directly from the raw frame.
    #[test]
    fn held_frames_do_not_depend_on_the_park_budget() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        // Window m/z centres of the slots of three window groups, and a group whose slots
        // overlap in scans (never parked). The last group packs wide (more than 1024 scans).
        type Group = (usize, &'static [(usize, usize, f64)]);
        let groups: [Group; 4] = [
            (40, &[(0, 10, 410.0), (10, 20, 430.0), (20, 30, 490.0)]),
            (40, &[(0, 20, 450.0), (20, 40, 470.0)]),
            (40, &[(0, 25, 410.0), (15, 40, 450.0)]),
            (1100, &[(5, 500, 430.0), (600, 1090, 510.0)]),
        ];
        let raw: Vec<timsrust::Frame> = (0..24)
            .map(|index| {
                let (n_scans, slots) = groups[index % 4];
                let mut f = timsrust::Frame {
                    index,
                    scan_offsets: vec![0],
                    ..Default::default()
                };
                for _ in 0..n_scans {
                    // Frames 0 to 3 are empty.
                    for _ in 0..(if index < 4 { 0 } else { rnd(9) }) {
                        f.tof_indices.push(100 + rnd(700) as u32);
                        f.intensities
                            .push([3, 65_535, 70_000 + rnd(5) as u32][rnd(3)]);
                    }
                    f.scan_offsets.push(f.tof_indices.len());
                }
                f.quadrupole_settings = Arc::new(QuadrupoleSettings {
                    index,
                    scan_starts: slots.iter().map(|s| s.0).collect(),
                    scan_ends: slots.iter().map(|s| s.1).collect(),
                    isolation_mz: slots.iter().map(|s| s.2).collect(),
                    isolation_width: vec![20.0; slots.len()],
                    collision_energy: vec![0.0; slots.len()],
                });
                f
            })
            .collect();
        let quads: Vec<_> = raw.iter().map(|f| f.quadrupole_settings.clone()).collect();
        let (win_bounds, meta, _) = build_ms2_meta_from_quads(&quads, "test.d").unwrap();
        assert!(meta[0].can_park && meta[1].can_park && !meta[2].can_park && meta[3].can_park);
        let ms2_fi: Vec<usize> = (0..raw.len()).collect();
        let ms2_rt: Vec<f64> = ms2_fi.iter().map(|&i| i as f64).collect();
        let n_win = win_bounds.len();
        let mut by_mz: Vec<usize> = (0..n_win).collect();
        by_mz.sort_by(|&a, &b| win_bounds[a].0.total_cmp(&win_bounds[b].0));
        // The walk retrace makes (ascending, one or two windows), then random asks.
        let mut asks: Vec<Vec<usize>> = Vec::new();
        for k in 0..n_win {
            asks.push(vec![by_mz[k]]);
            asks.push(by_mz[k..(k + 2).min(n_win)].to_vec());
        }
        let n_ascending = asks.len();
        for _ in 0..200 {
            asks.push((0..rnd(4)).map(|_| rnd(n_win)).collect());
        }

        let one_frame = TofFrame::new(raw[7].clone()).unwrap().heap_bytes();
        let mut ascending_decodes = Vec::new();
        // The last case has a window no candidate needs: its slots are never parked, and held
        // correctly when asked for all the same.
        let unneeded = by_mz[n_win - 1];
        for (budget, skip) in [
            (0, None),
            (one_frame, None),
            (u64::MAX, None),
            (u64::MAX, Some(unneeded)),
        ] {
            let needed = (0..n_win).map(|w| Some(w) != skip).collect();
            let mut frames: Vec<Option<TofFrame>> = raw.iter().map(|_| None).collect();
            let mut state = Ms2FrameState::new(raw.len(), budget, needed);
            let mut decodes = 0;
            for (k, ask) in asks.iter().enumerate() {
                let mut want = vec![false; n_win];
                ask.iter().for_each(|&w| want[w] = true);
                decodes += hold_window_frames(
                    &mut frames,
                    &want,
                    &win_bounds,
                    &meta,
                    &mut state,
                    &ms2_fi,
                    &ms2_rt,
                    (1.0, 22.0),
                    &|fi, slots| {
                        slots
                            .iter()
                            .map(|s| TofFrame::new_for_scans(&raw[fi], s))
                            .collect()
                    },
                )
                .unwrap();
                if k + 1 == n_ascending {
                    ascending_decodes.push(decodes);
                }
                for (j, m) in meta.iter().enumerate() {
                    let need: Vec<usize> = (0..m.wins.len())
                        .filter(|&p| want[m.wins[p] as usize] && (1..=22).contains(&j))
                        .collect();
                    let ctx = format!("budget {budget} ask {k} frame {j}");
                    let Some(got) = &frames[j] else {
                        assert!(need.is_empty(), "{ctx}");
                        continue;
                    };
                    assert!(!need.is_empty(), "{ctx}");
                    // A frame may still hold a slot of the previous ask beside the wanted ones.
                    let scans = if m.can_park {
                        let held = state.loaded_mask[j];
                        assert!(need.iter().all(|&p| held & (1 << p) != 0), "{ctx}");
                        combined_win_scans(m, held)
                    } else {
                        need.iter().flat_map(|&p| m.win_scans[p].clone()).collect()
                    };
                    let direct = TofFrame::new_for_scans(&raw[j], &scans).unwrap();
                    assert!(*got == direct, "{ctx}");
                }
                let park = &state.park;
                let bytes: u64 = park.slots.values().map(TofFrame::heap_bytes).sum();
                assert!(park.bytes == bytes && bytes <= budget);
                assert!((park.slots.keys()).all(|&(j, p)| Some(meta[j].wins[p] as usize) != skip));
                let bits: u32 = park.mask.iter().map(|m| m.count_ones()).sum();
                assert_eq!(bits as usize, park.slots.len());
            }
        }
        // 16 frames with disjoint slots and 6 without inside the RT range. Unbounded, a
        // frame with disjoint slots is decoded once over the ascending walk.
        assert_eq!(
            ascending_decodes[2],
            16 + ascending_fallback_decodes(&meta, &asks[..n_ascending])
        );
        assert!(ascending_decodes[0] > ascending_decodes[2]);
        assert!(ascending_decodes[1] <= ascending_decodes[0]);
    }

    /// Decodes of the frames that are never parked: one per change of their wanted scans.
    fn ascending_fallback_decodes(meta: &[Ms2FrameMeta], asks: &[Vec<usize>]) -> usize {
        let mut n = 0;
        for m in meta[1..=22].iter().filter(|m| !m.can_park) {
            let mut last = Vec::new();
            for ask in asks {
                let need: Vec<u16> = (m.wins.iter().copied())
                    .filter(|&w| ask.contains(&(w as usize)))
                    .collect();
                n += usize::from(!need.is_empty() && need != last);
                last = need;
            }
        }
        n
    }

    #[test]
    fn frame_budgets_leave_a_small_machine_as_it_was() {
        let of = |gib: u64| FrameBudgets::of(Some(gib << 30), 1);
        for mib in [0u64, 100, 1 << 10, 3 << 10, 4 << 10, 16 << 10] {
            let b = mib << 20;
            assert_eq!(
                FrameBudgets::of(Some(b), 1).ms1_slab,
                (b / 4).clamp(MIN_MS1_SLAB_BYTES, DEFAULT_MS1_SLAB_BYTES)
            );
        }
        assert_eq!((of(64).ms1_slab, of(500).ms1_slab), (4 << 30, 4 << 30));
        assert_eq!((of(8).park, of(500).park), (1 << 30, 2 << 30));
        assert_eq!(FrameBudgets::of(Some(64 << 30), 8), of(8));
        assert_eq!(FrameBudgets::of(None, 4).ms1_slab, DEFAULT_MS1_SLAB_BYTES);
        assert_eq!(FrameBudgets::of(None, 4).park, DEFAULT_MS1_SLAB_BYTES / 4);
    }

    #[test]
    fn frame_major_subspan_is_bit_identical_to_candidate_major_reference() {
        let scan_im: Vec<f64> = (0..12).map(|s| 1.5 - 0.05 * s as f64).collect();
        let make_frame = |index: usize, ms2: bool, inten_mul: u32, zero_at_300: bool| {
            let mut f = timsrust::Frame {
                index,
                ..Default::default()
            };
            let mut off = vec![0usize];
            for sc in 0..12usize {
                for &(tof, base) in &[
                    (100u32, 10u32),
                    (200, 65_535),
                    (300, 50),
                    (500, 20),
                    (502, 30),
                ] {
                    let inten = if zero_at_300 && tof == 300 {
                        0
                    } else if tof == 200 {
                        base + (index as u32) * 100 + sc as u32
                    } else {
                        base.saturating_mul(inten_mul) + sc as u32
                    };
                    f.tof_indices.push(tof);
                    f.intensities.push(inten);
                }
                off.push(f.tof_indices.len());
            }
            f.scan_offsets = off;
            f.quadrupole_settings = Arc::new(if ms2 {
                QuadrupoleSettings {
                    index,
                    scan_starts: vec![0, 6],
                    scan_ends: vec![6, 12],
                    isolation_mz: vec![500.0, 600.0],
                    isolation_width: vec![20.0, 20.0],
                    collision_energy: vec![0.0; 2],
                }
            } else {
                QuadrupoleSettings::default()
            });
            f
        };
        // Frames 0..5: MS1 (frame 2 missing = None; frames 1 and 3 tie in intensity).
        // Frames 5..10: MS2 (frame 7 has 0-intensity events at TOF 300).
        let frames: Vec<Option<TofFrame>> = vec![
            Some(TofFrame::new_tof_band(&make_frame(0, false, 1, false), 90, 520).unwrap()),
            Some(TofFrame::new_tof_band(&make_frame(1, false, 3, false), 90, 520).unwrap()),
            None,
            Some(TofFrame::new_tof_band(&make_frame(3, false, 3, false), 90, 520).unwrap()),
            Some(TofFrame::new_tof_band(&make_frame(4, false, 2, false), 90, 520).unwrap()),
            Some(TofFrame::new(make_frame(5, true, 1, false)).unwrap()),
            Some(TofFrame::new(make_frame(6, true, 2, false)).unwrap()),
            Some(TofFrame::new(make_frame(7, true, 1, true)).unwrap()),
            Some(TofFrame::new(make_frame(8, true, 4, false)).unwrap()),
            Some(TofFrame::new(make_frame(9, true, 1, false)).unwrap()),
        ];
        let ms1_rt = vec![10.0, 11.0, 12.0, 13.0, 14.0];
        let ms1_fi = vec![0usize, 1, 2, 3, 4];
        let ms2_rt = vec![10.0, 11.0, 12.0, 13.0, 14.0];
        let ms2_fi = vec![5usize, 6, 7, 8, 9];
        let tof_win = |lo: f64, hi: f64| -> (u32, u32) {
            if lo > hi || hi < 0.0 || !lo.is_finite() || !hi.is_finite() || lo > 900.0 {
                (1, 0)
            } else {
                (lo.ceil().max(0.0) as u32, hi.floor() as u32)
            }
        };
        let mz_of = |t: f64| t;
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let (ftol, prec_tol, hw, half1) = (0.01, 0.01, 0.35, 1usize);
        let pmz = vec![500.0, 600.0];
        let centre = vec![1.25, 1.05];
        let apex_rt = vec![12.0, 11.5];
        let pad_win = (vec![11.0, 11.0], vec![13.0, 13.0]);

        let ms2_quads: Vec<Arc<QuadrupoleSettings>> = ms2_fi
            .iter()
            .map(|&fi| Arc::new(frames[fi].as_ref().unwrap().quad().clone()))
            .collect();
        let (_, ms2_meta, quad_table) = build_ms2_meta_from_quads(&ms2_quads, "test.d").unwrap();
        let ms2_quad_id: Vec<u32> = ms2_meta.iter().map(|m| m.quad_id).collect();
        let mut span = SpanIn::default();
        let mut name_map = HashMap::new();
        let grid0 = vec![10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0]; // 15.0 is an unmatched miss
        let push_row = |s: &mut SpanIn,
                        nm_map: &mut HashMap<String, u32>,
                        cid: u32,
                        name: &str,
                        fmz: f64,
                        pint: f32,
                        rt: Vec<f32>,
                        int: Vec<f32>| {
            let im = vec![0.0f32; int.len()];
            let tlen = int.len() as u32;
            s.push_test_row(nm_map, cid, name, fmz, fmz, pint, &rt, &int, &im, 0, tlen);
        };
        // Candidate 0: window-grid with Frag (normal + lent recovered + lent unrecovered + empty TOF + zero-intensity event),
        // Ms1 (mono, iso1, iso2 -> triggers isom1), and Copy (skeleton zero fragment with grid!).
        push_row(
            &mut span,
            &mut name_map,
            0,
            "y1",
            200.0,
            1.0,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "y2",
            300.0,
            0.8,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "y3_lent_ok",
            100.0,
            0.5,
            vec![],
            vec![],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "y4_lent_empty",
            800.0,
            0.5,
            vec![],
            vec![],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "y5_empty_tof",
            950.0,
            0.5,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "ms1_mono",
            500.0,
            0.0,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "ms1_iso1",
            501.0,
            0.0,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "ms1_iso2",
            502.0,
            0.0,
            grid0.clone(),
            vec![0.0; 6],
        );
        push_row(
            &mut span,
            &mut name_map,
            0,
            "b1_copy_skel",
            400.0,
            0.0,
            grid0.clone(),
            vec![0.0; 6],
        );
        // Candidate 1: sparse mode (distinct per-row axes).
        push_row(
            &mut span,
            &mut name_map,
            1,
            "y1",
            100.0,
            0.9,
            vec![10.0, 12.0, 14.0],
            vec![0.0; 3],
        );
        push_row(
            &mut span,
            &mut name_map,
            1,
            "y2",
            200.0,
            0.7,
            vec![11.0, 13.0],
            vec![0.0; 2],
        );
        push_row(
            &mut span,
            &mut name_map,
            1,
            "ms1_mono",
            500.0,
            0.0,
            vec![10.0, 12.0],
            vec![0.0; 2],
        );
        push_row(
            &mut span,
            &mut name_map,
            1,
            "ms1_iso1",
            501.0,
            0.0,
            vec![11.0, 13.0],
            vec![0.0; 2],
        );
        let groups = vec![(0, 9), (9, 13)];

        // Reference candidate-major oracle (using `sum_row` + `point_sum` + `ms1_frames`).
        let ref_lost = AtomicU64::new(0);
        let ref_done: Vec<(Vec<RowOut>, Apex)> = groups
            .iter()
            .map(|&(g0, g1)| {
                let c0 = span.cid[g0] as usize;
                let t_apex = apex_rt[c0];
                let rts: Vec<Vec<f32>> = (g0..g1).map(|r| span.rt_slice(r).to_vec()).collect();
                let grid = shared_grid(&rts);
                let mut apex = Apex::new(span.cid[g0]);
                let out: Vec<RowOut> = (g0..g1)
                    .map(|r| {
                        let own = span.rt_slice(r);
                        let c = span.cid[r] as usize;
                        let lent = own.is_empty() && !span.is_ms1_prefix(r);
                        let pts = match grid {
                            Some(g) if lent => g,
                            _ => own,
                        };
                        let kind = row_kind(
                            !pts.is_empty(),
                            pmz[c],
                            centre[c],
                            span.fmz[r],
                            span.name(r),
                            span.pint[r],
                            true,
                        );
                        if kind == Kind::Copy {
                            if !own.is_empty()
                                && !span.is_ms1_prefix(r)
                                && span.stored_int(r).iter().all(|&x| x == 0.0)
                            {
                                ref_lost.fetch_add(1, Ordering::Relaxed);
                            }
                            return RowOut::copied(
                                span.stored_int(r).to_vec(),
                                span.stored_im(r).to_vec(),
                            );
                        }
                        let frag = kind == Kind::Frag;
                        let band = scan_band(&scan_im, centre[c] - hw, centre[c] + hw);
                        let points: Vec<Point> = pts
                            .iter()
                            .map(|&tf| {
                                let t = tf as f64;
                                if frag {
                                    let j = nearest_index(&ms2_rt, t);
                                    let f = ((ms2_rt[j] - t).abs() <= RT_MATCH_S)
                                        .then(|| frames[ms2_fi[j]].as_ref())
                                        .flatten();
                                    match f {
                                        Some(f) => (
                                            vec![f],
                                            crate::stages::convert::tims_frames::slot_scans(
                                                f.quad(),
                                                pmz[c],
                                                band,
                                            ),
                                        ),
                                        None => (Vec::new(), Vec::new()),
                                    }
                                } else {
                                    (ms1_frames(t, half1, &ms1_rt, &ms1_fi, &frames), vec![band])
                                }
                            })
                            .collect();
                        let tof = if frag {
                            let m = span.fmz[r] * mass_off.factor_at(span.fmz[r]);
                            tof_win(m * (1.0 - ftol), m * (1.0 + ftol))
                        } else {
                            let m = span.fmz[r];
                            tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol))
                        };
                        let t = sum_row(
                            &points,
                            tof,
                            &scan_im,
                            !frag,
                            nearest_at(pts, t_apex),
                            frag.then_some(APEX_MZ_HALF_POINTS),
                        );
                        if lent {
                            let inside =
                                &t.int[chromatograms::window_span(pts, pad_win.0[c], pad_win.1[c])];
                            if !inside.iter().any(|&x| x > 0.0) {
                                return RowOut::copied(
                                    span.stored_int(r).to_vec(),
                                    span.stored_im(r).to_vec(),
                                );
                            }
                        }
                        let raw_mz = (t.w > 0.0).then(|| mz_of(t.tofw / t.w));
                        RowOut {
                            kind,
                            rt: lent.then(|| pts.to_vec()),
                            int: t.int,
                            im: if frag {
                                t.im
                            } else {
                                span.stored_im(r).to_vec()
                            },
                            events: t.events,
                            misses: if frag { t.misses } else { 0 },
                            ms1_residual_ppm: raw_mz
                                .filter(|_| !frag && span.name(r) == "ms1_mono")
                                .map(|m| (m - span.fmz[r]) / span.fmz[r] * 1e6),
                            at_apex: t.at_apex,
                            obs_mz: raw_mz.filter(|m| frag && m.is_finite()),
                        }
                    })
                    .collect();
                if t_apex.is_finite() {
                    let centre_c = centre[c0];
                    let (mut mono, mut iso1) = (None, None);
                    for (r, o) in (g0..g1).zip(&out) {
                        let rt_r = o.rt.as_deref().unwrap_or(span.rt_slice(r));
                        let v = nearest_point(rt_r, &o.int, t_apex);
                        match span.name(r) {
                            "ms1_mono" if o.kind == Kind::Ms1 => {
                                apex.ms1[0] = Some(v);
                                apex.ms1_im = (o.at_apex.inten > 0.0)
                                    .then(|| o.at_apex.imw / o.at_apex.inten);
                                mono = Some(r);
                            }
                            "ms1_iso1" if o.kind == Kind::Ms1 => {
                                apex.ms1[1] = Some(v);
                                iso1 = Some(r);
                            }
                            "ms1_iso2" if o.kind == Kind::Ms1 => apex.ms1[2] = Some(v),
                            nm if nm.starts_with("ms1") => {}
                            _ => {
                                apex.rebuilt += (o.kind == Kind::Frag) as u32;
                                apex.inten += v;
                                if o.kind == Kind::Frag {
                                    apex.add_fragment_im(o.at_apex, centre_c);
                                }
                                let sp =
                                    chromatograms::window_span(rt_r, pad_win.0[c0], pad_win.1[c0]);
                                apex.n_matched += o.int[sp].iter().any(|&x| x > 0.0) as i32;
                            }
                        }
                    }
                    if let (Some(rm), Some(ri)) = (mono, iso1) {
                        if let Some(k) = nearest_at(span.rt_slice(rm), t_apex) {
                            let m = isom1_mz(span.fmz[rm], span.fmz[ri]);
                            let fs = ms1_frames(
                                span.rt_slice(rm)[k] as f64,
                                half1,
                                &ms1_rt,
                                &ms1_fi,
                                &frames,
                            );
                            let band = scan_band(&scan_im, centre_c - hw, centre_c + hw);
                            let tof = tof_win(m * (1.0 - prec_tol), m * (1.0 + prec_tol));
                            apex.ms1_m1 = Some(point_sum(&fs, &[band], tof, &scan_im).inten);
                        }
                    }
                }
                (out, apex)
            })
            .collect();

        let opt_bits = |o: Option<f64>| o.map(f64::to_bits);
        let mut scratch = FrameMajorScratch::default();
        for layout in [Layout::V1, Layout::V2] {
            let got_lost = AtomicU64::new(0);
            let got_done = sum_subspan_frame_major_with(
                &span,
                &groups,
                &frames,
                &ms1_rt,
                &ms1_fi,
                &ms2_rt,
                &ms2_fi,
                &ms2_quad_id,
                &quad_table,
                &scan_im,
                &pmz,
                &centre,
                &apex_rt,
                &tof_win,
                &mz_of,
                &mass_off,
                ftol,
                prec_tol,
                hw,
                half1,
                true,
                layout,
                Some(Skeleton { ms1: true }),
                &got_lost,
                Some(&pad_win),
                &mut scratch,
            );
            assert_eq!(
                got_lost.load(Ordering::Relaxed),
                ref_lost.load(Ordering::Relaxed)
            );
            assert_eq!(got_done.len(), ref_done.len());
            for (ci, (got_cand, (want_rows, want_ap))) in
                got_done.into_iter().zip(&ref_done).enumerate()
            {
                let (g0, _) = groups[ci];
                assert_eq!(
                    got_cand.rows.len(),
                    want_rows.len(),
                    "layout={layout:?} cand {ci}"
                );
                let mut int_pos = 0usize;
                let mut im_pos = 0usize;
                for (ri, (rm, w)) in got_cand.rows.iter().zip(want_rows).enumerate() {
                    let stored_int = &got_cand.int_vals[int_pos..int_pos + rm.stored_len as usize];
                    int_pos += rm.stored_len as usize;
                    let stored_im = &got_cand.im_vals[im_pos..im_pos + rm.im_stored_len as usize];
                    im_pos += rm.im_stored_len as usize;
                    let mut dense_int = Vec::new();
                    let mut dense_im = Vec::new();
                    if layout == Layout::V2 {
                        chromatograms::append_dense(
                            stored_int,
                            rm.trace_offset,
                            rm.trace_len,
                            &mut dense_int,
                        );
                        chromatograms::append_dense(
                            stored_im,
                            rm.trace_offset,
                            rm.trace_len,
                            &mut dense_im,
                        );
                    } else {
                        dense_int.extend_from_slice(stored_int);
                        dense_im.extend_from_slice(stored_im);
                    }
                    assert!(
                        rm.kind == w.kind,
                        "layout={layout:?} cand {ci} row {ri} kind"
                    );
                    let got_rt = span.axis(rm.out_axis_id);
                    let want_rt = w.rt.as_deref().unwrap_or(span.rt_slice(g0 + ri));
                    assert_eq!(got_rt, want_rt, "layout={layout:?} cand {ci} row {ri} rt");
                    assert_eq!(
                        dense_int.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        w.int.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "layout={layout:?} cand {ci} row {ri} int"
                    );
                    assert_eq!(
                        dense_im.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        w.im.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "layout={layout:?} cand {ci} row {ri} im"
                    );
                    assert_eq!(rm.events, w.events, "cand {ci} row {ri} events");
                    assert_eq!(rm.misses, w.misses, "cand {ci} row {ri} misses");
                    assert_eq!(
                        opt_bits(rm.ms1_residual_ppm),
                        opt_bits(w.ms1_residual_ppm),
                        "cand {ci} row {ri} ms1_residual_ppm"
                    );
                    assert_eq!(opt_bits(rm.obs_mz), opt_bits(w.obs_mz));
                    assert_eq!(rm.recovered, w.rt.is_some());
                }
                let ga = got_cand.apex.finish();
                let wa = Apex {
                    cid: want_ap.cid,
                    rebuilt: want_ap.rebuilt,
                    inten: want_ap.inten,
                    n_matched: want_ap.n_matched,
                    ms1: want_ap.ms1,
                    im_w: want_ap.im_w,
                    im_dev: want_ap.im_dev,
                    ms1_im: want_ap.ms1_im,
                    ms1_m1: want_ap.ms1_m1,
                }
                .finish();
                assert_eq!(ga.cid, wa.cid);
                assert_eq!(
                    ga.frag().map(|(a, n)| (a.to_bits(), n)),
                    wa.frag().map(|(a, n)| (a.to_bits(), n))
                );
                assert_eq!(
                    [ga.ms1(0), ga.ms1(1), ga.ms1(2)].map(opt_bits),
                    [wa.ms1(0), wa.ms1(1), wa.ms1(2)].map(opt_bits)
                );
                assert_eq!(opt_bits(ga.im_mad()), opt_bits(wa.im_mad()));
                assert_eq!(opt_bits(ga.ms1_im()), opt_bits(wa.ms1_im()));
                assert_eq!(opt_bits(ga.ms1_m1()), opt_bits(wa.ms1_m1()));
            }
        }
    }

    #[test]
    fn nearest_at_binary_search_matches_linear_scan_on_ties_duplicates_and_non_finite() {
        let linear = |rt: &[f32], t: f64| -> Option<usize> {
            let mut best: Option<(f64, usize)> = None;
            for (k, &r) in rt.iter().enumerate() {
                let d = (r as f64 - t).abs();
                if d < best.map_or(f64::MAX, |b| b.0) {
                    best = Some((d, k));
                }
            }
            best.map(|b| b.1)
        };
        let slices: &[&[f32]] = &[
            &[],
            &[5.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 3.0],
            &[1.0, 2.0, 2.0, 2.0, 4.0],
            &[-3.0, -1.0, 0.0, 0.0, 2.5, 5.0],
        ];
        let queries = [
            -10.0,
            -2.0,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
            3.75,
            5.0,
            99.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &rt in slices {
            for &t in &queries {
                assert_eq!(nearest_at(rt, t), linear(rt, t), "rt={rt:?} t={t}");
            }
        }
    }

    #[test]
    fn ms1_slab_bounds_cover_isom1_iso2_and_mass_offset() {
        let grid = vec![10.0f32, 11.0, 12.0];
        let z1_mono = 500.0f64;
        let sp = mumdia_core::constants::ISOTOPE_SPACING; // z = 1
        let make_span = |shift: f64| {
            let mut s = SpanIn::default();
            let mut map = HashMap::new();
            for (name, mz) in [
                ("ms1_mono", z1_mono * shift),
                ("ms1_iso1", (z1_mono + sp) * shift),
                ("ms1_iso2", (z1_mono + 2.0 * sp) * shift),
            ] {
                s.push_test_row(
                    &mut map, 0, name, mz, mz, 0.0, &grid, &[0.0; 3], &[0.0; 3], 0, 3,
                );
            }
            s
        };
        // Simulate +/- 100 ppm MS1 mass offset baked into the MS1 rows' m/z.
        for shift in [1.0 - 100e-6, 1.0 + 100e-6] {
            let span = make_span(shift);
            let prec_tol = 20e-6;
            let tof_win = |lo: f64, hi: f64| -> (u32, u32) {
                ((lo * 100.0).ceil() as u32, (hi * 100.0).floor() as u32)
            };
            let (lo, hi) = subspan_ms1_tof_bounds_with(
                &span,
                &[(0, 3)],
                &[z1_mono],
                &[1.0],
                &[11.0],
                tof_win,
                prec_tol,
                true,
            );
            let m1_mz = isom1_mz(span.fmz[0], span.fmz[1]);
            let (m1_lo, m1_hi) = tof_win(m1_mz * (1.0 - prec_tol), m1_mz * (1.0 + prec_tol));
            let (iso2_lo, iso2_hi) = tof_win(
                span.fmz[2] * (1.0 - prec_tol),
                span.fmz[2] * (1.0 + prec_tol),
            );
            assert!(
                lo <= m1_lo && m1_hi <= hi,
                "shift={shift}: [{lo}, {hi}] vs m1 [{m1_lo}, {m1_hi}]"
            );
            assert!(
                lo <= iso2_lo && iso2_hi <= hi,
                "shift={shift}: [{lo}, {hi}] vs iso2 [{iso2_lo}, {iso2_hi}]"
            );
        }
        // Disabled MS1 returns empty range.
        let span = make_span(1.0);
        assert_eq!(
            subspan_ms1_tof_bounds_with(
                &span,
                &[(0, 3)],
                &[z1_mono],
                &[1.0],
                &[11.0],
                |lo, hi| ((lo * 100.0).ceil() as u32, (hi * 100.0).floor() as u32),
                20e-6,
                false,
            ),
            (1, 0)
        );
    }

    #[test]
    fn readers_scale_inversely_with_chains() {
        assert_eq!(
            [1, 2, 4, 8, 16].map(|c| readers_for_chains(64, 32, c)),
            [3, 1, 1, 1, 1]
        );
        assert_eq!(readers_for_chains(2, 32, 1), 2);
        assert_eq!(readers_for_chains(64, 3, 1), 3);
        assert_eq!(readers_for_chains(0, 32, 1), 1);
        assert!(grow_readers_for_chains(8).is_none());
    }

    #[test]
    fn nearest_index_cursor_matches_nearest_index_ascending_descending_ties_and_nan() {
        let grids: &[&[f64]] = &[
            &[],
            &[5.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 3.0, 3.0, 5.0],
            &[-10.0, -5.0, 0.0, 0.0, 2.5, 5.0, 10.0, 100.0],
        ];
        let seq = [
            -20.0,
            -10.0,
            -7.5,
            -5.0,
            0.0,
            -0.0,
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
            4.0,
            5.0,
            7.5,
            10.0,
            55.0,
            100.0,
            200.0,
            // Descending + jumps + NaN/Inf.
            100.0,
            2.5,
            -20.0,
            f64::NAN,
            3.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            0.0,
            10.0,
        ];
        for &rts in grids {
            let mut cur = 0usize;
            for &t in &seq {
                let got = nearest_index_cursor(rts, t, &mut cur);
                let want = nearest_index(rts, t);
                assert_eq!(got, want, "rts={rts:?} t={t} cur={cur}");
            }
            // Start cursor at end of array.
            let mut cur_end = rts.len();
            for &t in &seq {
                assert_eq!(
                    nearest_index_cursor(rts, t, &mut cur_end),
                    nearest_index(rts, t)
                );
            }
        }
    }

    #[test]
    fn quad_id_dedup_groups_identical_quads_regardless_of_frame_index() {
        let q0 = Arc::new(QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 4],
            scan_ends: vec![4, 8],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![25.0, 35.0],
        });
        let q0_ptr = q0.clone();
        let q0_struct = Arc::new(QuadrupoleSettings {
            index: 99,
            scan_starts: vec![0, 4],
            scan_ends: vec![4, 8],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![40.0, 50.0],
        });
        let q1 = Arc::new(QuadrupoleSettings {
            index: 2,
            scan_starts: vec![0, 4],
            scan_ends: vec![4, 8],
            isolation_mz: vec![500.0, 620.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![25.0, 35.0],
        });
        let q_neg0 = Arc::new(QuadrupoleSettings {
            index: 3,
            scan_starts: vec![0, 4],
            scan_ends: vec![4, 8],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0, 0.0],
        });
        let (_bounds, meta, table) =
            build_ms2_meta_from_quads(&[q0, q0_ptr, q0_struct, q1, q_neg0], "test.d").unwrap();
        assert_eq!(table.len(), 2);
        assert_eq!(meta[0].quad_id, 0);
        assert_eq!(meta[1].quad_id, 0);
        assert_eq!(meta[2].quad_id, 0);
        assert_eq!(meta[3].quad_id, 1);
        assert_eq!(meta[4].quad_id, 0);
    }

    #[test]
    fn flat_axis_encoder_and_parallel_trim_match_legacy_encode_rows_bits() {
        let dir = std::env::temp_dir().join(format!("mumdia_flat_enc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let grid_a = [1.0f32, 2.0, 3.0, 4.0];
        let grid_neg0 = [1.0f32, -0.0, 3.0, 4.0];
        let nan1 = f32::from_bits(0x7fc0_0001);
        let nan2 = f32::from_bits(0x7fc0_0002);
        let grid_nan1 = [1.0f32, nan1, 3.0, 4.0];
        let grid_nan2 = [1.0f32, nan2, 3.0, 4.0];

        struct Spec {
            cid: u32,
            name: &'static str,
            rt: Vec<f32>,
            dense_int: Vec<f32>,
            dense_im: Vec<f32>,
            // Non-canonical stored v2 input overrides (`None` uses canonical `stored_run`).
            stored_override: Option<(Vec<f32>, Vec<f32>, u32, u32)>,
            kind: Kind,
        }
        let specs = [
            Spec {
                cid: 1,
                name: "y1",
                rt: vec![],
                dense_int: vec![],
                dense_im: vec![],
                stored_override: None,
                kind: Kind::Copy,
            },
            Spec {
                cid: 1,
                name: "y2_rec",
                rt: grid_a.to_vec(),
                dense_int: vec![0.0, 5.0, 0.0, 0.0],
                dense_im: vec![0.0, 1.1, 0.0, 0.0],
                stored_override: None,
                kind: Kind::Frag,
            },
            Spec {
                cid: 1,
                name: "y3_skel_zero",
                rt: grid_a.to_vec(),
                dense_int: vec![0.0, 0.0, 0.0, 0.0],
                dense_im: vec![0.0, 0.0, 0.0, 0.0],
                stored_override: None,
                kind: Kind::Copy,
            },
            Spec {
                cid: 1,
                name: "y4_neg0",
                rt: grid_neg0.to_vec(),
                dense_int: vec![0.0, -0.0, 2.0, 0.0],
                dense_im: vec![0.0, 0.9, 1.0, 0.0],
                stored_override: Some((vec![0.0, -0.0, 2.0, 0.0], vec![0.0, 0.9, 1.0, 0.0], 0, 4)),
                kind: Kind::Copy,
            },
            Spec {
                cid: 1,
                name: "y5_nan1",
                rt: grid_nan1.to_vec(),
                dense_int: vec![0.0, nan1, 0.0, 0.0],
                dense_im: vec![0.0, 0.8, 0.0, 0.0],
                stored_override: None,
                kind: Kind::Copy,
            },
            Spec {
                cid: 1,
                name: "y6_nan2",
                rt: grid_nan2.to_vec(),
                dense_int: vec![0.0, nan2, 0.0, 0.0],
                dense_im: vec![0.0, 0.7, 0.0, 0.0],
                stored_override: None,
                kind: Kind::Copy,
            },
            Spec {
                cid: 2,
                name: "ms1_mono",
                rt: grid_a.to_vec(),
                dense_int: vec![0.0, 10.0, 20.0, 0.0],
                dense_im: vec![0.5, 0.6, 0.7, 0.8],
                stored_override: None,
                kind: Kind::Ms1,
            },
            Spec {
                cid: 2,
                name: "b1_copy_noncanon",
                rt: grid_a.to_vec(),
                dense_int: vec![0.0, 0.0, 3.0, 0.0],
                dense_im: vec![0.0, 0.0, 1.2, 0.0],
                stored_override: Some((vec![0.0, 3.0, 0.0], vec![0.0, 1.2, 0.0], 1, 4)),
                kind: Kind::Copy,
            },
        ];
        let n = specs.len();
        let opt = Optional {
            frag_mz: true,
            frag_obs_mz: true,
            im: true,
            q1_class: false,
        };
        for layout in [Layout::V1, Layout::V2] {
            for rg in 1..=n + 1 {
                let mut ref_rows = Rows::default();
                for (i, sp) in specs.iter().enumerate() {
                    ref_rows.cid.push(sp.cid);
                    ref_rows.name.push(sp.name.to_string());
                    ref_rows.frag_mz.push(100.0 + i as f64);
                    ref_rows.frag_obs_mz.push(200.0 + i as f64);
                    ref_rows.predicted_intensity.push(0.5);
                    ref_rows.rt.push(sp.rt.clone());
                    ref_rows.intensity.push(sp.dense_int.clone());
                    ref_rows.im.push(sp.dense_im.clone());
                }
                let ref_path = dir.join(format!("ref_{layout:?}_{rg}.parquet"));
                let ref_path_s = ref_path.to_str().unwrap();
                let mut ref_enc = chromatograms::Encoder::new(rg);
                let ref_encoded = encode_rows(&mut ref_enc, ref_rows, layout).unwrap();
                let mut rw = chromatograms::writer(ref_path_s, rg, layout);
                rw.write_cols(ref_encoded.into_cols(layout, opt)).unwrap();
                rw.close().unwrap();

                // Build `SpanOut` split into `head` (rows 0..3) and `body` (rows 3..n).
                let build_part = |range: std::ops::Range<usize>| -> SpanOutPart {
                    let mut span = SpanIn::default();
                    let mut map = HashMap::new();
                    let mut rows = Vec::new();
                    let mut int_vals = Vec::new();
                    let mut im_vals = Vec::new();
                    for (local, i) in range.clone().enumerate() {
                        let sp = &specs[i];
                        let (in_int, in_im, in_off, tlen) = match (&sp.stored_override, layout) {
                            (Some((si, sm, off, len)), Layout::V2) => {
                                (si.clone(), sm.clone(), *off, *len)
                            }
                            _ => (
                                sp.dense_int.clone(),
                                sp.dense_im.clone(),
                                0u32,
                                sp.dense_int.len() as u32,
                            ),
                        };
                        span.push_test_row(
                            &mut map,
                            sp.cid,
                            sp.name,
                            100.0 + i as f64,
                            200.0 + i as f64,
                            0.5,
                            &sp.rt,
                            &in_int,
                            &in_im,
                            in_off,
                            tlen,
                        );
                        let (out_off, out_int, out_im) = if layout == Layout::V1 {
                            (0u32, sp.dense_int.clone(), sp.dense_im.clone())
                        } else {
                            let (lo, hi) = chromatograms::stored_run(&in_int);
                            let off = if lo == hi { 0 } else { in_off + lo as u32 };
                            let mut om = Vec::new();
                            if lo < hi {
                                append_dense_slice(
                                    &in_im,
                                    in_off as usize,
                                    in_off as usize + lo,
                                    in_off as usize + hi,
                                    &mut om,
                                );
                            }
                            (off, in_int[lo..hi].to_vec(), om)
                        };
                        int_vals.extend_from_slice(&out_int);
                        im_vals.extend_from_slice(&out_im);
                        rows.push(RowMeta {
                            kind: sp.kind,
                            out_axis_id: span.axis_id[local],
                            trace_offset: out_off,
                            trace_len: sp.rt.len() as u32,
                            stored_len: out_int.len() as u32,
                            im_stored_len: out_im.len() as u32,
                            obs_mz: None,
                            ms1_residual_ppm: None,
                            events: 0,
                            misses: 0,
                            recovered: false,
                        });
                    }
                    let len = span.len();
                    SpanOutPart {
                        span,
                        start: 0,
                        end: len,
                        cands: vec![CandOut {
                            rows,
                            int_vals,
                            im_vals,
                            apex: Apex::new(specs[range.start].cid),
                        }],
                    }
                };
                let got_path = dir.join(format!("got_{layout:?}_{rg}.parquet"));
                let got_path_s = got_path.to_str().unwrap();
                let mut fenc = FlatAxisEncoder::new(rg);
                let cols = fenc
                    .encode_span(
                        SpanOut {
                            parts: vec![build_part(0..3), build_part(3..n)],
                        },
                        layout,
                        opt,
                    )
                    .unwrap();
                let mut gw = chromatograms::writer(got_path_s, rg, layout);
                gw.write_cols(cols).unwrap();
                gw.close().unwrap();

                type ReadAllRow = (u32, String, Vec<u32>, Vec<u32>, Vec<u32>);
                let read_all = |p: &str| -> Vec<ReadAllRow> {
                    let tf = TableFile::open(p).unwrap();
                    let mut out = Vec::new();
                    chromatograms::for_each_row(&tf, |r| {
                        out.push((
                            r.cid,
                            r.name.to_string(),
                            r.rt.iter().map(|x| x.to_bits()).collect(),
                            r.intensity.iter().map(|x| x.to_bits()).collect(),
                            r.im.unwrap_or(&[]).iter().map(|x| x.to_bits()).collect(),
                        ));
                        Ok(())
                    })
                    .unwrap();
                    out
                };
                assert_eq!(
                    read_all(got_path_s),
                    read_all(ref_path_s),
                    "layout={layout:?} rg={rg}"
                );
                if layout == Layout::V2 {
                    let rt_f = TableFile::open(ref_path_s).unwrap();
                    let gt_f = TableFile::open(got_path_s).unwrap();
                    assert_eq!(
                        gt_f.u32(chromatograms::TRACE_OFFSET).unwrap(),
                        rt_f.u32(chromatograms::TRACE_OFFSET).unwrap()
                    );
                    assert_eq!(
                        gt_f.u32(chromatograms::TRACE_LEN).unwrap(),
                        rt_f.u32(chromatograms::TRACE_LEN).unwrap()
                    );
                    assert_eq!(
                        gt_f.list_f32(chromatograms::RT_AXIS)
                            .unwrap()
                            .into_iter()
                            .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                            .collect::<Vec<_>>(),
                        rt_f.list_f32(chromatograms::RT_AXIS)
                            .unwrap()
                            .into_iter()
                            .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn span_in_read_flat_csr_matches_for_each_row_v1_v2_and_skeleton() {
        let dir = std::env::temp_dir().join(format!("mumdia_span_in_csr_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let grid = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut base = Rows::default();
        let data = [
            (
                1u32,
                "y1",
                grid.clone(),
                vec![0.0, 5.0, 0.0, 0.0],
                vec![0.0, 1.1, 0.0, 0.0],
            ),
            (1u32, "y2_skel", grid.clone(), vec![0.0; 4], vec![0.0; 4]),
            (1u32, "y3_empty", vec![], vec![], vec![]),
            (1u32, "ms1_mono", grid.clone(), vec![0.0; 4], vec![0.0; 4]),
            (2u32, "y1", vec![10.0, 20.0], vec![3.0, 0.0], vec![0.9, 0.0]),
            (
                2u32,
                "y2_neg0",
                vec![10.0, 20.0],
                vec![-0.0, 4.0],
                vec![0.8, 0.7],
            ),
        ];
        for (i, (c, nm, rt, int, im)) in data.iter().enumerate() {
            base.cid.push(*c);
            base.name.push((*nm).to_string());
            base.frag_mz.push(200.0 + i as f64);
            base.frag_obs_mz.push(200.5 + i as f64);
            base.predicted_intensity.push(0.5);
            base.rt.push(rt.clone());
            base.intensity.push(int.clone());
            base.im.push(im.clone());
        }
        let opt = Optional {
            frag_mz: true,
            frag_obs_mz: true,
            im: true,
            q1_class: false,
        };
        for layout in [Layout::V1, Layout::V2] {
            for rg in [1usize, 2, 3, 6] {
                let path = dir.join(format!("tbl_{layout:?}_{rg}.parquet"));
                let path_s = path.to_str().unwrap();
                let mut rows = Rows {
                    cid: base.cid.clone(),
                    name: base.name.clone(),
                    frag_mz: base.frag_mz.clone(),
                    frag_obs_mz: base.frag_obs_mz.clone(),
                    predicted_intensity: base.predicted_intensity.clone(),
                    rt: base.rt.clone(),
                    intensity: base.intensity.clone(),
                    im: base.im.clone(),
                    ..Rows::default()
                };
                if layout == Layout::V2 {
                    let mut enc = chromatograms::Encoder::new(rg);
                    rows = encode_rows(&mut enc, rows, Layout::V2).unwrap();
                }
                let mut w = chromatograms::writer(path_s, rg, layout);
                w.write_cols(rows.into_cols(layout, opt)).unwrap();
                w.close().unwrap();

                let tf = TableFile::open(path_s).unwrap();
                let mut want = Vec::new();
                chromatograms::for_each_row(&tf, |r| {
                    want.push((
                        r.cid,
                        r.name.to_string(),
                        r.frag_mz.unwrap().to_bits(),
                        r.frag_obs_mz.unwrap().to_bits(),
                        r.predicted_intensity.to_bits(),
                        r.rt.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        r.intensity.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        r.im.unwrap()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                    ));
                    Ok(())
                })
                .unwrap();

                let mut got = Vec::new();
                let mut first = 0usize;
                for n in tf.row_group_rows() {
                    let sp = SpanIn::read(&tf, first, n, layout, opt).unwrap();
                    if layout == Layout::V2 && rg == 6 {
                        assert_eq!(sp.rt_has_nan.len(), 2, "one deduped axis per candidate");
                        assert!(
                            sp.stored_int(1).is_empty(),
                            "skeleton zero row stored empty"
                        );
                        assert!(sp.stored_im(1).is_empty(), "skeleton zero row stored empty");
                    }
                    for r in 0..sp.len() {
                        let mut di = Vec::new();
                        let mut dm = Vec::new();
                        chromatograms::append_dense(
                            sp.stored_int(r),
                            sp.trace_offset[r],
                            sp.trace_len[r],
                            &mut di,
                        );
                        chromatograms::append_dense(
                            sp.stored_im(r),
                            sp.trace_offset[r],
                            sp.trace_len[r],
                            &mut dm,
                        );
                        got.push((
                            sp.cid[r],
                            sp.name(r).to_string(),
                            sp.fmz[r].to_bits(),
                            sp.obs[r].to_bits(),
                            sp.pint[r].to_bits(),
                            sp.rt_slice(r)
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            di.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            dm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ));
                    }
                    first += n;
                }
                assert_eq!(got, want, "layout={layout:?} rg={rg}");
            }
        }

        // Reject mismatched `im_trimmed.len() != intensity_trimmed.len()` in v2.
        let bad_path = dir.join("bad_v2_im.parquet");
        let bad_s = bad_path.to_str().unwrap();
        write_table(
            bad_s,
            vec![
                Col::U32("candidate_id".into(), vec![0]),
                Col::Str("frag_name".into(), vec!["y1".into()]),
                Col::F64("frag_mz".into(), vec![200.0]),
                Col::F64("frag_obs_mz".into(), vec![200.0]),
                Col::F32("predicted_intensity".into(), vec![1.0]),
                Col::LargeListF32(chromatograms::RT_AXIS.into(), vec![vec![1.0, 2.0]]),
                Col::LargeListF32(chromatograms::INTENSITY_TRIMMED.into(), vec![vec![5.0]]),
                Col::U32(chromatograms::TRACE_OFFSET.into(), vec![0]),
                Col::U32(chromatograms::TRACE_LEN.into(), vec![2]),
                Col::LargeListF32(chromatograms::IM_TRIMMED.into(), vec![vec![1.0, 1.1]]),
            ],
        )
        .unwrap();
        let bad_tf = TableFile::open(bad_s).unwrap();
        let err = SpanIn::read(&bad_tf, 0, 1, Layout::V2, opt)
            .err()
            .expect("must reject mismatched im_trimmed length")
            .to_string();
        assert!(err.contains("mobility values beside"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn joint_score_optimized_is_bit_identical_to_naive_reference() {
        let im: Vec<f64> = (0..64).map(|s| 1.32 - 0.002 * s as f64).collect();
        let make_fr = |events: &[(usize, u32, u32)]| {
            let mut by_scan = vec![Vec::new(); 64];
            for &(sc, tof, inten) in events {
                by_scan[sc].push((tof, inten));
            }
            let mut f = timsrust::Frame::default();
            let mut off = vec![0usize];
            for bucket in by_scan {
                for (t, i) in bucket {
                    f.tof_indices.push(t);
                    f.intensities.push(i);
                }
                off.push(f.tof_indices.len());
            }
            f.scan_offsets = off;
            f.quadrupole_settings = Arc::new(QuadrupoleSettings::default());
            TofFrame::new(f).unwrap()
        };
        let frames = vec![
            Some(make_fr(&[
                (12, 100, 70_000),
                (13, 100, 10),
                (12, 200, 50),
                (45, 300, 80_000),
            ])),
            Some(make_fr(&[(14, 100, 200), (14, 200, 100), (46, 200, 100)])),
        ];
        // Includes zero-hit fragment (TOF 900) and leaves bin 0 empty (`inten[0] == 0.0`).
        let wins = [(100u32, 100), (200, 200), (300, 300), (900, 900)];
        let pred = [0.8f64, 0.2, 0.5, 0.3];
        let (a, b) = (1.18, 1.32);
        let fl_ref = vec![
            (frames[0].as_ref().unwrap(), SmallScans::One(0, 64)),
            (frames[1].as_ref().unwrap(), SmallScans::One(0, 64)),
        ];
        let (ws, wc) = joint_score(&fl_ref, &wins, &pred, &im, a, b);
        let mut sc = RepickScratch {
            wins: wins.to_vec(),
            pred: pred.to_vec(),
            sqrt_pred: pred.iter().map(|p| p.sqrt()).collect(),
            fl: vec![(0, 0), (1, 0)],
            quad_cache: vec![SmallScans::One(0, 64)],
            ..RepickScratch::default()
        };
        let norm_p = pred.iter().sum::<f64>().sqrt();
        let (gs, gc) = joint_score_scratch(&mut sc, &frames, norm_p, &im, a, b);
        assert_eq!(gs.to_bits(), ws.to_bits());
        assert_eq!(gc.to_bits(), wc.to_bits());

        // Tie case & all-zero case.
        let mut sc_zero = RepickScratch {
            wins: vec![(900, 900)],
            pred: vec![1.0],
            sqrt_pred: vec![1.0],
            fl: vec![(0, 0)],
            quad_cache: vec![SmallScans::One(0, 64)],
            ..RepickScratch::default()
        };
        let (zs, zc) = joint_score_scratch(&mut sc_zero, &frames, 1.0, &im, a, b);
        assert_eq!(zs.to_bits(), 0.0f64.to_bits());
        assert!(zc.is_nan());

        // Verify exact fallback path above `2^53`.
        let big = [EXACT_F64_INT, 1.0, 1.0, 2.0, 3.0, 0.0, 5.0];
        let mut pref = Vec::new();
        let mut got_band = vec![0.0; big.len()];
        band_sums_into(&big, 1, &mut pref, &mut got_band);
        let want_band: Vec<f64> = (0..big.len())
            .map(|i| {
                big[i.saturating_sub(1)..(i + 2).min(big.len())]
                    .iter()
                    .sum()
            })
            .collect();
        assert_eq!(
            got_band.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want_band.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn repick_subspan_from_span_matches_legacy_repick_data_bits() {
        let im: Vec<f64> = (0..40).map(|s| 1.30 - 0.003 * s as f64).collect();
        let make_ms2 = |index: usize, q: Arc<QuadrupoleSettings>, evs: &[(usize, u32, u32)]| {
            let mut by_scan = vec![Vec::new(); 40];
            for &(sc, t, i) in evs {
                by_scan[sc].push((t, i));
            }
            let mut f = timsrust::Frame {
                index,
                ..Default::default()
            };
            let mut off = vec![0usize];
            for b in by_scan {
                for (t, i) in b {
                    f.tof_indices.push(t);
                    f.intensities.push(i);
                }
                off.push(f.tof_indices.len());
            }
            f.scan_offsets = off;
            f.quadrupole_settings = q;
            TofFrame::new(f).unwrap()
        };
        let q0 = Arc::new(QuadrupoleSettings {
            index: 0,
            scan_starts: vec![0, 20],
            scan_ends: vec![20, 40],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0; 2],
        });
        let q1 = Arc::new(QuadrupoleSettings {
            index: 1,
            scan_starts: vec![0, 20],
            scan_ends: vec![20, 40],
            isolation_mz: vec![500.0, 600.0],
            isolation_width: vec![20.0, 20.0],
            collision_energy: vec![0.0; 2],
        });
        let frames = vec![
            Some(make_ms2(0, q0.clone(), &[(5, 100, 50), (5, 200, 200)])),
            Some(make_ms2(1, q1.clone(), &[(6, 100, 500), (6, 200, 100)])),
        ];
        let ms2_rt = [10.0, 20.0];
        let ms2_fi = [0usize, 1];
        let (_, meta, quad_table) = build_ms2_meta_from_quads(&[q0, q1], "test.d").unwrap();
        let ms2_quad_id: Vec<u32> = meta.iter().map(|m| m.quad_id).collect();
        let tof_win = |lo: f64, hi: f64| -> (u32, u32) { (lo.ceil() as u32, hi.floor() as u32) };
        let mass_off = MassOffset {
            scalar_ppm: 0.0,
            grid_mz: Vec::new(),
            grid_ppm: Vec::new(),
        };
        let mut span = SpanIn::default();
        let mut map = HashMap::new();
        // Candidate 0 (rank 0): valid fragments + excluded ms1 + excluded zero pint.
        span.push_test_row(&mut map, 0, "y1", 100.0, 100.0, 0.8, &[], &[], &[], 0, 0);
        span.push_test_row(&mut map, 0, "y2", 200.0, 200.0, 0.2, &[], &[], &[], 0, 0);
        span.push_test_row(
            &mut map,
            0,
            "ms1_mono",
            500.0,
            500.0,
            1.0,
            &[],
            &[],
            &[],
            0,
            0,
        );
        span.push_test_row(&mut map, 0, "b1", 150.0, 150.0, 0.0, &[], &[], &[], 0, 0);
        // Candidate 1 (not rank 0): must be skipped.
        span.push_test_row(&mut map, 1, "y1", 100.0, 100.0, 1.0, &[], &[], &[], 0, 0);
        // Candidate 2 (rank 0, peak tie -> earlier peak wins).
        span.push_test_row(&mut map, 2, "y1", 100.0, 100.0, 1.0, &[], &[], &[], 0, 0);
        let sub_groups = [(0, 4), (4, 5), (5, 6)];
        let pmz = [500.0, 500.0, 500.0];
        let im_lo = [1.18f32; 3];
        let im_hi = [1.30f32; 3];
        let apex_rt = [10.0, 10.0, 10.0];
        let data = RepickData {
            alt: vec![(0, 1, 20.0), (2, 1, 10.0), (9, 1, 10.0)],
        };
        let mut rank0_bits = vec![0u64; 1];
        bit_set(&mut rank0_bits, 0);
        bit_set(&mut rank0_bits, 2);
        let (got_picks, got_dump) = repick_subspan(
            &span,
            &sub_groups,
            &data,
            10.0,
            &mass_off,
            &rank0_bits,
            &apex_rt,
            &pmz,
            (&im_lo, &im_hi),
            &[],
            None,
            0.0,
            0.0,
            &ms2_rt,
            &ms2_fi,
            &ms2_quad_id,
            &quad_table,
            &frames,
            &im,
            &tof_win,
            true,
        );
        // Legacy reference over same rows.
        let mut want_picks = Vec::new();
        let mut want_dump = Vec::new();
        for &(g0, g1) in &sub_groups {
            let c = span.cid[g0];
            let ci = c as usize;
            if ci == 1 {
                continue;
            }
            let fs: Vec<(f64, f64)> = (g0..g1)
                .filter(|&r| span.pint[r] > 0.0 && !span.name(r).starts_with("ms1"))
                .map(|r| (span.fmz[r], span.pint[r] as f64))
                .collect();
            let tol = 10.0 * 1e-6;
            let wins: Vec<(u32, u32)> = fs
                .iter()
                .map(|&(m, _)| tof_win(m * (1.0 - tol), m * (1.0 + tol)))
                .collect();
            let pred: Vec<f64> = fs.iter().map(|x| x.1).collect();
            let band = scan_band(&im, im_lo[ci] as f64, im_hi[ci] as f64);
            let mut best = (0.0f64, f64::NAN, f64::NAN);
            let peaks = std::iter::once(apex_rt[ci])
                .chain(data.alt.iter().filter(|x| x.0 == c).map(|x| x.2));
            for (order, t0) in peaks.enumerate() {
                let lo = ms2_rt.partition_point(|&t| t < t0 - REPICK_RT_HW_S);
                let hi = ms2_rt.partition_point(|&t| t < t0 + REPICK_RT_HW_S);
                let fl: Vec<(&TofFrame, SmallScans)> = (lo..hi)
                    .filter_map(|j| frames[ms2_fi[j]].as_ref())
                    .map(|f| (f, slot_scans_small(f.quad(), pmz[ci], band)))
                    .filter(|(_, s)| !s.is_empty())
                    .collect();
                let (s, cen) =
                    joint_score(&fl, &wins, &pred, &im, im_lo[ci] as f64, im_hi[ci] as f64);
                want_dump.push((c, order as u32, t0, s));
                if s > best.0 {
                    best = (s, t0, cen);
                }
            }
            if best.0 > 0.0 {
                want_picks.push((c, best.1, best.2));
            }
        }
        assert_eq!(got_picks.len(), want_picks.len());
        for (g, w) in got_picks.iter().zip(&want_picks) {
            assert_eq!(
                (g.0, g.1.to_bits(), g.2.to_bits()),
                (w.0, w.1.to_bits(), w.2.to_bits())
            );
        }
        assert_eq!(got_dump.len(), want_dump.len());
        for (g, w) in got_dump.iter().zip(&want_dump) {
            assert_eq!(
                (g.0, g.1, g.2.to_bits(), g.3.to_bits()),
                (w.0, w.1, w.2.to_bits(), w.3.to_bits())
            );
        }
        // Candidate 0 moves to t=20.0 (better match to 0.8:0.2 prediction); candidate 2 ties at 10.0.
        assert_eq!(got_picks[0].1, 20.0);
        assert_eq!(got_picks[1].1, 10.0);
    }

    #[test]
    fn span_reorder_preserves_order_handles_errors_and_never_deadlocks() {
        for n_readers in [1usize, 2, 3, 4] {
            for n_spans in [0usize, 1, 2, 7, 50] {
                let reorder = SpanReorder::new(n_spans, n_readers);
                let rr = &reorder;
                let got = std::thread::scope(|sc| {
                    let mut handles = Vec::new();
                    for tid in 0..n_readers {
                        handles.push(sc.spawn(move || {
                            while let Some(idx) = rr.claim() {
                                if (idx + tid) % 3 == 0 {
                                    std::thread::yield_now();
                                }
                                let s = SpanIn {
                                    cid: vec![idx as u32],
                                    ..SpanIn::default()
                                };
                                rr.finish(idx, Ok(s));
                            }
                        }));
                    }
                    let mut out = Vec::with_capacity(n_spans);
                    for i in 0..n_spans {
                        out.push(rr.recv(i).unwrap().cid[0]);
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                    out
                });
                let want: Vec<u32> = (0..n_spans as u32).collect();
                assert_eq!(got, want, "n_readers={n_readers} n_spans={n_spans}");
            }
        }
        // Mid-stream error abort wakes blocked readers without deadlocking.
        let reorder = SpanReorder::new(20, 3);
        let rr = &reorder;
        let err = std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for _ in 0..3 {
                handles.push(sc.spawn(move || {
                    while let Some(idx) = rr.claim() {
                        if idx == 3 {
                            rr.finish(idx, Err(anyhow!("boom")));
                            break;
                        }
                        rr.finish(
                            idx,
                            Ok(SpanIn {
                                cid: vec![idx as u32],
                                ..SpanIn::default()
                            }),
                        );
                    }
                }));
            }
            let mut seen_err = None;
            for i in 0..20 {
                if let Err(e) = rr.recv(i) {
                    seen_err = Some(e.to_string());
                    rr.abort();
                    break;
                }
            }
            for h in handles {
                h.join().unwrap();
            }
            seen_err
        });
        assert!(err.is_some_and(|m| m.contains("boom")));
    }

    #[test]
    fn apex_row_compact_size_and_roundtrip() {
        assert_eq!(std::mem::size_of::<ApexRow>(), 64);
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let r = ApexRow::from_opts(
            77,
            Some((-0.0f32, 5)),
            [Some(0.0), Some(-0.0), Some(nan)],
            Some(0.0),
            None,
            Some(123.5),
        );
        assert_eq!(r.cid, 77);
        assert_eq!(
            r.frag().map(|(a, n)| (a.to_bits(), n)),
            Some(((-0.0f32).to_bits(), 5))
        );
        assert_eq!(r.ms1(0).map(f64::to_bits), Some(0.0f64.to_bits()));
        assert_eq!(r.ms1(1).map(f64::to_bits), Some((-0.0f64).to_bits()));
        assert_eq!(r.ms1(2).map(f64::to_bits), Some(nan.to_bits()));
        assert_eq!(r.im_mad().map(f64::to_bits), Some(0.0f64.to_bits()));
        assert_eq!(r.ms1_im(), None);
        assert_eq!(r.ms1_m1(), Some(123.5));

        let empty = ApexRow::from_opts(3, None, [None; 3], None, None, None);
        assert_eq!(empty.frag(), None);
        assert_eq!([empty.ms1(0), empty.ms1(1), empty.ms1(2)], [None; 3]);
        assert_eq!(
            (empty.im_mad(), empty.ms1_im(), empty.ms1_m1()),
            (None, None, None)
        );
        assert_eq!(
            empty,
            ApexRow::from_opts(3, None, [None; 3], None, None, None)
        );
    }

    #[test]
    fn read_retrace_windows_matches_reference_f64_f32_duplicates_and_errors() {
        let dir = std::env::temp_dir().join(format!("mumdia_retrace_win_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let n_cand = 5usize;
        let mut ex_bits = vec![0u64; 1];
        bit_set(&mut ex_bits, 0);
        bit_set(&mut ex_bits, 2);

        // 1. f64 table with duplicate candidate 0 (last row wins: finite replaces -inf/+inf).
        let f64_p = dir.join("win_f64.parquet");
        let f64_s = f64_p.to_str().unwrap();
        write_table(
            f64_s,
            vec![
                Col::U32("candidate_id".into(), vec![0, 0, 1, 2, 99]),
                Col::F64("rt_pred_cal".into(), vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                Col::F64(
                    "rt_lo".into(),
                    vec![f64::NEG_INFINITY, 10.0, 1.0, 20.0, 0.0],
                ),
                Col::F64("rt_hi".into(), vec![f64::INFINITY, 15.0, 2.0, 30.0, 100.0]),
                Col::OptF64(
                    "im_lo".into(),
                    vec![Some(0.8), Some(0.9), None, Some(1.0), None],
                ),
                Col::OptF64(
                    "im_hi".into(),
                    vec![Some(1.0), Some(1.1), None, Some(1.2), None],
                ),
                Col::OptF64(
                    "im_pred_cal".into(),
                    vec![Some(0.9), Some(1.0), None, Some(1.1), None],
                ),
            ],
        )
        .unwrap();
        for keep_rt in [false, true] {
            for keep_im in [false, true] {
                let w = read_retrace_windows(
                    f64_s, n_cand, &ex_bits, 2, false, keep_rt, keep_im, false,
                )
                .unwrap();
                assert_eq!((w.rt_min, w.rt_max), (10.0, 30.0));
                assert_eq!(w.pad_win.is_some(), keep_rt);
                if let Some((lo, hi)) = &w.pad_win {
                    assert_eq!((lo[0], hi[0]), (10.0, 15.0));
                    assert_eq!((lo[2], hi[2]), (20.0, 30.0));
                    assert!(lo[3] == f64::NEG_INFINITY && hi[3] == f64::INFINITY);
                }
                assert_eq!(w.centre_own[0], 1.0);
                assert!(w.centre_own[1].is_nan());
                assert_eq!(w.centre_own[2], 1.1);
                assert_eq!(w.im_bounds.is_some(), keep_im);
                if let Some((il, ih)) = &w.im_bounds {
                    assert_eq!((il[0], ih[0]), (0.9f32, 1.1f32));
                    assert_eq!((il[2], ih[2]), (1.0f32, 1.2f32));
                }
            }
        }
        // Absent `ex_cid` expands RT range to (-inf, +inf).
        let mut ex_miss = ex_bits.clone();
        bit_set(&mut ex_miss, 4);
        let wm =
            read_retrace_windows(f64_s, n_cand, &ex_miss, 3, false, false, false, false).unwrap();
        assert_eq!((wm.rt_min, wm.rt_max), (f64::NEG_INFINITY, f64::INFINITY));

        // 2. f32 table without IM columns.
        let f32_p = dir.join("win_f32.parquet");
        let f32_s = f32_p.to_str().unwrap();
        write_table(
            f32_s,
            vec![
                Col::U32("candidate_id".into(), vec![0, 2]),
                Col::F32("rt_lo".into(), vec![5.5, 8.25]),
                Col::F32("rt_hi".into(), vec![12.0, 19.5]),
            ],
        )
        .unwrap();
        let w32 =
            read_retrace_windows(f32_s, n_cand, &ex_bits, 2, false, false, true, false).unwrap();
        assert_eq!((w32.rt_min, w32.rt_max), (5.5, 19.5));
        assert!(w32.im_bounds.is_none());
        assert!(w32.centre_own.iter().all(|v| v.is_nan()));

        // 3. All-null IM columns clear `centre_own` and return `im_bounds = None`.
        let null_im_p = dir.join("win_null_im.parquet");
        let null_im_s = null_im_p.to_str().unwrap();
        write_table(
            null_im_s,
            vec![
                Col::U32("candidate_id".into(), vec![0, 2]),
                Col::F64("rt_lo".into(), vec![1.0, 2.0]),
                Col::F64("rt_hi".into(), vec![3.0, 4.0]),
                Col::OptF64("im_lo".into(), vec![None, None]),
                Col::OptF64("im_hi".into(), vec![None, None]),
                Col::OptF64("im_pred_cal".into(), vec![Some(0.9), Some(1.0)]),
            ],
        )
        .unwrap();
        let wn = read_retrace_windows(null_im_s, n_cand, &ex_bits, 2, false, false, true, false)
            .unwrap();
        assert!(wn.im_bounds.is_none());
        assert!(wn.centre_own.iter().all(|v| v.is_nan()));

        // 4. NaN RT and IM bounds are rejected with row named.
        let nan_rt_p = dir.join("win_nan_rt.parquet");
        let nan_rt_s = nan_rt_p.to_str().unwrap();
        write_table(
            nan_rt_s,
            vec![
                Col::U32("candidate_id".into(), vec![0]),
                Col::F64("rt_lo".into(), vec![f64::NAN]),
                Col::F64("rt_hi".into(), vec![5.0]),
            ],
        )
        .unwrap();
        let err = read_retrace_windows(nan_rt_s, n_cand, &ex_bits, 1, false, false, false, false)
            .err()
            .expect("must reject NaN rt_lo")
            .to_string();
        assert!(err.contains("NaN RT bound"), "{err}");

        let nan_im_p = dir.join("win_nan_im.parquet");
        let nan_im_s = nan_im_p.to_str().unwrap();
        write_table(
            nan_im_s,
            vec![
                Col::U32("candidate_id".into(), vec![0]),
                Col::F64("rt_lo".into(), vec![1.0]),
                Col::F64("rt_hi".into(), vec![5.0]),
                Col::OptF64("im_lo".into(), vec![Some(f64::NAN)]),
                Col::OptF64("im_hi".into(), vec![Some(1.0)]),
                Col::OptF64("im_pred_cal".into(), vec![Some(0.9)]),
            ],
        )
        .unwrap();
        let err = read_retrace_windows(nan_im_s, n_cand, &ex_bits, 1, false, false, true, false)
            .err()
            .expect("must reject NaN im_lo")
            .to_string();
        assert!(err.contains("NaN 1/K0 bound"), "{err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn by_candidate_dense_fast_path_matches_scatter() {
        let dir = std::env::temp_dir().join(format!("mumdia_dense_pmz_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (tag, cids, vals) in [
            ("empty", vec![], vec![]),
            (
                "dense",
                vec![0u32, 1, 2, 3],
                vec![400.0, 500.0, 600.0, 700.0],
            ),
            ("unordered", vec![2u32, 0, 3], vec![600.0, 400.0, 700.0]),
            ("duplicate", vec![0u32, 1, 1], vec![400.0, 500.0, 550.0]),
        ] {
            let p = dir.join(format!("{tag}.parquet"));
            let ps = p.to_str().unwrap();
            write_table(
                ps,
                vec![
                    Col::U32("candidate_id".into(), cids.clone()),
                    Col::F64("precursor_mz".into(), vals.clone()),
                ],
            )
            .unwrap();
            let tf = TableFile::open(ps).unwrap();
            let (got_n, got_pmz) = load_pmz(&tf, cids.clone()).unwrap();
            let want_n = cids.iter().map(|&c| c as usize + 1).max().unwrap_or(0);
            let want_pmz = by_candidate(&cids, vals.into_iter(), want_n);
            assert_eq!(got_n, want_n, "{tag}");
            assert_eq!(
                got_pmz.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_pmz.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{tag}"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn repick_prior_weight_applies_explicit_sigma_with_floors() {
        // Inactive when both explicit prior sigmas are 0.
        assert_eq!(repick_prior_weight(15.0, 0.0, Some(0.05), 0.0), 1.0);
        // Positive RT prior sigma applies smoothly regardless of scale (no magic cutoff).
        let w_wide = repick_prior_weight(60.0, 60.0, None, 0.0);
        assert!(w_wide > REPICK_RT_PRIOR_FLOOR && w_wide < 1.0);
        // Centered peak gets full weight 1.0.
        assert!((repick_prior_weight(0.0, 2.0, Some(0.0), 0.008) - 1.0).abs() < 1e-12);
        // Far-off peak decays smoothly to the non-zero floors (0.25 RT * 0.20 IM = 0.05).
        let w_rt_far = repick_prior_weight(100.0, 2.0, None, 0.0);
        assert!((w_rt_far - REPICK_RT_PRIOR_FLOOR).abs() < 1e-12);
        let w_im_far = repick_prior_weight(0.0, 0.0, Some(1.0), 0.008);
        assert!((REPICK_IM_PRIOR_FLOOR..REPICK_IM_PRIOR_FLOOR + 1e-4).contains(&w_im_far));
        let w_both_far = repick_prior_weight(100.0, 2.0, Some(1.0), 0.008);
        assert!(w_both_far >= REPICK_RT_PRIOR_FLOOR * REPICK_IM_PRIOR_FLOOR);
        // Closer peak always beats a farther peak.
        let w_near = repick_prior_weight(1.0, 2.0, Some(0.004), 0.008);
        let w_mid = repick_prior_weight(6.0, 2.0, Some(0.016), 0.008);
        assert!(w_near > w_mid && w_mid > w_both_far);
    }

    /// A synthetic diaPASEF run and the tables retrace reads for it. MS1 plus three window
    /// groups of two slots each over 100 scans, 24 cycles; the slots of the third group
    /// overlap in scans. Every candidate's rows are one row group.
    struct SyntheticRun {
        dir: std::path::PathBuf,
        raw: std::path::PathBuf,
    }

    impl SyntheticRun {
        /// `(precursor m/z, 1/K0 scan centre, window group)`, ascending in m/z.
        const CANDS: [(f64, usize, usize); 10] = [
            (498.0, 25, 0),
            (505.0, 20, 0),
            (512.5, 30, 0),
            (530.0, 25, 1),
            (555.0, 35, 2),
            (690.0, 65, 0),
            (705.0, 60, 0),
            (725.0, 70, 1),
            (750.0, 55, 2),
            (755.0, 60, 2),
        ];

        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_str().unwrap().to_string()
        }

        fn new(tag: &str) -> Self {
            use crate::stages::convert::tdf_tests::{encode_tdf_frame_blob, write_synthetic_d};
            const N_SCANS: usize = 100;
            let dir = std::env::temp_dir().join(format!("mumdia_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            // The m/z and 1/K0 scales come from the metadata alone, so an empty run gives them.
            let blank = write_synthetic_d(
                &format!("{tag}_blank"),
                &[(9, 1, N_SCANS, encode_tdf_frame_blob(N_SCANS, &[(0, 1, 1)]))],
            );
            let cal = RawTdf::open(blank.to_str().unwrap()).unwrap();
            let frag_mz = |c: usize, k: usize| 300.0 + 37.0 * c as f64 + 111.0 * k as f64;
            let iso = mumdia_core::constants::ISOTOPE_SPACING / 2.0;

            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut rnd = |n: u64| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed % n
            };
            let n_frames = 24 * 4;
            let mut frames = Vec::new();
            for fi in 0..n_frames {
                let level = fi % 4;
                let cycle = (fi / 4) as i64;
                let mut peaks: Vec<(usize, u32, u32)> = (0..400)
                    .map(|_| {
                        let mz = 280.0 + rnd(900_000) as f64 / 1000.0;
                        (
                            rnd(N_SCANS as u64) as usize,
                            cal.tof_of(mz) as u32,
                            1 + rnd(60) as u32,
                        )
                    })
                    .collect();
                for (c, &(pmz, sc, g)) in Self::CANDS.iter().enumerate() {
                    let mzs: Vec<f64> = if level == 0 {
                        (-1..3).map(|i| pmz + iso * i as f64).collect()
                    } else if level == g + 1 {
                        (0..3).map(|k| frag_mz(c, k)).collect()
                    } else {
                        continue;
                    };
                    let apex = 6 + c as i64;
                    let height = 90_000 / (1 + 3 * (cycle - apex).pow(2)) as u32;
                    for (k, mz) in mzs.into_iter().enumerate() {
                        for ds in 0..7usize {
                            let x = height / (1 + k as u32) / (1 + ds.abs_diff(3) as u32);
                            peaks.push((
                                sc + ds - 3,
                                (cal.tof_of(mz).round() as i64 + rnd(3) as i64 - 1) as u32,
                                1 + x + rnd(20) as u32,
                            ));
                        }
                    }
                }
                peaks.sort_unstable();
                frames.push((
                    if level == 0 { 0i64 } else { 9 },
                    peaks.len() as i64,
                    N_SCANS,
                    encode_tdf_frame_blob(N_SCANS, &peaks),
                ));
            }
            let scan_im = |s: usize| cal.im_of_scan(s as f64);
            let raw = write_synthetic_d(tag, &frames);
            rusqlite::Connection::open(raw.join("analysis.tdf"))
                .unwrap()
                .execute_batch(
                    "DELETE FROM DiaFrameMsMsWindows;
                     INSERT INTO DiaFrameMsMsWindows VALUES
                       (1, 10, 40, 500.0, 26.0, 30.0), (1, 50, 80, 700.0, 26.0, 30.0),
                       (2, 10, 40, 525.0, 26.0, 30.0), (2, 50, 80, 725.0, 26.0, 30.0),
                       (3, 10, 60, 550.0, 26.0, 30.0), (3, 40, 80, 750.0, 26.0, 30.0);
                     UPDATE DiaFrameMsMsInfo SET WindowGroup = (Frame - 1) % 4;",
                )
                .unwrap();
            let s = SyntheticRun { dir, raw };

            // `write_synthetic_d` puts frame `fi` at 1.0 + 0.1 * fi seconds.
            let grid = |level: usize| -> Vec<f32> {
                (0..24)
                    .map(|c| 1.0 + 0.1 * (4 * c + level) as f32)
                    .collect()
            };
            let n = Self::CANDS.len();
            let mut rows = Rows::default();
            for (c, &(pmz, _, g)) in Self::CANDS.iter().enumerate() {
                for k in 0..6usize {
                    let ms1 = k >= 3;
                    rows.cid.push(c as u32);
                    rows.name.push(match k {
                        3 => "ms1_mono".into(),
                        4 => "ms1_iso1".into(),
                        5 => "ms1_iso2".into(),
                        _ => format!("y{}", k + 3),
                    });
                    let mz = if ms1 {
                        pmz + iso * (k - 3) as f64
                    } else {
                        frag_mz(c, k)
                    };
                    rows.frag_mz.push(mz);
                    rows.frag_obs_mz.push(mz);
                    rows.predicted_intensity
                        .push(if ms1 { 0.0 } else { 1.0 / (1 + k) as f32 });
                    let rt = grid(if ms1 { 0 } else { g + 1 });
                    rows.intensity.push(vec![1.0; rt.len()]);
                    rows.im.push(vec![1.0; rt.len()]);
                    rows.rt.push(rt);
                }
            }
            let mut enc = chromatograms::Encoder::new(6);
            let rows = encode_rows(&mut enc, rows, Layout::V2).unwrap();
            let opt = Optional {
                im: true,
                ..Optional::ALL
            };
            let mut w = chromatograms::writer(&s.path("centroid.parquet"), 6, Layout::V2);
            w.write_cols(rows.into_cols(Layout::V2, opt)).unwrap();
            w.close().unwrap();

            let ids: Vec<u32> = (0..n as u32).collect();
            let apex: Vec<f64> = (0..n).map(|c| 1.0 + 0.4 * (6 + c) as f64).collect();
            let im: Vec<f64> = Self::CANDS.iter().map(|x| scan_im(x.1)).collect();
            write_table(
                &s.path("lib.parquet"),
                vec![
                    Col::U32("candidate_id".into(), ids.clone()),
                    Col::F64(
                        "precursor_mz".into(),
                        Self::CANDS.iter().map(|x| x.0).collect(),
                    ),
                ],
            )
            .unwrap();
            write_table(
                &s.path("run_windows.parquet"),
                vec![
                    Col::U32("candidate_id".into(), ids.clone()),
                    Col::F64("rt_lo".into(), vec![0.0; n]),
                    Col::F64("rt_hi".into(), vec![20.0; n]),
                    Col::F64("im_lo".into(), im.iter().map(|x| x - 0.1).collect()),
                    Col::F64("im_hi".into(), im.iter().map(|x| x + 0.1).collect()),
                    Col::F64("im_pred_cal".into(), im.clone()),
                ],
            )
            .unwrap();
            let some = |x: f64| vec![Some(x); n];
            write_table(
                &s.path("psms.parquet"),
                vec![
                    Col::U32("candidate_id".into(), ids.clone()),
                    Col::I32("peak_rank".into(), vec![0; n]),
                    Col::F64("apex_rt".into(), apex.clone()),
                    Col::OptF64("apex_im".into(), im.iter().copied().map(Some).collect()),
                    Col::F32("apex_intensity".into(), vec![1.0; n]),
                    Col::I32("n_matched_fragments".into(), vec![3; n]),
                    Col::OptF64("ms1_mono".into(), some(1.0)),
                    Col::OptF64("ms1_iso1".into(), some(1.0)),
                    Col::OptF64("ms1_iso2".into(), some(1.0)),
                    Col::OptF64("ms1_isom1".into(), some(1.0)),
                    Col::OptF64("apex_im_mad".into(), some(0.01)),
                    Col::OptF64("ms1_apex_im".into(), some(1.0)),
                ],
            )
            .unwrap();
            write_table(
                &s.path("psms.parquet.peaks.parquet"),
                vec![
                    Col::U32("candidate_id".into(), ids),
                    Col::I32("peak_rank".into(), vec![1; n]),
                    Col::F64("apex_rt".into(), apex.iter().map(|t| t + 0.8).collect()),
                ],
            )
            .unwrap();
            ArtifactReport {
                logical_name: "psms_extracted".into(),
                schema_name: "psms_extracted".into(),
                schema_version: 4,
                stage: "extract".into(),
                rows: n as u64,
                content_hash: String::new(),
                params: json!({}),
                stats: Default::default(),
                model_identity: None,
                elapsed_ms: 0,
            }
            .write_for(&s.path("psms.parquet"))
            .unwrap();
            drop(cal);
            let _ = std::fs::remove_dir_all(blank);
            s
        }

        /// The bytes of both output tables, and the frames decoded.
        fn retrace(&self, budgets: FrameBudgets, threads: usize) -> (Vec<u8>, Vec<u8>, u64) {
            let (out, out_psms) = (self.path("chrom.parquet"), self.path("psms_out.parquet"));
            let cfg = RetraceConfig {
                enabled: true,
                repick: true,
                ..Default::default()
            };
            let p = RetraceParams {
                raw: self.raw.to_str().unwrap(),
                chromatograms: &self.path("centroid.parquet"),
                psms_extracted: &self.path("psms.parquet"),
                out_psms: &out_psms,
                run_windows: &self.path("run_windows.parquet"),
                library_precursors: &self.path("lib.parquet"),
                mass_cal: None,
                extract: &ExtractConfig::default(),
                out: &out,
                cfg: &cfg,
                config_hash: "",
                ms1_denoise: false,
                repick_rt_prior_sigma: 0.0,
                repick_im_prior_sigma: 0.0,
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run_budgeted(p, Some(budgets)))
                .unwrap();
            let report: ArtifactReport =
                mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
            (
                std::fs::read(&out).unwrap(),
                std::fs::read(&out_psms).unwrap(),
                report.stats["frames_decoded"].as_u64().unwrap(),
            )
        }
    }

    impl Drop for SyntheticRun {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
            let _ = std::fs::remove_dir_all(&self.raw);
        }
    }

    /// The whole stage over a run with real (encoded) frames: neither the budgets, which
    /// decide what is decoded again, nor the thread count reach the output.
    #[test]
    fn a_synthetic_run_is_byte_identical_at_any_budget_and_thread_count() {
        let run = SyntheticRun::new("retrace_e2e");
        let budgets = |ms1_slab, park| FrameBudgets { ms1_slab, park };
        let (chrom, psms, all_parked) = run.retrace(budgets(u64::MAX, u64::MAX), 1);
        let events = TableFile::open(&run.path("chrom.parquet"))
            .unwrap()
            .list_f32(Layout::V2.intensity_column())
            .unwrap();
        assert!(events.iter().all(|v| !v.is_empty()));
        for threads in [1, 16] {
            for (b, min_decoded) in [
                (budgets(u64::MAX, u64::MAX), all_parked),
                (budgets(u64::MAX, 40_000), all_parked + 1),
                (budgets(u64::MAX, 0), all_parked + 48),
                // Several MS1 slabs: 24 MS1 frames decoded for each one loaded.
                (budgets(10_000, u64::MAX), all_parked + 24),
            ] {
                let got = run.retrace(b, threads);
                assert!(got.2 >= min_decoded, "{b:?}: {} frames decoded", got.2);
                assert!(
                    got.0 == chrom,
                    "{b:?} threads {threads}: chromatograms differ"
                );
                assert!(
                    got.1 == psms,
                    "{b:?} threads {threads}: psms_extracted differ"
                );
            }
        }
    }

    /// The borrowed decode gives the frames the owned one gave.
    #[test]
    fn a_borrowed_decode_builds_the_owned_frames() {
        let run = SyntheticRun::new("retrace_borrowed");
        let raw = RawTdf::open(run.raw.to_str().unwrap()).unwrap();
        let dec = FrameDecoder::new(&raw, "run.d");
        for fi in 0..raw.reader.len() {
            let f = raw.frame(fi).unwrap();
            let sets = [
                vec![(10, 40)],
                vec![(50, 80), (0, 5)],
                vec![],
                vec![(90, 200)],
            ];
            let slots = dec.slots(fi, &sets).unwrap();
            for (scans, got) in sets.iter().zip(slots) {
                assert_eq!(got, TofFrame::new_for_scans(&f, scans).unwrap());
            }
            let band = dec
                .with(fi, |d| TofFrame::new_tof_band(d, 90_000, 200_000))
                .unwrap();
            assert_eq!(band, TofFrame::new_tof_band(&f, 90_000, 200_000).unwrap());
        }
        assert!(dec.slots(raw.reader.len(), &[vec![]]).is_err());
    }
}
