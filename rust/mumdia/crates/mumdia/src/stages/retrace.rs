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
//! The frames inside the candidates' RT windows are decoded once and held
//! (`convert::tims_frames::TofFrame`); the chromatograms are then streamed one row group at
//! a time, so memory does not grow with the number of trace points.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, Int32Array, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{Config, ExtractConfig, RetraceConfig};
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table, BatchWriter, Col, TableFile, WriteOptions};
use rayon::prelude::*;
use serde_json::json;
use timsrust::MSLevel;
use tracing::{info, warn};

use crate::chromatograms::{self, Layout, Optional, Rows};
use crate::masscal::{read_mass_cal, MassOffset};
use crate::sched::DecoderLease;
use crate::stages::convert::ms1_denoise::Ms1Denoise;
use crate::stages::convert::tims_frames::{
    raw_of_spectra, scan_band, slot_scans, sum_events, tof_window, FrameIndex, Sum, TofFrame,
};
use crate::stages::convert::RawTdf;
use crate::stages::extract::{ms1_neighbours, nearest_index, read_run_windows};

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
/// thread pool allow, so `--threads 1` reads on one thread; 1 + 7 is the eight readers the
/// stage was measured with.
const READER_EXTRAS: usize = 7;

/// Concurrent retrace calls that each get all [`READER_EXTRAS`] from the process-wide
/// budget ([`DecoderLease`]). Each reader holds about one decoded row group of traces
/// (~0.1 GB), so the budget stays process-wide rather than multiplying freely with
/// `experiment.parallel_runs`. With a budget of one call's extras, the first of five
/// concurrent retraces on HYE diaPASEF took all seven, the others read on one thread, and
/// the slowest spent 390 s of its 489 s reading: one call's readers then set the wall time
/// of the whole parallel phase. An automatic `run-experiment` plan grows the budget to
/// every concurrent chain's share while its chains run ([`grow_readers_for_chains`]).
const READER_CALLS: usize = 4;

/// Extra readers of the process-wide pool not currently leased.
static READER_BUDGET: AtomicUsize = AtomicUsize::new(READER_EXTRAS * READER_CALLS);

/// Grow the reader pool so that `chains` concurrent retrace calls can each take all
/// [`READER_EXTRAS`], until the guard drops; `None` when the pool already holds that many.
/// For the per-run chains of an automatic `run-experiment` plan (`sched::BudgetGrowth`).
pub(crate) fn grow_readers_for_chains(chains: usize) -> Option<crate::sched::BudgetGrowth> {
    let add = (READER_EXTRAS * chains).saturating_sub(READER_EXTRAS * READER_CALLS);
    (add > 0).then(|| crate::sched::BudgetGrowth::add(&READER_BUDGET, add))
}

// `retrace.repick`: the 1/K0 profile of each candidate peak is binned at REPICK_BIN over the
// run_windows 1/K0 window and scored in bands of 2 * REPICK_BAND_BINS + 1 bins (+/- 0.015),
// over the MS2 frames within REPICK_RT_HW_S of the peak's apex.
const REPICK_BIN: f64 = 0.002;
const REPICK_BAND_BINS: usize = 7;
const REPICK_RT_HW_S: f64 = 1.5;
// `retrace.repick_refine`: a peak is scored on the isolating frame nearest its apex and
// REPICK_SCORE_CYCLES such frames either side, its apex RT is refined over REPICK_APEX_CYCLES
// either side, and neither search leaves REPICK_CYCLE_REACH_S of the proposed apex.
const REPICK_SCORE_CYCLES: usize = 1;
const REPICK_APEX_CYCLES: usize = 2;
const REPICK_CYCLE_REACH_S: f64 = 10.0;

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
/// asked about with its candidate's shared grid ([`shared_grid`]), which extract never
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
struct RawTrace {
    int: Vec<f32>,
    /// Per-point intensity-weighted 1/K0, `+0.0` wherever the trace is `+0.0`, as extract
    /// writes it, so both layouts decode to the same list.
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
        im: Vec::with_capacity(points.len()),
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
        t.im.push(if hit {
            (sum.imw / sum.inten) as f32
        } else {
            0.0
        });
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
fn shared_grid(rts: &[Vec<f32>]) -> Option<&[f32]> {
    let mut grids = rts.iter().map(|g| &g[..]).filter(|g| !g.is_empty());
    let first = grids.next()?;
    grids.all(|g| g == first).then_some(first)
}

/// One planned grid point: the decoded frames to sum in (none: no frame at that RT; one for
/// a fragment point; the [`ms1_neighbours`] for an MS1 point) and the scan ranges to sum.
type Point<'a> = (Vec<&'a TofFrame>, Vec<(usize, usize)>);

/// One row group of the input chromatograms, in the v1 form.
#[derive(Default)]
struct SpanIn {
    cid: Vec<u32>,
    name: Vec<String>,
    fmz: Vec<f64>,
    obs: Vec<f64>,
    pint: Vec<f32>,
    rt: Vec<Vec<f32>>,
    int: Vec<Vec<f32>>,
    im: Vec<Vec<f32>>,
}

impl SpanIn {
    /// The rows `[first, first + n)`, a whole row group, decoded to their v1 form.
    fn read(ch: &TableFile, first: usize, n: usize) -> Result<SpanIn> {
        let t = ch.span(first, n)?;
        let mut s = SpanIn::default();
        chromatograms::for_each_row(&t, |r| {
            s.cid.push(r.cid);
            s.name.push(r.name.to_string());
            s.fmz.push(r.frag_mz.unwrap_or(f64::NAN));
            s.obs.push(r.frag_obs_mz.unwrap_or(0.0));
            s.pint.push(r.predicted_intensity);
            s.rt.push(r.rt.to_vec());
            s.int.push(r.intensity.to_vec());
            s.im.push(r.im.unwrap_or(&[]).to_vec());
            Ok(())
        })?;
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

    /// Move the rows of the last candidate out, leaving the candidates before it. A
    /// candidate's rows are rebuilt together (an unobserved fragment takes its siblings'
    /// grid, the M-1 sum the MS1 rows' m/z), so the rows a row group ends on wait for the
    /// rest of their candidate in the next one ([`SpanIn::append`]).
    fn split_last_candidate(&mut self) -> SpanIn {
        let at = match self.cid.last() {
            Some(&c) => self.cid.iter().rposition(|&x| x != c).map_or(0, |i| i + 1),
            None => 0,
        };
        SpanIn {
            cid: self.cid.split_off(at),
            name: self.name.split_off(at),
            fmz: self.fmz.split_off(at),
            obs: self.obs.split_off(at),
            pint: self.pint.split_off(at),
            rt: self.rt.split_off(at),
            int: self.int.split_off(at),
            im: self.im.split_off(at),
        }
    }

    /// The rows to rebuild now: those carried from the span before, then `read`, less the
    /// rows of the last candidate, which are carried on unless this is the `last` span. Every
    /// candidate is therefore rebuilt whole, exactly once, and the rows keep their order.
    fn whole_candidates(carry: &mut SpanIn, read: SpanIn, last: bool) -> SpanIn {
        let mut span = std::mem::take(carry);
        span.append(read);
        if !last {
            *carry = span.split_last_candidate();
        }
        span
    }

    /// The rows of `o` after these, in order.
    fn append(&mut self, mut o: SpanIn) {
        self.cid.append(&mut o.cid);
        self.name.append(&mut o.name);
        self.fmz.append(&mut o.fmz);
        self.obs.append(&mut o.obs);
        self.pint.append(&mut o.pint);
        self.rt.append(&mut o.rt);
        self.int.append(&mut o.int);
        self.im.append(&mut o.im);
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
#[derive(Clone, Copy, Debug, PartialEq)]
struct ApexRow {
    cid: u32,
    frag: Option<(f32, i32)>,
    ms1: [Option<f64>; 3],
    im_mad: Option<f64>,
    ms1_im: Option<f64>,
    ms1_m1: Option<f64>,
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
        ApexRow {
            cid: self.cid,
            frag: (self.rebuilt > 0).then_some((self.inten as f32, self.n_matched)),
            ms1: self.ms1,
            im_mad: (self.im_w > 0.0).then(|| self.im_dev / self.im_w),
            ms1_im: self.ms1_im,
            ms1_m1: self.ms1_m1,
        }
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
///
/// With `refine` (`retrace.repick_refine`) the band is chosen by, and the score is,
/// `cos^2 x ln(1 + cos^2 x S)`, `S` the band's summed fragment signal: `cos^2 x S` is the signal the library pattern explains (the
/// squared projection of the square-rooted band sums on the square-rooted predictions), so
/// one bright fragment of another precursor counts for its predicted share only.
fn joint_score(
    fl: &[(&TofFrame, Vec<(usize, usize)>)],
    wins: &[(u32, u32)],
    pred: &[f64],
    scan_im: &[f64],
    a: f64,
    b: f64,
    refine: bool,
) -> (f64, f64) {
    let nb = ((b - a) / REPICK_BIN).ceil().max(1.0) as usize;
    let nf = wins.len();
    let mut prof = vec![0.0f64; nf * nb];
    for (f, &(t_lo, t_hi)) in wins.iter().enumerate() {
        let row = &mut prof[f * nb..(f + 1) * nb];
        for (fr, scans) in fl {
            fr.visit(scans, t_lo, t_hi, scan_im.len(), |sc, _, w| {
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
    // The refined score of band `i`. It also chooses the band under `refine`: chosen by the
    // key below, one bright fragment of another precursor elsewhere in the 1/K0 window took
    // the band, and the centre, from a complete weaker peak.
    let refined = |i: usize, c: f64| {
        let signal: f64 = (0..nf).map(|f| band[f * nb + i]).sum();
        c * c * (c * c * signal).ln_1p()
    };
    let (mut bi, mut bkey, mut bcos) = (0usize, f64::NEG_INFINITY, 0.0);
    for (i, &v) in inten.iter().enumerate() {
        let c = cos(i);
        let key = if refine {
            refined(i, c)
        } else {
            c * (v / mx).sqrt()
        };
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
    if refine {
        let centre = if sw > 0.0 { sx / sw } else { f64::NAN };
        return (bkey.max(0.0), centre);
    }
    (bcos * inten[bi].ln_1p(), sx / sw)
}

/// Of the frames `j` of `ms2_rt` (ascending) for which `pick(j)` is `Some` (the frames that
/// isolate a precursor), the one nearest `t0` and up to `n` either side of it, ascending,
/// none further than [`REPICK_CYCLE_REACH_S`] from `t0`: `t0 +- n` acquisition cycles.
fn cycles_around<T>(
    ms2_rt: &[f64],
    t0: f64,
    n: usize,
    pick: impl Fn(usize) -> Option<T>,
) -> Vec<(usize, T)> {
    let mid = ms2_rt.partition_point(|&t| t < t0);
    let mut all: Vec<(usize, T)> = Vec::new();
    for j in (0..mid).rev() {
        if t0 - ms2_rt[j] > REPICK_CYCLE_REACH_S || all.len() > n {
            break;
        }
        all.extend(pick(j).map(|x| (j, x)));
    }
    all.reverse();
    let n_left = all.len();
    for (j, &t) in ms2_rt.iter().enumerate().skip(mid) {
        if t - t0 > REPICK_CYCLE_REACH_S || all.len() > n_left + n {
            break;
        }
        all.extend(pick(j).map(|x| (j, x)));
    }
    if all.is_empty() {
        return all;
    }
    // The nearest frame is the last on the left or the first on the right (the left on a tie).
    let dist = |k: usize| (ms2_rt[all[k].0] - t0).abs();
    let centre = if n_left == 0 {
        0
    } else if n_left == all.len() || dist(n_left - 1) <= dist(n_left) {
        n_left - 1
    } else {
        n_left
    };
    all.truncate(centre + n + 1);
    all.drain(..centre.saturating_sub(n));
    all
}

/// A frame that isolates a precursor: its retention time, its events, and the scan ranges
/// of the isolating slots inside the candidate's 1/K0 window.
type TimedFrame<'a> = (f64, &'a TofFrame, Vec<(usize, usize)>);

/// The apex retention time of `retrace.repick_refine`: the mean of the frames' retention
/// times weighted by the prediction-weighted signal of the fragments inside
/// `centre +- half` in 1/K0. `None` without signal.
fn refined_apex(
    fl: &[TimedFrame],
    wins: &[(u32, u32)],
    pred: &[f64],
    scan_im: &[f64],
    centre: f64,
    half: f64,
) -> Option<f64> {
    let (mut sw, mut st) = (0.0f64, 0.0f64);
    for (rt, fr, scans) in fl {
        let mut v = 0.0f64;
        for (&(t_lo, t_hi), &pf) in wins.iter().zip(pred) {
            fr.visit(scans, t_lo, t_hi, scan_im.len(), |sc, _, w| {
                if (scan_im[sc] - centre).abs() <= half {
                    v += pf * w;
                }
            });
        }
        sw += v;
        st += v * rt;
    }
    (sw > 0.0).then(|| st / sw)
}

/// Index of the trace point nearest `t` (the first on a tie); `None` for an empty trace or
/// a non-finite `t`.
fn nearest_at(rt: &[f32], t: f64) -> Option<usize> {
    let mut best: Option<(f64, usize)> = None;
    for (k, &r) in rt.iter().enumerate() {
        let d = (r as f64 - t).abs();
        if d < best.map_or(f64::MAX, |b| b.0) {
            best = Some((d, k));
        }
    }
    best.map(|b| b.1)
}

/// The value of the trace point nearest `t` (the first on a tie), 0 for an empty trace.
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
#[derive(Default)]
struct Ms1Seen {
    /// (frame address, its sum), oldest first.
    sums: Vec<(usize, Sum)>,
}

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

/// What the re-pick reads once per call of the stage (`retrace.repick`): extract's top-K
/// peak sidecar `(candidate, rank, apex RT)` and every candidate's predicted fragment rows
/// `(candidate, calibrated m/z, predicted intensity)`, both sorted by candidate.
struct RepickData {
    alt: Vec<(u32, i32, f64)>,
    fr: Vec<(u32, f64, f64)>,
    /// `retrace.repick_refine`.
    refine: bool,
}

/// A re-pick: candidate, apex RT, 1/K0 centre.
type Pick = (u32, f64, f64);
/// One scored peak of the re-pick dump: candidate, order (0 = extract's apex, then the
/// sidecar ranks), apex RT, score.
type ScoredPeak = (u32, u32, f64, f64);

impl RepickData {
    fn load(p: &RetraceParams, ch: &TableFile, mass_off: &MassOffset) -> Result<RepickData> {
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
        // Fragment rows (predicted, not MS1) by candidate: calibrated m/z and prediction.
        // These are plain columns in both layouts.
        let (name_id, names) = ch.str_interned("frag_name")?;
        let is_ms1: Vec<bool> = names.iter().map(|n| n.starts_with("ms1")).collect();
        let (f_cid, f_mz, f_pi) = (
            ch.u32("candidate_id")?,
            ch.f64("frag_mz")?,
            ch.f32("predicted_intensity")?,
        );
        let mut fr: Vec<(u32, f64, f64)> = (0..ch.nrows)
            .filter(|&r| f_pi[r] > 0.0 && !is_ms1[name_id[r] as usize])
            .map(|r| {
                (
                    f_cid[r],
                    f_mz[r] * mass_off.factor_at(f_mz[r]),
                    f_pi[r] as f64,
                )
            })
            .collect();
        fr.sort_by_key(|x| x.0);
        Ok(RepickData {
            alt,
            fr,
            refine: p.cfg.repick_refine,
        })
    }
}

/// Re-choose the apex RT and 1/K0 centre of the rank-0 candidates of the psms_extracted
/// `rows` on the raw events (`retrace.repick`): the picks `(candidate, apex RT, 1/K0 centre)`
/// in the order of `rows`, and with `dump` every scored peak `(candidate, order 0 = extract's
/// apex then the sidecar ranks, apex RT, score)`, which `MUMDIA_REPICK_DUMP` writes. Every
/// frame that isolates a candidate's precursor within [`REPICK_RT_HW_S`] of its peaks must be
/// decoded in `frames`.
#[allow(clippy::too_many_arguments)]
fn repick_rows(
    raw: &RawTdf,
    data: &RepickData,
    frag_tol: f64,
    rows: &[usize],
    ex_cid: &[u32],
    ex_rank: &[i32],
    apex_rt: &[f64],
    pmz: &[f64],
    (im_lo, im_hi): (&[f32], &[f32]),
    ms2_rt: &[f64],
    ms2_fi: &[usize],
    frames: &[Option<TofFrame>],
    scan_im: &[f64],
    dump: bool,
) -> (Vec<Pick>, Vec<ScoredPeak>) {
    let (alt, fr) = (&data.alt, &data.fr);
    let n_cand = pmz.len();
    let range = |v: &[(u32, i32, f64)], c: u32| {
        v.partition_point(|x| x.0 < c)..v.partition_point(|x| x.0 <= c)
    };
    let frange = |c: u32| fr.partition_point(|x| x.0 < c)..fr.partition_point(|x| x.0 <= c);
    let tol = frag_tol * 1e-6;
    // (pick: candidate, apex RT, 1/K0 centre; dumped rows: candidate, order, apex RT, score)
    type Scored = (Option<Pick>, Vec<ScoredPeak>);
    let scored: Vec<Scored> = rows
        .par_iter()
        .map(|&i| {
            let (c, ci) = (ex_cid[i], ex_cid[i] as usize);
            let mut dumped: Vec<ScoredPeak> = Vec::new();
            if ex_rank[i] != 0 || ci >= n_cand {
                return (None, dumped);
            }
            let (a, b) = (im_lo[ci] as f64, im_hi[ci] as f64);
            let fs = &fr[frange(c)];
            if !(a.is_finite() && b > a && pmz[ci].is_finite()) || fs.is_empty() {
                return (None, dumped);
            }
            let wins: Vec<(u32, u32)> = fs
                .iter()
                .map(|&(_, m, _)| tof_window(raw, m * (1.0 - tol), m * (1.0 + tol)))
                .collect();
            let pred: Vec<f64> = fs.iter().map(|x| x.2).collect();
            let band = scan_band(scan_im, a, b);
            let peaks = std::iter::once(apex_rt[ci]).chain(alt[range(alt, c)].iter().map(|x| x.2));
            // First maximum wins, so ties go to extract's apex, then to the lower rank.
            let mut best = (0.0f64, f64::NAN, f64::NAN);
            // Frame `j` and its scans when it isolates the precursor inside the 1/K0 band.
            let isolating = |j: usize| {
                frames[ms2_fi[j]]
                    .as_ref()
                    .map(|f| (f, slot_scans(f.quad(), pmz[ci], band)))
                    .filter(|(_, s)| !s.is_empty())
            };
            for (order, t0) in peaks.enumerate().filter(|(_, t)| t.is_finite()) {
                let fl: Vec<(&TofFrame, Vec<(usize, usize)>)> = if data.refine {
                    cycles_around(ms2_rt, t0, REPICK_SCORE_CYCLES, isolating)
                        .into_iter()
                        .map(|(_, x)| x)
                        .collect()
                } else {
                    let lo = ms2_rt.partition_point(|&t| t < t0 - REPICK_RT_HW_S);
                    let hi = ms2_rt.partition_point(|&t| t < t0 + REPICK_RT_HW_S);
                    (lo..hi).filter_map(isolating).collect()
                };
                let (s, cen) = joint_score(&fl, &wins, &pred, scan_im, a, b, data.refine);
                if dump {
                    dumped.push((c, order as u32, t0, s));
                }
                if s > best.0 {
                    best = (s, t0, cen);
                }
            }
            if data.refine && best.0 > 0.0 {
                let fl: Vec<TimedFrame> =
                    cycles_around(ms2_rt, best.1, REPICK_APEX_CYCLES, isolating)
                        .into_iter()
                        .map(|(j, (f, s))| (ms2_rt[j], f, s))
                        .collect();
                let half = (REPICK_BAND_BINS as f64 + 0.5) * REPICK_BIN;
                if let Some(t) = refined_apex(&fl, &wins, &pred, scan_im, best.2, half) {
                    best.1 = t;
                }
            }
            ((best.0 > 0.0).then_some((c, best.1, best.2)), dumped)
        })
        .collect();
    let mut picks = Vec::new();
    let mut dumped = Vec::new();
    for (pick, rows) in scored {
        picks.extend(pick);
        dumped.extend(rows);
    }
    (picks, dumped)
}

/// The windows whose (inclusive) m/z bounds reach the precursors of candidates `lo..hi`,
/// widened by a hair so a precursor on a window edge never misses its window.
fn windows_reaching(win_bounds: &[(f64, f64)], pmz: &[f64], lo: usize, hi: usize) -> Vec<bool> {
    const EDGE: f64 = 1e-6;
    let mut want = vec![false; win_bounds.len()];
    let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
    for &m in &pmz[lo.min(pmz.len())..hi.min(pmz.len())] {
        if m.is_finite() {
            (a, b) = (a.min(m), b.max(m));
        }
    }
    if a <= b {
        for (w, &(l, u)) in win_bounds.iter().enumerate() {
            want[w] = l <= b + EDGE && u >= a - EDGE;
        }
    }
    want
}

/// The candidates of a span whose rows carry `cid`, given `next_lo`, one past the previous
/// span's last: `lo..hi` need their windows' frames held and `next_lo..hi` are re-picked. A
/// candidate split across the row-group boundary starts the span at `next_lo - 1`; its
/// remaining rows are rebuilt here, so its windows are wanted too.
fn span_candidates(cid: &[u32], next_lo: usize) -> (usize, usize) {
    let hi = cid.last().map_or(next_lo, |&c| c as usize + 1).max(next_lo);
    let lo = cid.first().map_or(next_lo, |&c| (c as usize).min(next_lo));
    (lo, hi)
}

/// The MS2 frames that isolate a window in `want` (inside the RT range), decoded into
/// `frames`, and every other decoded MS2 frame dropped: retrace holds the frames of the
/// windows its current candidates sit in, not the run. Returns the frames decoded.
#[allow(clippy::too_many_arguments)]
fn hold_window_frames(
    frames: &mut [Option<TofFrame>],
    want: &[bool],
    ms2_wins: &[Vec<u16>],
    ms2_fi: &[usize],
    ms2_rt: &[f64],
    (rt_min, rt_max): (f64, f64),
    raw: &RawTdf,
    path: &str,
) -> Result<usize> {
    let mut to_load = Vec::new();
    for (j, ws) in ms2_wins.iter().enumerate() {
        let fi = ms2_fi[j];
        let needed = (rt_min..=rt_max).contains(&ms2_rt[j]) && ws.iter().any(|&w| want[w as usize]);
        match (needed, frames[fi].is_some()) {
            (true, false) => to_load.push(fi),
            (false, true) => frames[fi] = None,
            _ => {}
        }
    }
    let loaded: Vec<(usize, TofFrame)> = to_load
        .par_iter()
        .map(|&fi| -> Result<(usize, TofFrame)> {
            let f = raw
                .frame(fi)
                .map_err(|e| anyhow!("{path}: frame {fi}: {e}"))?;
            Ok((fi, TofFrame::new(f)?))
        })
        .collect::<Result<_>>()?;
    let n = loaded.len();
    for (fi, f) in loaded {
        frames[fi] = Some(f);
    }
    Ok(n)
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
        let mut new_ms1: [Vec<Option<f64>>; 3] = Default::default();
        let mut new_extra: [Vec<Option<f64>>; 3] = Default::default();
        for r in 0..n {
            let c = cid.value(r);
            let old_im = im.is_valid(r).then(|| im.value(r));
            let old_ms1: Vec<Option<f64>> = ms1
                .iter()
                .map(|a| a.is_valid(r).then(|| a.value(r)))
                .collect();
            let (mut t, mut m) = (rt.value(r), old_im);
            let (mut a, mut k) = (ai.value(r), nm.value(r));
            let mut v_ms1 = old_ms1.clone();
            // [apex_im_mad, ms1_apex_im, ms1_isom1], extract's unless patched below.
            let mut v_extra: [Option<f64>; 3] =
                std::array::from_fn(|j| extra[j].and_then(|a| a.is_valid(r).then(|| a.value(r))));
            if rank.value(r) == 0 {
                let picked = pick_of(c);
                if let Some((pt, pm)) = picked {
                    st.repicked += 1;
                    st.moved += (pt != t) as u64;
                    (t, m) = (pt, Some(pm));
                }
                match apex_of(c) {
                    Some(rec) => {
                        if picked.is_some() {
                            if rec.frag.is_some() {
                                v_extra[0] = rec.im_mad;
                            }
                            if rec.ms1[0].is_some() {
                                v_extra[1] = rec.ms1_im;
                            }
                            st.refreshed_im_scalars +=
                                (rec.frag.is_some() || rec.ms1[0].is_some()) as u64;
                        }
                        if let Some(x) = rec.ms1_m1 {
                            st.refreshed_isom1 += 1;
                            if v_extra[2].is_some() || x > 0.0 {
                                v_extra[2] = Some(x);
                            }
                        }
                        if let Some((ra, rk)) = rec.frag {
                            (a, k) = (ra, rk);
                            st.refreshed_fragment_scalars += 1;
                        }
                        let mut any = false;
                        for (slot, (raw, old)) in v_ms1.iter_mut().zip(rec.ms1.iter().zip(&old_ms1))
                        {
                            if let Some(x) = raw {
                                any = true;
                                if old.is_some() || *x > 0.0 {
                                    *slot = Some(*x);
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

/// Rebuild the chromatograms of one run from its raw events, and patch its
/// `psms_extracted` (module docs). Returns both tables with their hashes.
pub fn run_hashed(p: RetraceParams) -> Result<RetraceWritten> {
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
    // The isolation windows of the MS2 frames, for holding them window by window below: the
    // distinct (isolation m/z, width) of every slot as inclusive m/z bounds, and per MS2 frame
    // (in `ms2_fi` order) the windows its slots isolate.
    let mut win_of: std::collections::BTreeMap<(u64, u64), u16> = std::collections::BTreeMap::new();
    let mut win_bounds: Vec<(f64, f64)> = Vec::new();
    let mut ms2_wins: Vec<Vec<u16>> = Vec::with_capacity(ms2_fi.len());
    for &i in &ms2_fi {
        let q = &heads[i].quadrupole_settings;
        let mut ws: Vec<u16> = Vec::with_capacity(q.isolation_mz.len());
        for k in 0..q.isolation_mz.len() {
            let key = (q.isolation_mz[k].to_bits(), q.isolation_width[k].to_bits());
            let w = match win_of.get(&key) {
                Some(&w) => w,
                None => {
                    let half = q.isolation_width[k] / 2.0;
                    win_bounds.push((q.isolation_mz[k] - half, q.isolation_mz[k] + half));
                    let w = u16::try_from(win_bounds.len() - 1)
                        .map_err(|_| anyhow!("{}: more than 65,535 isolation windows", p.raw))?;
                    win_of.insert(key, w);
                    w
                }
            };
            ws.push(w);
        }
        ws.sort_unstable();
        ws.dedup();
        ms2_wins.push(ws);
    }
    drop(win_of);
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

    // Per candidate: precursor m/z, the windows, and the band centre.
    let lib = TableFile::open(p.library_precursors)?;
    let lib_cid = lib.u32("candidate_id")?;
    let n_cand = lib_cid.iter().map(|&c| c as usize + 1).max().unwrap_or(0);
    let pmz = by_candidate(&lib_cid, lib.f64("precursor_mz")?.into_iter(), n_cand);
    drop((lib, lib_cid));
    let mut win = read_run_windows(p.run_windows, n_cand)?;
    // Owned here and lent to each span in turn: the re-pick of a span's candidates moves
    // their apex and centre just before their rows are rebuilt.
    let mut centre_own: Vec<f64> = match &win.im_cal {
        Some(v) => v.iter().map(|x| x.unwrap_or(f64::NAN)).collect(),
        None => vec![f64::NAN; n_cand],
    };
    let ex = TableFile::open(p.psms_extracted)?;
    let (ex_cid, ex_rank, ex_im, ex_rt) = (
        ex.u32("candidate_id")?,
        ex.i32("peak_rank")?,
        ex.opt_f64("apex_im")?,
        ex.f64("apex_rt")?,
    );
    drop(ex);
    let mut apex_own = vec![f64::NAN; n_cand];
    for i in 0..ex_cid.len() {
        if ex_rank[i] != 0 {
            continue;
        }
        if let Some(slot) = apex_own.get_mut(ex_cid[i] as usize) {
            *slot = ex_rt[i];
        }
        if let Some(v) = ex_im[i].filter(|v| v.is_finite()) {
            if let Some(slot) = centre_own.get_mut(ex_cid[i] as usize) {
                *slot = v;
            }
        }
    }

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

    // Decode, once, every frame inside the RT range of the candidates' windows (plus a
    // margin, for the nearest-MS1-frame lookup) and hold them: about the raw size of that
    // part of the run, whatever the number of trace points. A candidate without a finite
    // window needs the whole run.
    let (mut rt_min, mut rt_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &c in &ex_cid {
        match (win.rt_lo.get(c as usize), win.rt_hi.get(c as usize)) {
            (Some(&lo), Some(&hi)) if lo.is_finite() && hi.is_finite() => {
                rt_min = rt_min.min(lo);
                rt_max = rt_max.max(hi);
            }
            _ => {
                (rt_min, rt_max) = (f64::NEG_INFINITY, f64::INFINITY);
                break;
            }
        }
    }
    // Traces padded beyond the windows for quantification (`extract::TracePad`, recorded in
    // the centroid table's report) reach this much further, and their points are rebuilt
    // like any other.
    let trace_pad = chromatograms::recorded_trace_pad(p.chromatograms);
    let (rt_min, rt_max) = (
        rt_min - RT_MARGIN_S - trace_pad,
        rt_max + RT_MARGIN_S + trace_pad,
    );
    // The MS1 frames inside that range are decoded once and held: every MS1 trace reads them.
    // The MS2 frames are held window by window in the span loop below
    // (`hold_window_frames`): a span's candidates are consecutive in precursor m/z, so it
    // needs only the frames of the windows that isolate that stretch, and retrace holds a
    // window's frames instead of the run's (36-39 GB per HYE run when it held them all).
    let mut frames_own: Vec<Option<TofFrame>> = heads
        .par_iter()
        .enumerate()
        .map(|(i, h)| -> Result<Option<TofFrame>> {
            // MS1 frames feed only the MS1 traces.
            if h.ms_level != MSLevel::MS1
                || !p.cfg.ms1
                || !(rt_min..=rt_max).contains(&h.rt_in_seconds)
            {
                return Ok(None);
            }
            let mut f = raw
                .frame(i)
                .map_err(|e| anyhow!("{}: frame {i}: {e}", p.raw))?;
            if let Some(d) = ms1_denoise.as_ref() {
                d.apply_to_frame(&mut f);
            }
            Ok(Some(TofFrame::new(f)?))
        })
        .collect::<Result<_>>()?;
    drop(heads);
    let mut decoded = frames_own.iter().filter(|f| f.is_some()).count();
    info!(
        ms1_frames = decoded,
        rt_min, rt_max, "retrace: MS1 frames decoded"
    );
    let t_decoded = t0.elapsed().as_millis();

    // `retrace.repick`: each candidate's apex RT and 1/K0 centre are chosen again on the raw
    // events, among extract's apex and the top-K sidecar peaks, before its rows are rebuilt.
    // It runs per span, on the span's frames, over a contiguous range of candidates (rank-0
    // psms_extracted rows ordered by candidate), so every candidate is re-picked once.
    let repick_data = match (p.cfg.repick, &win.im_lo, &win.im_hi) {
        (false, _, _) => None,
        (true, Some(_), Some(_)) => Some(RepickData::load(&p, &ch, &mass_off)?),
        (true, _, _) => {
            warn!(
                run_windows = p.run_windows,
                "retrace: retrace.repick needs the 1/K0 windows of run_windows, and this run \
                 has none; extract's apex is kept"
            );
            None
        }
    };
    let (im_lo_own, im_hi_own) = (
        win.im_lo.take().unwrap_or_default(),
        win.im_hi.take().unwrap_or_default(),
    );
    let mut ex_order: Vec<usize> = (0..ex_cid.len()).filter(|&i| ex_rank[i] == 0).collect();
    ex_order.sort_by_key(|&i| ex_cid[i]);
    let dump_path = std::env::var("MUMDIA_REPICK_DUMP").ok();
    let mut picks: Vec<(u32, f64, f64)> = Vec::new();
    let mut dumped: Vec<(u32, u32, f64, f64)> = Vec::new();
    let mut t_repick = 0u128;
    let mut t_windows = 0u128;
    let want_windows = |lo: usize, hi: usize| windows_reaching(&win_bounds, &pmz, lo, hi);
    // The windows' RT bounds stay only for padded traces, which are counted inside them.
    let pad_win: Option<(Vec<f64>, Vec<f64>)> =
        (trace_pad > 0.0).then(|| (win.rt_lo.clone(), win.rt_hi.clone()));
    drop((ex_im, ex_rt, win));

    let hw = p.cfg.im_half_width;
    let half1 = p.extract.ms1_scan_halfwidth;
    // Retrace reads only a diaPASEF .d, so an unset tolerance is the 1/K0 one.
    let prec_tol = p.extract.prec_tol_ppm_for(true) * 1e-6;
    let ftol = frag_tol * 1e-6;
    let (ms1_rt, ms1_fi, ms2_rt, ms2_fi) = (&ms1_rt, &ms1_fi, &ms2_rt, &ms2_fi);
    let (scan_im, raw, mass_off) = (&scan_im, &raw, &mass_off);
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
    let want_readers = n_spans
        .min(1 + READER_EXTRAS)
        .min(rayon::current_num_threads())
        .max(1);
    let lease = DecoderLease::take_from(&READER_BUDGET, want_readers - 1);
    let n_readers = 1 + lease.granted();

    let (mut n_frag, mut n_ms1, mut unmatched, mut events) = (0u64, 0u64, 0u64, 0u64);
    let (mut n_recovered, mut n_obs_mz) = (0u64, 0u64);
    let mut residuals: Vec<f64> = Vec::new();
    let mut t_sum = 0u128;
    let (mut pending, mut apex_done): (Option<Apex>, Vec<ApexRow>) = (None, Vec::new());
    let writer_path = p.out.to_string();
    // Three stages joined by bounded channels so read, sum and write overlap: the readers,
    // the parallel sum on this thread's pool, and a writer thread whose `TableWriter`
    // encodes whole row groups on the codec pool. Rows keep the input order. The writer
    // publishes only on the explicit end marker (`None`); when the channel closes without
    // it, after an error anywhere, the writer is dropped and its temporary file with it, so
    // no partial table is left.
    let (written, t_read, t_write) = std::thread::scope(|sc| -> Result<(Written, u128, u128)> {
        let ch = &ch;
        let spans = &spans;
        let (mut rx_ins, mut readers) = (Vec::new(), Vec::new());
        for j in 0..n_readers {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<SpanIn>>(1);
            rx_ins.push(rx);
            readers.push(sc.spawn(move || {
                let mut t_read = 0u128;
                for &(a, n) in spans.iter().skip(j).step_by(n_readers) {
                    let tp = Instant::now();
                    let span = SpanIn::read(ch, a, n);
                    t_read += tp.elapsed().as_millis();
                    if tx.send(span).is_err() {
                        break;
                    }
                }
                t_read
            }));
        }
        // The v2 encoder is sequential and gets its own thread between this one and the
        // writer: on this thread every worker waited for it at the end of each span.
        let (tx_out, rx_raw) = std::sync::mpsc::sync_channel::<Option<Rows>>(2);
        let (tx_enc, rx_out) = std::sync::mpsc::sync_channel::<Option<Vec<Col>>>(2);
        let encoder = sc.spawn(move || -> Result<()> {
            let mut enc = chromatograms::Encoder::new(rg_rows);
            while let Ok(rows) = rx_raw.recv() {
                let cols = match rows {
                    Some(r) => Some(encode_rows(&mut enc, r, layout)?.into_cols(layout, opt)),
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
        let mut sent_all = true;
        let mut next_lo = 0usize;
        // The rows of the previous span's last candidate, which wait for the rest of it.
        let mut carry = SpanIn::default();
        for i in 0..n_spans {
            let read = rx_ins[i % n_readers]
                .recv()
                .map_err(|_| anyhow!("retrace: a reader stopped early"))??;
            let span = SpanIn::whole_candidates(&mut carry, read, i + 1 == n_spans);
            if span.cid.is_empty() {
                continue;
            }
            // Every candidate up to this span's last: the frames of their windows held, then
            // their re-pick, so `apex_rt` and `centre` are final for every row of the span.
            let (lo, hi) = span_candidates(&span.cid, next_lo);
            let tw = Instant::now();
            decoded += hold_window_frames(
                &mut frames_own,
                &want_windows(lo, hi),
                &ms2_wins,
                ms2_fi,
                ms2_rt,
                (rt_min, rt_max),
                raw,
                p.raw,
            )?;
            t_windows += tw.elapsed().as_millis();
            if let Some(data) = &repick_data {
                let tr = Instant::now();
                let a = ex_order.partition_point(|&r| (ex_cid[r] as usize) < next_lo);
                let b = ex_order.partition_point(|&r| (ex_cid[r] as usize) < hi);
                let (pk, rows) = repick_rows(
                    raw,
                    data,
                    frag_tol,
                    &ex_order[a..b],
                    &ex_cid,
                    &ex_rank,
                    &apex_own,
                    pmz,
                    (&im_lo_own, &im_hi_own),
                    ms2_rt,
                    ms2_fi,
                    &frames_own,
                    scan_im,
                    dump_path.is_some(),
                );
                for &(c, t, im) in &pk {
                    apex_own[c as usize] = t;
                    centre_own[c as usize] = im;
                }
                picks.extend(pk);
                dumped.extend(rows);
                t_repick += tr.elapsed().as_millis();
            }
            next_lo = hi;
            let (frames, centre, apex_rt) = (&frames_own, &centre_own, &apex_own);
            let tp = Instant::now();
            let n = span.cid.len();
            // Rows of one candidate are contiguous and share one grid, so the frames and the
            // quad-slot scan ranges of every grid point are planned once per candidate (per
            // distinct grid) and reused by each of its rows.
            let mut groups: Vec<(usize, usize)> = Vec::new();
            for r in 0..n {
                match groups.last_mut() {
                    Some(g) if span.cid[g.0] == span.cid[r] => g.1 = r + 1,
                    _ => groups.push((r, r + 1)),
                }
            }
            let plan = |pts: &[f32], frag: bool, c: usize| -> Vec<Point> {
                let band = scan_band(scan_im, centre[c] - hw, centre[c] + hw);
                pts.iter()
                    .map(|&tf| {
                        let t = tf as f64;
                        if frag {
                            let j = nearest_index(ms2_rt, t);
                            let f = ((ms2_rt[j] - t).abs() <= RT_MATCH_S)
                                .then(|| frames[ms2_fi[j]].as_ref())
                                .flatten();
                            match f {
                                Some(f) => (vec![f], slot_scans(f.quad(), pmz[c], band)),
                                None => (Vec::new(), Vec::new()),
                            }
                        } else {
                            (ms1_frames(t, half1, ms1_rt, ms1_fi, frames), vec![band])
                        }
                    })
                    .collect()
            };
            let span_ref = &span;
            let done: Vec<(Vec<RowOut>, Apex)> = groups
                .par_iter()
                .map(|&(g0, g1)| {
                    let s = span_ref;
                    let mut cache: [Option<(&[f32], Vec<Point>)>; 2] = [None, None];
                    let c0 = s.cid[g0] as usize;
                    let t_apex = apex_rt.get(c0).copied().unwrap_or(f64::NAN);
                    let mut apex = Apex::new(s.cid[g0]);
                    // The grid a fragment row without a trace of its own is rebuilt on.
                    let grid = shared_grid(&s.rt[g0..g1]);
                    let out: Vec<RowOut> = (g0..g1)
                        .map(|r| {
                            let own = &s.rt[r][..];
                            let c = s.cid[r] as usize;
                            // A fragment extract never observed (no centroid, so no axis)
                            // is summed on its candidate's grid.
                            let lent = own.is_empty() && !s.name[r].starts_with("ms1_");
                            let pts = match grid {
                                Some(g) if lent => g,
                                _ => own,
                            };
                            let kind = if c < pmz.len() {
                                row_kind(
                                    !pts.is_empty(),
                                    pmz[c],
                                    centre[c],
                                    s.fmz[r],
                                    &s.name[r],
                                    s.pint[r],
                                    p.cfg.ms1,
                                )
                            } else {
                                Kind::Copy
                            };
                            if kind == Kind::Copy {
                                // In a skeleton table a fragment row with a grid and an
                                // all-zero trace is one extract left for this stage to
                                // rebuild (an observed fragment always has a non-zero
                                // point). Copying it would publish zeros as the trace.
                                if skeleton.is_some()
                                    && !own.is_empty()
                                    && !s.name[r].starts_with("ms1_")
                                    && s.int[r].iter().all(|&x| x == 0.0)
                                {
                                    lost_skeleton_rows.fetch_add(1, Ordering::Relaxed);
                                }
                                return RowOut::copied(s.int[r].clone(), s.im[r].clone());
                            }
                            let frag = kind == Kind::Frag;
                            let slot = &mut cache[frag as usize];
                            if slot.as_ref().is_none_or(|(g, _)| *g != pts) {
                                *slot = Some((pts, plan(pts, frag, c)));
                            }
                            let points = &slot.as_ref().expect("planned above").1;
                            // A fragment's m/z is calibrated as extract matched it; an MS1
                            // row's m/z already carries extract's MS1 offset, which is
                            // therefore never applied again here.
                            let tof = if frag {
                                let m = s.fmz[r] * mass_off.factor_at(s.fmz[r]);
                                tof_window(raw, m * (1.0 - ftol), m * (1.0 + ftol))
                            } else {
                                let m = s.fmz[r];
                                tof_window(raw, m * (1.0 - prec_tol), m * (1.0 + prec_tol))
                            };
                            // A fragment's raw m/z is averaged around the apex, the MS1 mass
                            // residual over the whole trace.
                            let t = sum_row(
                                points,
                                tof,
                                scan_im,
                                !frag,
                                nearest_at(pts, t_apex),
                                frag.then_some(APEX_MZ_HALF_POINTS),
                            );
                            // A lent grid stays only with raw signal inside the RT window: a
                            // fragment seen in the trace pad alone keeps the empty trace of a
                            // never-observed one, as extract decides it.
                            if lent {
                                let inside = match pad_win {
                                    Some((lo, hi)) if c < lo.len() => {
                                        &t.int[chromatograms::window_span(pts, lo[c], hi[c])]
                                    }
                                    _ => &t.int[..],
                                };
                                if !inside.iter().any(|&x| x > 0.0) {
                                    return RowOut::copied(s.int[r].clone(), s.im[r].clone());
                                }
                            }
                            let raw_mz = (t.w > 0.0).then(|| raw.mz_of(t.tofw / t.w));
                            RowOut {
                                kind,
                                rt: lent.then(|| pts.to_vec()),
                                int: t.int,
                                // The MS1 lists carry no per-point 1/K0 (+0.0 throughout).
                                im: if frag { t.im } else { s.im[r].clone() },
                                events: t.events,
                                misses: if frag { t.misses } else { 0 },
                                ms1_residual_ppm: raw_mz
                                    .filter(|_| !frag && s.name[r] == "ms1_mono")
                                    .map(|m| (m - s.fmz[r]) / s.fmz[r] * 1e6),
                                at_apex: t.at_apex,
                                obs_mz: raw_mz.filter(|m| frag && m.is_finite()),
                            }
                        })
                        .collect();
                    // The scalars read the final rows of the candidate at its (re-picked)
                    // apex: the fragment ones when a fragment row was rebuilt, an MS1 one
                    // when its row was rebuilt.
                    if t_apex.is_finite() {
                        let centre_c = centre.get(c0).copied().unwrap_or(f64::NAN);
                        let (mut mono, mut iso1) = (None, None);
                        for (r, o) in (g0..g1).zip(&out) {
                            let rt_r = o.rt.as_deref().unwrap_or(&s.rt[r]);
                            let v = nearest_point(rt_r, &o.int, t_apex);
                            match s.name[r].as_str() {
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
                                    // A fragment counts as matched by its points inside the
                                    // RT window, as extract counted it, also on padded traces.
                                    let int: &[f32] = match pad_win {
                                        Some((lo, hi))
                                            if o.int.len() == rt_r.len() && c0 < lo.len() =>
                                        {
                                            let sp =
                                                chromatograms::window_span(rt_r, lo[c0], hi[c0]);
                                            &o.int[sp]
                                        }
                                        _ => &o.int,
                                    };
                                    apex.n_matched += int.iter().any(|&x| x > 0.0) as i32;
                                }
                            }
                        }
                        // M-1 has no trace: it is summed once, at the grid point nearest the
                        // apex, in the frames and the 1/K0 band the `ms1_mono` point there
                        // read, so `ms1_isom1 / ms1_mono` compares two sums of one band.
                        if let (Some(rm), Some(ri)) = (mono, iso1) {
                            if let Some(k) = nearest_at(&s.rt[rm], t_apex) {
                                let m = isom1_mz(s.fmz[rm], s.fmz[ri]);
                                let fs =
                                    ms1_frames(s.rt[rm][k] as f64, half1, ms1_rt, ms1_fi, frames);
                                let band = scan_band(scan_im, centre_c - hw, centre_c + hw);
                                let tof =
                                    tof_window(raw, m * (1.0 - prec_tol), m * (1.0 + prec_tol));
                                apex.ms1_m1 = Some(point_sum(&fs, &[band], tof, scan_im).inten);
                            }
                        }
                    }
                    (out, apex)
                })
                .collect();
            let SpanIn {
                cid,
                name,
                fmz,
                mut obs,
                pint,
                mut rt,
                ..
            } = span;
            let mut rows = Rows::default();
            // The span row each output row replaces, in order.
            let mut row = 0usize;
            for (out, a) in done {
                for o in out {
                    match o.kind {
                        Kind::Frag => n_frag += 1,
                        Kind::Ms1 => n_ms1 += 1,
                        Kind::Copy => {}
                    }
                    events += o.events;
                    unmatched += o.misses;
                    if let Some(x) = o.ms1_residual_ppm {
                        residuals.push(x);
                    }
                    if let Some(grid) = o.rt {
                        rt[row] = grid;
                        n_recovered += 1;
                    }
                    if let Some(m) = o.obs_mz {
                        obs[row] = m;
                        n_obs_mz += 1;
                    }
                    rows.intensity.push(o.int);
                    rows.im.push(o.im);
                    row += 1;
                }
                if apex_rt.get(a.cid as usize).is_some_and(|t| t.is_finite()) {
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
            rows.rt = rt;
            rows.cid = cid;
            rows.name = name;
            rows.frag_mz = fmz;
            rows.frag_obs_mz = obs;
            rows.predicted_intensity = pint;
            t_sum += tp.elapsed().as_millis();
            if tx_out.send(Some(rows)).is_err() {
                sent_all = false;
                break;
            }
        }
        // Candidates after the last span carry no rows; they are re-picked for the
        // psms_extracted patch, on the frames of their windows.
        if let (Some(data), true) = (&repick_data, sent_all && next_lo < pmz.len()) {
            let tw = Instant::now();
            decoded += hold_window_frames(
                &mut frames_own,
                &want_windows(next_lo, pmz.len()),
                &ms2_wins,
                ms2_fi,
                ms2_rt,
                (rt_min, rt_max),
                raw,
                p.raw,
            )?;
            t_windows += tw.elapsed().as_millis();
            let tr = Instant::now();
            let a = ex_order.partition_point(|&r| (ex_cid[r] as usize) < next_lo);
            let (pk, rows) = repick_rows(
                raw,
                data,
                frag_tol,
                &ex_order[a..],
                &ex_cid,
                &ex_rank,
                &apex_own,
                pmz,
                (&im_lo_own, &im_hi_own),
                ms2_rt,
                ms2_fi,
                &frames_own,
                scan_im,
                dump_path.is_some(),
            );
            picks.extend(pk);
            dumped.extend(rows);
            t_repick += tr.elapsed().as_millis();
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
            sent_all = tx_out.send(Some(Rows::default())).is_ok() && tx_out.send(None).is_ok();
        }
        drop(tx_out);
        drop(rx_ins);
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
    drop(frames_own);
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
    drop((
        repick_data,
        ex_cid,
        ex_rank,
        ex_order,
        im_lo_own,
        im_hi_own,
        dumped,
    ));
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
    // Frame decodes: the MS1 frames once, and each MS2 frame once per run of spans that
    // needs one of its windows (a frame's slots isolate windows apart in m/z).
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
        assert_eq!(a.finish().im_mad, Some(0.005));
        // Without a rebuilt fragment row the fragment scalars are not refreshed.
        let mut none = rec();
        none.rebuilt = 0;
        assert_eq!(none.finish().frag, None);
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
        let fl = vec![(&fr, vec![(0usize, 60usize)])];
        let wins = [(100, 100), (200, 200)];
        let (s, c) = joint_score(&fl, &wins, &[4.0, 1.0], &im, 1.18, 1.30, false);
        assert!(s > 0.0);
        assert!((c - 1.278).abs() < 0.004, "centre {c}");
        // No signal: no score, no centre.
        let (s0, c0) = joint_score(&fl, &[(900, 900)], &[1.0], &im, 1.18, 1.30, false);
        assert_eq!(s0, 0.0);
        assert!(c0.is_nan());
        // `repick_refine`: the same band, scored cos^2 x ln(1 + cos^2 x signal). The band
        // matches the library exactly (cos 1), so the score is ln(1 + 3 x 500).
        let (sr, cr) = joint_score(&fl, &wins, &[4.0, 1.0], &im, 1.18, 1.30, true);
        assert_eq!(cr.to_bits(), c.to_bits());
        assert!((sr - 1501f64.ln()).abs() < 1e-9, "{sr}");
    }

    /// One frame with fragments at TOF 100 and 200 of intensities `a` and `b` in scan 10.
    fn two_fragment_frame(a: u32, b: u32) -> TofFrame {
        let mut f = timsrust::Frame::default();
        let mut off = vec![0usize];
        for s in 0..20u32 {
            if s == 10 {
                for (t, i) in [(100u32, a), (200, b)] {
                    if i > 0 {
                        f.tof_indices.push(t);
                        f.intensities.push(i);
                    }
                }
            }
            off.push(f.tof_indices.len());
        }
        f.scan_offsets = off;
        f.quadrupole_settings = Arc::new(QuadrupoleSettings::default());
        TofFrame::new(f).unwrap()
    }

    /// TIMS-09 (4): a complete weak peak against one bright fragment of another precursor.
    /// `cos x ln(1 + I)` prefers the bright fragment; the refined score the complete peak.
    #[test]
    fn the_refined_score_prefers_the_complete_peak_to_a_bright_fragment() {
        let im: Vec<f64> = (0..20).map(|s| 1.30 - 0.002 * s as f64).collect();
        let wins = [(100, 100), (200, 200)];
        // Predicted 1:4. The clean peak carries 10:40 (cos 1); the chimeric one 1e6 on the
        // minor fragment alone (cos 0.45). 0.45 x ln(1e6) = 6.2 beats ln(171) = 5.1;
        // 0.2 x ln(2e5) = 2.4 does not beat ln(51) = 3.9.
        let pred = [1.0, 4.0];
        let (clean, chimeric) = (two_fragment_frame(10, 40), two_fragment_frame(1_000_000, 0));
        let score = |fr: &TofFrame, refine: bool| {
            joint_score(
                &[(fr, vec![(0usize, 20usize)])],
                &wins,
                &pred,
                &im,
                1.25,
                1.30,
                refine,
            )
            .0
        };
        assert!(score(&chimeric, false) > score(&clean, false));
        assert!(score(&chimeric, true) < score(&clean, true));
    }

    /// A complete six-fragment peak (10 each) and one bright fragment of another precursor
    /// (1000) in another 1/K0 band of the same frame. The unrefined key, `cos x
    /// sqrt(I / I_max)`, gives the band to the bright fragment (0.41 against 0.24); the
    /// refined score chooses the band as well and keeps the peptide's.
    #[test]
    fn the_refined_score_chooses_the_band_of_the_complete_peak() {
        let im: Vec<f64> = (0..60).map(|s| 1.30 - 0.002 * s as f64).collect();
        let tofs: Vec<u32> = (1..=6).map(|k| k * 100).collect();
        let mut f = timsrust::Frame::default();
        let mut off = vec![0usize];
        for s in 0..60u32 {
            match s {
                // 1/K0 1.28: the peptide.
                10 => {
                    for &t in &tofs {
                        f.tof_indices.push(t);
                        f.intensities.push(10);
                    }
                }
                // 1/K0 1.22: the interferent, on the first fragment's m/z.
                40 => {
                    f.tof_indices.push(tofs[0]);
                    f.intensities.push(1000);
                }
                _ => {}
            }
            off.push(f.tof_indices.len());
        }
        f.scan_offsets = off;
        f.quadrupole_settings = Arc::new(QuadrupoleSettings::default());
        let fr = TofFrame::new(f).unwrap();
        let fl = vec![(&fr, vec![(0usize, 60usize)])];
        let wins: Vec<(u32, u32)> = tofs.iter().map(|&t| (t, t)).collect();
        let pred = [1.0; 6];
        let (_, plain) = joint_score(&fl, &wins, &pred, &im, 1.18, 1.30, false);
        assert!((plain - 1.22).abs() < 0.004, "unrefined centre {plain}");
        let (s, c) = joint_score(&fl, &wins, &pred, &im, 1.18, 1.30, true);
        assert!((c - 1.28).abs() < 0.004, "refined centre {c}");
        assert!((s - 61f64.ln()).abs() < 1e-9, "{s}");
    }

    /// The cycle window takes the isolating frame nearest the apex and `n` either side,
    /// whatever their spacing, and stays within reach of the apex.
    #[test]
    fn cycles_around_counts_isolating_frames() {
        // Frames every 0.1 s; every fourth one isolates the precursor (a 0.4 s cycle).
        let rt: Vec<f64> = (0..200).map(|j| j as f64 * 0.1).collect();
        let pick = |j: usize| j.is_multiple_of(4).then_some(());
        let at = |t0: f64, n: usize| -> Vec<usize> {
            cycles_around(&rt, t0, n, pick)
                .into_iter()
                .map(|x| x.0)
                .collect()
        };
        assert_eq!(at(10.0, 1), vec![96, 100, 104]);
        assert_eq!(at(10.15, 1), vec![96, 100, 104]);
        assert_eq!(at(10.25, 2), vec![96, 100, 104, 108, 112]);
        assert_eq!(at(0.0, 1), vec![0, 4]);
        assert_eq!(at(19.9, 1), vec![192, 196]);
        // A 4 s cycle: 1.5 s either side held at most one frame; a cycle window holds three.
        let slow = |j: usize| j.is_multiple_of(40).then_some(());
        let got: Vec<usize> = cycles_around(&rt, 8.0, 1, slow)
            .into_iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(got, vec![40, 80, 120]);
        // Nothing isolates within reach: nothing.
        assert!(cycles_around(&rt, 10.0, 1, |_| None::<()>).is_empty());
        assert!(cycles_around(&rt, 500.0, 1, pick).is_empty());
    }

    /// The refined apex is the signal-weighted mean retention time of the band, which moves
    /// off a proposal on the peak's left edge.
    #[test]
    fn the_refined_apex_moves_to_the_signal() {
        let im: Vec<f64> = (0..20).map(|s| 1.30 - 0.002 * s as f64).collect();
        let wins = [(100, 100), (200, 200)];
        let pred = [1.0, 4.0];
        let frames: Vec<TofFrame> = [10u32, 40, 100, 40, 10]
            .iter()
            .map(|&k| two_fragment_frame(k, 4 * k))
            .collect();
        let fl: Vec<TimedFrame> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| (50.0 + i as f64, f, vec![(0usize, 20usize)]))
            .collect();
        // Scan 10 is at 1/K0 1.28. The whole peak: its centre, 52 s.
        let t = refined_apex(&fl, &wins, &pred, &im, 1.28, 0.015).unwrap();
        assert!((t - 52.0).abs() < 1e-9, "{t}");
        // Proposed on the left edge with the first three frames in view: pulled right.
        let t = refined_apex(&fl[..3], &wins, &pred, &im, 1.28, 0.015).unwrap();
        assert!(t > 51.5 && t < 52.0, "{t}");
        // Another 1/K0 band holds no signal.
        assert!(refined_apex(&fl, &wins, &pred, &im, 1.20, 0.015).is_none());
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
            ApexRow {
                cid: 3,
                frag: Some((11.0, 7)),
                // A refreshed zero stays null where extract had none, and becomes 0.0 where
                // it had a value.
                ms1: [Some(0.0), Some(4.0), Some(0.0)],
                im_mad: Some(0.004),
                ms1_im: Some(0.93),
                ms1_m1: Some(2.0),
            },
            ApexRow {
                cid: 5,
                frag: None,
                ms1: [None, None, None],
                im_mad: None,
                ms1_im: None,
                ms1_m1: None,
            },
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
        let row = |cid, frag: bool, mono: bool, im_mad, ms1_im, ms1_m1| ApexRow {
            cid,
            frag: frag.then_some((1.0, 3)),
            ms1: [mono.then_some(7.0), None, None],
            im_mad,
            ms1_im,
            ms1_m1,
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
        assert!((a.finish().im_mad.unwrap() - want).abs() < 1e-12);
        assert_eq!(Apex::new(2).finish().im_mad, None);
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
        for (i, &c) in cids.iter().enumerate() {
            let k = first + i;
            s.cid.push(c);
            s.name.push(format!("y{k}"));
            s.fmz.push(k as f64);
            s.obs.push(k as f64);
            s.pint.push(1.0);
            s.rt.push(vec![k as f32]);
            s.int.push(vec![0.0]);
            s.im.push(vec![0.0]);
        }
        s
    }

    /// Wherever the row groups cut the table, every candidate is rebuilt whole and once, and
    /// the rows keep their order: what a row gets (its siblings' grid, the M-1 sum) cannot
    /// depend on `MUMDIA_CHROM_ROW_GROUP_ROWS`.
    #[test]
    fn a_candidate_is_rebuilt_whole_wherever_the_row_groups_cut_it() {
        let all = [1u32, 1, 2, 2, 2, 3, 5, 5];
        // Every way of cutting the rows into row groups of `rg` rows, down to one row each.
        for rg in 1..=all.len() {
            let parts: Vec<&[u32]> = all.chunks(rg).collect();
            let mut carry = SpanIn::default();
            let (mut seen, mut names, mut first) = (Vec::new(), Vec::new(), 0);
            for (i, part) in parts.iter().enumerate() {
                let read = span_of(part, first);
                first += part.len();
                let span = SpanIn::whole_candidates(&mut carry, read, i + 1 == parts.len());
                // Every column moves with its row.
                for v in [
                    span.name.len(),
                    span.rt.len(),
                    span.int.len(),
                    span.im.len(),
                ] {
                    assert_eq!(v, span.cid.len());
                }
                assert_eq!(span.fmz.len() + span.obs.len(), 2 * span.pint.len());
                names.extend(span.name);
                seen.push(span.cid);
            }
            assert!(carry.cid.is_empty(), "rg {rg}: nothing is left behind");
            assert_eq!(seen.concat(), all, "rg {rg}");
            let want: Vec<String> = (0..all.len()).map(|k| format!("y{k}")).collect();
            assert_eq!(names, want, "rg {rg}");
            for &c in &[1u32, 2, 3, 5] {
                let chunks = seen.iter().filter(|s| s.contains(&c)).count();
                assert_eq!(chunks, 1, "rg {rg}: candidate {c} in {chunks} chunks");
            }
        }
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
}
