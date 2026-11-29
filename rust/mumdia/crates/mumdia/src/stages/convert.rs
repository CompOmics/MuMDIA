//! Stage 0 `mumdia convert`: read an mzML run, or a timsTOF diaPASEF `.d` natively
//! (`tdf`), into the normalized spectra artifact set (docs/04_convert.md). mzML input is
//! 3D and writes the v1 artifacts, without ion-mobility columns. A diaPASEF `.d` writes the
//! v2 artifacts, which add the per-peak 1/K0 and the window 1/K0 bounds (docs/35_diapasef.md).
//! Profile mzML spectra are centroided (simple local-maxima) so downstream matching sees
//! discrete peaks.

pub(crate) mod ms1_denoise;
mod tdf;
pub(crate) mod tims_frames;
pub(crate) use tdf::RawTdf;
pub use tdf::{auto_min_points, load as tdf_load, MinPointsAuto, TdfLoad, TdfParams};

use std::io::SeekFrom;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use mumdia_core::schema::artifact;
use mumdia_core::types::{IsolationWindow, WindowKey};
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table_hashed, Col, TableWriter};
use mzdata::io::mzml::MzMLReaderType;
use mzdata::io::{DetailLevel, MZReaderType};
use mzdata::prelude::*;
use mzdata::spectrum::SignalContinuity;
use serde_json::json;
use tracing::{debug, info, warn};

/// Centroid a profile spectrum by local maxima with 3-point parabolic m/z
/// refinement. Peaks below `noise_floor` (relative to the max) are dropped.
fn centroid(mz: &[f64], inten: &[f32]) -> (Vec<f64>, Vec<f32>) {
    // `.min()`, not `mz.len()`. The two arrays are decoded independently from the file
    // and either decode is allowed to fail (`unwrap_or_default` in `peaks_of`), while
    // mzdata never checks `defaultArrayLength` on read. So a profile spectrum with at
    // least 3 m/z values and a shorter or undecodable intensity array indexed
    // `inten[i + 1]` out of bounds and panicked on the first iteration. Checked Rust, so
    // the outcome was always a panic rather than an out-of-bounds read; still a crash on
    // a plain `mumdia convert` of a damaged file. `spectra.rs:68` already had this guard.
    let n = mz.len().min(inten.len());
    if n < 3 {
        return (mz.to_vec(), inten.to_vec());
    }
    let max_i = inten.iter().cloned().fold(0.0f32, f32::max);
    let floor = max_i * 1e-4;
    let mut out_mz = Vec::new();
    let mut out_in = Vec::new();
    for i in 1..n - 1 {
        let y0 = inten[i - 1];
        let y1 = inten[i];
        let y2 = inten[i + 1];
        if y1 <= floor || !(y1 >= y0 && y1 > y2) {
            continue;
        }
        // Parabolic peak apex refinement on m/z.
        let denom = (y0 - 2.0 * y1 + y2) as f64;
        let delta = if denom.abs() > 1e-12 {
            0.5 * (y0 - y2) as f64 / denom
        } else {
            0.0
        };
        let spacing = (mz[i + 1] - mz[i - 1]) * 0.5;
        let cm = mz[i] + delta * spacing;
        out_mz.push(cm);
        out_in.push(y1);
    }
    if out_mz.is_empty() {
        (mz.to_vec(), inten.to_vec())
    } else {
        (out_mz, out_in)
    }
}

/// Extract (m/z, intensity) as centroided, m/z-sorted, non-zero peaks, capped
/// to `top_n` most intense (0 = no cap).
fn peaks_of<S: SpectrumLike>(spec: &S, top_n: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let (mut mz, mut inten): (Vec<f64>, Vec<f32>) = match spec.raw_arrays() {
        Some(arrays) => {
            let m = arrays.mzs().map(|c| c.to_vec()).unwrap_or_default();
            let it = arrays.intensities().map(|c| c.to_vec()).unwrap_or_default();
            // Truncate both to the shorter length rather than carrying a mismatch
            // downstream. `zip` below would silently drop the tail anyway; doing it here
            // means `centroid` and every later reader see a consistent pair.
            let k = m.len().min(it.len());
            (m[..k].to_vec(), it[..k].to_vec())
        }
        None => (Vec::new(), Vec::new()),
    };
    // A reader that centroids on read (a Thermo `.raw` under `convert.thermo_native`) hands
    // over a centroid list and no signal arrays. An mzML spectrum always carries its arrays,
    // so this changes nothing there.
    if mz.is_empty() {
        if let mzdata::spectrum::RefPeakDataLevel::Centroid(peaks) = spec.peaks() {
            mz = peaks.iter().map(|p| p.mz()).collect();
            inten = peaks.iter().map(|p| p.intensity()).collect();
        }
    }
    if spec.signal_continuity() == SignalContinuity::Profile {
        let (cm, ci) = centroid(&mz, &inten);
        mz = cm;
        inten = ci;
    }
    // Drop zero/negative intensity, and NON-FINITE m/z or intensity.
    //
    // The intensity filter `*i > 0.0` is already false for NaN, so a NaN intensity was
    // dropped by accident. A NaN m/z with a positive intensity was not, and reached the
    // sorts below, where `partial_cmp(...).unwrap()` panics: a single malformed value in
    // an mzML aborted `mumdia convert` with an unwrap message naming neither the spectrum
    // nor the value. An infinite m/z was worse than a panic -- it survived, and one
    // non-finite fragment m/z collapses the whole fragment index range (see
    // `FragIndex::build`).
    //
    // Dropping rather than erroring, because a peak list is a measurement and one bad
    // peak in one spectrum is not a reason to refuse a whole run; the caller reports the
    // count so the loss is visible rather than silent.
    let n_before = mz.len();
    let pairs: Vec<(f64, f32)> = mz
        .into_iter()
        .zip(inten)
        .filter(|(m, i)| *i > 0.0 && m.is_finite() && i.is_finite())
        .collect();
    let dropped_nonfinite = n_before.saturating_sub(pairs.len());
    let pairs = cap_by_mz(pairs, top_n);
    let out_mz: Vec<f32> = pairs.iter().map(|(m, _)| *m as f32).collect();
    let out_in: Vec<f32> = pairs.iter().map(|(_, i)| *i).collect();
    (out_mz, out_in, dropped_nonfinite)
}

/// The mzML peak cap: the `top_n` most intense of finite `(m/z, intensity)` pairs (0 = all),
/// sorted by m/z.
fn cap_by_mz(mut pairs: Vec<(f64, f32)>, top_n: usize) -> Vec<(f64, f32)> {
    if top_n > 0 && pairs.len() > top_n {
        // The kept peaks stay in the selection's order (intensity descending, the lower
        // index on ties) until the stable m/z sort below, so peaks of equal m/z keep the
        // order the cap left them in.
        let inten: Vec<f32> = pairs.iter().map(|p| p.1).collect();
        pairs = top_n_by_intensity(&inten, top_n)
            .into_iter()
            .map(|k| pairs[k])
            .collect();
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs
}

/// The indices of the `top` most intense peaks, most intense first, the lower index first
/// among equal intensities. The one selection step of both peak caps
/// (`--top-peaks-ms1/ms2`): the mzML path re-sorts the kept peaks by m/z, the native
/// timsTOF path returns them to index order.
///
/// `total_cmp` rather than `partial_cmp(..).unwrap()`: the mzML path filters non-finite
/// values first, so the two agree there, and `total_cmp` is a genuine total order, so it
/// cannot panic and cannot trip the "comparison function does not correctly implement a
/// total order" check that `sort_by` has had since Rust 1.81. The sort is stable, which is
/// what puts the lower index first on ties.
fn top_n_by_intensity(inten: &[f32], top: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..inten.len()).collect();
    idx.sort_by(|&a, &b| inten[b].total_cmp(&inten[a]));
    idx.truncate(top);
    idx
}

/// The provenance key of the convert artifacts (`ConvertParams::config_hash`): the
/// canonical configuration plus the conversion caps, which change the spectra but are not
/// part of the configuration, so two conversions with different caps record different
/// provenance (docs/18_findings_and_decisions.md). `convert`, `run` and `run-experiment`
/// all key through this one function.
pub fn provenance_hash(
    canonical_json: &str,
    max_spectra: usize,
    top_ms2: usize,
    top_ms1: usize,
) -> String {
    mumdia_io::hash::blake3_str(&format!(
        "{canonical_json}\u{1f}max_spectra={max_spectra}\u{1f}top_peaks_ms2={top_ms2}\u{1f}top_peaks_ms1={top_ms1}"
    ))
}

pub struct ConvertParams<'a> {
    /// The spectra input: an mzML, a diaPASEF `.d` that `raw::detect` classifies as
    /// `Vendor::BrukerTdf`, or, under `convert.thermo_native` in an engine built with the
    /// `thermo` feature, a Thermo `.raw`; the two vendor inputs are read natively. Every
    /// other vendor file is converted to mzML by `raw::ensure_mzml` before this stage.
    pub mzml: &'a str,
    pub out_dir: &'a str,
    /// mzML: the first N spectra. Native diaPASEF: the first N frames.
    pub max_spectra: usize,
    pub top_peaks_ms2: usize,
    pub top_peaks_ms1: usize,
    pub config_hash: &'a str,
    /// Native diaPASEF reading (`convert.tdf_*`); unused for mzML input.
    pub tdf: TdfParams,
    /// `convert.isolation_half_width`: the m/z half-width read for an MS2 spectrum that
    /// names an isolation window target and no offsets (`isolation_bounds`). `None`
    /// refuses a file with more than one such target.
    pub isolation_half_width: Option<f64>,
}

/// Result paths for chaining.
pub struct ConvertOutputs {
    pub ms1: String,
    pub ms2: String,
    pub isolation_windows: String,
    pub ms2_to_ms1: String,
    /// The content hash each artifact's `<artifact>.report.json` records, so an
    /// orchestrator can record the four artifacts without reading and hashing them again.
    pub hashes: ConvertHashes,
    /// The (name, version) each artifact was written with, so an orchestrator records the
    /// version actually written (v2 spectra for a source with ion mobility).
    pub schemas: ConvertSchemas,
}

impl ConvertOutputs {
    /// The outputs an earlier [`run`] wrote into `out_dir`, with the content hashes and
    /// schema versions their reports recorded. For a later pass over the same spectra (the
    /// second pass of match-between-runs), which must not convert the run again.
    pub fn existing(out_dir: &str) -> Result<ConvertOutputs> {
        let path = |name: &str| format!("{out_dir}/{name}");
        let report = |p: &str| -> Result<ArtifactReport> {
            mumdia_io::json::read_json(&format!("{p}.report.json"))
                .with_context(|| format!("reading the conversion report of {p}"))
        };
        let (ms1, ms2) = (path("spectra_ms1.parquet"), path("spectra_ms2.parquet"));
        let (iw, map) = (
            path("isolation_windows.parquet"),
            path("ms2_to_ms1.parquet"),
        );
        let (r1, r2, riw, rmap) = (report(&ms1)?, report(&ms2)?, report(&iw)?, report(&map)?);
        Ok(ConvertOutputs {
            schemas: ConvertSchemas {
                ms1: (artifact::SPECTRA_MS1.0, r1.schema_version),
                ms2: (artifact::SPECTRA_MS2.0, r2.schema_version),
                isolation_windows: (artifact::ISOLATION_WINDOWS.0, riw.schema_version),
                ms2_to_ms1: (artifact::MS2_TO_MS1.0, rmap.schema_version),
            },
            hashes: ConvertHashes {
                ms1: r1.content_hash,
                ms2: r2.content_hash,
                isolation_windows: riw.content_hash,
                ms2_to_ms1: rmap.content_hash,
            },
            ms1,
            ms2,
            isolation_windows: iw,
            ms2_to_ms1: map,
        })
    }
}

/// The report content hash of each convert artifact, field for field with the paths of
/// [`ConvertOutputs`].
pub struct ConvertHashes {
    pub ms1: String,
    pub ms2: String,
    pub isolation_windows: String,
    pub ms2_to_ms1: String,
}

/// The (name, version) of each convert artifact, field for field with the paths of
/// [`ConvertOutputs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvertSchemas {
    pub ms1: (&'static str, u32),
    pub ms2: (&'static str, u32),
    pub isolation_windows: (&'static str, u32),
    pub ms2_to_ms1: (&'static str, u32),
}

impl ConvertSchemas {
    /// The schemas a conversion writes: the v2 spectra and isolation windows when the
    /// source carries ion mobility, the v1 artifacts otherwise.
    pub fn for_source(has_im: bool) -> ConvertSchemas {
        Self::for_conversion(has_im, false, false)
    }

    /// [`ConvertSchemas::for_source`], with spectra_ms2 v3 when the conversion recorded the
    /// Q1 sweep of a scanning quadrupole (`q1`), and v4 when the native diaPASEF reader kept
    /// the single-ion centroids apart (`si`).
    pub fn for_conversion(has_im: bool, q1: bool, si: bool) -> ConvertSchemas {
        ConvertSchemas {
            ms1: artifact::spectra_ms1(has_im),
            ms2: artifact::spectra_ms2_si(has_im, q1, si),
            isolation_windows: artifact::isolation_windows(has_im),
            ms2_to_ms1: artifact::MS2_TO_MS1,
        }
    }
}

/// Spectra per flushed chunk and per parquet row group. The peak columns are
/// `LargeListF32`: a 32-bit arrow list offset saturates above 2^31-1 values, and the
/// readers accept either width.
///
/// MS2 scans at ~2,000 peaks are ~8 MB per list column per chunk before compression, so
/// the conversion's resident set is a few tens of MB regardless of run length.
const SPECTRA_CHUNK: usize = 2048;

/// Column accumulators for one chunk of MS1 scans. `cols()` drains them into exactly the
/// column set `spectra_ms1.parquet` has always had (v1), plus the per-peak `im` list for a
/// source with ion mobility (v2).
#[derive(Default)]
struct Ms1Chunk {
    idx: Vec<u32>,
    rt: Vec<f64>,
    mz: Vec<Vec<f32>>,
    inten: Vec<Vec<f32>>,
    im: Vec<Vec<f32>>,
}

impl Ms1Chunk {
    /// `has_im` is fixed per run, so every row group has the same columns.
    fn cols(&mut self, has_im: bool) -> Vec<Col> {
        let mut c = vec![
            Col::U32("scan_index".into(), std::mem::take(&mut self.idx)),
            Col::F64("rt_seconds".into(), std::mem::take(&mut self.rt)),
            Col::LargeListF32("mz".into(), std::mem::take(&mut self.mz)),
            Col::LargeListF32("intensity".into(), std::mem::take(&mut self.inten)),
        ];
        if has_im {
            c.push(Col::LargeListF32("im".into(), std::mem::take(&mut self.im)));
        }
        c
    }
}

/// Column accumulators for one chunk of MS2 scans (the `spectra_ms2.parquet` columns).
/// The 1/K0 columns are filled only for a source with ion mobility (v2).
#[derive(Default)]
struct Ms2Chunk {
    idx: Vec<u32>,
    id: Vec<String>,
    rt: Vec<f64>,
    win_id: Vec<u32>,
    wt: Vec<f64>,
    wl: Vec<f64>,
    wu: Vec<f64>,
    pmz: Vec<Option<f64>>,
    pz: Vec<Option<i32>>,
    im_lo: Vec<Option<f32>>,
    im_hi: Vec<Option<f32>>,
    mz: Vec<Vec<f32>>,
    inten: Vec<Vec<f32>>,
    im: Vec<Vec<f32>>,
    /// The Q1 sweep of v3 ([`Q1Sweep`]), filled only while it is recorded.
    q1_cycle: Vec<u32>,
    q1_step: Vec<u32>,
    /// `single_ion_mz`, `single_ion_intensity`, `single_ion_im` of v4, filled only under
    /// `convert.tdf_single_ion = flagged`.
    single: [Vec<Vec<f32>>; 3],
}

impl Ms2Chunk {
    /// The v1 columns, and for a source with ion mobility (`has_im`, fixed per run) the
    /// window 1/K0 bounds and the per-peak `im` list of v2, or under a recorded Q1 sweep
    /// (`q1`, fixed per run) `q1_cycle` and `q1_step`, appended last (v3), or with the
    /// single-ion centroids kept apart (`si`, fixed per run) their three lists, appended
    /// last (v4).
    fn cols(&mut self, has_im: bool, q1: bool, si: bool) -> Vec<Col> {
        let mut c = vec![
            Col::U32("scan_index".into(), std::mem::take(&mut self.idx)),
            Col::Str("id".into(), std::mem::take(&mut self.id)),
            Col::F64("rt_seconds".into(), std::mem::take(&mut self.rt)),
            Col::U32("window_id".into(), std::mem::take(&mut self.win_id)),
            Col::F64("window_target".into(), std::mem::take(&mut self.wt)),
            Col::F64("window_lower".into(), std::mem::take(&mut self.wl)),
            Col::F64("window_upper".into(), std::mem::take(&mut self.wu)),
            Col::OptF64("precursor_mz".into(), std::mem::take(&mut self.pmz)),
            Col::OptI32("precursor_charge".into(), std::mem::take(&mut self.pz)),
        ];
        if has_im {
            c.push(Col::OptF32(
                "window_im_lower".into(),
                std::mem::take(&mut self.im_lo),
            ));
            c.push(Col::OptF32(
                "window_im_upper".into(),
                std::mem::take(&mut self.im_hi),
            ));
        }
        c.push(Col::LargeListF32("mz".into(), std::mem::take(&mut self.mz)));
        c.push(Col::LargeListF32(
            "intensity".into(),
            std::mem::take(&mut self.inten),
        ));
        if has_im {
            c.push(Col::LargeListF32("im".into(), std::mem::take(&mut self.im)));
        }
        if q1 {
            c.push(Col::U32(
                "q1_cycle".into(),
                std::mem::take(&mut self.q1_cycle),
            ));
            c.push(Col::U32(
                "q1_step".into(),
                std::mem::take(&mut self.q1_step),
            ));
        }
        if si {
            for (name, v) in crate::spectra::SINGLE_ION_COLS.iter().zip(&mut self.single) {
                c.push(Col::LargeListF32((*name).into(), std::mem::take(v)));
            }
        }
        c
    }
}

/// The Q1 sweep of a scanning-quadrupole acquisition as convert reads it (spectra_ms2 v3):
/// recorded when `convert.isolation_half_width` widened the first MS2 spectrum, which then
/// named a target and no offsets (SCIEX ZT Scan DIA). The decision is taken on that first
/// spectrum, so every row group has the same columns, and a file that carries its offsets
/// is written exactly as without the key.
///
/// The quadrupole sweeps the precursor range upward once per cycle, so a cycle starts at
/// the first MS2 spectrum and at every MS2 spectrum whose target is not above the target
/// of the MS2 spectrum before it; the step is the spectrum's position in its cycle, in
/// acquisition order (0 for the first). On a regular sweep the step is the rank of the
/// window target, the same in every cycle. MS1 spectra are not counted.
#[derive(Debug, Default)]
struct Q1Sweep {
    /// Decided on the first MS2 spectrum: `Some(true)` records the sweep.
    on: Option<bool>,
    cycle: u32,
    step: u32,
    prev_target: Option<f64>,
    /// The longest cycle seen, in steps.
    max_steps: u32,
}

impl Q1Sweep {
    /// Decide on the first MS2 spectrum, `widened` by the half-width or not.
    fn decide(&mut self, widened: bool) -> bool {
        *self.on.get_or_insert(widened)
    }

    fn on(&self) -> bool {
        self.on == Some(true)
    }

    /// The cycle and step of the next MS2 spectrum, of window target `target`.
    fn next(&mut self, target: f64) -> (u32, u32) {
        match self.prev_target {
            None => {}
            Some(p) if target > p => self.step += 1,
            Some(_) => {
                self.cycle += 1;
                self.step = 0;
            }
        }
        self.prev_target = Some(target);
        self.max_steps = self.max_steps.max(self.step + 1);
        (self.cycle, self.step)
    }

    /// Cycles seen (0 before the first spectrum).
    fn cycles(&self) -> u32 {
        if self.prev_target.is_some() {
            self.cycle + 1
        } else {
            0
        }
    }
}

/// The `count` attribute of `<spectrumList>`, from the head of an mzML
/// ([`crate::instrument::mzml_head`]).
///
/// `None` when the file is compressed, the attribute is absent, or the head cannot be
/// read: the caller then skips the completeness check rather than guessing.
fn declared_spectrum_count(head: &str) -> Option<usize> {
    let at = head.find("<spectrumList")?;
    let rest = &head[at..];
    // The start tag only: a later element's `count` is not the spectrum count.
    let rest = &rest[..rest.find('>')?];
    let c = rest.find("count=")? + "count=".len();
    let rest = rest[c..].trim_start();
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let digits: String = rest[1..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Everything ONE spectrum contributes, computed from that spectrum alone.
///
/// Splitting the per-spectrum work out of the fold is what makes the mzML parse
/// parallelisable: nothing here reads any other spectrum, and every piece of
/// order-dependent state -- the scan index, the preceding MS1, the isolation-window
/// id map, the two drop counters and the first offending scan id -- stays in
/// [`Fold`], which runs on one thread in index order. The variants also encode the
/// ORDER of the checks the sequential loop performed, which is load-bearing: a
/// non-finite retention time is decided before any peak is decoded, so such a scan
/// contributes nothing to `nonfinite_peaks`, and a spectrum of any other MS level
/// decodes no peaks at all.
enum Decoded {
    /// Scan start time is not finite. Dropped, with its id kept for the warning.
    BadRt {
        id: String,
        rt_s: f64,
    },
    Ms1 {
        rt_s: f64,
        mz: Vec<f32>,
        inten: Vec<f32>,
        /// Per-peak 1/K0; `None` for a 3D source.
        im: Option<Vec<f32>>,
        nonfinite_peaks: usize,
    },
    Ms2(Box<Ms2Row>),
    /// MS3 and above, or an absent level: counted as read, nothing written.
    Other,
}

/// The MS2 payload, boxed so `Decoded` is not dominated by its largest variant.
struct Ms2Row {
    rt_s: f64,
    id: String,
    mz: Vec<f32>,
    inten: Vec<f32>,
    nonfinite_peaks: usize,
    wt: f64,
    wl: f64,
    wu: f64,
    pmz: Option<f64>,
    pz: Option<i32>,
    /// Per-peak 1/K0 and the window's 1/K0 bounds; `None` for a 3D source.
    im: Option<Vec<f32>>,
    /// `[mz, intensity, im]` of the centroids below `convert.tdf_min_points`, under
    /// `convert.tdf_single_ion = flagged` only.
    single: Option<[Vec<f32>; 3]>,
    im_lo: Option<f32>,
    im_hi: Option<f32>,
    /// The isolation window target of a spectrum that named one and no offsets, read
    /// without `convert.isolation_half_width` ([`Isolation::TargetOnly`]); [`Fold`] decides
    /// whether the file is refused. `None` for every other spectrum.
    target_only: Option<f64>,
    /// The window is a target widened by `convert.isolation_half_width`
    /// ([`Isolation::Widened`]): what decides whether [`Q1Sweep`] is recorded.
    widened: bool,
}

/// How an MS2 spectrum's isolation window is read (`isolation_bounds`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Isolation {
    /// `(target, lower, upper)` m/z: explicit offsets.
    Window(f64, f64, f64),
    /// `(target, lower, upper)` m/z: a target without offsets widened by
    /// `convert.isolation_half_width`.
    Widened(f64, f64, f64),
    /// No isolation: no precursor, no window, or "no isolation" (MS:1003159). The whole
    /// m/z range, as for an all-ion acquisition: [`ALL_ION_WINDOW`].
    AllIon,
    /// A target m/z and no offsets, read without `convert.isolation_half_width`. Written as
    /// [`ALL_ION_WINDOW`], as every such spectrum was until 2026-11-10, and counted, so a
    /// file whose targets differ is refused once its layout has been seen.
    TargetOnly(f64),
}

/// `(target, lower, upper)` of a spectrum without isolation: the whole m/z range.
/// `search_seed::FULL_RANGE_WINDOW` reads the same bounds.
const ALL_ION_WINDOW: (f64, f64, f64) = (0.0, 0.0, 1.0e6);

/// The isolation window of an MS2 spectrum, from mzdata's reading of its `isolationWindow`.
///
/// mzdata resolves the offsets against the target in f32 (`lower = target - lower offset`)
/// and leaves both bounds 0 when the spectrum names a target and no offset, which is how
/// the SCIEX MS Data Converter writes the Q1 bins of a ZT Scan DIA run. Such a target is
/// widened by `half_width` here in the same f32 arithmetic, so a file that carries offsets
/// of `h` and the same file without them, read with `half_width = h`, have identical
/// windows. Spectra that carry offsets keep them whatever `half_width` is.
fn isolation_bounds(
    iw: Option<&mzdata::spectrum::IsolationWindow>,
    half_width: Option<f64>,
) -> Isolation {
    let Some(w) = iw else {
        return Isolation::AllIon;
    };
    if !(w.lower_bound == 0.0 && w.upper_bound == 0.0) {
        return Isolation::Window(w.target as f64, w.lower_bound as f64, w.upper_bound as f64);
    }
    if w.target == 0.0 || matches!(w.flags, mzdata::spectrum::IsolationWindowState::NoIsolation) {
        return Isolation::AllIon;
    }
    match half_width {
        Some(h) => {
            let h = h as f32;
            Isolation::Widened(
                w.target as f64,
                (w.target - h) as f64,
                (w.target + h) as f64,
            )
        }
        None => Isolation::TargetOnly(w.target as f64),
    }
}

fn decode_one<S: SpectrumLike>(
    spec: &S,
    top_ms1: usize,
    top_ms2: usize,
    half_width: Option<f64>,
) -> Decoded {
    let rt_s = spec.start_time() * 60.0; // mzdata returns minutes
    if !rt_s.is_finite() {
        return Decoded::BadRt {
            id: spec.id().to_string(),
            rt_s,
        };
    }
    match spec.ms_level() {
        1 => {
            let (mz, inten, nonfinite_peaks) = peaks_of(spec, top_ms1);
            Decoded::Ms1 {
                rt_s,
                mz,
                inten,
                im: None,
                nonfinite_peaks,
            }
        }
        2 => {
            let (mz, inten, nonfinite_peaks) = peaks_of(spec, top_ms2);
            let prec = spec.precursor();
            let isolation = isolation_bounds(prec.map(|pr| &pr.isolation_window), half_width);
            let (wt, wl, wu) = match isolation {
                Isolation::Window(t, l, u) | Isolation::Widened(t, l, u) => (t, l, u),
                // AIF / all-ion: no quad isolation -> full-range window.
                Isolation::AllIon | Isolation::TargetOnly(_) => ALL_ION_WINDOW,
            };
            let target_only = match isolation {
                Isolation::TargetOnly(t) => Some(t),
                _ => None,
            };
            let widened = matches!(isolation, Isolation::Widened(..));
            let (pmz, pz) = match prec.and_then(|pr| pr.ions.first()) {
                Some(ion) => (Some(ion.mz), ion.charge),
                None => (None, None),
            };
            Decoded::Ms2(Box::new(Ms2Row {
                rt_s,
                id: spec.id().to_string(),
                mz,
                inten,
                nonfinite_peaks,
                wt,
                wl,
                wu,
                pmz,
                pz,
                im: None,
                single: None,
                im_lo: None,
                im_hi: None,
                target_only,
                widened,
            }))
        }
        _ => Decoded::Other,
    }
}

/// Target-only spectra [`Fold`] keeps, in file order, to describe the file's layout.
/// 10,000 spectra are 15 cycles of a 663-bin ZT Scan DIA method.
const TARGET_ONLY_SAMPLE: usize = 10_000;

/// The MS2 spectra that named an isolation window target and no offsets
/// ([`Isolation::TargetOnly`]), as [`Fold`] saw them.
#[derive(Default)]
struct TargetOnly {
    n: usize,
    first_id: Option<String>,
    /// The first [`TARGET_ONLY_SAMPLE`] targets, in file order.
    sample: Vec<f64>,
    /// A target other than the first was seen: the file is refused.
    differ: bool,
}

impl TargetOnly {
    fn record(&mut self, id: &str, target: f64) {
        self.n += 1;
        if self.first_id.is_none() {
            self.first_id = Some(id.to_string());
        }
        if let Some(&first) = self.sample.first() {
            self.differ |= target != first;
        }
        if self.sample.len() < TARGET_ONLY_SAMPLE {
            self.sample.push(target);
        }
    }

    /// Seen enough to describe the layout: a second target and a full sample.
    fn decided(&self) -> bool {
        self.differ && self.sample.len() >= TARGET_ONLY_SAMPLE
    }
}

/// What the targets of [`TargetOnly`] say about the acquisition.
#[derive(Debug, Clone, PartialEq)]
struct TargetLayout {
    distinct: usize,
    lo: f64,
    hi: f64,
    /// Median gap between consecutive distinct targets, m/z.
    median_step: f64,
    /// Spectra per distinct target in the sample: about the cycles it covers.
    repeats: f64,
}

/// The layout of a sample of targets (distinct at 1e-4 m/z).
fn target_layout(sample: &[f64]) -> TargetLayout {
    let mut d: Vec<f64> = sample.iter().map(|t| (t * 1e4).round() / 1e4).collect();
    d.sort_by(f64::total_cmp);
    d.dedup();
    let mut steps: Vec<f64> = d.windows(2).map(|w| w[1] - w[0]).collect();
    steps.sort_by(f64::total_cmp);
    TargetLayout {
        distinct: d.len(),
        lo: d.first().copied().unwrap_or(0.0),
        hi: d.last().copied().unwrap_or(0.0),
        median_step: steps.get(steps.len() / 2).copied().unwrap_or(0.0),
        repeats: sample.len() as f64 / d.len().max(1) as f64,
    }
}

impl TargetLayout {
    /// A scanning quadrupole (SCIEX ZT Scan DIA, Scanning SWATH): many distinct targets,
    /// repeating cycle after cycle, in steps far finer than any isolation window. A ZT Scan
    /// DIA method writes 663 targets 0.761 m/z apart; the narrowest fixed-window DIA
    /// methods step 2 m/z with a few hundred windows.
    fn is_scanning_quadrupole(&self) -> bool {
        self.distinct >= 50
            && self.median_step > 0.0
            && self.median_step < 1.5
            && self.repeats >= 2.0
    }
}

/// The refusal of a file whose MS2 spectra name differing isolation targets and no offsets.
fn target_only_refusal(mzml: &str, t: &TargetOnly) -> anyhow::Error {
    let l = target_layout(&t.sample);
    let what = if l.is_scanning_quadrupole() {
        format!(
            "The targets are those of a scanning-quadrupole acquisition (SCIEX ZT Scan DIA, or \
             Scanning SWATH): {} distinct targets from {:.3} to {:.3} m/z in steps of {:.4} m/z, \
             repeating every cycle, far finer than any isolation window, so each spectrum is \
             one position of a quadrupole sweeping the precursor range and the window it \
             transmitted is the method's Q1 width, which the file does not state.",
            l.distinct, l.lo, l.hi, l.median_step
        )
    } else {
        format!(
            "The file has {} distinct targets from {:.3} to {:.3} m/z (median step {:.4} m/z): \
             a converter that did not write the window offsets is the likely cause; converting \
             the vendor file again with one that does is the better fix.",
            l.distinct, l.lo, l.hi, l.median_step
        )
    };
    anyhow::anyhow!(
        "convert: {mzml}: MS2 spectra name an isolation window target m/z but no lower or upper \
         offset ({} such spectra in the part of the file read; the first is {:?}, target \
         {:.4} m/z), so the m/z range each one isolated is unknown. Such a spectrum used to be read as an all-ion \
         scan over the whole m/z range, which put every spectrum of the run into one isolation \
         window: extract then holds every candidate's evidence for the whole run at once and \
         grows until the machine runs out of memory. {what} Set convert.isolation_half_width \
         to half the quadrupole isolation window in m/z (1.9 for the 3.8 m/z Q1 window of a \
         ZT Scan DIA method) to read each spectrum as [target - half-width, target + \
         half-width]; docs/04_convert.md, \"SCIEX ZT Scan DIA\".",
        t.n,
        t.first_id.as_deref().unwrap_or("?"),
        t.sample.first().copied().unwrap_or(0.0),
    )
}

/// The half-width [`IsolationCensus`] suggests for a scanning quadrupole, in steps of its
/// sweep: a window five steps wide. The file names the quadrupole's position and not its
/// window, so the window has to come from the method; the measured SCIEX ZT Scan DIA method
/// isolates 3.8 m/z in steps of 0.761 m/z (five steps), and on its runs the half-widths
/// 1.5, 1.9 and 2.3 m/z identified the same within one seed's noise (docs/37_ztscan.md).
pub const SCANNING_HALF_WIDTH_STEPS: f64 = 2.5;

/// What the isolation windows of a file's MS2 spectra say, read as `convert` reads them
/// (`mumdia peak-census`, and through it the desktop's check of the selected files): how many
/// spectra state their window's offsets, how many isolate nothing, and how many name a target
/// and no offsets; for the last, whether `convert` refuses the file without
/// `convert.isolation_half_width`, the layout of the targets, whether it is a scanning
/// quadrupole (the rule the refusal names: at least 50 distinct targets repeating cycle after
/// cycle in steps under 1.5 m/z) and the half-width to suggest ([`SCANNING_HALF_WIDTH_STEPS`]
/// steps).
#[derive(Default)]
pub struct IsolationCensus {
    ms2: usize,
    with_offsets: usize,
    no_isolation: usize,
    target_only: TargetOnly,
    /// `(target, retention time in s)` of the target-only spectra of the sample, for the
    /// cycle time.
    timed: Vec<(f64, f64)>,
}

impl IsolationCensus {
    /// Count one MS2 spectrum (any other level is ignored).
    pub fn record<S: SpectrumLike>(&mut self, spec: &S) {
        if spec.ms_level() != 2 {
            return;
        }
        self.ms2 += 1;
        let iso = isolation_bounds(spec.precursor().map(|pr| &pr.isolation_window), None);
        match iso {
            Isolation::Window(..) | Isolation::Widened(..) => self.with_offsets += 1,
            Isolation::AllIon => self.no_isolation += 1,
            Isolation::TargetOnly(t) => {
                self.target_only.record(spec.id(), t);
                if self.timed.len() < TARGET_ONLY_SAMPLE {
                    self.timed.push((t, spec.start_time() * 60.0));
                }
            }
        }
    }

    /// The median time between two spectra of one target: the cycle of a sweep that
    /// repeats. `None` with fewer than two spectra of any target.
    fn cycle_s(&self) -> Option<f64> {
        let mut by: Vec<(i64, f64)> = self
            .timed
            .iter()
            .map(|&(t, rt)| ((t * 1e4).round() as i64, rt))
            .collect();
        by.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut d: Vec<f64> = by
            .windows(2)
            .filter(|w| w[0].0 == w[1].0 && w[1].1 > w[0].1)
            .map(|w| w[1].1 - w[0].1)
            .collect();
        if d.is_empty() {
            return None;
        }
        d.sort_by(f64::total_cmp);
        Some(d[d.len() / 2])
    }

    /// What the census decides, typed: the fields of its JSON a search acts on
    /// (`mumdia::ztscan`).
    pub fn decision(&self) -> IsolationDecision {
        let t = &self.target_only;
        let refused = t.differ;
        let layout = (t.n > 0).then(|| target_layout(&t.sample));
        let scanning = layout
            .as_ref()
            .is_some_and(TargetLayout::is_scanning_quadrupole);
        // Rounded to 0.05 m/z: the suggestion is a method's half-width, not a fit.
        let suggested_half_width = layout
            .as_ref()
            .filter(|_| scanning && refused)
            .map(|l| (SCANNING_HALF_WIDTH_STEPS * l.median_step * 20.0).round() / 20.0);
        IsolationDecision {
            ms2_spectra: self.ms2,
            target_only: t.n,
            convert_refuses: refused,
            scanning_quadrupole: scanning,
            suggested_half_width,
            positions: layout.as_ref().map_or(0, |l| l.distinct),
            lowest_target: layout.as_ref().map(|l| l.lo),
            highest_target: layout.as_ref().map(|l| l.hi),
            median_step: layout.as_ref().map(|l| l.median_step),
        }
    }

    /// The error `convert` refuses this file with, for a census that refuses it
    /// ([`IsolationDecision::convert_refuses`]).
    pub fn refusal(&self, path: &str) -> anyhow::Error {
        target_only_refusal(path, &self.target_only)
    }

    /// The census as JSON (the `isolation` block of `mumdia peak-census`).
    pub fn to_json(&self) -> serde_json::Value {
        let t = &self.target_only;
        let d = self.decision();
        let layout = if t.n > 0 {
            let l = target_layout(&t.sample);
            json!({
                "distinct_targets": l.distinct,
                "lowest_target": l.lo,
                "highest_target": l.hi,
                "median_step": l.median_step,
                "spectra_per_target": l.repeats,
                "cycle_s": self.cycle_s(),
            })
        } else {
            serde_json::Value::Null
        };
        json!({
            "ms2_spectra": self.ms2,
            "with_offsets": self.with_offsets,
            "no_isolation": self.no_isolation,
            "target_only": t.n,
            "convert_refuses": d.convert_refuses,
            "layout": layout,
            "scanning_quadrupole": d.scanning_quadrupole,
            "suggested_half_width": d.suggested_half_width,
            "suggested_half_width_steps": d.suggested_half_width.map(|_| SCANNING_HALF_WIDTH_STEPS),
        })
    }
}

/// What an [`IsolationCensus`] decides about a file ([`IsolationCensus::decision`]).
#[derive(Clone, Debug, PartialEq)]
pub struct IsolationDecision {
    /// MS2 spectra counted.
    pub ms2_spectra: usize,
    /// Of them, those that name an isolation target and no offsets.
    pub target_only: usize,
    /// `convert` refuses the file without `convert.isolation_half_width`: its target-only
    /// spectra name more than one target.
    pub convert_refuses: bool,
    /// The target-only spectra are a scanning quadrupole's: at least 50 distinct targets
    /// repeating cycle after cycle in steps under 1.5 m/z.
    pub scanning_quadrupole: bool,
    /// The half-width to read a refused scanning quadrupole with
    /// ([`SCANNING_HALF_WIDTH_STEPS`] steps, rounded to 0.05 m/z).
    pub suggested_half_width: Option<f64>,
    /// Distinct targets of the target-only spectra (0 without any).
    pub positions: usize,
    /// The lowest and highest target, and the median step between targets, m/z.
    pub lowest_target: Option<f64>,
    pub highest_target: Option<f64>,
    pub median_step: Option<f64>,
}

/// The [`IsolationCensus`] of the head of an mzML, read as cheaply as it can be: spectrum
/// metadata only (no peak array is decoded), streamed from the start of the file without its
/// offset index, at most `max_spectra` spectra (MS1 included, as `--max-spectra` counts them),
/// and no further than `plain_ms2` MS2 spectra when none of those names a target without
/// offsets, which settles a file that states its windows. A file that cannot be opened or
/// parsed gives an empty census: `convert` reports it when it reads the file.
pub fn census_of_head(path: &str, max_spectra: usize, plain_ms2: usize) -> IsolationCensus {
    let mut census = IsolationCensus::default();
    let Ok(file) = std::fs::File::open(path) else {
        return census;
    };
    let mut reader = MzMLReaderType::<std::fs::File>::with_buffer_capacity_and_detail_level(
        file,
        READER_BUFFER_BYTES,
        DetailLevel::MetadataOnly,
    );
    let mut read = 0usize;
    while read < max_spectra {
        let Some(spec) = reader.read_next() else {
            break;
        };
        read += 1;
        census.record(&spec);
        if census.ms2 >= plain_ms2 && census.target_only.n == 0 {
            break;
        }
    }
    census
}

/// The order-dependent half of the conversion: the accumulators, the parquet
/// writers, and the four folds whose values depend on what came before.
struct Fold {
    ms1_w: TableWriter,
    ms2_w: TableWriter,
    ms1: Ms1Chunk,
    ms2: Ms2Chunk,
    /// Whether the source carries ion mobility; fixes the column set of every chunk.
    has_im: bool,
    /// Distinct isolation windows; the id of a window is its index, by first appearance in
    /// scan order.
    uniq: Vec<IsolationWindow>,
    /// Window identity ([`IsolationWindow::key`]): the m/z bounds, and for diaPASEF the
    /// 1/K0 bounds, because slots can share an m/z range. A lookup only: ids come from
    /// `uniq`, so no ordering depends on the hash.
    seen: std::collections::HashMap<WindowKey, u32>,
    /// MS2 -> preceding MS1 scan map (two ints per MS2 scan; kept whole).
    map_ms2: Vec<u32>,
    map_ms1: Vec<i32>,
    last_ms1_index: Option<u32>,
    nonfinite_peaks: usize,
    nonfinite_rt: usize,
    first_bad_rt: Option<String>,
    /// Spectra that named an isolation target and no offsets ([`Isolation::TargetOnly`]).
    target_only: TargetOnly,
    /// The input, for the refusal of a target-only file.
    source: String,
    /// The Q1 sweep of spectra_ms2 v3, recorded when the first MS2 spectrum was widened by
    /// `convert.isolation_half_width`.
    q1: Q1Sweep,
    /// The single-ion lists of spectra_ms2 v4 are written (`convert.tdf_single_ion =
    /// flagged` on a source with ion mobility); fixes the column set like `has_im`.
    single_ion: bool,
}

impl Fold {
    fn new(ms1_path: &str, ms2_path: &str, has_im: bool) -> Self {
        Self {
            has_im,
            // Hashed as they are written, so the reports need no read-back of the spectra
            // (docs/03_io_layer.md, "Hash on write").
            ms1_w: TableWriter::new(ms1_path)
                .with_row_group_rows(SPECTRA_CHUNK)
                .with_content_hash(),
            ms2_w: TableWriter::new(ms2_path)
                .with_row_group_rows(SPECTRA_CHUNK)
                .with_content_hash(),
            ms1: Ms1Chunk::default(),
            ms2: Ms2Chunk::default(),
            uniq: Vec::new(),
            seen: std::collections::HashMap::new(),
            map_ms2: Vec::new(),
            map_ms1: Vec::new(),
            last_ms1_index: None,
            nonfinite_peaks: 0,
            nonfinite_rt: 0,
            first_bad_rt: None,
            target_only: TargetOnly::default(),
            source: String::new(),
            q1: Q1Sweep::default(),
            single_ion: false,
        }
    }

    /// Write the single-ion lists of spectra_ms2 v4; only a source with ion mobility has them.
    fn with_single_ion(mut self, on: bool) -> Self {
        self.single_ion = on && self.has_im;
        self
    }

    /// The input path the refusal of a target-only file names.
    fn with_source(mut self, source: &str) -> Self {
        self.source = source.to_string();
        self
    }

    fn absorb(&mut self, scan_index: u32, d: Decoded) -> Result<()> {
        match d {
            Decoded::BadRt { id, rt_s } => {
                self.nonfinite_rt += 1;
                if self.first_bad_rt.is_none() {
                    self.first_bad_rt = Some(format!("{id} (rt={rt_s})"));
                }
            }
            Decoded::Ms1 {
                rt_s,
                mz,
                inten,
                im,
                nonfinite_peaks,
            } => {
                self.nonfinite_peaks += nonfinite_peaks;
                self.ms1.idx.push(scan_index);
                self.ms1.rt.push(rt_s);
                self.ms1.mz.push(mz);
                self.ms1.inten.push(inten);
                if self.has_im {
                    self.ms1.im.push(im.unwrap_or_default());
                }
                self.last_ms1_index = Some(scan_index);
                if self.ms1.idx.len() >= SPECTRA_CHUNK {
                    self.ms1_w.write_cols(self.ms1.cols(self.has_im))?;
                }
            }
            Decoded::Ms2(r) => {
                let Ms2Row {
                    rt_s,
                    id,
                    mz,
                    inten,
                    nonfinite_peaks,
                    wt,
                    wl,
                    wu,
                    pmz,
                    pz,
                    im,
                    single,
                    im_lo,
                    im_hi,
                    target_only,
                    widened,
                } = *r;
                self.nonfinite_peaks += nonfinite_peaks;
                // A target and no offsets: refused once a second target and enough of the
                // file to describe its layout have been seen, not at the end of a 42 GB read.
                if let Some(t) = target_only {
                    self.target_only.record(&id, t);
                    if self.target_only.decided() {
                        return Err(target_only_refusal(&self.source, &self.target_only));
                    }
                }
                // A key on a NaN bound would make every such scan a window of its own.
                if [im_lo, im_hi].into_iter().flatten().any(|v| !v.is_finite()) {
                    anyhow::bail!(
                        "convert: spectrum {id} has a non-finite 1/K0 window bound \
                         ({im_lo:?} to {im_hi:?}), so its isolation window cannot be \
                         identified"
                    );
                }
                let window = IsolationWindow {
                    target_mz: wt,
                    lower_mz: wl,
                    upper_mz: wu,
                    im_lower: im_lo,
                    im_upper: im_hi,
                };
                let uniq = &mut self.uniq;
                let win_id = *self.seen.entry(window.key()).or_insert_with(|| {
                    let id = uniq.len() as u32;
                    uniq.push(window);
                    id
                });
                self.ms2.idx.push(scan_index);
                self.ms2.id.push(id);
                self.ms2.rt.push(rt_s);
                self.ms2.win_id.push(win_id);
                self.ms2.wt.push(wt);
                self.ms2.wl.push(wl);
                self.ms2.wu.push(wu);
                self.ms2.pmz.push(pmz);
                self.ms2.pz.push(pz);
                self.ms2.mz.push(mz);
                self.ms2.inten.push(inten);
                if self.has_im {
                    self.ms2.im_lo.push(im_lo);
                    self.ms2.im_hi.push(im_hi);
                    self.ms2.im.push(im.unwrap_or_default());
                }
                if self.single_ion {
                    for (col, v) in self.ms2.single.iter_mut().zip(single.unwrap_or_default()) {
                        col.push(v);
                    }
                }
                // The Q1 sweep (v3), on a source without 1/K0 whose first MS2 spectrum the
                // half-width widened.
                if !self.has_im && self.q1.decide(widened) {
                    let (c, k) = self.q1.next(wt);
                    self.ms2.q1_cycle.push(c);
                    self.ms2.q1_step.push(k);
                }
                self.map_ms2.push(scan_index);
                self.map_ms1
                    .push(self.last_ms1_index.map(|x| x as i32).unwrap_or(-1));
                if self.ms2.idx.len() >= SPECTRA_CHUNK {
                    self.ms2_w.write_cols(self.ms2.cols(
                        self.has_im,
                        self.q1.on(),
                        self.single_ion,
                    ))?;
                }
            }
            Decoded::Other => {}
        }
        Ok(())
    }
}

/// Spectra per batch handed from the Thermo reader thread to the decode pool.
#[cfg(any(test, feature = "thermo"))]
const THERMO_BATCH: usize = 512;

/// The Thermo `.raw` decode (`convert.thermo_native`): one thread reads spectra from the
/// RawFileReader in file order, which is serial by nature, and the pool decodes each batch
/// (peak extraction and the `--top-peaks` caps), which is the larger share of the work on a
/// dense Astral file. The batches are folded in order with the same `scan_index` and the
/// same `read` count as [`drive_sequential`], so the output is identical to it.
#[cfg(any(test, feature = "thermo"))]
fn drive_thermo(
    reader: impl Iterator<Item = mzdata::spectrum::MultiLayerSpectrum> + Send,
    fold: &mut Fold,
    p: &ConvertParams,
) -> Result<usize> {
    use rayon::prelude::*;
    let limit = if p.max_spectra > 0 {
        p.max_spectra
    } else {
        usize::MAX
    };
    let mut read = 0usize;
    std::thread::scope(|scope| -> Result<()> {
        // Inside the scope, so an early return drops `rx`: the reader's next send then
        // fails and it exits. Created outside, it outlived the return, the reader blocked
        // on the full queue and the scope waited for it for ever.
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<Vec<mzdata::spectrum::MultiLayerSpectrum>>(4);
        scope.spawn(move || {
            let mut batch = Vec::with_capacity(THERMO_BATCH);
            for spec in reader.take(limit) {
                batch.push(spec);
                if batch.len() == THERMO_BATCH {
                    let full = std::mem::replace(&mut batch, Vec::with_capacity(THERMO_BATCH));
                    if tx.send(full).is_err() {
                        return;
                    }
                }
            }
            if !batch.is_empty() {
                let _ = tx.send(batch);
            }
        });
        for batch in rx.iter() {
            let decoded: Vec<Decoded> = batch
                .par_iter()
                .map(|s| decode_one(s, p.top_peaks_ms1, p.top_peaks_ms2, p.isolation_half_width))
                .collect();
            for d in decoded {
                fold.absorb(read as u32, d)?;
                read += 1;
            }
        }
        Ok(())
    })?;
    Ok(read)
}

/// The one-thread decode, unchanged in every observable respect: the iterator
/// yields spectra in file order, `scan_index` is the ordinal, and a parse error
/// part-way through simply ends the iterator.
fn drive_sequential<S: SpectrumLike>(
    reader: impl Iterator<Item = S>,
    fold: &mut Fold,
    p: &ConvertParams,
) -> Result<usize> {
    let mut read = 0usize;
    for (count, (scan_index, spec)) in (0_u32..).zip(reader).enumerate() {
        if p.max_spectra > 0 && count >= p.max_spectra {
            break;
        }
        // Count what the READER yielded, here at the top of the body, not at the
        // bottom.
        //
        // `declared` is the number of `<spectrum>` elements the header advertises,
        // not the number this stage finds usable, so the completeness check in
        // `run` compares like with like only if every spectrum handed over
        // advances `read`. As the last statement of the body it was skipped by the
        // non-finite-RT `continue`, and a bad retention time in the FINAL spectrum
        // then left `read == declared - 1` and made a whole file fail as
        // "truncated or corrupt", telling the user to re-transfer a multi-gigabyte
        // mzML. Anywhere but the tail the next good spectrum re-assigned `read`
        // and hid it.
        //
        // Position relative to the `break` above is load-bearing and must not
        // move: `--max-spectra N` breaks on `count == N` BEFORE this assignment,
        // and the previous iteration already set `read = N`, so `capped` in `run`
        // still evaluates exactly as it did.
        read = count + 1;
        fold.absorb(
            scan_index,
            decode_one(
                &spec,
                p.top_peaks_ms1,
                p.top_peaks_ms2,
                p.isolation_half_width,
            ),
        )?;
    }
    Ok(read)
}

/// Converts running concurrently in this process (`experiment.parallel_runs`).
///
/// The decode threads are drawn from the rayon pool's size, and `run-experiment`
/// can call `convert::run` from inside a `par_iter` over runs, so without this the
/// process would hold `parallel_runs x pool` decode threads. Each conversion takes
/// its share of the pool instead.
static LIVE_CONVERTS: AtomicUsize = AtomicUsize::new(0);

struct LiveConvert;

impl LiveConvert {
    fn enter() -> (Self, usize) {
        let live = LIVE_CONVERTS.fetch_add(1, Ordering::SeqCst) + 1;
        (Self, live)
    }
}

impl Drop for LiveConvert {
    fn drop(&mut self) {
        LIVE_CONVERTS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Decode threads for one conversion. `MUMDIA_CONVERT_THREADS` overrides, and
/// `0` or `1` forces the sequential path.
fn convert_threads(live: usize) -> usize {
    if let Ok(v) = std::env::var("MUMDIA_CONVERT_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n;
        }
    }
    (rayon::current_num_threads() / live.max(1)).max(1)
}

/// A chunk is a contiguous run of spectra spanning about this many bytes of the
/// mzML. Sizing in BYTES rather than in spectra keeps the decoded chunk (and so
/// the in-flight memory) roughly constant whether a spectrum holds 100 peaks or
/// 10,000, and keeps each worker's `seek` amortised over a useful read.
const CHUNK_TARGET_BYTES: u64 = 1 << 20;
/// Belt and braces for a file of very small spectra, so a chunk cannot become
/// unboundedly many rows.
const CHUNK_MAX_SPECTRA: usize = 4096;
/// Chunks a worker may have produced but not yet handed over. Total in-flight
/// decoded bytes are bounded by `threads x (QUEUE + 1) x CHUNK_TARGET_BYTES`-ish.
const CHUNK_QUEUE: usize = 2;

/// One worker's output for one chunk.
struct ChunkOut {
    rows: Vec<Decoded>,
    /// The global index at which `read_next` gave up, if it did. Reproduces the
    /// sequential iterator's "a parse error ends the run" semantics: the consumer
    /// stops at the FIRST such index and everything after it is discarded, so a
    /// truncated or damaged file still yields exactly the contiguous prefix it
    /// yields today, and the completeness check below still refuses it.
    failed_at: Option<usize>,
}

fn plan_chunks(offsets: &[u64], n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < n {
        let base = offsets[start];
        let mut end = start + 1;
        while end < n
            && end - start < CHUNK_MAX_SPECTRA
            && offsets[end].saturating_sub(base) < CHUNK_TARGET_BYTES
        {
            end += 1;
        }
        out.push((start, end));
        start = end;
    }
    out
}

/// A decode reader: the header parsed (so `referenceableParamGroupRef` and the
/// instrument configurations resolve exactly as they do for the sequential reader)
/// and NO offset index built, because the byte offsets are handed to it.
fn open_decode_reader(path: &str) -> Result<MzMLReaderType<std::fs::File>> {
    let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
    Ok(
        MzMLReaderType::<std::fs::File>::with_buffer_capacity_and_detail_level(
            file,
            READER_BUFFER_BYTES,
            DetailLevel::Full,
        ),
    )
}

/// Can the offset index drive a seek-based decode of this file?
///
/// Probes the last spectrum, and the middle one when there is more than one: seeks
/// to the byte offset the index gives for it and checks that the spectrum found
/// there calls itself that index. Two spectra, so it costs nothing measurable.
///
/// It catches, BEFORE any row is produced, the three ways this could go wrong: a
/// stale index whose offsets no longer line up; a file whose `<spectrum>` elements
/// omit the `index` attribute the mzML schema requires, where mzdata reports 0 for
/// all of them and a seek-driven decode would mislabel every scan; and a file that
/// ends before its index says. Any of them sends the whole run down the sequential
/// path, which is the one whose truncation behaviour the completeness check in `run`
/// is written against. That in turn is what lets the same check inside a worker be a
/// hard error: by then it is a should-never-happen.
fn offsets_are_trustworthy(path: &str, offsets: &[u64], p: &ConvertParams) -> bool {
    let n = offsets.len();
    if n == 0 {
        return false;
    }
    let Ok(mut r) = open_decode_reader(path) else {
        return false;
    };
    let mut probes = vec![n - 1];
    if n > 2 {
        probes.push(n / 2);
    }
    for i in probes {
        match produce_chunk(&mut r, offsets, (i, i + 1), p) {
            Ok(out) if out.failed_at.is_none() => {}
            _ => return false,
        }
    }
    true
}

/// Decode one chunk on a worker's own reader.
fn produce_chunk(
    reader: &mut MzMLReaderType<std::fs::File>,
    offsets: &[u64],
    range: (usize, usize),
    p: &ConvertParams,
) -> Result<ChunkOut> {
    let (start, end) = range;
    reader
        .seek(SeekFrom::Start(offsets[start]))
        .with_context(|| format!("seek to spectrum {start}"))?;
    let mut rows = Vec::with_capacity(end - start);
    for i in start..end {
        let Some(spec) = reader.read_next() else {
            return Ok(ChunkOut {
                rows,
                failed_at: Some(i),
            });
        };
        // The offset index says this byte offset is spectrum `i`. If the file
        // disagrees the index is stale and every `scan_index` after this point
        // would be wrong, which is silent corruption rather than a slow run, so
        // refuse instead of guessing.
        if spec.index() != i {
            anyhow::bail!(
                concat!(
                    "the mzML offset index is inconsistent with the file: the entry for ",
                    "spectrum {} points at a spectrum that calls itself {}. Re-index the ",
                    "file, or set MUMDIA_CONVERT_THREADS=1 to read it sequentially."
                ),
                i,
                spec.index()
            );
        }
        rows.push(decode_one(
            &spec,
            p.top_peaks_ms1,
            p.top_peaks_ms2,
            p.isolation_half_width,
        ));
    }
    Ok(ChunkOut {
        rows,
        failed_at: None,
    })
}

/// The many-thread decode. Returns the number of spectra the readers yielded
/// contiguously from the start of the file, which is what `read` means on the
/// sequential path too.
///
/// Equality: every float in `decode_one` is confined to one spectrum, so nothing
/// is reordered; the consumer folds chunks in index order on one thread, so the
/// window-id map, the preceding-MS1 link, the two counters, the first offending
/// scan id and the parquet row order are all assigned exactly as they are
/// sequentially. `scan_index` is the mzML `index` attribute here and the iteration
/// ordinal there; `produce_chunk` refuses the file if the two could differ.
fn drive_parallel(
    path: &str,
    offsets: &[u64],
    n_total: usize,
    threads: usize,
    fold: &mut Fold,
    p: &ConvertParams,
) -> Result<usize> {
    let chunks = plan_chunks(offsets, n_total);
    let workers = threads.min(chunks.len()).max(1);
    let chunks = &chunks;

    let mut read = 0usize;
    let mut err: Option<anyhow::Error> = None;
    std::thread::scope(|scope| -> Result<()> {
        // One bounded queue per worker, and worker `w` owns chunks
        // `w, w + workers, w + 2 * workers, ...`. The consumer therefore always
        // knows which queue the next chunk will arrive on and needs no reorder
        // buffer, and a worker blocks once its queue is full, which is what bounds
        // the memory. A single shared queue plus a reorder map does not bound it:
        // the consumer has to keep draining to avoid deadlock, so one slow chunk
        // lets every other worker run to the end of the file.
        let mut txs = Vec::with_capacity(workers);
        let mut rxs = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<ChunkOut>>(CHUNK_QUEUE);
            txs.push(tx);
            rxs.push(rx);
        }
        for (w, tx) in txs.into_iter().enumerate() {
            scope.spawn(move || {
                let mut reader = match open_decode_reader(path) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                for c in (w..chunks.len()).step_by(workers) {
                    let out = produce_chunk(&mut reader, offsets, chunks[c], p);
                    let failed = matches!(&out, Ok(o) if o.failed_at.is_some()) || out.is_err();
                    if tx.send(out).is_err() || failed {
                        return;
                    }
                }
            });
        }

        for (c, &(start, end)) in chunks.iter().enumerate() {
            let out = match rxs[c % workers].recv() {
                Ok(Ok(out)) => out,
                Ok(Err(e)) => {
                    err = Some(e);
                    break;
                }
                // A worker died without sending. Nothing sane to salvage.
                Err(_) => {
                    err = Some(anyhow::anyhow!(
                        "convert: an mzML decode worker stopped unexpectedly"
                    ));
                    break;
                }
            };
            debug_assert_eq!(
                out.rows.len(),
                end - start - out.failed_at.map_or(0, |f| end - f)
            );
            for (k, d) in out.rows.into_iter().enumerate() {
                let i = start + k;
                if p.max_spectra > 0 && i >= p.max_spectra {
                    break;
                }
                fold.absorb(i as u32, d)?;
                read = i + 1;
            }
            if out.failed_at.is_some() || (p.max_spectra > 0 && read >= p.max_spectra) {
                break;
            }
        }
        // Release the workers still blocked on a full queue before the scope joins.
        drop(rxs);
        Ok(())
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(read)
}

/// Read buffer per decode reader. mzdata's own default is 10,000 bytes, which is
/// about 154,000 read syscalls on a 1.5 GB file.
const READER_BUFFER_BYTES: usize = 1 << 18;

// Which decode path the last `run_inner` on THIS thread took. Test-only, and
// thread-local rather than a global counter so the equality tests can assert it
// while the rest of the suite runs alongside them.
#[cfg(test)]
thread_local! {
    static LAST_DECODE_PARALLEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn note_decode_path(parallel: bool) {
    LAST_DECODE_PARALLEL.with(|c| c.set(parallel));
}

#[cfg(not(test))]
fn note_decode_path(_parallel: bool) {}

pub fn run(p: ConvertParams) -> Result<ConvertOutputs> {
    run_inner(p, None)
}

/// Where `convert` reads its spectra from.
enum Source {
    Mzml(Box<mzdata::MZReader<std::fs::File>>),
    /// A Thermo `.raw` read directly (`convert.thermo_native`).
    #[cfg(feature = "thermo")]
    Thermo(Box<mzdata::io::thermo::ThermoRawReader>),
    /// A timsTOF diaPASEF `.d`, read by [`tdf::drive`].
    Tdf,
}

/// Spectra read, at most, for the scan filters of a `.raw` whose metadata names no model.
#[cfg(feature = "thermo")]
const THERMO_FILTER_PEEK: usize = 64;

/// Open a Thermo `.raw` directly: vendor-centroided spectra, as ThermoRawFileParser writes
/// them by default, the spectrum count from the file's own index for the truncation check,
/// and the instrument from its metadata.
#[cfg(feature = "thermo")]
fn open_thermo(path: &str) -> Result<(Source, usize, Option<crate::instrument::Instrument>)> {
    info!(
        raw = path,
        "convert: opening the Thermo .raw (vendor centroids)"
    );
    let reader = mzdata::io::thermo::ThermoRawReader::new_with_detail_level_and_centroiding(
        path,
        DetailLevel::Full,
        true,
    )
    .with_context(|| {
        format!(
            "open {path} with Thermo's RawFileReader. This needs a .NET 8 runtime \
             (https://dotnet.microsoft.com/download/dotnet/8.0); without one, unset \
             convert.thermo_native to convert the file with ThermoRawFileParser"
        )
    })?;
    let mut reader = reader;
    let declared = reader.len();
    let instrument =
        match crate::instrument::from_configurations(reader.instrument_configurations().values()) {
            Some(i) => {
                info!(
                    instrument = %i.describe(),
                    astral = i.is_astral(),
                    "convert: instrument from the .raw metadata"
                );
                i
            }
            None => {
                // The scans up to the first MS2 say which analyzers acquired them.
                let mut filters = Vec::new();
                for index in 0..declared.min(THERMO_FILTER_PEEK) {
                    let Some(spec) = reader.get_spectrum_by_index(index) else {
                        break;
                    };
                    if let Some(p) = spec
                        .description()
                        .acquisition
                        .first_scan()
                        .and_then(|s| s.get_param_by_name("filter string"))
                    {
                        filters.push(p.value.to_string());
                    }
                    if spec.ms_level() >= 2 {
                        break;
                    }
                }
                reader.reset();
                let i = crate::instrument::from_scan_filters(filters.iter().map(String::as_str));
                warn!(
                    astral = i.is_astral(),
                    "convert: the .raw metadata names no instrument model; recording the \
                     generic Thermo model, with the Astral analyzer when a scan filter names it"
                );
                i
            }
        };
    Ok((Source::Thermo(Box::new(reader)), declared, Some(instrument)))
}

#[cfg(not(feature = "thermo"))]
fn open_thermo(path: &str) -> Result<(Source, usize, Option<crate::instrument::Instrument>)> {
    anyhow::bail!(
        "{path} is a Thermo .raw, which this MuMDIA (built without the `thermo` feature) \
         cannot read directly; convert it to mzML first, or let `run` do so with \
         ThermoRawFileParser"
    )
}

/// The mzML decode: parallel from the file's offset index when that is safe, sequential
/// otherwise. `declared` is the header's spectrum count. Returns the spectra read.
fn drive_mzml(
    reader: mzdata::MZReader<std::fs::File>,
    declared: usize,
    p: &ConvertParams,
    force_threads: Option<usize>,
    fold: &mut Fold,
) -> Result<usize> {
    // Decode on several threads when the file's own offset index makes it safe.
    //
    // `MZReader::open_path` has ALREADY built or read that index (`new_indexed`), so the
    // byte offset of every spectrum is in hand and the cost is sunk whether or not it is
    // used. The parallel path is taken only when the index is initialised, is exactly as
    // long as the header's `spectrumList count`, and the file is mzML: any disagreement
    // means the index is stale, rebuilt over a short file, or absent, and then the
    // sequential reader -- whose truncation behaviour the completeness check below is
    // written against -- is both correct and the right thing to be running.
    let (_live_guard, live) = LiveConvert::enter();
    let threads = force_threads.unwrap_or_else(|| convert_threads(live));
    let offsets: Option<Vec<u64>> = if threads > 1 && declared > 0 {
        match &reader {
            MZReaderType::MzML(_) => {
                let idx = reader.get_index();
                if idx.init && idx.len() == declared {
                    Some(idx.offsets.values().copied().collect())
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };
    // And the index has to survive a two-spectrum probe before any row is produced.
    let offsets = offsets.filter(|o| offsets_are_trustworthy(p.mzml, o, p));

    note_decode_path(offsets.is_some());
    Ok(match offsets {
        Some(offsets) => {
            let n_total = if p.max_spectra > 0 {
                offsets.len().min(p.max_spectra)
            } else {
                offsets.len()
            };
            debug!(
                threads,
                spectra = n_total,
                "convert: decoding the mzML in parallel from its offset index"
            );
            drop(reader);
            drive_parallel(p.mzml, &offsets, n_total, threads, fold, p)?
        }
        None => {
            debug!(threads, "convert: decoding the mzML sequentially");
            drive_sequential(reader, fold, p)?
        }
    })
}

/// `force_threads` exists so a test can run the same input down both decode paths
/// and diff the artifacts, without an environment variable that every other test
/// in the process would see.
fn run_inner(mut p: ConvertParams, force_threads: Option<usize>) -> Result<ConvertOutputs> {
    let t0 = Instant::now();
    std::fs::create_dir_all(p.out_dir).ok();
    // A diaPASEF `.d` is read natively and keeps its ion mobility; the routing decision is
    // the one `raw::ensure_mzml` made when it passed the path through unconverted.
    let native_tdf = crate::instrument::input_has_im(p.mzml);
    // `convert.tdf_min_points = "auto"` reaches this stage only from a standalone `convert`
    // (`run` and `run-experiment` resolve it first): decided on this run alone.
    let mut min_points_auto = None;
    if native_tdf && p.tdf.min_points == mumdia_core::config::TDF_MIN_POINTS_AUTO {
        let l = tdf::load(p.mzml, &p.tdf)?;
        // shortcut: a standalone convert does not see the library, so its load alone decides;
        // `run` and `run-experiment` add the search space.
        let d = tdf::auto_min_points(&[l], None);
        info!(
            single_ion_intensity_share = d.measure,
            threshold = d.threshold,
            min_points = d.min_points,
            "convert: convert.tdf_min_points = \"auto\""
        );
        p.tdf.min_points = d.min_points;
        if d.min_points == 1 && p.tdf.single_ion {
            // As `set_resolved_min_points`: nothing is below a floor of 1.
            p.tdf.single_ion = false;
            info!(
                "convert: convert.tdf_single_ion = flagged is inert: convert.tdf_min_points = \
                 \"auto\" is 1, which keeps every single ion event in the spectra"
            );
        }
        min_points_auto = Some(tdf_min_points_record(&d, &[(p.mzml.to_string(), l)]));
    }
    // A Thermo `.raw` reaches this stage only under `convert.thermo_native`: otherwise
    // `raw::ensure_mzml` converted it to mzML first.
    let native_thermo = !native_tdf && crate::raw::detect(p.mzml) == crate::raw::Vendor::Thermo;
    // `declared` is the spectrum count the source promises, for the truncation check; 0
    // skips it (the native reader reads the frame table whole, not as a stream).
    let (source, declared, instrument) = if native_thermo {
        open_thermo(p.mzml)?
    } else if native_tdf {
        info!(
            path = p.mzml,
            "convert: reading the timsTOF diaPASEF .d natively"
        );
        let instrument = crate::instrument::from_tdf(p.mzml);
        match &instrument {
            Some(i) => info!(
                instrument = %i.describe(),
                "convert: instrument from the .d metadata"
            ),
            None => info!("convert: the .d metadata names no instrument model"),
        }
        (Source::Tdf, 0, instrument)
    } else {
        info!(mzml = p.mzml, "convert: opening mzML");
        let reader =
            mzdata::MZReader::open_path(p.mzml).with_context(|| format!("open {}", p.mzml))?;
        // The number of spectra the file SAYS it has, read from its own header.
        //
        // The iteration below yields `Spectrum`, not `Result<Spectrum>`, so a parse error
        // part-way through a file simply ends the iterator: a truncated download or a
        // dropped network share produced a complete-looking artifact set covering the
        // first fraction of the gradient, at exit 0, with no error. mzdata does log the
        // parse failure, but a log line does not stop the pipeline and is easy to miss in a
        // batch.
        //
        // Deliberately NOT `SpectrumSource::len()`: that comes from the index, and in an
        // indexedmzML the index is at the END of the file, so exactly the truncation this
        // guard is for makes it read 0. `spectrumList count` is in the header, so it
        // survives any truncation long enough to be worth checking. The header is read
        // once, for the count and the instrument both.
        let head = crate::instrument::mzml_head(p.mzml).unwrap_or_default();
        let declared = declared_spectrum_count(&head).unwrap_or(0);
        // The instrument, for the settings chosen per instrument
        // (`extract.apex_count_window = "auto"`). Recorded in every spectra report; `null`
        // when the header names none.
        let instrument = crate::instrument::parse_header(&head);
        match &instrument {
            Some(i) => info!(
                instrument = %i.describe(),
                astral = i.is_astral(),
                "convert: instrument from the mzML header"
            ),
            None => info!("convert: the mzML header names no instrument model"),
        }
        (Source::Mzml(Box::new(reader)), declared, instrument)
    };

    let ms1_path = format!("{}/spectra_ms1.parquet", p.out_dir);
    let ms2_path = format!("{}/spectra_ms2.parquet", p.out_dir);
    let iw_path = format!("{}/isolation_windows.parquet", p.out_dir);
    let map_path = format!("{}/ms2_to_ms1.parquet", p.out_dir);

    // Spectra stream to parquet in SPECTRA_CHUNK-scan row groups as they are decoded, so
    // the run is never resident as a whole: the previous single `write_table` per MS level
    // held every peak of the run, plus the encoder's copy, before the first byte reached
    // disk. Rows and their order are unchanged; only the row-group layout differs.
    //
    // `Fold` also holds the two drop counters. Peaks dropped for a non-finite m/z or
    // intensity are counted rather than ignored: a handful is a damaged spectrum, and a
    // large fraction means the file or the converter that produced it is wrong, which is
    // worth knowing before the numbers are believed.
    //
    // Spectra with a non-finite retention time are dropped and counted the same way.
    // Retention time was the one externally supplied float this stage did not check, and
    // it is the value everything downstream keys on. A single `NaN` scan start time in one
    // scan of an mzML -- reproduced by editing one `scan start time` value in the fixture
    // -- passed convert without a warning, was written into the spectra artifact, and then
    // aborted `mumdia run` inside extract with `called `Option::unwrap()` on a `None`
    // value` at `extract.rs`, naming neither the file, nor the scan, nor the value.
    // Dropped rather than fatal, for the same reason as a bad peak: one unusable scan is
    // not a reason to refuse a run, and a spectrum with no retention time cannot be placed
    // in a chromatogram. The "no MS2 spectra" bail below is the backstop for a file whose
    // retention times are ALL unusable.
    let mut fold = Fold::new(&ms1_path, &ms2_path, native_tdf)
        .with_source(p.mzml)
        .with_single_ion(p.tdf.single_ion);

    let read = match source {
        Source::Mzml(reader) => drive_mzml(*reader, declared, &p, force_threads, &mut fold)?,
        #[cfg(feature = "thermo")]
        Source::Thermo(reader) => drive_thermo(*reader, &mut fold, &p)?,
        Source::Tdf => tdf::drive(
            p.mzml,
            p.max_spectra,
            &p.tdf,
            p.top_peaks_ms1,
            p.top_peaks_ms2,
            |i, d| fold.absorb(i, d),
        )?,
    };

    // Final chunks (possibly empty: they fix the schema for a level with no scans). The
    // writers are closed (published) only after the checks below: an abandoned
    // `TableWriter` removes its temp file, so a refused run leaves no half-written
    // spectra artifact behind.
    let Fold {
        mut ms1_w,
        mut ms2_w,
        mut ms1,
        mut ms2,
        uniq,
        map_ms2,
        map_ms1,
        nonfinite_peaks,
        nonfinite_rt,
        first_bad_rt,
        target_only,
        q1,
        single_ion,
        ..
    } = fold;
    // Target-only spectra (`Isolation::TargetOnly`) in a file shorter than the sample, or
    // whose second target came late: refused here. A file in which every one names the SAME
    // target keeps the all-ion reading it always had, which is what an all-ion acquisition
    // that records a nominal target looks like.
    if target_only.differ {
        return Err(target_only_refusal(p.mzml, &target_only));
    }
    if target_only.n > 0 {
        warn!(
            spectra = target_only.n,
            target = target_only.sample.first().copied().unwrap_or(0.0),
            mzml = p.mzml,
            "convert: every MS2 spectrum that names an isolation window target names the same \
             one and no offsets; reading them as all-ion spectra over the whole m/z range, as \
             before. If the acquisition isolated a narrow window around that target, set \
             convert.isolation_half_width to its half-width in m/z"
        );
    }
    ms1_w.write_cols(ms1.cols(native_tdf))?;
    ms2_w.write_cols(ms2.cols(native_tdf, q1.on(), single_ion))?;

    // A short read means the file ended before the index said it would. `--max-spectra`
    // truncates deliberately, so it is excluded.
    let capped = p.max_spectra > 0 && read >= p.max_spectra;
    if !capped && declared > 0 && read < declared {
        anyhow::bail!(
            concat!(
                "{} declares {} spectra in its header but only {} could be read, so it ",
                "is truncated or corrupt. An interrupted transfer of a large mzML is the ",
                "usual cause. Continuing would produce a complete-looking artifact set ",
                "covering only the first {:.0}% of the run. Re-transfer or re-convert ",
                "the file and compare sizes."
            ),
            p.mzml,
            declared,
            read,
            100.0 * read as f64 / declared as f64
        );
    }
    // Zero MS2 is never a legitimate DIA run, and it is the shape every downstream stage
    // silently tolerates: search-seed finds nothing, extract runs the whole library
    // against an empty spectrum list, and report writes a header-only peptides.tsv, all
    // at exit 0. Fail here, where the cause is still visible.
    if nonfinite_peaks > 0 {
        warn!(
            nonfinite_peaks,
            mzml = p.mzml,
            "convert: dropped peaks with a non-finite m/z or intensity. A few indicate a \
             damaged spectrum; a large number indicates a problem with the file or with \
             the converter that wrote it"
        );
    }
    if nonfinite_rt > 0 {
        warn!(
            nonfinite_rt,
            first = first_bad_rt.as_deref().unwrap_or("?"),
            mzml = p.mzml,
            concat!(
                "convert: dropped spectra whose scan start time is not finite. Such a ",
                "spectrum cannot be placed in a chromatogram, and left in place it ",
                "propagates NaN into the retention-time windows and aborts a later stage"
            )
        );
    }
    if ms2_w.rows() == 0 {
        anyhow::bail!(
            concat!(
                "{} yielded no MS2 spectra ({} MS1). A DIA run must contain MS2, so this ",
                "is the wrong file, an MS1-only acquisition, or a conversion that dropped ",
                "the MS2 level. Every later stage tolerates an empty spectrum list ",
                "silently -- search-seed finds nothing, extract runs the whole library ",
                "against nothing, report writes a header-only peptides.tsv -- so this has ",
                "to fail here."
            ),
            p.mzml,
            ms1_w.rows()
        );
    }

    let ms1_written = ms1_w.close_hashed()?;
    let ms2_written = ms2_w.close_hashed()?;
    let (n_ms1, n_ms2) = (ms1_written.rows, ms2_written.rows);

    let mut iw_cols = vec![
        Col::U32("window_id".into(), (0..uniq.len() as u32).collect()),
        Col::F64("target".into(), uniq.iter().map(|w| w.target_mz).collect()),
        Col::F64("lower".into(), uniq.iter().map(|w| w.lower_mz).collect()),
        Col::F64("upper".into(), uniq.iter().map(|w| w.upper_mz).collect()),
    ];
    // v2: the slot's 1/K0 bounds. Provenance only; no stage reads them back from here.
    if native_tdf {
        iw_cols.push(Col::OptF32(
            "im_lower".into(),
            uniq.iter().map(|w| w.im_lower).collect(),
        ));
        iw_cols.push(Col::OptF32(
            "im_upper".into(),
            uniq.iter().map(|w| w.im_upper).collect(),
        ));
    }
    let iw_written = write_table_hashed(&iw_path, iw_cols)?;

    let map_written = write_table_hashed(
        &map_path,
        vec![
            Col::U32("ms2_scan_index".into(), map_ms2),
            Col::I32("ms1_scan_index".into(), map_ms1),
        ],
    )?;

    let elapsed = t0.elapsed().as_millis();
    let n_iw = iw_written.rows;
    let schemas = ConvertSchemas::for_conversion(native_tdf, q1.on(), single_ion);
    let mut params = json!({
        "mzml": p.mzml,
        "max_spectra": p.max_spectra,
        "top_peaks_ms2": p.top_peaks_ms2,
        "top_peaks_ms1": p.top_peaks_ms1,
        "config_hash": p.config_hash,
        "instrument": instrument,
    });
    // Only when set, so a report of a conversion without it keeps exactly its fields.
    if let Some(h) = p.isolation_half_width {
        params
            .as_object_mut()
            .expect("params is an object")
            .insert("isolation_half_width".into(), json!(h));
    }
    // The Q1 sweep spectra_ms2 v3 records, only when it is recorded.
    if q1.on() {
        info!(
            cycles = q1.cycles(),
            max_steps = q1.max_steps,
            "convert: scanning-quadrupole sweep recorded (spectra_ms2 v3: q1_cycle, q1_step)"
        );
        params.as_object_mut().expect("params is an object").insert(
            "q1_sweep".into(),
            json!({"cycles": q1.cycles(), "max_steps": q1.max_steps}),
        );
    }
    // The reader and its centroiding settings, for a native Thermo or diaPASEF read only: an
    // mzML report keeps exactly the fields it always had, and an absent `reader` reads as
    // mzML (`instrument::provenance`).
    if native_thermo {
        let obj = params.as_object_mut().expect("params is an object");
        obj.insert("reader".into(), json!(crate::instrument::READER_THERMO));
        obj.insert("centroiding".into(), json!("vendor"));
    }
    if native_tdf {
        let obj = params.as_object_mut().expect("params is an object");
        obj.insert("reader".into(), json!(crate::instrument::READER_TIMSRUST));
        if let serde_json::Value::Object(tdf) = p.tdf.report_params() {
            obj.extend(tdf);
        }
        if let Some(a) = min_points_auto {
            obj.insert("tdf_min_points_auto".into(), a);
        }
    }
    let mut hashes = write_reports(
        vec![
            (&ms1_path, schemas.ms1, ms1_written),
            (&ms2_path, schemas.ms2, ms2_written),
            (&iw_path, schemas.isolation_windows, iw_written),
            (&map_path, schemas.ms2_to_ms1, map_written),
        ],
        elapsed,
        params,
    )?;

    info!(
        ms1 = n_ms1,
        ms2 = n_ms2,
        windows = n_iw,
        elapsed_ms = elapsed,
        "convert: done"
    );
    // `write_reports` returns the hashes in the order it was given the artifacts.
    let map_hash = hashes.pop().expect("four reports written");
    let iw_hash = hashes.pop().expect("four reports written");
    let ms2_hash = hashes.pop().expect("four reports written");
    let ms1_hash = hashes.pop().expect("four reports written");
    Ok(ConvertOutputs {
        ms1: ms1_path,
        ms2: ms2_path,
        isolation_windows: iw_path,
        ms2_to_ms1: map_path,
        hashes: ConvertHashes {
            ms1: ms1_hash,
            ms2: ms2_hash,
            isolation_windows: iw_hash,
            ms2_to_ms1: map_hash,
        },
        schemas,
    })
}

/// The manifest record of `convert.tdf_min_points = "auto"`: the decision, and every run's
/// load in input order.
pub fn tdf_min_points_record(d: &MinPointsAuto, runs: &[(String, TdfLoad)]) -> serde_json::Value {
    json!({
        "min_points": d.min_points,
        "measure": "median single_ion_intensity_share",
        "value": d.measure,
        "threshold": d.threshold,
        "large_search_space": d.large_search_space,
        "runs": runs
            .iter()
            .map(|(path, l)| {
                let mut v = l.report();
                v["input"] = json!(path);
                v
            })
            .collect::<Vec<_>>(),
    })
}

/// Why the search space alone makes `convert.tdf_min_points = "auto"` choose 2, if it does:
/// an imported library of more than `tdf::AUTO_LIBRARY_PRECURSORS` (100 M) precursors (read from its
/// parquet footer), or a library built from the FASTA with a non-specific digest.
fn large_search_space(
    cfg: &mumdia_core::config::Config,
    lib_precursors: Option<&str>,
) -> Result<Option<String>> {
    Ok(match lib_precursors {
        Some(lib) => {
            let n = mumdia_io::table::nrows(lib)?;
            (n > tdf::AUTO_LIBRARY_PRECURSORS).then(|| {
                format!(
                    "the library holds {n} precursors, more than {}",
                    tdf::AUTO_LIBRARY_PRECURSORS
                )
            })
        }
        None => (cfg.digest.enzyme == mumdia_core::config::Enzyme::NonSpecific)
            .then(|| "the library is a non-specific digest".to_string()),
    })
}

/// Resolve `convert.tdf_min_points = "auto"` for a search of `paths` (`run`,
/// `run-experiment`), before the configuration is hashed: one value for every run, from the
/// MS2 load of its diaPASEF runs and the size of the search space
/// (`tdf::auto_min_points`, `large_search_space`; `lib_precursors` is the imported
/// library, `None` for a FASTA search), logged with the measure, the threshold and the
/// choice. Returns the manifest record, or `None` when the key is not
/// `"auto"` or no input is a diaPASEF run. Without a diaPASEF input the key resolves to 1,
/// which no other reader reads and the canonical configuration omits, so such a search
/// hashes, runs and records its manifest as without the key.
pub fn resolve_tdf_min_points(
    cfg: &mut mumdia_core::config::Config,
    paths: &[String],
    lib_precursors: Option<&str>,
    caller: &str,
) -> Result<Option<serde_json::Value>> {
    use rayon::prelude::*;
    if cfg.convert.tdf_min_points != mumdia_core::config::TDF_MIN_POINTS_AUTO {
        return Ok(None);
    }
    let p = TdfParams::from_config(&cfg.convert);
    let runs: Vec<(String, TdfLoad)> = paths
        .par_iter()
        .filter(|x| crate::instrument::input_has_im(x))
        .map(|x| Ok((x.clone(), tdf::load(x, &p)?)))
        .collect::<Result<_>>()?;
    for (path, l) in &runs {
        info!(
            input = %path,
            single_ion_share = l.single_ion_share(),
            single_ion_intensity_share = l.single_ion_intensity_share(),
            multi_point_per_spectrum = l.multi_point_per_spectrum(),
            sampled_frames = l.sampled_frames,
            "{caller}: MS2 load of a diaPASEF run (convert.tdf_min_points = \"auto\")"
        );
    }
    if runs.is_empty() {
        // The default: a search without diaPASEF input keeps its manifest byte for byte.
        set_resolved_min_points(cfg, 1, caller);
        return Ok(None);
    }
    let loads: Vec<TdfLoad> = runs.iter().map(|r| r.1).collect();
    let d = tdf::auto_min_points(&loads, large_search_space(cfg, lib_precursors)?);
    set_resolved_min_points(cfg, d.min_points, caller);
    let why = match (&d.large_search_space, d.min_points) {
        (Some(why), _) => format!(
            "{why}, a search space in which single ion events add noise faster than \
             signal: they are dropped"
        ),
        (None, 2) => "high load: single ion events are dropped, for memory and wall".into(),
        _ => "low load: single ion events are kept, they carry much of the fragment signal".into(),
    };
    info!(
        "{caller}: convert.tdf_min_points = \"auto\" is {} for all {} diaPASEF runs: the \
         median share of MS2 intensity in single ion events is {:.3} (threshold {}); {why} \
         (docs/35_diapasef.md, \"Automatic centroid floor\")",
        d.min_points,
        runs.len(),
        d.measure,
        d.threshold,
    );
    Ok(Some(tdf_min_points_record(&d, &runs)))
}

/// Store the floor `"auto"` resolved to. At 1 every single ion event is kept in the spectra,
/// so `convert.tdf_single_ion = flagged` has nothing below the floor to keep apart: it is
/// made `drop`, which then hashes and runs as the same search without it.
fn set_resolved_min_points(cfg: &mut mumdia_core::config::Config, n: u32, caller: &str) {
    cfg.convert.tdf_min_points = n;
    if n == 1 && !cfg.convert.tdf_single_ion.is_drop() {
        cfg.convert.tdf_single_ion = mumdia_core::config::TdfSingleIon::Drop;
        info!(
            "{caller}: convert.tdf_single_ion = flagged is inert: convert.tdf_min_points = \
             \"auto\" is 1, which keeps every single ion event in the spectra, so nothing is \
             below the floor to keep apart"
        );
    }
}

/// Peaks per MS2 spectrum, and the MS1 spectrum count, of a timsTOF diaPASEF `.d` after
/// native centroiding, uncapped: what `convert` would write (`mumdia peak-census`).
/// `max_frames > 0` reads only the first frames.
pub fn tdf_peak_counts(
    path: &str,
    max_frames: usize,
    p: &TdfParams,
) -> Result<(Vec<usize>, usize)> {
    let (mut ms2, mut ms1) = (Vec::new(), 0usize);
    tdf::drive(path, max_frames, p, 0, 0, |_, d| {
        match d {
            Decoded::Ms1 { .. } => ms1 += 1,
            Decoded::Ms2(r) => ms2.push(r.mz.len()),
            _ => {}
        }
        Ok(())
    })?;
    Ok((ms2, ms1))
}

/// Write one report per artifact and return the content hashes they record, in `items`
/// order. Every artifact was hashed while it was written.
fn write_reports(
    items: Vec<(&String, (&str, u32), Written)>,
    elapsed_ms: u128,
    params: serde_json::Value,
) -> Result<Vec<String>> {
    let mut hashes = Vec::with_capacity(items.len());
    for (path, schema, written) in items {
        let rep = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "convert".to_string(),
            rows: written.rows,
            content_hash: written.content_hash,
            params: params.clone(),
            stats: Default::default(),
            model_identity: None,
            elapsed_ms,
        };
        rep.write_for(path)?;
        hashes.push(rep.content_hash);
    }
    Ok(hashes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// `convert.tdf_single_ion = flagged` under `tdf_min_points = "auto"`: accepted, inert
    /// (made `drop`, the default's hash) when the search resolves the floor to 1, active when it
    /// resolves to 2; an explicit 1 stays refused.
    #[test]
    fn flagged_single_ion_follows_the_auto_floor() {
        use mumdia_core::config::Config;
        let flagged = Config::from_json(r#"{"convert":{"tdf_single_ion":"flagged"}}"#).unwrap();
        assert_eq!(
            flagged.convert.tdf_min_points,
            mumdia_core::config::TDF_MIN_POINTS_AUTO
        );
        // No diaPASEF input: "auto" is 1.
        let mut one = flagged.clone();
        assert!(resolve_tdf_min_points(&mut one, &[], None, "test")
            .unwrap()
            .is_none());
        assert_eq!(one.convert.tdf_min_points, 1);
        assert!(one.convert.tdf_single_ion.is_drop());
        assert!(!TdfParams::from_config(&one.convert).single_ion);
        assert_eq!(one.canonical_json(), Config::default().canonical_json());
        one.validate().unwrap();
        // A floor of 2 leaves it on.
        let mut two = flagged.clone();
        set_resolved_min_points(&mut two, 2, "test");
        assert!(!two.convert.tdf_single_ion.is_drop());
        assert!(TdfParams::from_config(&two.convert).single_ion);
        assert!(two
            .canonical_json()
            .contains(r#""tdf_single_ion":"flagged""#));
        two.validate().unwrap();
        // Without the key, resolving to 1 or 2 never turns it on.
        let mut plain = Config::default();
        set_resolved_min_points(&mut plain, 1, "test");
        assert!(plain.convert.tdf_single_ion.is_drop());
        assert!(Config::from_json(
            r#"{"convert":{"tdf_min_points":1,"tdf_single_ion":"flagged"}}"#
        )
        .is_err());
    }

    /// Base64, written out rather than pulled in as a dependency: the tests need
    /// a few hundred bytes of it and `mumdia` has no base64 crate.
    fn b64(bytes: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in bytes.chunks(3) {
            let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
            let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
            out.push(A[(n >> 18) as usize & 63] as char);
            out.push(A[(n >> 12) as usize & 63] as char);
            out.push(if c.len() > 1 {
                A[(n >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                A[n as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }

    fn f64_array(v: &[f64]) -> String {
        let mut raw = Vec::new();
        for x in v {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        b64(&raw)
    }

    fn f32_array(v: &[f32]) -> String {
        let mut raw = Vec::new();
        for x in v {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        b64(&raw)
    }

    /// One `<spectrum>`. `rt` is written verbatim, so a test can plant `NaN`.
    fn spectrum(index: usize, ms_level: u8, rt: &str, mz: &[f64], inten: &[f32]) -> String {
        let level_cv = if ms_level == 1 {
            r#"<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>"#
        } else {
            r#"<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>"#
        };
        let precursor = if ms_level == 1 {
            ""
        } else {
            concat!(
                r#"<precursorList count="1"><precursor><isolationWindow>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
                "</isolationWindow><activation>",
                r#"<cvParam cvRef="MS" accession="MS:1000133" name="collision-induced dissociation" value=""/>"#,
                "</activation></precursor></precursorList>",
            )
        };
        let mz_b64 = f64_array(mz);
        let in_b64 = f32_array(inten);
        format!(
            concat!(
                r#"<spectrum index="{index}" id="scan={scan}" defaultArrayLength="{n}">"#,
                "{level_cv}",
                r#"<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms_level}"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>"#,
                r#"<scanList count="1">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>"#,
                "<scan>",
                r#"<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}""#,
                r#" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>"#,
                "</scan></scanList>",
                "{precursor}",
                r#"<binaryDataArrayList count="2">"#,
                r#"<binaryDataArray encodedLength="{mz_len}">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value=""/>"#,
                "<binary>{mz_b64}</binary></binaryDataArray>",
                r#"<binaryDataArray encodedLength="{in_len}">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000521" name="32-bit float" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" value=""/>"#,
                "<binary>{in_b64}</binary></binaryDataArray>",
                "</binaryDataArrayList></spectrum>",
            ),
            index = index,
            scan = index + 1,
            n = mz.len(),
            level_cv = level_cv,
            ms_level = ms_level,
            rt = rt,
            precursor = precursor,
            mz_len = mz_b64.len(),
            in_len = in_b64.len(),
            mz_b64 = mz_b64,
            in_b64 = in_b64,
        )
    }

    /// One MS2 `<spectrum>` whose binary arrays are ZLIB-COMPRESSED, so the inflate
    /// backend is on the path of at least one test.
    ///
    /// The two blobs are pre-computed constants rather than compressed here: DEFLATE
    /// output depends on the compressor, the engine only ever inflates, and a literal
    /// leaves the test with no compression dependency of its own. They hold
    /// `[100.5, 200.25, 300.125, 400.0625]` as little-endian f64 and
    /// `[11, 22, 33, 44]` as little-endian f32, all exactly representable in f32, so
    /// the expected output is exact.
    fn zlib_ms2_spectrum(index: usize, rt: &str) -> String {
        const MZ_B64: &str = "eJxjYGBgYFCIdABRDByZEPpQEYRmrHQAAC9DA5k=";
        const IN_B64: &str = "eJxjYDBwZGDY4MjAwOLEwGDgBAARKgIb";
        format!(
            concat!(
                r#"<spectrum index="{index}" id="scan={scan}" defaultArrayLength="4">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>"#,
                r#"<scanList count="1">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>"#,
                "<scan>",
                r#"<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}""#,
                r#" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>"#,
                "</scan></scanList>",
                r#"<precursorList count="1"><precursor><isolationWindow>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
                "</isolationWindow><activation>",
                r#"<cvParam cvRef="MS" accession="MS:1000133" name="collision-induced dissociation" value=""/>"#,
                "</activation></precursor></precursorList>",
                r#"<binaryDataArrayList count="2">"#,
                r#"<binaryDataArray encodedLength="{mz_len}">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value=""/>"#,
                "<binary>{mz_b64}</binary></binaryDataArray>",
                r#"<binaryDataArray encodedLength="{in_len}">"#,
                r#"<cvParam cvRef="MS" accession="MS:1000521" name="32-bit float" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>"#,
                r#"<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" value=""/>"#,
                "<binary>{in_b64}</binary></binaryDataArray>",
                "</binaryDataArrayList></spectrum>",
            ),
            index = index,
            scan = index + 1,
            rt = rt,
            mz_len = MZ_B64.len(),
            in_len = IN_B64.len(),
            mz_b64 = MZ_B64,
            in_b64 = IN_B64,
        )
    }

    /// An mzML whose `<spectrumList count=...>` is `declared` and whose body is
    /// `spectra`, so a test can make the two disagree deliberately.
    fn mzml(declared: usize, spectra: &[String]) -> String {
        let mut s = String::from(concat!(
            r#"<?xml version="1.0" encoding="utf-8"?>"#,
            "\n",
            r#"<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0" id="t">"#,
            r#"<cvList count="2">"#,
            r#"<cv id="MS" fullName="PSI-MS" URI="https://example.invalid/psi-ms.obo"/>"#,
            r#"<cv id="UO" fullName="UO" URI="https://example.invalid/unit.obo"/>"#,
            "</cvList>",
            "<fileDescription><fileContent>",
            r#"<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>"#,
            "</fileContent></fileDescription>",
            r#"<softwareList count="1"><software id="sw" version="1">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value="t"/>"#,
            "</software></softwareList>",
            r#"<instrumentConfigurationList count="1"><instrumentConfiguration id="IC1">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000031" name="instrument model" value="synthetic"/>"#,
            "</instrumentConfiguration></instrumentConfigurationList>",
            r#"<dataProcessingList count="1"><dataProcessing id="DP1">"#,
            r#"<processingMethod order="1" softwareRef="sw">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML" value=""/>"#,
            "</processingMethod></dataProcessing></dataProcessingList>",
            r#"<run id="r" defaultInstrumentConfigurationRef="IC1">"#,
        ));
        s.push_str(&format!(
            r#"<spectrumList count="{declared}" defaultDataProcessingRef="DP1">"#
        ));
        for sp in spectra {
            s.push_str(sp);
        }
        s.push_str("</spectrumList></run></mzML>\n");
        s
    }

    /// A run of `cycles` cycles, each one MS1 followed by `windows` MS2 scans in
    /// distinct isolation windows, with a deterministic peak list per spectrum.
    /// Big enough that `plan_chunks` produces several chunks and the parallel
    /// decode really does hand work to more than one worker.
    fn synthetic_run(cycles: usize, windows: usize, peaks: usize) -> Vec<String> {
        let mut out = Vec::new();
        let mut index = 0usize;
        for c in 0..cycles {
            let rt = format!("{:.6}", 0.01 * c as f64);
            let mz: Vec<f64> = (0..peaks).map(|k| 300.0 + k as f64 * 0.7).collect();
            let inten: Vec<f32> = (0..peaks).map(|k| 10.0 + (k % 37) as f32).collect();
            out.push(spectrum(index, 1, &rt, &mz, &inten));
            index += 1;
            for w in 0..windows {
                let mz: Vec<f64> = (0..peaks)
                    .map(|k| 120.0 + w as f64 * 3.0 + k as f64 * 0.9)
                    .collect();
                let inten: Vec<f32> = (0..peaks).map(|k| 5.0 + ((k + w) % 29) as f32).collect();
                // `spectrum` writes one fixed isolation window, so vary it here by
                // rewriting the target/offsets: distinct windows exercise the
                // first-appearance id map that the fold owns.
                let s = spectrum(index, 2, &rt, &mz, &inten)
                    .replace(
                        r#"name="isolation window target m/z" value="500.0""#,
                        &format!(
                            r#"name="isolation window target m/z" value="{:.1}""#,
                            400.0 + 20.0 * w as f64
                        ),
                    )
                    .replace(
                        r#"name="isolation window lower offset" value="5.0""#,
                        &format!(
                            r#"name="isolation window lower offset" value="{:.1}""#,
                            5.0 + w as f64
                        ),
                    );
                out.push(s);
                index += 1;
            }
        }
        out
    }

    /// Four spectra, alternating MS1/MS2, with `rt` supplying each scan start
    /// time verbatim.
    fn four_spectra(rt: [&str; 4]) -> Vec<String> {
        vec![
            spectrum(0, 1, rt[0], &[300.0, 400.0], &[10.0, 20.0]),
            spectrum(1, 2, rt[1], &[100.0, 200.0], &[30.0, 40.0]),
            spectrum(2, 1, rt[2], &[300.0, 400.0], &[11.0, 21.0]),
            spectrum(3, 2, rt[3], &[100.0, 200.0], &[31.0, 41.0]),
        ]
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "mumdia_convert_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn took_parallel_path() -> bool {
        LAST_DECODE_PARALLEL.with(|c| c.get())
    }

    fn rows_in_report(path: &str) -> u64 {
        let text = std::fs::read_to_string(format!("{path}.report.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        v["rows"].as_u64().unwrap()
    }

    /// A file the offset index cannot drive must fall back, not fail and not
    /// mislabel.
    ///
    /// The mzML schema requires `index` on every `<spectrum>`, and a seek-driven
    /// decode takes the scan index from it, so a file that writes the same value
    /// everywhere would silently mislabel every scan. Here every spectrum claims
    /// `index="0"`. The probe must catch it, the run must go sequential, and the
    /// artifacts must be exactly what the sequential decode has always produced --
    /// which is asserted by diffing against the same file with correct indices.
    #[test]
    fn a_file_whose_index_attributes_are_wrong_falls_back_to_the_sequential_decode() {
        let base = tmpdir("bad_index_attr");
        let spectra = synthetic_run(80, 5, 400);
        let good_path = base.join("good.mzML");
        let bad_path = base.join("bad.mzML");
        std::fs::write(&good_path, mzml(spectra.len(), &spectra)).unwrap();
        let bad: Vec<String> = spectra
            .iter()
            .map(|s| {
                let at = s.find(r#" id="scan="#).unwrap();
                format!(r#"<spectrum index="0"{}"#, &s[at..])
            })
            .collect();
        std::fs::write(&bad_path, mzml(bad.len(), &bad)).unwrap();

        let mut outs = Vec::new();
        for (tag, path, want_parallel) in [("good", &good_path, true), ("bad", &bad_path, false)] {
            let d = base.join(tag);
            std::fs::create_dir_all(&d).unwrap();
            let o = run_inner(
                ConvertParams {
                    mzml: path.to_str().unwrap(),
                    out_dir: d.to_str().unwrap(),
                    max_spectra: 0,
                    top_peaks_ms2: 0,
                    top_peaks_ms1: 0,
                    config_hash: "test",
                    tdf: TdfParams::default(),
                    isolation_half_width: None,
                },
                Some(4),
            )
            .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
            assert_eq!(took_parallel_path(), want_parallel, "{tag}");
            outs.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
        }
        // The only difference between the two inputs is an attribute convert never
        // writes out, so the artifacts must match.
        for (a, b) in outs[0].iter().zip(outs[1].iter()) {
            assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{a}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The decode-path A/B, on a REAL mzML named by `MUMDIA_BENCH_MZML`.
    ///
    /// `#[ignore]`d, and it takes no fixture. The synthetic fixture above is a few
    /// megabytes, which is three chunks: at that size the measurement is process
    /// setup and the parquet write, and it cannot resolve the change at all. Saying
    /// so is the point of putting the harness here rather than a fixture benchmark
    /// that would produce a number meaning nothing.
    ///
    ///   cargo test --release -p mumdia a_b_decode_paths -- --ignored --nocapture
    ///
    /// Both arms pay for everything: the same binary, the same output directory
    /// shape, the full parquet write and the blake3 of every artifact. The only
    /// difference is the worker count. It also asserts the artifacts are
    /// byte-identical, so a run that is fast and wrong fails rather than scores.
    #[test]
    #[ignore = "needs a real mzML in MUMDIA_BENCH_MZML"]
    fn a_b_decode_paths_on_a_real_mzml() {
        let mzml = std::env::var("MUMDIA_BENCH_MZML").expect(
            "set MUMDIA_BENCH_MZML to a real mzML; the committed fixture is far too \
             small to resolve the decode paths",
        );
        let base = tmpdir("ab_decode");
        let mut hashes = Vec::new();
        for threads in [1usize, 2, 4, 8, rayon::current_num_threads()] {
            let d = base.join(format!("t{threads}"));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            let t0 = Instant::now();
            let o = run_inner(
                ConvertParams {
                    mzml: &mzml,
                    out_dir: d.to_str().unwrap(),
                    max_spectra: 0,
                    top_peaks_ms2: 0,
                    top_peaks_ms1: 0,
                    config_hash: "bench",
                    tdf: TdfParams::default(),
                    isolation_half_width: None,
                },
                Some(threads),
            )
            .unwrap();
            let ms = t0.elapsed().as_millis();
            let h: Vec<u64> = [&o.ms1, &o.ms2, &o.isolation_windows, &o.ms2_to_ms1]
                .iter()
                .map(|p| {
                    let b = std::fs::read(p).unwrap();
                    let mut x = 1469598103934665603u64;
                    for byte in b {
                        x ^= byte as u64;
                        x = x.wrapping_mul(1099511628211);
                    }
                    x
                })
                .collect();
            println!(
                "threads={threads:<3} {ms:>7} ms  parallel={}",
                took_parallel_path()
            );
            hashes.push(h);
        }
        for h in &hashes[1..] {
            assert_eq!(h, &hashes[0], "a decode path produced different artifacts");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The inflate backend, end to end through the stage.
    ///
    /// Nothing in the suite read a zlib-compressed binary array before, and every
    /// real mzML this engine sees is zlib-compressed, so the workspace could have
    /// selected a broken or absent codec and only a real file would have said so.
    /// Values, not just row counts: `defaultArrayLength` is never checked on read,
    /// so a wrong inflate produces a plausible-looking short or garbled peak list
    /// rather than an error.
    #[test]
    fn a_zlib_compressed_binary_array_decodes_to_the_right_peaks() {
        let d = tmpdir("zlib");
        let mzml_path = d.join("zlib.mzML");
        let spectra = vec![
            spectrum(0, 1, "0.10", &[300.0, 400.0], &[10.0, 20.0]),
            zlib_ms2_spectrum(1, "0.11"),
        ];
        std::fs::write(&mzml_path, mzml(2, &spectra)).unwrap();

        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .expect("a zlib-compressed mzML must convert");

        let t = mumdia_io::table::Table::read_cols(&out.ms2, &["mz", "intensity"]).unwrap();
        let mz = t.list_f32("mz").unwrap();
        let inten = t.list_f32("intensity").unwrap();
        assert_eq!(mz.len(), 1);
        assert_eq!(mz[0], vec![100.5f32, 200.25, 300.125, 400.0625]);
        assert_eq!(inten[0], vec![11.0f32, 22.0, 33.0, 44.0]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Rule 1 of this change, asserted rather than argued: the parallel decode
    /// must produce byte-identical artifacts.
    ///
    /// Not "the same rows": the same FILES. Every one of the four parquet outputs
    /// and all four `.report.json` content hashes are compared, so a difference in
    /// row order, in the isolation-window ids (which are assigned by first
    /// appearance and are the one thing a reordered fold would get wrong), in the
    /// MS2-to-MS1 links, or in the row-group boundaries would fail here.
    #[test]
    fn the_parallel_decode_is_byte_identical_to_the_sequential_one() {
        let base = tmpdir("par_eq");
        let mzml_path = base.join("run.mzML");
        // 80 cycles x (1 + 5) scans of 400 peaks: about 3.6 MB of mzML, which is
        // several 1 MiB chunks, so more than one worker gets work.
        let spectra = synthetic_run(80, 5, 400);
        std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();
        assert!(std::fs::metadata(&mzml_path).unwrap().len() > 2 * CHUNK_TARGET_BYTES);

        let mut out_files = Vec::new();
        for (tag, threads) in [("seq", 1usize), ("par", 4usize)] {
            let d = base.join(tag);
            std::fs::create_dir_all(&d).unwrap();
            let o = run_inner(
                ConvertParams {
                    mzml: mzml_path.to_str().unwrap(),
                    out_dir: d.to_str().unwrap(),
                    max_spectra: 0,
                    top_peaks_ms2: 0,
                    top_peaks_ms1: 0,
                    config_hash: "test",
                    tdf: TdfParams::default(),
                    isolation_half_width: None,
                },
                Some(threads),
            )
            .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
            // The arms are only a comparison if they really are different code.
            assert_eq!(
                took_parallel_path(),
                threads > 1,
                "{tag}: wrong decode path"
            );
            out_files.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
        }
        let [seq, par] = [&out_files[0], &out_files[1]];
        for (a, b) in seq.iter().zip(par.iter()) {
            let name = std::path::Path::new(a).file_name().unwrap().to_owned();
            assert_eq!(
                std::fs::read(a).unwrap(),
                std::fs::read(b).unwrap(),
                "{name:?} differs between the sequential and parallel decode"
            );
            // And the recorded content hash, which is what the manifest compares.
            let ha: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(format!("{a}.report.json")).unwrap())
                    .unwrap();
            let hb: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(format!("{b}.report.json")).unwrap())
                    .unwrap();
            assert_eq!(ha["content_hash"], hb["content_hash"], "{name:?}");
            assert_eq!(ha["rows"], hb["rows"], "{name:?}");
        }
        // And the run is not trivially empty.
        assert_eq!(rows_in_report(&seq[0]), 80);
        assert_eq!(rows_in_report(&seq[1]), 400);
        assert_eq!(rows_in_report(&seq[2]), 5);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The same equality under `--max-spectra`, which is the one place the two
    /// drivers stop counting differently (a `break` on the iteration ordinal
    /// against a bound inside a chunk).
    #[test]
    fn the_two_decode_paths_agree_under_max_spectra() {
        let base = tmpdir("par_eq_capped");
        let mzml_path = base.join("run.mzML");
        let spectra = synthetic_run(80, 5, 400);
        std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();

        // 77 is deliberately not a chunk or cycle boundary.
        let mut outs = Vec::new();
        for (tag, threads) in [("seq", 1usize), ("par", 4usize)] {
            let d = base.join(tag);
            std::fs::create_dir_all(&d).unwrap();
            let o = run_inner(
                ConvertParams {
                    mzml: mzml_path.to_str().unwrap(),
                    out_dir: d.to_str().unwrap(),
                    max_spectra: 77,
                    top_peaks_ms2: 0,
                    top_peaks_ms1: 0,
                    config_hash: "test",
                    tdf: TdfParams::default(),
                    isolation_half_width: None,
                },
                Some(threads),
            )
            .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
            assert_eq!(
                took_parallel_path(),
                threads > 1,
                "{tag}: wrong decode path"
            );
            outs.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
        }
        for (a, b) in outs[0].iter().zip(outs[1].iter()) {
            assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{a}");
        }
        // 77 spectra = 12 full cycles (72) plus MS1 + 4 MS2.
        assert_eq!(rows_in_report(&outs[0][0]), 13);
        assert_eq!(rows_in_report(&outs[0][1]), 64);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A trailing non-finite retention time is the bug fixed below, and the
    /// parallel driver has its own `read` accounting, so it gets the same test.
    #[test]
    fn the_parallel_decode_also_survives_a_trailing_bad_rt() {
        let base = tmpdir("par_tail_nan");
        let mzml_path = base.join("run.mzML");
        let mut spectra = synthetic_run(80, 5, 400);
        let last = spectra.len() - 1;
        spectra[last] = spectra[last].replace(r#"value="0.790000""#, r#"value="NaN""#);
        assert!(spectra[last].contains(r#"value="NaN""#));
        std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();

        let d = base.join("out");
        std::fs::create_dir_all(&d).unwrap();
        let o = run_inner(
            ConvertParams {
                mzml: mzml_path.to_str().unwrap(),
                out_dir: d.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(4),
        )
        .expect("a whole file with one unusable retention time must convert");
        assert!(took_parallel_path());
        assert_eq!(rows_in_report(&o.ms2), 399);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The bug this pins: `read` was advanced by the LAST statement of the loop
    /// body, and the non-finite-RT arm reaches it through `continue`. A bad
    /// retention time in the final spectrum therefore left `read` one short of
    /// `declared`, and the completeness check called a whole file truncated and
    /// told the user to re-transfer a multi-gigabyte mzML.
    ///
    /// The POSITION is the whole bug. A bad RT anywhere else is re-covered by the
    /// next good spectrum, which assigns `read` again, so only a trailing run of
    /// them bites and only this arrangement fails.
    #[test]
    fn a_non_finite_rt_in_the_last_spectrum_is_not_a_truncated_file() {
        let d = tmpdir("tail_nan_rt");
        let mzml_path = d.join("tail.mzML");
        std::fs::write(
            &mzml_path,
            mzml(4, &four_spectra(["0.10", "0.11", "0.20", "NaN"])),
        )
        .unwrap();

        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .expect("a whole file with one unusable retention time must convert");

        // The one bad scan is dropped, as the RT guard intends; everything else
        // is kept, and nothing declares the file truncated.
        assert_eq!(rows_in_report(&out.ms1), 2);
        assert_eq!(rows_in_report(&out.ms2), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `ConvertOutputs::hashes` is what an orchestrator records in the manifest instead of
    /// hashing the four files again, so each field must be the hash of the file at the
    /// path of the same name, and the hash its own report records. A swap between two
    /// fields would put one artifact's hash on another's record; the four files differ,
    /// so any swap fails here.
    /// An mzML conversion writes exactly the v1 artifacts it always has: v1 recorded in
    /// every report and in the returned schemas, no 1/K0 column, and no `reader` or
    /// `tdf_*` field in the report params.
    #[test]
    fn an_mzml_conversion_writes_the_v1_artifacts_unchanged() {
        let d = tmpdir("v1_shape");
        let mzml_path = d.join("run.mzML");
        std::fs::write(
            &mzml_path,
            mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
        )
        .unwrap();
        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .unwrap();
        assert_eq!(out.schemas, ConvertSchemas::for_source(false));
        let cols = |p: &str| mumdia_io::table::column_names(p).unwrap();
        assert_eq!(
            cols(&out.ms1),
            ["scan_index", "rt_seconds", "mz", "intensity"]
        );
        assert_eq!(
            cols(&out.ms2),
            [
                "scan_index",
                "id",
                "rt_seconds",
                "window_id",
                "window_target",
                "window_lower",
                "window_upper",
                "precursor_mz",
                "precursor_charge",
                "mz",
                "intensity"
            ]
        );
        assert_eq!(
            cols(&out.isolation_windows),
            ["window_id", "target", "lower", "upper"]
        );
        for (path, schema) in [
            (&out.ms1, artifact::SPECTRA_MS1),
            (&out.ms2, artifact::SPECTRA_MS2),
            (&out.isolation_windows, artifact::ISOLATION_WINDOWS),
            (&out.ms2_to_ms1, artifact::MS2_TO_MS1),
        ] {
            let rep: ArtifactReport =
                mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap();
            assert_eq!((rep.schema_name.as_str(), rep.schema_version), schema);
            let params = rep.params.as_object().unwrap();
            assert!(!params.contains_key("reader"), "{path}");
            assert!(!params.keys().any(|k| k.starts_with("tdf_")), "{path}");
        }
        // A later pass reads the versions back from the reports.
        let again = ConvertOutputs::existing(d.to_str().unwrap()).unwrap();
        assert_eq!(again.schemas, out.schemas);
        let p = crate::instrument::provenance(&out.ms2).unwrap();
        assert!(!p.has_im());
        assert_eq!(p.source.as_deref(), mzml_path.to_str());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The previous mzML cap, verbatim: the reference the shared selection must match.
    fn cap_by_mz_before(mut pairs: Vec<(f64, f32)>, top_n: usize) -> Vec<(f64, f32)> {
        if top_n > 0 && pairs.len() > top_n {
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            pairs.truncate(top_n);
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs
    }

    /// The mzML cap through the shared selection step is bit for bit the previous cap,
    /// including the order of peaks that tie in intensity, in m/z, or in both.
    #[test]
    fn the_capped_mzml_peaks_are_byte_identical_to_the_previous_cap() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..500 {
            let n = (next() % 60) as usize;
            // Few distinct values, so ties in intensity and in m/z are common.
            let pairs: Vec<(f64, f32)> = (0..n)
                .map(|_| {
                    (
                        300.0 + (next() % 12) as f64 * 0.25,
                        1.0 + (next() % 5) as f32,
                    )
                })
                .collect();
            for top in [0usize, 1, 2, 5, 10, 30, 59, 60, 100] {
                let a = cap_by_mz(pairs.clone(), top);
                let b = cap_by_mz_before(pairs.clone(), top);
                let bits = |v: &[(f64, f32)]| {
                    v.iter()
                        .map(|(m, i)| (m.to_bits(), i.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&a), bits(&b), "n {n} top {top}");
            }
        }
    }

    /// The same capped conversion, written twice, is the same bytes, and the cap keeps
    /// the most intense peaks of each spectrum.
    #[test]
    fn a_capped_conversion_keeps_the_most_intense_peaks() {
        let d = tmpdir("capped");
        let mzml_path = d.join("run.mzML");
        std::fs::write(&mzml_path, mzml(5 * 4, &synthetic_run(5, 3, 50))).unwrap();
        let conv = |sub: &str| {
            let out = d.join(sub);
            run_inner(
                ConvertParams {
                    mzml: mzml_path.to_str().unwrap(),
                    out_dir: out.to_str().unwrap(),
                    max_spectra: 0,
                    top_peaks_ms2: 7,
                    top_peaks_ms1: 3,
                    config_hash: "test",
                    tdf: TdfParams::default(),
                    isolation_half_width: None,
                },
                Some(1),
            )
            .unwrap()
        };
        let (a, b) = (conv("a"), conv("b"));
        assert_eq!(a.hashes.ms2, b.hashes.ms2);
        assert_eq!(a.hashes.ms1, b.hashes.ms1);
        let scans = crate::spectra::load_ms2(&a.ms2).unwrap();
        assert!(scans.iter().all(|s| s.peaks.len() == 7));
        for s in &scans {
            assert!(s.peaks.windows(2).all(|w| w[0].mz <= w[1].mz));
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// diaPASEF slots with one m/z range but different 1/K0 ranges are distinct windows,
    /// and per-peak mobility plus the window bounds are written in the v2 columns, which
    /// the MS2 loader reads back as the window's 1/K0 bounds.
    #[test]
    fn mobility_slots_are_separate_windows_and_round_trip_through_the_artifact() {
        let d = tmpdir("im_slots");
        let (m1, m2) = (d.join("ms1.parquet"), d.join("ms2.parquet"));
        let (m1, m2) = (m1.to_str().unwrap(), m2.to_str().unwrap());
        let mut fold = Fold::new(m1, m2, true);
        fold.absorb(
            0,
            Decoded::Ms1 {
                rt_s: 9.0,
                mz: vec![500.0, 600.0],
                inten: vec![3.0, 4.0],
                im: Some(vec![0.9, 1.1]),
                nonfinite_peaks: 0,
            },
        )
        .unwrap();
        for (k, (lo, hi)) in [(0.6f32, 0.8f32), (0.8, 1.0)].into_iter().enumerate() {
            let row = Ms2Row {
                rt_s: 10.0,
                id: format!("frame=2 slot={k}"),
                mz: vec![300.0, 400.0],
                inten: vec![1.0, 2.0],
                nonfinite_peaks: 0,
                wt: 512.5,
                wl: 500.0,
                wu: 525.0,
                pmz: Some(512.5),
                pz: None,
                im: Some(vec![lo, hi]),
                single: None,
                im_lo: Some(lo),
                im_hi: Some(hi),
                target_only: None,
                widened: false,
            };
            fold.absorb(k as u32 + 1, Decoded::Ms2(Box::new(row)))
                .unwrap();
        }
        assert_eq!(
            fold.uniq.len(),
            2,
            "one m/z range at two mobilities is two windows"
        );
        let Fold {
            mut ms1_w,
            mut ms2_w,
            mut ms1,
            mut ms2,
            ..
        } = fold;
        ms1_w.write_cols(ms1.cols(true)).unwrap();
        ms2_w.write_cols(ms2.cols(true, false, false)).unwrap();
        ms1_w.close().unwrap();
        ms2_w.close().unwrap();
        let cols = mumdia_io::table::column_names(m2).unwrap();
        for c in ["window_im_lower", "window_im_upper", "im"] {
            assert!(cols.iter().any(|x| x == c), "{c} missing: {cols:?}");
        }
        let t = mumdia_io::table::TableFile::open(m1).unwrap();
        assert_eq!(t.list_f32("im").unwrap(), vec![vec![0.9, 1.1]]);
        let scans = crate::spectra::load_ms2(m2).unwrap();
        assert_eq!(scans.len(), 2);
        assert_eq!(scans[1].window.im_lower, Some(0.8));
        assert_eq!(scans[1].window.im_upper, Some(1.0));
        assert_ne!(scans[0].window.key(), scans[1].window.key());
        // The MS1 loader ignores the column it does not use.
        assert_eq!(
            crate::spectra::load_ms1(m1).unwrap()[0].mz,
            vec![500.0, 600.0]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// spectra_ms2 v4 (`convert.tdf_single_ion = flagged`): the single-ion centroids go to
    /// their own three lists, which `load_ms2` does not read (it returns the v2 spectra) and
    /// extract's `load_ms2_with` merges into the peaks in m/z order with a flag. A 3D source
    /// never writes them.
    #[test]
    fn single_ion_centroids_round_trip_through_their_own_lists() {
        let d = tmpdir("single_ion");
        let (m1, m2) = (d.join("ms1.parquet"), d.join("ms2.parquet"));
        let (m1, m2) = (m1.to_str().unwrap(), m2.to_str().unwrap());
        let mut fold = Fold::new(m1, m2, true).with_single_ion(true);
        assert!(!Fold::new(m1, m2, false).with_single_ion(true).single_ion);
        let row = |single: Option<[Vec<f32>; 3]>| Ms2Row {
            rt_s: 10.0,
            id: "frame=2 slot=0".into(),
            mz: vec![300.0, 400.0],
            inten: vec![1.0, 2.0],
            nonfinite_peaks: 0,
            wt: 512.5,
            wl: 500.0,
            wu: 525.0,
            pmz: Some(512.5),
            pz: None,
            im: Some(vec![0.7, 0.8]),
            single,
            im_lo: Some(0.6),
            im_hi: Some(1.0),
            target_only: None,
            widened: false,
        };
        let single = [
            vec![250.0, 350.0, 450.0],
            vec![5.0, 6.0, 7.0],
            vec![0.9, 0.95, 0.65],
        ];
        fold.absorb(0, Decoded::Ms2(Box::new(row(Some(single)))))
            .unwrap();
        fold.absorb(1, Decoded::Ms2(Box::new(row(None)))).unwrap();
        let Fold {
            mut ms1_w,
            mut ms2_w,
            mut ms1,
            mut ms2,
            ..
        } = fold;
        ms1_w.write_cols(ms1.cols(true)).unwrap();
        ms2_w.write_cols(ms2.cols(true, false, true)).unwrap();
        ms1_w.close().unwrap();
        ms2_w.close().unwrap();
        assert_eq!(
            ConvertSchemas::for_conversion(true, false, true).ms2,
            ("spectra_ms2", 4)
        );
        assert!(crate::spectra::has_single_ion(m2));
        let plain = crate::spectra::load_ms2(m2).unwrap();
        assert!(plain
            .iter()
            .all(|s| s.peaks.len() == 2 && s.single_ion.is_none()));
        let merged = crate::spectra::load_ms2_with(m2, true).unwrap();
        let s = &merged[0];
        let mz: Vec<f32> = s.peaks.iter().map(|p| p.mz).collect();
        assert_eq!(mz, vec![250.0, 300.0, 350.0, 400.0, 450.0]);
        assert_eq!(s.im.as_deref(), Some(&[0.9, 0.7, 0.95, 0.8, 0.65][..]));
        assert_eq!(
            s.single_ion.as_deref(),
            Some(&[true, false, true, false, true][..])
        );
        assert_eq!(s.peaks[4].intensity, 7.0);
        // A spectrum without single-ion centroids is its v2 self, flagged nowhere.
        assert_eq!(merged[1].peaks.len(), 2);
        assert_eq!(merged[1].single_ion.as_deref(), Some(&[false, false][..]));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A non-finite 1/K0 window bound cannot key a window, so it is refused.
    #[test]
    fn a_non_finite_window_mobility_is_refused() {
        let d = tmpdir("im_nan");
        let (m1, m2) = (d.join("ms1.parquet"), d.join("ms2.parquet"));
        let mut fold = Fold::new(m1.to_str().unwrap(), m2.to_str().unwrap(), true);
        let row = Ms2Row {
            rt_s: 10.0,
            id: "frame=2 slot=0".into(),
            mz: vec![300.0],
            inten: vec![1.0],
            nonfinite_peaks: 0,
            wt: 512.5,
            wl: 500.0,
            wu: 525.0,
            pmz: None,
            pz: None,
            im: Some(vec![0.7]),
            single: None,
            im_lo: Some(f32::NAN),
            im_hi: Some(1.0),
            target_only: None,
            widened: false,
        };
        let e = fold
            .absorb(0, Decoded::Ms2(Box::new(row)))
            .unwrap_err()
            .to_string();
        assert!(e.contains("non-finite 1/K0"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_returned_hashes_are_those_of_the_files_written() {
        let d = tmpdir("hashes");
        let mzml_path = d.join("run.mzML");
        std::fs::write(
            &mzml_path,
            mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
        )
        .unwrap();
        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .unwrap();
        for (path, hash) in [
            (&out.ms1, &out.hashes.ms1),
            (&out.ms2, &out.hashes.ms2),
            (&out.isolation_windows, &out.hashes.isolation_windows),
            (&out.ms2_to_ms1, &out.hashes.ms2_to_ms1),
        ] {
            assert_eq!(hash, &mumdia_io::hash::blake3_file(path).unwrap(), "{path}");
            let rep: mumdia_io::report::ArtifactReport =
                mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap();
            assert_eq!(hash, &rep.content_hash, "{path}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The same shape one scan earlier, which the old code survived because the
    /// following good spectrum re-assigned `read`. Kept so the pair states where
    /// the boundary was rather than only that it moved.
    #[test]
    fn a_non_finite_rt_in_the_middle_was_already_fine_and_stays_fine() {
        let d = tmpdir("mid_nan_rt");
        let mzml_path = d.join("mid.mzML");
        std::fs::write(
            &mzml_path,
            mzml(4, &four_spectra(["0.10", "NaN", "0.20", "0.21"])),
        )
        .unwrap();

        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .expect("a mid-file bad retention time was never a truncation");
        assert_eq!(rows_in_report(&out.ms1), 2);
        assert_eq!(rows_in_report(&out.ms2), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The guard the fix must not disable: a file that really does end early
    /// still refuses. `count="5"` against four spectra present.
    #[test]
    fn a_genuinely_short_file_still_refuses() {
        let d = tmpdir("short");
        let mzml_path = d.join("short.mzML");
        std::fs::write(
            &mzml_path,
            mzml(5, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
        )
        .unwrap();

        let res = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        });
        let Err(err) = res else {
            panic!("a file shorter than its own header must be refused");
        };
        let msg = format!("{err:#}");
        assert!(msg.contains("truncated or corrupt"), "{msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The same guard when `<spectrumList` starts past the first mebibyte, as it does in a
    /// SCIEX file of a method with thousands of experiments. One 1 MiB read found no count
    /// there, and the check was skipped without a word.
    #[test]
    fn a_short_file_with_a_long_header_still_refuses() {
        let d = tmpdir("short_long_header");
        let mzml_path = d.join("short.mzML");
        // A comment stands in for the parameter groups; the mzML reader skips it.
        let pad = format!("<!--{}-->", "x".repeat(3 << 19));
        let text = mzml(5, &four_spectra(["0.10", "0.11", "0.20", "0.21"])).replacen(
            "<run ",
            &format!("{pad}<run "),
            1,
        );
        assert!(text.find("<spectrumList").unwrap() > 1 << 20);
        std::fs::write(&mzml_path, text).unwrap();
        let msg = format!(
            "{:#}",
            convert_with(&mzml_path, &d.join("out"), None)
                .err()
                .expect("a file shorter than its own header must be refused")
        );
        assert!(msg.contains("truncated or corrupt"), "{msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `--max-spectra` is a deliberate short read and stays excluded from the
    /// completeness check, including now that `read` advances earlier in the
    /// body: the `break` still precedes the assignment, so `capped` is unchanged.
    #[test]
    fn max_spectra_still_suppresses_the_completeness_check() {
        let d = tmpdir("capped");
        let mzml_path = d.join("capped.mzML");
        std::fs::write(
            &mzml_path,
            mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
        )
        .unwrap();

        let out = run(ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 2,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        })
        .expect("--max-spectra is a deliberate short read");
        assert_eq!(rows_in_report(&out.ms1), 1);
        assert_eq!(rows_in_report(&out.ms2), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The isolation block of `spectrum`, which every MS2 spectrum it writes carries.
    const FIXED_ISOLATION: &str = concat!(
        r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
        r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
        r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
    );

    /// A scanning-quadrupole run as the SCIEX MS Data Converter writes ZT Scan DIA: each
    /// cycle one MS1 and `bins` MS2 spectra whose targets step 0.7614 m/z up from 394.2558,
    /// written at full precision, with no offsets (`offsets = None`) or with offsets of
    /// `h` m/z on both sides.
    fn scanning_run(cycles: usize, bins: usize, offsets: Option<f64>) -> Vec<String> {
        let mut out = Vec::new();
        let mut index = 0usize;
        for c in 0..cycles {
            let rt = format!("{:.6}", 0.0167 * c as f64);
            out.push(spectrum(index, 1, &rt, &[400.0, 500.0], &[10.0, 20.0]));
            index += 1;
            for b in 0..bins {
                let t = 394.25579223504104 + 0.761_407_16 * b as f64;
                let mut iso = format!(
                    r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
                );
                if let Some(h) = offsets {
                    iso.push_str(&format!(
                        r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{h:.6}"/><cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{h:.6}"/>"#
                    ));
                }
                let mz = [150.0 + b as f64, 300.0 + 0.5 * c as f64];
                let s = spectrum(index, 2, &rt, &mz, &[5.0, 6.0]).replace(FIXED_ISOLATION, &iso);
                out.push(s);
                index += 1;
            }
        }
        out
    }

    fn convert_with(
        path: &std::path::Path,
        out: &std::path::Path,
        hw: Option<f64>,
    ) -> Result<ConvertOutputs> {
        std::fs::create_dir_all(out).unwrap();
        run(ConvertParams {
            mzml: path.to_str().unwrap(),
            out_dir: out.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: hw,
        })
    }

    #[test]
    fn isolation_bounds_reads_offsets_targets_and_their_absence() {
        use mzdata::spectrum::{IsolationWindow as Iw, IsolationWindowState as St};
        assert_eq!(isolation_bounds(None, Some(1.9)), Isolation::AllIon);
        let explicit = Iw::new(500.0, 495.0, 505.0, St::Complete);
        assert_eq!(
            isolation_bounds(Some(&explicit), Some(1.9)),
            Isolation::Window(500.0, 495.0, 505.0),
            "offsets the spectrum carries win over the half-width"
        );
        let t = 394.255_8f32;
        let target = Iw::new(t, 0.0, 0.0, St::Complete);
        assert_eq!(
            isolation_bounds(Some(&target), None),
            Isolation::TargetOnly(t as f64)
        );
        assert_eq!(
            isolation_bounds(Some(&target), Some(1.9)),
            Isolation::Widened(t as f64, (t - 1.9f32) as f64, (t + 1.9f32) as f64)
        );
        let none = Iw::new(0.0, 0.0, 0.0, St::Unknown);
        assert_eq!(isolation_bounds(Some(&none), Some(1.9)), Isolation::AllIon);
        let mse = Iw::new(500.0, 0.0, 0.0, St::NoIsolation);
        assert_eq!(isolation_bounds(Some(&mse), Some(1.9)), Isolation::AllIon);
    }

    #[test]
    fn a_scanning_quadrupole_layout_is_recognised_and_fixed_windows_are_not() {
        let zt: Vec<f64> = (0..15)
            .flat_map(|_| (0..663).map(|b| 394.256 + 0.7614 * b as f64))
            .collect();
        let l = target_layout(&zt);
        assert_eq!(l.distinct, 663);
        assert!((l.median_step - 0.7614).abs() < 1e-3, "{l:?}");
        assert!((l.lo - 394.256).abs() < 1e-9, "{l:?}");
        assert!((l.hi - 898.3028).abs() < 1e-3, "{l:?}");
        assert!(l.is_scanning_quadrupole());
        // 24 fixed 25 m/z windows, many cycles: fixed-window DIA that lost its offsets.
        let fixed: Vec<f64> = (0..400)
            .flat_map(|_| (0..24).map(|w| 412.5 + 25.0 * w as f64))
            .collect();
        assert!(!target_layout(&fixed).is_scanning_quadrupole());
        // 300 narrow 2 m/z windows: steps of 2 m/z are a fixed-window method.
        let narrow: Vec<f64> = (0..30)
            .flat_map(|_| (0..300).map(|w| 381.0 + 2.0 * w as f64))
            .collect();
        assert!(!target_layout(&narrow).is_scanning_quadrupole());
        // One cycle seen: nothing repeats yet.
        let once: Vec<f64> = (0..663).map(|b| 394.256 + 0.7614 * b as f64).collect();
        assert!(!target_layout(&once).is_scanning_quadrupole());
    }

    /// The SCIEX MS Data Converter's ZT Scan DIA layout, targets without offsets, used to be
    /// read as one all-ion window holding every spectrum. It is refused, naming the key, and
    /// leaves no spectra artifact behind.
    #[test]
    fn target_only_spectra_are_refused_naming_the_half_width() {
        let d = tmpdir("ztscan_refused");
        let path = d.join("zt.mzML");
        let spectra = scanning_run(4, 120, None);
        std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
        let out = d.join("out");
        let msg = format!(
            "{:#}",
            convert_with(&path, &out, None).err().expect("refused")
        );
        assert!(msg.contains("no lower or upper offset"), "{msg}");
        assert!(msg.contains("scanning-quadrupole"), "{msg}");
        assert!(msg.contains("120 distinct targets"), "{msg}");
        assert!(msg.contains("convert.isolation_half_width"), "{msg}");
        assert!(!out.join("spectra_ms2.parquet").exists());
        assert!(!out.join("isolation_windows.parquet").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A long target-only run is refused once its layout has been seen, not after the
    /// whole file: 12,000 target-only spectra, refused at the 10,000th.
    #[test]
    fn a_long_target_only_run_is_refused_early() {
        let d = tmpdir("ztscan_early");
        let path = d.join("zt.mzML");
        let spectra = scanning_run(20, 600, None);
        std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
        let msg = format!(
            "{:#}",
            convert_with(&path, &d.join("out"), None)
                .err()
                .expect("refused")
        );
        assert!(
            msg.contains(&format!("({TARGET_ONLY_SAMPLE} such spectra")),
            "{msg}"
        );
        assert!(msg.contains("600 distinct targets"), "{msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The Thermo decode returns an error of the fold instead of hanging. Its queue was
    /// made outside the reader thread's scope, so an early return left the receiver alive,
    /// the reader blocked on the full queue and the scope waited for it for ever. Fed an
    /// mzML reader here, as the test build has no Thermo reader: 15,025 spectra refused at
    /// the 10,000th target-only one leave more than the queue's four batches unread.
    #[test]
    fn the_thermo_decode_returns_an_error_of_the_fold_instead_of_hanging() {
        let d = tmpdir("thermo_queue");
        let path = d.join("zt.mzML");
        let spectra = scanning_run(25, 600, None);
        std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let dir = d.clone();
        // On its own thread, so a hang fails the test instead of blocking the suite.
        std::thread::spawn(move || {
            let src = dir.join("zt.mzML");
            let src = src.to_str().unwrap();
            let (m1, m2) = (dir.join("ms1.parquet"), dir.join("ms2.parquet"));
            let mut fold =
                Fold::new(m1.to_str().unwrap(), m2.to_str().unwrap(), false).with_source(src);
            let p = ConvertParams {
                mzml: src,
                out_dir: dir.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            };
            let reader = mzdata::MZReader::open_path(src).unwrap();
            let _ = tx.send(drive_thermo(reader, &mut fold, &p));
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the Thermo decode hung after the fold failed");
        let msg = format!("{:#}", res.expect_err("refused"));
        assert!(msg.contains("no lower or upper offset"), "{msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The census of a file read as `mumdia peak-census` reads it (`IsolationCensus`).
    fn census_of(path: &std::path::Path) -> serde_json::Value {
        let reader = mzdata::MZReader::open_path(path).unwrap();
        let mut c = IsolationCensus::default();
        for spec in reader {
            c.record(&spec);
        }
        c.to_json()
    }

    /// The isolation census says what convert would do with a file before a run does it: a
    /// scanning quadrupole's target-only spectra are refused, with their layout, the cycle
    /// time and a half-width of five steps; the same file with offsets needs nothing; a
    /// target-only file of fixed windows is refused with no half-width suggested.
    #[test]
    fn the_isolation_census_recognises_a_scanning_quadrupole_and_suggests_a_half_width() {
        let d = tmpdir("ztscan_census");
        let (bare, explicit, fixed) = (
            d.join("bare.mzML"),
            d.join("explicit.mzML"),
            d.join("fixed.mzML"),
        );
        let a = scanning_run(4, 120, None);
        let b = scanning_run(4, 120, Some(1.9));
        std::fs::write(&bare, mzml(a.len(), &a)).unwrap();
        std::fs::write(&explicit, mzml(b.len(), &b)).unwrap();
        let c = census_of(&bare);
        assert_eq!(c["ms2_spectra"], 480);
        assert_eq!(c["target_only"], 480);
        assert_eq!(c["with_offsets"], 0);
        assert_eq!(c["convert_refuses"], true);
        assert_eq!(c["scanning_quadrupole"], true);
        assert_eq!(c["layout"]["distinct_targets"], 120);
        let step = c["layout"]["median_step"].as_f64().unwrap();
        assert!((step - 0.7614).abs() < 1e-3, "{c}");
        let cycle = c["layout"]["cycle_s"].as_f64().unwrap();
        assert!((cycle - 1.002).abs() < 1e-3, "{c}");
        assert_eq!(c["suggested_half_width"].as_f64(), Some(1.9));
        assert_eq!(c["suggested_half_width_steps"].as_f64(), Some(2.5));

        let c = census_of(&explicit);
        assert_eq!(c["with_offsets"], 480);
        assert_eq!(c["target_only"], 0);
        assert_eq!(c["convert_refuses"], false);
        assert_eq!(c["scanning_quadrupole"], false);
        assert!(
            c["layout"].is_null() && c["suggested_half_width"].is_null(),
            "{c}"
        );

        // 24 fixed windows 25 m/z apart that lost their offsets: refused, nothing suggested.
        let mut f = Vec::new();
        let mut index = 0usize;
        for cyc in 0..6 {
            let rt = format!("{:.6}", 0.05 * cyc as f64);
            for w in 0..24 {
                let t = 412.5 + 25.0 * w as f64;
                let iso = format!(
                    r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
                );
                f.push(
                    spectrum(index, 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                        .replace(FIXED_ISOLATION, &iso),
                );
                index += 1;
            }
        }
        std::fs::write(&fixed, mzml(f.len(), &f)).unwrap();
        let c = census_of(&fixed);
        assert_eq!(c["convert_refuses"], true);
        assert_eq!(c["scanning_quadrupole"], false);
        assert_eq!(c["layout"]["distinct_targets"], 24);
        assert!(c["suggested_half_width"].is_null(), "{c}");

        // The head census a search detects ZT Scan input with (metadata only, streamed, no
        // index) decides exactly as the full reader's census does.
        for (path, ms2) in [(&bare, 480), (&explicit, 64), (&fixed, 144)] {
            let head = census_of_head(path.to_str().unwrap(), 10_000, 64);
            let mut full = census_of(path);
            let mut fast = head.to_json();
            assert_eq!(fast["ms2_spectra"], ms2, "{fast}");
            // A file that states its windows is settled after 64 MS2 spectra.
            for c in [&mut full, &mut fast] {
                for k in ["ms2_spectra", "with_offsets"] {
                    c.as_object_mut().unwrap().remove(k);
                }
            }
            assert_eq!(fast, full, "{}", path.display());
        }
        let zt = census_of_head(bare.to_str().unwrap(), 10_000, 64).decision();
        assert!(zt.convert_refuses && zt.scanning_quadrupole);
        assert_eq!(zt.suggested_half_width, Some(1.9));
        assert_eq!(zt.positions, 120);
        assert!(
            (zt.lowest_target.unwrap() - 394.2558).abs() < 1e-3,
            "{zt:?}"
        );
        let refusal = census_of_head(fixed.to_str().unwrap(), 10_000, 64).refusal("fixed.mzML");
        assert!(format!("{refusal}").contains("no lower or upper offset"));
        // A file that cannot be read gives an empty census, which refuses nothing.
        let none = census_of_head(d.join("absent.mzML").to_str().unwrap(), 10_000, 64);
        assert!(!none.decision().convert_refuses && none.decision().ms2_spectra == 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The gate of the ZT Scan analysis (`ztscan::detect`): a scanning quadrupole that names
    /// its targets only is a ZT Scan run, the same file with offsets and a fixed-window file
    /// are not; a search is all, none or some of them, the half-width is the census's, and a
    /// target-only file of fixed windows or two ZT Scan methods in one search are refused
    /// unless the configuration sets the half-width.
    #[test]
    fn the_ztscan_gate_is_the_isolation_census() {
        use crate::ztscan::{detect, probe, InputKind};
        use mumdia_core::config::ZtScanInputs;
        let d = tmpdir("ztscan_gate");
        let write = |name: &str, spectra: Vec<String>| {
            let p = d.join(name);
            std::fs::write(&p, mzml(spectra.len(), &spectra)).unwrap();
            p.to_str().unwrap().to_string()
        };
        let zt = write("zt.mzML", scanning_run(4, 120, None));
        let zt2 = write("zt2.mzML", scanning_run(3, 120, None));
        let windows = write("windows.mzML", scanning_run(4, 120, Some(1.9)));
        let mut f = Vec::new();
        for cyc in 0..6 {
            let rt = format!("{:.6}", 0.05 * cyc as f64);
            for w in 0..24 {
                let t = 412.5 + 25.0 * w as f64;
                let iso = format!(
                    r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
                );
                f.push(
                    spectrum(f.len(), 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                        .replace(FIXED_ISOLATION, &iso),
                );
            }
        }
        let fixed = write("fixed.mzML", f);
        match probe(&zt).kind {
            InputKind::ZtScan(l) => {
                assert_eq!((l.half_width, l.positions), (1.9, 120));
            }
            k => panic!("{k:?}"),
        }
        assert_eq!(probe(&windows).kind, InputKind::Other);
        assert_eq!(probe(&fixed).kind, InputKind::TargetOnly);
        let inputs = |paths: &[&String], set: bool| {
            let v: Vec<String> = paths.iter().map(|p| p.to_string()).collect();
            detect(&v, set).map(|d| d.inputs)
        };
        let all = ZtScanInputs::All { half_width: 1.9 };
        assert_eq!(inputs(&[&zt, &zt2], false).unwrap(), all);
        assert_eq!(inputs(&[&windows], false).unwrap(), ZtScanInputs::None);
        assert_eq!(
            inputs(&[&zt, &windows], false).unwrap(),
            ZtScanInputs::Mixed {
                half_width: 1.9,
                zt: 1,
                total: 2
            }
        );
        let e = inputs(&[&fixed], false).unwrap_err().to_string();
        assert!(e.contains("no lower or upper offset"), "{e}");
        assert_eq!(inputs(&[&fixed], true).unwrap(), ZtScanInputs::None);
        // A second method (a coarser sweep) in the same search.
        let mut wide = Vec::new();
        for c in 0..4 {
            let rt = format!("{:.6}", 0.0167 * c as f64);
            for b in 0..120 {
                let t = 400.0 + 1.2 * b as f64;
                let iso = format!(
                    r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
                );
                wide.push(
                    spectrum(wide.len(), 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                        .replace(FIXED_ISOLATION, &iso),
                );
            }
        }
        let wide = write("wide.mzML", wide);
        let e = inputs(&[&zt, &wide], false).unwrap_err().to_string();
        assert!(e.contains("different Q1"), "{e}");
        assert!(inputs(&[&zt, &wide], true).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `convert.isolation_half_width = h` on a target-only file writes exactly what the same
    /// file with explicit offsets of `h` writes: the MS1 spectra, the isolation windows and
    /// the scan map byte for byte, and the same MS2 columns, to which it adds the Q1 sweep
    /// (spectra_ms2 v3). Offsets a file carries win over the key, and such a file is written
    /// byte for byte as without it.
    #[test]
    fn the_half_width_reproduces_explicit_offsets() {
        let d = tmpdir("ztscan_hw");
        let (bare, explicit) = (d.join("bare.mzML"), d.join("explicit.mzML"));
        let a = scanning_run(3, 50, None);
        let b = scanning_run(3, 50, Some(1.9));
        std::fs::write(&bare, mzml(a.len(), &a)).unwrap();
        std::fs::write(&explicit, mzml(b.len(), &b)).unwrap();
        let o_bare = convert_with(&bare, &d.join("bare"), Some(1.9)).unwrap();
        let o_explicit = convert_with(&explicit, &d.join("explicit"), None).unwrap();
        let o_both = convert_with(&explicit, &d.join("both"), Some(5.0)).unwrap();
        for (x, y, z) in [
            (&o_bare.ms1, &o_explicit.ms1, &o_both.ms1),
            (
                &o_bare.isolation_windows,
                &o_explicit.isolation_windows,
                &o_both.isolation_windows,
            ),
            (
                &o_bare.ms2_to_ms1,
                &o_explicit.ms2_to_ms1,
                &o_both.ms2_to_ms1,
            ),
        ] {
            let bx = std::fs::read(x).unwrap();
            assert_eq!(bx, std::fs::read(y).unwrap(), "{x}");
            assert_eq!(bx, std::fs::read(z).unwrap(), "{z}");
        }
        // MS2: the file with offsets is v1 whatever the key; the widened one is v3, the same
        // v1 columns plus the sweep.
        assert_eq!(
            std::fs::read(&o_explicit.ms2).unwrap(),
            std::fs::read(&o_both.ms2).unwrap()
        );
        assert_eq!(o_explicit.schemas.ms2, ("spectra_ms2", 1));
        assert_eq!(o_both.schemas.ms2, ("spectra_ms2", 1));
        assert_eq!(o_bare.schemas.ms2, ("spectra_ms2", 3));
        let (tb, te) = (
            mumdia_io::table::TableFile::open(&o_bare.ms2).unwrap(),
            mumdia_io::table::TableFile::open(&o_explicit.ms2).unwrap(),
        );
        for c in [
            "window_target",
            "window_lower",
            "window_upper",
            "rt_seconds",
        ] {
            assert_eq!(tb.f64(c).unwrap(), te.f64(c).unwrap(), "{c}");
        }
        assert_eq!(tb.u32("scan_index").unwrap(), te.u32("scan_index").unwrap());
        assert_eq!(tb.list_f32("mz").unwrap(), te.list_f32("mz").unwrap());
        assert_eq!(
            mumdia_io::table::column_names(&o_explicit.ms2)
                .unwrap()
                .len()
                + 2,
            mumdia_io::table::column_names(&o_bare.ms2).unwrap().len()
        );
        assert_eq!(
            crate::spectra::load_ms2(&o_bare.ms2).unwrap().len(),
            crate::spectra::load_ms2(&o_explicit.ms2).unwrap().len()
        );
        let t = mumdia_io::table::TableFile::open(&o_bare.isolation_windows).unwrap();
        let (lo, hi) = (t.f64("lower").unwrap(), t.f64("upper").unwrap());
        assert_eq!(lo.len(), 50);
        for (l, h) in lo.iter().zip(&hi) {
            assert!((h - l - 3.8).abs() < 1e-3, "{l} {h}");
        }
        // The key is in the report of the conversion that used it, and only there.
        let params = |o: &ConvertOutputs| -> serde_json::Value {
            let text = std::fs::read_to_string(format!("{}.report.json", o.ms2)).unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()["params"].clone()
        };
        assert_eq!(
            params(&o_bare)["isolation_half_width"],
            serde_json::json!(1.9)
        );
        assert!(params(&o_explicit).get("isolation_half_width").is_none());
        assert_eq!(
            params(&o_bare)["q1_sweep"],
            serde_json::json!({"cycles": 3, "max_steps": 50})
        );
        assert!(params(&o_both).get("q1_sweep").is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The sweep spectra_ms2 v3 records: a cycle per sweep and the step in acquisition
    /// order, read back by `spectra::load_q1_sweep`; a v1 table has none. A cycle cut short
    /// (the end of a run) keeps its steps.
    #[test]
    fn the_q1_sweep_is_recorded_per_spectrum() {
        let d = tmpdir("ztscan_sweep");
        let path = d.join("zt.mzML");
        let mut spectra = scanning_run(3, 60, None);
        // The last cycle ends after 20 bins.
        spectra.truncate(2 * 61 + 1 + 20);
        std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
        let o = convert_with(&path, &d.join("out"), Some(1.9)).unwrap();
        let sw = crate::spectra::load_q1_sweep(&o.ms2)
            .unwrap()
            .expect("v3 records the sweep");
        assert_eq!(sw.cycle.len(), 2 * 60 + 20);
        for (i, (&c, &k)) in sw.cycle.iter().zip(&sw.step).enumerate() {
            assert_eq!((c as usize, k as usize), (i / 60, i % 60), "row {i}");
        }
        // scan_index counts the MS1 spectra too: cycle c, step k is spectrum 61 c + 1 + k.
        for (i, &si) in sw.scan_index.iter().enumerate() {
            assert_eq!(si as usize, 61 * (i / 60) + 1 + i % 60);
        }
        let scans = crate::spectra::load_ms2(&o.ms2).unwrap();
        assert_eq!(scans.len(), sw.cycle.len());
        // The window as read: the target and +-1.9 around it.
        let t: f32 = "394.25579223504104".parse().unwrap();
        assert_eq!(scans[0].window.target_mz, t as f64);
        assert_eq!(scans[0].window.lower_mz, (t - 1.9f32) as f64);
        let v1 = convert_with(
            &{
                let p = d.join("explicit.mzML");
                let b = scanning_run(2, 60, Some(1.9));
                std::fs::write(&p, mzml(b.len(), &b)).unwrap();
                p
            },
            &d.join("v1"),
            None,
        )
        .unwrap();
        assert!(crate::spectra::load_q1_sweep(&v1.ms2).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_sweep_starts_a_cycle_where_the_target_falls_back() {
        let mut q = Q1Sweep::default();
        assert!(q.decide(true));
        assert!(q.decide(false), "decided on the first spectrum");
        let got: Vec<(u32, u32)> = [400.0, 401.0, 402.0, 400.0, 401.0, 401.0, 402.0]
            .into_iter()
            .map(|t| q.next(t))
            .collect();
        assert_eq!(
            got,
            vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1)]
        );
        assert_eq!((q.cycles(), q.max_steps), (3, 3));
        let mut off = Q1Sweep::default();
        assert!(!off.decide(false));
        assert!(!off.decide(true));
        assert!(!off.on());
    }

    /// Every MS2 spectrum naming the SAME target and no offsets is what an all-ion
    /// acquisition that records a nominal target looks like: read as before, one all-ion
    /// window.
    #[test]
    fn a_single_target_without_offsets_stays_all_ion() {
        let d = tmpdir("ztscan_single");
        let path = d.join("aif.mzML");
        let target_only = r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#;
        let spectra: Vec<String> = four_spectra(["0.10", "0.11", "0.20", "0.21"])
            .into_iter()
            .map(|s| s.replace(FIXED_ISOLATION, target_only))
            .collect();
        std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
        let o = convert_with(&path, &d.join("out"), None).unwrap();
        let t = mumdia_io::table::TableFile::open(&o.isolation_windows).unwrap();
        assert_eq!(t.f64("lower").unwrap(), vec![ALL_ION_WINDOW.1]);
        assert_eq!(t.f64("upper").unwrap(), vec![ALL_ION_WINDOW.2]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
