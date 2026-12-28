//! Stage 0 `mumdia convert`: read an mzML run, or a timsTOF diaPASEF `.d` natively
//! (`tdf`), into the normalized spectra artifact set (docs/04_convert.md). mzML input is
//! 3D and writes the v1 artifacts, without ion-mobility columns. A diaPASEF `.d` writes the
//! v2 artifacts, which add the per-peak 1/K0 and the window 1/K0 bounds (docs/35_diapasef.md).
//! Profile mzML spectra are centroided (simple local-maxima) so downstream matching sees
//! discrete peaks.

pub(crate) mod ms1_denoise;
mod q1_profile;
mod tdf;
pub(crate) mod tims_frames;
pub use q1_profile::Q1Profile;
#[cfg(test)]
pub(crate) use tdf::tests as tdf_tests;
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
/// Returns `None` when the input is kept unchanged (fewer than 3 points or no maxima).
fn centroid(mz: &[f64], inten: &[f32]) -> Option<(Vec<f64>, Vec<f32>)> {
    // `.min()`, not `mz.len()`. The two arrays are decoded independently from the file
    // and either decode is allowed to fail (`unwrap_or_default` in `peaks_of`), while
    // mzdata never checks `defaultArrayLength` on read. So a profile spectrum with at
    // least 3 m/z values and a shorter or undecodable intensity array indexed
    // `inten[i + 1]` out of bounds and panicked on the first iteration. Checked Rust, so
    // the outcome was always a panic rather than an out-of-bounds read; still a crash on
    // a plain `mumdia convert` of a damaged file. `spectra.rs:68` already had this guard.
    let n = mz.len().min(inten.len());
    if n < 3 {
        return None;
    }
    let max_i = inten.iter().cloned().fold(0.0f32, f32::max);
    let floor = max_i * 1e-4;
    let mut out_mz = Vec::with_capacity(n / 8);
    let mut out_in = Vec::with_capacity(n / 8);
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
        None
    } else {
        Some((out_mz, out_in))
    }
}

/// Extract (m/z, intensity) as centroided, m/z-sorted, non-zero peaks, capped
/// to `top_n` most intense (0 = no cap).
fn peaks_of<S: SpectrumLike>(spec: &S, top_n: usize) -> (Vec<f32>, Vec<f32>, usize) {
    use std::borrow::Cow;
    let (mz_cow, in_cow): (Cow<'_, [f64]>, Cow<'_, [f32]>) = match spec.raw_arrays() {
        Some(arrays) => (
            arrays.mzs().unwrap_or(Cow::Borrowed(&[])),
            arrays.intensities().unwrap_or(Cow::Borrowed(&[])),
        ),
        None => (Cow::Borrowed(&[]), Cow::Borrowed(&[])),
    };
    let k = mz_cow.len().min(in_cow.len());
    // A reader that centroids on read (a Thermo `.raw` under `convert.thermo_native`) hands
    // over a centroid list and no signal arrays. An mzML spectrum always carries its arrays,
    // so this changes nothing there.
    let (mz_cow, in_cow): (Cow<'_, [f64]>, Cow<'_, [f32]>) = if k == 0 {
        if let mzdata::spectrum::RefPeakDataLevel::Centroid(peaks) = spec.peaks() {
            let mut m = Vec::with_capacity(peaks.len());
            let mut it = Vec::with_capacity(peaks.len());
            for p in peaks.iter() {
                m.push(p.mz());
                it.push(p.intensity());
            }
            (Cow::Owned(m), Cow::Owned(it))
        } else {
            (Cow::Borrowed(&[]), Cow::Borrowed(&[]))
        }
    } else {
        (mz_cow, in_cow)
    };
    let k = mz_cow.len().min(in_cow.len());
    let (mz_cow, in_cow) = if spec.signal_continuity() == SignalContinuity::Profile {
        match centroid(&mz_cow[..k], &in_cow[..k]) {
            Some((cm, ci)) => (Cow::Owned(cm), Cow::Owned(ci)),
            None => (mz_cow, in_cow),
        }
    } else {
        (mz_cow, in_cow)
    };
    let k = mz_cow.len().min(in_cow.len());
    filter_cap_peaks(&mz_cow[..k], &in_cow[..k], top_n)
}

/// Filter zero/negative/non-finite/overflowing peaks, sort by m/z (with a single-pass
/// sorted fast path for `top_n == 0`), and optionally keep the `top_n` most intense.
fn filter_cap_peaks(mz: &[f64], inten: &[f32], top_n: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let k = mz.len().min(inten.len());
    if top_n == 0 {
        let mut out_mz = Vec::with_capacity(k);
        let mut out_in = Vec::with_capacity(k);
        let mut damaged = 0usize;
        let mut sorted = true;
        let mut prev = f64::NEG_INFINITY;
        for (&m, &i) in mz[..k].iter().zip(&inten[..k]) {
            let mf = m as f32;
            if !(m.is_finite() && i.is_finite() && mf.is_finite() && m >= 0.0) {
                damaged += 1;
                continue;
            }
            if i > 0.0 {
                if m.total_cmp(&prev).is_lt() {
                    sorted = false;
                }
                prev = m;
                out_mz.push(mf);
                out_in.push(i);
            }
        }
        if sorted {
            // Release gross excess only on heavily zero-padded / profile spectra.
            if out_mz.len() * 4 < k && k > 1024 {
                out_mz.shrink_to_fit();
                out_in.shrink_to_fit();
            }
            return (out_mz, out_in, damaged);
        }
        // Unsorted fallback: re-scan in `f64` (NOT `out_mz` in `f32`) so two distinct
        // `f64` m/z values that round to the same `f32` sort in exact original `f64` order.
        drop(out_mz);
        drop(out_in);
        let mut pairs: Vec<(f64, f32)> = Vec::with_capacity(k);
        damaged = 0;
        for (&m, &i) in mz[..k].iter().zip(&inten[..k]) {
            let mf = m as f32;
            if !(m.is_finite() && i.is_finite() && mf.is_finite() && m >= 0.0) {
                damaged += 1;
                continue;
            }
            if i > 0.0 {
                pairs.push((m, i));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let out_mz = pairs.iter().map(|&(m, _)| m as f32).collect();
        let out_in = pairs.iter().map(|&(_, i)| i).collect();
        return (out_mz, out_in, damaged);
    }

    // `top_n > 0`: collect usable `(f64, f32)` pairs once, select via O(P + K log K), sort by m/z.
    let mut pairs: Vec<(f64, f32)> = Vec::with_capacity(k);
    let mut damaged = 0usize;
    for (&m, &i) in mz[..k].iter().zip(&inten[..k]) {
        let mf = m as f32;
        if !(m.is_finite() && i.is_finite() && mf.is_finite() && m >= 0.0) {
            damaged += 1;
            continue;
        }
        if i > 0.0 {
            pairs.push((m, i));
        }
    }
    let pairs = cap_by_mz(pairs, top_n);
    let out_mz = pairs.iter().map(|&(m, _)| m as f32).collect();
    let out_in = pairs.iter().map(|&(_, i)| i).collect();
    (out_mz, out_in, damaged)
}

/// The peaks of a decoded list that are kept, in its order, and the number of damaged ones
/// among those dropped (see [`peaks_of`]).
#[cfg(test)]
fn usable_pairs(mz: Vec<f64>, inten: Vec<f32>) -> (Vec<(f64, f32)>, usize) {
    let mut damaged = 0usize;
    let pairs = mz
        .into_iter()
        .zip(inten)
        .filter(|(m, i)| {
            if !(m.is_finite() && i.is_finite() && (*m as f32).is_finite() && *m >= 0.0) {
                damaged += 1;
                return false;
            }
            *i > 0.0
        })
        .collect();
    (pairs, damaged)
}

/// The mzML peak cap: the `top_n` most intense of finite `(m/z, intensity)` pairs (0 = all),
/// sorted by m/z.
fn cap_by_mz(mut pairs: Vec<(f64, f32)>, top_n: usize) -> Vec<(f64, f32)> {
    if top_n > 0 && pairs.len() > top_n {
        // The kept peaks stay in the selection's order (intensity descending, the lower
        // index on ties) until the stable m/z sort below, so peaks of equal m/z keep the
        // order the cap left them in.
        pairs = top_n_by_intensity_key(|i| pairs[i].1, pairs.len(), top_n)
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
/// total order" check that `sort_by` has had since Rust 1.81. Breaking ties by index
/// gives a strict total order, so `select_nth_unstable_by` + `sort_unstable_by` matches
/// a stable sort and truncate identically in `O(P + K log K)`.
fn top_n_by_intensity(inten: &[f32], top: usize) -> Vec<usize> {
    top_n_by_intensity_key(|i| inten[i], inten.len(), top)
}

fn top_n_by_intensity_key<F>(intensity_at: F, len: usize, top: usize) -> Vec<usize>
where
    F: Fn(usize) -> f32,
{
    if top == 0 || len == 0 {
        return Vec::new();
    }
    if len <= u32::MAX as usize {
        let mut idx: Vec<u32> = (0..len as u32).collect();
        let cmp = |a: &u32, b: &u32| {
            intensity_at(*b as usize)
                .total_cmp(&intensity_at(*a as usize))
                .then(a.cmp(b))
        };
        if len > top {
            idx.select_nth_unstable_by(top - 1, cmp);
            idx.truncate(top);
        }
        idx.sort_unstable_by(cmp);
        return idx.into_iter().map(|i| i as usize).collect();
    }
    let mut idx: Vec<usize> = (0..len).collect();
    let cmp = |a: &usize, b: &usize| intensity_at(*b).total_cmp(&intensity_at(*a)).then(a.cmp(b));
    if len > top {
        idx.select_nth_unstable_by(top - 1, cmp);
        idx.truncate(top);
    }
    idx.sort_unstable_by(cmp);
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
        Self::for_conversion(has_im, false)
    }

    /// [`ConvertSchemas::for_source`], with spectra_ms2 v3 when the conversion recorded the
    /// Q1 sweep of a scanning quadrupole (`q1`).
    pub fn for_conversion(has_im: bool, q1: bool) -> ConvertSchemas {
        ConvertSchemas {
            ms1: artifact::spectra_ms1(has_im),
            ms2: artifact::spectra_ms2_q1(has_im, q1),
            isolation_windows: artifact::isolation_windows(has_im),
            ms2_to_ms1: artifact::MS2_TO_MS1,
        }
    }
}

/// MS2 spectra per flushed chunk and per parquet row group. The peak columns are
/// `LargeListF32`: a 32-bit arrow list offset saturates above 2^31-1 values, and the
/// readers accept either width.
///
/// MS2 scans at ~2,000 peaks are ~8 MB per list column per chunk before compression, so
/// the conversion's resident set is a few tens of MB regardless of run length.
const SPECTRA_CHUNK: usize = 2048;

/// MS1 spectra per flushed chunk and per parquet row group (ZTS-02).
///
/// MS1 scans routinely carry 10x-100x more peaks than MS2 scans (tens to hundreds of
/// thousands of peaks each on timsTOF diaPASEF, Orbitrap Astral, and ZT Scan DIA). Flushing
/// every 64 scans bounds `Ms1Chunk`, the Arrow `LargeListBuilder` buffer, and the Parquet
/// row-group buffer to tens of MB while giving `spectra::load_ms1` many row groups for
/// parallel decoding.
const MS1_SPECTRA_CHUNK: usize = 64;

/// Flat Arrow-ready `LargeList<Float32>` accumulator (`ZTS-08`).
/// Always holds `offsets.len() == nrows + 1` with `offsets[0] == 0`.
struct FlatF32Lists {
    offsets: Vec<i64>,
    values: Vec<f32>,
}

impl Default for FlatF32Lists {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl FlatF32Lists {
    #[inline]
    fn push_slice(&mut self, slice: &[f32]) {
        self.values.extend_from_slice(slice);
        self.offsets.push(self.values.len() as i64);
    }

    /// Drain into `Col::LargeListF32Flat`, resetting to a fresh accumulator.
    /// Pass `next_rows > 0` / `pre_size_vals = true` on mid-stream flushes to avoid
    /// repeated Vec doubling; pass `(0, false)` on final flush to avoid unused allocations.
    fn take_col(&mut self, name: &str, next_rows: usize, pre_size_vals: bool) -> Col {
        let next_vals = if pre_size_vals { self.values.len() } else { 0 };
        let mut next_offs = Vec::with_capacity(next_rows + 1);
        next_offs.push(0);
        let offsets = std::mem::replace(&mut self.offsets, next_offs);
        let values = std::mem::replace(&mut self.values, Vec::with_capacity(next_vals));
        Col::LargeListF32Flat(name.into(), offsets, values)
    }
}

/// Column accumulators for one chunk of MS1 scans. `cols()` drains them into exactly the
/// column set `spectra_ms1.parquet` has always had (v1), plus the per-peak `im` list for a
/// source with ion mobility (v2).
#[derive(Default)]
struct Ms1Chunk {
    idx: Vec<u32>,
    rt: Vec<f64>,
    mz: FlatF32Lists,
    inten: FlatF32Lists,
    im: FlatF32Lists,
}

impl Ms1Chunk {
    /// `has_im` is fixed per run, so every row group has the same columns.
    fn cols(&mut self, has_im: bool) -> Vec<Col> {
        self.cols_with_capacity(has_im, 0, false)
    }

    fn take_chunk(&mut self, has_im: bool) -> Vec<Col> {
        self.cols_with_capacity(has_im, MS1_SPECTRA_CHUNK, true)
    }

    fn cols_with_capacity(
        &mut self,
        has_im: bool,
        next_rows: usize,
        pre_size_vals: bool,
    ) -> Vec<Col> {
        let mut c = vec![
            Col::U32(
                "scan_index".into(),
                std::mem::replace(&mut self.idx, Vec::with_capacity(next_rows)),
            ),
            Col::F64(
                "rt_seconds".into(),
                std::mem::replace(&mut self.rt, Vec::with_capacity(next_rows)),
            ),
            self.mz.take_col("mz", next_rows, pre_size_vals),
            self.inten.take_col("intensity", next_rows, pre_size_vals),
        ];
        if has_im {
            c.push(self.im.take_col("im", next_rows, pre_size_vals));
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
    mz: FlatF32Lists,
    inten: FlatF32Lists,
    im: FlatF32Lists,
    /// The Q1 sweep of v3 ([`Q1Sweep`]), filled only while it is recorded.
    q1_cycle: Vec<u32>,
    q1_step: Vec<u32>,
}

impl Ms2Chunk {
    /// The v1 columns, and for a source with ion mobility (`has_im`, fixed per run) the
    /// window 1/K0 bounds and the per-peak `im` list of v2, or under a recorded Q1 sweep
    /// (`q1`, fixed per run) `q1_cycle` and `q1_step`, appended last (v3).
    fn cols(&mut self, has_im: bool, q1: bool) -> Vec<Col> {
        self.cols_with_capacity(has_im, q1, 0, false)
    }

    fn take_chunk(&mut self, has_im: bool, q1: bool) -> Vec<Col> {
        self.cols_with_capacity(has_im, q1, SPECTRA_CHUNK, true)
    }

    fn cols_with_capacity(
        &mut self,
        has_im: bool,
        q1: bool,
        next_rows: usize,
        pre_size_vals: bool,
    ) -> Vec<Col> {
        let im_cap = if has_im { next_rows } else { 0 };
        let q1_cap = if q1 { next_rows } else { 0 };
        let mut c = vec![
            Col::U32(
                "scan_index".into(),
                std::mem::replace(&mut self.idx, Vec::with_capacity(next_rows)),
            ),
            Col::Str(
                "id".into(),
                std::mem::replace(&mut self.id, Vec::with_capacity(next_rows)),
            ),
            Col::F64(
                "rt_seconds".into(),
                std::mem::replace(&mut self.rt, Vec::with_capacity(next_rows)),
            ),
            Col::U32(
                "window_id".into(),
                std::mem::replace(&mut self.win_id, Vec::with_capacity(next_rows)),
            ),
            Col::F64(
                "window_target".into(),
                std::mem::replace(&mut self.wt, Vec::with_capacity(next_rows)),
            ),
            Col::F64(
                "window_lower".into(),
                std::mem::replace(&mut self.wl, Vec::with_capacity(next_rows)),
            ),
            Col::F64(
                "window_upper".into(),
                std::mem::replace(&mut self.wu, Vec::with_capacity(next_rows)),
            ),
            Col::OptF64(
                "precursor_mz".into(),
                std::mem::replace(&mut self.pmz, Vec::with_capacity(next_rows)),
            ),
            Col::OptI32(
                "precursor_charge".into(),
                std::mem::replace(&mut self.pz, Vec::with_capacity(next_rows)),
            ),
        ];
        if has_im {
            c.push(Col::OptF32(
                "window_im_lower".into(),
                std::mem::replace(&mut self.im_lo, Vec::with_capacity(im_cap)),
            ));
            c.push(Col::OptF32(
                "window_im_upper".into(),
                std::mem::replace(&mut self.im_hi, Vec::with_capacity(im_cap)),
            ));
        }
        c.push(self.mz.take_col("mz", next_rows, pre_size_vals));
        c.push(self.inten.take_col("intensity", next_rows, pre_size_vals));
        if has_im {
            c.push(self.im.take_col("im", next_rows, pre_size_vals));
        }
        if q1 {
            c.push(Col::U32(
                "q1_cycle".into(),
                std::mem::replace(&mut self.q1_cycle, Vec::with_capacity(q1_cap)),
            ));
            c.push(Col::U32(
                "q1_step".into(),
                std::mem::replace(&mut self.q1_step, Vec::with_capacity(q1_cap)),
            ));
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

/// Unboxed decode result for the mzML and Thermo paths (leaves `Decoded` / `Ms2Row`
/// untouched for `tdf.rs`). Eliminates 1 heap `Box` alloc per MS2 spectrum and saves
/// per-row memory for in-flight chunks.
enum MzmlDecoded {
    BadRt {
        id: String,
        rt_s: f64,
    },
    Ms1 {
        rt_s: f64,
        mz: Vec<f32>,
        inten: Vec<f32>,
        nonfinite_peaks: usize,
    },
    Ms2(Ms2Row),
    Other,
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
/// windows. Spectra that carry offsets keep them, with one exception: a written window of
/// at most [`OFFSET_BIN_MAX_STEPS`] steps, taking `half_width` as
/// [`SCANNING_HALF_WIDTH_STEPS`] steps (0.6 of the half-width, under a third of the window
/// the key asks for), is not an isolation window but one bin of a scanning quadrupole's
/// sweep, which is how ProteoWizard msconvert writes a ZT Scan DIA run (offsets of half the
/// step between targets), and is widened around its target like a target without offsets.
fn isolation_bounds(
    iw: Option<&mzdata::spectrum::IsolationWindow>,
    half_width: Option<f64>,
) -> Isolation {
    let Some(w) = iw else {
        return Isolation::AllIon;
    };
    let sweep_bin = half_width
        .map(|h| h * OFFSET_BIN_MAX_STEPS / SCANNING_HALF_WIDTH_STEPS)
        .is_some_and(|bin| w.target > 0.0 && ((w.upper_bound - w.lower_bound) as f64) <= bin);
    let bare = w.lower_bound == 0.0 && w.upper_bound == 0.0;
    if !bare && !sweep_bin {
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
                // No m/z lies below 0; a half-width above the target stops there.
                (w.target - h).max(0.0) as f64,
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
) -> MzmlDecoded {
    let rt_s = spec.start_time() * 60.0; // mzdata returns minutes
    if !rt_s.is_finite() {
        return MzmlDecoded::BadRt {
            id: spec.id().to_string(),
            rt_s,
        };
    }
    match spec.ms_level() {
        1 => {
            let (mz, inten, nonfinite_peaks) = peaks_of(spec, top_ms1);
            MzmlDecoded::Ms1 {
                rt_s,
                mz,
                inten,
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
            MzmlDecoded::Ms2(Ms2Row {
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
                im_lo: None,
                im_hi: None,
                target_only,
                widened,
            })
        }
        _ => MzmlDecoded::Other,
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
        self.is_sweep() && self.median_step < FINE_STEP
    }

    /// The layout of a sweep, whatever its step: many distinct targets, repeating cycle
    /// after cycle. A scanning quadrupole's, and also that of a method of at least 50 stepped
    /// windows; with steps of [`FINE_STEP`] or more the spectra decide which
    /// ([`IsolationCensus::is_scanning`]).
    fn is_sweep(&self) -> bool {
        self.distinct >= q1_profile::MIN_TARGETS && self.median_step > 0.0 && self.repeats >= 2.0
    }
}

/// Steps under this are finer than any stepped isolation window's, so the layout alone says
/// scanning quadrupole (the rule since 0.11); from here up, methods of stepped windows have the
/// same layout (300 abutting windows of 2 m/z) and the measured [`Q1Profile`] decides.
const FINE_STEP: f64 = 1.5;
/// A measured window under this many steps is a stepped one: it overrules a fine layout.
const STEPPED_MAX_WIDTH: f64 = 2.0;
/// A measured window of at least this many steps, and at least [`SLIDING_MIN_EXCESS`] m/z
/// wider than the file states (more than an isotope envelope adds), is a sliding one.
const SLIDING_MIN_WIDTH: f64 = 3.0;
const SLIDING_MIN_EXCESS: f64 = 2.0;
/// The measured widths, in steps, the five-step half-width ([`SCANNING_HALF_WIDTH_STEPS`]) is
/// suggested for: every method measured so far isolates five steps and measures 5.4 to 6.8.
const FIVE_STEP_WIDTHS: (f64, f64) = (4.0, 8.5);
/// Complete cycles after which [`census_of_head`] has seen the layout of a file whose
/// spectra state offsets, and targets of one cycle after which it is no sweep.
const HEAD_OFFSET_CYCLES: usize = 8;
/// Spectra with offsets after which their widths are compared with the steps between them.
const WIDE_OFFSETS_AFTER: usize = 64;
const HEAD_MAX_CYCLE_TARGETS: usize = 4_000;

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
/// cycle in steps under 1.5 m/z; in coarser steps, a sweep whose spectra show a sliding
/// window, `IsolationCensus::is_scanning`) and the half-width to suggest
/// ([`SCANNING_HALF_WIDTH_STEPS`] steps). [`IsolationCensus::record`] counts the windows and
/// [`IsolationCensus::sample`] takes the peaks the measured [`Q1Profile`] needs.
#[derive(Default)]
pub struct IsolationCensus {
    ms2: usize,
    with_offsets: usize,
    no_isolation: usize,
    target_only: TargetOnly,
    /// The cycles of target-only MS2 spectra: caps `census_of_head` at `HEAD_OFFSET_CYCLES`.
    target_only_cycles: q1_profile::Cycles,
    /// The spectra that state offsets, sampled like the target-only ones, and the widths of
    /// their written windows: a scanning quadrupole whose converter wrote each sweep bin as
    /// a window of one step ([`IsolationCensus::decision_and_layout`]).
    offset: TargetOnly,
    offset_widths: Vec<f64>,
    /// The cycles of the spectra that state offsets: what ends [`census_of_head`].
    offset_cycles: q1_profile::Cycles,
    /// The first [`WIDE_OFFSETS_AFTER`] spectra with offsets state windows wider than
    /// [`OFFSET_BIN_MAX_STEPS`] of the steps between them: windows, not the bins of a sweep.
    wide_offsets: bool,
    /// The peaks of the first cycles, for the measured [`Q1Profile`]
    /// ([`IsolationCensus::sample`]).
    q1: q1_profile::Sampler,
    /// `(target, retention time in s)` of the sampled spectra (target-only, or with
    /// offsets in a file without target-only spectra), for the cycle time.
    timed: Vec<(f64, f64)>,
}

/// A written window at most this many steps of the sweep wide is a bin of the sweep, not the
/// window the quadrupole transmitted (msconvert writes one step; a method's real window is
/// about five).
const OFFSET_BIN_MAX_STEPS: f64 = 1.5;

impl IsolationCensus {
    /// Count one MS2 spectrum (any other level is ignored).
    pub fn record<S: SpectrumLike>(&mut self, spec: &S) {
        if spec.ms_level() != 2 {
            return;
        }
        self.ms2 += 1;
        let iso = isolation_bounds(spec.precursor().map(|pr| &pr.isolation_window), None);
        match iso {
            Isolation::Window(t, lo, hi) | Isolation::Widened(t, lo, hi) => {
                self.with_offsets += 1;
                self.offset.record(spec.id(), t);
                self.offset_cycles.push(t);
                if self.offset.n == WIDE_OFFSETS_AFTER {
                    // The step between spectra in file order is at least the step between
                    // distinct targets, so a window wider than this is wider than the bins
                    // of any sweep the targets could turn out to be.
                    let mut steps: Vec<f64> = self
                        .offset
                        .sample
                        .windows(2)
                        .map(|w| (w[1] - w[0]).abs())
                        .collect();
                    steps.sort_by(f64::total_cmp);
                    let step = steps.get(steps.len() / 2).copied().unwrap_or(0.0);
                    self.wide_offsets = self.offset_width() > OFFSET_BIN_MAX_STEPS * step;
                }
                if self.offset_widths.len() < TARGET_ONLY_SAMPLE {
                    self.offset_widths.push(hi - lo);
                    if self.target_only.n == 0 {
                        self.timed.push((t, spec.start_time() * 60.0));
                    }
                }
            }
            Isolation::AllIon => self.no_isolation += 1,
            Isolation::TargetOnly(t) => {
                if self.target_only.n == 0 {
                    self.timed.clear();
                }
                self.target_only.record(spec.id(), t);
                self.target_only_cycles.push(t);
                if self.timed.len() < TARGET_ONLY_SAMPLE {
                    self.timed.push((t, spec.start_time() * 60.0));
                }
            }
        }
    }

    /// Take the peaks of one MS2 spectrum for the measured [`Q1Profile`] (any other level is
    /// ignored). Only the spectra of the file's first cycles are kept, and none of a file
    /// whose cycle has fewer than 50 targets; [`IsolationCensus::record`] reads no peaks, so
    /// a census read from spectrum metadata alone calls this in a second pass
    /// ([`census_of_head`]).
    pub fn sample<S: SpectrumLike>(&mut self, spec: &S) {
        if spec.ms_level() != 2 || !self.q1.sampling() {
            return;
        }
        let t = match isolation_bounds(spec.precursor().map(|pr| &pr.isolation_window), None) {
            Isolation::Window(t, ..) | Isolation::Widened(t, ..) | Isolation::TargetOnly(t) => t,
            Isolation::AllIon => return,
        };
        match spec.raw_arrays() {
            Some(a) => self.q1.push(
                t,
                &a.mzs().unwrap_or_default(),
                &a.intensities().unwrap_or_default(),
            ),
            None => self.q1.push(t, &[], &[]),
        }
    }

    /// The layout the measured profile is asked about, and the width its spectra state in
    /// m/z (0 for targets alone): the target-only spectra, or the spectra with offsets when
    /// their written windows are at most [`OFFSET_BIN_MAX_STEPS`] steps wide.
    fn sweep(&self) -> Option<(TargetLayout, f64)> {
        if self.target_only.n > 0 {
            return Some((target_layout(&self.target_only.sample), 0.0));
        }
        if self.offset.n == 0 {
            return None;
        }
        let l = target_layout(&self.offset.sample);
        let w = self.offset_width();
        (w <= OFFSET_BIN_MAX_STEPS * l.median_step).then_some((l, w))
    }

    /// The measured profile of `layout` when it is a sweep, with enough fragment peaks to decide.
    fn measured_for(&self, layout: &TargetLayout) -> Option<Q1Profile> {
        if !layout.is_sweep() {
            return None;
        }
        self.q1
            .profile()
            .filter(|p| p.fragments >= q1_profile::MIN_FRAGMENTS)
    }

    /// The head census needs the peaks of the first cycles: the layout is a sweep's.
    fn wants_profile(&self) -> bool {
        self.sweep().is_some_and(|(l, _)| l.is_sweep())
    }

    /// Whether a sweep is a scanning quadrupole's. With steps under [`FINE_STEP`] the layout
    /// says so, unless the spectra show stepped windows; from there up the spectra have to
    /// show a sliding window, wider than the file states by more than an isotope envelope.
    /// Without a measurement (too few fragment peaks at the head of the file) the layout
    /// decides alone, as before: fine sweeps are scanning quadrupoles and coarser ones are
    /// not.
    fn is_scanning(l: &TargetLayout, stated_width: f64, measured: Option<Q1Profile>) -> bool {
        if !l.is_sweep() {
            return false;
        }
        let fine = l.median_step < FINE_STEP;
        match measured {
            Some(p) if fine => p.equivalent_width >= STEPPED_MAX_WIDTH,
            Some(p) => {
                let stated = (stated_width / l.median_step).max(1.0);
                p.equivalent_width >= SLIDING_MIN_WIDTH
                    && (p.equivalent_width - stated) * l.median_step >= SLIDING_MIN_EXCESS
            }
            None => fine,
        }
    }

    /// The five-step half-width holds for this sweep: taken as the method's for a fine one
    /// (the rule since 0.11), and checked against the measured width for a coarser one.
    fn is_five_steps(l: &TargetLayout, measured: Option<Q1Profile>) -> bool {
        l.median_step < FINE_STEP
            || measured.is_some_and(|p| {
                (FIVE_STEP_WIDTHS.0..=FIVE_STEP_WIDTHS.1).contains(&p.equivalent_width)
            })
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

    /// The median written window width of the sampled spectra with offsets, m/z.
    fn offset_width(&self) -> f64 {
        let mut w = self.offset_widths.clone();
        w.sort_by(f64::total_cmp);
        w.get(w.len() / 2).copied().unwrap_or(0.0)
    }

    /// The spectra with offsets could still be the bins of a sweep: none isolates nothing,
    /// the written windows are not wider than the steps between them, and no cycle of fewer
    /// than 50 targets has closed. What keeps [`census_of_head`] reading past the spectra
    /// that settle a file that states its windows.
    fn maybe_offset_sweep(&self) -> bool {
        let c = &self.offset_cycles;
        self.target_only.n == 0
            && self.no_isolation == 0
            && self.offset.n > 0
            && !self.wide_offsets
            && !(c.closed > 0 && c.first_len < q1_profile::MIN_TARGETS)
            && !(c.closed == 0 && c.open_len() > HEAD_MAX_CYCLE_TARGETS)
    }

    /// [`census_of_head`] has read enough cycles of a file whose spectra state offsets.
    fn offset_layout_seen(&self) -> bool {
        self.target_only.n == 0 && self.offset_cycles.closed >= HEAD_OFFSET_CYCLES
    }

    /// Whether a target-only head could still turn out to be a sweep (>= `MIN_TARGETS` cycle).
    fn maybe_target_only_sweep(&self) -> bool {
        let c = &self.target_only_cycles;
        self.target_only.n > 0
            && !(c.closed > 0 && c.first_len < q1_profile::MIN_TARGETS)
            && !(c.closed == 0 && c.open_len() > HEAD_MAX_CYCLE_TARGETS)
    }

    /// `census_of_head` has read enough cycles of a target-only file.
    /// Requires `first_len >= 2` so a constant-target preamble (all-ion nominal target)
    /// does not stop early at scan 9 before real differing targets appear.
    fn target_only_layout_seen(&self) -> bool {
        let c = &self.target_only_cycles;
        self.target_only.n > 0 && c.first_len >= 2 && c.closed >= HEAD_OFFSET_CYCLES
    }

    fn decision_and_layout(&self) -> (IsolationDecision, Option<TargetLayout>) {
        let t = &self.target_only;
        let refused = t.differ;
        let sweep = self.sweep();
        let measured = sweep.as_ref().and_then(|(l, _)| self.measured_for(l));
        let bins = if t.n == 0 {
            sweep
                .as_ref()
                .filter(|(l, w)| {
                    Self::is_scanning(l, *w, measured) && Self::is_five_steps(l, measured)
                })
                .map(|(l, _)| l.clone())
        } else {
            None
        };
        let offset_bins = bins.is_some();
        let layout = bins.or_else(|| {
            if t.n > 0 {
                sweep.as_ref().map(|(l, _)| l.clone())
            } else {
                None
            }
        });
        let scanning = offset_bins
            || (t.n > 0
                && layout
                    .as_ref()
                    .is_some_and(|l| Self::is_scanning(l, 0.0, measured)));
        // Rounded to 0.05 m/z: the suggestion is a method's half-width, not a fit.
        let suggested_half_width = layout
            .as_ref()
            .filter(|l| scanning && (refused || offset_bins) && Self::is_five_steps(l, measured))
            .map(|l| (SCANNING_HALF_WIDTH_STEPS * l.median_step * 20.0).round() / 20.0);
        let unmeasured = sweep
            .as_ref()
            .filter(|(l, _)| l.is_sweep() && l.median_step >= FINE_STEP && measured.is_none())
            .map(|(l, _)| (l.distinct, l.lo, l.hi, l.median_step));
        (
            IsolationDecision {
                ms2_spectra: self.ms2,
                target_only: t.n,
                convert_refuses: refused,
                offset_bins,
                scanning_quadrupole: scanning,
                suggested_half_width,
                positions: layout.as_ref().map_or(0, |l| l.distinct),
                lowest_target: layout.as_ref().map(|l| l.lo),
                highest_target: layout.as_ref().map(|l| l.hi),
                median_step: layout.as_ref().map(|l| l.median_step),
                q1_profile: measured,
                unmeasured_sweep: unmeasured,
            },
            layout,
        )
    }

    /// What the census decides, typed: the fields of its JSON a search acts on
    /// (`mumdia::ztscan`).
    pub fn decision(&self) -> IsolationDecision {
        self.decision_and_layout().0
    }

    /// The error `convert` refuses this file with, for a census that refuses it
    /// ([`IsolationDecision::convert_refuses`]).
    pub fn refusal(&self, path: &str) -> anyhow::Error {
        target_only_refusal(path, &self.target_only)
    }

    /// The census as JSON (the `isolation` block of `mumdia peak-census`).
    pub fn to_json(&self) -> serde_json::Value {
        let t = &self.target_only;
        let (d, sampled) = self.decision_and_layout();
        let layout = if let Some(l) = sampled {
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
            "offset_bins": d.offset_bins,
            "layout": layout,
            "scanning_quadrupole": d.scanning_quadrupole,
            "suggested_half_width": d.suggested_half_width,
            "suggested_half_width_steps": d.suggested_half_width.map(|_| SCANNING_HALF_WIDTH_STEPS),
            "q1_profile": d.q1_profile.map(|p| json!({
                "equivalent_width_steps": p.equivalent_width,
                "fragment_peaks": p.fragments,
                "cycles": p.cycles,
            })),
            "unmeasured_sweep": d.unmeasured_sweep.is_some(),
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
    /// The spectra state offsets that are the bins of a scanning quadrupole's sweep, one
    /// step wide, not its windows (msconvert's ZT Scan DIA output): read by `convert`, and a
    /// ZT Scan run to a search.
    pub offset_bins: bool,
    /// The sampled spectra are a scanning quadrupole's: at least 50 distinct targets
    /// repeating cycle after cycle, in steps under 1.5 m/z or with a measured Q1 profile
    /// several steps wide.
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
    /// The Q1 profile measured on the first cycles of a file whose layout is a sweep's
    /// (`None` for any other file, and for a sweep with too few fragment peaks to decide).
    pub q1_profile: Option<Q1Profile>,
    /// `(positions, lowest target, highest target, median step)` of a sweep too coarse for
    /// its layout to decide (steps of 1.5 m/z or more) that could not be measured.
    pub unmeasured_sweep: Option<(usize, f64, f64, f64)>,
}

/// The [`IsolationCensus`] of the head of an mzML, read as cheaply as it can be: spectrum
/// metadata only (no peak array is decoded), streamed from the start of the file without its
/// offset index, at most `max_spectra` spectra (MS1 included, as `--max-spectra` counts them),
/// and no further than `plain_ms2` MS2 spectra when none of those names a target without
/// offsets and they cannot be the bins of a sweep, which settles a file that states its
/// windows; a file whose spectra state offsets is read for `HEAD_OFFSET_CYCLES` cycles at
/// most. When the layout is a sweep's, the peaks of its first cycles are read in a second
/// pass for the measured [`Q1Profile`]. A file that cannot be opened or parsed gives an empty
/// census: `convert` reports it when it reads the file.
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
    let start_pos = reader.stream_position().ok();
    let start_state = reader.state;
    let mut read = 0usize;
    let mut need_profile_rewind = false;
    while read < max_spectra {
        let Some(spec) = reader.read_next() else {
            break;
        };
        read += 1;
        census.record(&spec);
        if census.ms2 >= plain_ms2 {
            if census.target_only.n == 0 && !census.maybe_offset_sweep() {
                break;
            }
            if census.maybe_target_only_sweep() || census.maybe_offset_sweep() {
                need_profile_rewind = true;
                break;
            }
        }
        if census.offset_layout_seen() || census.target_only_layout_seen() {
            break;
        }
    }
    // Fallback if caller passed `plain_ms2 > 2 * MIN_TARGETS` and loop exited before `plain_ms2`.
    if !need_profile_rewind && census.wants_profile() {
        need_profile_rewind = true;
    }
    if need_profile_rewind {
        let can_rewind =
            start_pos.filter(|_| start_state == mzdata::io::mzml::MzMLParserState::SpectrumList);
        let rewind_ok = if let Some(pos) = can_rewind {
            reader.seek(SeekFrom::Start(pos)).is_ok()
        } else {
            false
        };
        if rewind_ok {
            reader.state = start_state;
            reader.set_detail_level(DetailLevel::Lazy);
        } else {
            let Ok(file) = std::fs::File::open(path) else {
                census.q1.discard();
                return census;
            };
            reader = MzMLReaderType::<std::fs::File>::with_buffer_capacity_and_detail_level(
                file,
                READER_BUFFER_BYTES,
                DetailLevel::Lazy,
            );
        }
        census = IsolationCensus::default();
        read = 0;
        while read < max_spectra {
            let Some(spec) = reader.read_next() else {
                break;
            };
            read += 1;
            census.record(&spec);
            if census.q1.sampling() {
                census.sample(&spec);
                if !census.q1.sampling() {
                    reader.set_detail_level(DetailLevel::MetadataOnly);
                }
            }
            if census.ms2 >= plain_ms2 && census.target_only.n == 0 && !census.maybe_offset_sweep()
            {
                break;
            }
            if census.offset_layout_seen() || census.target_only_layout_seen() {
                break;
            }
        }
    }
    if census.wants_profile() {
        census.q1.finalize();
    } else {
        census.q1.discard();
    }
    census
}

/// Bounded chunk queue depth per convert background Parquet writer (`ZTS-08`).
const CONVERT_WRITER_QUEUE: usize = 2;
/// Pipelined MS1 row groups in flight on `CodecPool` (bounded by `CodecPool` threads & byte cap).
const CONVERT_MS1_IN_FLIGHT: usize = 2;
/// Pipelined MS2 row groups in flight on `CodecPool` (bounded by `CodecPool` threads & byte cap).
const CONVERT_MS2_IN_FLIGHT: usize = 4;

enum WriterMsg {
    Chunk(Vec<Col>),
    Close,
}

enum BgWriterState {
    Idle(Box<TableWriter>),
    Running {
        tx: Option<std::sync::mpsc::SyncSender<WriterMsg>>,
        handle: std::thread::JoinHandle<Result<Option<Written>>>,
    },
    Done,
}

struct BgTableWriter {
    name: &'static str,
    state: BgWriterState,
    rows: u64,
}

impl BgTableWriter {
    fn new(name: &'static str, writer: TableWriter) -> Self {
        Self {
            name,
            state: BgWriterState::Idle(Box::new(writer)),
            rows: 0,
        }
    }

    fn ensure_started(&mut self) -> Result<&std::sync::mpsc::SyncSender<WriterMsg>> {
        if matches!(self.state, BgWriterState::Idle(_)) {
            let BgWriterState::Idle(mut writer) =
                std::mem::replace(&mut self.state, BgWriterState::Done)
            else {
                unreachable!();
            };
            let (tx, rx) = std::sync::mpsc::sync_channel::<WriterMsg>(CONVERT_WRITER_QUEUE);
            let handle = std::thread::Builder::new()
                .name(self.name.to_string())
                .spawn(move || {
                    while let Ok(msg) = rx.recv() {
                        match msg {
                            WriterMsg::Chunk(cols) => writer.write_cols(cols)?,
                            WriterMsg::Close => return Ok(Some(writer.close_hashed()?)),
                        }
                    }
                    // Sender dropped without `Close`: drop `writer` so `AtomicPath` removes
                    // its `.tmp` file without publishing.
                    Ok(None)
                })
                .with_context(|| format!("spawning background writer '{}'", self.name))?;
            self.state = BgWriterState::Running {
                tx: Some(tx),
                handle,
            };
        }
        match &self.state {
            BgWriterState::Running { tx: Some(tx), .. } => Ok(tx),
            BgWriterState::Running { tx: None, .. } | BgWriterState::Done => {
                anyhow::bail!("background writer '{}' is already closed", self.name)
            }
            BgWriterState::Idle(_) => unreachable!(),
        }
    }

    fn join_error(&mut self) -> Result<()> {
        if let BgWriterState::Running { tx, handle } =
            std::mem::replace(&mut self.state, BgWriterState::Done)
        {
            drop(tx);
            let res = handle
                .join()
                .map_err(|_| anyhow::anyhow!("background writer '{}' panicked", self.name))?;
            res?;
        }
        anyhow::bail!("background writer '{}' stopped unexpectedly", self.name)
    }

    fn write_cols(&mut self, cols: Vec<Col>) -> Result<()> {
        let n = cols.first().map_or(0, Col::len) as u64;
        let tx = self.ensure_started()?;
        if tx.send(WriterMsg::Chunk(cols)).is_err() {
            return self.join_error();
        }
        self.rows += n;
        Ok(())
    }

    fn rows(&self) -> u64 {
        self.rows
    }

    fn begin_close(&mut self) -> Result<()> {
        let sender = match &mut self.state {
            BgWriterState::Running { tx, .. } => tx.take(),
            BgWriterState::Idle(_) | BgWriterState::Done => None,
        };
        if let Some(sender) = sender {
            if sender.send(WriterMsg::Close).is_err() {
                drop(sender);
                return self.join_error();
            }
        }
        Ok(())
    }

    fn finish_hashed(mut self) -> Result<Written> {
        match std::mem::replace(&mut self.state, BgWriterState::Done) {
            BgWriterState::Running { tx, handle } => {
                drop(tx);
                let res = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("background writer '{}' panicked", self.name))?;
                match res? {
                    Some(written) => Ok(written),
                    None => anyhow::bail!(
                        "background writer '{}' closed without publishing",
                        self.name
                    ),
                }
            }
            BgWriterState::Idle(writer) => writer.close_hashed(),
            BgWriterState::Done => {
                anyhow::bail!("background writer '{}' is already finished", self.name)
            }
        }
    }

    #[cfg(test)]
    fn close_hashed(mut self) -> Result<Written> {
        self.begin_close()?;
        self.finish_hashed()
    }

    #[cfg(test)]
    fn close(self) -> Result<u64> {
        Ok(self.close_hashed()?.rows)
    }
}

impl Drop for BgTableWriter {
    fn drop(&mut self) {
        if let BgWriterState::Running { tx, handle } =
            std::mem::replace(&mut self.state, BgWriterState::Done)
        {
            drop(tx);
            let _ = handle.join();
        }
    }
}

/// The order-dependent half of the conversion: the accumulators, the parquet
/// writers, and the four folds whose values depend on what came before.
struct Fold {
    ms1_w: BgTableWriter,
    ms2_w: BgTableWriter,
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
}

impl Fold {
    fn new(ms1_path: &str, ms2_path: &str, has_im: bool) -> Self {
        Self {
            has_im,
            // Hashed as they are written, so the reports need no read-back of the spectra
            // (docs/03_io_layer.md, "Hash on write").
            ms1_w: BgTableWriter::new(
                "mumdia-conv-ms1",
                TableWriter::new(ms1_path)
                    .with_row_group_rows(MS1_SPECTRA_CHUNK)
                    .with_row_groups_in_flight(CONVERT_MS1_IN_FLIGHT)
                    .with_content_hash(),
            ),
            ms2_w: BgTableWriter::new(
                "mumdia-conv-ms2",
                TableWriter::new(ms2_path)
                    .with_row_group_rows(SPECTRA_CHUNK)
                    .with_row_groups_in_flight(CONVERT_MS2_IN_FLIGHT)
                    .with_content_hash(),
            ),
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
        }
    }

    /// The input path the refusal of a target-only file names.
    fn with_source(mut self, source: &str) -> Self {
        self.source = source.to_string();
        self
    }

    fn absorb(&mut self, scan_index: u32, d: Decoded) -> Result<()> {
        match d {
            Decoded::BadRt { id, rt_s } => {
                self.absorb_bad_rt(id, rt_s);
                Ok(())
            }
            Decoded::Ms1 {
                rt_s,
                mz,
                inten,
                im,
                nonfinite_peaks,
            } => self.absorb_ms1(scan_index, rt_s, mz, inten, im, nonfinite_peaks),
            Decoded::Ms2(r) => self.absorb_ms2(scan_index, *r),
            Decoded::Other => Ok(()),
        }
    }

    fn absorb_mzml(&mut self, scan_index: u32, d: MzmlDecoded) -> Result<()> {
        match d {
            MzmlDecoded::BadRt { id, rt_s } => {
                self.absorb_bad_rt(id, rt_s);
                Ok(())
            }
            MzmlDecoded::Ms1 {
                rt_s,
                mz,
                inten,
                nonfinite_peaks,
            } => self.absorb_ms1(scan_index, rt_s, mz, inten, None, nonfinite_peaks),
            MzmlDecoded::Ms2(r) => self.absorb_ms2(scan_index, r),
            MzmlDecoded::Other => Ok(()),
        }
    }

    fn absorb_bad_rt(&mut self, id: String, rt_s: f64) {
        self.nonfinite_rt += 1;
        if self.first_bad_rt.is_none() {
            self.first_bad_rt = Some(format!("{id} (rt={rt_s})"));
        }
    }

    fn absorb_ms1(
        &mut self,
        scan_index: u32,
        rt_s: f64,
        mz: Vec<f32>,
        inten: Vec<f32>,
        im: Option<Vec<f32>>,
        nonfinite_peaks: usize,
    ) -> Result<()> {
        self.nonfinite_peaks += nonfinite_peaks;
        self.ms1.idx.push(scan_index);
        self.ms1.rt.push(rt_s);
        self.ms1.mz.push_slice(&mz);
        self.ms1.inten.push_slice(&inten);
        if self.has_im {
            self.ms1.im.push_slice(im.as_deref().unwrap_or(&[]));
        }
        self.last_ms1_index = Some(scan_index);
        if self.ms1.idx.len() >= MS1_SPECTRA_CHUNK {
            self.ms1_w.write_cols(self.ms1.take_chunk(self.has_im))?;
        }
        Ok(())
    }

    fn absorb_ms2(&mut self, scan_index: u32, r: Ms2Row) -> Result<()> {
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
            im_lo,
            im_hi,
            target_only,
            widened,
        } = r;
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
        if ![wt, wl, wu].iter().all(|v| v.is_finite()) {
            anyhow::bail!(
                "convert: spectrum {id} has a non-finite isolation window (target \
                 {wt}, {wl} to {wu} m/z), so its isolation window cannot be identified"
            );
        }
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
        self.ms2.mz.push_slice(&mz);
        self.ms2.inten.push_slice(&inten);
        if self.has_im {
            self.ms2.im_lo.push(im_lo);
            self.ms2.im_hi.push(im_hi);
            self.ms2.im.push_slice(im.as_deref().unwrap_or(&[]));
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
            self.ms2_w
                .write_cols(self.ms2.take_chunk(self.has_im, self.q1.on()))?;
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
            let decoded: Vec<MzmlDecoded> = batch
                .par_iter()
                .map(|s| decode_one(s, p.top_peaks_ms1, p.top_peaks_ms2, p.isolation_half_width))
                .collect();
            for d in decoded {
                fold.absorb_mzml(read as u32, d)?;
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
        fold.absorb_mzml(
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

/// Ceiling on automatic per-conversion mzML decode workers (`ZTS-22`).
/// Matches `sched::AUTO_THREADS_PER_RUN = 16`, so default `parallel_runs = "auto"`
/// allocates `P * 16 == T` workers (1.00x) and single-run 128-core converts do not
/// fan out to 128 duplicated headers and 384 queued chunks.
/// Explicit `MUMDIA_CONVERT_THREADS` bypasses this ceiling verbatim.
const MAX_AUTO_CONVERT_THREADS: usize = 16;

fn convert_threads_with(
    pool_threads: usize,
    live: usize,
    declared_par: Option<usize>,
    env_override: Option<usize>,
) -> usize {
    if let Some(n) = env_override {
        return n;
    }
    let par = declared_par.unwrap_or(live).max(1);
    (pool_threads / par).clamp(1, MAX_AUTO_CONVERT_THREADS)
}

/// Decode threads for one conversion. `MUMDIA_CONVERT_THREADS` overrides, and
/// `0` or `1` forces the sequential path.
fn convert_threads(live: usize, declared_par: Option<usize>) -> usize {
    let env_override = std::env::var("MUMDIA_CONVERT_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    convert_threads_with(
        rayon::current_num_threads(),
        live,
        declared_par,
        env_override,
    )
}

/// A chunk is a contiguous run of spectra spanning about this many bytes of the
/// mzML. Sizing in BYTES rather than in spectra keeps the decoded chunk (and so
/// the in-flight memory) roughly constant whether a spectrum holds 100 peaks or
/// 10,000, and keeps each worker's positional read amortised over a useful slice.
const CHUNK_TARGET_BYTES: u64 = 4 << 20;
/// Belt and braces for a file of very small spectra, so a chunk cannot become
/// unboundedly many rows.
const CHUNK_MAX_SPECTRA: usize = 4096;
/// In-flight chunk permits per worker (`max_in_flight = CHUNK_QUEUE * workers`).
const CHUNK_QUEUE: usize = 2;
/// Internal `BufReader` buffer over `ChunkWindowFile` (0 OS syscalls; must be > 0 for `quick_xml`).
const MZML_PARSE_BUF_BYTES: usize = 1 << 16;
/// Refill cap while `parse_metadata()` reads the mzML header.
const HEADER_FILL_BYTES: usize = 1 << 16;
/// Reusable positional read buffer cap per decode worker (bounds giant-spectrum RAM).
const CHUNK_MAX_BUF_BYTES: usize = 8 << 20;

/// One worker's output for one chunk.
struct ChunkOut {
    rows: Vec<MzmlDecoded>,
    /// The global index at which `read_next` gave up, if it did. Reproduces the
    /// sequential iterator's "a parse error ends the run" semantics: the consumer
    /// stops at the FIRST such index and everything after it is discarded, so a
    /// truncated or damaged file still yields exactly the contiguous prefix it
    /// yields today, and the completeness check below still refuses it.
    failed_at: Option<usize>,
}

fn plan_chunks(offsets: &[u64], n: usize) -> Vec<(usize, usize)> {
    plan_chunks_with_target(offsets, n, CHUNK_TARGET_BYTES)
}

fn plan_chunks_with_target(offsets: &[u64], n: usize, target_bytes: u64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < n {
        let base = offsets[start];
        let mut end = start + 1;
        while end < n && end - start < CHUNK_MAX_SPECTRA {
            if let Some(&after) = offsets.get(end + 1) {
                if after.saturating_sub(base) > target_bytes {
                    break;
                }
            } else if offsets[end].saturating_sub(base) >= target_bytes {
                break;
            }
            end += 1;
        }
        out.push((start, end));
        start = end;
    }
    out
}

#[cfg(unix)]
fn read_at_once(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn read_at_once(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(not(any(unix, windows)))]
fn read_at_once(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::io::{Read, Seek};
    let mut f = file;
    f.seek(SeekFrom::Start(offset))?;
    f.read(buf)
}

/// Read up to `buf.len()` bytes starting at `offset`, retrying on `Interrupted` and
/// short reads until full or EOF (`Ok(0)`). Returns bytes read.
fn read_up_to_at(file: &std::fs::File, buf: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match read_at_once(file, &mut buf[filled..], offset) {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "read offset overflow")
                })?;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

struct ChunkWindowState {
    file: std::fs::File,
    file_len: u64,
    file_pos: u64,
    /// Active chunk byte window `[win_start, win_end)`. `None` during `parse_metadata()`.
    window: Option<(u64, u64)>,
    /// Reusable buffer holding file bytes `[buf_start, buf_start + buf_len)`.
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
}

/// Per-worker positional exact-slice reader backed by its own `std::fs::File`.
/// Windows `FileExt::seek_read` updates the OS file object's position on synchronous
/// handles, so every worker must open its own file handle (never share across threads).
#[derive(Clone)]
struct ChunkWindowFile(std::rc::Rc<std::cell::RefCell<ChunkWindowState>>);

impl ChunkWindowFile {
    fn open(path: &str) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("stat {path}"))?
            .len();
        Ok(Self(std::rc::Rc::new(std::cell::RefCell::new(
            ChunkWindowState {
                file,
                file_len,
                file_pos: 0,
                window: None,
                buf: Vec::new(),
                buf_start: 0,
                buf_len: 0,
            },
        ))))
    }

    /// Set the active chunk window `[start, end)` without resetting `file_pos` or
    /// invalidating buffered bytes (`parse_metadata()` buffers past `offsets[0]`).
    fn set_window(&self, start: u64, end: u64) {
        self.0.borrow_mut().window = Some((start, end));
    }

    fn file_len(&self) -> u64 {
        self.0.borrow().file_len
    }
}

impl std::io::Read for ChunkWindowFile {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut st = self.0.borrow_mut();
        let limit = match st.window {
            Some((_, end)) => end.min(st.file_len),
            None => st.file_len,
        };
        if st.file_pos >= limit {
            return Ok(0);
        }
        let buf_end = st.buf_start.saturating_add(st.buf_len as u64);
        if st.file_pos < st.buf_start || st.file_pos >= buf_end {
            let max_fill = if st.window.is_some() {
                CHUNK_MAX_BUF_BYTES as u64
            } else {
                HEADER_FILL_BYTES as u64
            };
            let want = (limit - st.file_pos).min(max_fill) as usize;
            if st.buf.len() < want {
                st.buf.resize(want, 0);
            }
            let pos = st.file_pos;
            let s = &mut *st;
            let n = match read_up_to_at(&s.file, &mut s.buf[..want], pos) {
                Ok(n) => n,
                Err(e) => {
                    s.buf_len = 0;
                    return Err(e);
                }
            };
            st.buf_start = pos;
            st.buf_len = n;
            if n == 0 {
                return Ok(0);
            }
        }
        let rel = (st.file_pos - st.buf_start) as usize;
        let avail_buf = st.buf_len - rel;
        let avail_lim = (limit - st.file_pos).min(dst.len() as u64) as usize;
        let n = avail_buf.min(avail_lim);
        dst[..n].copy_from_slice(&st.buf[rel..rel + n]);
        st.file_pos += n as u64;
        Ok(n)
    }
}

impl std::io::Seek for ChunkWindowFile {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let mut st = self.0.borrow_mut();
        let next = match pos {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => st.file_pos.checked_add_signed(d),
            SeekFrom::End(d) => st.file_len.checked_add_signed(d),
        };
        let target = next.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing position",
            )
        })?;
        st.file_pos = target;
        Ok(target)
    }
}

/// A decode reader: the header parsed once per worker (so `referenceableParamGroupRef`
/// and instrument configurations resolve exactly as they do for the sequential reader),
/// NO offset index built, and chunk reads served from exact positional slices via
/// [`ChunkWindowFile`].
fn open_decode_reader(path: &str) -> Result<(MzMLReaderType<ChunkWindowFile>, ChunkWindowFile)> {
    let win = ChunkWindowFile::open(path)?;
    let reader = MzMLReaderType::<ChunkWindowFile>::with_buffer_capacity_and_detail_level(
        win.clone(),
        MZML_PARSE_BUF_BYTES,
        DetailLevel::Full,
    );
    Ok((reader, win))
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
    let Ok((mut r, win)) = open_decode_reader(path) else {
        return false;
    };
    let mut probes = vec![n - 1];
    if n > 2 {
        probes.push(n / 2);
    }
    for i in probes {
        match produce_chunk(&mut r, &win, offsets, (i, i + 1), p) {
            Ok(out) if out.failed_at.is_none() => {}
            _ => return false,
        }
    }
    true
}

/// Decode one chunk on a worker's own reader.
fn produce_chunk(
    reader: &mut MzMLReaderType<ChunkWindowFile>,
    win: &ChunkWindowFile,
    offsets: &[u64],
    range: (usize, usize),
    p: &ConvertParams,
) -> Result<ChunkOut> {
    let (start, end) = range;
    let win_start = offsets[start];
    let win_end = if end < offsets.len() {
        offsets[end]
    } else {
        win.file_len()
    };
    win.set_window(win_start, win_end);
    reader
        .seek(SeekFrom::Start(win_start))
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

struct GateState {
    in_flight: usize,
    cancelled: bool,
    fatal: Option<anyhow::Error>,
}

struct ChunkGate {
    state: std::sync::Mutex<GateState>,
    cvar: std::sync::Condvar,
    max_in_flight: usize,
    next_chunk: AtomicUsize,
    earliest_stop: AtomicUsize,
}

struct Permit<'a>(&'a ChunkGate);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert!(st.in_flight > 0);
        st.in_flight = st.in_flight.saturating_sub(1);
        self.0.cvar.notify_one();
    }
}

impl ChunkGate {
    fn new(max_in_flight: usize, n_chunks: usize) -> Self {
        Self {
            state: std::sync::Mutex::new(GateState {
                in_flight: 0,
                cancelled: false,
                fatal: None,
            }),
            cvar: std::sync::Condvar::new(),
            max_in_flight: max_in_flight.max(1),
            next_chunk: AtomicUsize::new(0),
            earliest_stop: AtomicUsize::new(n_chunks),
        }
    }

    fn acquire(&self) -> Option<Permit<'_>> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while st.in_flight >= self.max_in_flight && !st.cancelled {
            st = self.cvar.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        if st.cancelled {
            return None;
        }
        st.in_flight += 1;
        Some(Permit(self))
    }

    fn cancel(&self) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.cancelled = true;
        self.cvar.notify_all();
    }

    fn fail_fatal(&self, err: anyhow::Error) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.fatal.is_none() {
            st.fatal = Some(err);
        }
        st.cancelled = true;
        self.cvar.notify_all();
    }

    fn take_fatal(&self) -> Option<anyhow::Error> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .fatal
            .take()
    }
}

struct CancelOnPanic<'a> {
    gate: &'a ChunkGate,
    chunk: usize,
    done: bool,
}

impl Drop for CancelOnPanic<'_> {
    fn drop(&mut self) {
        if !self.done && std::thread::panicking() {
            self.gate.fail_fatal(anyhow::anyhow!(
                "convert: mzML decode worker panicked on chunk {}",
                self.chunk
            ));
        }
    }
}

/// The many-thread decode. Returns the number of spectra the readers yielded
/// contiguously from the start of the file, which is what `read` means on the
/// sequential path too.
///
/// Uses work-stealing dispatch bounded by [`ChunkGate`]: each worker acquires a
/// permit *before* claiming the next chunk index, so total chunks in flight
/// (decoding, queued, buffered for reorder, and folding) never exceeds
/// `CHUNK_QUEUE * workers` and chunk `next_c` can never starve behind later chunks.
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
    if n_total == 0 {
        return Ok(0);
    }
    let chunks = plan_chunks(offsets, n_total);
    if chunks.is_empty() {
        return Ok(0);
    }
    let workers = threads.min(chunks.len()).max(1);
    let max_in_flight = (CHUNK_QUEUE * workers).max(workers);
    let gate = ChunkGate::new(max_in_flight, chunks.len());
    let chunks = &chunks;
    let gate = &gate;

    let mut read = 0usize;
    let mut err: Option<anyhow::Error> = None;
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<ChunkOut>, Permit<'_>)>();
        for _ in 0..workers {
            let tx = tx.clone();
            scope.spawn(move || {
                let (mut reader, win) = match open_decode_reader(path) {
                    Ok(v) => v,
                    Err(e) => {
                        gate.fail_fatal(e);
                        return;
                    }
                };
                loop {
                    // Acquire permit BEFORE claiming next chunk index (deadlock-free invariant).
                    let Some(permit) = gate.acquire() else {
                        return;
                    };
                    let c = gate.next_chunk.fetch_add(1, Ordering::AcqRel);
                    if c >= chunks.len() || c >= gate.earliest_stop.load(Ordering::Acquire) {
                        return;
                    }
                    let mut panic_guard = CancelOnPanic {
                        gate,
                        chunk: c,
                        done: false,
                    };
                    let out = produce_chunk(&mut reader, &win, offsets, chunks[c], p);
                    panic_guard.done = true;
                    let failed = matches!(&out, Ok(o) if o.failed_at.is_some()) || out.is_err();
                    if failed {
                        gate.earliest_stop.fetch_min(c, Ordering::AcqRel);
                    }
                    if tx.send((c, out, permit)).is_err() || failed {
                        return;
                    }
                }
            });
        }
        drop(tx);

        let mut reorder: std::collections::BTreeMap<usize, (Result<ChunkOut>, Permit<'_>)> =
            std::collections::BTreeMap::new();
        'consume: for (next_c, &(start, end)) in chunks.iter().enumerate() {
            let (out_res, permit) = if let Some(entry) = reorder.remove(&next_c) {
                entry
            } else {
                loop {
                    match rx.recv() {
                        Ok((c, out_res, permit)) => {
                            if c == next_c {
                                break (out_res, permit);
                            }
                            reorder.insert(c, (out_res, permit));
                        }
                        Err(_) => {
                            err = gate.take_fatal().or_else(|| {
                                Some(anyhow::anyhow!(
                                    "convert: an mzML decode worker stopped unexpectedly"
                                ))
                            });
                            break 'consume;
                        }
                    }
                }
            };
            let out = match out_res {
                Ok(out) => out,
                Err(e) => {
                    err = Some(e);
                    break 'consume;
                }
            };
            debug_assert_eq!(
                out.rows.len(),
                end - start - out.failed_at.map_or(0, |f| end - f)
            );
            let failed = out.failed_at.is_some();
            for (k, d) in out.rows.into_iter().enumerate() {
                let i = start + k;
                if p.max_spectra > 0 && i >= p.max_spectra {
                    break;
                }
                if let Err(e) = fold.absorb_mzml(i as u32, d) {
                    err = Some(e);
                    break 'consume;
                }
                read = i + 1;
            }
            drop(permit);
            if failed || (p.max_spectra > 0 && read >= p.max_spectra) {
                break 'consume;
            }
        }
        // Cancel and drop queued permits/receiver before scope join so workers exit immediately.
        gate.cancel();
        drop(reorder);
        drop(rx);
    });
    if let Some(e) = err {
        return Err(e);
    }
    if let Some(e) = gate.take_fatal() {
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
    run_inner(p, None, None)
}

/// Like [`run`], when the caller already knows how many conversions share the current
/// rayon pool simultaneously (`declared_par`). Pass `1` when already executing inside a
/// per-run pool (`RunConcurrency::map_pooled`).
pub fn run_with_concurrency(p: ConvertParams, declared_par: usize) -> Result<ConvertOutputs> {
    run_inner(p, None, Some(declared_par.max(1)))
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
    live: usize,
    declared_par: Option<usize>,
    fold: &mut Fold,
) -> Result<usize> {
    // Decode on several threads when the file's own offset index makes it safe.
    //
    // `MZReader::open_path` has ALREADY built or read that index (`new_indexed`), so the
    // byte offset of every spectrum is in hand and the cost is sunk whether or not it is
    // used. The parallel path is taken only when the index is initialised, is exactly as
    // long as the header's `spectrumList count`, has strictly increasing offsets, and the
    // file is mzML: any disagreement means the index is stale, rebuilt over a short file,
    // or absent, and then the sequential reader -- whose truncation behaviour the
    // completeness check below is written against -- is both correct and the right thing
    // to be running.
    let threads = force_threads.unwrap_or_else(|| convert_threads(live, declared_par));
    let offsets: Option<Vec<u64>> = if threads > 1 && declared > 0 {
        match &reader {
            MZReaderType::MzML(_) => {
                let idx = reader.get_index();
                if idx.init && idx.len() == declared {
                    let vals: Vec<u64> = idx.offsets.values().copied().collect();
                    vals.windows(2).all(|w| w[0] < w[1]).then_some(vals)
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
fn run_inner(
    mut p: ConvertParams,
    force_threads: Option<usize>,
    declared_par: Option<usize>,
) -> Result<ConvertOutputs> {
    let (_live_guard, live) = LiveConvert::enter();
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

    // Spectra stream to parquet in MS1_SPECTRA_CHUNK- / SPECTRA_CHUNK-scan row groups as they are decoded, so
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
    let mut fold = Fold::new(&ms1_path, &ms2_path, native_tdf).with_source(p.mzml);

    let read = match source {
        Source::Mzml(reader) => drive_mzml(
            *reader,
            declared,
            &p,
            force_threads,
            live,
            declared_par,
            &mut fold,
        )?,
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
    ms2_w.write_cols(ms2.cols(native_tdf, q1.on()))?;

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
            "convert: dropped peaks with a non-finite or negative m/z, or a non-finite \
             intensity. A few indicate a damaged spectrum; a large number indicates a problem with the file or with \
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

    ms1_w.begin_close()?;
    ms2_w.begin_close()?;
    let ms1_written = ms1_w.finish_hashed()?;
    let ms2_written = ms2_w.finish_hashed()?;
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
    let schemas = ConvertSchemas::for_conversion(native_tdf, q1.on());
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
/// an imported library of more than `tdf::AUTO_LIBRARY_PRECURSORS` (30 M) precursors (read from its
/// parquet footer), or a library built from the FASTA with a non-specific or semi-specific
/// digest, or a FASTA whose estimated precursor count exceeds `tdf::AUTO_LIBRARY_PRECURSORS`.
/// A semi-specific human digest (Trypsin/P, one missed cleavage, 7-30 residues,
/// charges 2-3, oxidised Met) is 119 M precursors against 7.0 M specific, past that threshold.
fn large_search_space(
    cfg: &mumdia_core::config::Config,
    lib_precursors: Option<&str>,
    fasta: Option<&str>,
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
        // By the rule, not the enzyme's name: a custom `cleavage_rule` that cuts every
        // bond is the same search space.
        None if cfg.digest.rule().is_ok_and(|r| r.is_non_specific()) => {
            Some("the library is a non-specific digest".to_string())
        }
        None if cfg.digest.semi_specific => {
            Some("the library is a semi-specific digest".to_string())
        }
        None => match fasta {
            Some(path) => {
                let limit = tdf::AUTO_LIBRARY_PRECURSORS;
                let est = crate::stages::digest::estimate_fasta_precursors(path, cfg, Some(limit))?;
                (est > limit).then(|| {
                    format!(
                        "the FASTA search space is estimated at >= {est} precursors, more than {limit}"
                    )
                })
            }
            None => None,
        },
    })
}

/// Resolve `convert.tdf_min_points = "auto"` for a search of `paths` (`run`,
/// `run-experiment`), before the configuration is hashed: one value for every run, from the
/// MS2 load of its diaPASEF runs and the size of the search space
/// (`tdf::auto_min_points`, `large_search_space`; `lib_precursors` is the imported
/// library, `fasta` the FASTA for a built library), logged with the measure, the threshold and the
/// choice. Returns the manifest record, or `None` when the key is not
/// `"auto"` or no input is a diaPASEF run. Without a diaPASEF input the key resolves to 1,
/// which no other reader reads and the canonical configuration omits, so such a search
/// hashes, runs and records its manifest as without the key.
pub fn resolve_tdf_min_points(
    cfg: &mut mumdia_core::config::Config,
    paths: &[String],
    lib_precursors: Option<&str>,
    fasta: Option<&str>,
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
        cfg.convert.tdf_min_points = 1;
        return Ok(None);
    }
    let loads: Vec<TdfLoad> = runs.iter().map(|r| r.1).collect();
    let d = tdf::auto_min_points(&loads, large_search_space(cfg, lib_precursors, fasta)?);
    cfg.convert.tdf_min_points = d.min_points;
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
mod tests;
