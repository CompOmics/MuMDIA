//! Native timsTOF diaPASEF reading (a `.d` holding `analysis.tdf`), with ion mobility kept
//! (docs/35_diapasef.md, "Conversion").
//!
//! A diaPASEF MS2 frame holds several isolation windows ("slots") that differ in both m/z
//! and 1/K0: the quadrupole steps through them as the TIMS scans. Each slot becomes its own
//! MS2 spectrum, carrying the slot's m/z bounds and 1/K0 bounds. An MS1 frame becomes one
//! spectrum over all of its scans. Within a spectrum the raw TOF x scan points are
//! centroided in m/z x mobility ([`centroid_2d`]), so every peak carries an
//! intensity-weighted 1/K0.
//!
//! Only files that `raw::detect` classifies as `Vendor::BrukerTdf` reach this reader:
//! diaPASEF frames (`Frames.MsMsType` 9, none 8) in the compression timsrust decodes.
//! Every other Bruker `.d` is converted by msconvert.
//!
//! Frames are decoded in parallel and handed to the sink in frame order, so the output does
//! not depend on the thread count.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use mumdia_core::config::ConvertConfig;
use rayon::prelude::*;
use timsrust::converters::{ConvertableDomain, Scan2ImConverter, Tof2MzConverter};
use timsrust::readers::{
    DecodedFrame, FrameReader, FrameReaderError, FrameScratch, MetadataReader,
};
use timsrust::{AcquisitionType, Frame, MSLevel};
use tracing::{info, warn};

use super::ms1_denoise::Ms1Denoise;
use super::{top_n_by_intensity, Decoded, Ms2Row};

/// Packed `(tof:20, scan:12, inten:32)` representation for O(N) 2-pass LSD radix sort.
const PACK_TOF_SHIFT: u32 = 44;
const PACK_SCAN_SHIFT: u32 = 32;
const PACK_SCAN_MASK: u64 = 0xFFF;
const PACK_INTEN_MASK: u64 = 0xFFFF_FFFF;
const PACK_MAX_TOF: u32 = (1 << 20) - 1;
const PACK_MAX_SCANS: usize = 1 << 12;
const RADIX_BITS: u32 = 10;
const RADIX_BUCKETS: usize = 1 << RADIX_BITS;
const RADIX_MASK: usize = RADIX_BUCKETS - 1;
const RADIX_THRESHOLD: usize = 512;

/// Centroiding and noise-floor settings (`convert.tdf_*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdfParams {
    pub mz_ppm: f64,
    pub im_gap_scans: u32,
    pub min_points: u32,
    /// Valley depth that splits a cluster along m/z (0 = off; `valley_cuts`).
    pub mz_valley: f64,
    /// Half-width in ppm of the m/z profile smoothing used by the valley split.
    pub mz_smooth_ppm: f64,
    /// Valley depth that splits a cluster along mobility (0 = off; `valley_cuts`).
    pub im_valley: f64,
    /// Half-width in TIMS scans of the mobility profile smoothing.
    pub im_smooth_scans: f64,
    /// Remove MS1 noise before centroiding (`convert.tdf_ms1_denoise`, `ms1_denoise::Ms1Denoise`).
    pub ms1_denoise: bool,
}

impl TdfParams {
    pub fn from_config(c: &ConvertConfig) -> Self {
        Self {
            mz_ppm: c.tdf_mz_ppm,
            im_gap_scans: c.tdf_im_gap_scans,
            min_points: c.tdf_min_points,
            mz_valley: c.tdf_mz_valley,
            mz_smooth_ppm: c.tdf_mz_smooth_ppm,
            im_valley: c.tdf_im_valley,
            im_smooth_scans: c.tdf_im_smooth_scans,
            ms1_denoise: c.tdf_ms1_denoise,
        }
    }

    /// The settings as the `convert.tdf_*` keys they come from, for the spectra reports.
    pub fn report_params(&self) -> serde_json::Value {
        let mut v = serde_json::json!({
            "tdf_mz_ppm": self.mz_ppm,
            "tdf_im_gap_scans": self.im_gap_scans,
            "tdf_min_points": self.min_points,
            "tdf_mz_valley": self.mz_valley,
            "tdf_mz_smooth_ppm": self.mz_smooth_ppm,
            "tdf_im_valley": self.im_valley,
            "tdf_im_smooth_scans": self.im_smooth_scans,
        });
        // Only when on, so a report at the default is what it was.
        if self.ms1_denoise {
            if let Some(o) = v.as_object_mut() {
                o.insert("tdf_ms1_denoise".into(), serde_json::json!(true));
            }
        }
        v
    }
}

impl Default for TdfParams {
    fn default() -> Self {
        Self::from_config(&ConvertConfig::default())
    }
}

/// TIMS scan index -> 1/K0 (V s cm^-2), as `convert` writes it.
///
/// timsrust only interpolates linearly between the acquisition range bounds, which on the
/// Ultra 2 benchmark run is off by up to 0.030 at the high-mobility end: the width of a
/// calibrated 1/K0 window. Bruker's `TimsCalibration` model 2 is used when present (the
/// same form mzdata implements, `io/tdf/calibration.rs`). Not to be confused with the
/// anchor-fitted 1/K0 calibration of `rt_im_train`, which maps predicted onto observed
/// 1/K0; this one maps the instrument's scan axis onto 1/K0.
enum ScanImCalibration {
    Model2 {
        c6: f64,
        c7: f64,
        offset: f64,
        slope: f64,
    },
    Linear(Scan2ImConverter),
}

/// One `TimsCalibration` row: `ModelType` and `C0, C1, C2, C3, C4, C6, C7`.
type CalibrationRow = (i64, [f64; 7]);

impl ScanImCalibration {
    fn read(path: &str, linear: Scan2ImConverter) -> Result<Self> {
        let db = format!("{path}/analysis.tdf");
        let con =
            rusqlite::Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .with_context(|| format!("open {db}"))?;
        let mut st = con.prepare(
            "SELECT ModelType, C0, C1, C2, C3, C4, C6, C7 FROM TimsCalibration ORDER BY Id",
        )?;
        let rows: Vec<CalibrationRow> = st
            .query_map([], |r| {
                let mut c = [0.0; 7];
                for (k, v) in c.iter_mut().enumerate() {
                    *v = r.get(k + 1)?;
                }
                Ok((r.get(0)?, c))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Self::from_rows(&rows, linear))
    }

    /// The calibration of the first row, or the linear fallback when that row is not a
    /// model 2 (or there is none).
    ///
    /// One calibration per run. Frames can reference different rows (the
    /// `Frames.TimsCalibration` column); a per-frame lookup is needed if a file ever has
    /// more than one, and until then the first is used for every frame, with a warning.
    fn from_rows(rows: &[CalibrationRow], linear: Scan2ImConverter) -> Self {
        if rows.len() > 1 {
            warn!(
                rows = rows.len(),
                "convert: several TimsCalibration rows; using the first for every frame"
            );
        }
        match rows.first() {
            Some(&(2, [c0, c1, c2, c3, c4, c6, c7])) => {
                let slope = if c1 == 0.0 { 0.0 } else { (c3 - c2) / c1 };
                ScanImCalibration::Model2 {
                    c6,
                    c7,
                    offset: c2 - slope * (c4 + c0),
                    slope,
                }
            }
            other => {
                warn!(
                    model = ?other.map(|r| r.0),
                    "convert: no TimsCalibration model 2; 1/K0 interpolated linearly \
                     between the acquisition range bounds"
                );
                ScanImCalibration::Linear(linear)
            }
        }
    }

    fn im(&self, scan: f64) -> f64 {
        match self {
            ScanImCalibration::Model2 {
                c6,
                c7,
                offset,
                slope,
            } => 1.0 / (c6 + c7 / (offset + slope * scan)),
            ScanImCalibration::Linear(l) => l.convert(scan),
        }
    }

    fn scan_lut(&self, n_scans: usize) -> Vec<f32> {
        let cap = n_scans.min(65_536);
        (0..cap).map(|s| self.im(s as f64) as f32).collect()
    }

    /// Which calibration this is, for a report.
    fn name(&self) -> &'static str {
        match self {
            ScanImCalibration::Model2 { .. } => "TimsCalibration model 2",
            ScanImCalibration::Linear(_) => "linear between the acquisition range bounds",
        }
    }
}

/// TOF index -> m/z, as `convert` writes it.
///
/// timsrust interpolates linearly in sqrt(m/z) between the acquisition range bounds
/// (`Tof2MzConverter::from_boundaries`). That is exact only when the instrument's own
/// calibration is a pure square law. Bruker's `MzCalibration` rows carry a quadratic (and
/// cubic) TOF term and a constant m/z offset; where they are not zero the linear form is off
/// by an m/z-dependent amount. Measured on a 2020 timsTOF Pro single-cell run
/// (`hela_singlecell_timstof_diapasef`, `C2` = -0.005): -98 ppm at m/z 300, -43 ppm at 700,
/// -21 ppm at 1,000, 0 at 1,600, against the fragment m/z of DIA-NN's identifications in the
/// same run; at such an error no seed PSM passes, and the run returned nothing.
///
/// The calibrated form (the model mzdata implements, `io/tdf/calibration.rs`, Apache-2.0):
/// with `tof = index * DigitizerTimebase + DigitizerDelay`, solve
/// `tof = C0 + beta s + c2 s^2 + C3 s^3` for `s`, and `m/z = s^2 - C4`, where
/// `beta = sqrt(1e12 / (C1 cf))`, `c2 = C2 / cf` and the temperature factor
/// `cf = 1 + (dC1 (T1_cal - T1) + dC2 (T2_cal - T2)) / 1e6` uses the median `T1`, `T2` of the
/// run's frames. One calibration per run: the `MzCalibration` row most frames reference.
#[derive(Clone)]
enum TofMzKind {
    Model(MzModel),
    Linear(Tof2MzConverter),
}

#[derive(Clone)]
struct TofMzCalibration {
    kind: TofMzKind,
    /// m/z of every integer TOF index below the digitizer's sample count, so that the
    /// per-point conversion of centroiding is a flat lookup.
    table: std::sync::Arc<Vec<f64>>,
    /// True iff `table` is non-empty, finite, non-negative, and non-decreasing.
    monotone: bool,
}

fn is_monotone_table(table: &[f64]) -> bool {
    let Some(&first) = table.first() else {
        return false;
    };
    if !first.is_finite() || first < 0.0 {
        return false;
    }
    let mut prev = first;
    for &v in &table[1..] {
        if !v.is_finite() || v < prev {
            return false;
        }
        prev = v;
    }
    true
}

/// The solved form of one `MzCalibration` row (temperature factor applied).
#[derive(Clone, Copy, Debug, PartialEq)]
struct MzModel {
    timebase: f64,
    delay: f64,
    c0: f64,
    beta: f64,
    c2: f64,
    c3: f64,
    c4: f64,
}

impl MzModel {
    /// m/z at a fractional TOF index. Newton on the cubic, from the square-law solution; the
    /// quadratic and cubic terms are small, so it converges in a few steps.
    fn mz(&self, tof_index: f64) -> f64 {
        let tof = tof_index.mul_add(self.timebase, self.delay);
        let mut s = (tof - self.c0) / self.beta;
        if self.c2 != 0.0 || self.c3 != 0.0 {
            for _ in 0..12 {
                let f = self.c0 + self.beta * s + self.c2 * s * s + self.c3 * s * s * s - tof;
                let d = self.beta + 2.0 * self.c2 * s + 3.0 * self.c3 * s * s;
                if d == 0.0 {
                    break;
                }
                let step = f / d;
                s -= step;
                if step.abs() < 1e-13 * s.abs().max(1.0) {
                    break;
                }
            }
        }
        s * s - self.c4
    }

    /// The fractional TOF index of an m/z (closed form).
    fn tof(&self, mz: f64) -> f64 {
        let s = (mz + self.c4).max(0.0).sqrt();
        (self.c0 + self.beta * s + self.c2 * s * s + self.c3 * s * s * s - self.delay)
            / self.timebase
    }
}

/// `ModelType, DigitizerTimebase, DigitizerDelay, T1, T2, dC1, dC2, C0, C1, C2, C3, C4` of
/// one `MzCalibration` row.
type MzCalibrationRow = (i64, [f64; 11]);

impl TofMzCalibration {
    /// The model of a row at the run's frame temperatures `t1`, `t2`, or the linear form
    /// when there is no usable row (model type 1 or 2, positive `C1` and time base).
    fn from_parts(
        row: Option<MzCalibrationRow>,
        t1: f64,
        t2: f64,
        n_samples: usize,
        linear: Tof2MzConverter,
    ) -> Self {
        match row {
            Some((kind, [timebase, delay, t1_cal, t2_cal, dc1, dc2, c0, c1, c2, c3, c4]))
                if (kind == 1 || kind == 2) && c1 > 0.0 && timebase > 0.0 =>
            {
                let cf = 1.0 + (dc1 * (t1_cal - t1) + dc2 * (t2_cal - t2)) / 1.0e6;
                let model = MzModel {
                    timebase,
                    delay,
                    c0,
                    beta: (1.0e12 / (c1 * cf)).sqrt(),
                    c2: c2 / cf,
                    c3,
                    c4,
                };
                let table: Vec<f64> = (0..n_samples).map(|i| model.mz(i as f64)).collect();
                let monotone = is_monotone_table(&table);
                Self {
                    kind: TofMzKind::Model(model),
                    table: std::sync::Arc::new(table),
                    monotone,
                }
            }
            other => {
                warn!(
                    model = ?other.map(|r| r.0),
                    "convert: no usable MzCalibration row; m/z interpolated in sqrt(m/z) \
                     between the acquisition range bounds"
                );
                let table: Vec<f64> = (0..n_samples).map(|i| linear.convert(i as f64)).collect();
                let monotone = is_monotone_table(&table);
                Self {
                    kind: TofMzKind::Linear(linear),
                    table: std::sync::Arc::new(table),
                    monotone,
                }
            }
        }
    }

    /// The row most frames reference, the median frame temperatures and the digitizer's
    /// sample count. A file without the table or columns gives no row (the linear form),
    /// while still reading `DigitizerNumSamples` so the linear lookup table is built.
    fn read_row(path: &str) -> Result<(Option<MzCalibrationRow>, f64, f64, usize)> {
        let db = format!("{path}/analysis.tdf");
        let con =
            rusqlite::Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .with_context(|| format!("open {db}"))?;
        let n_samples: usize = con
            .query_row(
                "SELECT Value FROM GlobalMetadata WHERE Key = 'DigitizerNumSamples'",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let used: Vec<(i64, i64)> = match con.prepare(
            "SELECT MzCalibration, COUNT(*) FROM Frames GROUP BY MzCalibration \
             ORDER BY 2 DESC, 1",
        ) {
            Ok(mut st) => st
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<rusqlite::Result<_>>()?,
            Err(_) => return Ok((None, 0.0, 0.0, n_samples)),
        };
        if used.len() > 1 {
            warn!(
                rows = used.len(),
                "convert: frames reference several MzCalibration rows; using the most \
                 referenced for every frame"
            );
        }
        let Some(&(id, _)) = used.first() else {
            return Ok((None, 0.0, 0.0, n_samples));
        };
        let row: Option<MzCalibrationRow> = con
            .prepare(
                "SELECT ModelType, DigitizerTimebase, DigitizerDelay, T1, T2, dC1, dC2, \
                 C0, C1, C2, C3, C4 FROM MzCalibration WHERE Id = ?1",
            )?
            .query_map([id], |r| {
                let mut c = [0.0; 11];
                for (k, v) in c.iter_mut().enumerate() {
                    *v = r.get::<_, Option<f64>>(k + 1)?.unwrap_or(f64::NAN);
                }
                Ok((r.get(0)?, c))
            })?
            .next()
            .transpose()?
            .filter(|(_, c)| c.iter().all(|v| v.is_finite()));
        let median = |col: &str| -> Result<f64> {
            let mut v: Vec<f64> = con
                .prepare(&format!(
                    "SELECT {col} FROM Frames WHERE MzCalibration = ?1 AND {col} IS NOT NULL"
                ))?
                .query_map([id], |r| r.get::<_, f64>(0))?
                .collect::<rusqlite::Result<_>>()?;
            v.sort_by(|a, b| a.total_cmp(b));
            Ok(v.get(v.len() / 2).copied().unwrap_or(f64::NAN))
        };
        let (t1, t2) = (median("T1")?, median("T2")?);
        // A missing frame temperature leaves the factor at the calibration's own (cf = 1).
        let row = row.map(|(m, mut c)| {
            if !t1.is_finite() {
                c[4] = 0.0;
            }
            if !t2.is_finite() {
                c[5] = 0.0;
            }
            (m, c)
        });
        let t = |x: f64| if x.is_finite() { x } else { 0.0 };
        Ok((row, t(t1), t(t2), n_samples))
    }

    fn read(path: &str, linear: Tof2MzConverter) -> Self {
        match Self::read_row(path) {
            Ok((row, t1, t2, n)) => Self::from_parts(row, t1, t2, n, linear),
            Err(e) => {
                warn!(error = %e, "convert: MzCalibration not readable");
                Self::from_parts(None, 0.0, 0.0, 0, linear)
            }
        }
    }

    fn mz_fallback(&self, tof: f64) -> f64 {
        match &self.kind {
            TofMzKind::Model(model) => model.mz(tof),
            TofMzKind::Linear(l) => l.convert(tof),
        }
    }

    /// m/z of a fractional TOF index.
    fn mz(&self, tof: f64) -> f64 {
        if tof >= 0.0 && tof.fract() == 0.0 && (tof as usize) < self.table.len() {
            self.table[tof as usize]
        } else {
            self.mz_fallback(tof)
        }
    }

    /// m/z of an integer TOF index (centroiding).
    #[inline]
    fn mz_u32(&self, tof: u32) -> f64 {
        if (tof as usize) < self.table.len() {
            self.table[tof as usize]
        } else {
            self.mz_fallback(tof as f64)
        }
    }

    /// L2-resident lookup of the largest integer TOF step `d` from `t` with
    /// `table[t + d] - table[t] <= table[t] * mz_ppm * 1e-6`. Uses `u8::MAX` as a sentinel
    /// for exact float fallback.
    fn max_tof_gap(&self, mz_ppm: f64) -> Vec<u8> {
        if !(self.monotone && mz_ppm.is_finite() && mz_ppm >= 0.0) {
            return Vec::new();
        }
        let n = self.table.len();
        let mut gap = vec![u8::MAX; n];
        let mut u = 0usize;
        for (t, gslot) in gap.iter_mut().enumerate().take(n) {
            if u < t {
                u = t;
            }
            let prev = self.table[t];
            // Exact parenthesization of `prev * mz_ppm * 1e-6`.
            let tol = prev * mz_ppm * 1e-6;
            while u + 1 < n && self.table[u + 1] - prev <= tol {
                u += 1;
            }
            if u + 1 < n {
                let d = u - t;
                if d < u8::MAX as usize {
                    *gslot = d as u8;
                }
            }
        }
        gap
    }

    /// The fractional TOF index of an m/z.
    fn tof(&self, mz: f64) -> f64 {
        match &self.kind {
            TofMzKind::Model(model) => model.tof(mz),
            TofMzKind::Linear(l) => l.invert(mz),
        }
    }

    /// Which calibration this is, for a report.
    fn name(&self) -> &'static str {
        match &self.kind {
            TofMzKind::Model(_) => "MzCalibration model",
            TofMzKind::Linear(_) => "sqrt(m/z) linear between the acquisition range bounds",
        }
    }
}

/// One centroided spectrum: m/z-sorted peaks with a per-peak 1/K0.
#[derive(Debug, Default, PartialEq)]
struct Centroids {
    mz: Vec<f32>,
    inten: Vec<f32>,
    im: Vec<f32>,
}

/// Centroid raw `(tof_index, scan, intensity)` points in m/z x mobility.
///
/// Points are ordered by TOF (monotone in m/z) and joined into one m/z trace while each
/// neighbour is within `mz_ppm` of the previous one. Each trace is then ordered by scan
/// and split where two consecutive points are more than `im_gap_scans` scans apart. A
/// cluster yields its summed intensity and its intensity-weighted m/z and 1/K0, and is
/// dropped when it holds fewer than `min_points` raw points.
///
/// With `mz_valley` > 0, each such cluster is further cut at the valleys of its m/z
/// profile, and with `im_valley` > 0 each resulting piece at the valleys of its mobility
/// profile ([`valley_cuts`]). Every piece is a cluster of its own, floor included.
///
/// Single linkage, so a dense m/z region can chain two peaks together, and two ions of one
/// m/z whose mobility profiles touch without a scan gap merge, unless the valley splits
/// (both off by default) cut them apart again.
fn centroid_2d(
    pts: &mut [(u32, u32, u32)],
    mz_of: impl Fn(u32) -> f64,
    im_of: impl Fn(f64) -> f64,
    p: &TdfParams,
) -> Centroids {
    // Total order on the full tuple, so the result does not depend on the input order.
    pts.sort_unstable();
    let emit = |c: &[(u32, u32, u32)], peaks: &mut Vec<(f64, f32, f32)>| {
        if c.len() < p.min_points as usize {
            return;
        }
        let (mut w, mut wm, mut ws) = (0.0f64, 0.0f64, 0.0f64);
        for &(t, s, x) in c {
            let x = x as f64;
            w += x;
            wm += x * mz_of(t);
            ws += x * s as f64;
        }
        if w > 0.0 {
            peaks.push((wm / w, w as f32, im_of(ws / w) as f32));
        }
    };
    // Mobility valley split of one piece, then emit.
    let im_split = |c: &mut [(u32, u32, u32)], peaks: &mut Vec<(f64, f32, f32)>| {
        if p.im_valley <= 0.0 {
            return emit(c, peaks);
        }
        c.sort_unstable_by_key(|&(t, s, x)| (s, t, x));
        let cuts = valley_cuts(c, |q| q.1, |s| s as f64, |_| p.im_smooth_scans, p.im_valley);
        let mut a = 0;
        for b in cuts.into_iter().chain([c.len()]) {
            emit(&c[a..b], peaks);
            a = b;
        }
    };
    let mut peaks: Vec<(f64, f32, f32)> = Vec::new();
    let mut i = 0;
    while i < pts.len() {
        let mut j = i + 1;
        let mut prev = mz_of(pts[i].0);
        while j < pts.len() {
            let m = mz_of(pts[j].0);
            if m - prev > prev * p.mz_ppm * 1e-6 {
                break;
            }
            prev = m;
            j += 1;
        }
        let trace = &mut pts[i..j];
        trace.sort_unstable_by_key(|&(t, s, x)| (s, t, x));
        let mut k = 0;
        while k < trace.len() {
            let mut e = k + 1;
            while e < trace.len() && trace[e].1 - trace[e - 1].1 <= p.im_gap_scans {
                e += 1;
            }
            let cluster = &mut trace[k..e];
            if p.mz_valley > 0.0 {
                cluster.sort_unstable();
                let cuts = valley_cuts(
                    cluster,
                    |q| q.0,
                    &mz_of,
                    |m| m * p.mz_smooth_ppm * 1e-6,
                    p.mz_valley,
                );
                let mut a = 0;
                for b in cuts.into_iter().chain([cluster.len()]) {
                    im_split(&mut cluster[a..b], &mut peaks);
                    a = b;
                }
            } else {
                im_split(cluster, &mut peaks);
            }
            k = e;
        }
        i = j;
    }
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.total_cmp(&b.2)));
    Centroids {
        mz: peaks.iter().map(|p| p.0 as f32).collect(),
        inten: peaks.iter().map(|p| p.1).collect(),
        im: peaks.iter().map(|p| p.2).collect(),
    }
}

#[derive(Default)]
struct ValleyWork {
    prof: Vec<(usize, f64, f64)>,
    sm: Vec<f64>,
    rmax: Vec<f64>,
}

#[derive(Default)]
struct ValleyScratch {
    work: ValleyWork,
    mz_cuts: Vec<usize>,
    im_cuts: Vec<usize>,
}

/// Cut positions (indices into `c`, sorted by key) where one cluster is split at the
/// valleys of its profile along one axis: m/z (`convert.tdf_mz_valley`, key the TOF index)
/// or mobility (`convert.tdf_im_valley`, key the TIMS scan). Reuses `work` and `cuts`.
fn valley_cuts_into<T>(
    c: &[T],
    key_inten: impl Fn(&T) -> (u32, u32),
    pos: impl Fn(u32) -> f64,
    tol: impl Fn(f64) -> f64,
    valley: f64,
    work: &mut ValleyWork,
    cuts: &mut Vec<usize>,
) {
    cuts.clear();
    if c.len() < 3 {
        return;
    }
    work.prof.clear();
    for (i, q) in c.iter().enumerate() {
        let (k, inten) = key_inten(q);
        match work.prof.last_mut() {
            Some(l) if key_inten(&c[l.0]).0 == k => l.2 += inten as f64,
            _ => work.prof.push((i, pos(k), inten as f64)),
        }
    }
    let n = work.prof.len();
    if n < 3 {
        return;
    }
    // O(n x window) smoothing; clusters span tens to hundreds of TOF indices.
    work.sm.clear();
    work.sm.reserve(n);
    for (i, &(_, m, _)) in work.prof.iter().enumerate() {
        let t = tol(m);
        let w = |d: f64| if t > 0.0 { 1.0 - d / t } else { 1.0 };
        let mut s = 0.0;
        for q in work.prof[..i].iter().rev().take_while(|q| m - q.1 <= t) {
            s += q.2 * w(m - q.1);
        }
        for q in work.prof[i..].iter().take_while(|q| q.1 - m <= t) {
            s += q.2 * w(q.1 - m);
        }
        work.sm.push(s);
    }
    work.rmax.clear();
    work.rmax.extend_from_slice(&work.sm);
    for i in (0..n - 1).rev() {
        work.rmax[i] = work.rmax[i].max(work.rmax[i + 1]);
    }
    let mut lmax = work.sm[0];
    for m in 1..n - 1 {
        let sm_m = work.sm[m];
        if sm_m < work.sm[m - 1]
            && sm_m <= work.sm[m + 1]
            && sm_m < valley * lmax.min(work.rmax[m + 1])
        {
            cuts.push(work.prof[m].0);
            lmax = sm_m;
        } else {
            lmax = lmax.max(sm_m);
        }
    }
}

/// Cut positions (indices into `c`, sorted by `key`) where one cluster is split at the
/// valleys of its profile along one axis: m/z (`convert.tdf_mz_valley`, key the TOF index)
/// or mobility (`convert.tdf_im_valley`, key the TIMS scan). One function serves both axes.
///
/// The profile has one entry per distinct key, at position `pos(key)`, with the summed
/// intensity, smoothed with a triangular kernel of half-width `tol(position)`. A local
/// minimum is a cut when it is below `valley` times the smaller of the highest point since
/// the previous cut and the highest point after it; the minimum itself starts the
/// right-hand piece.
///
/// The right-hand hump is the maximum of the whole remainder, not the next hump only, so a
/// small shoulder between two large ions may stay joined to one of them.
fn valley_cuts(
    c: &[(u32, u32, u32)],
    key: impl Fn(&(u32, u32, u32)) -> u32,
    pos: impl Fn(u32) -> f64,
    tol: impl Fn(f64) -> f64,
    valley: f64,
) -> Vec<usize> {
    let mut work = ValleyWork::default();
    let mut cuts = Vec::new();
    valley_cuts_into(c, |q| (key(q), q.2), pos, tol, valley, &mut work, &mut cuts);
    cuts
}

#[inline(always)]
fn pack_pt(tof: u32, scan: u32, inten: u32) -> u64 {
    ((tof as u64) << PACK_TOF_SHIFT) | ((scan as u64) << PACK_SCAN_SHIFT) | (inten as u64)
}

#[inline(always)]
fn unpack_tof(w: u64) -> u32 {
    (w >> PACK_TOF_SHIFT) as u32
}

#[inline(always)]
fn unpack_scan(w: u64) -> u32 {
    ((w >> PACK_SCAN_SHIFT) & PACK_SCAN_MASK) as u32
}

#[inline(always)]
fn unpack_inten(w: u64) -> u32 {
    (w & PACK_INTEN_MASK) as u32
}

#[inline(always)]
fn scan_tof_inten_key(w: u64) -> u64 {
    ((w & (PACK_SCAN_MASK << PACK_SCAN_SHIFT)) << 20)
        | ((w >> PACK_TOF_SHIFT) << 32)
        | (w & PACK_INTEN_MASK)
}

/// Stable 2-pass LSD radix sort on the 20-bit TOF field of packed `(tof, scan, inten)` words.
fn radix_sort_packed(pts: &mut [u64], tmp: &mut Vec<u64>) {
    let n = pts.len();
    if n < RADIX_THRESHOLD || n > u32::MAX as usize {
        pts.sort_unstable();
        return;
    }
    let mut c0 = [0u32; RADIX_BUCKETS];
    let mut c1 = [0u32; RADIX_BUCKETS];
    for &w in pts.iter() {
        let tof = (w >> PACK_TOF_SHIFT) as usize;
        c0[tof & RADIX_MASK] += 1;
        c1[(tof >> RADIX_BITS) & RADIX_MASK] += 1;
    }
    let n32 = n as u32;
    let skip0 = c0.contains(&n32);
    let skip1 = c1.contains(&n32);
    if skip0 && skip1 {
        return;
    }
    if tmp.len() < n {
        tmp.resize(n, 0);
    }
    let buf = &mut tmp[..n];
    let scatter = |src: &[u64], dst: &mut [u64], counts: &mut [u32; RADIX_BUCKETS], shift: u32| {
        let mut sum = 0u32;
        for c in counts.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &w in src {
            let b = ((w >> shift) as usize) & RADIX_MASK;
            let pos = counts[b] as usize;
            counts[b] += 1;
            dst[pos] = w;
        }
    };
    match (skip0, skip1) {
        (false, false) => {
            scatter(pts, buf, &mut c0, PACK_TOF_SHIFT);
            scatter(buf, pts, &mut c1, PACK_TOF_SHIFT + RADIX_BITS);
        }
        (false, true) => {
            scatter(pts, buf, &mut c0, PACK_TOF_SHIFT);
            pts.copy_from_slice(buf);
        }
        (true, false) => {
            scatter(pts, buf, &mut c1, PACK_TOF_SHIFT + RADIX_BITS);
            pts.copy_from_slice(buf);
        }
        (true, true) => unreachable!(),
    }
}

struct CalTables<'a> {
    mz: &'a TofMzCalibration,
    im: &'a ScanImCalibration,
    max_tof_gap: &'a [u8],
    scan_im_lut: &'a [f32],
    p: &'a TdfParams,
}

#[derive(Default)]
struct CentroidScratch {
    packed_pts: Vec<u64>,
    radix_tmp: Vec<u64>,
    fallback_pts: Vec<(u32, u32, u32)>,
    trace_peaks: Vec<(f64, f32, f32, bool)>,
    all_peaks: Vec<(f64, f32, f32)>,
    valley: ValleyScratch,
}

#[derive(Default)]
struct ConvertScratch {
    frame: FrameScratch,
    centroid: CentroidScratch,
}

struct ScratchPool(Mutex<Vec<ConvertScratch>>);

struct ScratchGuard<'a> {
    pool: &'a ScratchPool,
    scratch: Option<ConvertScratch>,
}

impl<'a> ScratchGuard<'a> {
    fn take(pool: &'a ScratchPool) -> Self {
        let scratch = pool
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        Self {
            pool,
            scratch: Some(scratch),
        }
    }
}

impl std::ops::Deref for ScratchGuard<'_> {
    type Target = ConvertScratch;

    fn deref(&self) -> &Self::Target {
        self.scratch.as_ref().expect("scratch present until drop")
    }
}

impl std::ops::DerefMut for ScratchGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.scratch.as_mut().expect("scratch present until drop")
    }
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            self.pool
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(scratch);
        }
    }
}

#[inline]
fn emit_cluster<T: Copy>(
    c: &[T],
    unpack: impl Fn(T) -> (u32, u32, u32),
    cal: &CalTables<'_>,
    out: &mut Vec<(f64, f32, f32, bool)>,
) {
    if c.len() < cal.p.min_points as usize {
        return;
    }
    if c.len() == 1 {
        let (t, s, x) = unpack(c[0]);
        if x == 0 {
            return;
        }
        let xf = x as f64;
        let raw_mz = cal.mz.mz_u32(t);
        let m = if x.is_power_of_two() {
            raw_mz
        } else {
            (xf * raw_mz) / xf
        };
        let im_val = if (s as usize) < cal.scan_im_lut.len() {
            cal.scan_im_lut[s as usize]
        } else {
            cal.im.im(s as f64) as f32
        };
        out.push((m, x as f32, im_val, true));
        return;
    }
    let (t0, s0, x0) = unpack(c[0]);
    let mut prev_t = t0;
    let mut prev_mz = cal.mz.mz_u32(t0);
    let mut w = x0 as f64;
    let mut wm = w * prev_mz;
    let mut ws = w * s0 as f64;
    let mut w_int = x0 as u64;
    let mut same_scan = true;
    for &item in &c[1..] {
        let (t, s, x) = unpack(item);
        if t != prev_t {
            prev_t = t;
            prev_mz = cal.mz.mz_u32(t);
        }
        if s != s0 {
            same_scan = false;
        }
        w_int = w_int.saturating_add(x as u64);
        let xf = x as f64;
        w += xf;
        wm += xf * prev_mz;
        ws += xf * s as f64;
    }
    if w > 0.0 {
        let m = wm / w;
        let im_val = if same_scan
            && (s0 as usize) < cal.scan_im_lut.len()
            && w_int < (1u64 << 53)
            && w_int.saturating_mul(s0 as u64) < (1u64 << 53)
        {
            cal.scan_im_lut[s0 as usize]
        } else {
            cal.im.im(ws / w) as f32
        };
        out.push((m, w as f32, im_val, false));
    }
}

fn im_split_packed(
    c: &mut [u64],
    already_scan_sorted: bool,
    cal: &CalTables<'_>,
    valley: &mut ValleyScratch,
    out: &mut Vec<(f64, f32, f32, bool)>,
) {
    let unpack = |w: u64| (unpack_tof(w), unpack_scan(w), unpack_inten(w));
    if cal.p.im_valley <= 0.0 || c.len() < 3 {
        emit_cluster(c, unpack, cal, out);
        return;
    }
    if !already_scan_sorted {
        c.sort_unstable_by_key(|&w| scan_tof_inten_key(w));
    }
    valley_cuts_into(
        c,
        |&w| (unpack_scan(w), unpack_inten(w)),
        |s| s as f64,
        |_| cal.p.im_smooth_scans,
        cal.p.im_valley,
        &mut valley.work,
        &mut valley.im_cuts,
    );
    let mut a = 0;
    for b in valley
        .im_cuts
        .iter()
        .copied()
        .chain(std::iter::once(c.len()))
    {
        emit_cluster(&c[a..b], unpack, cal, out);
        a = b;
    }
}

fn im_split_tuple(
    c: &mut [(u32, u32, u32)],
    already_scan_sorted: bool,
    cal: &CalTables<'_>,
    valley: &mut ValleyScratch,
    out: &mut Vec<(f64, f32, f32, bool)>,
) {
    let unpack = |q: (u32, u32, u32)| q;
    if cal.p.im_valley <= 0.0 || c.len() < 3 {
        emit_cluster(c, unpack, cal, out);
        return;
    }
    if !already_scan_sorted {
        c.sort_unstable_by_key(|&(t, s, x)| (s, t, x));
    }
    valley_cuts_into(
        c,
        |q| (q.1, q.2),
        |s| s as f64,
        |_| cal.p.im_smooth_scans,
        cal.p.im_valley,
        &mut valley.work,
        &mut valley.im_cuts,
    );
    let mut a = 0;
    for b in valley
        .im_cuts
        .iter()
        .copied()
        .chain(std::iter::once(c.len()))
    {
        emit_cluster(&c[a..b], unpack, cal, out);
        a = b;
    }
}

fn flush_trace_direct(
    trace_peaks: &mut [(f64, f32, f32, bool)],
    last_emitted: &mut Option<(f64, f32)>,
    out: &mut Centroids,
) {
    if trace_peaks.len() > 1 {
        trace_peaks.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.total_cmp(&b.2)));
    }
    for &(m, w, im_v, _) in trace_peaks.iter() {
        if let Some((lm, lim)) = *last_emitted {
            debug_assert!(
                !m.total_cmp(&lm).then(im_v.total_cmp(&lim)).is_lt(),
                "non-monotone direct_emit: prev=({lm}, {lim}) cur=({m}, {im_v})"
            );
        }
        *last_emitted = Some((m, im_v));
        out.mz.push(m as f32);
        out.inten.push(w);
        out.im.push(im_v);
    }
}

fn finish_all_peaks(all_peaks: &mut [(f64, f32, f32)], out: &mut Centroids) {
    all_peaks.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.total_cmp(&b.2)));
    out.mz.reserve(all_peaks.len());
    out.inten.reserve(all_peaks.len());
    out.im.reserve(all_peaks.len());
    for &(m, w, im_v) in all_peaks.iter() {
        out.mz.push(m as f32);
        out.inten.push(w);
        out.im.push(im_v);
    }
}

fn walk_sorted_packed_traces(
    pts: &mut [u64],
    cal: &CalTables<'_>,
    valley: &mut ValleyScratch,
    trace_peaks: &mut Vec<(f64, f32, f32, bool)>,
    mut on_trace: impl FnMut(&mut Vec<(f64, f32, f32, bool)>),
) {
    if pts.is_empty() {
        return;
    }
    let last_tof = unpack_tof(pts[pts.len() - 1]);
    let use_gap_lut = !cal.max_tof_gap.is_empty() && (last_tof as usize) < cal.max_tof_gap.len();
    let min_points = cal.p.min_points as usize;
    let mut i = 0;
    while i < pts.len() {
        let mut j = i + 1;
        if use_gap_lut {
            let mut prev_tof = unpack_tof(pts[i]);
            while j < pts.len() {
                let cur_tof = unpack_tof(pts[j]);
                let dt = cur_tof - prev_tof;
                if dt != 0 {
                    let g = cal.max_tof_gap[prev_tof as usize];
                    if g != u8::MAX {
                        if dt > g as u32 {
                            break;
                        }
                    } else {
                        let pm = cal.mz.mz_u32(prev_tof);
                        let cm = cal.mz.mz_u32(cur_tof);
                        if cm - pm > pm * cal.p.mz_ppm * 1e-6 {
                            break;
                        }
                    }
                    prev_tof = cur_tof;
                }
                j += 1;
            }
        } else {
            let mut prev = cal.mz.mz_u32(unpack_tof(pts[i]));
            while j < pts.len() {
                let m = cal.mz.mz_u32(unpack_tof(pts[j]));
                if m - prev > prev * cal.p.mz_ppm * 1e-6 {
                    break;
                }
                prev = m;
                j += 1;
            }
        }
        if j - i < min_points {
            i = j;
            continue;
        }
        let trace = &mut pts[i..j];
        if trace.len() > 1
            && trace
                .windows(2)
                .any(|w| scan_tof_inten_key(w[0]) > scan_tof_inten_key(w[1]))
        {
            trace.sort_unstable_by_key(|&w| scan_tof_inten_key(w));
        }
        trace_peaks.clear();
        let mut k = 0;
        while k < trace.len() {
            let mut e = k + 1;
            while e < trace.len()
                && unpack_scan(trace[e]) - unpack_scan(trace[e - 1]) <= cal.p.im_gap_scans
            {
                e += 1;
            }
            if e - k < min_points {
                k = e;
                continue;
            }
            let cluster = &mut trace[k..e];
            if cal.p.mz_valley > 0.0 && cluster.len() >= 3 {
                cluster.sort_unstable();
                valley_cuts_into(
                    cluster,
                    |&w| (unpack_tof(w), unpack_inten(w)),
                    |t| cal.mz.mz_u32(t),
                    |m| m * cal.p.mz_smooth_ppm * 1e-6,
                    cal.p.mz_valley,
                    &mut valley.work,
                    &mut valley.mz_cuts,
                );
                let mz_cuts = std::mem::take(&mut valley.mz_cuts);
                let mut a = 0;
                for b in mz_cuts
                    .iter()
                    .copied()
                    .chain(std::iter::once(cluster.len()))
                {
                    im_split_packed(&mut cluster[a..b], false, cal, valley, trace_peaks);
                    a = b;
                }
                valley.mz_cuts = mz_cuts;
            } else {
                im_split_packed(cluster, true, cal, valley, trace_peaks);
            }
            k = e;
        }
        if !trace_peaks.is_empty() {
            on_trace(trace_peaks);
        }
        i = j;
    }
}

fn centroid_2d_packed(cal: &CalTables<'_>, scratch: &mut CentroidScratch) -> Centroids {
    if scratch.packed_pts.is_empty() {
        return Centroids::default();
    }
    radix_sort_packed(&mut scratch.packed_pts, &mut scratch.radix_tmp);
    let last_tof = unpack_tof(scratch.packed_pts[scratch.packed_pts.len() - 1]);
    let direct_emit =
        cal.mz.monotone && cal.p.mz_ppm >= 1e-3 && (last_tof as usize) < cal.mz.table.len();
    let mut out = Centroids::default();
    if direct_emit {
        let est = scratch.packed_pts.len() / 8;
        out.mz.reserve(est);
        out.inten.reserve(est);
        out.im.reserve(est);
        let mut last_emitted: Option<(f64, f32)> = None;
        walk_sorted_packed_traces(
            &mut scratch.packed_pts,
            cal,
            &mut scratch.valley,
            &mut scratch.trace_peaks,
            |tp| flush_trace_direct(tp, &mut last_emitted, &mut out),
        );
    } else {
        scratch.all_peaks.clear();
        walk_sorted_packed_traces(
            &mut scratch.packed_pts,
            cal,
            &mut scratch.valley,
            &mut scratch.trace_peaks,
            |tp| {
                scratch
                    .all_peaks
                    .extend(tp.iter().map(|&(m, w, im_v, _)| (m, w, im_v)));
            },
        );
        finish_all_peaks(&mut scratch.all_peaks, &mut out);
    }
    out
}

fn centroid_2d_tuples_with_lut(cal: &CalTables<'_>, scratch: &mut CentroidScratch) -> Centroids {
    if scratch.fallback_pts.is_empty() {
        return Centroids::default();
    }
    scratch.fallback_pts.sort_unstable();
    let last_tof = scratch.fallback_pts[scratch.fallback_pts.len() - 1].0;
    let use_gap_lut = !cal.max_tof_gap.is_empty() && (last_tof as usize) < cal.max_tof_gap.len();
    let direct_emit =
        cal.mz.monotone && cal.p.mz_ppm >= 1e-3 && (last_tof as usize) < cal.mz.table.len();
    let mut out = Centroids::default();
    let mut last_emitted: Option<(f64, f32)> = None;
    if direct_emit {
        let est = scratch.fallback_pts.len() / 8;
        out.mz.reserve(est);
        out.inten.reserve(est);
        out.im.reserve(est);
    } else {
        scratch.all_peaks.clear();
    }
    let min_points = cal.p.min_points as usize;
    let pts = &mut scratch.fallback_pts;
    let mut i = 0;
    while i < pts.len() {
        let mut j = i + 1;
        if use_gap_lut {
            let mut prev_tof = pts[i].0;
            while j < pts.len() {
                let cur_tof = pts[j].0;
                let dt = cur_tof - prev_tof;
                if dt != 0 {
                    let g = cal.max_tof_gap[prev_tof as usize];
                    if g != u8::MAX {
                        if dt > g as u32 {
                            break;
                        }
                    } else {
                        let pm = cal.mz.mz_u32(prev_tof);
                        let cm = cal.mz.mz_u32(cur_tof);
                        if cm - pm > pm * cal.p.mz_ppm * 1e-6 {
                            break;
                        }
                    }
                    prev_tof = cur_tof;
                }
                j += 1;
            }
        } else {
            let mut prev = cal.mz.mz_u32(pts[i].0);
            while j < pts.len() {
                let m = cal.mz.mz_u32(pts[j].0);
                if m - prev > prev * cal.p.mz_ppm * 1e-6 {
                    break;
                }
                prev = m;
                j += 1;
            }
        }
        if j - i < min_points {
            i = j;
            continue;
        }
        let trace = &mut pts[i..j];
        if trace.len() > 1
            && trace
                .windows(2)
                .any(|w| (w[0].1, w[0].0, w[0].2) > (w[1].1, w[1].0, w[1].2))
        {
            trace.sort_unstable_by_key(|&(t, s, x)| (s, t, x));
        }
        scratch.trace_peaks.clear();
        let mut k = 0;
        while k < trace.len() {
            let mut e = k + 1;
            while e < trace.len() && trace[e].1 - trace[e - 1].1 <= cal.p.im_gap_scans {
                e += 1;
            }
            if e - k < min_points {
                k = e;
                continue;
            }
            let cluster = &mut trace[k..e];
            if cal.p.mz_valley > 0.0 && cluster.len() >= 3 {
                cluster.sort_unstable();
                valley_cuts_into(
                    cluster,
                    |q| (q.0, q.2),
                    |t| cal.mz.mz_u32(t),
                    |m| m * cal.p.mz_smooth_ppm * 1e-6,
                    cal.p.mz_valley,
                    &mut scratch.valley.work,
                    &mut scratch.valley.mz_cuts,
                );
                let mz_cuts = std::mem::take(&mut scratch.valley.mz_cuts);
                let mut a = 0;
                for b in mz_cuts
                    .iter()
                    .copied()
                    .chain(std::iter::once(cluster.len()))
                {
                    im_split_tuple(
                        &mut cluster[a..b],
                        false,
                        cal,
                        &mut scratch.valley,
                        &mut scratch.trace_peaks,
                    );
                    a = b;
                }
                scratch.valley.mz_cuts = mz_cuts;
            } else {
                im_split_tuple(
                    cluster,
                    true,
                    cal,
                    &mut scratch.valley,
                    &mut scratch.trace_peaks,
                );
            }
            k = e;
        }
        if !scratch.trace_peaks.is_empty() {
            if direct_emit {
                flush_trace_direct(&mut scratch.trace_peaks, &mut last_emitted, &mut out);
            } else {
                scratch.all_peaks.extend(
                    scratch
                        .trace_peaks
                        .iter()
                        .map(|&(m, w, im_v, _)| (m, w, im_v)),
                );
            }
        }
        i = j;
    }
    if !direct_emit {
        finish_all_peaks(&mut scratch.all_peaks, &mut out);
    }
    out
}

/// Keep the `top` most intense peaks (0 = all), in m/z order.
///
/// The selection is the one the mzML path uses ([`top_n_by_intensity`]: intensity
/// descending, the lower index on ties). The kept peaks then return to index order, which
/// is m/z order here because [`centroid_2d`] emits them sorted.
fn cap(c: Centroids, top: usize) -> Centroids {
    if top == 0 || c.mz.len() <= top {
        return c;
    }
    let mut idx = top_n_by_intensity(&c.inten, top);
    idx.sort_unstable();
    Centroids {
        mz: idx.iter().map(|&k| c.mz[k]).collect(),
        inten: idx.iter().map(|&k| c.inten[k]).collect(),
        im: idx.iter().map(|&k| c.im[k]).collect(),
    }
}

struct Ctx {
    mz: TofMzCalibration,
    im: ScanImCalibration,
    max_tof_gap: Vec<u8>,
    scan_im_lut: Vec<f32>,
    p: TdfParams,
    top_ms1: usize,
    top_ms2: usize,
    /// The run's MS1 noise filter under `convert.tdf_ms1_denoise`, and the MS1 points it
    /// was given and kept.
    ms1: Option<Ms1Denoise>,
    ms1_points: AtomicU64,
    ms1_kept: AtomicU64,
}

/// Unpack a frame's scan range into either `packed` or `fallback` without allocating a `Frame`.
/// Returns `Ok(true)` when points were written into `fallback`, `Ok(false)` when in `packed`.
fn unpack_scans_to_scratch(
    decoded: &DecodedFrame<'_>,
    scans: std::ops::Range<usize>,
    packed: &mut Vec<u64>,
    fallback: &mut Vec<(u32, u32, u32)>,
    force_tuple: bool,
) -> Result<bool, FrameReaderError> {
    packed.clear();
    fallback.clear();
    let count = decoded.peak_count_in_scans(scans.clone());
    if count == 0 {
        return Ok(force_tuple);
    }
    let mut use_tuple = force_tuple || decoded.scan_count() >= PACK_MAX_SCANS;
    if use_tuple {
        fallback.reserve(count);
    } else {
        packed.reserve(count);
    }
    decoded.visit_scan_range(scans, |s, tofs, intens| {
        if !use_tuple && tofs[tofs.len() - 1] > PACK_MAX_TOF {
            fallback.reserve(count);
            for &w in packed.iter() {
                fallback.push((unpack_tof(w), unpack_scan(w), unpack_inten(w)));
            }
            packed.clear();
            use_tuple = true;
        }
        if use_tuple {
            for (&t, &x) in tofs.iter().zip(intens) {
                fallback.push((t, s, x));
            }
        } else {
            let s_bits = (s as u64) << PACK_SCAN_SHIFT;
            for (&t, &x) in tofs.iter().zip(intens) {
                packed.push(((t as u64) << PACK_TOF_SHIFT) | s_bits | (x as u64));
            }
        }
    })?;
    Ok(use_tuple)
}

/// The 1/K0 bounds `(low, high)` of a quad slot over the scans `[s0, s1)`: the 1/K0 of its
/// first scan and of its last, `s1 - 1`. `s1` is exclusive (timsrust's `scan_ends`, as
/// `ms1_denoise::padded_scans` reads it), so its own 1/K0 lies one scan outside the slot.
fn slot_im_bounds(im_of: impl Fn(f64) -> f64, s0: usize, s1: usize) -> (f32, f32) {
    let last = s1.saturating_sub(1).max(s0);
    let (a, b) = (im_of(s0 as f64), im_of(last as f64));
    (a.min(b) as f32, a.max(b) as f32)
}

impl Ctx {
    fn spectrum_decoded(
        &self,
        decoded: &DecodedFrame<'_>,
        scans: std::ops::Range<usize>,
        top: usize,
        denoise: Option<&Ms1Denoise>,
        scratch: &mut CentroidScratch,
    ) -> Result<Centroids, FrameReaderError> {
        let cal = CalTables {
            mz: &self.mz,
            im: &self.im,
            max_tof_gap: &self.max_tof_gap,
            scan_im_lut: &self.scan_im_lut,
            p: &self.p,
        };
        let n_scans = decoded.scan_count();
        let use_tuple = if let Some(d) = denoise {
            unpack_scans_to_scratch(
                decoded,
                scans,
                &mut scratch.packed_pts,
                &mut scratch.fallback_pts,
                true,
            )?;
            self.ms1_points
                .fetch_add(scratch.fallback_pts.len() as u64, Ordering::Relaxed);
            d.apply(&mut scratch.fallback_pts, n_scans);
            self.ms1_kept
                .fetch_add(scratch.fallback_pts.len() as u64, Ordering::Relaxed);
            if n_scans < PACK_MAX_SCANS
                && scratch
                    .fallback_pts
                    .iter()
                    .all(|&(t, _, _)| t <= PACK_MAX_TOF)
            {
                scratch.packed_pts.clear();
                scratch.packed_pts.reserve(scratch.fallback_pts.len());
                for &(t, s, x) in &scratch.fallback_pts {
                    scratch.packed_pts.push(pack_pt(t, s, x));
                }
                false
            } else {
                true
            }
        } else {
            unpack_scans_to_scratch(
                decoded,
                scans,
                &mut scratch.packed_pts,
                &mut scratch.fallback_pts,
                false,
            )?
        };
        // Raw detector counts: `intensity_correction_factor` (accumulation-time
        // normalisation) is ignored, which is exact while frames share one ramp time.
        let c = if use_tuple {
            centroid_2d_tuples_with_lut(&cal, scratch)
        } else {
            centroid_2d_packed(&cal, scratch)
        };
        Ok(cap(c, top))
    }

    fn frame_decoded(
        &self,
        decoded: &DecodedFrame<'_>,
        scratch: &mut CentroidScratch,
    ) -> Result<Vec<Decoded>, FrameReaderError> {
        let f = decoded.header();
        let rt_s = f.rt_in_seconds;
        if !rt_s.is_finite() {
            return Ok(vec![Decoded::BadRt {
                id: format!("frame={}", f.index),
                rt_s,
            }]);
        }
        match f.ms_level {
            MSLevel::MS1 => {
                let c = self.spectrum_decoded(
                    decoded,
                    0..usize::MAX,
                    self.top_ms1,
                    self.ms1.as_ref(),
                    scratch,
                )?;
                Ok(vec![Decoded::Ms1 {
                    rt_s,
                    mz: c.mz,
                    inten: c.inten,
                    im: Some(c.im),
                    nonfinite_peaks: 0,
                }])
            }
            MSLevel::MS2 => {
                let q = &f.quadrupole_settings;
                let mut out = Vec::with_capacity(q.len());
                for k in 0..q.len() {
                    let (s0, s1) = (q.scan_starts[k], q.scan_ends[k]);
                    let c = self.spectrum_decoded(decoded, s0..s1, self.top_ms2, None, scratch)?;
                    let (im_lo, im_hi) = slot_im_bounds(|s| self.im.im(s), s0, s1);
                    let half = q.isolation_width[k] / 2.0;
                    let target = q.isolation_mz[k];
                    out.push(Decoded::Ms2(Box::new(Ms2Row {
                        rt_s,
                        id: format!("frame={} slot={k}", f.index),
                        mz: c.mz,
                        inten: c.inten,
                        nonfinite_peaks: 0,
                        wt: target,
                        wl: target - half,
                        wu: target + half,
                        pmz: Some(target),
                        pz: None,
                        im: Some(c.im),
                        im_lo: Some(im_lo),
                        im_hi: Some(im_hi),
                        target_only: None,
                        widened: false,
                    })));
                }
                Ok(out)
            }
            MSLevel::Unknown => Ok(vec![Decoded::Other]),
        }
    }

    fn decode_and_centroid(
        &self,
        reader: &FrameReader,
        path: &str,
        i: usize,
        scratch: &mut ConvertScratch,
    ) -> Result<Vec<Decoded>> {
        let decoded = reader
            .decode_into(i, &mut scratch.frame)
            .map_err(|e| anyhow!("{path}: frame {i}: {e}"))?;
        self.frame_decoded(&decoded, &mut scratch.centroid)
            .map_err(|e| anyhow!("{path}: frame {i}: {e}"))
    }
}

/// A diaPASEF `.d` opened for decoding: the frame reader with the TOF -> m/z and
/// scan -> 1/K0 calibration that convert centroids with. Retrace reads the raw events
/// through the same handle ([`RawTdf::tof_of`], [`RawTdf::im_of_scan`]), so raw events,
/// centroids and every 1/K0 derived from them share one m/z and one 1/K0 scale.
pub(crate) struct RawTdf {
    pub(crate) reader: FrameReader,
    mz: TofMzCalibration,
    im: ScanImCalibration,
}

impl RawTdf {
    /// Frame `i` with its peaks (frames recorded without peaks are read as empty natively).
    pub(crate) fn frame(&self, i: usize) -> Result<Frame, FrameReaderError> {
        self.reader.get(i)
    }

    /// Decode frame `i` into reusable `scratch` without allocating a `Frame`.
    pub(crate) fn decode_into<'a>(
        &'a self,
        i: usize,
        scratch: &'a mut FrameScratch,
    ) -> Result<DecodedFrame<'a>, FrameReaderError> {
        self.reader.decode_into(i, scratch)
    }

    /// The fractional TOF index of an m/z: the inverse of the converter convert uses.
    pub(crate) fn tof_of(&self, mz: f64) -> f64 {
        self.mz.tof(mz)
    }

    /// The m/z of a (fractional) TOF index, as convert computes it.
    pub(crate) fn mz_of(&self, tof: f64) -> f64 {
        self.mz.mz(tof)
    }

    /// The 1/K0 of a TIMS scan index, as convert computes it.
    pub(crate) fn im_of_scan(&self, scan: f64) -> f64 {
        self.im.im(scan)
    }

    /// The scan -> 1/K0 calibration in use, named for a report.
    pub(crate) fn im_calibration(&self) -> &'static str {
        self.im.name()
    }

    pub(crate) fn open(path: &str) -> Result<Self> {
        let meta = MetadataReader::new(path).map_err(|e| anyhow!("{path}: {e}"))?;
        let reader = FrameReader::new(path).map_err(|e| anyhow!("{path}: {e}"))?;
        match reader.get_acquisition() {
            AcquisitionType::DIAPASEF => {}
            other => bail!(
                "{path}: acquisition type {other:?}. The native timsTOF reader handles \
                 diaPASEF only, and the input routing sends every other Bruker .d to \
                 msconvert, so the file changed or its frame table is unusual. Convert it to \
                 mzML with msconvert and pass the mzML."
            ),
        }
        let empty = reader.empty_frame_count();
        if empty > 0 {
            info!(
                frames = empty,
                "timsTOF: frames recorded without peaks are read as empty frames"
            );
        }
        Ok(Self {
            im: ScanImCalibration::read(path, meta.im_converter)?,
            mz: TofMzCalibration::read(path, meta.mz_converter),
            reader,
        })
    }
}

fn drain_batch(
    ready: Vec<Result<Vec<Decoded>>>,
    emitted: &mut usize,
    sink: &mut impl FnMut(u32, Decoded) -> Result<()>,
) -> Result<()> {
    for spectra in ready {
        for d in spectra? {
            sink(*emitted as u32, d)?;
            *emitted += 1;
        }
    }
    Ok(())
}

/// Decode `path` frame by frame and hand every spectrum to `sink` with its scan index
/// (the emission ordinal). `max_frames > 0` reads only the first frames of the run: on this
/// path `--max-spectra` counts frames, not spectra. Returns the number of spectra emitted.
pub(super) fn drive(
    path: &str,
    max_frames: usize,
    p: &TdfParams,
    top_ms1: usize,
    top_ms2: usize,
    mut sink: impl FnMut(u32, Decoded) -> Result<()>,
) -> Result<usize> {
    let RawTdf { reader, mz, im } = RawTdf::open(path)?;
    // The MS1 filter's window gate is built once per run, from its diaPASEF windows and
    // the scan count of its first frame.
    let ms1 = if p.ms1_denoise {
        let n_scans = match reader.len() {
            0 => 0,
            _ => {
                let mut scratch = FrameScratch::new();
                reader
                    .decode_into(0, &mut scratch)
                    .map_err(|e| anyhow!("{path}: frame 0: {e}"))?
                    .scan_count()
            }
        };
        let windows = reader.get_dia_windows().unwrap_or_default();
        Some(Ms1Denoise::new(
            &windows,
            n_scans,
            |m| mz.tof(m),
            |s| im.im(s),
        ))
    } else {
        None
    };
    let max_tof_gap = mz.max_tof_gap(p.mz_ppm);
    let scan_im_lut = im.scan_lut(reader.max_scan_count());
    let ctx = Ctx {
        mz,
        im,
        max_tof_gap,
        scan_im_lut,
        p: *p,
        top_ms1,
        top_ms2,
        ms1,
        ms1_points: AtomicU64::new(0),
        ms1_kept: AtomicU64::new(0),
    };
    let n = match max_frames {
        0 => reader.len(),
        m => m.min(reader.len()),
    };
    info!(frames = n, params = ?p, mz_calibration = ctx.mz.name(), "convert: decoding timsTOF frames");
    let mut emitted = 0usize;
    let threads = rayon::current_num_threads();
    if threads <= 1 {
        let mut scratch = ConvertScratch::default();
        for i in 0..n {
            for d in ctx.decode_and_centroid(&reader, path, i, &mut scratch)? {
                sink(emitted as u32, d)?;
                emitted += 1;
            }
        }
    } else {
        let batch_size = (threads * 2).clamp(32, 128);
        let pool = ScratchPool(Mutex::new(Vec::with_capacity(threads)));
        let cancel = AtomicBool::new(false);
        let decode_batch = |start: usize, end: usize| -> Vec<Result<Vec<Decoded>>> {
            let len = end - start;
            let mut order = Vec::with_capacity(len);
            let mut tail = Vec::new();
            for i in start..end {
                if reader
                    .frame_header(i)
                    .is_ok_and(|f| f.ms_level == MSLevel::MS1)
                {
                    order.push(i);
                } else {
                    tail.push(i);
                }
            }
            order.extend(tail);
            let results: Vec<(usize, Result<Vec<Decoded>>)> = order
                .into_par_iter()
                .map_init(
                    || ScratchGuard::take(&pool),
                    |g, i| {
                        if cancel.load(Ordering::Relaxed) {
                            return (i - start, Ok(Vec::new()));
                        }
                        (i - start, ctx.decode_and_centroid(&reader, path, i, g))
                    },
                )
                .collect();
            let mut ordered: Vec<Option<Result<Vec<Decoded>>>> = (0..len).map(|_| None).collect();
            for (idx, res) in results {
                ordered[idx] = Some(res);
            }
            ordered
                .into_iter()
                .map(|slot| slot.expect("every batch frame scheduled once"))
                .collect()
        };
        if n > 0 {
            let first_end = batch_size.min(n);
            let mut prev = Some(decode_batch(0, first_end));
            let mut start = first_end;
            while start < n {
                let end = (start + batch_size).min(n);
                let ready = prev.take().expect("previous batch populated");
                if ready.iter().any(Result::is_err) {
                    drain_batch(ready, &mut emitted, &mut sink)?;
                    break;
                }
                let mut next_batch: Option<Vec<Result<Vec<Decoded>>>> = None;
                let mut drain_res: Result<()> = Ok(());
                rayon::in_place_scope(|s| {
                    s.spawn(|_| {
                        next_batch = Some(decode_batch(start, end));
                    });
                    drain_res = drain_batch(ready, &mut emitted, &mut sink);
                    if drain_res.is_err() {
                        cancel.store(true, Ordering::Relaxed);
                    }
                });
                drain_res?;
                prev = next_batch;
                start = end;
            }
            if let Some(ready) = prev {
                drain_batch(ready, &mut emitted, &mut sink)?;
            }
        }
    }
    if let Some(d) = &ctx.ms1 {
        let (points, kept) = (
            ctx.ms1_points.load(Ordering::Relaxed),
            ctx.ms1_kept.load(Ordering::Relaxed),
        );
        info!(
            points,
            kept,
            kept_pct = 100.0 * kept as f64 / points.max(1) as f64,
            window_gate = d.gated(),
            "convert: MS1 noise filter (convert.tdf_ms1_denoise)"
        );
    }
    Ok(emitted)
}

/// MS2 frames [`load`] decodes, spread evenly over the run.
pub const LOAD_FRAMES: usize = 256;

/// The MS2 load of a diaPASEF run, from `LOAD_FRAMES` (256) of its MS2 frames spread evenly over
/// the run and centroided with the run's settings: how much of the fragment signal
/// `convert.tdf_min_points` 2 would drop. What `"auto"` decides on (docs/35_diapasef.md,
/// "Automatic centroid floor").
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct TdfLoad {
    /// MS2 frames in the run, and of them decoded.
    pub ms2_frames: usize,
    pub sampled_frames: usize,
    /// Slot spectra of the sampled frames.
    pub spectra: u64,
    /// Centroids of those spectra at `tdf_min_points` 1, and of them the ones below 2 raw
    /// points (a single ion event), which `tdf_min_points` 2 drops.
    pub centroids: u64,
    pub single_ion: u64,
    /// Summed intensity of those centroids, and of the single-ion ones.
    pub intensity: f64,
    pub single_ion_intensity: f64,
}

impl TdfLoad {
    /// The share of MS2 centroids that are single ion events.
    pub fn single_ion_share(&self) -> f64 {
        self.single_ion as f64 / self.centroids.max(1) as f64
    }

    /// The share of MS2 intensity in single ion events.
    pub fn single_ion_intensity_share(&self) -> f64 {
        self.single_ion_intensity / self.intensity.max(f64::MIN_POSITIVE)
    }

    /// Centroids of at least 2 raw points per MS2 spectrum (what `tdf_min_points` 2 keeps).
    pub fn multi_point_per_spectrum(&self) -> f64 {
        (self.centroids - self.single_ion) as f64 / self.spectra.max(1) as f64
    }

    /// Summed MS2 intensity per spectrum.
    pub fn intensity_per_spectrum(&self) -> f64 {
        self.intensity / self.spectra.max(1) as f64
    }

    /// Every measure, for a log line and the manifest.
    pub fn report(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap_or_default();
        if let Some(o) = v.as_object_mut() {
            o.insert("single_ion_share".into(), self.single_ion_share().into());
            o.insert(
                "single_ion_intensity_share".into(),
                self.single_ion_intensity_share().into(),
            );
            o.insert(
                "multi_point_per_spectrum".into(),
                self.multi_point_per_spectrum().into(),
            );
            o.insert(
                "intensity_per_spectrum".into(),
                self.intensity_per_spectrum().into(),
            );
        }
        v
    }
}

/// `convert.tdf_min_points = "auto"` chooses 2 when the runs' median share of MS2 intensity in
/// single ion events ([`TdfLoad::single_ion_intensity_share`]) is below this, and 1 otherwise.
///
/// Measured on 256 sampled MS2 frames of two runs per set (one where the set has one): 0.72-0.89
/// on the low-input sets (200 pg HeLa and its blanks, 1 ng HeLa/E. coli, 250 pg 5-min Ultra,
/// three single-cell HeLa plates), 0.15-0.41 on the bulk sets (ProteoBench HYE, 50 ng 5-min
/// Ultra 2, the E. coli entrapment run, a synthetic HLA-I pool, 60-min A549/K562). The threshold
/// sits closer to the bulk side because the costs are not symmetric: 2 on a low-input run lost
/// 18-74% of the precursors, 1 on a bulk run costs memory and wall.
pub const AUTO_SINGLE_ION_INTENSITY_SHARE: f64 = 0.5;

/// `convert.tdf_min_points = "auto"` chooses 2, whatever the load, for a search whose library
/// holds more precursors than this (or, built from the FASTA, digests non- or semi-specifically).
///
/// Immunopeptidomics searches are the case: non-specific libraries of 309-379 M precursors
/// against 14.7 M for the tryptic HYE library, and runs that can sit on the low-load side of
/// the intensity share (0.55-0.64 on two timsTOF SCP HLA-I runs). On a 379 M-precursor HLA-I
/// search, 2 (0.13.0) gave 1,368 peptides per run at 195 GB; 1 (0.16.0) cut the confident seed
/// anchors of one run from 203 to 0 and stopped at 407 GB.
pub const AUTO_LIBRARY_PRECURSORS: u64 = 30_000_000;

/// What `convert.tdf_min_points = "auto"` chose for a search, and on what.
#[derive(Clone, Debug, PartialEq)]
pub struct MinPointsAuto {
    pub min_points: u32,
    /// The median over the runs of [`TdfLoad::single_ion_intensity_share`].
    pub measure: f64,
    pub threshold: f64,
    /// Why the search space alone decided for 2 (`AUTO_LIBRARY_PRECURSORS`), if it did.
    pub large_search_space: Option<String>,
}

/// The floor `"auto"` chooses for runs of these loads: one value for every run, from the
/// median run, so one outlying run (a blank, a failed injection) does not decide for the
/// rest; 2 whatever the load when `large_search_space` names a reason. No load (no
/// diaPASEF run) keeps the default 1, which nothing else reads.
pub fn auto_min_points(loads: &[TdfLoad], large_search_space: Option<String>) -> MinPointsAuto {
    let mut v: Vec<f64> = loads
        .iter()
        .map(TdfLoad::single_ion_intensity_share)
        .collect();
    v.sort_by(f64::total_cmp);
    let measure = match v.len() {
        0 => 1.0,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    };
    let large_search_space = large_search_space.filter(|_| !v.is_empty());
    let two = !v.is_empty()
        && (measure < AUTO_SINGLE_ION_INTENSITY_SHARE || large_search_space.is_some());
    MinPointsAuto {
        min_points: if two { 2 } else { 1 },
        measure,
        threshold: AUTO_SINGLE_ION_INTENSITY_SHARE,
        large_search_space,
    }
}

fn accumulate_two_pass_tuples(
    pts: &mut [(u32, u32, u32)],
    mz: &TofMzCalibration,
    im: &ScanImCalibration,
    one: &TdfParams,
    two: &TdfParams,
    l: &mut TdfLoad,
) {
    let mut copy = pts.to_vec();
    let all = centroid_2d(&mut copy, |t| mz.mz_u32(t), |s| im.im(s), one);
    let kept = centroid_2d(pts, |t| mz.mz_u32(t), |s| im.im(s), two);
    let sum = |c: &Centroids| c.inten.iter().map(|&x| x as f64).sum::<f64>();
    l.centroids += all.inten.len() as u64;
    l.single_ion += (all.inten.len() - kept.inten.len()) as u64;
    l.intensity += sum(&all);
    l.single_ion_intensity += sum(&all) - sum(&kept);
}

/// [`TdfLoad`] of `path` under the centroiding settings `p` (its floor ignored).
pub fn load(path: &str, p: &TdfParams) -> Result<TdfLoad> {
    let raw = RawTdf::open(path)?;
    let ms2: Vec<usize> = (0..raw.reader.len())
        .filter(|&i| {
            raw.reader
                .frame_header(i)
                .is_ok_and(|f| f.ms_level == MSLevel::MS2)
        })
        .collect();
    let n = ms2.len().min(LOAD_FRAMES);
    let picks: Vec<usize> = (0..n).map(|k| ms2[k * ms2.len() / n]).collect();
    let (one, two) = (
        TdfParams {
            min_points: 1,
            ..*p
        },
        TdfParams {
            min_points: 2,
            ..*p
        },
    );
    let max_tof_gap = raw.mz.max_tof_gap(p.mz_ppm);
    let scan_im_lut = raw.im.scan_lut(raw.reader.max_scan_count());
    let cal = CalTables {
        mz: &raw.mz,
        im: &raw.im,
        max_tof_gap: &max_tof_gap,
        scan_im_lut: &scan_im_lut,
        p: &one,
    };
    let frames: Vec<Result<TdfLoad>> = picks
        .par_iter()
        .map_init(ConvertScratch::default, |scratch, &i| {
            let decoded = raw
                .decode_into(i, &mut scratch.frame)
                .map_err(|e| anyhow!("{path}: frame {i}: {e}"))?;
            let q = &decoded.header().quadrupole_settings;
            let mut l = TdfLoad::default();
            for k in 0..q.len() {
                let use_tuple = unpack_scans_to_scratch(
                    &decoded,
                    q.scan_starts[k]..q.scan_ends[k],
                    &mut scratch.centroid.packed_pts,
                    &mut scratch.centroid.fallback_pts,
                    false,
                )
                .map_err(|e| anyhow!("{path}: frame {i}: {e}"))?;
                l.spectra += 1;
                if use_tuple {
                    accumulate_two_pass_tuples(
                        &mut scratch.centroid.fallback_pts,
                        &raw.mz,
                        &raw.im,
                        &one,
                        &two,
                        &mut l,
                    );
                } else if !scratch.centroid.packed_pts.is_empty() {
                    radix_sort_packed(
                        &mut scratch.centroid.packed_pts,
                        &mut scratch.centroid.radix_tmp,
                    );
                    let last_tof = unpack_tof(
                        scratch.centroid.packed_pts[scratch.centroid.packed_pts.len() - 1],
                    );
                    let direct_emit = cal.mz.monotone
                        && cal.p.mz_ppm >= 1e-3
                        && (last_tof as usize) < cal.mz.table.len();
                    if direct_emit {
                        let mut last_emitted: Option<(f64, f32)> = None;
                        let mut sum_all = 0.0f64;
                        let mut sum_kept = 0.0f64;
                        walk_sorted_packed_traces(
                            &mut scratch.centroid.packed_pts,
                            &cal,
                            &mut scratch.centroid.valley,
                            &mut scratch.centroid.trace_peaks,
                            |tp| {
                                if tp.len() > 1 {
                                    tp.sort_by(|a, b| {
                                        a.0.total_cmp(&b.0).then(a.2.total_cmp(&b.2))
                                    });
                                }
                                for &(m, w, im_v, is_single) in tp.iter() {
                                    if let Some((lm, lim)) = last_emitted {
                                        debug_assert!(
                                            !m.total_cmp(&lm).then(im_v.total_cmp(&lim)).is_lt(),
                                            "non-monotone load direct_emit: prev=({lm}, {lim}) cur=({m}, {im_v})"
                                        );
                                    }
                                    last_emitted = Some((m, im_v));
                                    l.centroids += 1;
                                    sum_all += w as f64;
                                    if is_single {
                                        l.single_ion += 1;
                                    } else {
                                        sum_kept += w as f64;
                                    }
                                }
                            },
                        );
                        l.intensity += sum_all;
                        l.single_ion_intensity += sum_all - sum_kept;
                    } else {
                        scratch.centroid.fallback_pts.clear();
                        scratch
                            .centroid
                            .fallback_pts
                            .reserve(scratch.centroid.packed_pts.len());
                        for &w in &scratch.centroid.packed_pts {
                            scratch.centroid.fallback_pts.push((
                                unpack_tof(w),
                                unpack_scan(w),
                                unpack_inten(w),
                            ));
                        }
                        accumulate_two_pass_tuples(
                            &mut scratch.centroid.fallback_pts,
                            &raw.mz,
                            &raw.im,
                            &one,
                            &two,
                            &mut l,
                        );
                    }
                }
            }
            Ok(l)
        })
        .collect();
    // Summed in frame order, so the result does not depend on the thread count.
    let mut out = TdfLoad {
        ms2_frames: ms2.len(),
        sampled_frames: n,
        ..TdfLoad::default()
    };
    for l in frames {
        let l = l?;
        out.spectra += l.spectra;
        out.centroids += l.centroids;
        out.single_ion += l.single_ion;
        out.intensity += l.intensity;
        out.single_ion_intensity += l.single_ion_intensity;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: TdfParams = TdfParams {
        mz_ppm: 10.0,
        im_gap_scans: 5,
        min_points: 2,
        mz_valley: 0.0,
        mz_smooth_ppm: 4.0,
        im_valley: 0.0,
        im_smooth_scans: 4.0,
        ms1_denoise: false,
    };
    const V: TdfParams = TdfParams {
        mz_valley: 0.5,
        ..P
    };

    /// TOF index t sits at m/z 500 + t/1000 (2 ppm per index near 500), scan s at 1/K0 s.
    fn run(pts: &[(u32, u32, u32)], p: &TdfParams) -> Centroids {
        let mut v = pts.to_vec();
        centroid_2d(&mut v, |t| 500.0 + t as f64 / 1000.0, |s| s, p)
    }

    /// The `MzCalibration` model against a published reference row (the test vector of
    /// mzdata's `io/tdf/calibration.rs`, a timsTOF with `dC1` = 20 and a frame 0.0044 degree
    /// warmer than the calibration): index 0 at m/z 99.990834, index 636,029 at 1,700.005.
    #[test]
    fn mz_calibration_model_matches_the_reference_row() {
        let row = (
            2,
            [
                0.125,
                25741.0,
                20.9410989491122,
                0.0,
                20.0,
                0.0,
                286.065160463331,
                154317.348188993,
                0.0,
                0.0,
                0.0,
            ],
        );
        let linear = Tof2MzConverter::from_boundaries(100.0, 1700.0, 636030);
        let c = TofMzCalibration::from_parts(Some(row), 20.9455139021767, 0.0, 636_030, linear);
        assert_eq!(c.name(), "MzCalibration model");
        assert!((c.mz_u32(0) - 99.990834).abs() < 1e-3, "{}", c.mz_u32(0));
        assert!(
            (c.mz_u32(636_029) - 1700.005).abs() < 1e-3,
            "{}",
            c.mz_u32(636_029)
        );
        // table and direct evaluation agree; tof() inverts mz()
        for t in [0u32, 1, 12_345, 400_000, 636_029] {
            assert!((c.mz_u32(t) - c.mz(t as f64 + 0.0)).abs() < 1e-9);
            assert!((c.tof(c.mz(t as f64)) - t as f64).abs() < 1e-4, "{t}");
        }
        assert!((c.tof(c.mz(1234.5)) - 1234.5).abs() < 1e-4);
    }

    /// A quadratic and a constant term (a 2020 timsTOF Pro row) move m/z by tens of ppm against
    /// the square law; the cubic solve still inverts exactly.
    #[test]
    fn mz_calibration_model_with_quadratic_and_offset_terms() {
        let row = (
            1,
            [
                0.2,
                24888.4,
                25.082415568717185,
                20.33742811348631,
                0.0,
                0.0,
                300.80436361188765,
                157290.6485284086,
                -0.005015829952769195,
                0.0,
                0.09391436164385845,
            ],
        );
        let linear = Tof2MzConverter::from_boundaries(95.0, 1705.0, 397_605);
        let c = TofMzCalibration::from_parts(Some(row), 25.078, 20.157, 397_605, linear);
        let lin = TofMzCalibration::from_parts(None, 0.0, 0.0, 0, linear);
        assert!((c.mz_u32(0) - 95.0).abs() < 0.01, "{}", c.mz_u32(0));
        assert!(
            (c.mz_u32(397_604) - 1705.0).abs() < 0.01,
            "{}",
            c.mz_u32(397_604)
        );
        let t400 = c.tof(400.0);
        let ppm = (lin.mz(t400) - 400.0) / 400.0 * 1e6;
        assert!(
            (-90.0..-70.0).contains(&ppm),
            "linear form at m/z 400: {ppm} ppm"
        );
        for mz in [150.0, 400.0, 999.0, 1600.0] {
            assert!((c.mz(c.tof(mz)) - mz).abs() < 1e-7, "{mz}");
        }
    }

    /// No usable row falls back to the linear form.
    #[test]
    fn mz_calibration_without_a_row_is_linear() {
        let linear = Tof2MzConverter::from_boundaries(100.0, 1700.0, 1000);
        let c = TofMzCalibration::from_parts(None, 0.0, 0.0, 1000, linear);
        assert_eq!(
            c.name(),
            "sqrt(m/z) linear between the acquisition range bounds"
        );
        assert!((c.mz(0.0) - 100.0).abs() < 1e-9);
        assert!((c.mz_u32(1000) - 1700.0).abs() < 1e-6);
    }

    #[test]
    fn the_shipped_defaults_are_the_measured_settings() {
        let d = TdfParams::default();
        assert_eq!(
            (d.mz_ppm, d.im_gap_scans, d.min_points),
            (10.0, 30, mumdia_core::config::TDF_MIN_POINTS_AUTO)
        );
        assert_eq!((d.mz_valley, d.im_valley), (0.0, 0.0));
        assert_eq!((d.mz_smooth_ppm, d.im_smooth_scans), (8.0, 8.0));
    }

    /// A load whose intensity is `share` in single ion events.
    fn load_of(share: f64) -> TdfLoad {
        TdfLoad {
            spectra: 10,
            centroids: 1000,
            single_ion: 900,
            intensity: 1000.0,
            single_ion_intensity: share * 1000.0,
            ..TdfLoad::default()
        }
    }

    /// `"auto"` keeps single ion events (1) at or above the threshold share and drops them (2)
    /// below it, from the median run, and keeps the default without a diaPASEF run.
    #[test]
    fn auto_min_points_decides_on_the_median_single_ion_intensity_share() {
        let t = AUTO_SINGLE_ION_INTENSITY_SHARE;
        let mp = |l: &[TdfLoad]| auto_min_points(l, None).min_points;
        assert_eq!(mp(&[]), 1);
        assert_eq!(mp(&[load_of(t)]), 1);
        assert_eq!(mp(&[load_of(t - 0.01)]), 2);
        assert_eq!(mp(&[load_of(0.99)]), 1);
        // One outlying run does not decide for the rest, in either direction.
        let low = [load_of(0.8), load_of(0.75), load_of(0.2)];
        assert_eq!(mp(&low), 1);
        let bulk = [load_of(0.15), load_of(0.4), load_of(0.9)];
        let d = auto_min_points(&bulk, None);
        assert_eq!((d.min_points, d.measure, d.threshold), (2, 0.4, t));
        // An even count takes the mean of the middle two, whatever the input order.
        let even = auto_min_points(
            &[load_of(0.8), load_of(0.2), load_of(0.4), load_of(0.7)],
            None,
        );
        assert!((even.measure - 0.55).abs() < 1e-12);
        assert_eq!(even.min_points, 1);
    }

    /// A large search space (an immunopeptidomics library) decides for 2 on low-load runs
    /// too, and is moot without a diaPASEF run.
    #[test]
    fn a_large_search_space_decides_for_two_on_any_load() {
        let why = || Some("the library holds 379312896 precursors".to_string());
        let d = auto_min_points(&[load_of(0.64), load_of(0.55)], why());
        assert_eq!(d.min_points, 2);
        assert!(d.measure > AUTO_SINGLE_ION_INTENSITY_SHARE);
        assert_eq!(d.large_search_space, why());
        let none = auto_min_points(&[], why());
        assert_eq!((none.min_points, none.large_search_space), (1, None));
    }

    #[test]
    fn tdf_load_shares_and_rates() {
        let l = TdfLoad {
            spectra: 4,
            centroids: 100,
            single_ion: 75,
            intensity: 400.0,
            single_ion_intensity: 100.0,
            ..TdfLoad::default()
        };
        assert_eq!(l.single_ion_share(), 0.75);
        assert_eq!(l.single_ion_intensity_share(), 0.25);
        assert_eq!(l.multi_point_per_spectrum(), 6.25);
        assert_eq!(l.intensity_per_spectrum(), 100.0);
        // An empty sample reads as shares of 0, not NaN.
        let e = TdfLoad::default();
        assert_eq!(e.single_ion_share(), 0.0);
        assert_eq!(e.single_ion_intensity_share(), 0.0);
        let r = l.report();
        assert_eq!(r["single_ion_share"], 0.75);
        assert_eq!(r["centroids"], 100);
    }

    #[test]
    fn neighbouring_points_merge_into_one_weighted_peak() {
        let c = run(&[(1000, 10, 1), (1001, 11, 3)], &P);
        assert_eq!(c.inten, vec![4.0]);
        assert!((c.mz[0] as f64 - (501.0 * 1.0 + 501.001 * 3.0) / 4.0).abs() < 1e-4);
        assert!((c.im[0] - 10.75).abs() < 1e-6);
    }

    #[test]
    fn one_mz_at_distant_scans_is_two_peaks() {
        let c = run(
            &[(1000, 10, 1), (1000, 11, 1), (1000, 50, 2), (1000, 52, 2)],
            &P,
        );
        assert_eq!(c.inten, vec![2.0, 4.0]);
        assert_eq!(c.im, vec![10.5, 51.0]);
    }

    #[test]
    fn distant_mz_is_two_peaks_and_a_singleton_is_below_the_floor() {
        // 1000 -> 1100 is ~200 ppm apart; the lone point at 5000 has one raw point.
        let c = run(
            &[
                (1000, 10, 1),
                (1000, 11, 1),
                (1100, 10, 1),
                (1101, 10, 1),
                (5000, 10, 9),
            ],
            &P,
        );
        assert_eq!(c.inten, vec![2.0, 2.0]);
        let all = run(&[(5000, 10, 9)], &TdfParams { min_points: 1, ..P });
        assert_eq!(all.inten, vec![9.0]);
    }

    #[test]
    fn the_result_does_not_depend_on_input_order() {
        let pts = [
            (1000, 10, 1),
            (1003, 12, 5),
            (1000, 50, 2),
            (1001, 51, 7),
            (2000, 3, 4),
            (2001, 3, 1),
        ];
        let mut rev = pts;
        rev.reverse();
        assert_eq!(run(&pts, &P), run(&rev, &P));
    }

    /// One scan, consecutive TOF indices from 1000 (2 ppm apart), given intensities.
    fn profile(x: &[u32]) -> Vec<(u32, u32, u32)> {
        x.iter()
            .enumerate()
            .map(|(i, &x)| (1000 + i as u32, 10, x))
            .collect()
    }

    #[test]
    fn two_humps_with_a_deep_valley_split_and_off_keeps_one_peak() {
        // Humps at 1002 and 1007 (10 ppm apart), one chain under 10 ppm linkage.
        let pts = profile(&[1, 4, 9, 4, 1, 1, 4, 9, 4, 1]);
        assert_eq!(run(&pts, &P).inten, vec![38.0]);
        // Smoothed (4 ppm = 2 indices, triangular): the minimum 3.5 at 1004 is below
        // 0.5 x 13 and starts the right-hand piece.
        let c = run(&pts, &V);
        assert_eq!(c.inten, vec![18.0, 20.0]);
        assert!(c.mz[0] < c.mz[1]);
    }

    #[test]
    fn a_lumpy_single_ion_stays_one_peak_after_smoothing() {
        let pts = profile(&[2, 6, 3, 6, 2]);
        let raw = TdfParams {
            mz_valley: 0.6,
            mz_smooth_ppm: 0.0,
            ..P
        };
        // Unsmoothed, the dip 3 is below 0.6 x 6 and cuts; smoothed there is no minimum.
        assert_eq!(run(&pts, &raw).inten, vec![8.0, 11.0]);
        assert_eq!(
            run(
                &pts,
                &TdfParams {
                    mz_valley: 0.6,
                    ..P
                }
            )
            .inten,
            vec![19.0]
        );
        // A shallow dip does not cut even unsmoothed.
        assert_eq!(run(&profile(&[2, 6, 5, 6, 2]), &raw).inten, vec![21.0]);
    }

    #[test]
    fn valley_pieces_meet_the_floor_and_do_not_depend_on_input_order() {
        // The dip 1 is below 0.5 x min(4, 8) and cuts; the left piece is the single point
        // 4 and falls below the floor of 2 points.
        let floor = TdfParams {
            mz_smooth_ppm: 0.0,
            ..V
        };
        assert_eq!(run(&profile(&[4, 1, 8, 3]), &floor).inten, vec![12.0]);
        let mut pts = profile(&[1, 4, 9, 4, 1, 1, 4, 9, 4, 1]);
        pts.extend([(1003, 11, 2), (1007, 12, 3), (1000, 50, 2), (1001, 51, 7)]);
        let mut rev = pts.clone();
        rev.reverse();
        assert_eq!(run(&pts, &V), run(&rev, &V));
    }

    #[test]
    fn two_mobility_humps_split_and_off_keeps_one_peak() {
        // One TOF index, scans 10..=19 (one scan apart, no gap), humps at 12 and 17.
        let x = [1, 4, 9, 4, 1, 1, 4, 9, 4, 1];
        let pts: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &x)| (1000, 10 + i as u32, x))
            .collect();
        assert_eq!(run(&pts, &P).inten, vec![38.0]);
        // Smoothing 1 scan: no weight on the neighbours, the raw dip 1 at scan 14 cuts.
        let on = TdfParams {
            im_valley: 0.5,
            im_smooth_scans: 1.0,
            ..P
        };
        let c = run(&pts, &on);
        assert_eq!(c.inten, vec![18.0, 20.0]);
        assert!((c.im[0] - 214.0 / 18.0).abs() < 1e-4 && c.im[1] > 16.0);
        // A wide smoothing fills the valley: one peak.
        assert_eq!(
            run(
                &pts,
                &TdfParams {
                    im_smooth_scans: 6.0,
                    ..on
                }
            )
            .inten,
            vec![38.0]
        );
        // Both splits on, input order irrelevant.
        let both = TdfParams {
            mz_valley: 0.5,
            ..on
        };
        let mut rev = pts.clone();
        rev.reverse();
        assert_eq!(run(&pts, &both), run(&rev, &both));
    }

    /// One generic cut finder serves both axes: the same profile cut along TOF and along
    /// scans gives the same cut positions.
    #[test]
    fn valley_cuts_is_axis_agnostic() {
        let x = [1u32, 4, 9, 4, 1, 1, 4, 9, 4, 1];
        let along_tof: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &x)| (1000 + i as u32, 7, x))
            .collect();
        let along_scan: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &x)| (1000, 10 + i as u32, x))
            .collect();
        let a = valley_cuts(&along_tof, |q| q.0, |t| t as f64, |_| 1.0, 0.5);
        let b = valley_cuts(&along_scan, |q| q.1, |s| s as f64, |_| 1.0, 0.5);
        assert_eq!(a, vec![4]);
        assert_eq!(a, b);
        // Off at any depth that no valley undercuts.
        assert!(valley_cuts(&along_scan, |q| q.1, |s| s as f64, |_| 1.0, 0.1).is_empty());
    }

    #[test]
    fn cap_keeps_the_most_intense_in_mz_order() {
        let c = Centroids {
            mz: vec![1.0, 2.0, 3.0],
            inten: vec![5.0, 1.0, 9.0],
            im: vec![0.7, 0.8, 0.9],
        };
        let k = cap(c, 2);
        assert_eq!(k.mz, vec![1.0, 3.0]);
        assert_eq!(k.im, vec![0.7, 0.9]);
        // Ties keep the lower index, as on the mzML path.
        let t = Centroids {
            mz: vec![1.0, 2.0, 3.0],
            inten: vec![4.0, 4.0, 4.0],
            im: vec![0.7, 0.8, 0.9],
        };
        assert_eq!(cap(t, 2).mz, vec![1.0, 2.0]);
    }

    fn linear() -> Scan2ImConverter {
        // 1/K0 0.6 at scan 0 to 1.6 at scan 1000.
        Scan2ImConverter::from_boundaries(0.6, 1.6, 1000)
    }

    #[test]
    fn calibration_model_2_is_used_from_the_first_row() {
        // C0 offset 0, C1 1, C2 0, C3 1, C4 0: offset 0, slope 1, so 1/K0 = 1/(c6 + c7/scan).
        let m2 = |c6: f64, c7: f64| (2i64, [0.0, 1.0, 0.0, 1.0, 0.0, c6, c7]);
        let cal = ScanImCalibration::from_rows(&[m2(0.5, 100.0)], linear());
        assert!((cal.im(200.0) - 1.0 / (0.5 + 100.0 / 200.0)).abs() < 1e-12);
        // Several rows: only the first is used.
        let two = ScanImCalibration::from_rows(&[m2(0.5, 100.0), m2(0.9, 10.0)], linear());
        assert_eq!(two.im(200.0).to_bits(), cal.im(200.0).to_bits());
    }

    #[test]
    fn calibration_falls_back_to_the_linear_range_without_model_2() {
        let l = linear();
        for rows in [
            Vec::new(),
            vec![(1i64, [0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 100.0])],
        ] {
            let cal = ScanImCalibration::from_rows(&rows, linear());
            assert!(matches!(cal, ScanImCalibration::Linear(_)));
            assert_eq!(cal.im(250.0).to_bits(), l.convert(250.0).to_bits());
        }
        // A model 2 behind a first row of another model is not used either.
        let later = ScanImCalibration::from_rows(
            &[(1, [0.0; 7]), (2, [0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 100.0])],
            linear(),
        );
        assert!(matches!(later, ScanImCalibration::Linear(_)));
    }

    /// The calibration is read from a real SQLite table, rows in `Id` order.
    #[test]
    fn calibration_rows_are_read_from_the_tdf_in_id_order() {
        let d = std::env::temp_dir().join(format!("mumdia_tdf_cal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        {
            let con = rusqlite::Connection::open(d.join("analysis.tdf")).unwrap();
            con.execute_batch(
                "CREATE TABLE TimsCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER,
                   C0 REAL, C1 REAL, C2 REAL, C3 REAL, C4 REAL, C5 REAL, C6 REAL, C7 REAL);
                 INSERT INTO TimsCalibration VALUES (2, 2, 0, 1, 0, 1, 0, 0, 0.9, 10);
                 INSERT INTO TimsCalibration VALUES (1, 2, 0, 1, 0, 1, 0, 0, 0.5, 100);",
            )
            .unwrap();
        }
        let cal = ScanImCalibration::read(d.to_str().unwrap(), linear()).unwrap();
        assert!((cal.im(200.0) - 1.0 / (0.5 + 100.0 / 200.0)).abs() < 1e-12);
        std::fs::remove_dir_all(&d).ok();
    }

    /// A two-frame diaPASEF `.d` (an MS1 frame, then an MS2 frame of two slots) whose frames
    /// store no payload: each blob in `analysis.tdf_bin` is the 8-byte header alone. The MS2
    /// frame declares `ms2_peaks` peaks.
    fn headers_only_d(tag: &str, ms2_peaks: i64) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_tdf_{tag}_{}.d", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let blob = [8u32.to_le_bytes(), 100u32.to_le_bytes()].concat();
        std::fs::write(d.join("analysis.tdf_bin"), [blob.clone(), blob].concat()).unwrap();
        let con = rusqlite::Connection::open(d.join("analysis.tdf")).unwrap();
        con.execute_batch(&format!(
            "CREATE TABLE GlobalMetadata (Key TEXT, Value TEXT);
             INSERT INTO GlobalMetadata VALUES ('TimsCompressionType', '2'),
               ('AcquisitionSoftware', 'test'), ('MzAcqRangeLower', '100'),
               ('MzAcqRangeUpper', '1700'), ('OneOverK0AcqRangeLower', '0.6'),
               ('OneOverK0AcqRangeUpper', '1.6'), ('DigitizerNumSamples', '400000');
             CREATE TABLE Frames (Id INTEGER PRIMARY KEY, Time REAL, ScanMode INTEGER,
               MsMsType INTEGER, NumPeaks INTEGER, NumScans INTEGER, TimsId INTEGER,
               AccumulationTime REAL);
             INSERT INTO Frames VALUES (1, 1.0, 9, 0, 0, 100, 0, 100.0),
               (2, 1.1, 9, 9, {ms2_peaks}, 100, 8, 100.0);
             CREATE TABLE DiaFrameMsMsInfo (Frame INTEGER, WindowGroup INTEGER);
             INSERT INTO DiaFrameMsMsInfo VALUES (2, 1);
             CREATE TABLE DiaFrameMsMsWindows (WindowGroup INTEGER, ScanNumBegin INTEGER,
               ScanNumEnd INTEGER, IsolationMz REAL, IsolationWidth REAL, CollisionEnergy REAL);
             INSERT INTO DiaFrameMsMsWindows VALUES (1, 10, 40, 500.0, 25.0, 30.0),
               (1, 50, 80, 700.0, 25.0, 30.0);
             CREATE TABLE TimsCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER,
               C0 REAL, C1 REAL, C2 REAL, C3 REAL, C4 REAL, C5 REAL, C6 REAL, C7 REAL);"
        ))
        .unwrap();
        d
    }

    #[test]
    fn frame_index_borrows_reader_headers_without_decoding_peaks() {
        use crate::stages::convert::tims_frames::FrameIndex;

        // The MS2 frame declares peaks but has no payload. Only its header is readable.
        let d = headers_only_d("frame_index", 3);
        let path = d.to_str().unwrap();
        let raw = RawTdf::open(path).unwrap();
        let index = FrameIndex::read(&raw, path).unwrap();
        assert_eq!(index.ms1, [0]);
        assert_eq!(index.ms1_rt, [1.0]);
        assert_eq!(index.ms2, [1]);
        assert_eq!(index.ms2_rt, [1.1]);
        assert_eq!(index.heads.len(), 2);
        for (i, &header) in index.heads.iter().enumerate() {
            assert!(std::ptr::eq(header, raw.reader.frame_header(i).unwrap()));
        }
        drop(raw);
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A frame recorded without peaks has no payload to decompress. It becomes empty
    /// spectra in frame order (one MS1, one per MS2 slot), with and without the MS1 filter,
    /// whose scan count is read from the first frame.
    #[test]
    fn frames_recorded_without_peaks_decode_as_empty_spectra() {
        let d = headers_only_d("empty", 0);
        for ms1_denoise in [false, true] {
            let p = TdfParams {
                ms1_denoise,
                ..TdfParams::default()
            };
            let mut got = Vec::new();
            let n = drive(d.to_str().unwrap(), 0, &p, 0, 0, |i, s| {
                got.push(match s {
                    Decoded::Ms1 { mz, .. } => (i, "ms1", 0.0, mz.len()),
                    Decoded::Ms2(r) => (i, "ms2", r.wt, r.mz.len()),
                    _ => (i, "other", 0.0, 0),
                });
                Ok(())
            })
            .unwrap();
            assert_eq!(n, 3);
            assert_eq!(
                got,
                vec![
                    (0, "ms1", 0.0, 0),
                    (1, "ms2", 500.0, 0),
                    (2, "ms2", 700.0, 0)
                ]
            );
        }
        std::fs::remove_dir_all(&d).ok();
    }

    /// The load probe decodes MS2 frames only, every slot of them, and reads an empty frame
    /// as no centroids.
    #[test]
    fn load_samples_ms2_frames_and_their_slots() {
        let d = headers_only_d("load", 0);
        let l = load(d.to_str().unwrap(), &TdfParams::default()).unwrap();
        assert_eq!((l.ms2_frames, l.sampled_frames, l.spectra), (1, 1, 2));
        assert_eq!((l.centroids, l.single_ion), (0, 0));
        std::fs::remove_dir_all(&d).ok();
    }

    /// Only a frame that declares no peaks is read as empty: a frame that declares peaks
    /// and stores no payload is still an error.
    #[test]
    fn a_frame_with_peaks_and_no_payload_is_still_an_error() {
        let d = headers_only_d("corrupt", 3);
        let err = drive(
            d.to_str().unwrap(),
            0,
            &TdfParams::default(),
            0,
            0,
            |_, _| Ok(()),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("frame 1") && err.contains("Decompression"),
            "{err}"
        );
        std::fs::remove_dir_all(&d).ok();
    }

    /// A slot's 1/K0 bounds are those of its own scans: the exclusive end is not read.
    #[test]
    fn a_slot_spans_the_mobility_of_its_first_to_its_last_scan() {
        // 1/K0 falls by 0.001 per scan from 1.5.
        let im_of = |s: f64| 1.5 - 0.001 * s;
        let (lo, hi) = slot_im_bounds(im_of, 100, 300);
        assert_eq!((lo, hi), (im_of(299.0) as f32, im_of(100.0) as f32));
        // Two slots that share a boundary scan index do not share a mobility.
        let (lo2, hi2) = slot_im_bounds(im_of, 300, 500);
        assert!(hi2 < lo, "{hi2} {lo}");
        assert_eq!(lo2, im_of(499.0) as f32);
        // A one-scan and an empty slot collapse onto the first scan.
        assert_eq!(
            slot_im_bounds(im_of, 7, 8),
            (im_of(7.0) as f32, im_of(7.0) as f32)
        );
        assert_eq!(
            slot_im_bounds(im_of, 7, 7),
            (im_of(7.0) as f32, im_of(7.0) as f32)
        );
    }

    /// Encode `payload` as a standards-compliant RFC 8878 Zstandard frame of raw blocks
    /// (window size 128 KiB, matching the maximum raw block size) without extra crates.
    fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
        const MAX_BLOCK: usize = 131_072;
        let mut out = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x38];
        if payload.is_empty() {
            out.extend_from_slice(&[0x01, 0x00, 0x00]);
            return out;
        }
        let chunks: Vec<&[u8]> = payload.chunks(MAX_BLOCK).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            let hdr = ((chunk.len() as u32) << 3) | u32::from(is_last);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(chunk);
        }
        out
    }

    /// Encode one compression-type-2 `analysis.tdf_bin` frame blob. `peaks` must be sorted
    /// by `(scan, tof)` with `scan < n_scans`.
    fn encode_tdf_frame_blob(n_scans: usize, peaks: &[(usize, u32, u32)]) -> Vec<u8> {
        assert!(n_scans > 0);
        let mut words = Vec::with_capacity(n_scans + 2 * peaks.len());
        words.push(n_scans as u32);
        let mut counts = vec![0u32; n_scans];
        for &(scan, _, _) in peaks {
            assert!(scan < n_scans, "scan {scan} out of range for {n_scans}");
            counts[scan] += 1;
        }
        for &count in &counts[..n_scans - 1] {
            words.push(count * 2);
        }
        let mut prev_scan: Option<usize> = None;
        let mut prev_tof = 0u32;
        for &(scan, tof, inten) in peaks {
            let delta = if prev_scan == Some(scan) {
                assert!(tof >= prev_tof, "tof must be non-decreasing within a scan");
                tof - prev_tof
            } else {
                prev_scan = Some(scan);
                tof + 1
            };
            prev_tof = tof;
            words.push(delta);
            words.push(inten);
        }
        let n_words = words.len();
        let mut planar = vec![0u8; n_words * 4];
        for (i, w) in words.into_iter().enumerate() {
            let le = w.to_le_bytes();
            planar[i] = le[0];
            planar[i + n_words] = le[1];
            planar[i + 2 * n_words] = le[2];
            planar[i + 3 * n_words] = le[3];
        }
        let compressed = zstd_raw_frame(&planar);
        let byte_count = (8 + compressed.len()) as u32;
        let mut out = Vec::with_capacity(8 + compressed.len());
        out.extend_from_slice(&byte_count.to_le_bytes());
        out.extend_from_slice(&(n_scans as u32).to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    fn write_raw_tdf_d(
        tag: &str,
        bin: &[u8],
        frames: &[(i64, i64, i64, usize, usize)],
    ) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_tdf_{tag}_{}.d", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("analysis.tdf_bin"), bin).unwrap();
        let con = rusqlite::Connection::open(d.join("analysis.tdf")).unwrap();
        con.execute_batch(
            "CREATE TABLE GlobalMetadata (Key TEXT, Value TEXT);
             INSERT INTO GlobalMetadata VALUES ('TimsCompressionType', '2'),
               ('AcquisitionSoftware', 'test'), ('MzAcqRangeLower', '100'),
               ('MzAcqRangeUpper', '1700'), ('OneOverK0AcqRangeLower', '0.6'),
               ('OneOverK0AcqRangeUpper', '1.6'), ('DigitizerNumSamples', '400000');
             CREATE TABLE Frames (Id INTEGER PRIMARY KEY, Time REAL, ScanMode INTEGER,
               MsMsType INTEGER, NumPeaks INTEGER, NumScans INTEGER, TimsId INTEGER,
               AccumulationTime REAL);
             CREATE TABLE DiaFrameMsMsInfo (Frame INTEGER, WindowGroup INTEGER);
             CREATE TABLE DiaFrameMsMsWindows (WindowGroup INTEGER, ScanNumBegin INTEGER,
               ScanNumEnd INTEGER, IsolationMz REAL, IsolationWidth REAL, CollisionEnergy REAL);
             INSERT INTO DiaFrameMsMsWindows VALUES (1, 10, 40, 500.0, 25.0, 30.0),
               (1, 50, 80, 700.0, 25.0, 30.0);
             CREATE TABLE TimsCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER,
               C0 REAL, C1 REAL, C2 REAL, C3 REAL, C4 REAL, C5 REAL, C6 REAL, C7 REAL);",
        )
        .unwrap();
        for &(id, msms_type, num_peaks, num_scans, tims_id) in frames {
            let rt = 1.0 + 0.1 * (id - 1) as f64;
            con.execute(
                "INSERT INTO Frames VALUES (?1, ?2, 9, ?3, ?4, ?5, ?6, 100.0)",
                (
                    id,
                    rt,
                    msms_type,
                    num_peaks,
                    num_scans as i64,
                    tims_id as i64,
                ),
            )
            .unwrap();
            if msms_type == 9 {
                con.execute("INSERT INTO DiaFrameMsMsInfo VALUES (?1, 1)", [id])
                    .unwrap();
            }
        }
        d
    }

    fn write_synthetic_d(tag: &str, frames: &[(i64, i64, usize, Vec<u8>)]) -> std::path::PathBuf {
        let mut bin = Vec::new();
        let mut rows = Vec::with_capacity(frames.len());
        for (idx, (msms_type, num_peaks, num_scans, blob)) in frames.iter().enumerate() {
            let offset = bin.len();
            bin.extend_from_slice(blob);
            rows.push(((idx + 1) as i64, *msms_type, *num_peaks, *num_scans, offset));
        }
        write_raw_tdf_d(tag, &bin, &rows)
    }

    #[test]
    fn frame_reader_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FrameReader>();
    }

    #[test]
    fn positional_tdf_reader_decodes_multi_frame_compressed_blobs_in_parallel() {
        const N_FRAMES: usize = 32;
        const N_SCANS: usize = 100;
        let mut frames = Vec::with_capacity(N_FRAMES);
        let mut expected = Vec::with_capacity(N_FRAMES);
        for idx in 0..N_FRAMES {
            let msms_type = if idx % 2 == 0 { 0 } else { 9 };
            let mut peaks = Vec::new();
            if idx == 16 {
                // 18,000 peaks -> 144,400 raw bytes (> 128 KiB), exercising multi-block zstd.
                for s in 0..N_SCANS {
                    for k in 0..180usize {
                        peaks.push((
                            s,
                            10_000 + (k as u32) * 10,
                            50 + ((idx + s + k) % 100) as u32,
                        ));
                    }
                }
            } else {
                let k_count = 1 + (idx % 7) * 2;
                for s in [15usize, 16, 55, 56] {
                    for k in 0..k_count {
                        peaks.push((
                            s,
                            10_000 + (k as u32) * 200,
                            100 + ((idx + s + k) % 40) as u32,
                        ));
                    }
                }
            }
            let mut exp_offsets = vec![0usize; N_SCANS + 1];
            let mut exp_tofs = Vec::with_capacity(peaks.len());
            let mut exp_inten = Vec::with_capacity(peaks.len());
            for &(s, tof, inten) in &peaks {
                exp_offsets[s + 1] += 1;
                exp_tofs.push(tof);
                exp_inten.push(inten);
            }
            for s in 0..N_SCANS {
                exp_offsets[s + 1] += exp_offsets[s];
            }
            let blob = encode_tdf_frame_blob(N_SCANS, &peaks);
            expected.push((exp_offsets, exp_tofs, exp_inten));
            frames.push((msms_type, peaks.len() as i64, N_SCANS, blob));
        }
        assert!(frames[16].3.len() > 131_072);

        let d = write_synthetic_d("pos_multi", &frames);
        let reader = FrameReader::new(d.to_str().unwrap()).unwrap();
        let serial: Vec<Frame> = (0..N_FRAMES).map(|i| reader.get(i).unwrap()).collect();
        for (i, frame) in serial.iter().enumerate() {
            let (exp_offsets, exp_tofs, exp_inten) = &expected[i];
            assert_eq!(&frame.scan_offsets, exp_offsets, "frame {i} scan_offsets");
            assert_eq!(&frame.tof_indices, exp_tofs, "frame {i} tof_indices");
            assert_eq!(&frame.intensities, exp_inten, "frame {i} intensities");
        }
        for pass in 0..4 {
            let par: Vec<Frame> = (0..N_FRAMES)
                .into_par_iter()
                .map(|i| reader.get(i).unwrap())
                .collect();
            for (i, frame) in par.iter().enumerate() {
                assert_eq!(
                    frame.scan_offsets, serial[i].scan_offsets,
                    "pass {pass} frame {i}"
                );
                assert_eq!(
                    frame.tof_indices, serial[i].tof_indices,
                    "pass {pass} frame {i}"
                );
                assert_eq!(
                    frame.intensities, serial[i].intensities,
                    "pass {pass} frame {i}"
                );
            }
        }
        drop(reader);

        let p = TdfParams {
            min_points: 2,
            ..TdfParams::default()
        };
        let (mut ms1, mut ms2) = (0usize, 0usize);
        let emitted = drive(d.to_str().unwrap(), 0, &p, 0, 0, |_, spec| {
            match spec {
                Decoded::Ms1 { mz, inten, im, .. } => {
                    assert!(!mz.is_empty());
                    assert_eq!(mz.len(), inten.len());
                    assert_eq!(mz.len(), im.unwrap().len());
                    ms1 += 1;
                }
                Decoded::Ms2(r) => {
                    assert!(!r.mz.is_empty());
                    assert_eq!(r.mz.len(), r.inten.len());
                    assert_eq!(r.mz.len(), r.im.unwrap().len());
                    ms2 += 1;
                }
                _ => panic!("unexpected decoded spectrum"),
            }
            Ok(())
        })
        .unwrap();
        assert_eq!((emitted, ms1, ms2), (48, 16, 32));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn positional_tdf_reader_rejects_invalid_offsets_corrupt_lengths_and_oversized_headers() {
        let check = |reader: &FrameReader, idx: usize, needle: &str, label: &str| {
            let err = reader.get(idx).unwrap_err();
            assert!(
                matches!(err, FrameReaderError::TdfBlobReaderError(_)),
                "{label}: unexpected variant {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains(needle),
                "{label}: expected {needle:?} in {msg:?}"
            );
        };

        // (c) byte_count = 8 on a 4-byte file (truncated 8-byte header) -> CorruptData.
        let d4 = write_raw_tdf_d("pos_errors_4b", &8u32.to_le_bytes(), &[(1, 9, 1, 10, 0)]);
        let r4 = FrameReader::new(d4.to_str().unwrap()).unwrap();
        check(&r4, 0, "Data is corrupt", "truncated 8-byte header");
        drop(r4);
        std::fs::remove_dir_all(&d4).unwrap();

        // (d) truncated payload (byte_count = 100 on 20-byte file) -> CorruptData.
        let mut trunc20 = vec![0u8; 20];
        trunc20[..4].copy_from_slice(&100u32.to_le_bytes());
        let d20 = write_raw_tdf_d("pos_errors_20b", &trunc20, &[(1, 9, 1, 10, 0)]);
        let r20 = FrameReader::new(d20.to_str().unwrap()).unwrap();
        check(&r20, 0, "Data is corrupt", "truncated payload");
        drop(r20);
        std::fs::remove_dir_all(&d20).unwrap();

        // (e) hostile byte_count = u32::MAX on a 16-byte file -> CorruptData without OOM.
        let mut hostile16 = vec![0u8; 16];
        hostile16[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let d16 = write_raw_tdf_d("pos_errors_16b", &hostile16, &[(1, 9, 1, 10, 0)]);
        let r16 = FrameReader::new(d16.to_str().unwrap()).unwrap();
        check(&r16, 0, "Data is corrupt", "u32::MAX header");
        drop(r16);
        std::fs::remove_dir_all(&d16).unwrap();

        // (a) OOB/partial prefix, (b) byte_count < 8, (f) corrupt zstd, (g) 5-byte decoded blob.
        let mut bin = Vec::new();
        let off_bc0 = bin.len();
        bin.extend_from_slice(&0u32.to_le_bytes());
        let off_bc4 = bin.len();
        bin.extend_from_slice(&4u32.to_le_bytes());
        let off_bc7 = bin.len();
        bin.extend_from_slice(&7u32.to_le_bytes());
        let off_bad_zstd = bin.len();
        bin.extend_from_slice(&12u32.to_le_bytes());
        bin.extend_from_slice(&10u32.to_le_bytes());
        bin.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let off_bad_len = bin.len();
        let bad_payload = zstd_raw_frame(&[1, 2, 3, 4, 5]);
        bin.extend_from_slice(&((8 + bad_payload.len()) as u32).to_le_bytes());
        bin.extend_from_slice(&10u32.to_le_bytes());
        bin.extend_from_slice(&bad_payload);
        let file_len = bin.len();

        let d = write_raw_tdf_d(
            "pos_errors",
            &bin,
            &[
                (1, 9, 1, 10, file_len),
                (2, 9, 1, 10, file_len - 2),
                (3, 9, 1, 10, off_bc0),
                (4, 9, 1, 10, off_bc4),
                (5, 9, 1, 10, off_bc7),
                (6, 9, 1, 10, off_bad_zstd),
                (7, 9, 1, 10, off_bad_len),
            ],
        );
        let r = FrameReader::new(d.to_str().unwrap()).unwrap();
        check(&r, 0, "Invalid offset", "offset past file_len");
        check(&r, 1, "Invalid offset", "partial 4-byte length prefix");
        check(&r, 2, "Data is corrupt", "byte_count = 0");
        check(&r, 3, "Data is corrupt", "byte_count = 4");
        check(&r, 4, "Data is corrupt", "byte_count = 7");
        check(&r, 5, "Decompression fails", "corrupt zstd payload");
        check(&r, 6, "not a multiple of 4", "5-byte decompressed blob");
        drop(r);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Encode `payload` as a standards-compliant RFC 8878 Zstandard frame with a 4-byte
    /// recorded content size (`Single_Segment_Flag = 1`, `FCS_Field_Size = 4`) and 128 KiB
    /// raw blocks, enabling single-shot `DCtx::decompress` without extra crates.
    fn zstd_raw_frame_with_content_size(payload: &[u8]) -> Vec<u8> {
        const MAX_BLOCK: usize = 131_072;
        let len = u32::try_from(payload.len()).expect("test payload fits in u32");
        let mut out = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
        out.extend_from_slice(&len.to_le_bytes());
        if payload.is_empty() {
            out.extend_from_slice(&[0x01, 0x00, 0x00]);
            return out;
        }
        let chunks: Vec<&[u8]> = payload.chunks(MAX_BLOCK).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            let hdr = ((chunk.len() as u32) << 3) | u32::from(is_last);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(chunk);
        }
        out
    }

    fn encode_raw_planar_blob(
        words: &[u32],
        n_scans_hdr: u32,
        compress: impl Fn(&[u8]) -> Vec<u8>,
    ) -> Vec<u8> {
        let n_words = words.len();
        let mut planar = vec![0u8; n_words * 4];
        for (i, &w) in words.iter().enumerate() {
            let le = w.to_le_bytes();
            planar[i] = le[0];
            planar[i + n_words] = le[1];
            planar[i + 2 * n_words] = le[2];
            planar[i + 3 * n_words] = le[3];
        }
        let compressed = compress(&planar);
        let byte_count = (8 + compressed.len()) as u32;
        let mut out = Vec::with_capacity(8 + compressed.len());
        out.extend_from_slice(&byte_count.to_le_bytes());
        out.extend_from_slice(&n_scans_hdr.to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    fn encode_tdf_frame_blob_with(
        n_scans: usize,
        peaks: &[(usize, u32, u32)],
        compress: impl Fn(&[u8]) -> Vec<u8>,
    ) -> Vec<u8> {
        assert!(n_scans > 0);
        let mut words = Vec::with_capacity(n_scans + 2 * peaks.len());
        words.push(n_scans as u32);
        let mut counts = vec![0u32; n_scans];
        for &(scan, _, _) in peaks {
            assert!(scan < n_scans, "scan {scan} out of range for {n_scans}");
            counts[scan] += 1;
        }
        for &count in &counts[..n_scans - 1] {
            words.push(count * 2);
        }
        let mut prev_scan: Option<usize> = None;
        let mut prev_tof = 0u32;
        for &(scan, tof, inten) in peaks {
            let delta = if prev_scan == Some(scan) {
                assert!(tof >= prev_tof, "tof must be non-decreasing within a scan");
                tof - prev_tof
            } else {
                prev_scan = Some(scan);
                tof + 1
            };
            prev_tof = tof;
            words.push(delta);
            words.push(inten);
        }
        encode_raw_planar_blob(&words, n_scans as u32, compress)
    }

    fn expected_frame_arrays(
        n_scans: usize,
        peaks: &[(usize, u32, u32)],
    ) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
        let mut exp_offsets = vec![0usize; n_scans + 1];
        let mut exp_tofs = Vec::with_capacity(peaks.len());
        let mut exp_inten = Vec::with_capacity(peaks.len());
        for &(s, tof, inten) in peaks {
            exp_offsets[s + 1] += 1;
            exp_tofs.push(tof);
            exp_inten.push(inten);
        }
        for s in 0..n_scans {
            exp_offsets[s + 1] += exp_offsets[s];
        }
        (exp_offsets, exp_tofs, exp_inten)
    }

    fn assert_centroids_bit_eq(got: &Centroids, expected: &Centroids, label: &str) {
        assert_eq!(got.mz.len(), expected.mz.len(), "{label}: mz len");
        assert_eq!(got.inten.len(), expected.inten.len(), "{label}: inten len");
        assert_eq!(got.im.len(), expected.im.len(), "{label}: im len");
        for (i, (&a, &b)) in got.mz.iter().zip(&expected.mz).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}: mz[{i}] {a} vs {b}");
        }
        for (i, (&a, &b)) in got.inten.iter().zip(&expected.inten).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}: inten[{i}] {a} vs {b}");
        }
        for (i, (&a, &b)) in got.im.iter().zip(&expected.im).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}: im[{i}] {a} vs {b}");
        }
    }

    fn assert_decoded_bit_eq(a: &[(u32, Decoded)], b: &[(u32, Decoded)], label: &str) {
        let cmp_f32_slice = |x: &[f32], y: &[f32], what: &str| {
            assert_eq!(x.len(), y.len(), "{label}: {what} len");
            for (k, (&u, &v)) in x.iter().zip(y).enumerate() {
                assert_eq!(u.to_bits(), v.to_bits(), "{label}: {what}[{k}] {u} vs {v}");
            }
        };
        assert_eq!(a.len(), b.len(), "{label}: spectrum count");
        for (i, ((ia, da), (ib, db))) in a.iter().zip(b).enumerate() {
            assert_eq!(ia, ib, "{label}[{i}]: scan_index");
            match (da, db) {
                (
                    Decoded::Ms1 {
                        rt_s: ra,
                        mz: ma,
                        inten: xa,
                        im: ima,
                        nonfinite_peaks: na,
                    },
                    Decoded::Ms1 {
                        rt_s: rb,
                        mz: mb,
                        inten: xb,
                        im: imb,
                        nonfinite_peaks: nb,
                    },
                ) => {
                    assert_eq!(ra.to_bits(), rb.to_bits(), "{label}[{i}]: ms1 rt_s");
                    assert_eq!(na, nb, "{label}[{i}]: ms1 nonfinite_peaks");
                    cmp_f32_slice(ma, mb, "ms1 mz");
                    cmp_f32_slice(xa, xb, "ms1 inten");
                    match (ima, imb) {
                        (Some(ua), Some(ub)) => cmp_f32_slice(ua, ub, "ms1 im"),
                        (None, None) => {}
                        _ => panic!("{label}[{i}]: ms1 im presence mismatch"),
                    }
                }
                (Decoded::Ms2(ra), Decoded::Ms2(rb)) => {
                    assert_eq!(
                        ra.rt_s.to_bits(),
                        rb.rt_s.to_bits(),
                        "{label}[{i}]: ms2 rt_s"
                    );
                    assert_eq!(ra.id, rb.id, "{label}[{i}]: ms2 id");
                    assert_eq!(
                        ra.nonfinite_peaks, rb.nonfinite_peaks,
                        "{label}[{i}]: ms2 nf"
                    );
                    assert_eq!(ra.wt.to_bits(), rb.wt.to_bits(), "{label}[{i}]: ms2 wt");
                    assert_eq!(ra.wl.to_bits(), rb.wl.to_bits(), "{label}[{i}]: ms2 wl");
                    assert_eq!(ra.wu.to_bits(), rb.wu.to_bits(), "{label}[{i}]: ms2 wu");
                    assert_eq!(
                        ra.pmz.map(f64::to_bits),
                        rb.pmz.map(f64::to_bits),
                        "{label}[{i}]: ms2 pmz"
                    );
                    assert_eq!(ra.pz, rb.pz, "{label}[{i}]: ms2 pz");
                    assert_eq!(
                        ra.im_lo.map(f32::to_bits),
                        rb.im_lo.map(f32::to_bits),
                        "{label}[{i}]: ms2 im_lo"
                    );
                    assert_eq!(
                        ra.im_hi.map(f32::to_bits),
                        rb.im_hi.map(f32::to_bits),
                        "{label}[{i}]: ms2 im_hi"
                    );
                    assert_eq!(
                        ra.target_only.map(f64::to_bits),
                        rb.target_only.map(f64::to_bits),
                        "{label}[{i}]: ms2 target_only"
                    );
                    assert_eq!(ra.widened, rb.widened, "{label}[{i}]: ms2 widened");
                    cmp_f32_slice(&ra.mz, &rb.mz, "ms2 mz");
                    cmp_f32_slice(&ra.inten, &rb.inten, "ms2 inten");
                    match (&ra.im, &rb.im) {
                        (Some(ua), Some(ub)) => cmp_f32_slice(ua, ub, "ms2 im"),
                        (None, None) => {}
                        _ => panic!("{label}[{i}]: ms2 im presence mismatch"),
                    }
                }
                (Decoded::BadRt { id: ia, rt_s: ra }, Decoded::BadRt { id: ib, rt_s: rb }) => {
                    assert_eq!(ia, ib, "{label}[{i}]: bad_rt id");
                    assert_eq!(ra.to_bits(), rb.to_bits(), "{label}[{i}]: bad_rt rt_s");
                }
                (Decoded::Other, Decoded::Other) => {}
                _ => panic!("{label}[{i}]: variant mismatch"),
            }
        }
    }

    fn pro_mz_calibration(n_samples: usize) -> TofMzCalibration {
        let row = (
            1,
            [
                0.2,
                24888.4,
                25.082415568717185,
                20.33742811348631,
                0.0,
                0.0,
                300.80436361188765,
                157290.6485284086,
                -0.005015829952769195,
                0.0,
                0.09391436164385845,
            ],
        );
        let linear = Tof2MzConverter::from_boundaries(95.0, 1705.0, n_samples as u32);
        TofMzCalibration::from_parts(Some(row), 25.078, 20.157, n_samples, linear)
    }

    fn linear_mz_calibration(n_samples: usize) -> TofMzCalibration {
        let linear = Tof2MzConverter::from_boundaries(100.0, 1700.0, n_samples as u32);
        TofMzCalibration::from_parts(None, 0.0, 0.0, n_samples, linear)
    }

    #[test]
    fn frame_scratch_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<FrameScratch>();
    }

    #[test]
    fn frame_scratch_single_shot_streaming_and_visitors_match_byte_for_byte() {
        const N_SCANS: usize = 100;
        let edge_counts = [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 180];
        let edge_scans = [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 40];
        let mut edge_peaks = Vec::new();
        for (&s, &cnt) in edge_scans.iter().zip(&edge_counts) {
            for k in 0..cnt {
                edge_peaks.push((s, 5_000 + (k as u32) * 3, 10 + ((s + k * 7) % 100) as u32));
            }
        }
        // Duplicate TOF delta = 0 inside a 17-peak scan.
        edge_peaks.push((55, 8_000, 11));
        edge_peaks.push((55, 8_000, 13));
        for k in 0..15u32 {
            edge_peaks.push((55, 8_005 + k, 20 + k));
        }

        let mut large_peaks = Vec::with_capacity(N_SCANS * 180);
        for s in 0..N_SCANS {
            for k in 0..180usize {
                large_peaks.push((s, 10_000 + (k as u32) * 10, 50 + ((s * 3 + k) % 100) as u32));
            }
        }
        let tail_peaks = vec![(N_SCANS - 1, 12_345, 777)];

        let frames = [
            // (a) Single-shot (recorded content size) hitting all SIMD tail edges.
            (
                0i64,
                edge_peaks.len() as i64,
                N_SCANS,
                encode_tdf_frame_blob_with(N_SCANS, &edge_peaks, zstd_raw_frame_with_content_size),
            ),
            // (b) Streaming (unknown content size) >128 KiB multi-block frame.
            (
                9,
                large_peaks.len() as i64,
                N_SCANS,
                encode_tdf_frame_blob_with(N_SCANS, &large_peaks, zstd_raw_frame),
            ),
            // (c1) Concatenated 2-frame zstd payload, both with content sizes (single-shot).
            (
                9,
                edge_peaks.len() as i64,
                N_SCANS,
                encode_tdf_frame_blob_with(N_SCANS, &edge_peaks, |p| {
                    let (a, b) = p.split_at(p.len() / 2);
                    let mut out = zstd_raw_frame_with_content_size(a);
                    out.extend_from_slice(&zstd_raw_frame_with_content_size(b));
                    out
                }),
            ),
            // (c2) Concatenated 2-frame zstd payload, mixed content size (streaming session reset).
            (
                9,
                edge_peaks.len() as i64,
                N_SCANS,
                encode_tdf_frame_blob_with(N_SCANS, &edge_peaks, |p| {
                    let (a, b) = p.split_at(p.len() / 2);
                    let mut out = zstd_raw_frame_with_content_size(a);
                    out.extend_from_slice(&zstd_raw_frame(b));
                    out
                }),
            ),
            // (e) Native empty frame (NumPeaks = 0, 8-byte header-only).
            (
                9,
                0,
                N_SCANS,
                [8u32.to_le_bytes(), (N_SCANS as u32).to_le_bytes()].concat(),
            ),
            // (f) Single-shot frame with empty leading scans and 1 peak on the final scan.
            (
                0,
                tail_peaks.len() as i64,
                N_SCANS,
                encode_tdf_frame_blob_with(N_SCANS, &tail_peaks, zstd_raw_frame_with_content_size),
            ),
        ];
        let expected = [
            expected_frame_arrays(N_SCANS, &edge_peaks),
            expected_frame_arrays(N_SCANS, &large_peaks),
            expected_frame_arrays(N_SCANS, &edge_peaks),
            expected_frame_arrays(N_SCANS, &edge_peaks),
            expected_frame_arrays(N_SCANS, &[]),
            expected_frame_arrays(N_SCANS, &tail_peaks),
        ];
        assert!(frames[1].3.len() > 131_072);

        let d = write_synthetic_d("scratch_visitors", &frames);
        let reader = FrameReader::new(d.to_str().unwrap()).unwrap();
        assert_eq!(reader.empty_frame_count(), 1);
        assert_eq!(reader.max_scan_count(), N_SCANS);

        let mut scratch = FrameScratch::new();
        for &i in &[4usize, 1, 3, 0, 5, 2, 1, 4, 0, 3] {
            let (exp_off, exp_tof, exp_int) = &expected[i];
            let f_get = reader.get(i).unwrap();
            let f_scr = reader.get_with_scratch(i, &mut scratch).unwrap();
            assert_eq!(&f_get.scan_offsets, exp_off, "get frame {i} offsets");
            assert_eq!(&f_get.tof_indices, exp_tof, "get frame {i} tofs");
            assert_eq!(&f_get.intensities, exp_int, "get frame {i} intens");
            assert_eq!(
                f_scr.scan_offsets, f_get.scan_offsets,
                "scratch frame {i} offsets"
            );
            assert_eq!(
                f_scr.tof_indices, f_get.tof_indices,
                "scratch frame {i} tofs"
            );
            assert_eq!(
                f_scr.intensities, f_get.intensities,
                "scratch frame {i} intens"
            );

            let decoded = reader.decode_into(i, &mut scratch).unwrap();
            assert_eq!(decoded.scan_offsets(), exp_off.as_slice());
            assert_eq!(decoded.peak_count(), exp_tof.len());
            assert_eq!(decoded.scan_count(), N_SCANS);
            for range in [0..N_SCANS, 0..0, 2..17, 16..18, 40..200] {
                let rs = range.start.min(N_SCANS);
                let re = range.end.min(N_SCANS);
                let mut sub_tof = Vec::new();
                let mut sub_int = Vec::new();
                decoded
                    .visit_scan_range(range.clone(), |_, tofs, intens| {
                        sub_tof.extend_from_slice(tofs);
                        sub_int.extend_from_slice(intens);
                    })
                    .unwrap();
                let (ps, pe) = if rs >= re {
                    (0, 0)
                } else {
                    (exp_off[rs], exp_off[re])
                };
                assert_eq!(decoded.peak_count_in_scans(range), pe - ps);
                assert_eq!(&sub_tof[..], &exp_tof[ps..pe], "subrange frame {i} tofs");
                assert_eq!(&sub_int[..], &exp_int[ps..pe], "subrange frame {i} intens");
            }
            let _ = decoded;

            let mut ev_tof = Vec::with_capacity(exp_tof.len());
            let mut ev_int = Vec::with_capacity(exp_int.len());
            let mut ev_scans = Vec::with_capacity(exp_tof.len());
            let hdr = reader
                .visit_frame_events(i, &mut scratch, |s, t, x| {
                    ev_scans.push(s as usize);
                    ev_tof.push(t);
                    ev_int.push(x);
                })
                .unwrap();
            assert_eq!(hdr.index, i + 1);
            assert_eq!(&ev_tof, exp_tof, "events frame {i} tofs");
            assert_eq!(&ev_int, exp_int, "events frame {i} intens");
            let mut exp_scans = Vec::with_capacity(exp_tof.len());
            for (s, w) in exp_off.windows(2).enumerate() {
                exp_scans.resize(exp_scans.len() + (w[1] - w[0]), s);
            }
            assert_eq!(&ev_scans, &exp_scans, "events frame {i} scans");
        }
        drop(reader);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn frame_reader_rejects_corrupt_planar_headers_and_overflow_without_panicking() {
        let valid_blob = encode_tdf_frame_blob_with(
            1,
            &[(0, 100, 42), (0, 105, 7)],
            zstd_raw_frame_with_content_size,
        );
        let valid_planar = [2u32, 2, 10, 100, 2, 20];
        let valid_zstd = encode_raw_planar_blob(&valid_planar, 2, zstd_raw_frame);
        let trunc_zstd = {
            let mut raw = zstd_raw_frame(&[2u8, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0]);
            raw.truncate(raw.len() - 10);
            let mut out = Vec::with_capacity(8 + raw.len());
            out.extend_from_slice(&((8 + raw.len()) as u32).to_le_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&raw);
            out
        };
        let trailing_garbage = {
            let mut b = valid_zstd;
            b.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
            let bc = b.len() as u32;
            b[..4].copy_from_slice(&bc.to_le_bytes());
            b
        };

        let frames = [
            // 0: empty decompressed blob (0 B)
            (
                9i64,
                1i64,
                1usize,
                encode_raw_planar_blob(&[], 1, zstd_raw_frame_with_content_size),
            ),
            // 1: scan_count == 0
            (
                9,
                1,
                1,
                encode_raw_planar_blob(&[0, 0, 0], 1, zstd_raw_frame_with_content_size),
            ),
            // 2: scan_count > n_words
            (
                9,
                1,
                10,
                encode_raw_planar_blob(&[10, 0], 10, zstd_raw_frame_with_content_size),
            ),
            // 3: odd n_words - scan_count
            (
                9,
                1,
                2,
                encode_raw_planar_blob(&[2, 0, 5], 2, zstd_raw_frame_with_content_size),
            ),
            // 4: scan sizes sum > peak_count
            (
                9,
                1,
                2,
                encode_raw_planar_blob(&[2, 4, 10, 100], 2, zstd_raw_frame_with_content_size),
            ),
            // 5: scan sizes sum with u32::MAX overflow
            (
                9,
                1,
                3,
                encode_raw_planar_blob(
                    &[3, u32::MAX, u32::MAX, 10, 100],
                    3,
                    zstd_raw_frame_with_content_size,
                ),
            ),
            // 6: first-peak delta == 0
            (
                9,
                1,
                2,
                encode_raw_planar_blob(&[2, 2, 0, 100], 2, zstd_raw_frame_with_content_size),
            ),
            // 7: prefix-sum u32 overflow (u32::MAX + 2)
            (
                9,
                2,
                2,
                encode_raw_planar_blob(
                    &[2, 4, u32::MAX, 10, 2, 20],
                    2,
                    zstd_raw_frame_with_content_size,
                ),
            ),
            // 8: truncated zstd frame
            (9, 1, 2, trunc_zstd),
            // 9: trailing garbage after valid zstd frame
            (9, 2, 2, trailing_garbage),
            // 10: valid frame reused with the same scratch after every error
            (9, 2, 1, valid_blob),
        ];

        let d = write_synthetic_d("corrupt_planar", &frames);
        let reader = FrameReader::new(d.to_str().unwrap()).unwrap();
        let mut scratch = FrameScratch::new();
        for idx in 0..8 {
            let err = reader.get_with_scratch(idx, &mut scratch).unwrap_err();
            assert!(
                matches!(err, FrameReaderError::CorruptFrame),
                "frame {idx}: expected CorruptFrame, got {err:?}"
            );
            let ok = reader.get_with_scratch(10, &mut scratch).unwrap();
            assert_eq!(ok.tof_indices, vec![100, 105], "reuse after frame {idx}");
            assert_eq!(ok.intensities, vec![42, 7], "reuse after frame {idx}");
        }
        for idx in [8usize, 9] {
            let err = reader.get_with_scratch(idx, &mut scratch).unwrap_err();
            assert!(
                matches!(err, FrameReaderError::TdfBlobReaderError(_))
                    && err.to_string().contains("Decompression"),
                "frame {idx}: expected Decompression error, got {err:?}"
            );
            let ok = reader.get_with_scratch(10, &mut scratch).unwrap();
            assert_eq!(ok.tof_indices, vec![100, 105], "reuse after frame {idx}");
            assert_eq!(ok.intensities, vec![42, 7], "reuse after frame {idx}");
        }
        drop(reader);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn packed_centroid_2d_is_bit_identical_to_reference_tuple_centroid_2d() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Verify radix_sort_packed across all four (skip0, skip1) branches and stability.
        let mut tmp = Vec::new();
        for case in 0..4u8 {
            let mut v: Vec<u64> = (0..1024usize)
                .map(|k| {
                    let tof = match case {
                        0 => 42_000u32,
                        1 => 20_480 + (next_u64() % 1000) as u32,
                        2 => ((next_u64() % 64) as u32) * 1024 + 17,
                        _ => (next_u64() % (1 << 20)) as u32,
                    };
                    pack_pt(tof, (k % 4096) as u32, k as u32)
                })
                .collect();
            let mut ref_v = v.clone();
            ref_v.sort_by_key(|&w| unpack_tof(w));
            radix_sort_packed(&mut v, &mut tmp);
            assert_eq!(v, ref_v, "radix_sort_packed case {case}");
        }

        let mz_cals = [pro_mz_calibration(400_000), linear_mz_calibration(400_000)];
        let im_cals = [
            ScanImCalibration::from_rows(
                &[(2i64, [0.0, 1.0, 100.0, 101.0, 0.0, 0.5, 100.0])],
                linear(),
            ),
            ScanImCalibration::from_rows(&[], linear()),
        ];
        let mut scratch = CentroidScratch::default();

        for (mz_idx, mz_cal) in mz_cals.iter().enumerate() {
            let gap_lut = mz_cal.max_tof_gap(P.mz_ppm);
            for (im_idx, im_cal) in im_cals.iter().enumerate() {
                let im_lut = im_cal.scan_lut(1024);
                for &min_points in &[1u32, 2] {
                    for &(mz_valley, im_valley) in &[(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
                    {
                        let params = TdfParams {
                            min_points,
                            mz_valley,
                            im_valley,
                            mz_smooth_ppm: 4.0,
                            im_smooth_scans: 2.0,
                            im_gap_scans: 5,
                            ..P
                        };
                        let cal = CalTables {
                            mz: mz_cal,
                            im: im_cal,
                            max_tof_gap: &gap_lut,
                            scan_im_lut: &im_lut,
                            p: &params,
                        };
                        for &size in &[0usize, 1, 37, 4096] {
                            let base: Vec<(u32, u32, u32)> = (0..size)
                                .map(|k| {
                                    let tof = if k % 5 == 0 {
                                        150_000 + (k as u32 % 4)
                                    } else if k % 11 == 0 {
                                        20_480 + (next_u64() % 20) as u32
                                    } else {
                                        50_000 + (next_u64() % 2500) as u32
                                    };
                                    let scan = if k % 7 == 0 {
                                        12
                                    } else {
                                        10 + (next_u64() % 40) as u32
                                    };
                                    let inten = match k % 4 {
                                        0 => 1 << (k % 12),
                                        1 => 3 + (next_u64() % 97) as u32,
                                        2 => 7 + (next_u64() % 500) as u32,
                                        _ => 1 + (next_u64() % 1000) as u32,
                                    };
                                    (tof, scan, inten)
                                })
                                .collect();
                            let mut ref_pts = base.clone();
                            let expected = centroid_2d(
                                &mut ref_pts,
                                |t| mz_cal.mz_u32(t),
                                |s| im_cal.im(s),
                                &params,
                            );
                            scratch.packed_pts.clear();
                            scratch
                                .packed_pts
                                .extend(base.iter().map(|&(t, s, x)| pack_pt(t, s, x)));
                            let got_packed = centroid_2d_packed(&cal, &mut scratch);
                            assert_centroids_bit_eq(
                                &got_packed,
                                &expected,
                                &format!("packed mz={mz_idx} im={im_idx} mp={min_points} v=({mz_valley},{im_valley}) n={size}"),
                            );
                            scratch.fallback_pts.clear();
                            scratch.fallback_pts.extend_from_slice(&base);
                            let got_tuple = centroid_2d_tuples_with_lut(&cal, &mut scratch);
                            assert_centroids_bit_eq(
                                &got_tuple,
                                &expected,
                                &format!("tuple mz={mz_idx} im={im_idx} mp={min_points} v=({mz_valley},{im_valley}) n={size}"),
                            );
                        }
                    }
                }
            }
        }

        // Also exercise the !direct_emit branch (mz_ppm < 1e-3).
        let tiny_ppm = TdfParams {
            mz_ppm: 1e-4,
            min_points: 1,
            ..P
        };
        let mz_cal = &mz_cals[0];
        let im_cal = &im_cals[0];
        let gap_lut = mz_cal.max_tof_gap(tiny_ppm.mz_ppm);
        let im_lut = im_cal.scan_lut(1024);
        let cal = CalTables {
            mz: mz_cal,
            im: im_cal,
            max_tof_gap: &gap_lut,
            scan_im_lut: &im_lut,
            p: &tiny_ppm,
        };
        let base: Vec<(u32, u32, u32)> = (0..37u32)
            .map(|k| (100_000 + (k % 9), 10 + (k % 6), 3 + k * 2))
            .collect();
        let expected = centroid_2d(
            &mut base.clone(),
            |t| mz_cal.mz_u32(t),
            |s| im_cal.im(s),
            &tiny_ppm,
        );
        scratch.packed_pts.clear();
        scratch
            .packed_pts
            .extend(base.iter().map(|&(t, s, x)| pack_pt(t, s, x)));
        let got = centroid_2d_packed(&cal, &mut scratch);
        assert_centroids_bit_eq(&got, &expected, "packed tiny_ppm");
    }

    #[test]
    fn packed_centroid_2d_fallback_handles_high_scans_and_large_tof() {
        let high_scan_peaks = vec![
            (0usize, 1000u32, 3u32),
            (1, 1001, 5),
            (4999, 1000, 7),
            (4999, 1002, 11),
        ];
        // Early normal peaks pack first; late tof > PACK_MAX_TOF forces mid-stream fallback.
        let mut large_tof_peaks = Vec::new();
        for k in 0..20u32 {
            large_tof_peaks.push((10usize, 500 + k, 13 + k));
        }
        large_tof_peaks.push((10, 2_000_000, 17));
        large_tof_peaks.push((11, 2_000_001, 19));

        let frames = [
            (
                0i64,
                high_scan_peaks.len() as i64,
                5000usize,
                encode_tdf_frame_blob_with(
                    5000,
                    &high_scan_peaks,
                    zstd_raw_frame_with_content_size,
                ),
            ),
            (
                0,
                large_tof_peaks.len() as i64,
                100,
                encode_tdf_frame_blob_with(100, &large_tof_peaks, zstd_raw_frame_with_content_size),
            ),
        ];
        let d = write_synthetic_d("packed_fallback", &frames);
        let reader = FrameReader::new(d.to_str().unwrap()).unwrap();
        let mz = linear_mz_calibration(100);
        let im = ScanImCalibration::from_rows(&[], linear());
        let p = TdfParams { min_points: 1, ..P };
        let ctx = Ctx {
            max_tof_gap: mz.max_tof_gap(p.mz_ppm),
            scan_im_lut: im.scan_lut(128),
            mz,
            im,
            p,
            top_ms1: 0,
            top_ms2: 0,
            ms1: None,
            ms1_points: AtomicU64::new(0),
            ms1_kept: AtomicU64::new(0),
        };
        let mut f_scratch = FrameScratch::new();
        let mut c_scratch = CentroidScratch::default();
        for (idx, peaks) in [(0usize, &high_scan_peaks), (1usize, &large_tof_peaks)] {
            let decoded = reader.decode_into(idx, &mut f_scratch).unwrap();
            let used_tuple = unpack_scans_to_scratch(
                &decoded,
                0..usize::MAX,
                &mut c_scratch.packed_pts,
                &mut c_scratch.fallback_pts,
                false,
            )
            .unwrap();
            assert!(used_tuple, "frame {idx} must trigger tuple fallback");
            let got = ctx
                .spectrum_decoded(&decoded, 0..usize::MAX, 0, None, &mut c_scratch)
                .unwrap();
            let mut ref_pts: Vec<(u32, u32, u32)> =
                peaks.iter().map(|&(s, t, x)| (t, s as u32, x)).collect();
            let expected =
                centroid_2d(&mut ref_pts, |t| ctx.mz.mz_u32(t), |s| ctx.im.im(s), &ctx.p);
            assert_centroids_bit_eq(&got, &expected, &format!("fallback frame {idx}"));
        }
        drop(reader);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn max_tof_gap_lut_matches_float_predicate_at_exact_boundaries() {
        let cals = [
            ("model", pro_mz_calibration(400_000)),
            ("linear", linear_mz_calibration(400_000)),
        ];
        for (name, cal) in &cals {
            assert!(cal.monotone, "{name} table must be monotone");
            assert!(cal.max_tof_gap(-1.0).is_empty());
            assert!(cal.max_tof_gap(f64::NAN).is_empty());
            let n = cal.table.len();
            let mut samples: Vec<usize> = (0..n).step_by(137).collect();
            samples.extend(0..20.min(n));
            samples.extend(n.saturating_sub(20)..n);
            for &mz_ppm in &[10.0, 50.0, 5000.0] {
                let gap = cal.max_tof_gap(mz_ppm);
                assert_eq!(gap.len(), n);
                if mz_ppm >= 5000.0 {
                    assert!(
                        gap.contains(&u8::MAX),
                        "{name} ppm={mz_ppm}: expected u8::MAX sentinel"
                    );
                }
                for &t in &samples {
                    let g = gap[t];
                    if g != u8::MAX {
                        let d = g as usize;
                        let prev = cal.table[t];
                        let tol = prev * mz_ppm * 1e-6;
                        assert!(
                            t + d + 1 < n,
                            "{name} ppm={mz_ppm} t={t}: sentinel expected near tail"
                        );
                        assert!(
                            cal.table[t + d] - prev <= tol,
                            "{name} ppm={mz_ppm} t={t} d={d}: within tol failed"
                        );
                        assert!(
                            cal.table[t + d + 1] - prev > tol,
                            "{name} ppm={mz_ppm} t={t} d={d}: strictly exceeds failed"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tdf_load_single_pass_matches_two_pass_reference_bit_for_bit() {
        const N_SCANS: usize = 100;
        let mut frames = vec![(
            0i64,
            0i64,
            N_SCANS,
            [8u32.to_le_bytes(), (N_SCANS as u32).to_le_bytes()].concat(),
        )];
        frames.push((
            9,
            0,
            N_SCANS,
            [8u32.to_le_bytes(), (N_SCANS as u32).to_le_bytes()].concat(),
        ));
        for fi in 0..6usize {
            let mut peaks = Vec::new();
            // Slot 0: scans 10..40 (mix of single-ion and multi-point + valley-split profiles).
            peaks.push((12, 50_000 + (fi as u32) * 50, 3 + fi as u32));
            peaks.push((13, 50_001 + (fi as u32) * 50, 7 + fi as u32));
            peaks.push((20, 80_000 + (fi as u32) * 30, 11));
            for (k, &x) in [1u32, 4, 9, 4, 1, 1, 4, 9, 4, 1].iter().enumerate() {
                peaks.push((25 + k, 120_000, x + fi as u32));
            }
            // Slot 1: scans 50..80 (singletons with non-power-of-two intensities + pairs).
            peaks.push((55, 60_000 + (fi as u32) * 40, 5 + fi as u32));
            peaks.push((65, 90_000 + (fi as u32) * 20, 16));
            peaks.push((66, 90_000 + (fi as u32) * 20, 19));
            let blob =
                encode_tdf_frame_blob_with(N_SCANS, &peaks, zstd_raw_frame_with_content_size);
            frames.push((9, peaks.len() as i64, N_SCANS, blob));
        }

        let d = write_synthetic_d("load_single_pass", &frames);
        let path = d.to_str().unwrap();
        let raw = RawTdf::open(path).unwrap();
        let both_valleys = TdfParams {
            mz_valley: 0.5,
            im_valley: 0.5,
            im_smooth_scans: 1.0,
            ..P
        };
        for params in [P, V, both_valleys] {
            let got = load(path, &params).unwrap();
            let one = TdfParams {
                min_points: 1,
                ..params
            };
            let two = TdfParams {
                min_points: 2,
                ..params
            };
            let mut expected = TdfLoad::default();
            for i in 0..raw.reader.len() {
                let f = raw.frame(i).unwrap();
                if f.ms_level != MSLevel::MS2 {
                    continue;
                }
                expected.ms2_frames += 1;
                expected.sampled_frames += 1;
                let q = &f.quadrupole_settings;
                for k in 0..q.len() {
                    let s0 = q.scan_starts[k].min(f.scan_offsets.len().saturating_sub(1));
                    let s1 = q.scan_ends[k].min(f.scan_offsets.len().saturating_sub(1));
                    let mut pts = Vec::new();
                    for s in s0..s1 {
                        for p_idx in f.scan_offsets[s]..f.scan_offsets[s + 1] {
                            pts.push((f.tof_indices[p_idx], s as u32, f.intensities[p_idx]));
                        }
                    }
                    let mut c1 = pts.clone();
                    let all = centroid_2d(&mut c1, |t| raw.mz.mz_u32(t), |s| raw.im.im(s), &one);
                    let kept = centroid_2d(&mut pts, |t| raw.mz.mz_u32(t), |s| raw.im.im(s), &two);
                    let sum = |c: &Centroids| c.inten.iter().map(|&x| x as f64).sum::<f64>();
                    expected.spectra += 1;
                    expected.centroids += all.inten.len() as u64;
                    expected.single_ion += (all.inten.len() - kept.inten.len()) as u64;
                    expected.intensity += sum(&all);
                    expected.single_ion_intensity += sum(&all) - sum(&kept);
                }
            }
            assert_eq!(got.ms2_frames, expected.ms2_frames);
            assert_eq!(got.sampled_frames, expected.sampled_frames);
            assert_eq!(got.spectra, expected.spectra);
            assert_eq!(got.centroids, expected.centroids);
            assert_eq!(got.single_ion, expected.single_ion);
            assert_eq!(got.intensity.to_bits(), expected.intensity.to_bits());
            assert_eq!(
                got.single_ion_intensity.to_bits(),
                expected.single_ion_intensity.to_bits()
            );
        }
        drop(raw);
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn build_pipelined_synthetic_d(tag: &str, n_frames: usize) -> std::path::PathBuf {
        const N_SCANS: usize = 100;
        let mut frames = Vec::with_capacity(n_frames);
        for idx in 0..n_frames {
            let msms_type = if idx % 10 == 0 { 0i64 } else { 9i64 };
            if idx % 17 == 0 {
                frames.push((
                    msms_type,
                    0,
                    N_SCANS,
                    [8u32.to_le_bytes(), (N_SCANS as u32).to_le_bytes()].concat(),
                ));
                continue;
            }
            let mut peaks = Vec::new();
            if msms_type == 0 {
                // Include a 7-scan mobility streak so ms1_denoise retains signal too.
                for s in 12..19usize {
                    peaks.push((s, 100_000 + (idx as u32) * 3, 200 + (s as u32)));
                }
                peaks.push((55, 150_000 + (idx as u32) * 5, 33));
                peaks.push((56, 150_001 + (idx as u32) * 5, 41));
            } else {
                for s in [15usize, 16, 55, 56] {
                    peaks.push((s, 80_000 + (idx as u32) * 7, 50 + (s as u32)));
                    peaks.push((s, 80_002 + (idx as u32) * 7, 70 + (idx as u32 % 13)));
                }
            }
            let compress: fn(&[u8]) -> Vec<u8> = if idx % 3 == 0 {
                zstd_raw_frame
            } else {
                zstd_raw_frame_with_content_size
            };
            let blob = encode_tdf_frame_blob_with(N_SCANS, &peaks, compress);
            frames.push((msms_type, peaks.len() as i64, N_SCANS, blob));
        }
        write_synthetic_d(tag, &frames)
    }

    #[test]
    fn tdf_drive_pipelined_matches_serial_bit_for_bit_across_thread_counts() {
        let d = build_pipelined_synthetic_d("drive_pipeline", 160);
        let path = d.to_str().unwrap().to_string();
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for ms1_denoise in [false, true] {
            let p = TdfParams {
                ms1_denoise,
                ..TdfParams::default()
            };
            let collect = |run_path: &str| {
                let mut out = Vec::new();
                let n = drive(run_path, 0, &p, 0, 0, |i, s| {
                    out.push((i, s));
                    Ok(())
                })
                .unwrap();
                assert_eq!(n, out.len());
                out
            };
            let serial = pool1.install(|| collect(&path));
            let par4 = pool4.install(|| collect(&path));
            let path_bg = path.clone();
            let outside = std::thread::spawn(move || {
                let mut out = Vec::new();
                let n = drive(&path_bg, 0, &p, 0, 0, |i, s| {
                    out.push((i, s));
                    Ok(())
                })
                .unwrap();
                assert_eq!(n, out.len());
                out
            })
            .join()
            .unwrap();
            assert_decoded_bit_eq(&par4, &serial, &format!("par4 denoise={ms1_denoise}"));
            assert_decoded_bit_eq(&outside, &serial, &format!("outside denoise={ms1_denoise}"));
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn tdf_drive_propagates_sink_error_and_first_frame_error_cleanly() {
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        // (a) sink returns Err mid-stream across multi-batch .d.
        let d_sink = build_pipelined_synthetic_d("drive_sink_err", 160);
        let path_sink = d_sink.to_str().unwrap();
        let mut seen = Vec::new();
        let err = pool4
            .install(|| {
                drive(path_sink, 0, &TdfParams::default(), 0, 0, |i, _| {
                    seen.push(i);
                    if i == 45 {
                        bail!("stop here");
                    }
                    Ok(())
                })
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("stop here"), "{err}");
        assert_eq!(seen, (0..=45u32).collect::<Vec<_>>());
        std::fs::remove_dir_all(&d_sink).unwrap();

        // (b) Corrupt frame in batch 1 (37), plus later corrupt frames (38, 70):
        // all frames before 37 are delivered in order, and frame 37's error is reported.
        const N_SCANS: usize = 100;
        let mut frames = Vec::with_capacity(96);
        let mut expected_before_37 = 0u32;
        for idx in 0..96usize {
            let msms_type = if idx % 10 == 0 { 0i64 } else { 9i64 };
            if idx == 37 || idx == 38 || idx == 70 {
                let mut bad = Vec::new();
                bad.extend_from_slice(&12u32.to_le_bytes());
                bad.extend_from_slice(&(N_SCANS as u32).to_le_bytes());
                bad.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
                frames.push((msms_type, 2, N_SCANS, bad));
            } else {
                let peaks = vec![(15usize, 10_000u32, 10u32), (16, 10_001, 20)];
                let blob =
                    encode_tdf_frame_blob_with(N_SCANS, &peaks, zstd_raw_frame_with_content_size);
                frames.push((msms_type, peaks.len() as i64, N_SCANS, blob));
                if idx < 37 {
                    expected_before_37 += if msms_type == 0 { 1 } else { 2 };
                }
            }
        }
        let d_corrupt = write_synthetic_d("drive_first_err", &frames);
        let path_corrupt = d_corrupt.to_str().unwrap();
        let mut seen_corrupt = Vec::new();
        let err = pool4
            .install(|| {
                drive(path_corrupt, 0, &TdfParams::default(), 0, 0, |i, _| {
                    seen_corrupt.push(i);
                    Ok(())
                })
            })
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("frame 37") && err.contains("Decompression"),
            "{err}"
        );
        assert_eq!(seen_corrupt, (0..expected_before_37).collect::<Vec<_>>());
        std::fs::remove_dir_all(&d_corrupt).unwrap();
    }

    /// Real-data check: `MUMDIA_BENCH_TDF=/path/run.d cargo test -- --ignored tdf_real`.
    #[test]
    #[ignore]
    fn tdf_real_diapasef_frames_split_into_slots_with_mobility_inside_them() {
        let Ok(path) = std::env::var("MUMDIA_BENCH_TDF") else {
            return;
        };
        let (mut ms1, mut ms2) = (0, 0);
        drive(&path, 60, &TdfParams::default(), 0, 0, |_, d| {
            match d {
                Decoded::Ms1 { mz, im, .. } => {
                    ms1 += 1;
                    assert_eq!(im.unwrap().len(), mz.len());
                }
                Decoded::Ms2(r) => {
                    ms2 += 1;
                    let (lo, hi) = (r.im_lo.unwrap(), r.im_hi.unwrap());
                    let im = r.im.unwrap();
                    assert_eq!(im.len(), r.mz.len());
                    assert!(im.iter().all(|&v| v >= lo - 1e-3 && v <= hi + 1e-3));
                    assert!(r.mz.windows(2).all(|w| w[0] <= w[1]));
                }
                _ => {}
            }
            Ok(())
        })
        .unwrap();
        assert!(ms1 > 0 && ms2 > 0);
        eprintln!("first 60 frames: {ms1} MS1, {ms2} MS2 slot spectra");
    }
}
