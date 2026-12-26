//! MS1 precursor mass offset (`extract.ms1_calibrate`).
//!
//! The fragment offset is learned by the seed (`masscal`), the MS1 one was not: on the
//! single-cell and HeLa Astral runs the MS1 mono peaks sit +1.9 to +2.35 ppm from the
//! theoretical m/z, so a +-5 ppm MS1 read is centred off the signal and reaches further into
//! interfering peaks on the other side. The offset is the median signed ppm error of the
//! most intense MS1 peak within `search_ppm` of each confident seed anchor's precursor m/z,
//! in the MS1 scan nearest its observed RT and the scans either side.
//!
//! On spectra that carry 1/K0 (a diaPASEF `.d`, seed v2 with `observed_im`) the most intense
//! peak within 15 ppm is often another ion in a different mobility band, so an anchor with
//! an `observed_im` takes, over the same scans, the in-tolerance peak whose 1/K0 lies
//! nearest it (`spectra::ms1_peak_near`, the rule extract's `ms1_apex_im` uses). Every other
//! anchor, and every 3D run, keeps the most-intense rule.
use std::collections::{hash_map::Entry, HashMap};

use anyhow::Result;
use mumdia_io::table::TableFile;

use crate::calibrate::percentile;
use crate::spectra::{load_ms1_run, ms1_peak_near_slices, Ms1Run, Ms1Scan, ScanIm};

/// Fewest anchors that still give a usable median.
const MIN_ANCHORS: usize = 30;

/// The window (ppm) each anchor's MS1 peak is searched in.
const SEARCH_PPM: f64 = 15.0;

#[derive(Clone, Copy)]
struct SeedAnchor {
    mz: f64,
    rt: f64,
    im: Option<f64>,
}

/// Decode only confident seed anchors (one per candidate, best-scoring row, first on a tie,
/// in ascending seed row order) so every raw seed column is dropped before MS1 scanning.
fn load_seed_anchors(seed_psms: &str, q_max: f64) -> Result<Vec<SeedAnchor>> {
    let seed = TableFile::open(seed_psms)?;
    // 1 B/row Vec<bool> instead of Vec<String> (24 B + heap alloc/row); identical NULL refusal.
    let is_target = seed.str_eq("label", "target")?;
    let q = seed.f64("spectrum_q")?;
    let mz = seed.f64("precursor_mz")?;
    let rt = seed.f64("observed_rt")?;
    // 8 B/row Vec<f64> (NULL -> NaN) instead of 16 B/row Vec<Option<f64>>; filtered by is_finite().
    let obs_im: Option<Vec<f64>> = if seed.has_column("observed_im") {
        Some(seed.f64("observed_im")?)
    } else {
        None
    };
    // A precursor m/z of 0 has no ppm error (0 / 0).
    let confident = |i: usize| {
        is_target[i] && q[i] < q_max && mz[i].is_finite() && mz[i] > 0.0 && rt[i].is_finite()
    };
    // One anchor per candidate, its best-scoring row (the first on a tie), in seed order. The
    // seed search writes one row per candidate already; a table that holds a candidate once
    // per spectrum would otherwise reach `MIN_ANCHORS` on one abundant peptide and take the
    // median of its error alone. A table without the columns keeps every row.
    let rows: Vec<usize> = if seed.has_column("candidate_id") {
        let cid = seed.u32("candidate_id")?;
        let score: Option<Vec<f64>> = if seed.has_column("score") {
            Some(seed.f64("score")?)
        } else {
            None
        };
        let s = |i: usize| score.as_ref().map_or(0.0, |v| v[i]);
        let mut best: HashMap<u32, usize> = HashMap::new();
        for i in (0..seed.nrows).filter(|&i| confident(i)) {
            match best.entry(cid[i]) {
                Entry::Vacant(e) => {
                    e.insert(i);
                }
                Entry::Occupied(mut e) => {
                    let j = *e.get();
                    let si = s(i);
                    let sj = s(j);
                    // A score that is not a number never replaces one that is; a finite score
                    // replaces a NaN or a smaller score; ties keep the first row seen.
                    if !si.is_nan() && (sj.is_nan() || si > sj) {
                        e.insert(i);
                    }
                }
            }
        }
        let mut rows: Vec<usize> = best.into_values().collect();
        rows.sort_unstable();
        rows
    } else {
        (0..seed.nrows).filter(|&i| confident(i)).collect()
    };
    // A 1/K0 that is not a number (or NULL) is none: the most-intense rule, not the first
    // peak in the window (every distance from NaN compares false).
    Ok(rows
        .into_iter()
        .map(|i| SeedAnchor {
            mz: mz[i],
            rt: rt[i],
            im: obs_im.as_ref().map(|v| v[i]).filter(|x| x.is_finite()),
        })
        .collect())
}

trait Ms1Source {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn mz(&self, i: usize) -> &[f32];
    fn intensity(&self, i: usize) -> &[f32];
    fn im(&self, i: usize) -> Option<ScanIm<'_>>;
}

impl Ms1Source for [Ms1Scan] {
    #[inline]
    fn len(&self) -> usize {
        <[Ms1Scan]>::len(self)
    }
    #[inline]
    fn mz(&self, i: usize) -> &[f32] {
        &self[i].mz
    }
    #[inline]
    fn intensity(&self, i: usize) -> &[f32] {
        &self[i].intensity
    }
    #[inline]
    fn im(&self, i: usize) -> Option<ScanIm<'_>> {
        self[i].im.as_deref().map(ScanIm::F32)
    }
}

impl Ms1Source for Ms1Run {
    #[inline]
    fn len(&self) -> usize {
        Ms1Run::len(self)
    }
    #[inline]
    fn mz(&self, i: usize) -> &[f32] {
        Ms1Run::mz(self, i)
    }
    #[inline]
    fn intensity(&self, i: usize) -> &[f32] {
        Ms1Run::intensity(self, i)
    }
    #[inline]
    fn im(&self, i: usize) -> Option<ScanIm<'_>> {
        Ms1Run::im(self, i)
    }
}

fn compute_anchor_errors<S: Ms1Source + ?Sized>(
    anchors: &[SeedAnchor],
    ms1: &S,
    rts: &[f64],
    search_ppm: f64,
) -> Option<Vec<AnchorError>> {
    if anchors.len() < MIN_ANCHORS || ms1.is_empty() {
        return None;
    }
    let mut ppm = Vec::with_capacity(anchors.len());
    for &anchor in anchors {
        let (m, r, im) = (anchor.mz, anchor.rt, anchor.im);
        let j = rts.partition_point(|&x| x < r).min(rts.len() - 1);
        let j = if j > 0 && (r - rts[j - 1]).abs() < (rts[j] - r).abs() {
            j - 1
        } else {
            j
        };
        let scan_range = j.saturating_sub(1)..=(j + 1).min(ms1.len() - 1);
        // 4D: the in-tolerance peak nearest the anchor's 1/K0 over the same scans, the
        // first scan winning a tie, as the most-intense rule below lets the first win.
        if let Some(im_val) = im.filter(|_| scan_range.clone().any(|si| ms1.im(si).is_some())) {
            let mut best: Option<(f64, f64)> = None; // (1/K0 distance, observed m/z)
            for si in scan_range {
                let Some(sim) = ms1.im(si) else {
                    continue;
                };
                let smz = ms1.mz(si);
                let sint = ms1.intensity(si);
                let Some(k) =
                    ms1_peak_near_slices(smz, sint, Some(sim), m, search_ppm, Some(im_val))
                else {
                    continue;
                };
                let d = (sim.get(k) as f64 - im_val).abs();
                if best.is_none_or(|(b, _)| d < b) {
                    best = Some((d, smz[k] as f64));
                }
            }
            if let Some((_, obs)) = best {
                ppm.push(AnchorError {
                    mz: m,
                    rt: r,
                    ppm: (obs - m) / m * 1e6,
                });
            }
            continue;
        }
        let (lo, hi) = (m * (1.0 - search_ppm * 1e-6), m * (1.0 + search_ppm * 1e-6));
        let mut best: Option<(f32, f64)> = None;
        for si in scan_range {
            let smz = ms1.mz(si);
            let sint = ms1.intensity(si);
            let mut i = smz.partition_point(|&x| (x as f64) < lo);
            while i < smz.len() && (smz[i] as f64) <= hi {
                // A peak without a positive intensity is no signal, and one that is not a
                // number, taken first, would keep every later peak out.
                let it = sint[i];
                if it.is_finite() && it > 0.0 && best.is_none_or(|(b, _)| it > b) {
                    best = Some((it, smz[i] as f64));
                }
                i += 1;
            }
        }
        if let Some((_, obs)) = best {
            ppm.push(AnchorError {
                mz: m,
                rt: r,
                ppm: (obs - m) / m * 1e6,
            });
        }
    }
    if ppm.len() < MIN_ANCHORS {
        return None;
    }
    Some(ppm)
}

fn apply_estimate(
    cfg: &mumdia_core::config::ExtractConfig,
    est: Option<(f64, usize)>,
) -> mumdia_core::config::ExtractConfig {
    let mut out = cfg.clone();
    match est {
        Some((off, n)) => {
            tracing::info!(
                ms1_ppm_offset = off,
                anchors = n,
                "extract: MS1 mass offset learned from the seed"
            );
            out.ms1_ppm_offset = off;
        }
        None => tracing::warn!(
            "extract: too few seed anchors with an MS1 peak; MS1 offset left at {}",
            cfg.ms1_ppm_offset
        ),
    }
    out
}

/// `(offset_ppm, anchors used)`, or `None` with fewer than `MIN_ANCHORS` anchors.
pub fn estimate(
    seed_psms: &str,
    ms1: &[Ms1Scan],
    q_max: f64,
    search_ppm: f64,
) -> Result<Option<(f64, usize)>> {
    Ok(anchor_errors(seed_psms, ms1, q_max, search_ppm)?.map(|e| {
        let ppm: Vec<f64> = e.iter().map(|a| a.ppm).collect();
        (percentile(&ppm, 0.5), ppm.len())
    }))
}

/// [`estimate`] over a flat [`Ms1Run`] (`DIAPASEF-18`).
pub fn estimate_run(
    seed_psms: &str,
    ms1: &Ms1Run,
    q_max: f64,
    search_ppm: f64,
) -> Result<Option<(f64, usize)>> {
    Ok(
        anchor_errors_run(seed_psms, ms1, q_max, search_ppm)?.map(|e| {
            let ppm: Vec<f64> = e.iter().map(|a| a.ppm).collect();
            (percentile(&ppm, 0.5), ppm.len())
        }),
    )
}

/// One anchor's MS1 error: its precursor m/z, its observed retention time and the signed ppm
/// error of the MS1 peak it took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorError {
    pub mz: f64,
    pub rt: f64,
    pub ppm: f64,
}

/// The MS1 error of every confident seed anchor with an MS1 peak within `search_ppm` in the
/// run's MS1 scans `ms1`, in seed order, or `None` with fewer than `MIN_ANCHORS` such anchors.
pub fn anchor_errors(
    seed_psms: &str,
    ms1: &[Ms1Scan],
    q_max: f64,
    search_ppm: f64,
) -> Result<Option<Vec<AnchorError>>> {
    let anchors = load_seed_anchors(seed_psms, q_max)?;
    if anchors.len() < MIN_ANCHORS || ms1.is_empty() {
        return Ok(None);
    }
    let rts: Vec<f64> = ms1.iter().map(|s| s.rt_seconds).collect();
    Ok(compute_anchor_errors(&anchors, ms1, &rts, search_ppm))
}

/// [`anchor_errors`] over a flat [`Ms1Run`], reusing `ms1.rt_seconds()` zero-copy.
pub fn anchor_errors_run(
    seed_psms: &str,
    ms1: &Ms1Run,
    q_max: f64,
    search_ppm: f64,
) -> Result<Option<Vec<AnchorError>>> {
    let anchors = load_seed_anchors(seed_psms, q_max)?;
    Ok(compute_anchor_errors(
        &anchors,
        ms1,
        ms1.rt_seconds(),
        search_ppm,
    ))
}

/// `cfg` with `ms1_ppm_offset` learned from `seed_psms` when `ms1_calibrate` is set; `cfg`
/// unchanged otherwise, or when too few anchors find an MS1 peak (logged). The MS1 artifact
/// `ms1_path` is decoded only when `ms1_calibrate` is set.
pub fn extract_cfg(
    cfg: &mumdia_core::config::ExtractConfig,
    seed_psms: &str,
    ms1_path: &str,
    q_max: f64,
) -> Result<mumdia_core::config::ExtractConfig> {
    extract_cfg_with_run(cfg, seed_psms, ms1_path, q_max).map(|(c, _)| c)
}

/// [`extract_cfg`] on MS1 scans the caller has decoded already: the grouped run learns the
/// offset on the scans its extraction phase decodes anyway, instead of decoding them twice.
pub fn extract_cfg_scans(
    cfg: &mumdia_core::config::ExtractConfig,
    seed_psms: &str,
    ms1: &[Ms1Scan],
    q_max: f64,
) -> Result<mumdia_core::config::ExtractConfig> {
    if !cfg.ms1_calibrate.is_on() {
        return Ok(cfg.clone());
    }
    Ok(apply_estimate(
        cfg,
        estimate(seed_psms, ms1, q_max, SEARCH_PPM)?,
    ))
}

/// [`extract_cfg`] on a flat [`Ms1Run`] the caller has decoded already (`DIAPASEF-18`).
pub fn extract_cfg_run(
    cfg: &mumdia_core::config::ExtractConfig,
    seed_psms: &str,
    ms1: &Ms1Run,
    q_max: f64,
) -> Result<mumdia_core::config::ExtractConfig> {
    if !cfg.ms1_calibrate.is_on() {
        return Ok(cfg.clone());
    }
    Ok(apply_estimate(
        cfg,
        estimate_run(seed_psms, ms1, q_max, SEARCH_PPM)?,
    ))
}

/// [`extract_cfg`] returning the decoded [`Ms1Run`] alongside the calibrated config so
/// callers can hand the flat run directly to extraction without decoding MS1 twice. Returns
/// `(cfg.clone(), None)` without opening `ms1_path` when `ms1_calibrate` is off, and
/// `(_, None)` when the MS1 table has zero scans.
pub fn extract_cfg_with_run(
    cfg: &mumdia_core::config::ExtractConfig,
    seed_psms: &str,
    ms1_path: &str,
    q_max: f64,
) -> Result<(mumdia_core::config::ExtractConfig, Option<Ms1Run>)> {
    if !cfg.ms1_calibrate.is_on() {
        return Ok((cfg.clone(), None));
    }
    let ms1 = load_ms1_run(ms1_path)?;
    let out = extract_cfg_run(cfg, seed_psms, &ms1, q_max)?;
    Ok((out, (!ms1.is_empty()).then_some(ms1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectra::load_ms1;
    use mumdia_core::config::{ExtractConfig, Ms1Calibrate};
    use mumdia_io::table::{write_table, Col};

    fn scratch(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mumdia_ms1cal_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_string_lossy().to_string()
    }

    /// One MS1 scan per anchor RT holding, around each anchor's m/z, an intense interferent
    /// at +6 ppm in another mobility band and the precursor at +2 ppm at the anchor's 1/K0.
    /// The 3D rule takes the interferent; with `observed_im` (4D) the precursor is taken.
    #[test]
    fn on_4d_the_peak_nearest_the_seed_mobility_is_taken() {
        let n = 40usize;
        let mz: Vec<f64> = (0..n).map(|i| 500.0 + i as f64 * 7.0).collect();
        let rt: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 10.0).collect();
        let im: Vec<f64> = (0..n).map(|i| 0.8 + i as f64 * 0.005).collect();
        let at = |m: f64, ppm: f64| (m * (1.0 + ppm * 1e-6)) as f32;
        let ms1 = scratch("ms1.parquet");
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| vec![at(mz[i], 2.0), at(mz[i], 6.0)])
            .collect();
        let ints: Vec<Vec<f32>> = vec![vec![10.0, 1000.0]; n];
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| vec![im[i] as f32, im[i] as f32 + 0.2])
            .collect();
        let ms1_cols = |with_im: bool| {
            let mut c = vec![
                Col::U32("scan_index".into(), (0..n as u32).collect()),
                Col::F64("rt_seconds".into(), rt.clone()),
                Col::LargeListF32("mz".into(), mzs.clone()),
                Col::LargeListF32("intensity".into(), ints.clone()),
            ];
            if with_im {
                c.push(Col::LargeListF32("im".into(), ims.clone()));
            }
            c
        };
        let seed = |path: &str, with_im: bool| {
            let mut c = vec![
                Col::Str("label".into(), vec!["target".to_string(); n]),
                Col::F64("spectrum_q".into(), vec![0.001; n]),
                Col::F64("precursor_mz".into(), mz.clone()),
                Col::F64("observed_rt".into(), rt.clone()),
            ];
            if with_im {
                c.push(Col::OptF64(
                    "observed_im".into(),
                    im.iter().map(|&v| Some(v)).collect(),
                ));
            }
            write_table(path, c).unwrap();
        };
        let (seed3, seed4) = (scratch("seed3.parquet"), scratch("seed4.parquet"));
        seed(&seed3, false);
        seed(&seed4, true);
        write_table(&ms1, ms1_cols(false)).unwrap();
        let ms1 = load_ms1(&ms1).unwrap();
        let (off3, n3) = estimate(&seed3, &ms1, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(n3, n);
        assert!(
            (off3 - 6.0).abs() < 0.1,
            "3D takes the most intense: {off3}"
        );
        // A seed with 1/K0 against MS1 without it keeps the most-intense rule too.
        let (off, _) = estimate(&seed4, &ms1, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(off.to_bits(), off3.to_bits());
        let ms1_4d = scratch("ms1_4d.parquet");
        write_table(&ms1_4d, ms1_cols(true)).unwrap();
        let ms1_4d = load_ms1(&ms1_4d).unwrap();
        let (off4, n4) = estimate(&seed4, &ms1_4d, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(n4, n);
        assert!(
            (off4 - 2.0).abs() < 0.1,
            "4D takes the 1/K0-nearest: {off4}"
        );
        // A 3D seed on 4D MS1: no 1/K0 to be near, the most-intense rule.
        let (off, _) = estimate(&seed3, &ms1_4d, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(off.to_bits(), off3.to_bits());
    }

    /// An anchor is a candidate, not a PSM: one peptide seen in forty spectra is one anchor
    /// and no calibration, and among forty candidates each counts once, by its best row.
    /// Values that are not numbers neither enter the median nor keep finite ones out.
    #[test]
    fn anchors_are_one_per_candidate_and_survive_values_that_are_not_numbers() {
        let n = 40usize;
        let mz: Vec<f64> = (0..n).map(|i| 500.0 + i as f64 * 7.0).collect();
        let rt: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 10.0).collect();
        let at = |m: f64, ppm: f64| (m * (1.0 + ppm * 1e-6)) as f32;
        // Per scan: a peak without an intensity at -3 ppm (first in the window), an empty
        // one at 0 ppm and the precursor at +2 ppm.
        let ms1 = scratch("ms1_nan.parquet");
        write_table(
            &ms1,
            vec![
                Col::U32("scan_index".into(), (0..n as u32).collect()),
                Col::F64("rt_seconds".into(), rt.clone()),
                Col::LargeListF32(
                    "mz".into(),
                    (0..n)
                        .map(|i| vec![at(mz[i], -3.0), at(mz[i], 0.0), at(mz[i], 2.0)])
                        .collect(),
                ),
                Col::LargeListF32("intensity".into(), vec![vec![f32::NAN, 0.0, 10.0]; n]),
            ],
        )
        .unwrap();
        let ms1 = load_ms1(&ms1).unwrap();
        let seed = |name: &str, cid: Vec<u32>, mz: Vec<f64>, rt: Vec<f64>, score: Vec<f64>| {
            let path = scratch(name);
            let rows = cid.len();
            write_table(
                &path,
                vec![
                    Col::U32("candidate_id".into(), cid),
                    Col::Str("label".into(), vec!["target".to_string(); rows]),
                    Col::F64("spectrum_q".into(), vec![0.001; rows]),
                    Col::F64("precursor_mz".into(), mz),
                    Col::F64("observed_rt".into(), rt),
                    Col::F64("score".into(), score),
                ],
            )
            .unwrap();
            path
        };
        // Forty candidates: every anchor takes the +2 ppm peak.
        let each = seed(
            "seed_each.parquet",
            (0..n as u32).collect(),
            mz.clone(),
            rt.clone(),
            vec![1.0; n],
        );
        let (off, used) = estimate(&each, &ms1, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(used, n);
        assert!((off - 2.0).abs() < 0.1, "{off}");
        // The same forty rows as one candidate: one anchor, too few to calibrate.
        let one = seed(
            "seed_one.parquet",
            vec![7; n],
            mz.clone(),
            rt.clone(),
            vec![1.0; n],
        );
        assert_eq!(estimate(&one, &ms1, 0.01, 15.0).unwrap(), None);
        // Each candidate twice: the best-scoring row is its anchor (the other row points at
        // a retention time without its peak), and a precursor m/z of 0 is no anchor.
        let mut cid: Vec<u32> = (0..n as u32).chain(0..n as u32).collect();
        let (mut mz2, mut rt2) = (mz.repeat(2), rt.repeat(2));
        let mut score: Vec<f64> = vec![2.0; n];
        score.extend(vec![1.0; n]);
        rt2[n..].iter_mut().for_each(|r| *r += 5000.0);
        cid.push(999);
        mz2.push(0.0);
        rt2.push(100.0);
        score.push(9.0);
        let twice = seed("seed_twice.parquet", cid, mz2, rt2, score);
        let e = anchor_errors(&twice, &ms1, 0.01, 15.0).unwrap().unwrap();
        assert_eq!(e.len(), n);
        assert!(e
            .iter()
            .all(|a| a.ppm.is_finite() && (a.ppm - 2.0).abs() < 0.1));
        assert_eq!(e.iter().map(|a| a.rt).collect::<Vec<_>>(), rt);
    }

    fn anchor_bits(v: Option<Vec<AnchorError>>) -> Option<Vec<(u64, u64, u64)>> {
        v.map(|xs| {
            xs.into_iter()
                .map(|a| (a.mz.to_bits(), a.rt.to_bits(), a.ppm.to_bits()))
                .collect()
        })
    }

    #[test]
    fn ms1_run_calibration_and_extract_cfg_with_run_match_scan_path_bit_for_bit() {
        let n = 40usize;
        let mz: Vec<f64> = (0..n).map(|i| 500.0 + i as f64 * 7.0).collect();
        let rt: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 10.0).collect();
        let im: Vec<f64> = (0..n).map(|i| 0.8 + i as f64 * 0.005).collect();
        let at = |m: f64, ppm: f64| (m * (1.0 + ppm * 1e-6)) as f32;
        let mzs: Vec<Vec<f32>> = (0..n)
            .map(|i| vec![at(mz[i], 2.0), at(mz[i], 6.0)])
            .collect();
        let ints: Vec<Vec<f32>> = vec![vec![10.0, 1000.0]; n];
        let ims: Vec<Vec<f32>> = (0..n)
            .map(|i| vec![im[i] as f32, im[i] as f32 + 0.2])
            .collect();
        let write_ms1 = |name: &str, with_im: bool, empty: bool| {
            let path = scratch(name);
            let k = if empty { 0 } else { n };
            let mut cols = vec![
                Col::U32("scan_index".into(), (0..k as u32).collect()),
                Col::F64("rt_seconds".into(), rt[..k].to_vec()),
                Col::LargeListF32("mz".into(), mzs[..k].to_vec()),
                Col::LargeListF32("intensity".into(), ints[..k].to_vec()),
            ];
            if with_im {
                cols.push(Col::LargeListF32("im".into(), ims[..k].to_vec()));
            }
            write_table(&path, cols).unwrap();
            path
        };
        let ms1_3d_path = write_ms1("run_ms1_3d.parquet", false, false);
        let ms1_4d_path = write_ms1("run_ms1_4d.parquet", true, false);
        let ms1_empty_path = write_ms1("run_ms1_empty.parquet", true, true);
        let ms1_3d = load_ms1(&ms1_3d_path).unwrap();
        let ms1_4d = load_ms1(&ms1_4d_path).unwrap();
        let run_3d = load_ms1_run(&ms1_3d_path).unwrap();
        let run_4d = load_ms1_run(&ms1_4d_path).unwrap();

        let seed3 = scratch("run_seed3.parquet");
        write_table(
            &seed3,
            vec![
                Col::Str("label".into(), vec!["target".to_string(); n]),
                Col::F64("spectrum_q".into(), vec![0.001; n]),
                Col::F64("precursor_mz".into(), mz.clone()),
                Col::F64("observed_rt".into(), rt.clone()),
            ],
        )
        .unwrap();
        // 4D seed mixing finite observed_im, NULL, NaN, and +inf plus duplicate candidate_ids
        // covering NaN->finite, finite->NaN, and tie score cases.
        let mut cid: Vec<u32> = (0..n as u32).collect();
        let mut smz = mz.clone();
        let mut srt = rt.clone();
        let mut sim: Vec<Option<f64>> = (0..n)
            .map(|i| match i % 7 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(f64::INFINITY),
                _ => Some(im[i]),
            })
            .collect();
        let mut sscore: Vec<f64> = (0..n)
            .map(|i| if i.is_multiple_of(5) { f64::NAN } else { 2.0 })
            .collect();
        // Duplicate rows: finite replaces NaN for i % 5 == 0; NaN never replaces finite; ties keep first.
        for i in 0..n {
            cid.push(i as u32);
            smz.push(mz[i]);
            srt.push(if i.is_multiple_of(5) {
                rt[i]
            } else {
                rt[i] + 5000.0
            });
            sim.push(Some(im[i]));
            sscore.push(if i.is_multiple_of(5) {
                3.0
            } else if i % 5 == 1 {
                f64::NAN
            } else {
                2.0
            });
        }
        let rows = cid.len();
        let seed4 = scratch("run_seed4.parquet");
        write_table(
            &seed4,
            vec![
                Col::U32("candidate_id".into(), cid),
                Col::Str("label".into(), vec!["target".to_string(); rows]),
                Col::F64("spectrum_q".into(), vec![0.001; rows]),
                Col::F64("precursor_mz".into(), smz),
                Col::F64("observed_rt".into(), srt),
                Col::OptF64("observed_im".into(), sim),
                Col::F64("score".into(), sscore),
            ],
        )
        .unwrap();

        let cfg_off = ExtractConfig {
            ms1_calibrate: Ms1Calibrate::Off,
            ms1_ppm_offset: 1.25,
            ..ExtractConfig::default()
        };
        let cfg_on = ExtractConfig {
            ms1_calibrate: Ms1Calibrate::Offset,
            ms1_ppm_offset: 1.25,
            ..ExtractConfig::default()
        };

        for (ms1_path, ms1_scans, ms1_run) in [
            (&ms1_3d_path, &ms1_3d, &run_3d),
            (&ms1_4d_path, &ms1_4d, &run_4d),
        ] {
            for seed_path in [&seed3, &seed4] {
                let want_e = anchor_errors(seed_path, ms1_scans, 0.01, 15.0).unwrap();
                let got_e = anchor_errors_run(seed_path, ms1_run, 0.01, 15.0).unwrap();
                assert_eq!(anchor_bits(got_e), anchor_bits(want_e));

                let want_est = estimate(seed_path, ms1_scans, 0.01, 15.0).unwrap();
                let got_est = estimate_run(seed_path, ms1_run, 0.01, 15.0).unwrap();
                assert_eq!(
                    got_est.map(|(v, c)| (v.to_bits(), c)),
                    want_est.map(|(v, c)| (v.to_bits(), c))
                );

                let c_scans = extract_cfg_scans(&cfg_on, seed_path, ms1_scans, 0.01).unwrap();
                let c_run = extract_cfg_run(&cfg_on, seed_path, ms1_run, 0.01).unwrap();
                let c_path = extract_cfg(&cfg_on, seed_path, ms1_path, 0.01).unwrap();
                assert_eq!(
                    c_run.ms1_ppm_offset.to_bits(),
                    c_scans.ms1_ppm_offset.to_bits()
                );
                assert_eq!(
                    c_path.ms1_ppm_offset.to_bits(),
                    c_scans.ms1_ppm_offset.to_bits()
                );

                let (c_with, returned) =
                    extract_cfg_with_run(&cfg_on, seed_path, ms1_path, 0.01).unwrap();
                assert_eq!(
                    c_with.ms1_ppm_offset.to_bits(),
                    c_scans.ms1_ppm_offset.to_bits()
                );
                let returned = returned.expect("non-empty MS1 returns Ms1Run");
                assert_eq!(returned.len(), ms1_run.len());
                assert_eq!(returned.total_peaks(), ms1_run.total_peaks());
            }
        }

        // Off mode must not open ms1_path at all.
        let missing = scratch("does_not_exist_ms1.parquet");
        let (off_cfg, off_run) = extract_cfg_with_run(&cfg_off, &seed3, &missing, 0.01).unwrap();
        assert_eq!(
            off_cfg.ms1_ppm_offset.to_bits(),
            cfg_off.ms1_ppm_offset.to_bits()
        );
        assert!(off_run.is_none());
        assert_eq!(
            extract_cfg_run(&cfg_off, &seed3, &run_3d, 0.01)
                .unwrap()
                .ms1_ppm_offset
                .to_bits(),
            cfg_off.ms1_ppm_offset.to_bits()
        );

        // Empty MS1 returns unchanged config and None.
        let (empty_cfg, empty_run) =
            extract_cfg_with_run(&cfg_on, &seed3, &ms1_empty_path, 0.01).unwrap();
        assert_eq!(
            empty_cfg.ms1_ppm_offset.to_bits(),
            cfg_on.ms1_ppm_offset.to_bits()
        );
        assert!(empty_run.is_none());
    }

    #[test]
    fn nan_score_is_replaced_by_finite_score_and_never_replaces_one() {
        let n = 35usize;
        let mz: Vec<f64> = (0..n).map(|i| 500.0 + i as f64 * 7.0).collect();
        let rt: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 10.0).collect();
        let at = |m: f64, ppm: f64| (m * (1.0 + ppm * 1e-6)) as f32;
        let ms1_path = scratch("nan_cases_ms1.parquet");
        write_table(
            &ms1_path,
            vec![
                Col::U32("scan_index".into(), (0..n as u32).collect()),
                Col::F64("rt_seconds".into(), rt.clone()),
                Col::LargeListF32("mz".into(), (0..n).map(|i| vec![at(mz[i], 2.0)]).collect()),
                Col::LargeListF32("intensity".into(), vec![vec![100.0]; n]),
            ],
        )
        .unwrap();
        let ms1 = load_ms1_run(&ms1_path).unwrap();

        // Five candidates cover every score-replacement transition; candidates 5..n fill MIN_ANCHORS.
        // Expected winning row RT offset relative to rt[c]:
        //   0: NaN -> NaN         => keeps first (0.0)
        //   1: NaN -> finite      => replaces with second (if matched -> 2.0, else 0.0)
        //   2: finite -> NaN      => keeps first (0.0)
        //   3: equal finite tie   => keeps first (0.0)
        //   4: lower -> higher    => replaces with second
        // Give each candidate two MS1 peaks by encoding the row choice as +0 s (scan i) vs
        // +1 s (still nearest scan i, exact rt recorded in AnchorError::rt).
        let mut cid = Vec::new();
        let mut smz = Vec::new();
        let mut srt = Vec::new();
        let mut sscore = Vec::new();
        let mut expected_rt = Vec::with_capacity(n);
        for i in 0..n {
            match i {
                0 => {
                    cid.extend([0u32, 0u32]);
                    smz.extend([mz[i], mz[i]]);
                    srt.extend([rt[i], rt[i] + 1.0]);
                    sscore.extend([f64::NAN, f64::NAN]);
                    expected_rt.push(rt[i]);
                }
                1 => {
                    cid.extend([1u32, 1u32]);
                    smz.extend([mz[i], mz[i]]);
                    srt.extend([rt[i], rt[i] + 1.0]);
                    sscore.extend([f64::NAN, 1.0]);
                    expected_rt.push(rt[i] + 1.0);
                }
                2 => {
                    cid.extend([2u32, 2u32]);
                    smz.extend([mz[i], mz[i]]);
                    srt.extend([rt[i], rt[i] + 1.0]);
                    sscore.extend([1.0, f64::NAN]);
                    expected_rt.push(rt[i]);
                }
                3 => {
                    cid.extend([3u32, 3u32]);
                    smz.extend([mz[i], mz[i]]);
                    srt.extend([rt[i], rt[i] + 1.0]);
                    sscore.extend([5.0, 5.0]);
                    expected_rt.push(rt[i]);
                }
                4 => {
                    cid.extend([4u32, 4u32]);
                    smz.extend([mz[i], mz[i]]);
                    srt.extend([rt[i], rt[i] + 1.0]);
                    sscore.extend([5.0, 6.0]);
                    expected_rt.push(rt[i] + 1.0);
                }
                _ => {
                    cid.push(i as u32);
                    smz.push(mz[i]);
                    srt.push(rt[i]);
                    sscore.push(1.0);
                    expected_rt.push(rt[i]);
                }
            }
        }
        let rows = cid.len();
        let seed_path = scratch("nan_cases_seed.parquet");
        write_table(
            &seed_path,
            vec![
                Col::U32("candidate_id".into(), cid.clone()),
                Col::Str("label".into(), vec!["target".to_string(); rows]),
                Col::F64("spectrum_q".into(), vec![0.001; rows]),
                Col::F64("precursor_mz".into(), smz),
                Col::F64("observed_rt".into(), srt.clone()),
                Col::F64("score".into(), sscore.clone()),
            ],
        )
        .unwrap();

        // Cross-check against the exact prior BTreeMap selection rule.
        let mut ref_best: std::collections::BTreeMap<u32, usize> = Default::default();
        for i in 0..rows {
            match ref_best.get(&cid[i]) {
                Some(&j) if sscore[i].is_nan() || sscore[i] <= sscore[j] => {}
                _ => {
                    ref_best.insert(cid[i], i);
                }
            }
        }
        let mut ref_rows: Vec<usize> = ref_best.into_values().collect();
        ref_rows.sort_unstable();
        let ref_rts: Vec<u64> = ref_rows.into_iter().map(|i| srt[i].to_bits()).collect();

        let got = anchor_errors_run(&seed_path, &ms1, 0.01, 15.0)
            .unwrap()
            .unwrap();
        let got_rts: Vec<u64> = got.iter().map(|a| a.rt.to_bits()).collect();
        let want_rts: Vec<u64> = expected_rt.iter().map(|r| r.to_bits()).collect();
        assert_eq!(got_rts, want_rts);
        assert_eq!(got_rts, ref_rts);
    }
}
