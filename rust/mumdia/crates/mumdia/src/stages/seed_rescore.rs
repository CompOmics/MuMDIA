//! `search_seed.rescore`: a second look at the seed's own PSMs.
//!
//! The seed's hyperscore counts matching peaks and sums their intensity; it reads neither the
//! predicted intensities nor the 1/K0. Over a very large search space (a non-specific digest)
//! the best wrong candidate then scores as well as the right one and no target passes
//! `fdr_seed`. This compares every seed PSM's fragments with their predicted intensities, in
//! its own scan and summed with the previous and next scan of its isolation window, and its
//! 1/K0 with the predicted one, and re-estimates q from an out-of-fold linear classifier over
//! those features ([`crate::rescoring::prefilter_scores_with`]). See docs/07_search_seed.md.

use anyhow::{anyhow, ensure, Result};
use arrow::array::{Array, Float32Array, Float64Array, UInt32Array};
use mumdia_io::table::{TableFile, WRITE_TABLE_CHUNK_ROWS};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::calibrate::percentile;
use crate::fdr::{count_targets_at_q, target_decoy_q_by};
use crate::rescoring::{
    fold_assignment, prefilter_scores_with, FeatureMatrix, LbfgsConfig, PrefilterInput,
};
use crate::spectra::{ppm_f32_bounds, Ms2Catalog, Ms2Run};
use crate::stages::quant_pattern::FastMap;

/// A matching peak lies within this of the library's 1/K0. Wide, because no 1/K0 calibration
/// exists before the seed.
const IM_TOL: f64 = 0.06;
const FOLDS: usize = 3;
const TRAIN_FDR: f64 = 0.05;
const ITERATIONS: usize = 6;
const MAX_TRAIN_ROWS: usize = 500_000;
const N_SHAPE: usize = 8;
/// Position of the three-scan intensity cosine in [`Row::shape`].
const COS3: usize = 5;

/// Where the seed's spectra are.
#[derive(Clone, Copy)]
pub(crate) enum Scans<'a> {
    Run(&'a Ms2Run),
    Catalog(&'a Ms2Catalog),
}

/// The seed's rows: one best PSM per candidate, ascending in `cid`.
pub(crate) struct SeedRows<'a> {
    pub cid: &'a [u32],
    pub scan_index: &'a [u32],
    pub matched: &'a [u32],
    pub charge: &'a [i32],
    pub base_peptide_id: &'a [u32],
    pub score: &'a [f64],
    pub is_decoy: &'a [bool],
    pub q: &'a [f64],
}

pub(crate) struct Rescored {
    /// `None` when the plain ranking is kept.
    pub q: Option<Vec<f64>>,
    pub report: Value,
}

struct Row {
    shape: [f32; N_SHAPE],
    /// Intensity-weighted 1/K0 deviation from the library and its spread.
    im: Option<(f64, f64)>,
}

/// Predicted fragments of the seed's candidates: row `i` owns `mz[off[i]..off[i + 1]]`.
struct Fragments {
    off: Vec<usize>,
    mz: Vec<f32>,
    int: Vec<f32>,
}

/// New q-values of the seed's rows, or the reason the plain ranking is kept. `peak_budget` is
/// the most peaks of a [`Scans::Catalog`] decoded at once.
pub(crate) fn rescore(
    precursors: &str,
    fragments: &str,
    scans: Scans<'_>,
    rows: &SeedRows<'_>,
    tol_ppm: f64,
    fdr_seed: f64,
    peak_budget: u64,
) -> Result<Rescored> {
    let n = rows.cid.len();
    let before = count_targets_at_q(rows.q, rows.is_decoy, fdr_seed);
    let keep = |why: &str| Rescored {
        q: None,
        report: json!({ "targets_before": before, "skipped": why }),
    };
    if n == 0 {
        return Ok(keep("the seed has no PSMs"));
    }
    let has_im = match scans {
        Scans::Run(r) => r.has_im(),
        Scans::Catalog(c) => c.has_im(),
    };
    let frags = load_fragments(fragments, rows.cid)?;
    let pred_im = load_predicted_im(precursors, rows.cid, has_im)?;
    let found = match_rows(
        scans,
        rows.scan_index,
        &frags,
        pred_im.as_deref(),
        tol_ppm,
        peak_budget,
    )?;

    let im_offset = pred_im.is_some().then(|| im_offsets(&found, rows.charge));
    let cos3: Vec<f64> = found.iter().map(|r| r.shape[COS3] as f64).collect();
    let mut x =
        FeatureMatrix::with_capacity(n, 2 + N_SHAPE + if im_offset.is_some() { 2 } else { 0 });
    for (i, r) in found.iter().enumerate() {
        x.push(rows.score[i]);
        x.push(rows.matched[i] as f64);
        x.push_row(&r.shape);
        if let Some(offsets) = &im_offset {
            let off = offsets.get(&rows.charge[i]).copied().unwrap_or(0.0);
            let (dev, spread) = r.im.unwrap_or((off + IM_TOL, IM_TOL));
            x.push((dev - off).abs());
            x.push(spread);
        }
    }
    drop(found);
    let input = PrefilterInput {
        features: &x,
        is_decoy: rows.is_decoy,
        fold_key: rows.base_peptide_id,
        init_score: &cos3,
        fallback_init: Some(rows.score),
        folds: FOLDS,
        max_train_rows: MAX_TRAIN_ROWS,
        num_iter: ITERATIONS,
        train_fdr: TRAIN_FDR,
    };
    let Some(mut score) = prefilter_scores_with(input, &LbfgsConfig::SEED_RESCORE) else {
        return Ok(keep("too few confident targets to fit a fold on"));
    };
    drop(x);
    align_folds(
        &mut score,
        rows.is_decoy,
        &fold_assignment(rows.base_peptide_id, FOLDS),
    );
    let q = target_decoy_q_by(n, |i| (score[i], rows.is_decoy[i]));
    let after = count_targets_at_q(&q, rows.is_decoy, fdr_seed);
    let kept = after > before;
    Ok(Rescored {
        q: kept.then_some(q),
        report: json!({
            "targets_before": before,
            "targets_after": after,
            "adopted": kept,
            "ion_mobility": im_offset.is_some(),
        }),
    })
}

/// Put the folds' scores on one scale: each fold's decoys at mean 0 and standard deviation 1.
fn align_folds(score: &mut [f64], is_decoy: &[bool], fold: &[u32]) {
    let mut acc = [(0usize, 0.0f64, 0.0f64); FOLDS];
    for ((&s, _), &f) in score
        .iter()
        .zip(is_decoy)
        .zip(fold)
        .filter(|((_, &d), _)| d)
    {
        let a = &mut acc[f as usize];
        *a = (a.0 + 1, a.1 + s, a.2 + s * s);
    }
    for (s, &f) in score.iter_mut().zip(fold) {
        let (n, sum, sq) = acc[f as usize];
        if n > 1 {
            let mean = sum / n as f64;
            let sd = (sq / n as f64 - mean * mean).max(0.0).sqrt();
            *s = (*s - mean) / if sd > 0.0 { sd } else { 1.0 };
        }
    }
}

/// The run's 1/K0 offset per charge: the median deviation of the 2% of rows whose fragment
/// intensities agree best with the prediction, labels unseen.
fn im_offsets(found: &[Row], charge: &[i32]) -> FastMap<i32, f64> {
    let mut by_charge: FastMap<i32, Vec<(f64, f64)>> = FastMap::default();
    for (r, &z) in found.iter().zip(charge) {
        if let Some((dev, _)) = r.im {
            by_charge
                .entry(z)
                .or_default()
                .push((r.shape[COS3] as f64, dev));
        }
    }
    by_charge
        .into_iter()
        .map(|(z, v)| {
            let cos: Vec<f64> = v.iter().map(|p| p.0).collect();
            let cut = percentile(&cos, 0.98);
            let best: Vec<f64> = v.iter().filter(|p| p.0 >= cut).map(|p| p.1).collect();
            (z, percentile(&best, 0.5))
        })
        .collect()
}

/// Every seed row against its scan and the neighbouring scans of its isolation window.
fn match_rows(
    scans: Scans<'_>,
    scan_index: &[u32],
    frags: &Fragments,
    pred_im: Option<&[f64]>,
    tol_ppm: f64,
    peak_budget: u64,
) -> Result<Vec<Row>> {
    let (ids, windows) = match scans {
        Scans::Run(r) => (r.scan_indices(), r.window_ids()),
        Scans::Catalog(c) => (c.scan_indices(), c.window_ids()),
    };
    let si_of: FastMap<u32, usize> = ids.iter().enumerate().map(|(si, &x)| (x, si)).collect();
    // Scans are ascending in retention time, so a window's previous scan is the last one seen.
    let mut near: Vec<[Option<usize>; 3]> =
        (0..ids.len()).map(|si| [Some(si), None, None]).collect();
    let mut last: FastMap<u32, usize> = FastMap::default();
    for (si, &w) in windows.iter().enumerate() {
        if let Some(prev) = last.insert(w, si) {
            near[si][1] = Some(prev);
            near[prev][2] = Some(si);
        }
    }
    let mut order: Vec<(usize, usize)> = scan_index
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let si = si_of.get(x).copied();
            si.map(|si| (si, i))
                .ok_or_else(|| anyhow!("search-seed: scan {x} of a seed PSM is not in the spectra"))
        })
        .collect::<Result<_>>()?;
    order.sort_unstable();

    let shape = |run: &Ms2Run, at: &(dyn Fn(usize) -> usize + Sync), si: usize, i: usize| {
        let r = frags.off[i]..frags.off[i + 1];
        let trio = near[si].map(|s| s.map(at));
        match_row(
            run,
            trio,
            &frags.mz[r.clone()],
            &frags.int[r],
            pred_im.map(|v| v[i]),
            tol_ppm,
        )
    };
    let mut done: Vec<(usize, Row)> = Vec::with_capacity(order.len());
    match scans {
        Scans::Run(run) => done.par_extend(
            order
                .par_iter()
                .map(|&(si, i)| (i, shape(run, &|s| s, si, i))),
        ),
        Scans::Catalog(cat) => {
            let mut a = 0usize;
            while a < order.len() {
                let (mut b, mut peaks) = (a, 0u64);
                while b < order.len() {
                    if b == a || order[b].0 != order[b - 1].0 {
                        peaks += cat.est_scan_peaks(order[b].0);
                        if b > a && peaks > peak_budget {
                            break;
                        }
                    }
                    b += 1;
                }
                let mut sis: Vec<usize> = order[a..b]
                    .iter()
                    .flat_map(|&(si, _)| near[si])
                    .flatten()
                    .collect();
                sis.sort_unstable();
                sis.dedup();
                let run = cat.load_scans(&sis)?;
                ensure!(
                    run.len() == sis.len(),
                    "search-seed: {} of {} scans were read",
                    run.len(),
                    sis.len()
                );
                let at = |s: usize| sis.partition_point(|&x| x < s);
                done.par_extend(
                    order[a..b]
                        .par_iter()
                        .map(|&(si, i)| (i, shape(&run, &at, si, i))),
                );
                a = b;
            }
        }
    }
    done.par_sort_unstable_by_key(|r| r.0);
    Ok(done.into_iter().map(|r| r.1).collect())
}

/// Square-root cosine between observed and predicted intensities.
fn sqrt_cosine(obs: &[f64], pred: &[f32]) -> f64 {
    let (mut dot, mut oo, mut pp) = (0.0, 0.0, 0.0);
    for (&o, &p) in obs.iter().zip(pred) {
        let p = p.max(0.0) as f64;
        dot += (o * p).sqrt();
        oo += o;
        pp += p;
    }
    if oo > 0.0 && pp > 0.0 {
        dot / (oo * pp).sqrt()
    } else {
        0.0
    }
}

/// `trio` is the PSM's scan and the previous and next scan of its window.
fn match_row(
    run: &Ms2Run,
    trio: [Option<usize>; 3],
    mz: &[f32],
    pred: &[f32],
    pred_im: Option<f64>,
    tol_ppm: f64,
) -> Row {
    let mut own = vec![0.0f64; mz.len()];
    let mut sum = vec![0.0f64; mz.len()];
    let mut hits = 0u32;
    let mut ims: Vec<(f64, f64)> = Vec::new();
    for (k, si) in trio.into_iter().enumerate() {
        let Some(si) = si else { continue };
        let (peaks, inten, im) = (run.mz(si), run.intensity(si), run.im(si));
        let im = im.zip(pred_im);
        for (f, &m) in mz.iter().enumerate() {
            let (lo, hi) = ppm_f32_bounds(m as f64, tol_ppm);
            let mut best: Option<usize> = None;
            let first = peaks.partition_point(|&p| p < lo);
            for j in first..peaks.len() {
                if peaks[j] > hi {
                    break;
                }
                if im.is_none_or(|(v, p)| (v.get(j) as f64 - p).abs() <= IM_TOL)
                    && best.is_none_or(|b| inten[j] > inten[b])
                {
                    best = Some(j);
                }
            }
            let Some(j) = best.filter(|&j| inten[j] > 0.0) else {
                continue;
            };
            let v = inten[j] as f64;
            hits += 1;
            sum[f] += v;
            if k == 0 {
                own[f] = v;
            }
            if let Some((obs, p)) = im {
                ims.push((obs.get(j) as f64 - p, (v * pred[f].max(0.0) as f64).sqrt()));
            }
        }
    }
    let seen = |v: &[f64]| v.iter().filter(|x| **x > 0.0).count() as f32;
    let total: f64 = pred.iter().map(|&p| p.max(0.0) as f64).sum();
    let covered: f64 = pred
        .iter()
        .zip(&sum)
        .filter(|(_, s)| **s > 0.0)
        .map(|(&p, _)| p.max(0.0) as f64)
        .sum();
    let weight: f64 = ims.iter().map(|p| p.1).sum();
    let im = (weight > 0.0).then(|| {
        let mean = ims.iter().map(|p| p.0 * p.1).sum::<f64>() / weight;
        let var = ims.iter().map(|p| p.1 * (p.0 - mean).powi(2)).sum::<f64>() / weight;
        (mean, var.sqrt())
    });
    Row {
        shape: [
            seen(&own),
            sqrt_cosine(&own, pred) as f32,
            own.iter().sum::<f64>().ln_1p() as f32,
            sum.iter().sum::<f64>().ln_1p() as f32,
            seen(&sum),
            sqrt_cosine(&sum, pred) as f32,
            if total > 0.0 {
                (covered / total) as f32
            } else {
                0.0
            },
            hits as f32,
        ],
        im,
    }
}

/// `f(i, columns, k)` for every row `k` of `path` whose `candidate_id` is `cid[i]` (`cid`
/// sorted), in file order; row groups without one are not decoded.
fn collect_wanted<T: Send>(
    path: &str,
    cols: &[&str],
    cid: &[u32],
    f: impl Fn(u32, &[arrow::array::ArrayRef], usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let table = TableFile::open(path)?;
    let stats = table.row_group_stats("candidate_id")?;
    let groups: Vec<_> = table
        .row_group_parts()?
        .into_iter()
        .zip(stats.into_iter().filter(|s| s.rows > 0))
        .filter(|(_, s)| match (s.min, s.max) {
            (Some(lo), Some(hi)) => {
                let a = cid.partition_point(|&c| (c as f64) < lo);
                a < cid.len() && cid[a] as f64 <= hi
            }
            _ => true,
        })
        .map(|(part, _)| part)
        .collect();
    let parts: Vec<Result<Vec<T>>> = groups
        .into_par_iter()
        .map(|part| {
            let mut out = Vec::new();
            for batch in part.batches(Some(cols), WRITE_TABLE_CHUNK_ROWS)? {
                let batch = batch?;
                let ids = column::<UInt32Array>(batch.column(0), cols[0])?;
                let mut at = 0usize;
                for (k, &c) in ids.values().iter().enumerate() {
                    // `at` is the first wanted id not below `c`; it moves only when `c` passes it.
                    if cid.get(at).is_some_and(|&w| w < c) || (at > 0 && cid[at - 1] >= c) {
                        at = cid.partition_point(|&w| w < c);
                    }
                    if at < cid.len() && cid[at] == c {
                        out.push(f(at as u32, batch.columns(), k)?);
                    }
                }
            }
            Ok(out)
        })
        .collect();
    let mut all = Vec::new();
    for p in crate::colread::first_err(parts)? {
        all.extend(p);
    }
    Ok(all)
}

fn column<'a, A: Array + 'static>(col: &'a arrow::array::ArrayRef, name: &str) -> Result<&'a A> {
    col.as_any()
        .downcast_ref::<A>()
        .ok_or_else(|| anyhow!("library column '{name}' has an unexpected type"))
}

fn load_fragments(path: &str, cid: &[u32]) -> Result<Fragments> {
    let cols = ["candidate_id", "mz", "predicted_intensity"];
    let mut all = collect_wanted(path, &cols, cid, |row, c, k| {
        Ok((
            row,
            column::<Float64Array>(&c[1], cols[1])?.value(k) as f32,
            column::<Float32Array>(&c[2], cols[2])?.value(k),
        ))
    })?;
    // Stable: a candidate's fragments keep their file order.
    all.par_sort_by_key(|f| f.0);
    let mut off = vec![0usize; cid.len() + 1];
    for f in &all {
        off[f.0 as usize + 1] += 1;
    }
    for i in 0..cid.len() {
        off[i + 1] += off[i];
    }
    Ok(Fragments {
        off,
        mz: all.iter().map(|f| f.1).collect(),
        int: all.iter().map(|f| f.2).collect(),
    })
}

/// The library's 1/K0 per seed row; `None` when the spectra carry none, or any row has none.
fn load_predicted_im(path: &str, cid: &[u32], has_im: bool) -> Result<Option<Vec<f64>>> {
    if !has_im || !TableFile::open(path)?.has_column("predicted_im") {
        return Ok(None);
    }
    let cols = ["candidate_id", "predicted_im"];
    let mut out = vec![f64::NAN; cid.len()];
    for (row, v) in collect_wanted(path, &cols, cid, |row, c, k| {
        let a = column::<Float64Array>(&c[1], cols[1])?;
        Ok((row, if a.is_null(k) { f64::NAN } else { a.value(k) }))
    })? {
        out[row as usize] = v;
    }
    Ok(out.iter().all(|v| v.is_finite()).then_some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    /// A peak off the library's 1/K0 is not matched, however intense, and the neighbouring
    /// scan adds to the summed evidence only.
    #[test]
    fn a_row_matches_in_mobility_and_sums_its_neighbour() {
        let scan = |i: u32, peaks: &[(f32, f32, f32)]| Ms2Scan {
            scan_index: i,
            rt_seconds: i as f64,
            window: IsolationWindow {
                target_mz: 500.0,
                lower_mz: 490.0,
                upper_mz: 510.0,
                im_lower: None,
                im_upper: None,
            },
            peaks: peaks
                .iter()
                .map(|&(mz, intensity, _)| Peak { mz, intensity })
                .collect(),
            im: Some(peaks.iter().map(|p| p.2).collect()),
        };
        let run = Ms2Run::from_scans(&[
            scan(0, &[(300.0, 100.0, 0.91), (300.001, 900.0, 1.2)]),
            scan(1, &[(300.0, 100.0, 0.91), (400.0, 200.0, 0.93)]),
        ]);
        let frags = Fragments {
            off: vec![0, 2],
            mz: vec![300.0, 400.0],
            int: vec![0.5, 0.5],
        };
        let rows = match_rows(Scans::Run(&run), &[0], &frags, Some(&[0.9]), 20.0, 1).unwrap();
        let s = rows[0].shape;
        assert_eq!((s[0], s[4], s[7]), (1.0, 2.0, 3.0));
        assert!((s[2] - 101f32.ln()).abs() < 1e-5, "{s:?}");
        assert!((s[COS3] - 1.0).abs() < 1e-6, "{s:?}");
        let (dev, _) = rows[0].im.unwrap();
        assert!((0.01..0.03).contains(&dev), "{dev}");
    }
}
