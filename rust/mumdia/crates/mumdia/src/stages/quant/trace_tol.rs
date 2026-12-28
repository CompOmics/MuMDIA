//! `quant.trace_tol_scale`: the traces quant integrates, read once more in the run's spectra
//! at a multiple of the fragment tolerance extraction matched them with.
//!
//! Extraction matches a fragment within the run's learned tolerance, which is sized on the
//! mass deviations of confident, intense calibrant peaks. The mass error of a peak grows as
//! its intensity falls, so a weak fragment misses that tolerance in some scans and some runs
//! and its trace holds zeros there. Here every such zero is looked up again: the scan the
//! sample came from, the peak nearest the fragment, the wider tolerance. A sample extraction
//! matched is never touched, and nothing is written back: only this quant's store changes.

use super::{ChromStore, QuantParams, NO_AXIS};
use anyhow::{anyhow, bail, Context as _, Result};
use arrow::array::{Array, Float64Array, StringArray, UInt32Array};
use mumdia_core::config::Config;
use mumdia_io::table::TableFile;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// What the wider tolerance did to one quant's store, for its report and its log line.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Widened {
    pub scale: f64,
    /// The tolerance extraction matched with (ppm) and its scalar mass offset (ppm).
    pub tol_ppm: f64,
    pub offset_ppm: f64,
    /// Trace samples that were zero and took a peak, and the rows that hold one.
    pub samples_filled: u64,
    pub rows_filled: u64,
    /// Of those rows, the ones extraction wrote without a trace.
    pub rows_given_a_trace: u64,
    /// Zero samples whose axis point is no single scan of the spectra, left as they were.
    pub samples_unlocated: u64,
}

impl Widened {
    pub(super) fn to_json(&self, spectra_ms2: &str) -> serde_json::Value {
        json!({
            "scale": self.scale,
            "extraction_tol_ppm": self.tol_ppm,
            "tol_ppm": self.scale * self.tol_ppm,
            "frag_ppm_offset": self.offset_ppm,
            "spectra_ms2": spectra_ms2,
            "samples_filled": self.samples_filled,
            "rows_filled": self.rows_filled,
            "rows_given_a_trace": self.rows_given_a_trace,
            "samples_unlocated": self.samples_unlocated,
        })
    }
}

/// The intensity a zero sample takes: that of the peak nearest `target` within `wide` ppm,
/// unless a peak lies within `tol` ppm. Extraction saw that one and left the sample at zero
/// (a peak claim, a gate), and its decision stands.
fn wide_peak(mz: &[f32], intensity: &[f32], target: f64, tol: f64, wide: f64) -> Option<f32> {
    if crate::spectra::nearest_mz(mz, target, tol).is_some() {
        return None;
    }
    crate::spectra::nearest_mz(mz, target, wide).map(|j| intensity[j])
}

/// The one scan of `rts` (ascending) an axis point `t` was sampled from: the only scan
/// within two f32 steps of it. The axis stores a scan's retention time as f32, and under a
/// trace pad a point on a window bound one step outside it (`extract::trace_rt`). `None`
/// when no scan or more than one is that near, which leaves the sample alone.
fn locate(rts: &[f64], t: f32) -> Option<u32> {
    let a = t.abs();
    let tol = 2.0 * (a.next_up() - a) as f64;
    let x = t as f64;
    let lo = rts.partition_point(|&r| r < x - tol);
    let hi = rts.partition_point(|&r| r <= x + tol);
    (hi - lo == 1).then_some(lo as u32)
}

/// `items` grouped by their key below `n`, in order: group `g` is `vals[off[g]..off[g + 1]]`.
fn group_by_key<T: Copy + Default>(
    n: usize,
    items: impl Iterator<Item = (usize, T)> + Clone,
) -> (Vec<usize>, Vec<T>) {
    let mut off = vec![0usize; n + 1];
    for (g, _) in items.clone() {
        off[g + 1] += 1;
    }
    for g in 0..n {
        off[g + 1] += off[g];
    }
    let mut next = off.clone();
    let mut vals = vec![T::default(); off[n]];
    for (g, v) in items {
        vals[next[g]] = v;
        next[g] += 1;
    }
    (off, vals)
}

/// `store` with every zero sample re-read in the run's `spectra_ms2` table at
/// `scale * tol_ppm`. `frag_mz[r]` is row `r`'s library m/z; `offset_ppm` shifts it onto the
/// run's mass axis, as extraction did. A row without a trace takes its candidate's axis when
/// the candidate's traces share one (extract's window grid) and a peak is found on it. The
/// rows, their order and every sample extraction matched are kept. The rows of the candidates
/// in `keep` are left as they are (`quant.trace_tol_min_snr`'s weak candidates).
///
/// The peaks are streamed: each scan's samples are looked up while the scan is decoded, and
/// only the intensities found are held. The whole peak list of a dense run is gigabytes, and
/// several runs are quantified at once.
fn widen_store(
    store: &ChromStore,
    frag_mz: &[f64],
    spectra: &TableFile,
    tol_ppm: f64,
    offset_ppm: f64,
    scale: f64,
    keep: &BTreeSet<u32>,
) -> Result<(ChromStore, Widened)> {
    let rt = spectra.f64("rt_seconds")?;
    let mut by_rt: Vec<u32> = (0..rt.len() as u32).collect();
    by_rt.sort_by(|&a, &b| rt[a as usize].total_cmp(&rt[b as usize]));
    let rts: Vec<f64> = by_rt.iter().map(|&i| rt[i as usize]).collect();
    // The spectra row each axis point was sampled from.
    let scan_of: Vec<Option<u32>> = store
        .axis_vals
        .par_iter()
        .map(|&t| locate(&rts, t).map(|i| by_rt[i as usize]))
        .collect();
    // The axis a candidate's traces share, `None` when they are on more than one.
    let mut shared: BTreeMap<u32, Option<u32>> = BTreeMap::new();
    for r in 0..store.nrows() {
        let a = store.axis_id[r];
        if a != NO_AXIS {
            shared
                .entry(store.cid[r])
                .and_modify(|s| *s = s.filter(|&b| b == a))
                .or_insert(Some(a));
        }
    }
    let axis_of = |r: usize| match store.axis_id[r] {
        NO_AXIS => shared.get(&store.cid[r]).copied().flatten(),
        a => Some(a),
    };
    let (factor, wide) = (1.0 + offset_ppm * 1e-6, scale * tol_ppm);
    let is_zero = |r: usize, k: usize| store.trace(r).get(k).is_none_or(|v| v == 0.0);
    // The rows to look up, by axis.
    let n_axes = store.axis_off.len() - 1;
    let (row_off, rows) = group_by_key(
        n_axes,
        (0..store.nrows())
            .filter(|&r| frag_mz[r].is_finite() && !keep.contains(&store.cid[r]))
            .filter_map(|r| Some((axis_of(r)? as usize, r as u32))),
    );
    let rows_on = |a: usize| &rows[row_off[a]..row_off[a + 1]];
    let points = |a: usize| scan_of[store.axis_off[a]..store.axis_off[a + 1]].iter();
    let samples_unlocated: u64 = (0..n_axes)
        .into_par_iter()
        .map(|a| {
            let zeros = |k: usize| {
                rows_on(a)
                    .iter()
                    .filter(|&&r| is_zero(r as usize, k))
                    .count()
            };
            points(a)
                .enumerate()
                .filter(|(_, s)| s.is_none())
                .map(|(k, _)| zeros(k) as u64)
                .sum::<u64>()
        })
        .sum();
    // The points `(axis, position)` sampled from each spectra row.
    let (point_off, sampled) = group_by_key(
        rt.len(),
        (0..n_axes)
            .filter(|&a| !rows_on(a).is_empty())
            .flat_map(|a| {
                points(a)
                    .enumerate()
                    .filter_map(move |(k, s)| Some(((*s)? as usize, (a as u32, k as u32))))
            }),
    );
    // Every intensity found, as `(row, position, intensity)`. A key occurs once, so the sort
    // gives one order whatever the decode's parts were.
    let mut found: Vec<(u32, u32, f32)> =
        crate::spectra::scan_ms2_peaks(spectra, |s, mz, intensity, out| {
            for &(a, k) in &sampled[point_off[s]..point_off[s + 1]] {
                for &r in rows_on(a as usize) {
                    if !is_zero(r as usize, k as usize) {
                        continue;
                    }
                    let target = frag_mz[r as usize] * factor;
                    if let Some(v) = wide_peak(mz, intensity, target, tol_ppm, wide) {
                        out.push((r, k, v));
                    }
                }
            }
        })?;
    found.par_sort_unstable_by_key(|&(r, k, _)| (r, k));
    let mut w = Widened {
        scale,
        tol_ppm,
        offset_ppm,
        samples_filled: found.len() as u64,
        samples_unlocated,
        ..Default::default()
    };
    let mut out = ChromStore::new();
    let mut dense: Vec<f32> = Vec::new();
    let mut rest = found.as_slice();
    for r in 0..store.nrows() {
        let hits;
        (hits, rest) = rest.split_at(rest.iter().take_while(|h| h.0 as usize == r).count());
        let axis = if hits.is_empty() {
            store.rt(r)
        } else {
            w.rows_filled += 1;
            w.rows_given_a_trace += u64::from(store.axis_id[r] == NO_AXIS);
            store.axis(axis_of(r).expect("a filled row has an axis"))
        };
        let tr = store.trace(r);
        dense.clear();
        dense.resize(axis.len(), 0.0);
        dense[tr.offset..tr.offset + tr.vals.len()].copy_from_slice(tr.vals);
        for &(_, k, v) in hits {
            dense[k as usize] = v;
        }
        out.push_with_mz(
            store.cid[r],
            store.name(r),
            store.pred[r],
            store.mz.get(r).copied(),
            store.frag_mz.get(r).copied(),
            axis,
            &dense,
        )?;
    }
    Ok((out, w))
}

/// The library m/z of every row of `store`, read from the table the store was loaded from:
/// the store holds the table's rows in table order, less the candidates it did not keep and
/// the MS1 pseudo-traces, so one pass over the scalar columns pairs them off.
fn fragment_mz(chromatograms: &str, store: &ChromStore) -> Result<Vec<f64>> {
    let t = TableFile::open(chromatograms)?;
    let mut out: Vec<f64> = Vec::with_capacity(store.nrows());
    t.for_each_batch(
        Some(&["candidate_id", "frag_name", "frag_mz"]),
        1 << 16,
        |b| {
            let col = |n: &str| -> Result<&arrow::array::ArrayRef> {
                Ok(b.column(b.schema().index_of(n)?))
            };
            let cid = col("candidate_id")?
                .as_any()
                .downcast_ref::<UInt32Array>()
                .context("chromatograms.candidate_id is not u32")?;
            let name = col("frag_name")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("chromatograms.frag_name is not utf8")?;
            let mz = col("frag_mz")?
                .as_any()
                .downcast_ref::<Float64Array>()
                .context("chromatograms.frag_mz is not f64")?;
            for k in 0..b.num_rows() {
                let r = out.len();
                let nm = if name.is_null(k) { "" } else { name.value(k) };
                if r < store.nrows()
                    && store.cid[r] == cid.value(k)
                    && !nm.starts_with("ms1_")
                    && store.name(r) == nm
                {
                    out.push(mz.value(k));
                }
            }
            Ok(())
        },
    )
    .with_context(|| {
        format!("quant.trace_tol_scale: reading the fragment m/z of {chromatograms}")
    })?;
    if out.len() != store.nrows() {
        bail!(
            "quant.trace_tol_scale: {chromatograms} gave the fragment m/z of {} of the {} rows \
             quant loaded from it; the table changed while quant ran, or lists a candidate's \
             rows twice",
            out.len(),
            store.nrows()
        );
    }
    Ok(out)
}

/// `quant.trace_tol_min_snr`: the candidates of `store` whose [`PatternFit::snr_med`] is below
/// `min_snr`. A candidate's rows are contiguous in the store.
///
/// [`PatternFit::snr_med`]: crate::stages::quant_pattern::PatternFit::snr_med
pub(super) fn weak_candidates(
    store: &ChromStore,
    fit: &crate::stages::quant_pattern::PatternFit,
    min_snr: f64,
) -> BTreeSet<u32> {
    let mut weak = BTreeSet::new();
    let mut r = 0;
    while r < store.nrows() {
        let c = store.cid[r];
        let mut frags: Vec<(&str, f32)> = Vec::new();
        while r < store.nrows() && store.cid[r] == c {
            frags.push((store.name(r), store.pred[r]));
            r += 1;
        }
        if fit.snr_med(c, &frags).is_some_and(|s| s < min_snr) {
            weak.insert(c);
        }
    }
    weak
}

/// Refuse `quant.trace_tol_scale` above 1 before any stage runs where quant would refuse it
/// after the search: an input with ion mobility, the scanning-quadrupole analysis (resolved
/// on for ZT Scan input), or grouped runs.
pub(crate) fn refuse_inputs<S: AsRef<str>>(cfg: &Config, inputs: &[S]) -> Result<()> {
    if !cfg.quant.widens_trace_tol() {
        return Ok(());
    }
    let scale = cfg.quant.trace_tol_scale;
    if let Some(i) = inputs
        .iter()
        .find(|i| crate::instrument::input_has_im(i.as_ref()))
    {
        bail!(
            "quant.trace_tol_scale = {scale} is not supported on spectra with ion mobility, \
             and {} is a diaPASEF run; set quant.trace_tol_scale = 1",
            i.as_ref()
        );
    }
    if cfg.quant.reads_q1_sweep() {
        bail!(
            "quant.trace_tol_scale = {scale} is not supported with the scanning-quadrupole \
             analysis (quant.q1_fragments, quant.q1_cycle_halfwidth), which is on for ZT Scan \
             input; set quant.trace_tol_scale = 1"
        );
    }
    if cfg.groups.window_groups > 1 {
        bail!(
            "quant.trace_tol_scale = {scale} reads one chromatogram table per run and is not \
             supported with groups.window_groups > 1; set quant.trace_tol_scale = 1"
        );
    }
    Ok(())
}

/// `quant.trace_tol_scale` above 1 on this quant's store (see the module).
///
/// The tolerance and the mass offset are the ones extraction recorded in the chromatogram
/// table's report, so the wider tolerance is a multiple of what the traces were matched
/// with, whichever pass wrote them.
pub(super) fn widen(
    p: &QuantParams,
    store: ChromStore,
    keep: &BTreeSet<u32>,
) -> Result<(ChromStore, Widened)> {
    let scale = p.cfg.trace_tol_scale;
    let key = format!("quant.trace_tol_scale = {scale}");
    if p.cfg.q1_fragments || p.cfg.q1_cycles() > 0 {
        bail!(
            "{key} re-reads one scan per trace sample, and the scanning-quadrupole analysis \
             (quant.q1_fragments, quant.q1_cycle_halfwidth) reads the traces by Q1 cycle; set \
             quant.trace_tol_scale = 1 for a ZT Scan search"
        );
    }
    let table = match p.chromatograms {
        [t] if t.drop.is_empty() => t,
        _ => bail!(
            "{key} reads one whole chromatogram table, and this quant was given a grouped \
             run's band tables; set quant.trace_tol_scale = 1 with groups.window_groups > 1"
        ),
    };
    let spectra = p.q1.map(|q| q.spectra_ms2).ok_or_else(|| {
        anyhow!("{key} needs the run's spectra_ms2 (mumdia quant --spectra-ms2 ...)")
    })?;
    let chrom = table.path.as_str();
    if crate::instrument::spectra_has_im(chrom) {
        bail!(
            "{key} is not supported on spectra with ion mobility (diaPASEF): a trace sample \
             there is one of several spectra of a frame, behind a 1/K0 gate. Set \
             quant.trace_tol_scale = 1; {chrom} was extracted from such spectra"
        );
    }
    let report = format!("{chrom}.report.json");
    let v: serde_json::Value = mumdia_io::json::read_json(&report).with_context(|| {
        format!("{key} reads the fragment tolerance extraction recorded in {report}")
    })?;
    let param = |k: &str| v.get("params")?.get(k)?.as_f64().filter(|x| x.is_finite());
    let (Some(tol_ppm), Some(offset_ppm)) = (
        param("effective_frag_tol_ppm").filter(|t| *t > 0.0),
        param("frag_ppm_offset"),
    ) else {
        bail!(
            "{key}: {report} records no effective_frag_tol_ppm and frag_ppm_offset, so the \
             tolerance the traces were matched with is unknown; re-run extract"
        );
    };
    let t0 = std::time::Instant::now();
    let frag_mz = fragment_mz(chrom, &store)?;
    let ms2 = TableFile::open(spectra).with_context(|| format!("streaming ms2 {spectra}"))?;
    if ms2.nrows > 0 && ms2.has_column("im") {
        bail!("{key} is not supported on spectra with ion mobility, and {spectra} carries 1/K0");
    }
    let (out, w) = widen_store(&store, &frag_mz, &ms2, tol_ppm, offset_ppm, scale, keep)?;
    tracing::info!(
        scale,
        extraction_tol_ppm = tol_ppm,
        tol_ppm = scale * tol_ppm,
        samples_filled = w.samples_filled,
        rows_filled = w.rows_filled,
        rows_given_a_trace = w.rows_given_a_trace,
        samples_unlocated = w.samples_unlocated,
        rows = store.nrows(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "quant: trace samples re-read at the wider fragment tolerance (quant.trace_tol_scale)"
    );
    Ok((out, w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectra::nearest_peak;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use mumdia_io::table::{write_table, Col};

    fn scan(rt: f64, peaks: &[(f32, f32)]) -> Ms2Scan {
        Ms2Scan {
            scan_index: 0,
            rt_seconds: rt,
            window: IsolationWindow {
                target_mz: 500.0,
                lower_mz: 499.0,
                upper_mz: 501.0,
                im_lower: None,
                im_upper: None,
            },
            peaks: peaks
                .iter()
                .map(|&(mz, intensity)| Peak { mz, intensity })
                .collect(),
            im: None,
        }
    }

    /// The step as it was when it loaded every peak of the run first: [`widen_store`]'s reference.
    fn widen_store_loaded(
        store: &ChromStore,
        frag_mz: &[f64],
        scans: &[Ms2Scan],
        tol_ppm: f64,
        offset_ppm: f64,
        scale: f64,
        keep: &BTreeSet<u32>,
    ) -> Result<(ChromStore, Widened)> {
        let rts: Vec<f64> = scans.iter().map(|s| s.rt_seconds).collect();
        let scan_of: Vec<Option<u32>> = store
            .axis_vals
            .par_iter()
            .map(|&t| locate(&rts, t))
            .collect();
        // The axis a candidate's traces share, `None` when they are on more than one.
        let mut shared: BTreeMap<u32, Option<u32>> = BTreeMap::new();
        for r in 0..store.nrows() {
            let a = store.axis_id[r];
            if a != NO_AXIS {
                shared
                    .entry(store.cid[r])
                    .and_modify(|s| *s = s.filter(|&b| b == a))
                    .or_insert(Some(a));
            }
        }
        let axis_of = |r: usize| match store.axis_id[r] {
            NO_AXIS => shared.get(&store.cid[r]).copied().flatten(),
            a => Some(a),
        };
        let (factor, wide) = (1.0 + offset_ppm * 1e-6, scale * tol_ppm);
        // Per row: its new trace (`None`: unchanged), samples filled, samples unlocated.
        let per: Vec<(Option<Vec<f32>>, u64, u64)> = (0..store.nrows())
            .into_par_iter()
            .map(|r| {
                let Some(a) =
                    axis_of(r).filter(|_| frag_mz[r].is_finite() && !keep.contains(&store.cid[r]))
                else {
                    return (None, 0, 0);
                };
                let (lo, hi) = (store.axis_off[a as usize], store.axis_off[a as usize + 1]);
                let tr = store.trace(r);
                let target = frag_mz[r] * factor;
                let (mut out, mut filled, mut unlocated) = (None::<Vec<f32>>, 0u64, 0u64);
                for k in 0..hi - lo {
                    if tr.get(k).is_some_and(|v| v != 0.0) {
                        continue;
                    }
                    let Some(s) = scan_of[lo + k] else {
                        unlocated += 1;
                        continue;
                    };
                    let peaks = &scans[s as usize].peaks;
                    if let Some(v) = nearest_peak(peaks, target, tol_ppm)
                        .is_none()
                        .then(|| nearest_peak(peaks, target, wide).map(|j| peaks[j].intensity))
                        .flatten()
                    {
                        let o = out.get_or_insert_with(|| {
                            let mut buf = vec![0.0f32; hi - lo];
                            if tr.len > 0 {
                                buf[tr.offset..tr.offset + tr.vals.len()].copy_from_slice(tr.vals);
                            }
                            buf
                        });
                        o[k] = v;
                        filled += 1;
                    }
                }
                (out, filled, unlocated)
            })
            .collect();
        let mut w = Widened {
            scale,
            tol_ppm,
            offset_ppm,
            ..Default::default()
        };
        let push = |out: &mut ChromStore, r: usize, axis: &[f32], trace: &[f32]| {
            out.push_with_mz(
                store.cid[r],
                store.name(r),
                store.pred[r],
                store.mz.get(r).copied(),
                store.frag_mz.get(r).copied(),
                axis,
                trace,
            )
        };
        let mut out = ChromStore::new();
        let mut dense_tmp: Vec<f32> = Vec::new();
        for (r, (trace, filled, unlocated)) in per.iter().enumerate() {
            w.samples_filled += filled;
            w.samples_unlocated += unlocated;
            match (trace, axis_of(r)) {
                (Some(t), Some(a)) => {
                    w.rows_filled += 1;
                    w.rows_given_a_trace += u64::from(store.axis_id[r] == NO_AXIS);
                    push(&mut out, r, store.axis(a), t)?;
                }
                _ => {
                    let rt = store.rt(r);
                    let tr = store.trace(r);
                    dense_tmp.clear();
                    if !rt.is_empty() {
                        dense_tmp.resize(rt.len(), 0.0);
                        if tr.len > 0 {
                            dense_tmp[tr.offset..tr.offset + tr.vals.len()]
                                .copy_from_slice(tr.vals);
                        }
                    }
                    push(&mut out, r, rt, &dense_tmp)?;
                }
            }
        }
        Ok((out, w))
    }

    /// Every field of a store, floats as bits.
    fn bits(s: &ChromStore) -> impl PartialEq + std::fmt::Debug {
        let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let names: Vec<String> = (0..s.nrows()).map(|r| s.name(r).to_string()).collect();
        let frag_mz: Vec<_> = s.frag_mz.iter().map(|x| x.to_bits()).collect();
        (
            (names, s.cid.clone(), f(&s.pred), f(&s.mz), frag_mz),
            (s.axis_id.clone(), s.axis_off.clone(), f(&s.axis_vals)),
            (s.axis_strict.clone(), s.rt_sorted),
            (s.int_off.clone(), f(&s.int_vals)),
            (s.trace_off.clone(), s.trace_len.clone()),
        )
    }

    fn write_ms2(path: &str, scans: &[Ms2Scan]) {
        let col = |g: fn(&Peak) -> f32| scans.iter().map(move |s| s.peaks.iter().map(g).collect());
        write_table(
            path,
            vec![
                Col::F64(
                    "rt_seconds".into(),
                    scans.iter().map(|s| s.rt_seconds).collect(),
                ),
                Col::LargeListF32("mz".into(), col(|p| p.mz).collect()),
                Col::LargeListF32("intensity".into(), col(|p| p.intensity).collect()),
            ],
        )
        .unwrap();
    }

    /// [`widen_store`] on a table of `scans` (any order), checked bit for bit against
    /// [`widen_store_loaded`] at 1, 2 and 8 threads.
    fn widened(
        store: &ChromStore,
        fmz: &[f64],
        scans: &[Ms2Scan],
        tol: f64,
        offset: f64,
        scale: f64,
        keep: &BTreeSet<u32>,
    ) -> (ChromStore, Widened) {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("mumdia_widen_{}_{n}.parquet", std::process::id()))
            .to_string_lossy()
            .into_owned();
        write_ms2(&path, scans);
        // As `load_ms2` orders them.
        let mut sorted = scans.to_vec();
        sorted.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
        let (want, w) = widen_store_loaded(store, fmz, &sorted, tol, offset, scale, keep).unwrap();
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let t = TableFile::open(&path).unwrap();
            let (got, g) = pool
                .install(|| widen_store(store, fmz, &t, tol, offset, scale, keep))
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "{threads} threads");
            assert_eq!(g, w, "{threads} threads");
        }
        std::fs::remove_file(&path).ok();
        (want, w)
    }

    #[test]
    fn streaming_the_spectra_gives_the_store_loading_them_gave() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut seen = [0u64; 3];
        for case in 0..200 {
            // Scans out of order, some at one retention time, some empty; case 0 has none.
            let n_scans = if case == 0 { 0 } else { 1 + below(70) as usize };
            let scans: Vec<Ms2Scan> = (0..n_scans)
                .map(|i| {
                    let n = if below(6) == 0 { 0 } else { below(9) };
                    // Around the three fragments below, on a grid coarse enough for equal m/z
                    // and equal distances.
                    let mut peaks: Vec<(f32, f32)> = (0..n)
                        .map(|_| {
                            let f = 500.0 + 100.0 * below(3) as f64;
                            let ppm = below(41) as f64 - 20.0;
                            ((f * (1.0 + ppm * 1e-6)) as f32, below(50) as f32)
                        })
                        .collect();
                    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let rt = match below(40) {
                        0 => f64::NAN,
                        1..=4 => 10.0,
                        _ => 10.0 + below(90) as f64 / 7.0 + i as f64 * 1e-3,
                    };
                    scan(rt, &peaks)
                })
                .collect();
            let mut store = ChromStore::new();
            let mut fmz = Vec::new();
            for cid in 0..8u32 {
                let mut axis = || {
                    let mut a: Vec<f32> = (0..below(12))
                        .map(|_| match below(8) {
                            0 => 10.0 + below(90) as f32 / 9.0,
                            v if n_scans > 0 => {
                                let t = scans[below(n_scans as u64) as usize].rt_seconds as f32;
                                let t = if t.is_nan() { 10.0 } else { t };
                                if v == 1 {
                                    t.next_up()
                                } else {
                                    t
                                }
                            }
                            _ => 11.0,
                        })
                        .collect();
                    a.sort_by(f32::total_cmp);
                    a
                };
                let (one, other) = (axis(), axis());
                for r in 0..1 + below(6) {
                    let rt: &[f32] = match below(8) {
                        0 | 1 => &[],
                        2 if cid % 2 == 0 => &other,
                        _ => &one,
                    };
                    let mut tr: Vec<f32> = rt.iter().map(|_| below(3) as f32).collect();
                    if below(4) == 0 {
                        tr.fill(0.0);
                    }
                    if below(20) == 0 && !tr.is_empty() {
                        tr[0] = f32::NAN;
                    }
                    store.push(cid, &format!("y{r}"), 1.0, rt, &tr).unwrap();
                    fmz.push(match below(15) {
                        0 => f64::NAN,
                        v => 500.0 + 100.0 * (v % 3) as f64,
                    });
                }
            }
            let keep = BTreeSet::from([3]);
            let (_, w) = widened(&store, &fmz, &scans, 10.0, 1.0, 1.4, &keep);
            seen[0] += w.samples_filled;
            seen[1] += w.rows_given_a_trace;
            seen[2] += w.samples_unlocated;
        }
        assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    }

    /// 500 m/z shifted by `ppm`.
    fn at(ppm: f64) -> f32 {
        (500.0 * (1.0 + ppm * 1e-6)) as f32
    }

    #[test]
    fn a_zero_sample_takes_the_nearest_peak_of_the_wide_tolerance_only() {
        let wide = |peaks: &[(f64, f32)], tol: f64, wide: f64| {
            let (mz, i): (Vec<f32>, Vec<f32>) = peaks.iter().map(|&(p, i)| (at(p), i)).unzip();
            wide_peak(&mz, &i, 500.0, tol, wide)
        };
        // Outside 10 ppm, inside 15: taken, the nearer of two.
        assert_eq!(wide(&[(-14.0, 9.0), (12.0, 7.0)], 10.0, 15.0), Some(7.0));
        // Outside the wide tolerance: nothing.
        assert_eq!(wide(&[(16.0, 7.0)], 10.0, 15.0), None);
        // A peak inside the extraction tolerance: the zero was extraction's decision.
        assert_eq!(wide(&[(3.0, 5.0), (12.0, 7.0)], 10.0, 15.0), None);
    }

    #[test]
    fn an_axis_point_is_the_one_scan_at_its_f32_time() {
        let rts = [100.0, 100.5, 101.0, 101.0, 2000.123456];
        assert_eq!(locate(&rts, 100.5), Some(1));
        // One f32 step off (a padded point on a window bound).
        assert_eq!(locate(&rts, 100.5f32.next_up()), Some(1));
        assert_eq!(locate(&rts, 2000.123456f64 as f32), Some(4));
        // No scan there, and two scans at one time.
        assert_eq!(locate(&rts, 100.25), None);
        assert_eq!(locate(&rts, 101.0), None);
    }

    #[test]
    fn zeros_are_filled_matched_samples_kept_and_a_traceless_row_gets_the_grid() {
        let axis = [10.0f32, 11.0, 12.0];
        let mut store = ChromStore::new();
        // Candidate 7: y1 matched at 10 and 12 s, y2 never matched. Candidate 9: b1 whole.
        #[allow(clippy::type_complexity)]
        let rows: [(u32, &str, f32, f64, &[f32], &[f32]); 3] = [
            (7, "y1", 1.0, 500.0, &axis, &[5.0, 0.0, 6.0]),
            (7, "y2", 0.5, 600.0, &[], &[]),
            (9, "b1", 1.0, 500.0, &axis, &[1.0, 2.0, 3.0]),
        ];
        for (c, name, pred, mz, rt, x) in rows {
            store
                .push_with_mz(c, name, pred, Some(mz as f32), Some(mz), rt, x)
                .unwrap();
        }
        // The run's mass axis is +2 ppm off: y1 (500) sits at +2 ppm, y2 (600) likewise.
        let y2 = |ppm: f64| (600.0 * (1.0 + (2.0 + ppm) * 1e-6)) as f32;
        let scans = [
            scan(10.0, &[(at(2.0), 50.0), (y2(30.0), 4.0)]),
            scan(11.0, &[(at(2.0 + 13.0), 8.0), (y2(-12.0), 3.0)]),
            scan(12.0, &[(at(2.0 + 13.0), 99.0)]),
        ];
        let fmz = [500.0, 600.0, 500.0];
        let (mut out, w) = widened(&store, &fmz, &scans, 10.0, 2.0, 1.5, &BTreeSet::new());
        out.expand_trimmed_in_place();
        // y1: the zero at 11 s takes the +13 ppm peak; 5.0 and 6.0 stay.
        assert_eq!(out.inten(0), &[5.0, 8.0, 6.0]);
        // y2: a trace on the candidate's grid, its one peak inside 15 ppm at 11 s.
        assert_eq!(out.rt(1), &axis);
        assert_eq!(out.inten(1), &[0.0, 3.0, 0.0]);
        // b1 had no zero.
        assert_eq!(out.inten(2), &[1.0, 2.0, 3.0]);
        assert_eq!(
            (out.cid.clone(), out.pred.clone()),
            (store.cid.clone(), store.pred.clone())
        );
        assert_eq!((out.name(0), out.name(1), out.name(2)), ("y1", "y2", "b1"));
        // `quant.pattern_frag_cal` reads the fragment m/z from the rebuilt store.
        assert_eq!(
            (&out.mz, &out.frag_mz),
            (&vec![500.0, 600.0, 500.0], &fmz.to_vec())
        );
        assert_eq!(
            w,
            Widened {
                scale: 1.5,
                tol_ppm: 10.0,
                offset_ppm: 2.0,
                samples_filled: 2,
                rows_filled: 2,
                rows_given_a_trace: 1,
                samples_unlocated: 0,
            }
        );
        // At the extraction tolerance nothing is found, and the store is rebuilt as it was.
        let (same, w1) = widened(&store, &fmz, &scans, 10.0, 2.0, 1.0, &BTreeSet::new());
        assert_eq!(w1.samples_filled, 0);
        assert_eq!(same.axis_id, store.axis_id);
        assert_eq!(same.int_vals, store.int_vals);
        assert_eq!(same.axis_vals, store.axis_vals);
    }

    /// Through [`run`] on files: the tolerance and offset of the chromatogram report, the
    /// fragment m/z of the table, the peaks of the spectra. y2 was matched at the apex only;
    /// its peaks 12 ppm off in the two neighbouring scans are read at 1.5 x 10 ppm.
    #[test]
    fn quant_reads_the_wider_tolerance_from_the_spectra_and_reports_it() {
        use crate::stages::q1quant::Q1QuantInputs;
        use crate::stages::quant::{run, ChromTable};
        use mumdia_core::config::QuantConfig;
        use mumdia_io::table::{write_table, Col, Table};
        let dir = std::env::temp_dir().join(format!("mumdia_trace_tol_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let (scored, chrom, spectra) = (f("scored.parquet"), f("chrom.parquet"), f("ms2.parquet"));
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::U32("base_peptide_id".into(), vec![10]),
                Col::Str("peptidoform".into(), vec!["PEPA".into()]),
                Col::I32("charge".into(), vec![2]),
                Col::Str("label".into(), vec!["target".into()]),
                Col::Str("protein_group".into(), vec!["PG".into()]),
                Col::F64("peptide_q_value".into(), vec![0.0]),
                Col::F64("apex_rt".into(), vec![102.0]),
            ],
        )
        .unwrap();
        let axis: Vec<f32> = vec![100.0, 101.0, 102.0, 103.0, 104.0];
        write_table(
            &chrom,
            vec![
                Col::U32("candidate_id".into(), vec![1, 1]),
                Col::Str("frag_name".into(), vec!["y1".into(), "y2".into()]),
                Col::F64("frag_mz".into(), vec![500.0, 600.0]),
                Col::F32("predicted_intensity".into(), vec![1.0, 0.5]),
                Col::ListF32("rt".into(), vec![axis.clone(), axis.clone()]),
                Col::ListF32(
                    "intensity".into(),
                    vec![vec![10., 20., 40., 20., 10.], vec![0., 0., 30., 0., 0.]],
                ),
            ],
        )
        .unwrap();
        std::fs::write(
            format!("{chrom}.report.json"),
            r#"{"params": {"effective_frag_tol_ppm": 10.0, "frag_ppm_offset": 0.0}}"#,
        )
        .unwrap();
        let off = (600.0 * (1.0 + 12e-6)) as f32;
        write_table(
            &spectra,
            vec![
                Col::U32("scan_index".into(), (0..5).collect()),
                Col::F64("rt_seconds".into(), vec![100.0, 101.0, 102.0, 103.0, 104.0]),
                Col::F64("window_target".into(), vec![450.0; 5]),
                Col::F64("window_lower".into(), vec![449.0; 5]),
                Col::F64("window_upper".into(), vec![451.0; 5]),
                Col::ListF32(
                    "mz".into(),
                    vec![vec![], vec![off], vec![600.0], vec![off], vec![]],
                ),
                Col::ListF32(
                    "intensity".into(),
                    vec![vec![], vec![20.0], vec![30.0], vec![20.0], vec![]],
                ),
            ],
        )
        .unwrap();
        let quant = |scale: f64| -> Result<(f64, serde_json::Value)> {
            let pep = f(&format!("pep_{scale}.parquet"));
            let cfg = QuantConfig {
                trace_tol_scale: scale,
                ..QuantConfig::previous_defaults()
            };
            run(QuantParams {
                psms_scored: &scored,
                chromatograms: &[ChromTable::whole(&chrom)],
                out_peptide: Some(&pep),
                out_protein: Some(&f("prot.parquet")),
                out_fragment: None,
                out_peak_bounds: None,
                out_quant_fragments: None,
                cfg: &cfg,
                config_hash: "test",
                cross_run: None,
                export_cross_run: false,
                first_pass_ids: None,
                confidence_first_pass_ids: None,
                pattern_fragments: None,
                q1: cfg.widens_trace_tol().then_some(Q1QuantInputs {
                    psms_extracted: None,
                    spectra_ms2: &spectra,
                }),
            })?;
            let rep: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(format!("{pep}.report.json")).unwrap(),
            )
            .unwrap();
            let q = Table::read(&pep).unwrap().opt_f64("quantity").unwrap()[0].unwrap();
            Ok((q, rep["params"]["trace_tol"].clone()))
        };
        let (q1, r1) = quant(1.0).unwrap();
        let (q15, r15) = quant(1.5).unwrap();
        // Trapezoids at 1 s spacing: y1 90, y2 30, and y2 70 with its two samples of 20.
        assert_eq!((q1, q15), (120.0, 160.0));
        assert!(r1.is_null(), "{r1}");
        assert_eq!(r15["samples_filled"], 2);
        assert_eq!(r15["tol_ppm"], 15.0);
        // 11 ppm is inside neither peak's distance: nothing is read.
        assert_eq!(quant(1.1).unwrap().0, 120.0);
        // A thinned table is refused, not read as empty scans.
        crate::spectra::thin_ms2(&spectra, &BTreeSet::from([102f64.to_bits()])).unwrap();
        let err = format!("{:#}", quant(1.5).unwrap_err());
        assert!(err.contains("was thinned by output.retain"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_traceless_row_stays_empty_without_a_peak_or_a_shared_grid() {
        let mut store = ChromStore::new();
        // Candidate 1's traces are on two axes (sparse mode): no grid to give y3.
        store
            .push(1, "y1", 1.0, &[10.0, 11.0], &[1.0, 1.0])
            .unwrap();
        store.push(1, "y2", 1.0, &[10.0], &[1.0]).unwrap();
        store.push(1, "y3", 1.0, &[], &[]).unwrap();
        // Candidate 2 has a grid, and no peak near y4 anywhere.
        store
            .push(2, "y1", 1.0, &[10.0, 11.0], &[1.0, 1.0])
            .unwrap();
        store.push(2, "y4", 1.0, &[], &[]).unwrap();
        let scans = [scan(10.0, &[(at(13.0), 9.0)]), scan(11.0, &[])];
        let fmz = [500.0, 500.0, 500.0, 500.0, 700.0];
        let (out, w) = widened(&store, &fmz, &scans, 10.0, 0.0, 1.5, &BTreeSet::new());
        assert_eq!(out.axis_id[2], NO_AXIS);
        assert_eq!(out.axis_id[4], NO_AXIS);
        assert_eq!((w.samples_filled, w.rows_given_a_trace), (0, 0));
    }
}
