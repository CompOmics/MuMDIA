//! Quantification from the fragments that belong (`quant.q1_fragments`), on scanning-
//! quadrupole spectra (SCIEX ZT Scan DIA).
//!
//! A ZT Scan chromatogram of a candidate interleaves the steps of every cycle: extract
//! samples each fragment in every scan of the windows that cover the precursor, so the trace
//! holds about five samples per cycle, 1.3 ms apart, then a gap of about a second to the next
//! cycle. Integrated as it is, the trapezoid rule weighs each sample by its distance to its
//! neighbours, so the samples inside a cycle (1.3 ms apart) count for almost nothing and the
//! first and last step of each cycle, where the window transmits the least, carry the area;
//! a fixed window of `2h + 1` samples then spans little more than one cycle.
//!
//! This module turns every trace into one value per cycle, with the calibrated Q1 model of
//! `extract.q1_fragments` (recorded in the psms_extracted report): each step `s` of a cycle
//! gets the weight `w_s`, the fragment's expected Q1 profile (the trapezoid transmission
//! summed over the precursor's isotopes, `q1frag::CandQ1`) at the step's target and the
//! precursor's calibrated expected centre, and the cycle's value is the least-squares
//! amplitude `sum(w x) / sum(w^2)` at the mean retention time of the cycle's samples.
//! The expected centre is the run's
//! calibration (its offset at the precursor m/z and the isotope envelope), not the row's own
//! fitted centre (`q1f_centre`): weights at the fitted centre carry its fit noise into each
//! run's value, and on the K562 runs raised the median replicate CV from 0.120 to 0.125.
//! Which step and cycle each sample is comes from spectra_ms2 v3 (`q1_cycle`, the window as
//! read).
//!
//! The decision of each fragment (`q1f_frag_class`, library order, which is the
//! chromatograms' row order) then selects: when at least `quant.q1_min_belonging` fragments
//! belong, every other fragment is left out of the quantity (quant's mask). With fewer the
//! candidate keeps every fragment, on the same cycle traces, so one precursor is in the same
//! units in every run whichever way each run went.
//!
//! Deterministic: every sum runs in sample order, the scans are ordered by retention time and
//! then by scan index, and every lookup takes the nearest scan with ties to the earlier.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use arrow::array::{Array, Float64Array, Int32Array, UInt32Array};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_core::config::Q1FragModel;
use mumdia_io::table::{require_no_nulls, ListF32, TableFile};
use rayon::prelude::*;

use super::q1frag;

/// What quant reads under `quant.q1_fragments` or `quant.q1_cycle_halfwidth` besides its
/// usual inputs. `quant.trace_tol_scale` above 1, which excludes both, reads `spectra_ms2`
/// too (any version: the peaks, not the sweep).
#[derive(Clone, Copy, Debug)]
pub struct Q1QuantInputs<'a> {
    /// The run's psms_extracted v6 (`extract.q1_fragments`); its report records the Q1 model.
    /// Needed under `quant.q1_fragments`, read only then.
    pub psms_extracted: Option<&'a str>,
    /// The run's spectra_ms2 v3: the retention time, the window as read and the cycle of
    /// every MS2 spectrum.
    pub spectra_ms2: &'a str,
}

/// How one candidate was quantified under `quant.q1_fragments` (`q1_quant` of
/// peptide_quant v4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Q1Status {
    /// The cycle traces of the fragments that belong.
    Belonging,
    /// Every fragment's cycle trace: fewer than `q1_min_belonging` belong.
    Fallback,
    /// The traces as extracted: no Q1 decision for the candidate, its decision does not
    /// match its chromatogram rows, or a sample lies outside the sweep.
    Uncollapsed,
    /// The candidate has no chromatogram row.
    NoTraces,
}

impl Q1Status {
    pub const ALL: [Q1Status; 4] = [
        Q1Status::Belonging,
        Q1Status::Fallback,
        Q1Status::Uncollapsed,
        Q1Status::NoTraces,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Q1Status::Belonging => "belonging",
            Q1Status::Fallback => "fallback",
            Q1Status::Uncollapsed => "uncollapsed",
            Q1Status::NoTraces => "no_traces",
        }
    }
}

/// One candidate's psms_extracted row as the collapse reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct CandRow {
    pub precursor_mz: f64,
    pub charge: i32,
    pub apex_rt: f64,
    /// Per library fragment, in library order: 0 absent, 1 belongs, 2 interfered.
    pub class: Vec<f32>,
}

impl CandRow {
    /// The fragments that belong.
    pub fn n_belong(&self) -> usize {
        self.class
            .iter()
            .filter(|&&c| c as u8 == q1frag::BELONGS)
            .count()
    }
}

/// The Q1 model `extract.q1_fragments` decided with, from the `q1_fragments` block of the
/// psms_extracted report.
pub fn model_of_report(psms_extracted: &str) -> Result<Q1FragModel> {
    let report = format!("{psms_extracted}.report.json");
    let r: serde_json::Value = mumdia_io::json::read_json(&report).with_context(|| {
        format!(
            "quant.q1_fragments reads the Q1 model from {report}, the report extract writes \
             next to psms_extracted"
        )
    })?;
    let block = &r["params"]["q1_fragments"];
    if block.is_null() {
        bail!(
            "quant.q1_fragments: {report} records no q1_fragments model; the run was extracted \
             without extract.q1_fragments"
        );
    }
    let m: Q1FragModel = serde_json::from_value(block.clone())
        .with_context(|| format!("quant.q1_fragments: the q1_fragments block of {report}"))?;
    if !(m.step_mz > 0.0 && m.half_width_mz > 0.0 && m.edge_width_mz >= 0.0) {
        bail!(
            "quant.q1_fragments: {report}: step {} m/z, half-width {} and edge {} are not a \
             window",
            m.step_mz,
            m.half_width_mz,
            m.edge_width_mz
        );
    }
    Ok(m)
}

/// The psms_extracted rows of `wanted` (candidate id -> its peak rank), with their Q1
/// decision. A wanted candidate without a row is absent from the map.
pub fn load_rows(
    psms_extracted: &str,
    wanted: &HashMap<u32, i32>,
) -> Result<HashMap<u32, CandRow>> {
    let t = TableFile::open(psms_extracted)?;
    for c in [
        "q1f_frag_class",
        "peak_rank",
        "precursor_mz",
        "charge",
        "apex_rt",
    ] {
        if !t.has_column(c) {
            bail!(
                "quant.q1_fragments needs the per-fragment Q1 decisions, and {psms_extracted} \
                 has no {c} column: extract the run with extract.q1_fragments"
            );
        }
    }
    let mut out: HashMap<u32, CandRow> = HashMap::new();
    t.for_each_batch(
        Some(&[
            "candidate_id",
            "peak_rank",
            "precursor_mz",
            "charge",
            "apex_rt",
            "q1f_frag_class",
        ]),
        1 << 16,
        |b| {
            let col = |n: &str| -> Result<&arrow::array::ArrayRef> {
                Ok(b.column(b.schema().index_of(n)?))
            };
            let f64s = |n: &str| -> Result<&arrow::array::Float64Array> {
                col(n)?
                    .as_any()
                    .downcast_ref::<arrow::array::Float64Array>()
                    .with_context(|| format!("psms_extracted.{n} is not f64"))
            };
            let cid = col("candidate_id")?
                .as_any()
                .downcast_ref::<UInt32Array>()
                .context("psms_extracted.candidate_id is not u32")?;
            let rank = col("peak_rank")?
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("psms_extracted.peak_rank is not i32")?;
            let z = col("charge")?
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("psms_extracted.charge is not i32")?;
            let (pm, apex) = (f64s("precursor_mz")?, f64s("apex_rt")?);
            let cls = ListF32::of(col("q1f_frag_class")?, "q1f_frag_class")?;
            for k in 0..b.num_rows() {
                let c = cid.value(k);
                if wanted.get(&c) != Some(&rank.value(k)) {
                    continue;
                }
                out.insert(
                    c,
                    CandRow {
                        precursor_mz: pm.value(k),
                        charge: z.value(k),
                        apex_rt: apex.value(k),
                        class: cls.row_slice(k, "q1f_frag_class")?.to_vec(),
                    },
                );
            }
            Ok(())
        },
    )?;
    Ok(out)
}

const CID_BITSET_MAX_BYTES: usize = 64 << 20;

enum IndexedCidBits {
    Bits { base: u32, bits: Vec<u64> },
    Search,
}

impl IndexedCidBits {
    fn build(cids: &[u32]) -> Self {
        let (base, top) = (cids[0], cids[cids.len() - 1]);
        let span = u64::from(top - base) + 1;
        if span.div_ceil(64) * 8 > CID_BITSET_MAX_BYTES as u64 {
            return Self::Search;
        }
        let mut bits = vec![0u64; (span as usize).div_ceil(64)];
        for &c in cids {
            let k = (c - base) as usize;
            bits[k >> 6] |= 1u64 << (k & 63);
        }
        Self::Bits { base, bits }
    }

    #[inline]
    fn may_contain(&self, c: u32) -> bool {
        match self {
            Self::Bits { base, bits } => match c.checked_sub(*base) {
                Some(k) => {
                    let k = k as usize;
                    bits.get(k >> 6).is_some_and(|w| (w >> (k & 63)) & 1 == 1)
                }
                None => false,
            },
            Self::Search => true,
        }
    }
}

fn any_in_range(sorted: &[u32], lo: f64, hi: f64) -> bool {
    let at = sorted.partition_point(|&c| f64::from(c) < lo);
    at < sorted.len() && f64::from(sorted[at]) <= hi
}

/// The psms_extracted rows for ascending, distinct `cids` paired with their `ranks`
/// (`ranks[ci]` is the peak rank wanted for `cids[ci]`), with row-group pruning and
/// bounded parallel waves. Merging in ascending row-group order preserves the exact
/// last-write-wins semantics of [`load_rows`].
pub fn load_rows_indexed(
    psms_extracted: &str,
    cids: &[u32],
    ranks: &[i32],
) -> Result<Vec<Option<CandRow>>> {
    if cids.len() != ranks.len() {
        bail!(
            "quant.q1_fragments: cids ({}) and ranks ({}) differ in length",
            cids.len(),
            ranks.len()
        );
    }
    if cids.windows(2).any(|w| w[0] >= w[1]) {
        bail!("quant.q1_fragments: candidate ids must be strictly ascending");
    }
    let t = TableFile::open(psms_extracted)?;
    for c in [
        "q1f_frag_class",
        "peak_rank",
        "precursor_mz",
        "charge",
        "apex_rt",
    ] {
        if !t.has_column(c) {
            bail!(
                "quant.q1_fragments needs the per-fragment Q1 decisions, and {psms_extracted} \
                 has no {c} column: extract the run with extract.q1_fragments"
            );
        }
    }
    if cids.is_empty() {
        return Ok(Vec::new());
    }
    let stats = t.row_group_stats("candidate_id")?;
    let mut kept_rgs: Vec<(usize, usize)> = Vec::with_capacity(stats.len());
    let mut first = 0usize;
    for s in &stats {
        let start = first;
        first += s.rows;
        if s.rows == 0 {
            continue;
        }
        if let (Some(gmin), Some(gmax)) = (s.min, s.max) {
            if !any_in_range(cids, gmin, gmax) {
                continue;
            }
        }
        kept_rgs.push((start, s.rows));
    }
    let mut out: Vec<Option<CandRow>> = vec![None; cids.len()];
    if kept_rgs.is_empty() {
        return Ok(out);
    }
    let bits = IndexedCidBits::build(cids);
    let proj = [
        "candidate_id",
        "peak_rank",
        "precursor_mz",
        "charge",
        "apex_rt",
        "q1f_frag_class",
    ];
    let read_rg = |span: &TableFile| -> Result<Vec<(usize, CandRow)>> {
        let mut found: Vec<(usize, CandRow)> = Vec::new();
        span.for_each_batch(Some(&proj), 1 << 16, |b| {
            let col = |n: &str| -> Result<&arrow::array::ArrayRef> {
                Ok(b.column(b.schema().index_of(n)?))
            };
            let f64s = |n: &str| -> Result<&Float64Array> {
                col(n)?
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .with_context(|| format!("psms_extracted.{n} is not f64"))
            };
            let cid = col("candidate_id")?
                .as_any()
                .downcast_ref::<UInt32Array>()
                .context("psms_extracted.candidate_id is not u32")?;
            let rank = col("peak_rank")?
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("psms_extracted.peak_rank is not i32")?;
            let z = col("charge")?
                .as_any()
                .downcast_ref::<Int32Array>()
                .context("psms_extracted.charge is not i32")?;
            let (pm, apex) = (f64s("precursor_mz")?, f64s("apex_rt")?);
            let cls = ListF32::of(col("q1f_frag_class")?, "q1f_frag_class")?;
            for k in 0..b.num_rows() {
                let c = cid.value(k);
                if !bits.may_contain(c) {
                    continue;
                }
                let Ok(ci) = cids.binary_search(&c) else {
                    continue;
                };
                if ranks[ci] != rank.value(k) {
                    continue;
                }
                found.push((
                    ci,
                    CandRow {
                        precursor_mz: pm.value(k),
                        charge: z.value(k),
                        apex_rt: apex.value(k),
                        class: cls.row_slice(k, "q1f_frag_class")?.to_vec(),
                    },
                ));
            }
            Ok(())
        })?;
        Ok(found)
    };
    let readers = rayon::current_num_threads().clamp(1, 8);
    for chunk in kept_rgs.chunks(readers) {
        let parts: Vec<Result<Vec<(usize, CandRow)>>> = if chunk.len() == 1 {
            let (start, rows) = chunk[0];
            vec![t.span(start, rows).and_then(|sp| read_rg(&sp))]
        } else {
            let spans: Vec<TableFile> = chunk
                .iter()
                .map(|&(start, rows)| t.span(start, rows))
                .collect::<Result<_>>()?;
            spans.par_iter().map(read_rg).collect()
        };
        for part in parts {
            for (ci, row) in part? {
                out[ci] = Some(row);
            }
        }
    }
    Ok(out)
}

/// Half the spacing of the f32 values at `rt`: the most the chromatogram's f32 axis is off
/// the scan's own f64 retention time (seconds).
fn f32_half_ulp(rt: f32) -> f64 {
    let a = rt.abs();
    0.5 * (a.next_up() - a) as f64
}

/// The MS2 spectra of a sweep as the collapse reads them: by retention time (then scan
/// index), each with its cycle and its window as read.
pub struct SweepScans {
    rt: Vec<f64>,
    cycle: Vec<u32>,
    target: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// A sample is a scan's when it lies within this of the scan's retention time: 0.45 of
    /// the median spacing of consecutive scans (just under half a step), to which
    /// [`SweepScans::nearest`] adds the f32 rounding of the chromatogram axis at the point.
    tol: f64,
}

impl SweepScans {
    /// The sweep of a spectra_ms2 v3 table. Refused for a table without one.
    pub fn load(spectra_ms2: &str) -> Result<SweepScans> {
        Self::try_load(spectra_ms2)?.ok_or_else(|| {
            anyhow::anyhow!(
                "quant.q1_fragments reads the Q1 sweep spectra_ms2 v3 records (q1_cycle), and \
                 {spectra_ms2} has none: convert the run with convert.isolation_half_width"
            )
        })
    }

    /// The sweep of a spectra_ms2 table, `None` for a table that records none (any version
    /// but v3). Opens the file once and streams only the columns needed in one pass.
    pub fn try_load(spectra_ms2: &str) -> Result<Option<SweepScans>> {
        let t =
            TableFile::open(spectra_ms2).with_context(|| format!("loading ms2 {spectra_ms2}"))?;
        if !(t.has_column("q1_cycle") && t.has_column("q1_step")) {
            return Ok(None);
        }
        let step_idx = t.schema.index_of("q1_step")?;
        if t.schema.field(step_idx).data_type() != &DataType::UInt32 {
            bail!("column 'q1_step' in {spectra_ms2} is not u32");
        }
        let n = t.nrows;
        let mut scan: Vec<u32> = Vec::with_capacity(n);
        let mut cycle: Vec<u32> = Vec::with_capacity(n);
        let mut rt: Vec<f64> = Vec::with_capacity(n);
        let mut target: Vec<f64> = Vec::with_capacity(n);
        let mut lower: Vec<f64> = Vec::with_capacity(n);
        let mut upper: Vec<f64> = Vec::with_capacity(n);
        let mut row_off = 0usize;
        let push_f64_nan = |out: &mut Vec<f64>, a: &Float64Array| {
            if a.null_count() == 0 {
                out.extend_from_slice(a.values());
            } else {
                out.extend((0..a.len()).map(|k| if a.is_null(k) { f64::NAN } else { a.value(k) }));
            }
        };
        let proj = [
            "scan_index",
            "q1_cycle",
            "rt_seconds",
            "window_target",
            "window_lower",
            "window_upper",
        ];
        t.for_each_batch(Some(&proj), 1 << 16, |b: &RecordBatch| {
            let u32_col = |name: &str| -> Result<&UInt32Array> {
                let idx = b.schema().index_of(name)?;
                b.column(idx)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .with_context(|| format!("column '{name}' is not u32"))
            };
            let f64_col = |name: &str| -> Result<&Float64Array> {
                let idx = b.schema().index_of(name)?;
                b.column(idx)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .with_context(|| format!("column '{name}' is not f64"))
            };
            let a_scan = u32_col("scan_index")?;
            let a_cycle = u32_col("q1_cycle")?;
            require_no_nulls(a_scan, "scan_index", spectra_ms2, row_off)?;
            require_no_nulls(a_cycle, "q1_cycle", spectra_ms2, row_off)?;
            let a_rt = f64_col("rt_seconds")?;
            let a_target = f64_col("window_target")?;
            let a_lower = f64_col("window_lower")?;
            let a_upper = f64_col("window_upper")?;
            scan.extend_from_slice(a_scan.values());
            cycle.extend_from_slice(a_cycle.values());
            push_f64_nan(&mut rt, a_rt);
            push_f64_nan(&mut target, a_target);
            push_f64_nan(&mut lower, a_lower);
            push_f64_nan(&mut upper, a_upper);
            row_off += b.num_rows();
            Ok(())
        })?;
        let already_sorted = (1..rt.len()).all(|i| {
            rt[i - 1]
                .total_cmp(&rt[i])
                .then(scan[i - 1].cmp(&scan[i]))
                .is_le()
        });
        let (rt_s, cycle_s, target_s, lower_s, upper_s) = if already_sorted {
            drop(scan);
            (rt, cycle, target, lower, upper)
        } else {
            let mut order: Vec<usize> = (0..rt.len()).collect();
            order.sort_by(|&a, &b| rt[a].total_cmp(&rt[b]).then(scan[a].cmp(&scan[b])));
            drop(scan);
            let pick_f64 = |v: &[f64]| -> Vec<f64> { order.iter().map(|&i| v[i]).collect() };
            let rt_s = pick_f64(&rt);
            let cycle_s: Vec<u32> = order.iter().map(|&i| cycle[i]).collect();
            let target_s = pick_f64(&target);
            let lower_s = pick_f64(&lower);
            let upper_s = pick_f64(&upper);
            (rt_s, cycle_s, target_s, lower_s, upper_s)
        };
        let mut gaps: Vec<f64> = rt_s
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|d| *d > 0.0)
            .collect();
        let med = super::quant_pattern::median(&mut gaps);
        Ok(Some(SweepScans {
            cycle: cycle_s,
            target: target_s,
            lower: lower_s,
            upper: upper_s,
            rt: rt_s,
            tol: if med.is_finite() { 0.45 * med } else { 0.0 },
        }))
    }

    /// A sweep of the given scans (tests).
    #[cfg(test)]
    pub fn of(scans: &[(f64, u32, f64, f64, f64)]) -> SweepScans {
        let mut v = scans.to_vec();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let rt: Vec<f64> = v.iter().map(|s| s.0).collect();
        let mut gaps: Vec<f64> = rt
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|d| *d > 0.0)
            .collect();
        let med = super::quant_pattern::median(&mut gaps);
        SweepScans {
            cycle: v.iter().map(|s| s.1).collect(),
            target: v.iter().map(|s| s.2).collect(),
            lower: v.iter().map(|s| s.3).collect(),
            upper: v.iter().map(|s| s.4).collect(),
            rt,
            tol: 0.45 * med,
        }
    }

    /// The scans of the MS2 spectra read.
    pub fn len(&self) -> usize {
        self.rt.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rt.is_empty()
    }

    /// The scan nearest the axis point `rt` (ties to the earlier) among those `keep` accepts,
    /// within the sweep's matching tolerance widened by the rounding of the f32 axis
    /// ([`f32_half_ulp`]): past 4,096 s the rounding alone is 0.24 ms and past 8,192 s
    /// 0.49 ms, more than the tolerance of a sweep stepping under 1.1 ms, and a point would
    /// find no scan. `None` when there is none, and when a second accepted scan that
    /// `distinct` from the nearest lies within the rounding too: the point may be either
    /// one's, and no answer is better than the wrong step.
    fn nearest(
        &self,
        rt: f32,
        keep: impl Fn(usize) -> bool,
        distinct: impl Fn(usize, usize) -> bool,
    ) -> Option<usize> {
        let x = rt as f64;
        let h = f32_half_ulp(rt);
        let tol = self.tol + h;
        let j = self.rt.partition_point(|&r| r < x - tol);
        let mut best: Option<(f64, usize)> = None;
        let mut k = j;
        while k < self.rt.len() && self.rt[k] <= x + tol {
            if keep(k) {
                let d = (self.rt[k] - x).abs();
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, k));
                }
            }
            k += 1;
        }
        let (_, b) = best?;
        let ambiguous =
            (j..k).any(|i| i != b && keep(i) && (self.rt[i] - x).abs() <= h && distinct(i, b));
        (!ambiguous).then_some(b)
    }

    /// The cycle and the window target of the scan an axis point at `rt` was sampled from:
    /// the nearest scan (ties to the earlier) whose window as read covers the precursor m/z
    /// `pm`, within the sweep's matching tolerance (0.45 of the median scan spacing, plus the
    /// rounding of the f32 axis). `None` when there is none, or when the rounding cannot
    /// tell two covering scans apart.
    pub fn locate(&self, rt: f32, pm: f64) -> Option<(u32, f64)> {
        let covers = |k: usize| self.lower[k] <= pm && pm <= self.upper[k];
        let differ =
            |a: usize, b: usize| (self.cycle[a], self.target[a]) != (self.cycle[b], self.target[b]);
        self.nearest(rt, covers, differ)
            .map(|k| (self.cycle[k], self.target[k]))
    }

    /// The cycle of the scan nearest `rt` (ties to the earlier), whatever its window, within
    /// the sweep's matching tolerance. `None` when there is none, or when the rounding of the
    /// axis cannot tell scans of two cycles apart.
    pub fn cycle_at(&self, rt: f32) -> Option<u32> {
        self.nearest(rt, |_| true, |a, b| self.cycle[a] != self.cycle[b])
            .map(|k| self.cycle[k])
    }

    /// [`SweepScans::locate`] for every point of `axis`, or `None` when a point is not
    /// found or the cycles do not run in order (a cycle that comes back after another).
    pub fn locate_axis(&self, axis: &[f32], pm: f64) -> Option<Vec<(u32, f64)>> {
        let v: Vec<(u32, f64)> = axis
            .iter()
            .map(|&r| self.locate(r, pm))
            .collect::<Option<_>>()?;
        if v.windows(2).any(|w| w[1].0 < w[0].0) {
            return None;
        }
        Some(v)
    }
}

/// `quant.q1_cycle_halfwidth`: the samples per Q1 cycle of a trace on `axis`, the median over
/// its cycles of the count of its points in each (each point located by retention time,
/// [`SweepScans::cycle_at`]); the cycles at the ends of the trace, which its retention-time
/// window cuts, count like the others and the median sets them aside. `None` for an empty
/// axis or when a point is not a scan of the sweep.
pub fn samples_per_cycle(sweep: &SweepScans, axis: &[f32]) -> Option<f64> {
    let mut counts: Vec<f64> = Vec::new();
    let mut last: Option<u32> = None;
    for &r in axis {
        let c = sweep.cycle_at(r)?;
        if last == Some(c) {
            *counts.last_mut().expect("a cycle was counted") += 1.0;
        } else {
            counts.push(1.0);
            last = Some(c);
        }
    }
    if counts.is_empty() {
        return None;
    }
    Some(super::quant_pattern::median(&mut counts))
}

/// `quant.q1_cycle_halfwidth`: the fixed window's half-width in samples of a trace with
/// `per_cycle` samples per cycle, `cycles` cycles either side (at least one sample).
pub fn cycle_halfwidth(cycles: usize, per_cycle: f64) -> usize {
    ((cycles as f64 * per_cycle).round() as usize).max(1)
}

/// The candidate's fragments as the transmission weights read them: the decision's model of
/// the candidate (`q1frag::CandQ1`) with its fragments' library m/z and charges.
pub fn cand_model(m: &Q1FragModel, row: &CandRow, frags: &[(String, f64)]) -> q1frag::CandQ1 {
    let mzs: Vec<f64> = frags.iter().map(|f| f.1).collect();
    let zs: Vec<i32> = frags.iter().map(|f| q1frag::frag_charge_of(&f.0)).collect();
    let ones = vec![1.0; frags.len()];
    q1frag::CandQ1::new(
        m,
        row.precursor_mz,
        row.charge,
        row.apex_rt,
        &mzs,
        &zs,
        &ones,
        &|_| 1.0,
    )
}

/// Zero-allocation slice variant of [`cand_model`] for the parallel collapse path.
pub fn cand_model_slices(
    m: &Q1FragModel,
    row: &CandRow,
    mzs: &[f64],
    zs: &[i32],
    ones: &[f64],
) -> q1frag::CandQ1 {
    q1frag::CandQ1::new(
        m,
        row.precursor_mz,
        row.charge,
        row.apex_rt,
        mzs,
        zs,
        ones,
        &|_| 1.0,
    )
}

/// Collapse an RT axis once per unique axis into mean retention times per cycle.
/// Bit-identical to the RT output of [`collapse_trace`].
pub fn collapse_rt(located: &[(u32, f64)], rt: &[f32]) -> Vec<f32> {
    debug_assert_eq!(located.len(), rt.len());
    let mut out_rt = Vec::new();
    let mut i = 0usize;
    while i < rt.len() {
        let c = located[i].0;
        let (mut srt, mut n) = (0.0f64, 0usize);
        while i < rt.len() && located[i].0 == c {
            srt += rt[i] as f64;
            n += 1;
            i += 1;
        }
        out_rt.push((srt / n as f64) as f32);
    }
    out_rt
}

/// Append one trace's collapsed per-cycle least-squares amplitudes into `out`, reading
/// samples through `at(i)` so trimmed traces need no dense copy. Bit-identical to the
/// intensity output of [`collapse_trace`].
pub fn collapse_intensity_into(
    located: &[(u32, f64)],
    at: impl Fn(usize) -> f32,
    weight: impl Fn(f64) -> f64,
    out: &mut Vec<f32>,
) {
    let mut i = 0usize;
    while i < located.len() {
        let c = located[i].0;
        let (mut swx, mut sww) = (0.0f64, 0.0f64);
        while i < located.len() && located[i].0 == c {
            let w = weight(located[i].1);
            swx += w * at(i) as f64;
            sww += w * w;
            i += 1;
        }
        out.push(if sww > 0.0 { (swx / sww) as f32 } else { 0.0 });
    }
}

/// One trace collapsed to one value per cycle: `located` is the cycle and target of every
/// point of the trace's axis `rt` ([`SweepScans::locate_axis`]), `weight(t)` the weight of a
/// step of target `t`. Each cycle's value is `sum(w x) / sum(w^2)` over its points (0 where
/// every weight is 0), at the mean retention time of its points.
pub fn collapse_trace(
    located: &[(u32, f64)],
    rt: &[f32],
    it: &[f32],
    weight: &dyn Fn(f64) -> f64,
) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(located.len(), rt.len());
    debug_assert_eq!(rt.len(), it.len());
    let (mut out_rt, mut out_it) = (Vec::new(), Vec::new());
    let mut i = 0usize;
    while i < rt.len() {
        let c = located[i].0;
        let (mut swx, mut sww, mut srt, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        while i < rt.len() && located[i].0 == c {
            let w = weight(located[i].1);
            swx += w * it[i] as f64;
            sww += w * w;
            srt += rt[i] as f64;
            n += 1;
            i += 1;
        }
        out_rt.push((srt / n as f64) as f32);
        out_it.push(if sww > 0.0 { (swx / sww) as f32 } else { 0.0 });
    }
    (out_rt, out_it)
}

/// The weight of a step of target `t` for fragment `f` of `cand`: its expected Q1 profile at
/// the calibrated centre and width.
pub fn step_weight(m: &Q1FragModel, cand: &q1frag::CandQ1, f: usize, t: f64) -> f64 {
    cand.expected(m, f, t, 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::config::{Q1FragTolerances, Q1OffsetTerm};

    fn model() -> Q1FragModel {
        Q1FragModel {
            step_mz: 0.7614,
            half_width_mz: 2.57,
            edge_width_mz: 4.0,
            offset_terms: vec![Q1OffsetTerm {
                var: "precursor_mz".into(),
                grid: vec![400.0, 900.0],
                offset_mz: vec![0.2, -0.05],
            }],
            tolerances: Q1FragTolerances::default(),
        }
    }

    /// A sweep of `cycles` cycles of 1 s whose steps are 1.345 ms and 0.7614 m/z apart, each
    /// window +-1.9 m/z around its target.
    fn sweep(cycles: u32, steps: u32) -> (SweepScans, Vec<(f64, u32, f64)>) {
        sweep_at(100.0, 0.001345, cycles, steps)
    }

    /// [`sweep`] starting at `base` seconds with steps `dt` seconds apart.
    fn sweep_at(base: f64, dt: f64, cycles: u32, steps: u32) -> (SweepScans, Vec<(f64, u32, f64)>) {
        let mut v = Vec::new();
        let mut meta = Vec::new();
        for c in 0..cycles {
            for s in 0..steps {
                let rt = base + c as f64 + s as f64 * dt;
                let t = 500.0 + s as f64 * 0.7614;
                v.push((rt, c, t, t - 1.9, t + 1.9));
                meta.push((rt, c, t));
            }
        }
        (SweepScans::of(&v), meta)
    }

    /// Past 8,192 s an f32 axis point lies up to 0.49 ms from its scan, more than 0.45 of a
    /// 1 ms step: the tolerance carries that rounding, so every point still finds its scan.
    #[test]
    fn locate_carries_the_f32_rounding_of_a_long_gradient() {
        // Off the f32 grid (1/1024 s here), so the covering steps round by 0.42 to 0.49 ms.
        let (sw, meta) = sweep_at(8200.0003, 0.001, 4, 20);
        let pm = 500.0 + 7.3 * 0.7614;
        let mut beyond = 0;
        for &(rt, c, t) in &meta {
            if (t - pm).abs() > 1.9 {
                continue;
            }
            if (rt as f32 as f64 - rt).abs() > sw.tol {
                beyond += 1;
            }
            assert_eq!(sw.locate(rt as f32, pm), Some((c, t)), "{rt}");
            assert_eq!(sw.cycle_at(rt as f32), Some(c), "{rt}");
        }
        assert!(beyond > 0, "no point rounds past the scan tolerance");
        assert_eq!(sw.locate(8200.5, pm), None);
    }

    /// Where the rounding exceeds half a step (0.8 ms steps past 8,192 s), a point two
    /// covering scans could have written is no scan's: never the neighbouring step.
    #[test]
    fn locate_refuses_a_point_the_rounding_cannot_place() {
        let (sw, meta) = sweep_at(8200.0, 0.0008, 4, 20);
        let pm = 500.0 + 7.3 * 0.7614;
        let (mut found, mut refused) = (0, 0);
        for &(rt, c, t) in &meta {
            if (t - pm).abs() > 1.9 {
                continue;
            }
            match sw.locate(rt as f32, pm) {
                Some(got) => {
                    assert_eq!(got, (c, t), "{rt}");
                    found += 1;
                }
                None => refused += 1,
            }
        }
        assert!(found > 0 && refused > 0, "{found} found, {refused} refused");
        assert_eq!(
            f32_half_ulp(100.0),
            0.5 * (100.0f32.next_up() - 100.0) as f64
        );
        assert!(f32_half_ulp(f32::NAN).is_nan());
        assert_eq!(sw.locate(f32::NAN, pm), None);
    }

    #[test]
    fn locate_finds_the_covering_scan_of_an_f32_axis_point() {
        let (sw, meta) = sweep(4, 20);
        let pm = 500.0 + 7.3 * 0.7614;
        for &(rt, c, t) in &meta {
            let got = sw.locate(rt as f32, pm);
            if (t - pm).abs() <= 1.9 {
                assert_eq!(got, Some((c, t)), "{rt}");
            } else {
                assert!(got.is_none_or(|(_, tt)| (tt - pm).abs() <= 1.9));
            }
        }
        // A point between two cycles is no scan's.
        assert_eq!(sw.locate(100.5, pm), None);
    }

    #[test]
    fn collapse_gives_the_amplitude_of_a_transmitted_profile() {
        let (sw, meta) = sweep(5, 30);
        let m = model();
        let pm = 500.0 + 12.0 * 0.7614;
        let row = CandRow {
            precursor_mz: pm,
            charge: 2,
            apex_rt: 102.0,
            class: vec![1.0],
        };
        let frags = vec![("y7".to_string(), 812.4)];
        let cand = cand_model(&m, &row, &frags);
        // The grid of the covering scans, and a fragment whose intensity is its amplitude
        // per cycle times its transmission at the row's centre.
        let amp = [10.0, 40.0, 100.0, 40.0, 10.0];
        let (mut rt, mut it) = (Vec::new(), Vec::new());
        for &(r, c, t) in &meta {
            if (t - pm).abs() <= 1.9 {
                rt.push(r as f32);
                it.push((amp[c as usize] * step_weight(&m, &cand, 0, t)) as f32);
            }
        }
        let located = sw.locate_axis(&rt, pm).unwrap();
        let w = |t: f64| step_weight(&m, &cand, 0, t);
        let (crt, cit) = collapse_trace(&located, &rt, &it, &w);
        assert_eq!(crt.len(), 5);
        for (c, (&a, &x)) in amp.iter().zip(&cit).enumerate() {
            assert!((x as f64 - a).abs() < 1e-3 * a, "cycle {c}: {x} vs {a}");
            assert!((crt[c] as f64 - (100.0 + c as f64)).abs() < 0.05);
        }
        // Uniform weights: the mean of the steps, which is smaller.
        let (_, uit) = collapse_trace(&located, &rt, &it, &|_| 1.0);
        assert!(uit[2] < cit[2]);
        // Deterministic.
        assert_eq!(collapse_trace(&located, &rt, &it, &w), (crt, cit));
    }

    /// A trace over the covering scans holds five samples a cycle on a +-1.9 m/z window swept
    /// in 0.7614 m/z steps; the cycles its retention-time window cuts at either end do not move
    /// the median; a point between cycles is no scan's.
    #[test]
    fn samples_per_cycle_counts_a_trace_by_cycle() {
        let (sw, meta) = sweep(6, 30);
        let pm = 500.0 + 12.0 * 0.7614;
        let mut axis: Vec<f32> = meta
            .iter()
            .filter(|&&(_, _, t)| (t - pm).abs() <= 1.9)
            .map(|&(r, _, _)| r as f32)
            .collect();
        assert_eq!(axis.len(), 30);
        assert_eq!(samples_per_cycle(&sw, &axis), Some(5.0));
        // Cut to start inside the first cycle and end inside the last.
        let cut = axis[3..axis.len() - 2].to_vec();
        assert_eq!(samples_per_cycle(&sw, &cut), Some(5.0));
        assert_eq!(cycle_halfwidth(3, 5.0), 15);
        assert_eq!(cycle_halfwidth(2, 4.6), 9);
        assert_eq!(cycle_halfwidth(1, 0.2), 1);
        axis.push(106.5);
        assert_eq!(samples_per_cycle(&sw, &axis), None);
        assert_eq!(samples_per_cycle(&sw, &[]), None);
    }

    #[test]
    fn an_axis_with_a_point_off_the_sweep_is_not_located() {
        let (sw, _) = sweep(3, 20);
        let pm = 505.0;
        assert!(sw.locate_axis(&[100.0, 100.5], pm).is_none());
        assert_eq!(sw.locate_axis(&[], pm), Some(Vec::new()));
    }

    #[test]
    fn the_status_strings_are_the_documented_ones() {
        let s: Vec<&str> = Q1Status::ALL.iter().map(|s| s.as_str()).collect();
        assert_eq!(s, ["belonging", "fallback", "uncollapsed", "no_traces"]);
    }
}

/// `quant` end to end with `quant.q1_fragments` on a synthetic sweep.
#[cfg(test)]
mod run_tests {
    use super::*;
    use crate::stages::quant::{run, ChromTable, QuantParams};
    use mumdia_core::config::{Q1FragTolerances, QuantConfig};
    use mumdia_io::table::{write_table, Col, Table};

    const STEP: f64 = 0.7614;
    const CYCLES: u32 = 9;
    const STEPS: u32 = 30;
    /// Elution amplitude per cycle (the identification apex at cycle 4).
    const G: [f64; 9] = [0.0, 1.0, 5.0, 20.0, 40.0, 20.0, 5.0, 1.0, 0.0];

    fn path(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mumdia_q1quant_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_string_lossy().into_owned()
    }

    fn rt_of(c: u32, s: u32) -> f64 {
        100.0 + c as f64 + s as f64 * 0.001345
    }

    fn target(s: u32) -> f64 {
        500.0 + s as f64 * STEP
    }

    fn model() -> Q1FragModel {
        Q1FragModel {
            step_mz: STEP,
            half_width_mz: 2.57,
            edge_width_mz: 4.0,
            offset_terms: Vec::new(),
            tolerances: Q1FragTolerances {
                offset_steps: 1.15,
                centre_steps: 0.69,
                corr2d_min: 0.55,
            },
        }
    }

    struct Fixture {
        scored: String,
        chrom: String,
        psms: String,
        spectra: String,
    }

    /// Two candidates of four fragments on the sweep; in candidate 1 fragment 3 carries
    /// interference and is the only one that does not belong, in candidate 2 fragments 2 and
    /// 3 carry it and do not belong (two belong: fewer than the default three).
    fn fixture(tag: &str) -> Fixture {
        let m = model();
        let names = ["y4", "y5", "y6", "b3"];
        let fmz = [600.31, 713.39, 812.46, 345.18];
        let pred = [1.0f32, 0.8, 0.6, 0.5];
        let cands: [(u32, u32, [f32; 4]); 2] =
            [(1, 12, [1., 1., 1., 2.]), (2, 18, [1., 1., 2., 2.])];
        let (mut c_cid, mut c_name, mut c_mz, mut c_pred, mut c_rt, mut c_int) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut e_pm, mut e_cls) = (vec![], vec![]);
        for &(cid, s_mid, cls) in &cands {
            let pm = target(s_mid);
            e_pm.push(pm);
            e_cls.push(cls.to_vec());
            let row = CandRow {
                precursor_mz: pm,
                charge: 2,
                apex_rt: rt_of(4, s_mid),
                class: cls.to_vec(),
            };
            let fr: Vec<(String, f64)> = names
                .iter()
                .zip(fmz)
                .map(|(n, z)| (n.to_string(), z))
                .collect();
            let cand = cand_model(&m, &row, &fr);
            let grid: Vec<(u32, u32)> = (0..CYCLES)
                .flat_map(|c| (0..STEPS).map(move |s| (c, s)))
                .filter(|&(_, s)| (target(s) - pm).abs() <= 1.9)
                .collect();
            for f in 0..4 {
                c_cid.push(cid);
                c_name.push(names[f].to_string());
                c_mz.push(fmz[f]);
                c_pred.push(pred[f]);
                c_rt.push(
                    grid.iter()
                        .map(|&(c, s)| rt_of(c, s) as f32)
                        .collect::<Vec<_>>(),
                );
                c_int.push(
                    grid.iter()
                        .map(|&(c, s)| {
                            let w = step_weight(&m, &cand, f, target(s));
                            let own = 100.0 * pred[f] as f64 * G[c as usize] * w;
                            let interfered = if cls[f] == 2.0 { 5000.0 } else { 0.0 };
                            (own + interfered) as f32
                        })
                        .collect::<Vec<_>>(),
                );
            }
        }
        let fx = Fixture {
            scored: path(&format!("{tag}_scored.parquet")),
            chrom: path(&format!("{tag}_chrom.parquet")),
            psms: path(&format!("{tag}_psms.parquet")),
            spectra: path(&format!("{tag}_spectra.parquet")),
        };
        write_table(
            &fx.scored,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::U32("base_peptide_id".into(), vec![10, 11]),
                Col::Str("peptidoform".into(), vec!["PEPA".into(), "PEPB".into()]),
                Col::I32("charge".into(), vec![2, 2]),
                Col::Str("label".into(), vec!["target".into(); 2]),
                Col::Str("protein_group".into(), vec!["PG".into(); 2]),
                Col::F64("peptide_q_value".into(), vec![0.0; 2]),
                Col::F64("apex_rt".into(), vec![rt_of(4, 12), rt_of(4, 18)]),
            ],
        )
        .unwrap();
        write_table(
            &fx.chrom,
            vec![
                Col::U32("candidate_id".into(), c_cid),
                Col::Str("frag_name".into(), c_name),
                Col::F64("frag_mz".into(), c_mz),
                Col::F32("predicted_intensity".into(), c_pred),
                Col::ListF32("rt".into(), c_rt),
                Col::ListF32("intensity".into(), c_int),
            ],
        )
        .unwrap();
        write_table(
            &fx.psms,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2]),
                Col::I32("peak_rank".into(), vec![0, 0]),
                Col::F64("apex_rt".into(), vec![rt_of(4, 12), rt_of(4, 18)]),
                Col::F64("precursor_mz".into(), e_pm),
                Col::I32("charge".into(), vec![2, 2]),
                Col::F64("q1f_centre".into(), vec![0.0, 0.0]),
                Col::F64("q1f_width".into(), vec![1.0, 1.0]),
                Col::ListF32("q1f_frag_class".into(), e_cls),
            ],
        )
        .unwrap();
        std::fs::write(
            format!("{}.report.json", fx.psms),
            serde_json::to_string(&serde_json::json!({"params": {"q1_fragments": model()}}))
                .unwrap(),
        )
        .unwrap();
        let (mut si, mut rt, mut tg, mut lo, mut hi, mut cy, mut st) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for c in 0..CYCLES {
            for s in 0..STEPS {
                si.push(c * STEPS + s);
                rt.push(rt_of(c, s));
                tg.push(target(s));
                lo.push(target(s) - 1.9);
                hi.push(target(s) + 1.9);
                cy.push(c);
                st.push(s);
            }
        }
        write_table(
            &fx.spectra,
            vec![
                Col::U32("scan_index".into(), si),
                Col::F64("rt_seconds".into(), rt),
                Col::F64("window_target".into(), tg),
                Col::F64("window_lower".into(), lo),
                Col::F64("window_upper".into(), hi),
                Col::U32("q1_cycle".into(), cy),
                Col::U32("q1_step".into(), st),
            ],
        )
        .unwrap();
        fx
    }

    fn quant(fx: &Fixture, cfg: &QuantConfig, tag: &str) -> (Table, serde_json::Value) {
        let pep = path(&format!("{tag}_pep.parquet"));
        let prot = path(&format!("{tag}_prot.parquet"));
        run(QuantParams {
            psms_scored: &fx.scored,
            chromatograms: &[ChromTable::whole(&fx.chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&prot),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: cfg.reads_q1_sweep().then_some(Q1QuantInputs {
                psms_extracted: Some(&fx.psms),
                spectra_ms2: &fx.spectra,
            }),
        })
        .unwrap();
        let rep: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{pep}.report.json")).unwrap())
                .unwrap();
        (Table::read(&pep).unwrap(), rep)
    }

    /// The quantity is the trapezoid over the cycles of the clean fragments' amplitudes: the
    /// collapse recovers each cycle's amplitude, and the interfered fragment of candidate 1 is
    /// out of the top 3. Candidate 2 has two fragments that belong and keeps all four.
    #[test]
    fn q1_fragments_quantifies_cycle_traces_of_the_fragments_that_belong() {
        let fx = fixture("e2e");
        let cfg = QuantConfig {
            q1_fragments: true,
            ..QuantConfig::default()
        };
        let (t, rep) = quant(&fx, &cfg, "on");
        let q = t.opt_f64("quantity").unwrap();
        let st = t.str("q1_quant").unwrap();
        assert_eq!(st, ["belonging", "fallback"]);
        assert_eq!(rep["schema_version"], 4);
        // Window: the profile centre over cycles 1..=7 (+-3 around the apex cycle 4), the
        // trapezoid of G there with 1 s spacing.
        let trap: f64 = G[1..=7].iter().sum::<f64>() - 0.5 * (G[1] + G[7]);
        let want = 100.0 * (1.0 + 0.8 + 0.6) * trap;
        let got = q[0].unwrap();
        assert!((got - want).abs() < 1e-3 * want, "{got} vs {want}");
        // Candidate 2 keeps its interfered fragment 2 among the top 3: inflated.
        assert!(q[1].unwrap() > 1.5 * want, "{:?}", q[1]);
        let block = &rep["params"]["q1_fragments"];
        assert_eq!(block["candidates"]["belonging"], 1);
        assert_eq!(block["candidates"]["fallback"], 1);
        assert_eq!(block["masked_fragments"], 1);
        // Deterministic.
        let (t2, _) = quant(&fx, &cfg, "on2");
        assert_eq!(t2.opt_f64("quantity").unwrap(), q);
    }

    /// Off, the same tables quantify the interleaved traces as they are, in peptide_quant v2
    /// without the column.
    #[test]
    fn without_the_key_nothing_is_collapsed() {
        let fx = fixture("off");
        let cfg = QuantConfig::default();
        let (t, rep) = quant(&fx, &cfg, "off");
        assert!(t.str("q1_quant").is_err());
        assert_eq!(rep["schema_version"], 2);
        assert!(rep["params"]["q1_fragments"].is_null());
    }

    /// The key without its inputs is refused, naming them.
    #[test]
    fn q1_fragments_needs_its_inputs() {
        let fx = fixture("need");
        let cfg = QuantConfig {
            q1_fragments: true,
            ..QuantConfig::default()
        };
        let err = run(QuantParams {
            psms_scored: &fx.scored,
            chromatograms: &[ChromTable::whole(&fx.chrom)],
            out_peptide: Some(&path("need_pep.parquet")),
            out_protein: Some(&path("need_prot.parquet")),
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
            q1: None,
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("--psms-extracted"), "{err:#}");
    }

    /// `quant.q1_cycle_halfwidth`: the fixed window counts Q1 cycles. On interleaved traces
    /// of five samples a cycle, 2 cycles quantify exactly as `fixed_scan_halfwidth` 10
    /// samples, and the report says what was chosen; under `quant.q1_fragments`, whose traces
    /// hold one value a cycle, 3 cycles are `fixed_scan_halfwidth` 3. Spectra without a sweep
    /// keep `fixed_scan_halfwidth`, and the key without spectra is refused.
    #[test]
    fn the_cycle_window_counts_cycles() {
        let fx = fixture("cyc");
        let q = |t: &Table| t.opt_f64("quantity").unwrap();
        let cyc = QuantConfig {
            q1_cycle_halfwidth: Some(2),
            ..QuantConfig::default()
        };
        let (tc, rep) = quant(&fx, &cyc, "cyc2");
        let samples = QuantConfig {
            fixed_scan_halfwidth: 10,
            ..QuantConfig::default()
        };
        let (ts, reps) = quant(&fx, &samples, "s10");
        assert_eq!(q(&tc), q(&ts));
        let (td, _) = quant(&fx, &QuantConfig::default(), "s3");
        assert_ne!(q(&tc), q(&td), "two cycles are wider than three samples");
        let w = &rep["params"]["q1_cycle_window"];
        assert_eq!(w["applied"], true);
        assert_eq!(w["cycles"], 2);
        assert_eq!(w["samples_per_cycle_median"], 5.0);
        assert_eq!(w["halfwidth_median"], 10.0);
        assert_eq!(w["fixed_scan_halfwidth_kept"], 0);
        assert!(reps["params"]["q1_cycle_window"].is_null());
        assert_eq!(rep["schema_version"], 2, "no column changes with the key");

        // Collapsed traces: one value a cycle, so the key is the half-width itself.
        let q1c = QuantConfig {
            q1_fragments: true,
            q1_cycle_halfwidth: Some(3),
            ..QuantConfig::default()
        };
        let q1s = QuantConfig {
            q1_fragments: true,
            ..QuantConfig::default()
        };
        let (a, repa) = quant(&fx, &q1c, "q1c3");
        let (b, _) = quant(&fx, &q1s, "q1s3");
        assert_eq!(q(&a), q(&b));
        assert_eq!(repa["params"]["q1_cycle_window"]["collapsed"], 2);

        // Spectra that record no sweep: the configured samples apply.
        let plain = path("cyc_plain_spectra.parquet");
        write_table(
            &plain,
            vec![
                Col::U32("scan_index".into(), vec![0, 1]),
                Col::F64("rt_seconds".into(), vec![100.0, 101.0]),
            ],
        )
        .unwrap();
        let pep = path("cyc_plain_pep.parquet");
        run(QuantParams {
            psms_scored: &fx.scored,
            chromatograms: &[ChromTable::whole(&fx.chrom)],
            out_peptide: Some(&pep),
            out_protein: Some(&path("cyc_plain_prot.parquet")),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cyc,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: Some(Q1QuantInputs {
                psms_extracted: None,
                spectra_ms2: &plain,
            }),
        })
        .unwrap();
        assert_eq!(q(&Table::read(&pep).unwrap()), q(&td));
        let rp: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{pep}.report.json")).unwrap())
                .unwrap();
        assert_eq!(rp["params"]["q1_cycle_window"]["applied"], false);

        let err = run(QuantParams {
            psms_scored: &fx.scored,
            chromatograms: &[ChromTable::whole(&fx.chrom)],
            out_peptide: Some(&path("cyc_need_pep.parquet")),
            out_protein: Some(&path("cyc_need_prot.parquet")),
            out_fragment: None,
            out_peak_bounds: None,
            out_quant_fragments: None,
            cfg: &cyc,
            config_hash: "test",
            cross_run: None,
            export_cross_run: false,
            first_pass_ids: None,
            confidence_first_pass_ids: None,
            pattern_fragments: None,
            q1: None,
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("--spectra-ms2"), "{err:#}");
    }

    #[test]
    fn q1_collapse_chunked_matches_dense_collapse_trace_bit_for_bit() {
        let m = model();
        let row = CandRow {
            precursor_mz: target(12),
            charge: 2,
            apex_rt: rt_of(4, 12),
            class: vec![1.0, 1.0, 1.0, 2.0],
        };
        let frags = vec![
            ("y4".to_string(), 600.31),
            ("y5^2".to_string(), 357.20),
            ("y6".to_string(), 812.46),
            ("b3".to_string(), 345.18),
        ];
        let mzs: Vec<f64> = frags.iter().map(|f| f.1).collect();
        let zs: Vec<i32> = frags
            .iter()
            .map(|f| super::super::q1frag::frag_charge_of(&f.0))
            .collect();
        let ones = vec![1.0; frags.len()];
        let c_ref = cand_model(&m, &row, &frags);
        let c_sl = cand_model_slices(&m, &row, &mzs, &zs, &ones);

        let pm = target(12);
        let grid: Vec<(u32, u32)> = (0..CYCLES)
            .flat_map(|c| (0..STEPS).map(move |s| (c, s)))
            .filter(|&(_, s)| (target(s) - pm).abs() <= 1.9)
            .collect();
        let rt: Vec<f32> = grid.iter().map(|&(c, s)| rt_of(c, s) as f32).collect();
        let fx = fixture("chunked_bits");
        let sw = SweepScans::load(&fx.spectra).unwrap();
        let located = sw.locate_axis(&rt, pm).unwrap();
        let crt = collapse_rt(&located, &rt);

        // Include leading zeros, trailing zeros, and -0.0 inside a trimmed trace.
        let mut dense = vec![0.0f32; rt.len()];
        if dense.len() >= 10 {
            dense[3] = -0.0;
            dense[4] = 12.5;
            dense[7] = 44.25;
            let dlen = dense.len();
            dense[dlen - 4] = 3.0;
        }
        let tr = dense.clone();
        // Trim leading/trailing +0.0 exactly as ChromStore does.
        let mut lo = 0usize;
        let mut hi = tr.len();
        while lo < hi && tr[lo].to_bits() == 0 {
            lo += 1;
        }
        while hi > lo && tr[hi - 1].to_bits() == 0 {
            hi -= 1;
        }
        let trimmed = &tr[lo..hi];
        let at = |idx: usize| {
            if idx >= lo && idx < hi {
                trimmed[idx - lo]
            } else {
                0.0
            }
        };
        for f in 0..frags.len() {
            let (ref_rt, ref_it) =
                collapse_trace(&located, &rt, &dense, &|t| step_weight(&m, &c_ref, f, t));
            let mut got_it = Vec::new();
            collapse_intensity_into(&located, at, |t| step_weight(&m, &c_sl, f, t), &mut got_it);
            assert_eq!(
                crt.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_rt.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "rt bits differ for frag {f}"
            );
            assert_eq!(
                got_it.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_it.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "intensity bits differ for frag {f}"
            );
        }

        // End-to-end multi-axis + NO_AXIS + >Q1_COLLAPSE_CHUNK (4100 candidates).
        let n_big = 4100u32;
        let (mut s_cid, mut s_base, mut s_pf, mut s_z, mut s_lbl, mut s_pg, mut s_q, mut s_ax) = (
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        let (mut c_cid, mut c_nm, mut c_mz, mut c_pr, mut c_rt, mut c_it) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut e_cid, mut e_rk, mut e_ax, mut e_pm, mut e_z, mut e_c, mut e_w, mut e_cls) = (
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        let rt_alt: Vec<f32> = rt.iter().step_by(2).copied().collect();
        let grid_alt: Vec<(u32, u32)> = grid.iter().step_by(2).copied().collect();
        for ci in 0..n_big {
            let cid = ci + 1;
            let is_multi = ci == 0 || ci == 4097;
            let has_no_axis = ci == 1 || ci == 4096;
            let cls = vec![1.0f32, 1.0, 1.0, 2.0];
            s_cid.push(cid);
            s_base.push(cid);
            s_pf.push(format!("P{cid}"));
            s_z.push(2);
            s_lbl.push("target".to_string());
            s_pg.push("PG".to_string());
            s_q.push(0.0);
            s_ax.push(rt_of(4, 12));
            e_cid.push(cid);
            e_rk.push(0);
            e_ax.push(rt_of(4, 12));
            e_pm.push(pm);
            e_z.push(2);
            e_c.push(0.0);
            e_w.push(1.0);
            e_cls.push(cls);
            for (f, frag) in frags.iter().enumerate().take(4) {
                c_cid.push(cid);
                c_nm.push(frag.0.clone());
                c_mz.push(frag.1);
                c_pr.push(1.0f32 - 0.1 * f as f32);
                if has_no_axis && f == 2 {
                    c_rt.push(Vec::new());
                    c_it.push(Vec::new());
                } else if is_multi && f == 3 {
                    c_rt.push(rt_alt.clone());
                    c_it.push(
                        grid_alt
                            .iter()
                            .map(|&(c, s)| {
                                (50.0 * G[c as usize] * step_weight(&m, &c_ref, f, target(s)))
                                    as f32
                            })
                            .collect(),
                    );
                } else {
                    c_rt.push(rt.clone());
                    c_it.push(
                        grid.iter()
                            .map(|&(c, s)| {
                                (100.0 * G[c as usize] * step_weight(&m, &c_ref, f, target(s)))
                                    as f32
                            })
                            .collect(),
                    );
                }
            }
        }
        let scored = path("big_q1_scored.parquet");
        let chrom = path("big_q1_chrom.parquet");
        let psms = path("big_q1_psms.parquet");
        write_table(
            &scored,
            vec![
                Col::U32("candidate_id".into(), s_cid),
                Col::U32("base_peptide_id".into(), s_base),
                Col::Str("peptidoform".into(), s_pf),
                Col::I32("charge".into(), s_z),
                Col::Str("label".into(), s_lbl),
                Col::Str("protein_group".into(), s_pg),
                Col::F64("peptide_q_value".into(), s_q),
                Col::F64("apex_rt".into(), s_ax),
            ],
        )
        .unwrap();
        write_table(
            &chrom,
            vec![
                Col::U32("candidate_id".into(), c_cid),
                Col::Str("frag_name".into(), c_nm),
                Col::F64("frag_mz".into(), c_mz),
                Col::F32("predicted_intensity".into(), c_pr),
                Col::ListF32("rt".into(), c_rt),
                Col::ListF32("intensity".into(), c_it),
            ],
        )
        .unwrap();
        write_table(
            &psms,
            vec![
                Col::U32("candidate_id".into(), e_cid),
                Col::I32("peak_rank".into(), e_rk),
                Col::F64("apex_rt".into(), e_ax),
                Col::F64("precursor_mz".into(), e_pm),
                Col::I32("charge".into(), e_z),
                Col::F64("q1f_centre".into(), e_c),
                Col::F64("q1f_width".into(), e_w),
                Col::ListF32("q1f_frag_class".into(), e_cls),
            ],
        )
        .unwrap();
        std::fs::write(
            format!("{psms}.report.json"),
            serde_json::to_string(&serde_json::json!({"params": {"q1_fragments": model()}}))
                .unwrap(),
        )
        .unwrap();
        let big_fx = Fixture {
            scored,
            chrom,
            psms,
            spectra: fx.spectra,
        };
        let cfg = QuantConfig {
            q1_fragments: true,
            ..QuantConfig::default()
        };
        let (t, rep) = quant(&big_fx, &cfg, "big_q1_out");
        assert_eq!(t.nrows, n_big as usize);
        assert_eq!(
            rep["params"]["q1_fragments"]["candidates"]["belonging"],
            n_big
        );
        assert_eq!(
            rep["params"]["q1_fragments"]["candidates"]["uncollapsed_off_sweep"],
            0
        );
        // Candidates 0 and 4097 share identical inputs across chunk boundary.
        let qs = t.opt_f64("quantity").unwrap();
        assert_eq!(qs[0].unwrap().to_bits(), qs[4097].unwrap().to_bits());
        assert_eq!(qs[1].unwrap().to_bits(), qs[4096].unwrap().to_bits());
    }

    #[test]
    fn q1_load_rows_indexed_prunes_row_groups_and_matches_full_scan() {
        let p = path("q1_idx_psms.parquet");
        let mut w = mumdia_io::table::TableWriter::new(&p).with_row_group_rows(3);
        let cids = vec![1u32, 1, 5, 10, 10, 20, 30, 30, 40];
        let ranks = vec![0i32, 1, 0, 0, 0, 2, 0, 1, 0];
        let pmz: Vec<f64> = (0..cids.len()).map(|i| 500.0 + i as f64).collect();
        let zs = vec![2i32; cids.len()];
        let apex: Vec<f64> = (0..cids.len()).map(|i| 100.0 + i as f64).collect();
        let cls: Vec<Vec<f32>> = (0..cids.len()).map(|i| vec![1.0, i as f32]).collect();
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cids),
            Col::I32("peak_rank".into(), ranks),
            Col::F64("precursor_mz".into(), pmz),
            Col::I32("charge".into(), zs),
            Col::F64("apex_rt".into(), apex),
            Col::ListF32("q1f_frag_class".into(), cls),
        ])
        .unwrap();
        w.close().unwrap();

        let want_cids = vec![1u32, 7, 10, 20, 30, 99];
        let want_ranks = vec![1i32, 0, 0, 2, 5, 0];
        let wanted_map: HashMap<u32, i32> = want_cids
            .iter()
            .copied()
            .zip(want_ranks.iter().copied())
            .collect();
        let expected = load_rows(&p, &wanted_map).unwrap();
        let got = load_rows_indexed(&p, &want_cids, &want_ranks).unwrap();
        assert_eq!(got.len(), want_cids.len());
        for (ci, &c) in want_cids.iter().enumerate() {
            assert_eq!(got[ci].as_ref(), expected.get(&c), "cid {c}");
        }
        // Duplicate (cid=10, rank=0): last row wins (index 4, precursor_mz = 504.0).
        assert_eq!(got[2].as_ref().unwrap().precursor_mz, 504.0);
        // Non-zero selected_peak_rank (cid=1, rank=1 -> index 1, precursor_mz = 501.0).
        assert_eq!(got[0].as_ref().unwrap().precursor_mz, 501.0);
        assert_eq!(got[3].as_ref().unwrap().precursor_mz, 505.0);
        assert!(got[4].is_none());
        assert!(got[5].is_none());
    }

    #[test]
    fn q1_cycle_window_reuses_sweep_when_some_uncollapsed_and_skips_when_all_collapsed() {
        let fx = fixture("cyc_reuse");
        let cfg = QuantConfig {
            q1_fragments: true,
            q1_cycle_halfwidth: Some(2),
            ..QuantConfig::default()
        };
        // (a) All candidates collapsed (`kept == 0`).
        let (ta, repa) = quant(&fx, &cfg, "cyc_reuse_all");
        let wa = &repa["params"]["q1_cycle_window"];
        assert_eq!(wa["applied"], true);
        assert_eq!(wa["candidates"], 2);
        assert_eq!(wa["collapsed"], 2);
        assert_eq!(wa["measured"], 0);
        assert_eq!(wa["fixed_scan_halfwidth_kept"], 0);
        assert!(wa["samples_per_cycle_median"].is_null());
        assert_eq!(wa["halfwidth_min"], 2.0);
        assert_eq!(wa["halfwidth_median"], 2.0);
        assert_eq!(wa["halfwidth_max"], 2.0);
        assert_eq!(ta.str("q1_quant").unwrap(), ["belonging", "fallback"]);

        // (b) Drop candidate 2 from psms_extracted so 1 candidate is uncollapsed (`kept == 1`).
        let psms_one = path("cyc_reuse_one_psms.parquet");
        write_table(
            &psms_one,
            vec![
                Col::U32("candidate_id".into(), vec![1]),
                Col::I32("peak_rank".into(), vec![0]),
                Col::F64("apex_rt".into(), vec![rt_of(4, 12)]),
                Col::F64("precursor_mz".into(), vec![target(12)]),
                Col::I32("charge".into(), vec![2]),
                Col::F64("q1f_centre".into(), vec![0.0]),
                Col::F64("q1f_width".into(), vec![1.0]),
                Col::ListF32("q1f_frag_class".into(), vec![vec![1.0, 1.0, 1.0, 2.0]]),
            ],
        )
        .unwrap();
        std::fs::write(
            format!("{psms_one}.report.json"),
            serde_json::to_string(&serde_json::json!({"params": {"q1_fragments": model()}}))
                .unwrap(),
        )
        .unwrap();
        let fx_one = Fixture {
            scored: fx.scored,
            chrom: fx.chrom,
            psms: psms_one,
            spectra: fx.spectra,
        };
        let (tb, repb) = quant(&fx_one, &cfg, "cyc_reuse_one");
        let wb = &repb["params"]["q1_cycle_window"];
        assert_eq!(wb["applied"], true);
        assert_eq!(wb["collapsed"], 1);
        assert_eq!(wb["measured"], 1);
        assert_eq!(wb["samples_per_cycle_median"], 5.0);
        assert_eq!(wb["halfwidth_min"], 2.0);
        assert_eq!(wb["halfwidth_max"], 10.0);
        assert_eq!(tb.str("q1_quant").unwrap(), ["belonging", "uncollapsed"]);
        // Candidate 1 is identical in both runs.
        assert_eq!(
            tb.opt_f64("quantity").unwrap()[0].unwrap().to_bits(),
            ta.opt_f64("quantity").unwrap()[0].unwrap().to_bits()
        );
    }

    #[test]
    fn q1_fragments_missing_frag_mz_fails_before_collapse() {
        let fx = fixture("no_fmz");
        let bad_chrom = path("no_fmz_chrom.parquet");
        let t = TableFile::open(&fx.chrom).unwrap();
        let rt = t.list_f32("rt").unwrap();
        let it = t.list_f32("intensity").unwrap();
        write_table(
            &bad_chrom,
            vec![
                Col::U32("candidate_id".into(), t.u32("candidate_id").unwrap()),
                Col::Str("frag_name".into(), t.str("frag_name").unwrap()),
                Col::F32(
                    "predicted_intensity".into(),
                    t.f32("predicted_intensity").unwrap(),
                ),
                Col::ListF32("rt".into(), rt),
                Col::ListF32("intensity".into(), it),
            ],
        )
        .unwrap();
        let cfg = QuantConfig {
            q1_fragments: true,
            ..QuantConfig::default()
        };
        let err = run(QuantParams {
            psms_scored: &fx.scored,
            chromatograms: &[ChromTable::whole(&bad_chrom)],
            out_peptide: Some(&path("no_fmz_pep.parquet")),
            out_protein: Some(&path("no_fmz_prot.parquet")),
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
            q1: Some(Q1QuantInputs {
                psms_extracted: Some(&fx.psms),
                spectra_ms2: &fx.spectra,
            }),
        })
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("has no frag_mz column"),
            "{err:#}"
        );
    }

    #[test]
    fn sweep_scans_try_load_matches_unsorted_and_presorted_spectra() {
        let fx = fixture("sweep_sort");
        let sorted = SweepScans::try_load(&fx.spectra).unwrap().unwrap();
        let t = TableFile::open(&fx.spectra).unwrap();
        let n = t.nrows;
        let si = t.u32("scan_index").unwrap();
        let rt = t.f64("rt_seconds").unwrap();
        let tg = t.f64("window_target").unwrap();
        let lo = t.f64("window_lower").unwrap();
        let hi = t.f64("window_upper").unwrap();
        let cy = t.u32("q1_cycle").unwrap();
        let st = t.u32("q1_step").unwrap();
        let perm: Vec<usize> = (0..n).rev().collect();
        let shuffled = path("sweep_sort_shuffled.parquet");
        write_table(
            &shuffled,
            vec![
                Col::U32("scan_index".into(), perm.iter().map(|&i| si[i]).collect()),
                Col::F64("rt_seconds".into(), perm.iter().map(|&i| rt[i]).collect()),
                Col::F64(
                    "window_target".into(),
                    perm.iter().map(|&i| tg[i]).collect(),
                ),
                Col::F64("window_lower".into(), perm.iter().map(|&i| lo[i]).collect()),
                Col::F64("window_upper".into(), perm.iter().map(|&i| hi[i]).collect()),
                Col::U32("q1_cycle".into(), perm.iter().map(|&i| cy[i]).collect()),
                Col::U32("q1_step".into(), perm.iter().map(|&i| st[i]).collect()),
            ],
        )
        .unwrap();
        let unsorted = SweepScans::try_load(&shuffled).unwrap().unwrap();
        assert_eq!(sorted.rt, unsorted.rt);
        assert_eq!(sorted.cycle, unsorted.cycle);
        assert_eq!(sorted.target, unsorted.target);
        assert_eq!(sorted.lower, unsorted.lower);
        assert_eq!(sorted.upper, unsorted.upper);
        assert_eq!(sorted.tol.to_bits(), unsorted.tol.to_bits());
    }
}
