//! Stage G `mumdia quant` (docs/12_quant_lfq_align_mbr_report_audit.md): quantify
//! identified peptidoforms and roll up to protein groups. Integrate each fragment
//! chromatogram over the candidate's window by the trapezoidal rule, turn the fragments
//! into a per-run peptidoform quantity under `quant.fragment_selection`, then roll up to
//! protein groups. The file also holds the chromatogram reader this stage uses and the
//! cross-run step of `run-experiment` ([`fit_cross_run`]); the cross-run MaxLFQ matrix and
//! its size factors (`quant-lfq`) are in [`crate::quant_lfq`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{anyhow, Context as _, Result};
use arrow::array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{
    BaselineSource, FragmentSelection, PatternSource, QuantConfig, QuantQColumn, RollupMethod,
    WindowCentre,
};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    column_names, write_table, write_table_chunked_hashed, write_table_hashed, Col, ListF32,
    StrBatch, StrInterner, TableFile,
};

use super::q1quant::{self, Q1QuantInputs, Q1Status};
use super::quant_pattern::{
    self, pack_cid_fid, ElutionKernel, FastMap, FastSet, PatternFit, PatternInput, PatternQuantity,
};
use crate::chromatograms::{Decoder, Layout, TraceCols};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

/// One chromatogram table quant reads, with the candidates whose rows it skips there.
///
/// A run's chromatograms are one table, or, for a grouped run that did not pool them
/// (`groups.pool_chromatograms = false`), its bands' tables in band order. Where two bands
/// overlap, a candidate was extracted in both and the pool's overlap dedup gave it to one:
/// `drop` then holds, for the other band, the candidates whose rows the pooled table would
/// not have held. Read in order with those rows skipped, the tables give exactly the rows
/// of the pooled table in its order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChromTable {
    pub path: String,
    /// Candidate ids whose rows in this table are not read, ascending.
    pub drop: Vec<u32>,
}

impl ChromTable {
    /// The whole of one table.
    pub fn whole(path: &str) -> ChromTable {
        ChromTable {
            path: path.to_string(),
            drop: Vec::new(),
        }
    }
}

pub struct QuantParams<'a> {
    pub psms_scored: &'a str,
    /// The run's chromatogram tables, in row order: one, or a grouped run's band tables
    /// (see [`ChromTable`]).
    pub chromatograms: &'a [ChromTable],
    /// The peptide and protein-group tables. `None` computes them without writing, hashing
    /// or reporting them: the export passes of the cross-run step, which keep only
    /// `out_fragment`.
    pub out_peptide: Option<&'a str>,
    pub out_protein: Option<&'a str>,
    /// Optional per-fragment area export (for ion-level directLFQ across runs).
    pub out_fragment: Option<&'a str>,
    /// Optional per-candidate peak-window diagnostic (candidate_id, lo_rt, hi_rt,
    /// width_s). Emitted only when `bound_peak` is on; a diagnostic of the
    /// integration windows, not part of the quant contract.
    pub out_peak_bounds: Option<&'a str>,
    /// Optional account of the fragments behind every quantity
    /// ([`artifact::QUANT_FRAGMENTS`]): per fragment of each candidate the quant reached,
    /// its area, whether the rule selected it, its weight, its rank and the background
    /// subtracted from it. `run` and `run-experiment` set it under
    /// `quant.fragment_detail`. `None` computes none of it, and every other output is the
    /// same either way.
    pub out_quant_fragments: Option<&'a str>,
    pub cfg: &'a QuantConfig,
    pub config_hash: &'a str,
    /// The cross-run fit ([`fit_cross_run`]) that the second pass of the cross-run step
    /// applies. `None` is the per-run quant.
    pub cross_run: Option<&'a CrossRunFit>,
    /// Write the cross-run export into `out_fragment`: `fragment_quant` v5, with the
    /// zero-area rows and the columns [`fit_cross_run`] reads (`apex_corr`, `flank_mean`,
    /// `flank_mean_h3`..`flank_mean_h7`, `peak_hwhm`). Set by the first pass of the
    /// cross-run step, or by `quant --export-cross-run`. Never derived from the
    /// configuration, so a quant that does not ask for it writes `fragment_quant` v1.
    pub export_cross_run: bool,
    /// The candidates of `psms_scored` that had a first-pass identification in this run,
    /// set by `run-experiment` after a second pass under `mbr.first_pass_flag`
    /// ([`first_pass_ids_of_run`]). `Some` adds the Boolean column `first_pass_id` to
    /// `peptide_quant` and writes it as v3 ([`artifact::peptide_quant`]); `None` writes v2,
    /// byte for byte.
    pub first_pass_ids: Option<&'a BTreeSet<u32>>,
    /// First-pass candidate ids for this run passed solely for `quant.quant_confidence`'s
    /// Bayesian MBR power gate (`c^1.60` on second-pass-only cells), without adding the
    /// `first_pass_id` column to `peptide_quant`. Ignored when `first_pass_ids` is `Some`.
    pub confidence_first_pass_ids: Option<&'a BTreeSet<u32>>,
    /// `quant.pattern_source` = `predicted` or `blend`: a library fragments table whose
    /// `predicted_intensity` replaces, or is blended with, each chromatogram row's
    /// (`apply_pattern_source`). `run-experiment` passes the second pass's
    /// `lib_fragments_predicted.parquet`; `mumdia quant` takes `--pattern-fragments`. Refused
    /// under `extracted`; without it the key reads the chromatogram table's own intensity.
    pub pattern_fragments: Option<&'a str>,
    /// `quant.q1_fragments`: the run's psms_extracted and spectra_ms2, which the collapse to
    /// cycle traces and the fragment decisions are read from ([`q1quant`]). Needed with the
    /// key on, read only then.
    pub q1: Option<Q1QuantInputs<'a>>,
}

/// The `peptide_quant` v3 column that says whether the row's precursor had a first-pass
/// identification in its run (`mbr.first_pass_flag`).
pub const FIRST_PASS_ID: &str = "first_pass_id";
/// The `peptide_quant` v5 nullable Float64 column carrying the per-cell quantification
/// confidence score in `(0, 1]` (`quant.quant_confidence`).
pub const QUANT_CONFIDENCE: &str = "quant_confidence";

/// The candidate ids of a second-pass run whose precursor the first pass identified in the
/// same run: every id `c` of the empirical library whose entry `entry_of[c]` is in
/// `accepted_for_run` (sorted ascending, deduplicated first-pass candidate ids at
/// `run_psm_q <= mbr.q_anchor`, targets only). A decoy row maps to its paired target's
/// entry, so it can be in the set too; quant reads target rows only, so that never reaches
/// a quantity.
pub fn first_pass_ids_of_run(entry_of: &[u32], accepted_for_run: &[u32]) -> BTreeSet<u32> {
    entry_of
        .iter()
        .enumerate()
        .filter(|(_, &e)| accepted_for_run.binary_search(&e).is_ok())
        .map(|(c, _)| c as u32)
        .collect()
}

/// One value per `(candidate, fragment name)`, fitted over every run of an experiment,
/// stored in a compact interned CSR with sorted names for deterministic `Debug`/`PartialEq`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FragmentLevels {
    names: Vec<String>,
    name_to_id: BTreeMap<String, u16>,
    cids: Vec<u32>,
    cand_off: Vec<u32>,
    frag_id: Vec<u16>,
    value: Vec<f64>,
}

impl FragmentLevels {
    pub fn len(&self) -> usize {
        self.cids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cids.is_empty()
    }

    pub fn frag_id_of(&self, name: &str) -> Option<u16> {
        self.name_to_id.get(name).copied()
    }

    pub fn candidate_slice(&self, cid: u32) -> Option<(&[u16], &[f64])> {
        let ci = self.cids.binary_search(&cid).ok()?;
        let (lo, hi) = (self.cand_off[ci] as usize, self.cand_off[ci + 1] as usize);
        Some((&self.frag_id[lo..hi], &self.value[lo..hi]))
    }

    pub fn get(&self, cid: u32, name: &str) -> Option<f64> {
        let fid = self.frag_id_of(name)?;
        let slice = self.candidate_slice(cid)?;
        lookup_level(slice, fid)
    }

    #[cfg(test)]
    pub(crate) fn from_nested(map: BTreeMap<u32, BTreeMap<String, f64>>) -> Self {
        let mut distinct: BTreeSet<String> = BTreeSet::new();
        for frags in map.values() {
            for k in frags.keys() {
                distinct.insert(k.clone());
            }
        }
        let names: Vec<String> = distinct.into_iter().collect();
        let name_to_id: BTreeMap<String, u16> = names
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    s.clone(),
                    u16::try_from(i).expect("fragment names fit in u16"),
                )
            })
            .collect();
        let mut cids = Vec::with_capacity(map.len());
        let mut cand_off = Vec::with_capacity(map.len() + 1);
        cand_off.push(0);
        let mut frag_id = Vec::new();
        let mut value = Vec::new();
        for (c, frags) in map {
            cids.push(c);
            for (nm, v) in frags {
                frag_id.push(name_to_id[&nm]);
                value.push(v);
            }
            cand_off.push(u32::try_from(frag_id.len()).expect("fragment levels fit in u32"));
        }
        Self {
            names,
            name_to_id,
            cids,
            cand_off,
            frag_id,
            value,
        }
    }

    #[cfg(test)]
    pub(crate) fn candidate_map(&self, cid: u32) -> Option<BTreeMap<&str, f64>> {
        let (fids, vals) = self.candidate_slice(cid)?;
        Some(
            fids.iter()
                .zip(vals)
                .map(|(&fid, &v)| (self.names[fid as usize].as_str(), v))
                .collect(),
        )
    }
}

#[inline]
fn lookup_level(slice: (&[u16], &[f64]), fid: u16) -> Option<f64> {
    slice.0.binary_search(&fid).ok().map(|i| slice.1[i])
}

/// Compact sorted per-candidate fixed-window scan halfwidths (`CROSS_RUN_HALFWIDTH_MIN..=MAX`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CandidateHalfwidths {
    cids: Vec<u32>,
    vals: Vec<u8>,
}

impl CandidateHalfwidths {
    pub fn len(&self) -> usize {
        self.cids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cids.is_empty()
    }

    pub fn get(&self, cid: u32) -> Option<usize> {
        self.cids
            .binary_search(&cid)
            .ok()
            .map(|i| self.vals[i] as usize)
    }
}

/// The cross-run fit applied in the second pass of the cross-run step
/// ([`QuantConfig::needs_cross_run_fit`]). Each part is `Some` exactly when its key asks
/// for it.
#[derive(Debug, Default)]
pub struct CrossRunFit {
    /// `fragment_selection = cross_run`: the quantity is `sum(weight x area)`.
    pub weights: Option<FragmentLevels>,
    /// `baseline_source = experiment`: subtracted from every fixed-window sample in place
    /// of the per-run flank quantile.
    pub background: Option<FragmentLevels>,
    /// `fixed_scan_halfwidth_scale > 0`: the candidate's fixed-window scan halfwidth, in
    /// place of `fixed_scan_halfwidth`.
    pub halfwidth: Option<CandidateHalfwidths>,
    /// `fragment_selection = pattern_fit` or `pattern_profile`: the dispersion and the
    /// observed fragments ([`quant_pattern::fit_pattern`]). `None` also when the rule was
    /// asked for and `phi` could not be estimated, which falls back to `predicted`.
    pub pattern: Option<PatternFit>,
    /// `baseline_subtract = "auto"` under a pattern rule: the decision, from the share of
    /// exactly-zero flank samples of every run. `background` is `Some` when it applied.
    pub baseline_auto: Option<BaselineAuto>,
}

/// The decision of `quant.baseline_subtract = "auto"` ([`fit_cross_run`]): the experiment
/// background is subtracted when the median over the runs of the share of exactly-zero flank
/// samples is below `quant.baseline_auto_zero_share`.
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineAuto {
    /// Per first-pass table, in run order: its `flank_zero_share`, `None` where its report
    /// carries none.
    pub shares: Vec<Option<f64>>,
    /// The median of the known shares; `None` without any.
    pub median: Option<f64>,
    /// `quant.baseline_auto_zero_share`.
    pub threshold: f64,
    /// Whether the experiment background is subtracted.
    pub applied: bool,
}

impl BaselineAuto {
    /// Decide from the shares of the runs, in run order.
    pub fn decide(shares: Vec<Option<f64>>, threshold: f64) -> BaselineAuto {
        let mut known: Vec<f64> = shares
            .iter()
            .flatten()
            .copied()
            .filter(|x| x.is_finite())
            .collect();
        let median = (!known.is_empty()).then(|| crate::stats::median_or(&mut known, 0.0));
        BaselineAuto {
            applied: median.is_some_and(|m| m < threshold),
            shares,
            median,
            threshold,
        }
    }

    /// The record written to the quant reports and the experiment manifest.
    pub fn to_json(&self) -> serde_json::Value {
        json!({
            "applied": self.applied,
            "experiment_flank_zero_share": self.median,
            "threshold": self.threshold,
            "run_flank_zero_shares": self.shares,
        })
    }
}

/// The `flank_zero_share` a first-pass table's report records ([`run_hashed`] under the
/// cross-run export), `None` when the report or the value is missing.
pub fn flank_zero_share_of(fragment_table: &str) -> Option<f64> {
    let v: serde_json::Value =
        mumdia_io::json::read_json(&format!("{fragment_table}.report.json")).ok()?;
    v.get("params")?.get("flank_zero_share")?.as_f64()
}

/// Exactly-zero and finite samples among the `flank` samples either side of `[lo, hi)`: the
/// counts behind a fragment's share of exactly-zero flank samples, which
/// `quant.baseline_subtract = "auto"` reads. Centroided Orbitrap traces hold exact zeros
/// wherever the fragment was not detected; traces with an additive floor do not.
fn flank_zero_counts_trimmed(
    inten: TrimmedTrace<'_>,
    lo: usize,
    hi: usize,
    flank: usize,
) -> (u16, u16) {
    let (mut z, mut n) = (0u16, 0u16);
    fn add_zeros(z: &mut u16, n: &mut u16, cnt: usize) {
        let add = cnt.min(u16::MAX as usize) as u16;
        *n = n.saturating_add(add);
        *z = z.saturating_add(add);
    }
    let mut visit_range = |rlo: usize, rhi: usize| {
        if rlo >= rhi {
            return;
        }
        if inten.vals.is_empty() || rhi <= inten.offset || rlo >= inten.offset + inten.vals.len() {
            add_zeros(&mut z, &mut n, rhi - rlo);
            return;
        }
        let ov_lo = rlo.max(inten.offset);
        let ov_hi = rhi.min(inten.offset + inten.vals.len());
        if ov_lo > rlo {
            add_zeros(&mut z, &mut n, ov_lo - rlo);
        }
        for &x in &inten.vals[ov_lo - inten.offset..ov_hi - inten.offset] {
            if x.is_finite() {
                n = n.saturating_add(1);
                if x == 0.0 {
                    z = z.saturating_add(1);
                }
            }
        }
        if rhi > ov_hi {
            add_zeros(&mut z, &mut n, rhi - ov_hi);
        }
    };
    visit_range(lo.saturating_sub(flank), lo);
    visit_range(hi, (hi + flank).min(inten.len()));
    (z, n)
}

#[cfg(test)]
fn flank_zero_counts(inten: &[f32], lo: usize, hi: usize, flank: usize) -> (u16, u16) {
    flank_zero_counts_trimmed(TrimmedTrace::from_dense(inten), lo, hi, flank)
}

/// Smallest scan halfwidth `fixed_scan_halfwidth_scale` chooses. The export carries the
/// flank mean beyond every halfwidth from this to [`CROSS_RUN_HALFWIDTH_MAX`], so the fit
/// can pool the flank of whichever it chooses.
pub const CROSS_RUN_HALFWIDTH_MIN: usize = 3;
/// Largest scan halfwidth `fixed_scan_halfwidth_scale` chooses: the range the width was
/// measured over on diaPASEF.
pub const CROSS_RUN_HALFWIDTH_MAX: usize = 7;
/// Number of halfwidths in `CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX`.
/// `quant.trace_tol_min_snr`: the weak candidates' scale of the constant term of the
/// pattern fit's noise variance (`(0.5 phi)^2` for `phi^2`).
const WEAK_FLOOR: f64 = 0.5;
const CROSS_RUN_HALFWIDTHS: usize = CROSS_RUN_HALFWIDTH_MAX - CROSS_RUN_HALFWIDTH_MIN + 1;

/// Half width at half maximum, in scans, of a trace sampled at the scans
/// `-CROSS_RUN_HALFWIDTH_MAX..=CROSS_RUN_HALFWIDTH_MAX` around the apex
/// (`s[CROSS_RUN_HALFWIDTH_MAX]` is the apex sample). Each side runs from the apex to the
/// first sample below half the apex value, interpolated linearly; a side that never falls
/// below counts its number of samples, the apex included. The mean of the two sides.
fn peak_hwhm(s: &[f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1]) -> f64 {
    let half = s[CROSS_RUN_HALFWIDTH_MAX] / 2.0;
    let side = |m: &[f64]| -> f64 {
        match m.iter().position(|&v| v < half) {
            None => m.len() as f64,
            Some(k) => {
                let kk = k.clamp(1, m.len() - 1);
                let (y0, y1) = (m[kk - 1], m[kk]);
                let frac = if y0 > y1 {
                    (y0 - half) / (y0 - y1).max(1e-12)
                } else {
                    0.0
                };
                k as f64 - 1.0 + frac
            }
        }
    };
    let right = &s[CROSS_RUN_HALFWIDTH_MAX..];
    let mut left = [0.0f64; CROSS_RUN_HALFWIDTH_MAX + 1];
    for (dst, &src) in left
        .iter_mut()
        .zip(s[..=CROSS_RUN_HALFWIDTH_MAX].iter().rev())
    {
        *dst = src;
    }
    (side(right) + side(&left)) / 2.0
}

/// Interned fragment names. A chromatogram table has tens of millions of rows and only a
/// few dozen distinct fragment names (`y1`..`y30`, `b1`..), so a row carries a `u16` name id
/// and each string is stored once instead of the `String` per row this stage used to keep.
#[derive(Default)]
struct NameTab {
    ids: HashMap<String, u16>,
    names: Vec<String>,
}

impl NameTab {
    fn intern(&mut self, s: &str) -> Result<u16> {
        if let Some(&i) = self.ids.get(s) {
            return Ok(i);
        }
        let i = u16::try_from(self.names.len()).map_err(|_| {
            anyhow!(
                "chromatogram table has more than {} distinct fragment names",
                u16::MAX
            )
        })?;
        self.names.push(s.to_string());
        self.ids.insert(s.to_string(), i);
        Ok(i)
    }

    fn get(&self, id: u16) -> &str {
        &self.names[id as usize]
    }
}

/// Trim leading and trailing `+0.0` (exact bit pattern `0`, preserving `-0.0` and `NaN`).
#[inline]
fn trim_zero_margins(vals: &[f32], base_offset: u32) -> (u32, &[f32]) {
    let mut lo = 0usize;
    let mut hi = vals.len();
    while lo < hi && vals[lo].to_bits() == 0 {
        lo += 1;
    }
    while hi > lo && vals[hi - 1].to_bits() == 0 {
        hi -= 1;
    }
    if lo == hi {
        (0, &[])
    } else {
        (base_offset + lo as u32, &vals[lo..hi])
    }
}

/// Zero-copy view of one canonically trimmed chromatogram intensity trace.
#[derive(Clone, Copy, Debug)]
struct TrimmedTrace<'a> {
    vals: &'a [f32],
    offset: usize,
    len: usize,
}

impl<'a> TrimmedTrace<'a> {
    #[cfg(test)]
    fn from_dense(dense: &'a [f32]) -> TrimmedTrace<'a> {
        let (off, vals) = trim_zero_margins(dense, 0);
        TrimmedTrace {
            vals,
            offset: off as usize,
            len: dense.len(),
        }
    }

    #[inline]
    fn len(self) -> usize {
        self.len
    }

    #[inline]
    fn at(self, idx: usize) -> f32 {
        if idx >= self.offset && idx - self.offset < self.vals.len() {
            self.vals[idx - self.offset]
        } else {
            0.0
        }
    }

    #[inline]
    fn get(self, idx: usize) -> Option<f32> {
        (idx < self.len).then(|| self.at(idx))
    }

    #[inline]
    fn slice(self, lo: usize, hi: usize) -> TrimmedTrace<'a> {
        debug_assert!(lo <= hi && hi <= self.len);
        let sub_len = hi - lo;
        if self.vals.is_empty() || hi <= self.offset || lo >= self.offset + self.vals.len() {
            return TrimmedTrace {
                vals: &[],
                offset: 0,
                len: sub_len,
            };
        }
        let ov_lo = lo.max(self.offset);
        let ov_hi = hi.min(self.offset + self.vals.len());
        TrimmedTrace {
            vals: &self.vals[ov_lo - self.offset..ov_hi - self.offset],
            offset: ov_lo - lo,
            len: sub_len,
        }
    }

    fn copy_range_into(self, lo: usize, hi: usize, out: &mut Vec<f32>) {
        debug_assert!(lo <= hi && hi <= self.len);
        let sub_len = hi - lo;
        out.clear();
        out.resize(sub_len, 0.0);
        if self.vals.is_empty() || hi <= self.offset || lo >= self.offset + self.vals.len() {
            return;
        }
        let ov_lo = lo.max(self.offset);
        let ov_hi = hi.min(self.offset + self.vals.len());
        out[ov_lo - lo..ov_hi - lo]
            .copy_from_slice(&self.vals[ov_lo - self.offset..ov_hi - self.offset]);
    }

    #[cfg(test)]
    fn to_dense(self) -> Vec<f32> {
        let mut out = Vec::new();
        self.copy_range_into(0, self.len, &mut out);
        out
    }
}

fn extend_trimmed_range(out: &mut Vec<f32>, tr: TrimmedTrace<'_>, lo: usize, hi: usize) {
    let base = out.len();
    let sub_len = hi - lo;
    out.resize(base + sub_len, 0.0);
    if tr.vals.is_empty() || hi <= tr.offset || lo >= tr.offset + tr.vals.len() {
        return;
    }
    let ov_lo = lo.max(tr.offset);
    let ov_hi = hi.min(tr.offset + tr.vals.len());
    out[base + (ov_lo - lo)..base + (ov_hi - lo)]
        .copy_from_slice(&tr.vals[ov_lo - tr.offset..ov_hi - tr.offset]);
}

/// Marker for a row with no RT axis at all: extract emits an empty trace, not a
/// zero-filled one, for a predicted fragment that was never observed.
const NO_AXIS: u32 = u32::MAX;

/// A string column at some rows as one buffer plus per-value offsets, from
/// [`TableFile::str_flat_rows`].
///
/// `TableFile::str` returns a `String` per row: a 24-byte spine plus its own heap block.
/// On the six-run HYE scored table (879,027 rows) `peptidoform` and `protein_group`
/// together are 1.76 million live allocations and 42 MB of spine to carry 31 MB of text,
/// held for the whole stage, and both are read per row but cloned only for the few
/// percent of rows that become output. This is the payload of those rows alone, in two
/// allocations.
struct FlatStr {
    off: Vec<usize>,
    txt: String,
}

impl FlatStr {
    /// The column at `rows` (strictly ascending): value `j` is row `rows[j]`.
    #[cfg(test)]
    fn read_rows(t: &TableFile, name: &str, rows: &[usize]) -> Result<FlatStr> {
        let (off, txt) = t.str_flat_rows(name, rows)?;
        Ok(FlatStr { off, txt })
    }

    #[inline]
    fn get(&self, row: usize) -> &str {
        &self.txt[self.off[row]..self.off[row + 1]]
    }
}

/// Largest bitset [`CidSet`] will build, in bytes. 64 MiB of bits covers a candidate-id
/// range of 537 million, which is 2.6x the largest library measured (the 203M-precursor
/// immuno library); past that the set falls back to hashing rather than sizing an
/// allocation off an untrusted id.
const CID_BITSET_MAX_BYTES: usize = 64 << 20;

/// The candidate ids whose chromatogram rows quant keeps.
///
/// This is probed once per chromatogram row -- 14,306,517 times on the six-run HYE
/// artifact -- to answer a question about a contiguous library row index, so a
/// `HashSet<u32>` pays SipHash for every row of the largest artifact of the run. The
/// accepted ids span at most the library's precursor count, so one bit each is 1.4 MB at
/// 10.9M precursors and 25 MB at 203M, and the probe becomes a shift and a load.
///
/// The base comes from the set rather than being assumed to be 0: a banded search offsets
/// candidate ids by the band's `lib.global_offset`, so a band's accepted ids can start
/// anywhere in the library.
enum CidSet {
    /// Bit `c - base` is set when `c` is wanted; `bits` ends at the largest wanted id.
    Bits { base: u32, bits: Vec<u64> },
    /// The id range is too wide to be worth a bit each (see [`CID_BITSET_MAX_BYTES`]).
    Hashed(std::collections::HashSet<u32>),
}

impl CidSet {
    fn empty() -> CidSet {
        CidSet::Bits {
            base: 0,
            bits: Vec::new(),
        }
    }

    /// `ids` need not be sorted or distinct: a repeated id sets the same bit twice.
    fn from_ids(ids: &[u32]) -> CidSet {
        let mut set = CidSet::over(ids);
        for &c in ids {
            set.insert(c);
        }
        set
    }

    /// An empty set over `base..=top`; every id later inserted must lie there.
    fn over_range(base: u32, top: u32) -> CidSet {
        // In u64: `top - base` reaches `u32::MAX`, and `+ 1` on a 32-bit `usize` would wrap
        // to a zero-length allocation that `insert` then indexes out of.
        let span = u64::from(top - base) + 1;
        if span.div_ceil(64) * 8 > CID_BITSET_MAX_BYTES as u64 {
            return CidSet::Hashed(std::collections::HashSet::new());
        }
        CidSet::Bits {
            base,
            bits: vec![0u64; (span as usize).div_ceil(64)],
        }
    }

    /// An empty set over `min(ids)..=max(ids)`; every id later inserted must lie there.
    fn over(ids: &[u32]) -> CidSet {
        let (Some(&base), Some(&top)) = (ids.iter().min(), ids.iter().max()) else {
            return CidSet::empty();
        };
        CidSet::over_range(base, top)
    }

    /// Add `c` (inside the range the set was built over), returning whether it was new.
    #[inline]
    fn insert(&mut self, c: u32) -> bool {
        match self {
            CidSet::Bits { base, bits } => {
                let k = (c - *base) as usize;
                let (w, b) = (k >> 6, 1u64 << (k & 63));
                let new = bits[w] & b == 0;
                bits[w] |= b;
                new
            }
            CidSet::Hashed(h) => h.insert(c),
        }
    }

    #[inline]
    fn contains(&self, c: u32) -> bool {
        match self {
            CidSet::Bits { base, bits, .. } => match c.checked_sub(*base) {
                Some(k) => {
                    let k = k as usize;
                    bits.get(k >> 6).is_some_and(|w| (w >> (k & 63)) & 1 == 1)
                }
                None => false,
            },
            CidSet::Hashed(h) => h.contains(&c),
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            CidSet::Bits { bits, .. } => bits.iter().all(|&w| w == 0),
            CidSet::Hashed(h) => h.is_empty(),
        }
    }

    /// Inclusive `(min, max)` of the ids in the set, or `None` when it is empty. A row
    /// group whose `candidate_id` statistics lie outside this range holds no wanted row;
    /// the read plan tests the sharper [`any_in_range`] instead, and this stays as the
    /// description the tests hold the set to.
    #[cfg(test)]
    fn range(&self) -> Option<(u32, u32)> {
        let ids = self.sorted_ids();
        ids.first().copied().zip(ids.last().copied())
    }

    /// The ids in the set, ascending and distinct. The read plan tests each row group's
    /// `candidate_id` range against this with a binary search ([`any_in_range`]), which
    /// the bitset cannot answer without scanning every word the range covers.
    fn sorted_ids(&self) -> Vec<u32> {
        match self {
            CidSet::Bits { base, bits, .. } => {
                let mut out = Vec::new();
                for (w, &word) in bits.iter().enumerate() {
                    let mut rest = word;
                    while rest != 0 {
                        let b = rest.trailing_zeros() as usize;
                        out.push(*base + (w * 64 + b) as u32);
                        rest &= rest - 1;
                    }
                }
                out
            }
            CidSet::Hashed(h) => {
                let mut out: Vec<u32> = h.iter().copied().collect();
                out.sort_unstable();
                out
            }
        }
    }
}

/// Whether some id of `sorted` (ascending) lies in `[lo, hi]`: the membership test of a row
/// group's `candidate_id` statistics against the wanted ids. A group can hold a wanted
/// candidate only if one does, which is a sharper test than the range of the whole set: on
/// a band table of a grouped run, or a table sorted by candidate, most groups lie inside
/// the accepted range and hold no accepted candidate at all.
fn any_in_range(sorted: &[u32], lo: f64, hi: f64) -> bool {
    let at = sorted.partition_point(|&c| f64::from(c) < lo);
    at < sorted.len() && f64::from(sorted[at]) <= hi
}

/// The fragment chromatogram rows quant keeps, in table order, in flat buffers.
///
/// This is the same treatment `features` gives the same table ([`super::features`]'s
/// `ChromChunk`): one heap block per array instead of a `Vec<f32>` for the RT axis, a
/// `Vec<f32>` for the intensities and a `String` for the fragment name PER ROW. The
/// motivation is the number of live heap blocks rather than the bytes: a grouped search
/// died at ~290 GB resident with 1.7 TB free because the process had hit the kernel's
/// per-process memory-mapping limit (1,048,576) with one mapping per medium block, and
/// `--out-peak-bounds` bypasses the accepted-candidate filter and holds the whole table
/// this way. The RT axis is additionally shared between the rows of one candidate that
/// sample the same grid, which is every row of a candidate under extract's window-grid
/// mode, so the axis is stored once per candidate instead of once per fragment.
#[derive(Default)]
struct ChromStore {
    names: NameTab,
    /// Candidate id per row, in table order.
    cid: Vec<u32>,
    name_id: Vec<u16>,
    pred: Vec<f32>,
    /// Optional fragment m/z (`quant.pattern_frag_cal`), aligned with `cid` when populated.
    mz: Vec<f32>,
    /// Index into `axis_off`, or [`NO_AXIS`] for an empty trace.
    axis_id: Vec<u32>,
    /// Axis `a` is `axis_vals[axis_off[a]..axis_off[a + 1]]`.
    axis_off: Vec<usize>,
    axis_vals: Vec<f32>,
    /// Axis `a` is strictly increasing and non-negative, so it carries no duplicate RT
    /// and no NaN. [`peak_window`] needs that before it may treat the axis as the union
    /// axis directly instead of merging the samples.
    axis_strict: Vec<bool>,
    /// Row `r`'s canonically trimmed intensities are `int_vals[int_off[r]..int_off[r + 1]]`.
    int_off: Vec<usize>,
    int_vals: Vec<f32>,
    /// Offset of row `r`'s stored slice within its logical full trace (0 when empty).
    trace_off: Vec<u32>,
    /// Logical full trace length of row `r`.
    trace_len: Vec<u32>,
    /// Library fragment m/z per row, populated only when `cfg.q1_fragments` is true.
    frag_mz: Vec<f64>,
    /// First axis of the candidate being filled, so dedup only compares within it.
    open_axis_lo: usize,
    open_cid: Option<u32>,
    /// Every stored axis is non-decreasing, non-negative and NaN-free, so the nearest
    /// sample to an apex may be found by binary search rather than by scanning the whole
    /// trace. False makes every search fall back to the scan, which is what this stage
    /// always did.
    rt_sorted: bool,
}

impl ChromStore {
    fn new() -> ChromStore {
        ChromStore {
            axis_off: vec![0],
            int_off: vec![0],
            rt_sorted: true,
            ..Default::default()
        }
    }

    fn nrows(&self) -> usize {
        self.cid.len()
    }

    /// The first axis of the OPEN candidate whose values are identical to `rt`, in
    /// ascending id order. [`ChromStore::axis_for`] interns a row's trace through this, and
    /// [`ChromStore::append`] re-runs it across a row-group seam so a split table dedups
    /// exactly as one pass would have.
    ///
    /// BITWISE, not `==`. Interning makes every consumer read `store.rt(row)` instead of
    /// the row's own values, so it may only substitute an axis that is identical to the
    /// last bit. `-0.0 == 0.0` holds under f32's `PartialEq` while [`peak_window`]'s merge
    /// keys the union on `to_bits`, so an `==` match would fold two union points into one
    /// and move the profile, the apex, the walked window and the quantity. Extract's grid
    /// is positive mzML scan times, but `mumdia quant --chromatograms` takes a table
    /// written by anything, which is the same reason the rt/intensity length check in
    /// [`ChromRead::push_row`] exists. (A NaN-carrying axis dedups against an identical one,
    /// which `==` never did; the values stored are the same bits either way.)
    fn open_axis_matching(&self, rt: &[f32]) -> Option<u32> {
        (self.open_axis_lo..self.axis_off.len() - 1)
            .find(|&a| {
                let (lo, hi) = (self.axis_off[a], self.axis_off[a + 1]);
                hi - lo == rt.len()
                    && self.axis_vals[lo..hi]
                        .iter()
                        .zip(rt)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
            })
            .map(|a| a as u32)
    }

    fn open_candidate(&mut self, cid: u32) {
        if self.open_cid != Some(cid) {
            self.open_cid = Some(cid);
            self.open_axis_lo = self.axis_off.len() - 1;
        }
    }

    /// Store `rt` as an axis id, reusing an axis already stored for the open candidate
    /// when the values are identical (the common case: one grid per candidate).
    fn axis_for(&mut self, cid: u32, rt: &[f32]) -> Result<u32> {
        self.open_candidate(cid);
        if rt.is_empty() {
            return Ok(NO_AXIS);
        }
        if let Some(a) = self.open_axis_matching(rt) {
            return Ok(a);
        }
        let nondecreasing = rt_is_sorted(rt);
        self.rt_sorted &= nondecreasing;
        self.axis_strict
            .push(nondecreasing && rt.windows(2).all(|w| w[0] < w[1]));
        self.axis_vals.extend_from_slice(rt);
        self.axis_off.push(self.axis_vals.len());
        let id = (self.axis_off.len() - 2) as u32;
        // [`NO_AXIS`] means "this row has no RT axis": [`ChromStore::axis`] hands back an
        // empty slice for it, [`peak_window`]'s uniformity scan skips the row and
        // [`fixed_window_indices`] returns `None`, so a real axis minted under that id
        // would integrate to 0 without a word. One comparison per DISTINCT axis, at the
        // point the id is minted, is cheaper than the argument that the count cannot get
        // there -- and `--out-peak-bounds` is exactly the path that holds the whole table.
        if id == NO_AXIS {
            anyhow::bail!(
                "chromatogram table has more than {NO_AXIS} distinct retention-time axes; \
                 the axis id would collide with the empty-trace marker"
            );
        }
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_trimmed_with_axis(
        &mut self,
        cid: u32,
        name: &str,
        pred: f32,
        axis_id: u32,
        inten: &[f32],
        trace_offset: u32,
        trace_len: u32,
        frag_mz: Option<f64>,
        mz: Option<f32>,
    ) -> Result<()> {
        let (eff_off, trimmed) = trim_zero_margins(inten, trace_offset);
        let name_id = self.names.intern(name)?;
        self.cid.push(cid);
        self.name_id.push(name_id);
        self.pred.push(pred);
        if let Some(m) = mz {
            self.mz.push(m);
        }
        self.axis_id.push(axis_id);
        self.trace_off.push(eff_off);
        self.trace_len.push(trace_len);
        self.int_vals.extend_from_slice(trimmed);
        self.int_off.push(self.int_vals.len());
        if let Some(m) = frag_mz {
            self.frag_mz.push(m);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_trimmed(
        &mut self,
        cid: u32,
        name: &str,
        pred: f32,
        rt: &[f32],
        inten: &[f32],
        trace_offset: u32,
        trace_len: u32,
        frag_mz: Option<f64>,
        mz: Option<f32>,
    ) -> Result<()> {
        let axis_id = self.axis_for(cid, rt)?;
        self.push_trimmed_with_axis(
            cid,
            name,
            pred,
            axis_id,
            inten,
            trace_offset,
            trace_len,
            frag_mz,
            mz,
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn push(&mut self, cid: u32, name: &str, pred: f32, rt: &[f32], inten: &[f32]) -> Result<()> {
        self.push_with_mz(cid, name, pred, None, None, rt, inten)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_with_mz(
        &mut self,
        cid: u32,
        name: &str,
        pred: f32,
        mz: Option<f32>,
        frag_mz: Option<f64>,
        rt: &[f32],
        inten: &[f32],
    ) -> Result<()> {
        // The shared-axis profile in [`peak_window`] is sized from the AXIS and indexed by
        // the INTENSITY position, and `fixed_window_indices` slices the intensities with
        // indices taken from the RT trace. `run` refuses a mismatched row while it can
        // still name the candidate and the file; this catches a fixture or a future loader
        // that does not.
        debug_assert_eq!(
            rt.len(),
            inten.len(),
            "chromatogram row for candidate_id {cid} has mismatched rt/intensity lengths"
        );
        let trace_len = u32::try_from(rt.len())
            .map_err(|_| anyhow!("chromatogram trace for candidate_id {cid} exceeds u32 length"))?;
        self.push_trimmed(cid, name, pred, rt, inten, 0, trace_len, frag_mz, mz)
    }

    /// Append `other`'s rows after this store's, producing exactly the store one pass over
    /// the table in this order would have produced -- axis ids included. This is what lets
    /// the chromatogram table be read row group by row group in parallel
    /// ([`load_chromatograms`]): row groups are disjoint, contiguous row spans, so
    /// concatenating their stores in file order reproduces table order exactly.
    ///
    /// The one thing concatenation can get wrong is axis IDENTITY across the seam.
    /// [`ChromStore::axis_for`] dedups a trace only against the axes of the candidate it
    /// currently has open, and `other` was built with nothing open, so a candidate whose
    /// rows straddle the boundary would mint a second axis holding the same values. That is
    /// not an internal detail: [`peak_window`] takes the shared-axis accumulation for one
    /// axis id and the merged-sample union for two, and those paths do NOT agree for every
    /// axis this table may carry. An axis `[-0.0, 1.0, 2.0, 3.0]` is marked strict
    /// ([`rt_is_sorted`] accepts `-0.0`, which compares `>= 0.0`), so the shared path walks
    /// it in value order, while the merge keys the union on `to_bits`, where `-0.0`'s bits
    /// sort after every positive f32: the merged path walks `[1.0, 2.0, 3.0, -0.0]` with
    /// the profile permuted, `axis_sorted` false, and reaches a different apex, window and
    /// quantity. Extract writes positive mzML scan times, but `mumdia quant
    /// --chromatograms` takes a table written by anything, and a parquet row-group layout
    /// is the writer's choice, so the seam must not be able to decide this.
    ///
    /// So the leading rows of `other` that continue this store's open candidate are deduped
    /// against the open window here, by the same [`ChromStore::open_axis_matching`] search
    /// in the same ascending-id order, and the open candidate is carried across the seam
    /// rather than closed. Every field then matches the single pass bit for bit, which is
    /// what `the_row_group_plan_builds_the_single_passes_store_exactly` asserts over a
    /// fixture split at every row.
    fn append(&mut self, other: ChromStore) -> Result<()> {
        if other.nrows() == 0 {
            // A span that kept no row is a span the single pass walked straight past: it
            // must not close the open candidate, or the next span's rows would stop
            // deduping against it. No rows also means no axes, which only `push` mints.
            debug_assert_eq!(other.axis_off.len(), 1);
            self.rt_sorted &= other.rt_sorted;
            return Ok(());
        }
        let axis_count = self.axis_off.len() - 1;
        let n_axes = other.axis_off.len() - 1;
        // The same ceiling [`ChromStore::axis_for`] enforces at mint time, re-checked here
        // because concatenation is the other way the count can reach the empty-trace
        // marker: ids run `0..n`, so `n` axes need `n - 1 < NO_AXIS`. Taken before the
        // dedup below, which can only lower the count.
        if axis_count as u64 + n_axes as u64 > NO_AXIS as u64 {
            anyhow::bail!(
                "chromatogram table has more than {NO_AXIS} distinct retention-time axes; \
                 the axis id would collide with the empty-trace marker"
            );
        }
        // The leading rows of `other` that continue this store's open candidate. Axes are
        // minted in row order, so the axes those rows own are exactly `other`'s ids
        // `0..prefix_axes`, and no later row of `other` can reuse one of this store's axes:
        // a candidate change resets the dedup window in the single pass too.
        let (mut prefix_rows, mut prefix_axes) = (0usize, 0usize);
        if let Some(open) = self.open_cid {
            while prefix_rows < other.nrows() && other.cid[prefix_rows] == open {
                let a = other.axis_id[prefix_rows];
                if a != NO_AXIS {
                    prefix_axes = prefix_axes.max(a as usize + 1);
                }
                prefix_rows += 1;
            }
        }
        // `other`'s axis ids, in this store's numbering. Only the prefix axes that continue
        // the open candidate need `open_axis_matching`; all remaining axes are bulk-copied.
        let mut minted_prefix = 0usize;
        let mut map: Vec<u32> = Vec::with_capacity(n_axes);
        for a in 0..prefix_axes {
            let vals = &other.axis_vals[other.axis_off[a]..other.axis_off[a + 1]];
            match self.open_axis_matching(vals) {
                Some(existing) => map.push(existing),
                None => {
                    map.push((self.axis_off.len() - 1) as u32);
                    self.axis_vals.extend_from_slice(vals);
                    self.axis_off.push(self.axis_vals.len());
                    self.axis_strict.push(other.axis_strict[a]);
                    minted_prefix += 1;
                }
            }
        }
        if prefix_axes < n_axes {
            let new_base = (self.axis_off.len() - 1) as u32;
            let self_val_base = self.axis_vals.len();
            let other_val_lo = other.axis_off[prefix_axes];
            self.axis_vals
                .extend_from_slice(&other.axis_vals[other_val_lo..]);
            self.axis_off.extend(
                other.axis_off[prefix_axes + 1..]
                    .iter()
                    .map(|&o| self_val_base + (o - other_val_lo)),
            );
            self.axis_strict
                .extend_from_slice(&other.axis_strict[prefix_axes..]);
            let rest = (n_axes - prefix_axes) as u32;
            map.extend(new_base..new_base + rest);
        }
        let mut name_map: Vec<u16> = Vec::with_capacity(other.names.names.len());
        for n in &other.names.names {
            name_map.push(self.names.intern(n)?);
        }
        let int_base = self.int_vals.len();
        self.int_off
            .extend(other.int_off[1..].iter().map(|o| int_base + o));
        self.int_vals.extend_from_slice(&other.int_vals);
        self.trace_off.extend_from_slice(&other.trace_off);
        self.trace_len.extend_from_slice(&other.trace_len);
        if !other.frag_mz.is_empty() {
            debug_assert!(self.nrows() == 0 || !self.frag_mz.is_empty());
            self.frag_mz.extend_from_slice(&other.frag_mz);
        }
        self.cid.extend_from_slice(&other.cid);
        self.pred.extend_from_slice(&other.pred);
        if !other.mz.is_empty() {
            self.mz.extend_from_slice(&other.mz);
        }
        self.name_id
            .extend(other.name_id.iter().map(|&id| name_map[id as usize]));
        self.axis_id.extend(other.axis_id.iter().map(|&id| {
            if id == NO_AXIS {
                NO_AXIS
            } else {
                map[id as usize]
            }
        }));
        // A deduped axis was already counted by whichever store holds the copy, and an
        // identical trace answers [`rt_is_sorted`] identically, so the conjunction stands.
        self.rt_sorted &= other.rt_sorted;
        if prefix_rows < other.nrows() {
            // `other`'s last candidate opened its window at or after the end of the prefix,
            // so its start maps by the offset the prefix's dedup left behind. When the
            // whole span continued the open candidate instead, the window it deduped
            // against is still the right one and both fields stay as they are.
            debug_assert!(other.open_axis_lo >= prefix_axes);
            self.open_cid = other.open_cid;
            self.open_axis_lo = axis_count + minted_prefix + (other.open_axis_lo - prefix_axes);
        }
        Ok(())
    }

    fn axis(&self, id: u32) -> &[f32] {
        if id == NO_AXIS {
            return &[];
        }
        let a = id as usize;
        &self.axis_vals[self.axis_off[a]..self.axis_off[a + 1]]
    }

    fn rt(&self, row: usize) -> &[f32] {
        self.axis(self.axis_id[row])
    }

    fn trace(&self, row: usize) -> TrimmedTrace<'_> {
        TrimmedTrace {
            vals: &self.int_vals[self.int_off[row]..self.int_off[row + 1]],
            offset: self.trace_off[row] as usize,
            len: self.trace_len[row] as usize,
        }
    }

    /// Dense intensity slice for tests that assert full-length traces (`trace_tol.rs`).
    /// Call [`ChromStore::expand_trimmed_in_place`] first on stores loaded from disk.
    #[cfg(test)]
    fn inten(&self, row: usize) -> &[f32] {
        debug_assert_eq!(self.trace_off[row], 0);
        let lo = self.int_off[row];
        let hi = self.int_off[row + 1];
        debug_assert_eq!(hi - lo, self.trace_len[row] as usize);
        &self.int_vals[lo..hi]
    }

    /// Expand any trimmed leading/trailing zero margins back to dense traces so
    /// [`ChromStore::inten`] matches [`ChromStore::rt`] length in tests.
    #[cfg(test)]
    fn expand_trimmed_in_place(&mut self) {
        let needs_expand = (0..self.nrows()).any(|r| {
            self.trace_off[r] != 0
                || self.int_off[r + 1] - self.int_off[r] != self.trace_len[r] as usize
        });
        if !needs_expand {
            return;
        }
        let total: usize = self.trace_len.iter().map(|&l| l as usize).sum();
        let mut new_vals = Vec::with_capacity(total);
        let mut new_off = Vec::with_capacity(self.nrows() + 1);
        new_off.push(0);
        for r in 0..self.nrows() {
            let off = self.trace_off[r] as usize;
            let len = self.trace_len[r] as usize;
            let src = &self.int_vals[self.int_off[r]..self.int_off[r + 1]];
            new_vals.resize(new_vals.len() + off, 0.0);
            new_vals.extend_from_slice(src);
            new_vals.resize(new_vals.len() + (len - off - src.len()), 0.0);
            self.trace_off[r] = 0;
            new_off.push(new_vals.len());
        }
        self.int_vals = new_vals;
        self.int_off = new_off;
    }

    fn reserve_additional(
        &mut self,
        rows: usize,
        int_vals: usize,
        axes: usize,
        axis_vals: usize,
        has_frag_mz: bool,
    ) {
        self.cid.reserve(rows);
        self.name_id.reserve(rows);
        self.pred.reserve(rows);
        self.axis_id.reserve(rows);
        self.int_off.reserve(rows);
        self.trace_off.reserve(rows);
        self.trace_len.reserve(rows);
        if has_frag_mz {
            self.frag_mz.reserve(rows);
        }
        self.int_vals.reserve(int_vals);
        self.axis_off.reserve(axes);
        self.axis_strict.reserve(axes);
        self.axis_vals.reserve(axis_vals);
    }

    fn shrink_to_fit(&mut self) {
        self.cid.shrink_to_fit();
        self.name_id.shrink_to_fit();
        self.pred.shrink_to_fit();
        self.mz.shrink_to_fit();
        self.axis_id.shrink_to_fit();
        self.axis_off.shrink_to_fit();
        self.axis_vals.shrink_to_fit();
        self.axis_strict.shrink_to_fit();
        self.int_off.shrink_to_fit();
        self.int_vals.shrink_to_fit();
        self.trace_off.shrink_to_fit();
        self.trace_len.shrink_to_fit();
        self.frag_mz.shrink_to_fit();
    }

    /// Free trace buffers once Phase 2 finishes, keeping fragment names (and optionally
    /// `pred`/`mz` when the calibrated fragment export still reads them).
    fn drop_traces(&mut self, keep_pred_mz: bool) {
        self.cid = Vec::new();
        if !keep_pred_mz {
            self.pred = Vec::new();
            self.mz = Vec::new();
        }
        self.axis_id = Vec::new();
        self.axis_off = Vec::new();
        self.axis_vals = Vec::new();
        self.axis_strict = Vec::new();
        self.int_off = Vec::new();
        self.int_vals = Vec::new();
        self.trace_off = Vec::new();
        self.trace_len = Vec::new();
        self.frag_mz = Vec::new();
    }

    fn mz(&self, row: usize) -> f32 {
        self.mz.get(row).copied().unwrap_or(f32::NAN)
    }

    /// The number of points of axis `id` (0 for [`NO_AXIS`]), or `None` when `id` names
    /// no stored axis.
    fn axis_len(&self, id: u32) -> Option<usize> {
        if id == NO_AXIS {
            return Some(0);
        }
        let a = id as usize;
        (a + 1 < self.axis_off.len()).then(|| self.axis_off[a + 1] - self.axis_off[a])
    }

    /// The first row whose axis is not as long as its intensity trace, or whose axis id
    /// names no stored axis.
    ///
    /// Every row's two traces are checked for equal length when it is read
    /// ([`ChromRead::push_row`]), so this can only fire if the store's own bookkeeping went
    /// wrong: an axis id minted, deduped or remapped across a row-group or table seam
    /// ([`ChromStore::append`]) onto an axis of another length. Every integration below
    /// slices the intensities with indices taken from the axis, so such a row would panic
    /// deep inside [`trapezoid`] with an index message that names no candidate. One pass
    /// over the offsets, after the load, turns that into an error that names it.
    fn first_misaligned_row(&self) -> Option<usize> {
        (0..self.nrows())
            .find(|&r| self.axis_len(self.axis_id[r]) != Some(self.trace_len[r] as usize))
    }

    fn name(&self, row: usize) -> &str {
        self.names.get(self.name_id[row])
    }

    /// Payload bytes by part, for [`crate::memlog::report`].
    fn mem_parts(&self) -> Vec<(&'static str, usize)> {
        use crate::memlog::bytes_of;
        let mut parts = vec![
            ("intensities", bytes_of(&self.int_vals)),
            ("rt_axes", bytes_of(&self.axis_vals)),
            (
                "row_index",
                bytes_of(&self.cid)
                    + bytes_of(&self.name_id)
                    + bytes_of(&self.pred)
                    + bytes_of(&self.axis_id)
                    + bytes_of(&self.int_off)
                    + bytes_of(&self.trace_off)
                    + bytes_of(&self.trace_len),
            ),
            (
                "axis_index",
                bytes_of(&self.axis_off) + bytes_of(&self.axis_strict),
            ),
        ];
        if !self.mz.is_empty() {
            parts.push(("mz", bytes_of(&self.mz)));
        }
        if !self.frag_mz.is_empty() {
            parts.push(("frag_mz", bytes_of(&self.frag_mz)));
        }
        parts
    }
}

/// The fragment chromatogram rows grouped by candidate: candidate `ci` owns the rows
/// `rows[cand_off[ci]..cand_off[ci + 1]]` of [`ChromStore`], ascending by candidate id and
/// in table order within a candidate. That is exactly the iteration the
/// `BTreeMap<u32, Vec<usize>>` this replaces produced, without a map node and a `Vec` per
/// candidate; the per-candidate results below (windows, areas) are flat arrays indexed by
/// the same `ci`.
struct CandIndex {
    /// Distinct candidate ids, ascending.
    cids: Vec<u32>,
    cand_off: Vec<usize>,
    rows: Vec<usize>,
    /// `pred[slot]` for the row at `rows[slot]`, so the fragment-selection ranking reads
    /// one contiguous slice per candidate instead of gathering pairs.
    slot_pred: Vec<f32>,
}

impl CandIndex {
    fn build(store: &ChromStore) -> CandIndex {
        // The table is written grouped by candidate, so a one-entry run cache resolves
        // almost every row; an ungrouped table falls back to the binary search and is
        // grouped just the same.
        let mut distinct: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut last: Option<u32> = None;
        for &c in &store.cid {
            if last != Some(c) {
                distinct.insert(c);
                last = Some(c);
            }
        }
        let mut cids: Vec<u32> = distinct.into_iter().collect();
        cids.sort_unstable();
        let mut cand_off = vec![0usize; cids.len() + 1];
        let mut cache: Option<(u32, usize)> = None;
        let lookup = |c: u32, cache: &mut Option<(u32, usize)>| -> usize {
            if let Some((lc, li)) = *cache {
                if lc == c {
                    return li;
                }
            }
            let i = cids
                .binary_search(&c)
                .expect("candidate id was collected above");
            *cache = Some((c, i));
            i
        };
        for &c in &store.cid {
            cand_off[lookup(c, &mut cache) + 1] += 1;
        }
        for k in 1..=cids.len() {
            cand_off[k] += cand_off[k - 1];
        }
        let mut cursor = cand_off[..cids.len()].to_vec();
        let mut rows = vec![0usize; store.nrows()];
        let mut slot_pred = vec![0.0f32; store.nrows()];
        cache = None;
        for (row, &c) in store.cid.iter().enumerate() {
            let ci = lookup(c, &mut cache);
            rows[cursor[ci]] = row;
            slot_pred[cursor[ci]] = store.pred[row];
            cursor[ci] += 1;
        }
        CandIndex {
            cids,
            cand_off,
            rows,
            slot_pred,
        }
    }

    fn len(&self) -> usize {
        self.cids.len()
    }

    fn slots(&self, ci: usize) -> std::ops::Range<usize> {
        self.cand_off[ci]..self.cand_off[ci + 1]
    }

    fn rows_of(&self, ci: usize) -> &[usize] {
        &self.rows[self.slots(ci)]
    }

    fn find(&self, cid: u32) -> Option<usize> {
        self.cids.binary_search(&cid).ok()
    }
}

/// Index of the sample nearest to `target`, reproducing the first-minimum tie-break of a
/// forward linear scan (`d < best`). `sorted` asserts the trace is non-decreasing and
/// NaN-free ([`ChromStore::rt_sorted`], or the union axis built by [`peak_window`]), and
/// only then is the answer found by binary search; otherwise the scan runs as before.
///
/// The scan was the dominant per-fragment cost of a fixed-window integration: it is
/// `O(trace)` where the integration itself is `O(window)`, and on a window-grid
/// chromatogram the trace is a few thousand samples against a window of ten.
fn nearest_index(rt: &[f32], target: f64, sorted: bool) -> usize {
    if !sorted {
        let mut k = 0usize;
        let mut best = f64::INFINITY;
        for (i, &r) in rt.iter().enumerate() {
            let d = (r as f64 - target).abs();
            if d < best {
                best = d;
                k = i;
            }
        }
        return k;
    }
    // The binary search below needs a FINITE target, and the earlier claim that any
    // non-finite one "makes every predicate false and lands on 0" is wrong for `+inf`:
    // `r < inf` holds at every sample, so `partition_point` returns `rt.len()` and the
    // last index comes back, where the scan returns 0 (its `d` is `inf` everywhere and
    // `inf < inf` is false, so `k` is never assigned). NaN and `-inf` do land on 0 by
    // themselves; the precondition that actually holds is "finite", so it is stated once
    // here instead of argued per case. Retention times reach this stage finite (convert
    // drops a spectrum whose scan start time is not, `convert.rs`), and both call sites
    // filter the apex hint on `is_finite`, so this is the guard for the third caller.
    // Returning 0 is what the scan returns for every non-finite target.
    if !target.is_finite() {
        return 0;
    }
    // First sample at or after `target`.
    let j = rt.partition_point(|&r| (r as f64) < target);
    // Backing up over an equal-valued run keeps the FIRST of several identical samples,
    // which is the one the scan's strict `<` kept.
    let back = |mut m: usize| {
        while m > 0 && rt[m - 1] == rt[m] {
            m -= 1;
        }
        m
    };
    if j == 0 {
        return 0;
    }
    if j >= rt.len() {
        return back(rt.len() - 1);
    }
    // Sorted, so the distance is V-shaped and the minimum is at `j - 1` or `j`; an exact
    // tie is the equidistant case, where the scan kept the earlier index.
    if (target - rt[j - 1] as f64).abs() <= (rt[j] as f64 - target).abs() {
        back(j - 1)
    } else {
        j
    }
}

/// Trapezoidal integral of an intensity trace over RT (seconds). A single point
/// yields its raw intensity.
fn trapezoid(rt: &[f32], inten: &[f32]) -> f64 {
    if rt.len() < 2 {
        return inten.first().copied().unwrap_or(0.0) as f64;
    }
    let mut area = 0.0f64;
    for i in 0..rt.len() - 1 {
        let dt = (rt[i + 1] - rt[i]) as f64;
        area += dt * (inten[i] + inten[i + 1]) as f64 * 0.5;
    }
    area
}

/// Trapezoidal integral of a trimmed intensity trace over RT (seconds). A single point
/// yields its raw intensity.
fn trapezoid_trimmed(rt: &[f32], inten: TrimmedTrace<'_>) -> f64 {
    if rt.len() < 2 {
        return inten.get(0).unwrap_or(0.0) as f64;
    }
    let mut area = 0.0f64;
    for i in 0..rt.len() - 1 {
        let dt = (rt[i + 1] - rt[i]) as f64;
        area += dt * (inten.at(i) + inten.at(i + 1)) as f64 * 0.5;
    }
    area
}

/// Apex-outward interference-correction envelope: walking outward from the apex
/// (the max sample) in each direction, cap every sample at the running minimum so
/// far. A co-eluting interferent that lifts the peak wings back up is clipped to
/// the trough between it and the true peak, so it no longer inflates the
/// integrated area. Returns the corrected intensities aligned to the input.
/// Behavior-preserving when there is no wing interference (a clean monotone peak
/// is unchanged). Deterministic. In place: each sample is read before it is written.
fn center_envelope_1d(inten: &mut [f32]) {
    let n = inten.len();
    if n < 3 {
        return;
    }
    let apex = (0..n).fold(0usize, |b, i| if inten[i] > inten[b] { i } else { b });
    let mut m = inten[apex];
    for i in (0..apex).rev() {
        m = m.min(inten[i]);
        inten[i] = m;
    }
    let mut m = inten[apex];
    for v in &mut inten[apex + 1..] {
        m = m.min(*v);
        *v = m;
    }
}

/// Trapezoidal integral of one trimmed fragment trace restricted to RT in `[lo, hi]`.
fn trapezoid_window_trimmed(
    rt: &[f32],
    inten: TrimmedTrace<'_>,
    lo: f64,
    hi: f64,
    envelope: bool,
    sorted: bool,
) -> f64 {
    // A NaN `lo` selects nothing in the scan but every sample up to `hi` in the search.
    if sorted && !lo.is_nan() {
        let a = rt.partition_point(|&r| (r as f64) < lo);
        let b = a + rt[a..].partition_point(|&r| (r as f64) <= hi);
        if a == b {
            return 0.0;
        }
        if !envelope {
            return trapezoid_trimmed(&rt[a..b], inten.slice(a, b));
        }
        let mut wi = Vec::new();
        inten.copy_range_into(a, b, &mut wi);
        center_envelope_1d(&mut wi);
        return trapezoid(&rt[a..b], &wi);
    }
    let mut wr: Vec<f32> = Vec::new();
    let mut wi: Vec<f32> = Vec::new();
    for (k, &r_f32) in rt.iter().enumerate() {
        let r = r_f32 as f64;
        if r >= lo && r <= hi {
            wr.push(r_f32);
            wi.push(inten.at(k));
        }
    }
    if wr.is_empty() {
        return 0.0;
    }
    if envelope {
        center_envelope_1d(&mut wi);
    }
    trapezoid(&wr, &wi)
}

#[cfg(test)]
fn trapezoid_window(
    rt: &[f32],
    inten: &[f32],
    lo: f64,
    hi: f64,
    envelope: bool,
    sorted: bool,
) -> f64 {
    trapezoid_window_trimmed(
        rt,
        TrimmedTrace::from_dense(inten),
        lo,
        hi,
        envelope,
        sorted,
    )
}

/// Background level for a fixed-scan window `[lo, hi)`: the `quantile` quantile of
/// the intensities in the flanks (`flank` samples on each side, clipped to the
/// trace). Returns 0 when no flank sample exists.
fn flank_baseline_trimmed(
    inten: TrimmedTrace<'_>,
    lo: usize,
    hi: usize,
    flank: usize,
    quantile: f64,
) -> f32 {
    let fl = lo.saturating_sub(flank);
    let fh = (hi + flank).min(inten.len());
    let mut v: Vec<f32> = Vec::with_capacity((lo - fl) + (fh - hi));
    if fl < lo {
        extend_trimmed_range(&mut v, inten, fl, lo);
    }
    if hi < fh {
        extend_trimmed_range(&mut v, inten, hi, fh);
    }
    // A flank sample that is not a number is no background level: `total_cmp` sorts it
    // above every finite one, where a high quantile took it and the subtraction then left
    // the whole window without a value.
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return 0.0;
    }
    let last = v.len() - 1;
    let pos = (last as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
    // `total_cmp` is a total order whose equal values are equal bits, so the element at
    // `pos` is the one a full sort puts there.
    *v.select_nth_unstable_by(pos.min(last), |a, b| a.total_cmp(b))
        .1
}

#[cfg(test)]
fn flank_baseline(inten: &[f32], lo: usize, hi: usize, flank: usize, quantile: f64) -> f32 {
    flank_baseline_trimmed(TrimmedTrace::from_dense(inten), lo, hi, flank, quantile)
}

/// Sample index range `[lo, hi)` covered by a fixed window centred on the sample
/// nearest to `apex`. `half_s > 0` selects the samples within `half_s` seconds of
/// the apex (always at least that nearest sample) and overrides `half`, which
/// otherwise takes `half` scans on each side. `None` for an empty trace.
///
/// Shared by the integration below and by the applied-window contract in [`run`],
/// so the bounds reported for a quantity are the bounds it was integrated over. [`run`]
/// computes this ONCE per fragment row and uses it for both, where it used to compute the
/// same indices a second time to report the bounds.
///
/// `sorted` says the trace is non-decreasing and NaN-free (see [`nearest_index`]).
fn fixed_window_indices(
    rt: &[f32],
    apex: f64,
    half: usize,
    half_s: f64,
    sorted: bool,
) -> Option<(usize, usize)> {
    if rt.is_empty() {
        return None;
    }
    let k = nearest_index(rt, apex, sorted);
    // The scan this replaced left `best` at infinity when every distance was NaN (a
    // non-finite apex, which makes the guard below reject the window); reproduce that
    // rather than letting a NaN slip past the comparison as false.
    let d = (rt[k] as f64 - apex).abs();
    let best = if d.is_nan() { f64::INFINITY } else { d };
    let (mut lo, mut hi) = if half_s > 0.0 {
        // Distance guard: the nearest sample must itself lie inside the window. Without
        // it the nearest sample was always included however far away it was, so a weak
        // fragment whose only samples sit far off the apex contributed its off-peak
        // intensity as this candidate's "area" -- where the equivalent RT-bounded path
        // (`trapezoid_window`) correctly integrates an empty window to 0.
        if best > half_s {
            return None;
        }
        // The distance, not the signed difference: on a trace that is not sorted a sample
        // far on the other side of the apex has a negative difference, which passed the
        // test and stretched the window over it. On a sorted trace the two agree.
        let mut lo = k;
        while lo > 0 && (apex - rt[lo - 1] as f64).abs() <= half_s {
            lo -= 1;
        }
        let mut hi = k + 1;
        while hi < rt.len() && (rt[hi] as f64 - apex).abs() <= half_s {
            hi += 1;
        }
        (lo, hi)
    } else {
        (k.saturating_sub(half), (k + half + 1).min(rt.len()))
    };
    // Guarantee at least two samples when the trace can supply them, exactly as
    // `peak_window` does for the walked bounds: `trapezoid` falls back to returning the
    // first intensity for a shorter slice, so a one-sample window reports a HEIGHT where
    // every other candidate reports an area (intensity x seconds). Mixing those units in
    // one run corrupts relative and LFQ quantities, which is a worse error than
    // integrating one scan more than the nominal window asked for. Reachable when the
    // cycle time approaches the window width, or on a sparse observed-scan trace
    // (`extract.emit_window_grid = false`).
    at_least_two_samples(&mut lo, &mut hi, rt.len());
    Some((lo, hi))
}

/// Widen `[lo, hi)` to two samples when it holds fewer and the trace has two: one sample
/// to the right when there is one, else one to the left (see [`fixed_window_indices`]).
fn at_least_two_samples(lo: &mut usize, hi: &mut usize, len: usize) {
    if *hi - *lo < 2 && len >= 2 {
        if *hi < len {
            *hi += 1;
        } else {
            *lo = lo.saturating_sub(1);
        }
    }
}

/// The scan form of the fixed window, `half` samples either side of sample `centre`
/// (clipped to the trace, widened to two samples as [`fixed_window_indices`] does). `None`
/// for an empty trace. The window of `quant.window_centre = profile`, whose centre is the
/// apex sample moved by [`quant_pattern::profile_shift`].
fn scan_window_at(len: usize, centre: usize, half: usize) -> Option<(usize, usize)> {
    if len == 0 {
        return None;
    }
    let centre = centre.min(len - 1);
    let (mut lo, mut hi) = (centre.saturating_sub(half), (centre + half + 1).min(len));
    at_least_two_samples(&mut lo, &mut hi, len);
    Some((lo, hi))
}

/// Per candidate, what phase 2 of [`run_hashed`] applied: the integration bounds and apex,
/// the cross-run export's peak HWHM, the fragments whose experiment background fell back
/// to the per-run quantile, the pattern rule's quantity (when the pattern fit is applied),
/// under the pattern export the window's retention times for the spacing fit, and the
/// counts behind the share of exactly-zero flank samples where that share is recorded.
struct Applied {
    lo_rt: f64,
    hi_rt: f64,
    apex: f64,
    hwhm: f64,
    bg_fallback: u32,
    pattern: Option<PatternQuantity>,
    window_rt: Vec<f32>,
    /// Pass-1 elution summary (`quant.pattern_coelution_weight` / `quant.pattern_elution_kernel`).
    elution_profile: Vec<f32>,
    elution_g_area: f64,
    elution_run_weight: f64,
    elution_corr: Vec<f64>,
    /// Per fragment with flank samples, (exactly-zero, finite) flank samples
    /// ([`flank_zero_counts`]); empty unless the share is recorded.
    zero_counts: Vec<(u16, u16)>,
    /// Candidate-level 9-term weighted log-sum for `quant.quant_confidence`.
    conf_log_sum: Option<f64>,
}

/// True when `rt` is non-decreasing, non-negative and NaN-free, the property
/// [`nearest_index`] needs before it may binary-search. [`run`] takes it once per store
/// ([`ChromStore::rt_sorted`]) rather than per call.
fn rt_is_sorted(rt: &[f32]) -> bool {
    rt.is_empty() || (rt[0] >= 0.0 && rt.windows(2).all(|w| w[0] <= w[1]))
}

/// Fixed-window integration over the samples chosen by [`fixed_window_indices`],
/// with optional apex-outward envelope and optional flank-baseline subtraction
/// (`baseline = Some((flank, quantile))`). Empty trace integrates to 0.
///
/// Test-facing composition of [`fixed_window_indices`] and [`trapezoid_fixed_at`]; [`run`]
/// calls the two separately so the window indices are computed once and serve both the
/// area and the reported bounds.
#[cfg(test)]
fn trapezoid_fixed_opts(
    rt: &[f32],
    inten: &[f32],
    apex: f64,
    half: usize,
    half_s: f64,
    envelope: bool,
    baseline: Option<(usize, f64)>,
) -> f64 {
    let Some((lo, hi)) = fixed_window_indices(rt, apex, half, half_s, rt_is_sorted(rt)) else {
        return 0.0;
    };
    trapezoid_fixed_at(rt, inten, lo, hi, envelope, baseline)
}

/// Fixed-window integration over the sample range `[lo, hi)` already chosen by
/// [`fixed_window_indices`], with optional apex-outward envelope and optional
/// flank-baseline subtraction (`baseline = Some((flank, quantile))`).
///
/// Test-facing composition of [`baseline_window`] and [`integrate_window`], which [`run`]
/// calls separately so the cross-run export can keep the window samples.
#[cfg(test)]
fn trapezoid_fixed_at(
    rt: &[f32],
    inten: &[f32],
    lo: usize,
    hi: usize,
    envelope: bool,
    baseline: Option<(usize, f64)>,
) -> f64 {
    let mut w = Vec::new();
    baseline_window(&mut w, TrimmedTrace::from_dense(inten), lo, hi, baseline);
    integrate_window(&rt[lo..hi], &mut w, envelope)
}

/// Samples `[lo, hi)` after the optional flank-baseline subtraction
/// (`baseline = Some((flank, quantile))`), clipped at zero, before any envelope: what
/// [`integrate_window`] integrates and what [`window_correlations`] correlates. Written
/// into `w`, the caller's buffer, so a candidate's fragments share one allocation.
fn baseline_window(
    w: &mut Vec<f32>,
    inten: TrimmedTrace<'_>,
    lo: usize,
    hi: usize,
    baseline: Option<(usize, f64)>,
) {
    inten.copy_range_into(lo, hi, w);
    if let Some((flank, quantile)) = baseline {
        let b = flank_baseline_trimmed(inten, lo, hi, flank, quantile);
        for x in w.iter_mut() {
            *x = (*x - b).max(0.0);
        }
    }
}

/// Trapezoidal integral of window samples `w` over their retention times `rt`, after the
/// optional apex-outward envelope.
fn integrate_window(rt: &[f32], w: &mut [f32], envelope: bool) -> f64 {
    if envelope {
        center_envelope_1d(w);
    }
    trapezoid(rt, w)
}

/// Mean of the raw samples in the `flank` samples either side of `[lo, hi)`; NaN without
/// any. The level the experiment background (`baseline_source = experiment`) averages.
fn flank_mean(inten: TrimmedTrace<'_>, lo: usize, hi: usize, flank: usize) -> f64 {
    let fl = lo.saturating_sub(flank);
    let fh = (hi + flank).min(inten.len());
    let n = (lo - fl) + (fh - hi);
    if n == 0 {
        return f64::NAN;
    }
    // Rust's `Iterator::sum::<f64>()` starts at `-0.0`, preserving `-0.0` on all-`-0.0` slices.
    let mut sum = -0.0f64;
    let mut sum_range = |rlo: usize, rhi: usize| {
        if rlo >= rhi {
            return;
        }
        if inten.vals.is_empty() || rhi <= inten.offset || rlo >= inten.offset + inten.vals.len() {
            sum += 0.0;
            return;
        }
        let ov_lo = rlo.max(inten.offset);
        let ov_hi = rhi.min(inten.offset + inten.vals.len());
        if ov_lo > rlo {
            sum += 0.0;
        }
        for &x in &inten.vals[ov_lo - inten.offset..ov_hi - inten.offset] {
            sum += x as f64;
        }
        if rhi > ov_hi {
            sum += 0.0;
        }
    };
    sum_range(fl, lo);
    sum_range(hi, fh);
    sum / n as f64
}

#[derive(Default)]
struct PeakWindowScratch {
    prof: Vec<f64>,
    cnt: Vec<u32>,
    samples: Vec<(u32, f32)>,
    owned_axis: Vec<f32>,
}

#[derive(Default)]
struct CorrScratch {
    win_vals: Vec<f32>,
    win_off: Vec<usize>,
    win_present: Vec<bool>,
    x: Vec<f64>,
    total: Vec<f64>,
    rest: Vec<f64>,
}

impl CorrScratch {
    fn clear(&mut self) {
        self.win_vals.clear();
        self.win_off.clear();
        self.win_off.push(0);
        self.win_present.clear();
    }

    fn push_some(&mut self, w: &[f32]) {
        self.win_present.push(true);
        self.win_vals.extend_from_slice(w);
        self.win_off.push(self.win_vals.len());
    }

    fn push_none(&mut self) {
        self.win_present.push(false);
        self.win_off.push(self.win_vals.len());
    }
}

#[derive(Default)]
struct Phase2Scratch {
    peak: PeakWindowScratch,
    corr: CorrScratch,
    w: Vec<f32>,
}

/// Correlation of each fragment with the sum of the candidate's other fragments, over the
/// fixed-window samples packed in `sc` (positionally aligned from each window's first
/// sample; shorter windows are zero-padded). NaN where a fragment has no window. Population
/// Pearson ([`crate::stats::pearson`]), so a flat window correlates 0. Bit-identical to
/// [`window_correlations`] with zero per-candidate heap allocations once warm.
fn window_correlations_into(sc: &mut CorrScratch, cout: &mut [f64]) {
    let nf = sc.win_present.len();
    debug_assert_eq!(cout.len(), nf);
    let mut n = 0usize;
    for (f, &present) in sc.win_present.iter().enumerate() {
        if present {
            n = n.max(sc.win_off[f + 1] - sc.win_off[f]);
        }
    }
    let total_len = nf * n;
    sc.x.clear();
    sc.x.resize(total_len, 0.0);
    for (f, &present) in sc.win_present.iter().enumerate() {
        if present {
            let src = &sc.win_vals[sc.win_off[f]..sc.win_off[f + 1]];
            let dst = &mut sc.x[f * n..f * n + src.len()];
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v as f64;
            }
        }
    }
    sc.total.clear();
    sc.total
        .extend((0..n).map(|k| (0..nf).map(|f| sc.x[f * n + k]).sum::<f64>()));
    sc.rest.clear();
    sc.rest.reserve(n);
    for (slot, out_c) in cout.iter_mut().enumerate() {
        if !sc.win_present[slot] {
            *out_c = f64::NAN;
            continue;
        }
        let row = &sc.x[slot * n..(slot + 1) * n];
        sc.rest.clear();
        for (&t, &v) in sc.total.iter().zip(row) {
            sc.rest.push(t - v);
        }
        *out_c = crate::stats::pearson(row, &sc.rest);
    }
}

/// Reference `window_correlations` kept for direct bit-identity tests.
#[cfg(test)]
fn window_correlations(windows: &[Option<Vec<f32>>]) -> Vec<f64> {
    let n = windows.iter().flatten().map(|w| w.len()).max().unwrap_or(0);
    let mut x = vec![vec![0.0f64; n]; windows.len()];
    for (row, w) in x.iter_mut().zip(windows) {
        if let Some(w) = w {
            for (d, &v) in row.iter_mut().zip(w) {
                *d = v as f64;
            }
        }
    }
    let total: Vec<f64> = (0..n).map(|k| x.iter().map(|r| r[k]).sum()).collect();
    windows
        .iter()
        .zip(&x)
        .map(|(w, row)| {
            if w.is_none() {
                return f64::NAN;
            }
            let rest: Vec<f64> = total.iter().zip(row).map(|(t, v)| t - v).collect();
            crate::stats::pearson(row, &rest)
        })
        .collect()
}

/// Top-N sum with the fragment ranking chosen by `selection`. `observed_area`
/// delegates to [`summarize_fragment_areas`] (legacy, byte-identical); `predicted`
/// ranks the positive finite areas by library intensity and sums the top N.
///
/// The areas and their library intensities arrive as two parallel slices of one
/// candidate's fragment rows rather than a `Vec<(f64, f32)>`, because [`run`] holds them
/// as flat per-candidate slices of one buffer each. `None` is a candidate with no
/// chromatogram row at all.
fn select_fragment_areas(
    areas: Option<(&[f64], &[f32])>,
    top_n: usize,
    selection: FragmentSelection,
) -> (Option<f64>, usize, &'static str) {
    match selection {
        FragmentSelection::ObservedArea => summarize_fragment_areas(areas.map(|a| a.0), top_n),
        // `cross_run` reaches this ranking only as its fallback, for a candidate without a
        // fitted weight or without a positive weighted area in this run; `pattern_fit` and
        // `pattern_profile` when no pattern fit is applied.
        FragmentSelection::Predicted
        | FragmentSelection::CrossRun
        | FragmentSelection::PatternFit
        | FragmentSelection::PatternProfile => {
            let Some((areas, preds)) = areas else {
                return (None, 0, "no_fragment_traces");
            };
            let mut positive: Vec<(f64, f32)> = areas
                .iter()
                .copied()
                .zip(preds.iter().copied())
                // The ranking key must be finite too. `total_cmp` orders NaN ABOVE every
                // real value, so in the descending sort below a NaN predicted intensity
                // reached the front and was preferentially selected into the top N. The
                // absent-column case is unaffected: it substitutes 0.0, which is finite,
                // so every key ties and the area tie-break decides, as documented.
                .filter(|(area, pred)| area.is_finite() && *area > 0.0 && pred.is_finite())
                .collect();
            if positive.is_empty() {
                return (None, 0, "no_positive_fragment_area");
            }
            if top_n == 0 {
                return (None, 0, "no_fragments_selected");
            }
            positive.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.total_cmp(&a.0)));
            let used = positive.len().min(top_n);
            let quantity: f64 = positive.iter().take(used).map(|x| x.0).sum();
            if quantity.is_finite() && quantity > 0.0 {
                (Some(quantity), used, "quantified")
            } else {
                (None, used, "nonfinite_quantity")
            }
        }
    }
}

/// Elution-peak RT window `[lo, hi]` for one candidate, from the summed XIC across
/// all its fragment chromatograms. Fragments are aligned on the union of their RT
/// samples ordered by the f32 RT bit pattern: for the non-negative
/// RTs here the bit order matches the value order, so both the union axis and the
/// f64 summation order are fixed (determinism,
/// docs/14_build_test_deploy_gotchas.md). When a finite identification apex is
/// available, the nearest sampled RT anchors the outward
/// [`super::features::peak_bounds`] walk. This prevents a brighter off-apex
/// interferent from moving quantification to a different peak. Older scored
/// artifacts and missing/non-finite hints retain the legacy co-elution apex
/// detector. Returns an unbounded window when there are fewer than two distinct
/// RT samples (nothing to bound).
///
/// The union used to be built by inserting every sample into TWO `BTreeMap`s keyed
/// identically, one tree walk per sample each. It is now either a direct accumulation
/// (every row of the candidate shares one strictly increasing axis, which is what
/// extract's window grid writes, so the union IS that axis) or one stable sort of the
/// samples by RT bits. Both reduce each RT's f64 sum in the same order the tree did --
/// row order, then sample order -- so the profile, the apex and the bounds are
/// bit-identical.
fn uniform_strict_axis(rows: &[usize], store: &ChromStore) -> (Option<u32>, bool) {
    let mut shared: Option<u32> = None;
    let mut uniform = true;
    for &i in rows {
        let a = store.axis_id[i];
        if a == NO_AXIS {
            continue;
        }
        match shared {
            None => shared = Some(a),
            Some(s) if s == a => {}
            _ => {
                uniform = false;
                break;
            }
        }
    }
    (shared, uniform)
}

/// Fast path for fixed scan-only windows (`fixed_scan_halfwidth > 0 && fixed_window_s == 0.0`):
/// when all rows are `NO_AXIS`, or share one strict finite axis with a finite apex hint (or a
/// 1-sample strict axis), the peak walk is skipped completely because the fixed scan window
/// unconditionally replaces `(lo_rt, hi_rt)`. Returns `Some((lo_rt, hi_rt, apex, hint_axis_k))`.
#[allow(clippy::type_complexity)]
fn fast_fixed_apex(
    rows: &[usize],
    store: &ChromStore,
    apex_hint: Option<f64>,
) -> Option<(f64, f64, f64, Option<(u32, usize)>)> {
    let (shared, uniform) = uniform_strict_axis(rows, store);
    if shared.is_none() && uniform {
        return Some((f64::NEG_INFINITY, f64::INFINITY, f64::NAN, None));
    }
    let a = shared.filter(|&a| uniform && store.axis_strict[a as usize])?;
    let axis = store.axis(a);
    if axis.len() == 1 {
        return Some((
            f64::NEG_INFINITY,
            f64::INFINITY,
            axis[0] as f64,
            Some((a, 0)),
        ));
    }
    if axis.last().is_some_and(|x| x.is_finite()) {
        if let Some(hint) = apex_hint.filter(|v| v.is_finite()) {
            let ai = nearest_index(axis, hint, true);
            return Some((
                f64::NEG_INFINITY,
                f64::INFINITY,
                axis[ai] as f64,
                Some((a, ai)),
            ));
        }
    }
    None
}

fn peak_window_with_scratch(
    rows: &[usize],
    store: &ChromStore,
    frac: f64,
    grace: usize,
    apex_hint: Option<f64>,
    sc: &mut PeakWindowScratch,
) -> (f64, f64, f64) {
    // Does every non-empty row of this candidate sample the same strictly increasing
    // axis? An empty trace contributes no sample and so cannot widen the union.
    let (shared, uniform) = uniform_strict_axis(rows, store);
    let shared = shared.filter(|&a| uniform && store.axis_strict[a as usize]);
    let need_cnt = apex_hint.is_none_or(|v| !v.is_finite());

    sc.owned_axis.clear();
    if let Some(a) = shared {
        let n = store.axis(a).len();
        sc.prof.clear();
        sc.prof.resize(n, 0.0);
        if need_cnt {
            sc.cnt.clear();
            sc.cnt.resize(n, 0);
            for &i in rows {
                let tr = store.trace(i);
                let dst_p = &mut sc.prof[tr.offset..tr.offset + tr.vals.len()];
                let dst_c = &mut sc.cnt[tr.offset..tr.offset + tr.vals.len()];
                for ((acc, c), &v) in dst_p.iter_mut().zip(dst_c.iter_mut()).zip(tr.vals) {
                    *acc += v as f64;
                    if v > 0.0 {
                        *c += 1;
                    }
                }
            }
        } else {
            for &i in rows {
                let tr = store.trace(i);
                let dst = &mut sc.prof[tr.offset..tr.offset + tr.vals.len()];
                for (acc, &v) in dst.iter_mut().zip(tr.vals) {
                    *acc += v as f64;
                }
            }
        }
    } else {
        let total: usize = rows.iter().map(|&i| store.trace(i).len()).sum();
        sc.samples.clear();
        sc.samples.reserve(total);
        for &i in rows {
            let rts = store.rt(i);
            let tr = store.trace(i);
            for (k, &r) in rts.iter().enumerate() {
                sc.samples.push((r.to_bits(), tr.at(k)));
            }
        }
        // Stable, so within one RT the contributions keep their (row, sample) order --
        // the order the map accumulated them in.
        sc.samples.sort_by_key(|s| s.0);
        sc.prof.clear();
        if need_cnt {
            sc.cnt.clear();
        }
        let mut k = 0usize;
        while k < sc.samples.len() {
            let bits = sc.samples[k].0;
            let mut sum = 0.0f64;
            let mut c = 0u32;
            while k < sc.samples.len() && sc.samples[k].0 == bits {
                let val = sc.samples[k].1;
                sum += val as f64;
                if need_cnt && val > 0.0 {
                    c += 1;
                }
                k += 1;
            }
            sc.owned_axis.push(f32::from_bits(bits));
            sc.prof.push(sum);
            if need_cnt {
                sc.cnt.push(c);
            }
        }
    }
    let axis: &[f32] = match shared {
        Some(a) => store.axis(a),
        None => &sc.owned_axis,
    };
    if axis.len() < 2 {
        // Nothing to bound; apex is the lone RT if present, else NaN.
        let apex = axis.first().map_or(f64::NAN, |&r| r as f64);
        return (f64::NEG_INFINITY, f64::INFINITY, apex);
    }
    let axis_sorted = shared.is_some() || axis.windows(2).all(|w| w[0] < w[1]);
    let ai = if let Some(hint) = apex_hint.filter(|v| v.is_finite()) {
        // The identified apex need not exactly equal a chromatogram sample (for
        // example after serialization/calibration), so anchor to the nearest RT.
        nearest_index(axis, hint, axis_sorted)
    } else {
        // Legacy robust apex: among scans whose co-eluting-fragment count is
        // within 1 of the maximum ("-1 for robustness"), take the one with the
        // highest summed intensity. This rejects a lone tall interferent fragment
        // in favor of a region where many fragments co-elute. Falls back to the
        // summed argmax only if no scan has a fragment.
        let max_cnt = sc.cnt.iter().copied().max().unwrap_or(0);
        let thresh = max_cnt.saturating_sub(1).max(1);
        let mut ai = 0usize;
        let mut best = f64::NEG_INFINITY;
        let mut found = false;
        for (i, &v) in sc.prof.iter().enumerate() {
            if sc.cnt[i] >= thresh && v > best {
                best = v;
                ai = i;
                found = true;
            }
        }
        if !found {
            best = f64::NEG_INFINITY;
            for (i, &v) in sc.prof.iter().enumerate() {
                if v > best {
                    best = v;
                    ai = i;
                }
            }
        }
        ai
    };
    let (mut lo, mut hi) = super::features::peak_bounds(&sc.prof, ai, frac, grace);
    if lo == hi {
        if hi + 1 < sc.prof.len() {
            hi += 1;
        }
        lo = lo.saturating_sub(1);
    }
    (axis[lo] as f64, axis[hi] as f64, axis[ai] as f64)
}

#[cfg(test)]
fn peak_window(
    rows: &[usize],
    store: &ChromStore,
    frac: f64,
    grace: usize,
    apex_hint: Option<f64>,
) -> (f64, f64, f64) {
    let mut sc = PeakWindowScratch::default();
    peak_window_with_scratch(rows, store, frac, grace, apex_hint, &mut sc)
}

fn finite_option(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Whether a scored row is quantified: a target at or below the q threshold, or an
/// accepted match-between-runs transfer.
///
/// `is_decoy` is the one bit of the `label` column this stage ever tested (`label ==
/// "decoy"`, and anything that is neither spelling is treated as a target exactly as
/// before); it arrives from `TableFile::str_eq` rather than from a `String` per row.
fn passes_quant_filter(is_decoy: bool, q_value: f64, threshold: f64, transferred: bool) -> bool {
    if is_decoy {
        return false;
    }
    // A match-between-runs transfer is quantifiable on its own evidence: the MBR worker
    // has already applied `mbr.q_transfer` to accept it, and the q column selected here
    // is one MBR does not lower (see the call site). A decoy is still never quantified,
    // whatever its transfer status.
    transferred || (q_value.is_finite() && q_value <= threshold)
}

/// Select positive, finite fragment areas and sum the top N. Missing traces and
/// all-zero/non-finite traces are deliberately nullable, not quantitative zero:
/// zero would be indistinguishable from a measured biological absence and would
/// bias protein rollups and downstream ratios.
fn summarize_fragment_areas(
    areas: Option<&[f64]>,
    top_n: usize,
) -> (Option<f64>, usize, &'static str) {
    let Some(areas) = areas else {
        return (None, 0, "no_fragment_traces");
    };
    let mut positive: Vec<f64> = areas
        .iter()
        .copied()
        .filter(|area| area.is_finite() && *area > 0.0)
        .collect();
    if positive.is_empty() {
        return (None, 0, "no_positive_fragment_area");
    }
    if top_n == 0 {
        return (None, 0, "no_fragments_selected");
    }
    positive.sort_by(|a, b| b.total_cmp(a));
    let used = positive.len().min(top_n);
    let quantity: f64 = positive.iter().take(used).sum();
    if quantity.is_finite() && quantity > 0.0 {
        (Some(quantity), used, "quantified")
    } else {
        (None, used, "nonfinite_quantity")
    }
}

type ProteinBaseQuant = BTreeMap<String, BTreeMap<u32, f64>>;

/// Record one identified row for protein rollup. Multiple charge/mod precursor
/// rows belonging to the same base peptide contribute only their maximum
/// quantity, preventing repeated identifications from inflating Top-N. This max
/// is a single-run representative only; proper cross-run abundance estimation
/// must combine per-run quant tables rather than roll pooled scored rows here.
fn add_protein_base_quantity(
    groups: &mut ProteinBaseQuant,
    protein_group: &str,
    base_peptide_id: u32,
    quantity: Option<f64>,
) {
    // `entry` needs an owned key, so this allocated a `String` for every scored row even
    // though the group almost always exists already. Look it up first and allocate only
    // for a group that is new. The group is still created for an unquantifiable row: a
    // protein whose every peptide is unquantifiable is REPORTED, with status
    // `no_quantifiable_peptide`, not omitted.
    if !groups.contains_key(protein_group) {
        groups.insert(protein_group.to_string(), BTreeMap::new());
    }
    let bases = groups
        .get_mut(protein_group)
        .expect("the group was just inserted");
    if let Some(quantity) = quantity.filter(|v| v.is_finite() && *v > 0.0) {
        bases
            .entry(base_peptide_id)
            .and_modify(|current| *current = current.max(quantity))
            .or_insert(quantity);
    }
}

/// Roll up unique quantifiable base peptides. `n_peptides` is the number of
/// unique positive bases before Top-N truncation, not the number of precursor
/// rows and not the number selected into the sum.
fn rollup_protein_bases(
    bases: &BTreeMap<u32, f64>,
    rollup: RollupMethod,
    top_n: usize,
) -> (Option<f64>, usize, &'static str) {
    if bases.is_empty() {
        return (None, 0, "no_quantifiable_peptide");
    }
    let mut values: Vec<f64> = bases.values().copied().collect();
    values.sort_by(|a, b| b.total_cmp(a));
    let quantity: f64 = match rollup {
        RollupMethod::TopNSum => values.iter().take(top_n).sum(),
        RollupMethod::Sum => values.iter().sum(),
    };
    if quantity.is_finite() && quantity > 0.0 {
        (Some(quantity), bases.len(), "quantified")
    } else {
        (None, bases.len(), "no_quantifiable_peptide")
    }
}

/// Rows of the chromatogram table allowed to be in flight at once across the parallel
/// row-group readers, a cap on decoder work rather than on memory.
///
/// A row group is decoded into arrow arrays IN FULL before this stage's accepted-candidate
/// filter looks at a single row, so N readers hold N row groups of `rt` and `intensity`
/// whatever fraction of them is kept, and the per-span stores of one chunk wait alongside
/// them until they are merged.
///
/// A ROW COUNT DOES NOT BOUND BYTES. The row carries two list columns whose length is the
/// number of scans of the covering isolation window inside the candidate's RT window: 55.5
/// values, 444 bytes of f32, on the six-run HYE artifact, and tens of times that on a run
/// whose `w_rt` is wide or unbounded. 1 << 19 rows is 235 MB at the first and 8 GB at the
/// second, so the byte budget below is what actually bounds the buffers and this is only
/// the ceiling on how many groups may be decoded at once.
///
/// It is also why a table written before extract's `CHROM_ROW_GROUP_ROWS = 1 << 16`
/// (2026-09-04), whose row groups hold 1,048,576 rows, reads with a single reader: 32 of
/// those would be 14.9 GB, which trades a few seconds for a memory regression. One reader
/// is the floor in every case, and one reader is still one whole row group -- as the single
/// pass it falls back to also is.
const CHROM_ROWS_IN_FLIGHT: usize = 1 << 19;

/// Decoded arrow bytes the parallel readers may hold at once, estimated per row from the
/// file's own compressed size, which tracks the trace length as [`CHROM_ROWS_IN_FLIGHT`]
/// cannot. 256 MB is what 1 << 19 rows of the six-run HYE artifact came to, so the shipped
/// shape (65,536-row groups, 444 B per row) still plans the same eight readers; a run with
/// 30x longer traces falls to one reader instead of asking for 8 GB of buffers.
///
/// This budget is SPENT, not saved: the single reader it replaces held one 65,536-row group,
/// about 29 MB, so the parallel read costs about 204 MB of transient buffers on the HYE
/// shape, against the 60-105 MB of `String` spine the flat scored-column reads gave back.
/// The direction of quant's peak is therefore up, by roughly 100-145 MB on a stage that
/// already holds a ~355 MB store, in exchange for the 3-4x load measured by
/// `chromatogram_read_arms`. The per-span stores waiting to be merged are a third term:
/// negligible on the default path, where they hold the accepted few percent, and a second
/// copy of the chunk's rows under `--out-peak-bounds`, which keeps every row.
const CHROM_BYTES_IN_FLIGHT: u64 = 256 << 20;

/// Readers the byte budget allows for row groups of `widest` rows, using zero-I/O Parquet
/// footer list statistics on the projected RT and intensity columns divided across
/// `chains_in_flight()`. Ignores unprojected columns (such as 4D `im_trimmed` and `frag_mz`).
/// Returns `usize::MAX` when list statistics are unavailable so normal schema validation runs.
fn chrom_byte_readers(ch: &TableFile, layout: Layout, widest: usize, chains: usize) -> usize {
    let budget = (CHROM_BYTES_IN_FLIGHT / chains.max(1) as u64).max(1);
    let (Ok(rt_stats), Ok(int_stats)) = (
        ch.row_group_list_stats(layout.rt_column()),
        ch.row_group_list_stats(layout.intensity_column()),
    ) else {
        return usize::MAX;
    };
    let max_rg_bytes = rt_stats
        .iter()
        .zip(&int_stats)
        .filter(|(r, _)| r.rows > 0)
        .map(|(r, i)| {
            r.num_values
                .saturating_add(i.num_values)
                .saturating_mul(4)
                .saturating_add((r.rows as u64).saturating_mul(40))
        })
        .max()
        .unwrap_or(0);
    let per_group = if max_rg_bytes > 0 {
        max_rg_bytes
    } else {
        (widest as u64).saturating_mul(40).max(1)
    };
    (budget / per_group).max(1) as usize
}

/// Read the chromatogram table into one [`ChromStore`], row group by row group.
///
/// Row groups are disjoint, contiguous row spans of the file, so each is read into its own
/// store and the stores are concatenated in file order ([`ChromStore::append`]): the same
/// rows, in the same order, as the single pass this replaces. Two things follow, and they
/// are the whole point.
///
/// * The read runs in parallel, while both phases that consume the store already do
///   (`par_iter` over candidates). The load is most of quant's wall: on the six-file HYE
///   benchmark the stage is 9 s per file and the table is 802 MB of snappy decompressing
///   to 3.62 GB, all of it independent per row group.
/// * A row group whose `candidate_id` statistics hold no accepted id is never opened: its
///   `[min, max]` is tested against the sorted accepted ids ([`any_in_range`]), not only
///   against their overall range. On an unbanded run nearly every group holds an accepted
///   candidate, so this seldom fires; on a banded run, where a band's accepted ids are a
///   narrow slice of the library, it skips whole groups from the footer alone.
///
/// It falls back to a single pass when the footer offers no usable layout, when there is
/// one row group, and when the groups are large enough that neither parallelism nor
/// pruning would apply -- in which case the per-span copy would be pure loss. Which of the
/// two runs is therefore a function of `threads` and of the writer's row-group size, and
/// neither may reach the output: [`ChromStore::append`] rebuilds the single pass's store
/// exactly, axis ids included, which is what makes that safe.
#[allow(clippy::too_many_arguments)]
fn load_chromatograms(
    ch: &TableFile,
    has_pred: bool,
    want_mz: bool,
    want_frag_mz: bool,
    keep_all: bool,
    wanted: &CidSet,
    drop: &CidSet,
    path: &str,
    threads: usize,
) -> Result<ChromStore> {
    // The trace columns, whose names follow the layout, are added per table
    // ([`ChromRead::projection`]).
    let has_mz = want_mz && ch.has_column("frag_mz");
    let mut cols: Vec<&str> = Vec::with_capacity(4);
    cols.push("candidate_id");
    cols.push("frag_name");
    if has_pred {
        cols.push("predicted_intensity");
    }
    if want_frag_mz || has_mz {
        cols.push("frag_mz");
    }
    let read = ChromRead {
        cols: &cols,
        has_pred,
        has_mz,
        has_frag_mz: want_frag_mz,
        keep_all,
        wanted,
        drop,
        path,
    };
    // Load the offset index only when row selection may skip pages.
    let ch_owned;
    let ch = if !keep_all || !drop.is_empty() {
        ch_owned = ch.with_offset_index()?;
        &ch_owned
    } else {
        ch
    };
    let Some((spans, readers)) = chrom_spans(ch, keep_all, wanted, threads, path) else {
        return read.one_pass(ch);
    };
    let mut store = ChromStore::new();
    if readers <= 1 || spans.len() <= 1 {
        for span in &spans {
            let part = read.one_pass(span)?;
            if store.nrows() == 0 {
                store = part;
            } else {
                store.append(part)?;
            }
        }
    } else {
        // Ordered bounded worker pipeline: at most `window` active + ready span stores
        // are in memory at once, and the calling thread merges strictly in `0..spans.len()`
        // order as each span completes (avoiding chunk-barrier tail latency).
        use std::sync::{Condvar, Mutex};
        struct PipeState {
            next_claim: usize,
            next_merge: usize,
            failed_at: Option<usize>,
            panicked: bool,
            ready: Vec<Option<Result<ChromStore>>>,
        }
        struct PanicGuard<'a> {
            state: &'a Mutex<PipeState>,
            cvar: &'a Condvar,
        }
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    st.panicked = true;
                    self.cvar.notify_all();
                }
            }
        }
        let window = readers.min(spans.len());
        let state = Mutex::new(PipeState {
            next_claim: 0,
            next_merge: 0,
            failed_at: None,
            panicked: false,
            ready: (0..window).map(|_| None).collect(),
        });
        let cvar = Condvar::new();
        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|scope| {
            for w in 0..window {
                std::thread::Builder::new()
                    .name(format!("mumdia-chrom-{w}"))
                    .stack_size(crate::sched::WORKER_STACK_BYTES)
                    .spawn_scoped(scope, || loop {
                        let idx = {
                            let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                            loop {
                                if st.panicked
                                    || st.next_claim >= spans.len()
                                    || st.failed_at.is_some_and(|f| st.next_claim >= f)
                                {
                                    return;
                                }
                                if st.next_claim < st.next_merge + window {
                                    let i = st.next_claim;
                                    st.next_claim += 1;
                                    break i;
                                }
                                st = cvar.wait(st).unwrap_or_else(|p| p.into_inner());
                            }
                        };
                        let guard = PanicGuard {
                            state: &state,
                            cvar: &cvar,
                        };
                        let res = read.one_pass(&spans[idx]);
                        std::mem::drop(guard);
                        let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                        if res.is_err() {
                            st.failed_at = Some(st.failed_at.map_or(idx, |f| f.min(idx)));
                        }
                        st.ready[idx % window] = Some(res);
                        cvar.notify_all();
                    })
                    .expect("spawning a chromatogram reader worker");
            }
            let merge_guard = PanicGuard {
                state: &state,
                cvar: &cvar,
            };
            let mut next_merge = 0usize;
            while next_merge < spans.len() {
                let res = {
                    let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                    loop {
                        if let Some(r) = st.ready[next_merge % window].take() {
                            st.next_merge = next_merge + 1;
                            cvar.notify_all();
                            break Some(r);
                        }
                        if st.panicked
                            || st.failed_at.is_some_and(|f| next_merge > f)
                            || (st.failed_at.is_some() && next_merge >= st.next_claim)
                        {
                            break None;
                        }
                        st = cvar.wait(st).unwrap_or_else(|p| p.into_inner());
                    }
                };
                let Some(res) = res else {
                    break;
                };
                match res {
                    Ok(part) => {
                        if store.nrows() == 0 {
                            store = part;
                        } else if let Err(e) = store.append(part) {
                            let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                            st.failed_at =
                                Some(st.failed_at.map_or(next_merge, |f| f.min(next_merge)));
                            cvar.notify_all();
                            first_err = Some(e);
                            break;
                        }
                    }
                    Err(e) => {
                        first_err = Some(e);
                        break;
                    }
                }
                next_merge += 1;
            }
            std::mem::drop(merge_guard);
        });
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    store.shrink_to_fit();
    Ok(store)
}

/// Read the run's chromatogram tables, in order, into one store, with the store's row count
/// after each table.
///
/// One table is [`load_chromatograms`] exactly. Several tables (a grouped run's bands) are
/// read in order, each without its overlap losers ([`ChromTable::drop`]), and concatenated
/// with [`ChromStore::append`], which rebuilds across a file seam exactly what it rebuilds
/// across a row-group seam: a candidate whose rows continue from the end of one table into
/// the next dedups its RT axis as one pass over the joined rows would, and a table that
/// contributes no row leaves the open candidate open. So the store is the one the pooled
/// table (the same rows, losers dropped, spliced in band order) would give.
fn load_chrom_tables(
    tables: &[ChromTable],
    has_pred: bool,
    want_mz: bool,
    want_frag_mz: bool,
    keep_all: bool,
    wanted: &CidSet,
    threads: usize,
) -> Result<(ChromStore, Vec<usize>)> {
    let mut store = ChromStore::new();
    let mut table_end: Vec<usize> = Vec::with_capacity(tables.len());
    for (t, table) in tables.iter().enumerate() {
        let ch = TableFile::open(&table.path)?;
        let losers = CidSet::from_ids(&table.drop);
        let part = load_chromatograms(
            &ch,
            has_pred,
            want_mz,
            want_frag_mz,
            keep_all,
            wanted,
            &losers,
            &table.path,
            threads,
        )?;
        // The first table IS the store, which keeps a single table from being copied once
        // more than it always was.
        if t == 0 {
            store = part;
        } else {
            store.append(part)?;
        }
        table_end.push(store.nrows());
    }
    if tables.len() > 1 {
        store.shrink_to_fit();
    }
    if let Some(row) = store.first_misaligned_row() {
        let id = store.axis_id[row];
        anyhow::bail!(
            "quant: the chromatogram store pairs a row of candidate_id {} from {} with a \
             retention-time axis of {} (axis id {id}) and an intensity trace of {} points. \
             Every row's two traces were the same length when it was read, so this is an \
             inconsistency in how the axes were shared across row groups or tables, not a \
             malformed table; please report it with the table and the --threads value.",
            store.cid[row],
            tables[table_end.partition_point(|&e| e <= row)].path,
            store
                .axis_len(id)
                .map_or("no stored axis".to_string(), |n| format!("{n} points")),
            store.trace(row).len()
        );
    }
    Ok((store, table_end))
}

/// Pure planner parameterized by `chains` (number of concurrent per-run chains sharing the
/// process byte budget) so tests can assert scaling without mutating global state.
fn chrom_spans_for(
    ch: &TableFile,
    keep_all: bool,
    wanted: &CidSet,
    threads: usize,
    chains: usize,
) -> Option<(Vec<TableFile>, usize)> {
    // Footer only: no column data is touched here.
    let stats = ch.row_group_stats("candidate_id").ok()?;
    if stats.len() < 2 {
        return None;
    }
    let widest = stats.iter().map(|s| s.rows).max().unwrap_or(0).max(1);
    let byte_readers = match Layout::of(ch) {
        Ok(layout) => chrom_byte_readers(ch, layout, widest, chains),
        Err(_) => usize::MAX,
    };
    let readers = (CHROM_ROWS_IN_FLIGHT / widest)
        .min(byte_readers)
        .clamp(1, threads.max(1));
    // `keep_all` (`--out-peak-bounds`) wants every candidate, so nothing may be skipped.
    let accepted: Option<Vec<u32>> = if keep_all {
        None
    } else {
        Some(wanted.sorted_ids())
    };
    let mut spans = Vec::with_capacity(stats.len());
    let mut pruned = 0usize;
    let mut first = 0usize;
    let mut probe: Option<(usize, usize)> = None;
    for s in &stats {
        let start = first;
        first += s.rows;
        if s.rows == 0 {
            continue;
        }
        probe = probe.or(Some((start, s.rows)));
        if let (Some(ids), Some(gmin), Some(gmax)) = (&accepted, s.min, s.max) {
            if !any_in_range(ids, gmin, gmax) {
                pruned += 1;
                continue;
            }
        }
        spans.push(ch.span(start, s.rows).ok()?);
    }
    // One reader and nothing skipped is the single pass plus a copy per span.
    if readers < 2 && pruned == 0 {
        return None;
    }
    if spans.is_empty() {
        let (start, rows) = probe?;
        spans.push(ch.span(start, rows).ok()?);
    }
    Some((spans, readers))
}

/// Plan the chromatogram read as row-group spans, with the number to read concurrently, or
/// `None` to read the file in one pass. `threads` is the caller's rayon pool width; it is
/// a parameter rather than a `rayon::current_num_threads()` call inside so the plan can be
/// asserted on any host.
fn chrom_spans(
    ch: &TableFile,
    keep_all: bool,
    wanted: &CidSet,
    threads: usize,
    _path: &str,
) -> Option<(Vec<TableFile>, usize)> {
    chrom_spans_for(
        ch,
        keep_all,
        wanted,
        threads,
        crate::sched::chains_in_flight(),
    )
}

/// What one chromatogram read keeps, and how it reads it: shared by every span of a plan.
struct ChromRead<'a> {
    /// The columns read besides the trace columns, whose names follow each table's layout
    /// ([`ChromRead::projection`]).
    cols: &'a [&'a str],
    has_pred: bool,
    has_mz: bool,
    has_frag_mz: bool,
    keep_all: bool,
    wanted: &'a CidSet,
    /// Candidates whose rows this table does not contribute, even under `keep_all`: the
    /// overlap losers of a grouped run's band ([`ChromTable::drop`]).
    drop: &'a CidSet,
    path: &'a str,
}

impl ChromRead<'_> {
    /// Whether candidate `c`'s rows are stored.
    #[inline]
    fn keeps(&self, c: u32) -> bool {
        (self.keep_all || self.wanted.contains(c)) && !self.drop.contains(c)
    }
}

/// The typed columns of one decoded chromatogram batch, other than `candidate_id`.
struct ChromCols<'a> {
    name: &'a StringArray,
    rt: ListF32<'a>,
    int: ListF32<'a>,
    pred: Option<&'a Float32Array>,
    mz_f64: Option<&'a Float64Array>,
    mz_f32: Option<&'a Float32Array>,
    frag_mz: Option<&'a Float64Array>,
}

impl<'a> ChromCols<'a> {
    /// The columns of `b` by name, with the type checks and messages the single pass has
    /// always made, in its order (`frag_name`, `rt`, `intensity`, `predicted_intensity`,
    /// optional `frag_mz`; the two lists under their v2 names in a v2 table).
    fn of(
        b: &'a RecordBatch,
        has_pred: bool,
        has_mz: bool,
        has_frag_mz: bool,
        layout: Layout,
    ) -> Result<ChromCols<'a>> {
        let sch = b.schema();
        let ix = |n: &str| {
            sch.index_of(n)
                .map_err(|_| anyhow!("chromatogram table has no column '{n}'"))
        };
        let name = b
            .column(ix("frag_name")?)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("column 'frag_name' is not utf8"))?;
        let (rc, ic) = (layout.rt_column(), layout.intensity_column());
        let rt = ListF32::of(b.column(ix(rc)?), rc)?;
        let int = ListF32::of(b.column(ix(ic)?), ic)?;
        let pred = if has_pred {
            Some(
                b.column(ix("predicted_intensity")?)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| anyhow!("column 'predicted_intensity' is not f32"))?,
            )
        } else {
            None
        };
        let (mz_f64, mz_f32, frag_mz) = if has_frag_mz {
            let a = b
                .column(ix("frag_mz")?)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("chromatograms.frag_mz is not f64"))?;
            (has_mz.then_some(a), None, Some(a))
        } else if has_mz {
            let col = b.column(ix("frag_mz")?);
            if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                (Some(a), None, None)
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                (None, Some(a), None)
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };
        Ok(ChromCols {
            name,
            rt,
            int,
            pred,
            mz_f64,
            mz_f32,
            frag_mz,
        })
    }

    #[inline]
    fn mz_at(&self, k: usize) -> Option<f32> {
        if let Some(a) = self.mz_f64 {
            Some(if a.is_null(k) {
                f32::NAN
            } else {
                a.value(k) as f32
            })
        } else {
            self.mz_f32
                .map(|a| if a.is_null(k) { f32::NAN } else { a.value(k) })
        }
    }
}

impl ChromRead<'_> {
    /// One kept row, for candidate `c`, into `store`: its fragment name, its two traces,
    /// its predicted intensity (`0.0` when the table has none), and optional library m/z.
    ///
    /// The MS1 isotope XIC pseudo-traces (`frag_name` "ms1_*") are precursor channels, not
    /// fragment ions, so they are skipped. Zero, not NaN, for an absent `predicted_intensity`.
    #[allow(clippy::too_many_arguments)]
    fn push_row(
        &self,
        store: &mut ChromStore,
        c: u32,
        nm: &str,
        rt: &[f32],
        it: &[f32],
        pred: f32,
        mz: Option<f32>,
        frag_mz: Option<f64>,
    ) -> Result<()> {
        if rt.len() != it.len() {
            anyhow::bail!(
                "chromatogram row for candidate_id {c} has {} retention-time points \
                 but {} intensity points; every integration window is derived from \
                 the retention-time trace and applied to the intensity trace, so the \
                 two must be the same length in {}",
                rt.len(),
                it.len(),
                self.path
            );
        }
        if nm.starts_with("ms1_") {
            return Ok(());
        }
        store.push_with_mz(c, nm, pred, mz, frag_mz, rt, it)
    }

    /// One kept row of a v2 table ([`crate::chromatograms`]), through the span's decoder.
    #[allow(clippy::too_many_arguments)]
    fn push_v2_row(
        &self,
        store: &mut ChromStore,
        dec: &mut Decoder,
        last_v2_axis: &mut Option<(u32, u32)>,
        c: u32,
        nm: &str,
        stored: (&[f32], &[f32]),
        trace_offset: u32,
        trace_len: u32,
        pred: f32,
        mz: Option<f32>,
        frag_mz: Option<f64>,
    ) -> Result<()> {
        let (rt, it) = stored;
        if nm.starts_with("ms1_") {
            if !rt.is_empty() {
                *last_v2_axis = None;
            }
            return dec
                .skip(c, rt, it, trace_offset, trace_len)
                .with_context(|| format!("reading {}", self.path));
        }
        let rt_resolved = dec
            .axis(c, rt, it, trace_offset, trace_len)
            .with_context(|| format!("reading {}", self.path))?;
        let axis_id = if trace_len == 0 {
            store.open_candidate(c);
            NO_AXIS
        } else if rt.is_empty() {
            match *last_v2_axis {
                Some((lc, aid)) if lc == c && store.open_cid == Some(c) => aid,
                _ => {
                    let aid = store.axis_for(c, rt_resolved)?;
                    *last_v2_axis = Some((c, aid));
                    aid
                }
            }
        } else {
            let aid = store.axis_for(c, rt_resolved)?;
            *last_v2_axis = Some((c, aid));
            aid
        };
        store.push_trimmed_with_axis(
            c,
            nm,
            pred,
            axis_id,
            it,
            trace_offset,
            trace_len,
            frag_mz,
            mz,
        )
    }

    /// Validate all projected column names and types against the Parquet schema (zero I/O).
    fn validate_schema(&self, tf: &TableFile) -> Result<(Layout, Vec<&str>)> {
        let (layout, cols) = self.projection(tf)?;
        let empty = RecordBatch::new_empty(tf.schema.clone());
        let i_cid = empty
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow!("chromatogram table has no column 'candidate_id'"))?;
        empty
            .column(i_cid)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
        ChromCols::of(&empty, self.has_pred, self.has_mz, self.has_frag_mz, layout)?;
        if layout == Layout::V2 {
            TraceCols::of(&empty)?;
        }
        Ok((layout, cols))
    }

    /// The projection of `tf`: this read's columns, and the trace columns of its layout
    /// (`rt` and `intensity`, or the two v2 lists and the two v2 trace columns).
    fn projection(&self, tf: &TableFile) -> Result<(Layout, Vec<&str>)> {
        let layout = Layout::of(tf)?;
        let mut cols: Vec<&str> = self.cols.to_vec();
        // Once each: a name listed twice would be read twice.
        for &c in layout.trace_columns() {
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        Ok((layout, cols))
    }

    /// `(rows, keep)` runs over `tf`'s rows, from its `candidate_id` column alone, or `None`
    /// when every row is kept.
    fn kept_runs(&self, tf: &TableFile) -> Result<Option<Vec<(usize, bool)>>> {
        if self.keep_all && self.drop.is_empty() {
            return Ok(None);
        }
        let mut runs: Vec<(usize, bool)> = Vec::new();
        for b in tf.batches(Some(&["candidate_id"]), 1 << 16)? {
            let b = b?;
            let a = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
            // The raw slots, as the row loop's `a_cid.value(k)` reads them.
            for &c in a.values().iter() {
                let keep = self.keeps(c);
                match runs.last_mut() {
                    Some(r) if r.1 == keep => r.0 += 1,
                    _ => runs.push((1, keep)),
                }
            }
        }
        Ok((!runs.iter().all(|r| r.1)).then_some(runs))
    }

    /// One pass over the rows of `tf`, keeping the accepted candidates' rows.
    ///
    /// Validates the schema upfront (zero I/O), skips reading data altogether when zero rows
    /// are kept, and bypasses `batches_selected` / offset-index overhead when at least 25% of
    /// rows are kept (filtering in memory inside `read_rows`).
    fn one_pass(&self, tf: &TableFile) -> Result<ChromStore> {
        let (layout, cols) = self.validate_schema(tf)?;
        match self.kept_runs(tf)? {
            None => self.read_rows(tf, layout, &cols, None),
            Some(runs) => {
                let mut kept_rows = 0usize;
                let mut total_rows = 0usize;
                for &(len, keep) in &runs {
                    total_rows += len;
                    if keep {
                        kept_rows += len;
                    }
                }
                if kept_rows == 0 {
                    Ok(ChromStore::new())
                } else if kept_rows.saturating_mul(4) >= total_rows {
                    self.read_rows(tf, layout, &cols, None)
                } else {
                    self.read_rows(tf, layout, &cols, Some(&runs))
                }
            }
        }
    }

    /// [`ChromRead::one_pass`] over the rows `runs` selects (every row when `None`).
    fn read_rows(
        &self,
        tf: &TableFile,
        layout: Layout,
        cols: &[&str],
        runs: Option<&[(usize, bool)]>,
    ) -> Result<ChromStore> {
        let mut store = ChromStore::new();
        let mut dec = Decoder::new();
        let mut last_v2_axis: Option<(u32, u32)> = None;
        let reader = match runs {
            None => tf.batches(Some(cols), 4096)?,
            Some(runs) => tf.batches_selected(Some(cols), 4096, runs)?,
        };
        let i_cid = reader
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow!("chromatogram table has no column 'candidate_id'"))?;
        if runs.is_some() {
            let empty = RecordBatch::new_empty(reader.schema());
            ChromCols::of(&empty, self.has_pred, self.has_mz, self.has_frag_mz, layout)?;
            if layout == Layout::V2 {
                TraceCols::of(&empty)?;
            }
        }
        for b in reader {
            let b = b?;
            let a_cid = b
                .column(i_cid)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
            let v = ChromCols::of(&b, self.has_pred, self.has_mz, self.has_frag_mz, layout)?;
            let trace = match layout {
                Layout::V1 => None,
                Layout::V2 => Some(TraceCols::of(&b)?),
            };
            for k in 0..b.num_rows() {
                let c = a_cid.value(k);
                if !self.keeps(c) {
                    continue;
                }
                let nm = if v.name.is_null(k) {
                    ""
                } else {
                    v.name.value(k)
                };
                let rt = v.rt.row_slice(k, layout.rt_column())?;
                let it = v.int.row_slice(k, layout.intensity_column())?;
                let pred = v.pred.map_or(0.0, |a| a.value(k));
                let mz = v.mz_at(k);
                let frag_mz = v.frag_mz.map(|a| a.value(k));
                match &trace {
                    None => self.push_row(&mut store, c, nm, rt, it, pred, mz, frag_mz)?,
                    Some(t) => self.push_v2_row(
                        &mut store,
                        &mut dec,
                        &mut last_v2_axis,
                        c,
                        nm,
                        (rt, it),
                        t.offset(k),
                        t.len(k),
                        pred,
                        mz,
                        frag_mz,
                    )?,
                }
            }
        }
        Ok(store)
    }
}

/// [`run_hashed`], returning the rows of the peptide and protein-group tables (0 for a
/// table it was not asked to write).
pub fn run(p: QuantParams) -> Result<(u64, u64)> {
    let rows = |w: Option<Written>| w.map_or(0, |w| w.rows);
    run_hashed(p).map(|w| (rows(w.peptide), rows(w.protein)))
}

/// What `quant.q1_fragments` did to the chromatogram store ([`q1_apply`]).
struct Q1Applied {
    /// Per row of the store it built: left out of the quantity (a fragment that does not
    /// belong, of a candidate with at least `q1_min_belonging` that do).
    masked: Vec<bool>,
    /// Per candidate of its index.
    status: Vec<Q1Status>,
    masked_rows: u64,
    /// Candidates kept as extracted: without a psms_extracted row, whose decision does not
    /// match its chromatogram rows, with an axis point outside the sweep.
    no_decision: u64,
    mismatched: u64,
    unlocated: u64,
    model: mumdia_core::config::Q1FragModel,
    scans: usize,
}

impl Q1Applied {
    /// Candidate `ci`'s mask, `None` when none of its slots is masked.
    fn mask_of(&self, index: &CandIndex, ci: usize) -> Option<Vec<bool>> {
        let m: Vec<bool> = index.rows_of(ci).iter().map(|&i| self.masked[i]).collect();
        m.iter().any(|&b| b).then_some(m)
    }

    /// Candidate `ci`'s areas with its masked slots NaN (not ranked), `None` when none is
    /// masked.
    fn masked_areas(&self, index: &CandIndex, ci: usize, areas: &[f64]) -> Option<Vec<f64>> {
        let m = self.mask_of(index, ci)?;
        Some(
            index
                .slots(ci)
                .zip(m)
                .map(|(s, k)| if k { f64::NAN } else { areas[s] })
                .collect(),
        )
    }
}

/// Why [`q1_apply`] kept a candidate's traces as extracted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Q1Kept {
    NoDecision,
    Mismatched,
    OffSweep,
}

const Q1_COLLAPSE_CHUNK: usize = 4096;

type Q1AxisEntry = (u32, Vec<(u32, f64)>, Vec<f32>);

#[derive(Default)]
struct Q1Scratch {
    mzs: Vec<f64>,
    zs: Vec<i32>,
    ones: Vec<f64>,
    axes: Vec<Q1AxisEntry>,
}

enum CollapsedCand {
    OneAxis {
        crt: Vec<f32>,
        it_vals: Vec<f32>,
        it_off: Vec<usize>,
        mask: Vec<bool>,
        status: Q1Status,
    },
    MultiAxis {
        crts: Vec<Vec<f32>>,
        rt_axis_idx: Vec<Option<usize>>,
        it_vals: Vec<f32>,
        it_off: Vec<usize>,
        mask: Vec<bool>,
        status: Q1Status,
    },
    Kept(Q1Kept),
}

/// `quant.q1_fragments`: the store with every trace collapsed to one value per Q1 cycle
/// ([`q1quant::collapse_rt`] / [`q1quant::collapse_intensity_into`], weighted by the
/// transmission), the candidates in the same order and their rows in the same order, so
/// the index of the new store lists them as `index` did; and per row whether it is left
/// out of the quantity. Returns the loaded `SweepScans` only when `q1_cycle_halfwidth > 0`
/// and at least one candidate was kept uncollapsed.
fn q1_apply(
    p: &QuantParams,
    store: ChromStore,
    index: CandIndex,
    acc_cid: &[u32],
    acc_rank: &[i32],
) -> Result<(
    ChromStore,
    CandIndex,
    Q1Applied,
    Option<q1quant::SweepScans>,
)> {
    let inp = p.q1.ok_or_else(|| {
        anyhow!(
            "quant.q1_fragments needs the run's psms_extracted and spectra_ms2 \
             (mumdia quant --psms-extracted ... --spectra-ms2 ...)"
        )
    })?;
    if p.chromatograms.len() != 1 || !p.chromatograms[0].drop.is_empty() {
        anyhow::bail!(
            "quant.q1_fragments reads one whole chromatogram table, and this quant was given a \
             grouped run's band tables"
        );
    }
    let t0 = Instant::now();
    let psms_extracted = inp.psms_extracted.ok_or_else(|| {
        anyhow!(
            "quant.q1_fragments needs the run's psms_extracted \
             (mumdia quant --psms-extracted ...)"
        )
    })?;
    let model = q1quant::model_of_report(psms_extracted)?;
    let mut wanted_rank: Vec<i32> = vec![0; index.len()];
    if !acc_rank.is_empty() {
        let mut seen: Vec<bool> = vec![false; index.len()];
        for (k, &c) in acc_cid.iter().enumerate() {
            if let Some(ci) = index.find(c) {
                if !seen[ci] {
                    seen[ci] = true;
                    wanted_rank[ci] = acc_rank.get(k).copied().unwrap_or(0);
                }
            }
        }
    }
    let mut rows = q1quant::load_rows_indexed(psms_extracted, &index.cids, &wanted_rank)?;
    drop(wanted_rank);
    let sweep = q1quant::SweepScans::load(inp.spectra_ms2)?;
    let min_belong = p.cfg.q1_min_belonging;
    let name_charge: Vec<i32> = store
        .names
        .names
        .iter()
        .map(|n| super::q1frag::frag_charge_of(n))
        .collect();
    debug_assert_eq!(store.frag_mz.len(), store.nrows());

    let mut out = ChromStore::new();
    out.reserve_additional(store.nrows(), 0, index.len(), 0, false);
    let mut masked: Vec<bool> = Vec::with_capacity(store.nrows());
    let mut status: Vec<Q1Status> = Vec::with_capacity(index.len());
    let (mut no_decision, mut mismatched, mut unlocated) = (0u64, 0u64, 0u64);

    let n_cands = index.len();
    for chunk_lo in (0..n_cands).step_by(Q1_COLLAPSE_CHUNK) {
        let chunk_hi = (chunk_lo + Q1_COLLAPSE_CHUNK).min(n_cands);
        let chunk_rows = &rows[chunk_lo..chunk_hi];
        let per: Vec<CollapsedCand> = (chunk_lo..chunk_hi)
            .into_par_iter()
            .map_init(Q1Scratch::default, |sc, ci| {
                let rws = index.rows_of(ci);
                let Some(row) = chunk_rows[ci - chunk_lo].as_ref() else {
                    return CollapsedCand::Kept(Q1Kept::NoDecision);
                };
                if row.class.len() != rws.len() {
                    return CollapsedCand::Kept(Q1Kept::Mismatched);
                }
                sc.mzs.clear();
                sc.zs.clear();
                sc.ones.clear();
                sc.mzs.reserve(rws.len());
                sc.zs.reserve(rws.len());
                sc.ones.resize(rws.len(), 1.0);
                for &i in rws {
                    sc.mzs.push(store.frag_mz[i]);
                    sc.zs.push(name_charge[store.name_id[i] as usize]);
                }
                let cand = q1quant::cand_model_slices(&model, row, &sc.mzs, &sc.zs, &sc.ones);
                let mut first_axis: Option<u32> = None;
                let mut multi = false;
                for &i in rws {
                    let a = store.axis_id[i];
                    if a == NO_AXIS {
                        continue;
                    }
                    match first_axis {
                        None => first_axis = Some(a),
                        Some(a0) if a0 == a => {}
                        _ => {
                            multi = true;
                            break;
                        }
                    }
                }
                let restrict = row.n_belong() >= min_belong;
                let mask: Vec<bool> = row
                    .class
                    .iter()
                    .map(|&cl| restrict && cl as u8 != super::q1frag::BELONGS)
                    .collect();
                let st = if restrict {
                    Q1Status::Belonging
                } else {
                    Q1Status::Fallback
                };
                if !multi {
                    let Some(a0) = first_axis else {
                        return CollapsedCand::OneAxis {
                            crt: Vec::new(),
                            it_vals: Vec::new(),
                            it_off: vec![0; rws.len() + 1],
                            mask,
                            status: st,
                        };
                    };
                    let axis = store.axis(a0);
                    let Some(located) = sweep.locate_axis(axis, row.precursor_mz) else {
                        return CollapsedCand::Kept(Q1Kept::OffSweep);
                    };
                    let crt = q1quant::collapse_rt(&located, axis);
                    let mut it_vals: Vec<f32> = Vec::with_capacity(rws.len() * crt.len());
                    let mut it_off: Vec<usize> = Vec::with_capacity(rws.len() + 1);
                    it_off.push(0);
                    for (k, &i) in rws.iter().enumerate() {
                        if store.axis_id[i] != NO_AXIS {
                            let tr = store.trace(i);
                            q1quant::collapse_intensity_into(
                                &located,
                                |idx| tr.at(idx),
                                |t| q1quant::step_weight(&model, &cand, k, t),
                                &mut it_vals,
                            );
                        }
                        it_off.push(it_vals.len());
                    }
                    CollapsedCand::OneAxis {
                        crt,
                        it_vals,
                        it_off,
                        mask,
                        status: st,
                    }
                } else {
                    sc.axes.clear();
                    let mut rt_axis_idx: Vec<Option<usize>> = Vec::with_capacity(rws.len());
                    for &i in rws {
                        let a = store.axis_id[i];
                        if a == NO_AXIS {
                            rt_axis_idx.push(None);
                            continue;
                        }
                        let pos = if let Some(pos) = sc.axes.iter().position(|x| x.0 == a) {
                            pos
                        } else {
                            let axis = store.axis(a);
                            let Some(located) = sweep.locate_axis(axis, row.precursor_mz) else {
                                return CollapsedCand::Kept(Q1Kept::OffSweep);
                            };
                            let crt = q1quant::collapse_rt(&located, axis);
                            sc.axes.push((a, located, crt));
                            sc.axes.len() - 1
                        };
                        rt_axis_idx.push(Some(pos));
                    }
                    let mut it_vals: Vec<f32> = Vec::new();
                    let mut it_off: Vec<usize> = Vec::with_capacity(rws.len() + 1);
                    it_off.push(0);
                    for (k, &i) in rws.iter().enumerate() {
                        if let Some(pos) = rt_axis_idx[k] {
                            let tr = store.trace(i);
                            q1quant::collapse_intensity_into(
                                &sc.axes[pos].1,
                                |idx| tr.at(idx),
                                |t| q1quant::step_weight(&model, &cand, k, t),
                                &mut it_vals,
                            );
                        }
                        it_off.push(it_vals.len());
                    }
                    let crts = sc.axes.drain(..).map(|(_, _, crt)| crt).collect();
                    CollapsedCand::MultiAxis {
                        crts,
                        rt_axis_idx,
                        it_vals,
                        it_off,
                        mask,
                        status: st,
                    }
                }
            })
            .collect();

        for (offset, res) in per.into_iter().enumerate() {
            let ci = chunk_lo + offset;
            let c = index.cids[ci];
            let rws = index.rows_of(ci);
            match res {
                CollapsedCand::OneAxis {
                    crt,
                    it_vals,
                    it_off,
                    mask,
                    status: st,
                } => {
                    out.open_candidate(c);
                    let aid = out.axis_for(c, &crt)?;
                    for (k, &i) in rws.iter().enumerate() {
                        let row_aid = if store.axis_id[i] == NO_AXIS {
                            NO_AXIS
                        } else {
                            aid
                        };
                        let it = &it_vals[it_off[k]..it_off[k + 1]];
                        let len = u32::try_from(it.len()).map_err(|_| {
                            anyhow!("chromatogram trace for candidate_id {c} exceeds u32 length")
                        })?;
                        out.push_trimmed_with_axis(
                            c,
                            store.name(i),
                            store.pred[i],
                            row_aid,
                            it,
                            0,
                            len,
                            None,
                            store.mz.get(i).copied(),
                        )?;
                        masked.push(mask[k]);
                    }
                    status.push(st);
                }
                CollapsedCand::MultiAxis {
                    crts,
                    rt_axis_idx,
                    it_vals,
                    it_off,
                    mask,
                    status: st,
                } => {
                    out.open_candidate(c);
                    for (k, &i) in rws.iter().enumerate() {
                        let rt: &[f32] = match rt_axis_idx[k] {
                            Some(pos) => &crts[pos],
                            None => &[],
                        };
                        let it = &it_vals[it_off[k]..it_off[k + 1]];
                        out.push_with_mz(
                            c,
                            store.name(i),
                            store.pred[i],
                            store.mz.get(i).copied(),
                            None,
                            rt,
                            it,
                        )?;
                        masked.push(mask[k]);
                    }
                    status.push(st);
                }
                CollapsedCand::Kept(why) => {
                    for &i in rws {
                        let tr = store.trace(i);
                        out.push_trimmed(
                            c,
                            store.name(i),
                            store.pred[i],
                            store.rt(i),
                            tr.vals,
                            tr.offset as u32,
                            tr.len as u32,
                            None,
                            store.mz.get(i).copied(),
                        )?;
                        masked.push(false);
                    }
                    status.push(Q1Status::Uncollapsed);
                    match why {
                        Q1Kept::NoDecision => no_decision += 1,
                        Q1Kept::Mismatched => mismatched += 1,
                        Q1Kept::OffSweep => unlocated += 1,
                    }
                }
            }
        }
        for slot in &mut rows[chunk_lo..chunk_hi] {
            *slot = None;
        }
    }
    drop(rows);
    drop(store);
    out.shrink_to_fit();
    debug_assert_eq!(out.nrows(), index.slot_pred.len());
    let new_index = CandIndex {
        cids: index.cids,
        cand_off: index.cand_off,
        rows: (0..out.nrows()).collect(),
        slot_pred: index.slot_pred,
    };
    let masked_rows = masked.iter().filter(|&&b| b).count() as u64;
    let kept = no_decision + mismatched + unlocated;
    if kept > 0 {
        warn!(
            no_decision,
            mismatched_rows = mismatched,
            off_sweep = unlocated,
            "quant: q1_fragments kept some candidates' traces as extracted"
        );
    }
    let scans = sweep.len();
    info!(
        candidates = new_index.len(),
        belonging = status.iter().filter(|&&s| s == Q1Status::Belonging).count(),
        fallback = status.iter().filter(|&&s| s == Q1Status::Fallback).count(),
        kept_as_extracted = kept,
        masked_fragments = masked_rows,
        sweep_scans = scans,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "quant: traces collapsed to Q1 cycles (quant.q1_fragments)"
    );
    let keep_sweep = (p.cfg.q1_cycles() > 0 && kept > 0).then_some(sweep);
    Ok((
        out,
        new_index,
        Q1Applied {
            masked,
            status,
            masked_rows,
            no_decision,
            mismatched,
            unlocated,
            model,
            scans,
        },
        keep_sweep,
    ))
}

/// What `quant.q1_cycle_halfwidth` chose ([`q1_cycle_window`]).
struct CycleWindow {
    /// Per candidate of the index: its half-width in samples, `None` where
    /// `fixed_scan_halfwidth` applies (no sweep, no trace, or a sample off the sweep).
    half: Vec<Option<usize>>,
    /// The quant report's `q1_cycle_window` block.
    stats: serde_json::Value,
}

/// `quant.q1_cycle_halfwidth`: each candidate's fixed-window half-width in samples, the key's
/// cycles times its samples per cycle ([`q1quant::samples_per_cycle`] on the axis of its first
/// row with a trace), or the key itself for a candidate whose traces `quant.q1_fragments`
/// collapsed to one value per cycle. A run whose spectra record no Q1 sweep keeps
/// `fixed_scan_halfwidth` for every candidate, which the report says.
fn q1_cycle_window(
    p: &QuantParams,
    store: &ChromStore,
    index: &CandIndex,
    q1a: Option<&Q1Applied>,
    preloaded_sweep: Option<&q1quant::SweepScans>,
) -> Result<CycleWindow> {
    let k = p.cfg.q1_cycles();
    let spectra = p.q1.map(|q| q.spectra_ms2).ok_or_else(|| {
        anyhow!(
            "quant.q1_cycle_halfwidth reads the run's Q1 sweep from its spectra_ms2 \
             (mumdia quant --spectra-ms2 ...)"
        )
    })?;
    let t0 = Instant::now();
    if q1a.is_some_and(|a| a.no_decision + a.mismatched + a.unlocated == 0) {
        let n = index.len();
        let h = (n > 0).then_some(k as f64);
        let stats = json!({
            "cycles": k,
            "spectra_ms2": spectra,
            "applied": true,
            "candidates": n,
            "collapsed": n,
            "measured": 0,
            "fixed_scan_halfwidth_kept": 0,
            "samples_per_cycle_median": null,
            "halfwidth_min": h,
            "halfwidth_median": h,
            "halfwidth_max": h,
        });
        info!(
            cycles = k,
            candidates = n,
            collapsed = n,
            fixed_scan_halfwidth_kept = 0,
            samples_per_cycle_median = stats["samples_per_cycle_median"].as_f64(),
            halfwidth_median = stats["halfwidth_median"].as_f64(),
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "quant: fixed window in Q1 cycles (quant.q1_cycle_halfwidth)"
        );
        return Ok(CycleWindow {
            half: vec![Some(k); n],
            stats,
        });
    }
    let loaded_sweep: Option<q1quant::SweepScans>;
    let sweep = match preloaded_sweep {
        Some(s) => s,
        None => {
            loaded_sweep = q1quant::SweepScans::try_load(spectra)?;
            let Some(s) = loaded_sweep.as_ref() else {
                info!(
                    spectra_ms2 = spectra,
                    fixed_scan_halfwidth = p.cfg.fixed_scan_halfwidth,
                    "quant: quant.q1_cycle_halfwidth: the spectra record no Q1 sweep, so the fixed \
                     window keeps fixed_scan_halfwidth samples"
                );
                return Ok(CycleWindow {
                    half: vec![None; index.len()],
                    stats: json!({
                        "cycles": k,
                        "spectra_ms2": spectra,
                        "applied": false,
                        "reason": "the spectra record no Q1 sweep",
                    }),
                });
            };
            s
        }
    };
    // Per candidate: (half-width, samples per cycle where it was measured, collapsed).
    let per: Vec<(Option<usize>, Option<f64>, bool)> = (0..index.len())
        .into_par_iter()
        .map(|ci| {
            let collapsed = q1a.is_some_and(|a| a.status[ci] != Q1Status::Uncollapsed);
            if collapsed {
                return (Some(k), None, true);
            }
            let axis = index
                .rows_of(ci)
                .iter()
                .map(|&i| store.axis_id[i])
                .find(|&a| a != NO_AXIS);
            match axis.and_then(|a| q1quant::samples_per_cycle(sweep, store.axis(a))) {
                Some(spc) => (Some(q1quant::cycle_halfwidth(k, spc)), Some(spc), false),
                None => (None, None, false),
            }
        })
        .collect();
    let mut spc: Vec<f64> = per.iter().filter_map(|x| x.1).collect();
    let mut halves: Vec<f64> = per.iter().filter_map(|x| x.0.map(|h| h as f64)).collect();
    let collapsed = per.iter().filter(|x| x.2).count();
    let unlocated = per.iter().filter(|x| x.0.is_none()).count();
    let (h_min, h_max) = halves
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &h| {
            (a.min(h), b.max(h))
        });
    let stats = json!({
        "cycles": k,
        "spectra_ms2": spectra,
        "applied": true,
        "candidates": index.len(),
        "collapsed": collapsed,
        "measured": spc.len(),
        "fixed_scan_halfwidth_kept": unlocated,
        "samples_per_cycle_median": finite_option(quant_pattern::median(&mut spc)),
        "halfwidth_min": finite_option(h_min),
        "halfwidth_median": finite_option(quant_pattern::median(&mut halves)),
        "halfwidth_max": finite_option(h_max),
    });
    info!(
        cycles = k,
        candidates = index.len(),
        collapsed,
        fixed_scan_halfwidth_kept = unlocated,
        samples_per_cycle_median = stats["samples_per_cycle_median"].as_f64(),
        halfwidth_median = stats["halfwidth_median"].as_f64(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "quant: fixed window in Q1 cycles (quant.q1_cycle_halfwidth)"
    );
    Ok(CycleWindow {
        half: per.into_iter().map(|x| x.0).collect(),
        stats,
    })
}

/// `quant.pattern_source`: every stored row's library intensity replaced by (`predicted`)
/// or blended with (`blend`: the geometric mean) the `predicted_intensity` that `path`, a
/// library fragments table, holds for the row's `candidate_id` and fragment name (`name`,
/// or `frag_name` in a table without it). A row the table has no finite value for keeps its
/// own, and so does a blended row where either value is not above 0. Applied to the store
/// before anything reads it, so the window profile, the ranking and the pattern all see the
/// value the chromatogram table would have carried. Returns the rows that found a value.
fn apply_pattern_source(
    store: &mut ChromStore,
    path: &str,
    source: PatternSource,
) -> Result<usize> {
    let t = TableFile::open(path)?;
    let name_col = if t.has_column("name") {
        "name"
    } else {
        "frag_name"
    };
    let stored = CidSet::from_ids(&store.cid);
    let mut lib: HashMap<(u32, u32), f32> = HashMap::new();
    let cols = ["candidate_id", name_col, "predicted_intensity"];
    for b in t.batches(Some(&cols), 1 << 16)? {
        let b = b?;
        let col = |n: &str| {
            b.column_by_name(n)
                .ok_or_else(|| anyhow!("{path} has no column '{n}'"))
        };
        let cid = col("candidate_id")?
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("{path}: column 'candidate_id' is not u32"))?;
        let name = col(name_col)?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("{path}: column '{name_col}' is not utf8"))?;
        // f32 or f64 in a library; extract stores the f32.
        let pint = arrow::compute::cast(
            col("predicted_intensity")?,
            &arrow::datatypes::DataType::Float32,
        )
        .with_context(|| format!("{path}: column 'predicted_intensity'"))?;
        let pint = pint
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow!("{path}: column 'predicted_intensity' is not a float"))?;
        for k in 0..b.num_rows() {
            let c = cid.value(k);
            if !stored.contains(c) || !name.is_valid(k) || !pint.is_valid(k) {
                continue;
            }
            let v = pint.value(k);
            if let (true, Some(&n)) = (v.is_finite(), store.names.ids.get(name.value(k))) {
                lib.insert((c, n.into()), v);
            }
        }
    }
    let mut matched = 0usize;
    for row in 0..store.nrows() {
        let Some(&v) = lib.get(&(store.cid[row], store.name_id[row].into())) else {
            continue;
        };
        matched += 1;
        let own = store.pred[row];
        store.pred[row] = match source {
            PatternSource::Blend if own > 0.0 && v > 0.0 => {
                (f64::from(own) * f64::from(v)).sqrt() as f32
            }
            PatternSource::Blend => own,
            _ => v,
        };
    }
    Ok(matched)
}

/// The quant outputs as written and reported: row count and report content hash of each.
#[derive(Clone, Debug)]
pub struct QuantWritten {
    /// `Some` exactly when `QuantParams::out_peptide` was set.
    pub peptide: Option<Written>,
    /// `Some` exactly when `QuantParams::out_protein` was set.
    pub protein: Option<Written>,
    /// `Some` exactly when `QuantParams::out_fragment` was set.
    pub fragment: Option<Written>,
    /// `Some` exactly when `QuantParams::out_quant_fragments` was set.
    pub quant_fragments: Option<Written>,
}

const INLINE_APEX_MAX_ROWS: usize = 512_000;

/// Stream `(candidate_id, apex_rt)` keeping the first finite apex per candidate only for
/// wanted candidates while counting every candidate with a finite apex across the table.
fn load_scored_apex_streaming(
    ps: &TableFile,
    min_cid: u32,
    max_cid: u32,
    keep_all: bool,
    wanted: &CidSet,
) -> Result<(FastMap<u32, f64>, usize)> {
    let mut apex_by_cid: FastMap<u32, f64> = FastMap::default();
    let mut candidates_with_scored_apex = 0usize;
    if ps.nrows == 0 {
        return Ok((apex_by_cid, 0));
    }
    let mut scored_apex = CidSet::over_range(min_cid, max_cid);
    let mut row_off = 0usize;
    ps.for_each_batch(Some(&["candidate_id", "apex_rt"]), 1 << 16, |b| {
        let i_cid = b.schema().index_of("candidate_id")?;
        let i_apex = b.schema().index_of("apex_rt")?;
        let cid_arr = b
            .column(i_cid)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
        let apex_arr = b
            .column(i_apex)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow!("column 'apex_rt' is not f64"))?;
        mumdia_io::table::require_no_nulls(cid_arr, "candidate_id", ps.path(), row_off)?;
        let cids = cid_arr.values();
        if apex_arr.null_count() == 0 {
            let apexes = apex_arr.values();
            for (&c, &a) in cids.iter().zip(apexes.iter()) {
                if a.is_finite() && scored_apex.insert(c) {
                    candidates_with_scored_apex += 1;
                    if keep_all || wanted.contains(c) {
                        apex_by_cid.insert(c, a);
                    }
                }
            }
        } else {
            for (k, &c) in cids.iter().enumerate() {
                if apex_arr.is_null(k) {
                    continue;
                }
                let a = apex_arr.value(k);
                if a.is_finite() && scored_apex.insert(c) {
                    candidates_with_scored_apex += 1;
                    if keep_all || wanted.contains(c) {
                        apex_by_cid.insert(c, a);
                    }
                }
            }
        }
        row_off += b.num_rows();
        Ok(())
    })?;
    Ok((apex_by_cid, candidates_with_scored_apex))
}

/// Gather the 4-5 identity columns for strictly ascending `accepted` rows in a single pass.
/// Uses `batches_selected` on required-leaf tables when fewer than 25% of rows are accepted,
/// skips I/O altogether when zero rows are accepted on a required-leaf table, and scans all
/// rows with `require_no_nulls` on nullable external tables (matching `gather_rows`).
#[allow(clippy::type_complexity)]
fn gather_identity_cols(
    ps: &TableFile,
    accepted: &[usize],
    want_rank: bool,
) -> Result<(FlatStr, Vec<i32>, FlatStr, Vec<u32>, Vec<i32>)> {
    let read_rank = want_rank && ps.has_column("selected_peak_rank");
    let mut id_cols: Vec<&str> = Vec::with_capacity(5);
    id_cols.push("peptidoform");
    id_cols.push("charge");
    id_cols.push("protein_group");
    id_cols.push("base_peptide_id");
    if read_rank {
        id_cols.push("selected_peak_rank");
    }
    let check_type = |name: &str, want: &DataType, label: &str| -> Result<()> {
        let idx = ps
            .schema
            .index_of(name)
            .map_err(|_| anyhow!("missing column '{name}' in {}", ps.path()))?;
        let got = ps.schema.field(idx).data_type();
        if got != want {
            anyhow::bail!(
                "column '{name}' in {} is not {label} (found {got:?})",
                ps.path()
            );
        }
        Ok(())
    };
    check_type("peptidoform", &DataType::Utf8, "utf8")?;
    check_type("charge", &DataType::Int32, "i32")?;
    check_type("protein_group", &DataType::Utf8, "utf8")?;
    check_type("base_peptide_id", &DataType::UInt32, "u32")?;
    if read_rank {
        check_type("selected_peak_rank", &DataType::Int32, "i32")?;
    }

    let n = accepted.len();
    let mut pf_off = Vec::with_capacity(n + 1);
    pf_off.push(0usize);
    let mut pf_txt = String::new();
    let mut charge = Vec::with_capacity(n);
    let mut pg_off = Vec::with_capacity(n + 1);
    pg_off.push(0usize);
    let mut pg_txt = String::new();
    let mut base = Vec::with_capacity(n);
    let mut acc_rank = Vec::with_capacity(if read_rank { n } else { 0 });

    let push_str = |off: &mut Vec<usize>, txt: &mut String, a: &StringArray, k: usize| {
        txt.push_str(a.value(k));
        off.push(txt.len());
    };

    let all_req = ps.all_leaves_required();
    if all_req && accepted.is_empty() {
        return Ok((
            FlatStr {
                off: pf_off,
                txt: pf_txt,
            },
            charge,
            FlatStr {
                off: pg_off,
                txt: pg_txt,
            },
            base,
            acc_rank,
        ));
    }

    if all_req && n.saturating_mul(4) < ps.nrows {
        let mut runs: Vec<(usize, bool)> = Vec::new();
        let mut cursor = 0usize;
        for &row in accepted {
            if row > cursor {
                runs.push((row - cursor, false));
            }
            match runs.last_mut() {
                Some(last) if last.1 => last.0 += 1,
                _ => runs.push((1, true)),
            }
            cursor = row + 1;
        }
        if cursor < ps.nrows {
            runs.push((ps.nrows - cursor, false));
        }
        for b in ps.batches_selected(Some(&id_cols), 1 << 16, &runs)? {
            let b = b?;
            let sch = b.schema();
            let pf_a = b
                .column(sch.index_of("peptidoform")?)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            let z_a = b
                .column(sch.index_of("charge")?)
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow!("column 'charge' is not i32"))?;
            let pg_a = b
                .column(sch.index_of("protein_group")?)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow!("column 'protein_group' is not utf8"))?;
            let base_a = b
                .column(sch.index_of("base_peptide_id")?)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'base_peptide_id' is not u32"))?;
            let rank_a = if read_rank {
                Some(
                    b.column(sch.index_of("selected_peak_rank")?)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .ok_or_else(|| anyhow!("column 'selected_peak_rank' is not i32"))?,
                )
            } else {
                None
            };
            for k in 0..b.num_rows() {
                push_str(&mut pf_off, &mut pf_txt, pf_a, k);
                push_str(&mut pg_off, &mut pg_txt, pg_a, k);
            }
            charge.extend_from_slice(z_a.values());
            base.extend_from_slice(base_a.values());
            if let Some(ra) = rank_a {
                acc_rank.extend_from_slice(ra.values());
            }
        }
    } else {
        let mut next = 0usize;
        let mut row_off = 0usize;
        for b in ps.batches(Some(&id_cols), 1 << 16)? {
            let b = b?;
            let sch = b.schema();
            let pf_a = b
                .column(sch.index_of("peptidoform")?)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            let z_a = b
                .column(sch.index_of("charge")?)
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow!("column 'charge' is not i32"))?;
            let pg_a = b
                .column(sch.index_of("protein_group")?)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| anyhow!("column 'protein_group' is not utf8"))?;
            let base_a = b
                .column(sch.index_of("base_peptide_id")?)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'base_peptide_id' is not u32"))?;
            let rank_a = if read_rank {
                Some(
                    b.column(sch.index_of("selected_peak_rank")?)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .ok_or_else(|| anyhow!("column 'selected_peak_rank' is not i32"))?,
                )
            } else {
                None
            };
            if !all_req {
                mumdia_io::table::require_no_nulls(pf_a, "peptidoform", ps.path(), row_off)?;
                mumdia_io::table::require_no_nulls(z_a, "charge", ps.path(), row_off)?;
                mumdia_io::table::require_no_nulls(pg_a, "protein_group", ps.path(), row_off)?;
                mumdia_io::table::require_no_nulls(base_a, "base_peptide_id", ps.path(), row_off)?;
                if let Some(ra) = rank_a {
                    mumdia_io::table::require_no_nulls(
                        ra,
                        "selected_peak_rank",
                        ps.path(),
                        row_off,
                    )?;
                }
            }
            let end = row_off + b.num_rows();
            while next < n && accepted[next] < end {
                let k = accepted[next] - row_off;
                push_str(&mut pf_off, &mut pf_txt, pf_a, k);
                charge.push(z_a.value(k));
                push_str(&mut pg_off, &mut pg_txt, pg_a, k);
                base.push(base_a.value(k));
                if let Some(ra) = rank_a {
                    acc_rank.push(ra.value(k));
                }
                next += 1;
            }
            row_off = end;
        }
    }

    Ok((
        FlatStr {
            off: pf_off,
            txt: pf_txt,
        },
        charge,
        FlatStr {
            off: pg_off,
            txt: pg_txt,
        },
        base,
        acc_rank,
    ))
}

/// [`run`], returning each output's row count and the content hash its report records, so
/// an orchestrator can record the artifacts without reading and hashing them again.
pub fn run_hashed(p: QuantParams) -> Result<QuantWritten> {
    let t0 = Instant::now();
    if p.chromatograms.is_empty() {
        anyhow::bail!("quant: no chromatogram table was given");
    }
    // No output may be one of the inputs (docs/31 F6).
    let mut inputs = vec![("--psms-scored", p.psms_scored)];
    inputs.extend(
        p.chromatograms
            .iter()
            .map(|t| ("--chromatograms", t.path.as_str())),
    );
    if let Some(q1) = &p.q1 {
        inputs.extend(q1.psms_extracted.map(|x| ("--psms-extracted", x)));
        inputs.push(("--spectra-ms2", q1.spectra_ms2));
    }
    inputs.extend(p.pattern_fragments.map(|x| ("--pattern-fragments", x)));
    if p.pattern_fragments.is_some() && p.cfg.pattern_source.is_extracted() {
        anyhow::bail!(
            "quant: --pattern-fragments was given, but quant.pattern_source = extracted \
             reads the chromatogram table's own intensities; set \
             quant.pattern_source = predicted or blend"
        );
    }
    if p.pattern_fragments.is_none() && !p.cfg.pattern_source.is_extracted() {
        warn!(
            pattern_source = ?p.cfg.pattern_source,
            "quant: quant.pattern_source needs a library fragments table (--pattern-fragments; \
             run-experiment passes the second pass's lib_fragments_predicted.parquet) and none \
             was given, so the chromatogram table's own intensities are read (extracted); they \
             differ from the library's only in a second pass's chromatograms"
        );
    }
    for out in [
        p.out_peptide,
        p.out_protein,
        p.out_fragment,
        p.out_peak_bounds,
        p.out_quant_fragments,
    ]
    .into_iter()
    .flatten()
    {
        mumdia_io::refuse_output_over_input(out, &inputs)?;
    }

    // Stream `psms_scored` once for the filter columns (plus `apex_rt` inline when keeping
    // all candidates or on <= 512k rows). Identity columns are gathered in one pass below.
    let ps = TableFile::open(p.psms_scored)?;
    let q_col_name = match p.cfg.q_filter {
        QuantQColumn::PeptideQ => "peptide_q_value",
        QuantQColumn::PrecursorQ => "precursor_q",
        QuantQColumn::PsmQ => "q_value",
        QuantQColumn::RunPsmQ => "run_psm_q",
    };
    let has_transferred = ps.has_column("is_transferred");
    if has_transferred {
        let idx = ps.schema.index_of("is_transferred")?;
        if ps.schema.field(idx).data_type() != &DataType::Boolean {
            anyhow::bail!(
                "quant: `is_transferred` of {} is present but not a boolean column; it is \
                 written by `mumdia mbr` and decides which rows are quantified",
                p.psms_scored
            );
        }
    }
    let has_f64_apex = ps
        .schema
        .index_of("apex_rt")
        .ok()
        .is_some_and(|i| ps.schema.field(i).data_type() == &DataType::Float64);
    let keep_all = p.out_peak_bounds.is_some() && p.cfg.bound_peak;
    let inline_apex = has_f64_apex && (keep_all || ps.nrows <= INLINE_APEX_MAX_ROWS);

    let expect_col_type = |name: &str, want: &DataType, label: &str| -> Result<()> {
        let idx = ps
            .schema
            .index_of(name)
            .map_err(|_| anyhow!("missing column '{name}' in {}", p.psms_scored))?;
        let got = ps.schema.field(idx).data_type();
        if got != want {
            anyhow::bail!(
                "column '{name}' in {} is not {label} (found {got:?})",
                p.psms_scored
            );
        }
        Ok(())
    };
    expect_col_type("candidate_id", &DataType::UInt32, "u32")?;
    {
        let idx = ps
            .schema
            .index_of("label")
            .map_err(|_| anyhow!("missing column 'label' in {}", p.psms_scored))?;
        let got = ps.schema.field(idx).data_type();
        let is_str = got == &DataType::Utf8
            || matches!(
                got,
                DataType::Dictionary(k, v) if **k == DataType::Int32 && **v == DataType::Utf8
            );
        if !is_str {
            anyhow::bail!(
                "column 'label' in {} is not utf8 (found {got:?})",
                p.psms_scored
            );
        }
    }
    expect_col_type(q_col_name, &DataType::Float64, "f64")?;

    let mut filter_cols: Vec<&str> = Vec::with_capacity(5);
    filter_cols.push("candidate_id");
    filter_cols.push("label");
    filter_cols.push(q_col_name);
    if has_transferred {
        filter_cols.push("is_transferred");
    }
    if inline_apex {
        filter_cols.push("apex_rt");
    }

    let mut accepted: Vec<usize> = Vec::new();
    let mut acc_cid: Vec<u32> = Vec::new();
    let mut n_transferred = 0usize;
    let mut min_cid = u32::MAX;
    let mut max_cid = 0u32;
    let mut apex_by_cid: FastMap<u32, f64> = FastMap::default();
    let mut label_is_decoy: Vec<Option<bool>> = Vec::new();
    let mut row_off = 0usize;
    let q_threshold = p.cfg.q_threshold;
    for b in ps.batches_dict(Some(&filter_cols), 1 << 16, &["label"])? {
        let b = b?;
        let sch = b.schema();
        let cid_arr = b
            .column(sch.index_of("candidate_id")?)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
        let label_col = b.column(sch.index_of("label")?);
        let label_view = StrBatch::of(label_col)
            .ok_or_else(|| anyhow!("column 'label' in {} is not utf8", p.psms_scored))?;
        let q_arr = b
            .column(sch.index_of(q_col_name)?)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow!("column '{q_col_name}' is not f64"))?;
        let xfer_arr = if has_transferred {
            Some(
                b.column(sch.index_of("is_transferred")?)
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| {
                        anyhow!(
                            "quant: `is_transferred` of {} is present but not a boolean column; \
                             it is written by `mumdia mbr` and decides which rows are quantified",
                            p.psms_scored
                        )
                    })?,
            )
        } else {
            None
        };
        let apex_arr = if inline_apex {
            Some(
                b.column(sch.index_of("apex_rt")?)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| anyhow!("column 'apex_rt' is not f64"))?,
            )
        } else {
            None
        };
        mumdia_io::table::require_no_nulls(cid_arr, "candidate_id", p.psms_scored, row_off)?;
        match &label_view {
            StrBatch::Plain(a) => {
                mumdia_io::table::require_no_nulls(a, "label", p.psms_scored, row_off)?;
            }
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                if let Some(nulls) = key_nulls {
                    if nulls.null_count() > 0 {
                        let bad = (0..keys.len()).find(|&k| nulls.is_null(k)).unwrap_or(0);
                        anyhow::bail!(
                            "column 'label' has NULL at row {} in {}",
                            row_off + bad,
                            p.psms_scored
                        );
                    }
                }
                label_is_decoy.clear();
                label_is_decoy.reserve(values.len());
                for k in 0..values.len() {
                    if values.is_null(k) {
                        label_is_decoy.push(None);
                    } else {
                        label_is_decoy.push(Some(values.value(k) == "decoy"));
                    }
                }
            }
        }
        if let Some(xa) = xfer_arr {
            mumdia_io::table::require_no_nulls(xa, "is_transferred", p.psms_scored, row_off)?;
        }
        let q_has_nulls = q_arr.null_count() > 0;
        let apex_has_nulls = apex_arr.is_some_and(|a| a.null_count() > 0);
        let cids = cid_arr.values();
        let q_vals = q_arr.values();
        for k in 0..b.num_rows() {
            let c = cids[k];
            if c < min_cid {
                min_cid = c;
            }
            if c > max_cid {
                max_cid = c;
            }
            let is_decoy = match &label_view {
                StrBatch::Plain(a) => a.value(k) == "decoy",
                StrBatch::Dict { keys, .. } => {
                    let key = keys[k];
                    if key < 0 {
                        anyhow::bail!(
                            "column 'label' has invalid dictionary key {key} at row {} in {}",
                            row_off + k,
                            p.psms_scored
                        );
                    }
                    match label_is_decoy.get(key as usize).copied().flatten() {
                        Some(d) => d,
                        None => anyhow::bail!(
                            "column 'label' has NULL at row {} in {}",
                            row_off + k,
                            p.psms_scored
                        ),
                    }
                }
            };
            let qv = if q_has_nulls && q_arr.is_null(k) {
                f64::NAN
            } else {
                q_vals[k]
            };
            let transferred = xfer_arr.is_some_and(|xa| xa.value(k));
            if transferred {
                n_transferred += 1;
            }
            if passes_quant_filter(is_decoy, qv, q_threshold, transferred) {
                accepted.push(row_off + k);
                acc_cid.push(c);
            }
            if let Some(aa) = apex_arr {
                if !(apex_has_nulls && aa.is_null(k)) {
                    let a = aa.value(k);
                    if a.is_finite() {
                        apex_by_cid.entry(c).or_insert(a);
                    }
                }
            }
        }
        row_off += b.num_rows();
    }
    if n_transferred > 0 {
        info!(
            transferred_psms = n_transferred,
            "quant: including match-between-runs transfers, which the selected q column \
             does not itself reflect"
        );
    }
    if let Some(n_sources) = pooled_source_count(&ps, p.psms_scored)? {
        if n_sources > 1 {
            anyhow::bail!(
                "quant: {} names a pooled scored table covering {n_sources} runs \
                 (column `source` has {n_sources} distinct values), but quantification \
                 keys on candidate_id alone and takes a single run's chromatograms. \
                 Quantifying it as-is would emit one identical row per run and make every \
                 cross-run ratio 1.00. Split the table by `source` first (this is what \
                 `mumdia run-experiment` does internally), then run quant once per run \
                 with that run's own chromatograms.",
                p.psms_scored
            );
        }
    }
    let (pform, charge, pg, base, acc_rank) =
        gather_identity_cols(&ps, &accepted, p.cfg.q1_fragments)?;
    // `quant.quant_confidence`: per-row identification q-value (`run_psm_q`, or `q_value` on
    // single-run scored tables without `run_psm_q`).
    let acc_run_q: Vec<f64> = if p.cfg.quant_confidence {
        if ps.has_column("run_psm_q") {
            ps.f64_rows("run_psm_q", &accepted)?
        } else if ps.has_column("q_value") {
            ps.f64_rows("q_value", &accepted)?
        } else {
            vec![1.0; accepted.len()]
        }
    } else {
        Vec::new()
    };
    drop(accepted);
    let wanted: CidSet = if keep_all {
        CidSet::empty()
    } else {
        CidSet::from_ids(&acc_cid)
    };
    let (apex_by_cid, candidates_with_scored_apex, apex_column_present) = if inline_apex {
        let total = apex_by_cid.len();
        if !keep_all {
            apex_by_cid.retain(|&c, _| wanted.contains(c));
            apex_by_cid.shrink_to_fit();
        }
        (apex_by_cid, total, true)
    } else if has_f64_apex {
        let (map, total) = load_scored_apex_streaming(&ps, min_cid, max_cid, keep_all, &wanted)?;
        (map, total, true)
    } else {
        warn!(
            psms_scored = p.psms_scored,
            "quant: scored table has no apex_rt column (pre-v3 artifact); every \
             quantity will be integrated around a RE-DETECTED apex, which reproduces \
             the identification apex only about half the time"
        );
        (FastMap::default(), 0, false)
    };
    drop(ps);
    // `predicted_intensity` is OPTIONAL. Probe each footer once and also record whether the
    // first table carries `frag_mz` for `quant.q1_fragments`.
    let mut has_pred: Option<bool> = None;
    let mut has_frag_mz = false;
    for (idx, t) in p.chromatograms.iter().enumerate() {
        let col_names = column_names(&t.path)?;
        let here = col_names.iter().any(|c| c == "predicted_intensity");
        if idx == 0 {
            has_frag_mz = col_names.iter().any(|c| c == "frag_mz");
        }
        match has_pred {
            Some(before) if before != here => anyhow::bail!(
                "quant: the chromatogram tables disagree on `predicted_intensity`: {} {} it \
                 and {} {}; tables read as one run must share one layout",
                p.chromatograms[0].path,
                if before { "carries" } else { "does not carry" },
                t.path,
                if here { "does" } else { "does not" },
            ),
            _ => has_pred = Some(here),
        }
    }
    let has_pred = has_pred.unwrap_or(false);
    // `cross_run` and the pattern rules rank by the same column wherever they fall back to
    // `predicted`, and the profile centre places the window on the top predicted fragments.
    if !has_pred
        && (p.cfg.fragment_selection.ranks_by_predicted()
            || p.cfg.window_centre == WindowCentre::Profile)
    {
        anyhow::bail!(
            "quant.fragment_selection = {:?} with quant.window_centre = {:?} reads the \
             `predicted_intensity` column (to rank fragments, or to place the profile \
             window), which {} does not carry. Re-run `extract` to write a current \
             chromatogram artifact, or set quant.fragment_selection = observed_area and \
             quant.window_centre = apex.",
            p.cfg.fragment_selection,
            p.cfg.window_centre,
            p.chromatograms[0].path
        );
    }
    if p.cfg.q1_fragments {
        let inp = p.q1.ok_or_else(|| {
            anyhow!(
                "quant.q1_fragments needs the run's psms_extracted and spectra_ms2 \
                 (mumdia quant --psms-extracted ... --spectra-ms2 ...)"
            )
        })?;
        if p.chromatograms.len() != 1 || !p.chromatograms[0].drop.is_empty() {
            anyhow::bail!(
                "quant.q1_fragments reads one whole chromatogram table, and this quant was given \
                 a grouped run's band tables"
            );
        }
        if inp.psms_extracted.is_none() {
            anyhow::bail!(
                "quant.q1_fragments needs the run's psms_extracted \
                 (mumdia quant --psms-extracted ...)"
            );
        }
        if !has_frag_mz {
            anyhow::bail!(
                "quant.q1_fragments weighs each fragment's steps by its isotope-conditional \
                 transmission, which needs the fragment m/z, and {} has no frag_mz column",
                p.chromatograms[0].path
            );
        }
    }
    // The cross-run export (first pass of the cross-run step, or `--export-cross-run`). It
    // has somewhere to go only with a fragment table.
    let export = p.export_cross_run && p.out_fragment.is_some();
    if export {
        info!("quant: writing the cross-run export (fragment_quant v5)");
    } else if p.cfg.needs_cross_run_fit() && p.cross_run.is_none() {
        info!(
            fragment_selection = ?p.cfg.fragment_selection,
            baseline_source = ?p.cfg.baseline_source,
            "quant: the cross-run step did not run (a single run, or quant without \
             --cross-run-from): fragment_selection = cross_run, pattern_fit or \
             pattern_profile falls back to predicted with top_n_fragments, \
             baseline_source = experiment to the per-run quantile, \
             baseline_subtract = auto to no background, and \
             fixed_scan_halfwidth_scale to fixed_scan_halfwidth"
        );
    }
    let pattern_fit: Option<&PatternFit> = p.cross_run.and_then(|x| x.pattern.as_ref());
    // The export pass that follows the background fit (`baseline_subtract = "auto"`, or the
    // experiment background, under a pattern rule) runs with a fit that holds no dispersion
    // yet: its tables are what the dispersion is fitted on.
    if p.cfg.fragment_selection.uses_pattern_fit()
        && p.cross_run.is_some()
        && pattern_fit.is_none()
        && !export
    {
        warn!(
            fragment_selection = ?p.cfg.fragment_selection,
            "quant: the cross-run step could not estimate the pattern dispersion (fewer than \
             3 runs share a candidate, or the runs do not vary); the rule falls back to \
             predicted with top_n_fragments"
        );
    }
    // Flat, grouped-by-candidate store (see [`ChromStore`]), read row group by row group
    // in parallel, table by table (see [`load_chrom_tables`]).
    let (mut store, table_end) = load_chrom_tables(
        p.chromatograms,
        has_pred,
        p.cfg.pattern_frag_cal && p.cfg.fragment_selection.uses_pattern_fit(),
        p.cfg.q1_fragments,
        keep_all,
        &wanted,
        rayon::current_num_threads(),
    )?;
    drop(wanted);
    // `quant.pattern_source`: before the index copies the library intensities.
    let pattern_rows = match p.pattern_fragments {
        Some(path) => {
            let matched = apply_pattern_source(&mut store, path, p.cfg.pattern_source)?;
            info!(
                pattern_source = ?p.cfg.pattern_source,
                pattern_fragments = path,
                rows = store.nrows(),
                matched,
                "quant: library intensities taken from the pattern fragments table"
            );
            Some((matched, store.nrows()))
        }
        None => None,
    };
    // `quant.trace_tol_min_snr`: the weak candidates, which keep the learned tolerance and
    // take the lower floor. Empty without the rule or without the cross-run fit.
    let weak: BTreeSet<u32> = match pattern_fit.filter(|_| p.cfg.snr_rule()) {
        Some(fit) => trace_tol::weak_candidates(&store, fit, p.cfg.trace_tol_min_snr),
        None => BTreeSet::new(),
    };
    // `quant.trace_tol_scale`: the zero samples re-read at the wider fragment tolerance,
    // before anything reads a trace. Off (1), the store is the one the table gave; under
    // the signal-to-noise rule the export pass reads the learned tolerance, which the rule's
    // quantities are fitted on.
    let (store, widened) = if p.cfg.widens_trace_tol() && !(p.cfg.snr_rule() && export) {
        let (s, w) = trace_tol::widen(&p, store, &weak)?;
        (s, Some(w))
    } else {
        (store, None)
    };
    // Group the fragment chromatogram rows by candidate, ascending by candidate id and in
    // table order within a candidate.
    let index = CandIndex::build(&store);
    if table_end.len() > 1 {
        let table_of = |row: usize| table_end.partition_point(|&e| e <= row);
        for ci in 0..index.len() {
            let rows = index.rows_of(ci);
            let (first, last) = (table_of(rows[0]), table_of(rows[rows.len() - 1]));
            if first != last {
                anyhow::bail!(
                    "quant: candidate_id {} has chromatogram rows in {} and in {}. A grouped \
                     run's band tables hold an overlap candidate in both bands, and the pool \
                     keeps it in one: pass the run's groups/overlap_losers.parquet \
                     (--overlap-losers), or quantify the pooled chromatograms.parquet that \
                     `mumdia pool --groups-dir` rebuilds.",
                    index.cids[ci],
                    p.chromatograms[first].path,
                    p.chromatograms[last].path
                );
            }
        }
    }
    // `quant.q1_fragments` (`stages::q1quant`): every trace collapsed to one value per Q1
    // cycle, and the fragments that do not belong masked where enough do.
    let (mut store, index, q1a, q1_sweep) = if p.cfg.q1_fragments {
        let (s, i, a, sw) = q1_apply(&p, store, index, &acc_cid, &acc_rank)?;
        (s, i, Some(a), sw)
    } else {
        (store, index, None, None)
    };
    drop(acc_rank);
    // `quant.q1_cycle_halfwidth`: each candidate's fixed-window half-width in samples, from its
    // samples per Q1 cycle. `None` with the key off.
    let cycle_win: Option<CycleWindow> = if p.cfg.q1_cycles() > 0 {
        Some(q1_cycle_window(
            &p,
            &store,
            &index,
            q1a.as_ref(),
            q1_sweep.as_ref(),
        )?)
    } else {
        None
    };
    drop(q1_sweep);
    {
        let mut parts = store.mem_parts();
        parts.push((
            "cand_index",
            crate::memlog::bytes_of(&index.rows)
                + crate::memlog::bytes_of(&index.slot_pred)
                + crate::memlog::bytes_of(&index.cids)
                + crate::memlog::bytes_of(&index.cand_off),
        ));
        crate::memlog::report("quant chromatogram store", &parts);
    }
    info!(
        chromatogram_rows = store.nrows(),
        candidates = index.len(),
        "quant: chromatograms loaded"
    );
    // Optional peak-window diagnostic: (candidate_id, lo_rt, hi_rt) for finite windows.
    let emit_bounds = p.out_peak_bounds.is_some() && p.cfg.bound_peak;
    let (mut pb_cid, mut pb_lo, mut pb_hi) = (Vec::new(), Vec::new(), Vec::new());

    // Phase 1 is folded into Phase 2 below (eliminating the `win` Vec allocation and letting
    // fixed scan-only windows bypass `peak_window_with_scratch` altogether via
    // `fast_fixed_apex`). Each worker reuses its own `Phase2Scratch`.
    let want_fixed = p.cfg.fixed_scan_halfwidth > 0 || p.cfg.fixed_window_s > 0.0;
    let fixed_scan_only = p.cfg.fixed_scan_halfwidth > 0 && p.cfg.fixed_window_s == 0.0;
    let baseline = if p.cfg.baseline_subtract.is_on() {
        Some((p.cfg.baseline_flank_scans, p.cfg.baseline_quantile))
    } else {
        None
    };
    let x_len = if export { index.rows.len() } else { 0 };
    let mut corr_by_slot: Vec<f64> = vec![f64::NAN; x_len];
    let mut flank_by_slot: Vec<f64> = vec![f64::NAN; x_len];
    let mut flank_h_by_slot: Vec<[f64; CROSS_RUN_HALFWIDTHS]> =
        vec![[f64::NAN; CROSS_RUN_HALFWIDTHS]; x_len];
    let profile_centre = p.cfg.window_centre == WindowCentre::Profile && want_fixed;
    let pattern_rule = p.cfg.fragment_selection.uses_pattern_fit() && want_fixed;
    let pattern_export = export && pattern_rule;
    let want_conf = p.cfg.quant_confidence && pattern_rule && pattern_fit.is_some() && !export;
    let p_len = if pattern_export { index.rows.len() } else { 0 };
    let mut parea_by_slot: Vec<f64> = vec![0.0; p_len];
    let mut pobs_by_slot: Vec<bool> = vec![false; p_len];
    let detail = p.out_quant_fragments.is_some();
    let d_len = if detail { index.rows.len() } else { 0 };
    let mut bg_by_slot: Vec<f64> = vec![f64::NAN; d_len];
    // When `pattern_rule && pattern_fit.is_some()`, `applied[ci].pattern` is set for every
    // candidate, so `select_row` never reads `area_by_slot`. Skip allocating and integrating
    // it unless an export, fragment table, or viewer detail table was requested.
    let skip_slot_areas =
        pattern_rule && pattern_fit.is_some() && !export && p.out_fragment.is_none() && !detail;
    let mut area_by_slot: Vec<f64> = if skip_slot_areas {
        Vec::new()
    } else {
        vec![0.0; index.rows.len()]
    };
    type Slots<'s> = (
        &'s mut [f64],
        &'s mut [f64],
        &'s mut [f64],
        &'s mut [[f64; CROSS_RUN_HALFWIDTHS]],
        &'s mut [f64],
        &'s mut [bool],
        &'s mut [f64],
    );
    let mut slices: Vec<Slots> = Vec::with_capacity(index.len());
    {
        let mut rest: &mut [f64] = &mut area_by_slot;
        let mut crest: &mut [f64] = &mut corr_by_slot;
        let mut frest: &mut [f64] = &mut flank_by_slot;
        let mut hrest: &mut [[f64; CROSS_RUN_HALFWIDTHS]] = &mut flank_h_by_slot;
        let mut prest: &mut [f64] = &mut parea_by_slot;
        let mut orest: &mut [bool] = &mut pobs_by_slot;
        let mut brest: &mut [f64] = &mut bg_by_slot;
        for ci in 0..index.len() {
            let n = index.cand_off[ci + 1] - index.cand_off[ci];
            let na = if skip_slot_areas { 0 } else { n };
            let nx = if export { n } else { 0 };
            let np = if pattern_export { n } else { 0 };
            let nd = if detail { n } else { 0 };
            let (head, tail) = rest.split_at_mut(na);
            let (chead, ctail) = crest.split_at_mut(nx);
            let (fhead, ftail) = frest.split_at_mut(nx);
            let (hhead, htail) = hrest.split_at_mut(nx);
            let (phead, ptail) = prest.split_at_mut(np);
            let (ohead, otail) = orest.split_at_mut(np);
            let (bhead, btail) = brest.split_at_mut(nd);
            slices.push((head, chead, fhead, hhead, phead, ohead, bhead));
            rest = tail;
            crest = ctail;
            frest = ftail;
            hrest = htail;
            prest = ptail;
            orest = otail;
            brest = btail;
        }
    }
    // The second pass of the cross-run step: the experiment background per (candidate,
    // fragment) and the halfwidth per candidate.
    let pooled_bg = p.cross_run.and_then(|x| x.background.as_ref());
    let halfwidths = p.cross_run.and_then(|x| x.halfwidth.as_ref());
    let pattern_bg = pattern_rule && pooled_bg.is_some();
    let auto_decision = p.cross_run.and_then(|x| x.baseline_auto.as_ref());
    let zero_stat = export || auto_decision.is_some();
    // Precompute tiny `NameTab` -> cross-run CSR fragment-id maps once before Phase 2.
    let bg_frag_map: Vec<Option<u16>> = match pooled_bg {
        Some(bg) => store.names.names.iter().map(|n| bg.frag_id_of(n)).collect(),
        None => Vec::new(),
    };
    let obs_frag_map: Vec<Option<u16>> = match pattern_fit {
        Some(pf) => store
            .names
            .names
            .iter()
            .map(|n| pf.observed.frag_id_of(n))
            .collect(),
        None => Vec::new(),
    };
    // Per candidate: integration bounds/apex, export peak HWHM, bg fallback count, pattern fit.
    let mut applied: Vec<Applied> = slices
        .par_iter_mut()
        .enumerate()
        .map_init(
            Phase2Scratch::default,
            |sc, (ci, (out, cout, fout, hout, pout, oout, bout))| {
                let c = index.cids[ci];
                let rows = index.rows_of(ci);
                let cmask: Option<Vec<bool>> = q1a.as_ref().and_then(|a| a.mask_of(&index, ci));
                let mut fast_hint: Option<(u32, usize)> = None;
                let (lo_rt, hi_rt, integration_apex) = if !p.cfg.bound_peak {
                    let apex = if want_fixed {
                        apex_by_cid.get(&c).copied().unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                    (f64::NEG_INFINITY, f64::INFINITY, apex)
                } else if fixed_scan_only {
                    let hint = apex_by_cid.get(&c).copied();
                    if let Some((lo, hi, apex, fh)) = fast_fixed_apex(rows, &store, hint) {
                        fast_hint = fh;
                        (lo, hi, apex)
                    } else {
                        peak_window_with_scratch(
                            rows,
                            &store,
                            p.cfg.peak_fraction,
                            p.cfg.peak_grace,
                            hint,
                            &mut sc.peak,
                        )
                    }
                } else {
                    peak_window_with_scratch(
                        rows,
                        &store,
                        p.cfg.peak_fraction,
                        p.cfg.peak_grace,
                        apex_by_cid.get(&c).copied(),
                        &mut sc.peak,
                    )
                };
                let fixed = want_fixed && integration_apex.is_finite();
                let mut flo = f64::INFINITY;
                let mut fhi = f64::NEG_INFINITY;
                let half = halfwidths
                    .and_then(|m| m.get(c))
                    .or_else(|| cycle_win.as_ref().and_then(|w| w.half[ci]))
                    .unwrap_or(p.cfg.fixed_scan_halfwidth);
                let mut summed = [0.0f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1];
                let mut conf_flank: Vec<f64> = if want_conf {
                    vec![f64::NAN; rows.len()]
                } else {
                    Vec::new()
                };
                let mut bg_fallback = 0u32;
                let mut zero_counts: Vec<(u16, u16)> = Vec::new();
                let cand_bg = pooled_bg.and_then(|m| m.candidate_slice(c));
                let level = |i: usize| -> f32 {
                    let Some(bg_slice) = cand_bg else {
                        return 0.0;
                    };
                    let Some(fid) = bg_frag_map[store.name_id[i] as usize] else {
                        return 0.0;
                    };
                    lookup_level(bg_slice, fid).map_or(0.0, |b| b as f32)
                };
                let (cand_axis, cand_k) = if fixed && (profile_centre || pattern_rule) {
                    match fast_hint {
                        Some((a, ai)) => (Some(a), Some(ai)),
                        None => {
                            let ca = rows
                                .iter()
                                .map(|&i| store.axis_id[i])
                                .find(|&a| a != NO_AXIS);
                            let ck = ca.map(|a| {
                                nearest_index(store.axis(a), integration_apex, store.rt_sorted)
                            });
                            (ca, ck)
                        }
                    }
                } else {
                    (None, None)
                };
                let shift: isize = match (cand_axis, cand_k) {
                    (Some(a), Some(k)) if profile_centre => {
                        let preds = &index.slot_pred[index.slots(ci)];
                        let masked_preds: Vec<f32> = match &cmask {
                            Some(m) => preds
                                .iter()
                                .zip(m)
                                .map(|(&v, &k)| if k { f32::NAN } else { v })
                                .collect(),
                            None => Vec::new(),
                        };
                        let slots = quant_pattern::top_predicted_slots(
                            if cmask.is_some() {
                                &masked_preds
                            } else {
                                preds
                            },
                            quant_pattern::PROFILE_FRAGMENTS,
                        );
                        let mut prof = [0.0f64; 2 * quant_pattern::PROFILE_SPAN + 1];
                        let scaled = p.cfg.profile_centre_scaled;
                        for &sl in &slots {
                            let i = rows[sl];
                            if store.axis_id[i] != a {
                                continue;
                            }
                            let it = store.trace(i);
                            let b = if pattern_bg { level(i) } else { 0.0 };
                            let pw = if scaled {
                                (preds[sl].max(0.0) as f64).sqrt()
                            } else {
                                1.0
                            };
                            for (j, acc) in prof.iter_mut().enumerate() {
                                if let Some(idx) = (k + j).checked_sub(quant_pattern::PROFILE_SPAN)
                                {
                                    if let Some(v) = it.get(idx) {
                                        if v.is_finite() {
                                            let v = if pattern_bg { (v - b).max(0.0) } else { v };
                                            if scaled {
                                                *acc += pw
                                                    * (v.max(0.0) as f64)
                                                        .powf(quant_pattern::PROFILE_SHIFT_POWER);
                                            } else {
                                                *acc += v as f64;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        quant_pattern::profile_shift(&prof)
                    }
                    _ => 0,
                };
                let centre_on = |k: usize, len: usize| -> usize {
                    (k as isize + shift).clamp(0, len.saturating_sub(1) as isize) as usize
                };
                if skip_slot_areas {
                    if fixed {
                        let mut cached_bounds: Option<(u32, Option<(usize, usize)>)> = None;
                        for (slot, &i) in rows.iter().enumerate() {
                            let a_id = store.axis_id[i];
                            let rt = store.axis(a_id);
                            let window = match cached_bounds {
                                Some((ca, w)) if ca == a_id => w,
                                _ => {
                                    let near = match (cand_axis, cand_k) {
                                        (Some(ca), Some(ck)) if a_id == ca => Some(ck),
                                        _ => fast_hint
                                            .filter(|&(fa, _)| fa == a_id)
                                            .map(|(_, fk)| fk),
                                    };
                                    let w = if profile_centre {
                                        let k = near.unwrap_or_else(|| {
                                            nearest_index(rt, integration_apex, store.rt_sorted)
                                        });
                                        scan_window_at(rt.len(), centre_on(k, rt.len()), half)
                                    } else if fixed_scan_only {
                                        let k = near.unwrap_or_else(|| {
                                            nearest_index(rt, integration_apex, store.rt_sorted)
                                        });
                                        scan_window_at(rt.len(), k, half)
                                    } else {
                                        fixed_window_indices(
                                            rt,
                                            integration_apex,
                                            half,
                                            p.cfg.fixed_window_s,
                                            store.rt_sorted,
                                        )
                                    };
                                    if cached_bounds.is_none() || cand_axis == Some(a_id) {
                                        cached_bounds = Some((a_id, w));
                                    }
                                    w
                                }
                            };
                            if let Some((lo, hi)) = window {
                                flo = flo.min(rt[lo] as f64);
                                fhi = fhi.max(rt[hi - 1] as f64);
                                if zero_stat {
                                    let zc = flank_zero_counts_trimmed(
                                        store.trace(i),
                                        lo,
                                        hi,
                                        p.cfg.baseline_flank_scans,
                                    );
                                    if zc.1 > 0 {
                                        zero_counts.push(zc);
                                    }
                                }
                                if want_conf {
                                    let fm = flank_mean(
                                        store.trace(i),
                                        lo,
                                        hi,
                                        p.cfg.baseline_flank_scans,
                                    );
                                    conf_flank[slot] = fm;
                                    let k = match (cand_axis, cand_k) {
                                        (Some(ca), Some(ck)) if a_id == ca => ck,
                                        _ => fast_hint.filter(|&(fa, _)| fa == a_id).map_or_else(
                                            || nearest_index(rt, integration_apex, store.rt_sorted),
                                            |(_, fk)| fk,
                                        ),
                                    };
                                    let b = if fm.is_finite() { fm } else { 0.0 };
                                    let it = store.trace(i);
                                    for (d, acc) in summed.iter_mut().enumerate() {
                                        if let Some(idx) =
                                            (k + d).checked_sub(CROSS_RUN_HALFWIDTH_MAX)
                                        {
                                            if let Some(x) = it.get(idx) {
                                                *acc += (x as f64 - b).max(0.0);
                                            }
                                        }
                                    }
                                }
                                if pooled_bg.is_some() {
                                    let has_bg = cand_bg
                                        .and_then(|bg_slice| {
                                            let fid = bg_frag_map[store.name_id[i] as usize]?;
                                            lookup_level(bg_slice, fid)
                                        })
                                        .is_some();
                                    if !has_bg {
                                        bg_fallback += 1;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    if export && fixed {
                        sc.corr.clear();
                    }
                    for (slot, &i) in rows.iter().enumerate() {
                        let rt = store.rt(i);
                        let it = store.trace(i);
                        out[slot] = if fixed {
                            let mut near: Option<usize> = match (cand_axis, cand_k) {
                                (Some(a), Some(k)) if store.axis_id[i] == a => Some(k),
                                _ => fast_hint
                                    .filter(|&(fa, _)| store.axis_id[i] == fa)
                                    .map(|(_, fk)| fk),
                            };
                            let window = if profile_centre {
                                let k = *near.get_or_insert_with(|| {
                                    nearest_index(rt, integration_apex, store.rt_sorted)
                                });
                                scan_window_at(rt.len(), centre_on(k, rt.len()), half)
                            } else if fixed_scan_only {
                                if let Some(k) = near {
                                    scan_window_at(rt.len(), k, half)
                                } else {
                                    fixed_window_indices(
                                        rt,
                                        integration_apex,
                                        half,
                                        0.0,
                                        store.rt_sorted,
                                    )
                                }
                            } else {
                                fixed_window_indices(
                                    rt,
                                    integration_apex,
                                    half,
                                    p.cfg.fixed_window_s,
                                    store.rt_sorted,
                                )
                            };
                            match window {
                                Some((lo, hi)) => {
                                    flo = flo.min(rt[lo] as f64);
                                    fhi = fhi.max(rt[hi - 1] as f64);
                                    if zero_stat {
                                        let zc = flank_zero_counts_trimmed(
                                            it,
                                            lo,
                                            hi,
                                            p.cfg.baseline_flank_scans,
                                        );
                                        if zc.1 > 0 {
                                            zero_counts.push(zc);
                                        }
                                    }
                                    if export {
                                        let flank = p.cfg.baseline_flank_scans;
                                        fout[slot] = flank_mean(it, lo, hi, flank);
                                        let k = *near.get_or_insert_with(|| {
                                            nearest_index(rt, integration_apex, store.rt_sorted)
                                        });
                                        let hs = CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX;
                                        for (j, h) in hs.enumerate() {
                                            hout[slot][j] = scan_window_at(rt.len(), k, h)
                                                .map_or(f64::NAN, |(l, u)| {
                                                    flank_mean(it, l, u, flank)
                                                });
                                        }
                                        let b = if fout[slot].is_finite() {
                                            fout[slot]
                                        } else {
                                            0.0
                                        };
                                        for (d, acc) in summed.iter_mut().enumerate() {
                                            if let Some(idx) =
                                                (k + d).checked_sub(CROSS_RUN_HALFWIDTH_MAX)
                                            {
                                                if let Some(x) = it.get(idx) {
                                                    *acc += (x as f64 - b).max(0.0);
                                                }
                                            }
                                        }
                                    } else if want_conf {
                                        let fm = flank_mean(it, lo, hi, p.cfg.baseline_flank_scans);
                                        conf_flank[slot] = fm;
                                        let k = *near.get_or_insert_with(|| {
                                            nearest_index(rt, integration_apex, store.rt_sorted)
                                        });
                                        let b = if fm.is_finite() { fm } else { 0.0 };
                                        for (d, acc) in summed.iter_mut().enumerate() {
                                            if let Some(idx) =
                                                (k + d).checked_sub(CROSS_RUN_HALFWIDTH_MAX)
                                            {
                                                if let Some(x) = it.get(idx) {
                                                    *acc += (x as f64 - b).max(0.0);
                                                }
                                            }
                                        }
                                    }
                                    let pooled = cand_bg.and_then(|bg_slice| {
                                        let fid = bg_frag_map[store.name_id[i] as usize]?;
                                        lookup_level(bg_slice, fid)
                                    });
                                    match pooled {
                                        Some(b) => {
                                            it.copy_range_into(lo, hi, &mut sc.w);
                                            for x in sc.w.iter_mut() {
                                                *x = (*x - b as f32).max(0.0);
                                            }
                                        }
                                        None => {
                                            if pooled_bg.is_some() {
                                                bg_fallback += 1;
                                            }
                                            baseline_window(&mut sc.w, it, lo, hi, baseline);
                                        }
                                    }
                                    if export {
                                        sc.corr.push_some(&sc.w);
                                    }
                                    if detail {
                                        bout[slot] = match pooled {
                                            Some(b) => b,
                                            None => {
                                                baseline.map_or(f64::NAN, |(flank, quantile)| {
                                                    flank_baseline_trimmed(
                                                        it, lo, hi, flank, quantile,
                                                    )
                                                        as f64
                                                })
                                            }
                                        };
                                    }
                                    integrate_window(
                                        &rt[lo..hi],
                                        &mut sc.w,
                                        p.cfg.interference_envelope,
                                    )
                                }
                                None => {
                                    if export {
                                        sc.corr.push_none();
                                    }
                                    0.0
                                }
                            }
                        } else if p.cfg.bound_peak {
                            trapezoid_window_trimmed(
                                rt,
                                it,
                                lo_rt,
                                hi_rt,
                                p.cfg.interference_envelope,
                                store.rt_sorted,
                            )
                        } else {
                            trapezoid_trimmed(rt, it)
                        };
                    }
                }
                let hwhm = if fixed && (export || want_conf) {
                    if export {
                        window_correlations_into(&mut sc.corr, cout);
                    }
                    peak_hwhm(&summed)
                } else {
                    f64::NAN
                };
                let (lo_rt, hi_rt) = if fixed && flo.is_finite() && fhi.is_finite() {
                    (flo, fhi)
                } else {
                    (lo_rt, hi_rt)
                };
                let mut pattern: Option<PatternQuantity> = None;
                let mut conf_log_sum: Option<f64> = None;
                let mut window_rt: Vec<f32> = Vec::new();
                let mut elution_profile: Vec<f32> = Vec::new();
                let mut elution_g_area: f64 = 0.0;
                let mut elution_run_weight: f64 = 0.0;
                let mut elution_corr: Vec<f64> = Vec::new();
                if pattern_rule && (pattern_export || pattern_fit.is_some()) {
                    let nt = 2 * half + 1;
                    let n = rows.len();
                    let mut rtw = vec![f64::NAN; nt];
                    let mut x = vec![0.0f64; n * nt];
                    if let (Some(a), Some(k)) = (cand_axis, cand_k) {
                        let ax = store.axis(a);
                        let c = centre_on(k, ax.len());
                        for (t, r) in rtw.iter_mut().enumerate() {
                            if let Some(&v) = (c + t).checked_sub(half).and_then(|j| ax.get(j)) {
                                *r = v as f64;
                            }
                        }
                        for (slot, &i) in rows.iter().enumerate() {
                            if store.axis_id[i] != a {
                                continue;
                            }
                            let it = store.trace(i);
                            let b = if pattern_bg { level(i) } else { 0.0 };
                            for t in 0..nt {
                                if let Some(v) = (c + t).checked_sub(half).and_then(|j| it.get(j)) {
                                    if v.is_finite() {
                                        let v = if pattern_bg { (v - b).max(0.0) } else { v };
                                        x[slot * nt + t] = v as f64;
                                    }
                                }
                            }
                        }
                        if pattern_export {
                            let lo = c.saturating_sub(2 * half);
                            let hi = (c + 2 * half + 1).min(ax.len());
                            window_rt = ax[lo..hi].to_vec();
                        }
                    }
                    if pattern_export {
                        let tw = quant_pattern::trapezoid_weights(&rtw);
                        for (slot, &i) in rows.iter().enumerate() {
                            let masked = cmask.as_ref().is_some_and(|m| m[slot]);
                            pout[slot] = if masked {
                                f64::NAN
                            } else {
                                quant_pattern::weighted_area(&x[slot * nt..(slot + 1) * nt], &tw)
                            };
                            oout[slot] = !store.rt(i).is_empty() && !masked;
                        }
                    }
                    if let Some(fit) = pattern_fit {
                        let seen = fit.observed.candidate_slice(c);
                        let eligible: Vec<bool> = rows
                            .iter()
                            .map(|&i| {
                                let Some(fids) = seen else {
                                    return false;
                                };
                                let Some(fid) = obs_frag_map[store.name_id[i] as usize] else {
                                    return false;
                                };
                                fids.binary_search(&fid).is_ok()
                            })
                            .collect();
                        let frag_w: Vec<f64> = if p.cfg.pattern_coelution_weight {
                            match fit.pc_bar.get(&c) {
                                Some(m) => rows
                                    .iter()
                                    .map(|&i| match m.get(store.name(i)) {
                                        Some(&pc) => {
                                            quant_pattern::ELUTION_CORR_FLOOR
                                                + (1.0 - quant_pattern::ELUTION_CORR_FLOOR)
                                                    * pc.clamp(0.0, 1.0)
                                        }
                                        None => 1.0,
                                    })
                                    .collect(),
                                None => Vec::new(),
                            }
                        } else {
                            Vec::new()
                        };
                        let use_prof = p.cfg.uses_elution_kernel() || p.cfg.pattern_edge_baseline;
                        let ek = if use_prof || !frag_w.is_empty() {
                            Some(ElutionKernel {
                                gbar: use_prof
                                    .then(|| fit.gbar.get(&c).map(|v| v.as_slice()))
                                    .flatten(),
                                frag_weight: &frag_w,
                                apply_kernel: p.cfg.uses_elution_kernel(),
                                alpha: quant_pattern::ELUTION_FLATTOP_ALPHA,
                                edge_lambda: if p.cfg.pattern_edge_baseline {
                                    quant_pattern::ELUTION_EDGE_LAMBDA
                                } else {
                                    0.0
                                },
                            })
                        } else {
                            None
                        };
                        let raw_pred = &index.slot_pred[index.slots(ci)];
                        let cal_pred: Option<Vec<f32>> =
                            if p.cfg.pattern_frag_cal && fit.frag_cal.is_some() {
                                let mzs: Vec<f32> = rows.iter().map(|&i| store.mz(i)).collect();
                                let nms: Vec<&str> = rows.iter().map(|&i| store.name(i)).collect();
                                fit.calibrated_pred(raw_pred, &mzs, &nms)
                            } else {
                                None
                            };
                        let pred_eff: &[f32] = cal_pred.as_deref().unwrap_or(raw_pred);
                        pattern = Some(quant_pattern::pattern_quantity_with_kernel(
                            &PatternInput {
                                x: &x,
                                rt: &rtw,
                                pred: pred_eff,
                                eligible: &eligible,
                                masked: cmask.as_deref().unwrap_or(&[]),
                            },
                            fit.phi,
                            fit.phi_cell(),
                            p.cfg.fragment_selection == FragmentSelection::PatternProfile,
                            if weak.contains(&c) { WEAK_FLOOR } else { 1.0 },
                            p.cfg.huber_two_sided,
                            ek.as_ref(),
                        ));
                        if want_conf && pattern.is_some_and(|q| q.0.is_some()) {
                            let names: Vec<&str> = rows.iter().map(|&i| store.name(i)).collect();
                            conf_log_sum = quant_pattern::candidate_quant_confidence_log_sum(
                                &quant_pattern::QuantConfidenceInput {
                                    cid: c,
                                    x: &x,
                                    rt: &rtw,
                                    pred: pred_eff,
                                    names: &names,
                                    eligible: &eligible,
                                    masked: cmask.as_deref().unwrap_or(&[]),
                                    flank_mean: &conf_flank,
                                    hwhm,
                                    fit,
                                },
                            );
                        }
                    }
                    if p.cfg.needs_pass1_elution() {
                        let s = quant_pattern::pass1_elution_summary(
                            &x,
                            &rtw,
                            &index.slot_pred[index.slots(ci)],
                            cmask.as_deref().unwrap_or(&[]),
                        );
                        elution_profile = s.g_norm;
                        elution_g_area = s.g_area;
                        elution_run_weight = s.run_weight;
                        elution_corr = s.corr;
                    }
                }
                Applied {
                    lo_rt,
                    hi_rt,
                    apex: integration_apex,
                    hwhm,
                    bg_fallback,
                    pattern,
                    window_rt,
                    elution_profile,
                    elution_g_area,
                    elution_run_weight,
                    elution_corr,
                    zero_counts,
                    conf_log_sum,
                }
            },
        )
        .collect();
    drop(slices);
    let export_calib = p.out_fragment.is_some()
        && pattern_export
        && p.cfg.pattern_frag_cal
        && !store.mz.is_empty();
    if !detail {
        store.drop_traces(export_calib);
    }
    drop(apex_by_cid);
    let cycle_win_stats = cycle_win.map(|w| w.stats);
    // The run's share of exactly-zero flank samples: the median over the fragments with flank
    // samples of each fragment's share (`quant.baseline_subtract = "auto"`).
    let flank_zero_share: Option<f64> = zero_stat
        .then(|| {
            let mut v: Vec<f64> = applied
                .iter()
                .flat_map(|a| a.zero_counts.iter())
                .map(|&(z, n)| z as f64 / n as f64)
                .collect();
            (!v.is_empty()).then(|| crate::stats::median_or(&mut v, 0.0))
        })
        .flatten();
    for a in &mut applied {
        a.zero_counts = Vec::new();
    }
    let pattern_fallbacks = applied
        .iter()
        .filter(|x| {
            x.pattern
                .is_some_and(|q| q.2 == "no_belonging_pattern_fragments")
        })
        .count();
    // Fragments (and their candidates) without an experiment background, which kept the
    // per-run quantile.
    let bg_fallback_fragments: u64 = applied.iter().map(|x| x.bg_fallback as u64).sum();
    let bg_fallback_candidates = applied.iter().filter(|x| x.bg_fallback > 0).count();
    if pooled_bg.is_some() && bg_fallback_fragments > 0 {
        info!(
            candidates = bg_fallback_candidates,
            fragments = bg_fallback_fragments,
            "quant: fragments with no experiment background kept the per-run quantile"
        );
    }
    if emit_bounds {
        for (ci, a) in applied.iter().enumerate() {
            if a.lo_rt.is_finite() && a.hi_rt.is_finite() {
                pb_cid.push(index.cids[ci]);
                pb_lo.push(a.lo_rt);
                pb_hi.push(a.hi_rt);
            }
        }
    }

    // Optional peak-window diagnostic export.
    if let Some(pbpath) = p.out_peak_bounds {
        let width: Vec<f64> = pb_lo.iter().zip(&pb_hi).map(|(l, h)| h - l).collect();
        write_table(
            pbpath,
            vec![
                Col::U32("candidate_id".into(), pb_cid),
                Col::F64("lo_rt".into(), pb_lo),
                Col::F64("hi_rt".into(), pb_hi),
                Col::F64("width_s".into(), width),
            ],
        )?;
    }

    // Per-peptidoform quantity = sum of the top-N positive fragment areas.
    let mut per_group: ProteinBaseQuant = BTreeMap::new();
    let mut n_quantified_peptides = 0u64;
    // The top-N selection depends on the candidate alone, so it is computed once per
    // candidate rather than once per scored row.
    let mut selected: HashMap<usize, usize> = HashMap::new();
    let mut selections: Vec<(Option<f64>, usize, &'static str)> = Vec::new();
    let weights = p.cross_run.and_then(|x| x.weights.as_ref());
    let wt_frag_map: Vec<Option<u16>> = match weights {
        Some(fw) => store.names.names.iter().map(|n| fw.frag_id_of(n)).collect(),
        None => Vec::new(),
    };
    let mut n_weighted = 0u64;
    let mut n_pattern = 0u64;
    let mut detail_rules: Vec<(usize, DetailRule, usize)> = Vec::new();
    let fp_gate = p.first_pass_ids.or(p.confidence_first_pass_ids);
    let mut conf_vals: Vec<f64> = Vec::new();
    let mut n_q1_rows: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut n_first_pass_rows: Option<u64> = p.first_pass_ids.map(|_| 0u64);
    type SelectedRow = (
        Option<usize>,
        (Option<f64>, usize, &'static str),
        Option<&'static str>,
    );
    let mut select_row = |k: usize, c: u32| -> SelectedRow {
        let ci = index.find(c);
        let q1_st = q1a.as_ref().map(|a| {
            let st = ci.map_or(Q1Status::NoTraces, |ci| a.status[ci]).as_str();
            *n_q1_rows.entry(st).or_default() += 1;
            st
        });
        let qres = match ci {
            None => select_fragment_areas(None, p.cfg.top_n_fragments, p.cfg.fragment_selection),
            Some(ci) => {
                let slot = *selected.entry(ci).or_insert_with(|| {
                    if let Some(q) = applied[ci].pattern {
                        n_pattern += 1;
                        if detail {
                            detail_rules.push((ci, DetailRule::Pattern, q.1));
                        }
                        selections.push(q);
                        return selections.len() - 1;
                    }
                    let r = index.slots(ci);
                    let weighted = weights.and_then(|fw| fw.candidate_slice(c)).and_then(|w| {
                        weighted_quantity_ids(
                            &area_by_slot[r.clone()],
                            r.clone().map(|s| store.name_id[index.rows[s]]),
                            w,
                            &wt_frag_map,
                        )
                    });
                    let rule = if weighted.is_some() {
                        n_weighted += 1;
                        DetailRule::Weighted
                    } else {
                        DetailRule::Ranked
                    };
                    let masked_areas: Option<Vec<f64>> = q1a
                        .as_ref()
                        .and_then(|a| a.masked_areas(&index, ci, &area_by_slot));
                    let q = weighted.unwrap_or_else(|| {
                        select_fragment_areas(
                            Some((
                                masked_areas.as_deref().unwrap_or(&area_by_slot[r.clone()]),
                                &index.slot_pred[r],
                            )),
                            p.cfg.top_n_fragments,
                            p.cfg.fragment_selection,
                        )
                    });
                    if detail {
                        detail_rules.push((ci, rule, q.1));
                    }
                    selections.push(q);
                    selections.len() - 1
                });
                selections[slot]
            }
        };
        if qres.0.is_some() {
            n_quantified_peptides += 1;
        }
        if let (Some(cnt), Some(ids)) = (&mut n_first_pass_rows, p.first_pass_ids) {
            if ids.contains(&c) {
                *cnt += 1;
            }
        }
        add_protein_base_quantity(&mut per_group, pg.get(k), base[k], qres.0);
        (ci, qres, q1_st)
    };

    let n_pep = acc_cid.len() as u64;
    let need_rollup = p.out_peptide.is_some() || p.out_protein.is_some() || detail;
    let pep_written: Option<Written> = if let Some(path) = p.out_peptide {
        let first_ids = p.first_pass_ids;
        let has_q1 = q1a.is_some();
        Some(write_table_chunked_hashed(path, acc_cid.len(), |range| {
            let len = range.len();
            let mut q_cid = Vec::with_capacity(len);
            let mut q_base = Vec::with_capacity(len);
            let mut q_pform = Vec::with_capacity(len);
            let mut q_z = Vec::with_capacity(len);
            let mut q_pg = Vec::with_capacity(len);
            let mut q_val = Vec::with_capacity(len);
            let mut q_status = Vec::with_capacity(len);
            let mut q_nfrag = Vec::with_capacity(len);
            let mut q_apex = Vec::with_capacity(len);
            let mut q_lo = Vec::with_capacity(len);
            let mut q_hi = Vec::with_capacity(len);
            let mut q_first = first_ids.map(|_| Vec::with_capacity(len));
            let mut q_q1 = has_q1.then(|| Vec::with_capacity(len));
            let mut q_conf = want_conf.then(|| Vec::with_capacity(len));
            for k in range {
                let c = acc_cid[k];
                let (ci, (quantity, used, status), q1_st) = select_row(k, c);
                let (integration_lo, integration_hi, integration_apex) = match ci {
                    Some(ci) => (
                        finite_option(applied[ci].lo_rt),
                        finite_option(applied[ci].hi_rt),
                        finite_option(applied[ci].apex),
                    ),
                    None => (None, None, None),
                };
                q_cid.push(c);
                q_base.push(base[k]);
                q_pform.push(pform.get(k).to_string());
                q_z.push(charge[k]);
                q_pg.push(pg.get(k).to_string());
                q_val.push(quantity);
                q_status.push(status.to_string());
                q_nfrag.push(used as i32);
                q_apex.push(integration_apex);
                q_lo.push(integration_lo);
                q_hi.push(integration_hi);
                if let (Some(v), Some(ids)) = (&mut q_first, first_ids) {
                    v.push(ids.contains(&c));
                }
                if let (Some(v), Some(st)) = (&mut q_q1, q1_st) {
                    v.push(st.to_string());
                }
                if let Some(v) = &mut q_conf {
                    let conf = match (quantity, ci.and_then(|ci| applied[ci].conf_log_sum)) {
                        (Some(_), Some(ls)) => Some(quant_pattern::finalize_quant_confidence(
                            ls,
                            acc_run_q[k],
                            fp_gate.map(|ids| ids.contains(&c)),
                        )),
                        _ => None,
                    };
                    if let Some(cv) = conf.filter(|x| x.is_finite()) {
                        conf_vals.push(cv);
                    }
                    v.push(conf);
                }
            }
            let mut pep_cols = vec![
                Col::U32("candidate_id".into(), q_cid),
                Col::U32("base_peptide_id".into(), q_base),
                Col::Str("peptidoform".into(), q_pform),
                Col::I32("charge".into(), q_z),
                Col::Str("protein_group".into(), q_pg),
                Col::OptF64("quantity".into(), q_val),
                Col::Str("quant_status".into(), q_status),
                Col::I32("n_fragments_used".into(), q_nfrag),
                Col::OptF64("integration_apex_rt".into(), q_apex),
                Col::OptF64("integration_lo_rt".into(), q_lo),
                Col::OptF64("integration_hi_rt".into(), q_hi),
            ];
            if let Some(v) = q_first {
                pep_cols.push(Col::Bool(FIRST_PASS_ID.into(), v));
            }
            if let Some(v) = q_q1 {
                pep_cols.push(Col::Str("q1_quant".into(), v));
            }
            if let Some(v) = q_conf {
                pep_cols.push(Col::OptF64(QUANT_CONFIDENCE.into(), v));
            }
            Ok(pep_cols)
        })?)
    } else if need_rollup {
        for (k, &c) in acc_cid.iter().enumerate() {
            let _ = select_row(k, c);
        }
        None
    } else {
        // Export-only pass: skip peptide/protein selection & rollup completely.
        if let Some(a) = &q1a {
            for &c in &acc_cid {
                let st = index
                    .find(c)
                    .map_or(Q1Status::NoTraces, |ci| a.status[ci])
                    .as_str();
                *n_q1_rows.entry(st).or_default() += 1;
            }
        }
        None
    };
    let quant_confidence_median: Option<f64> =
        (!conf_vals.is_empty()).then(|| quant_pattern::median(&mut conf_vals));

    // Protein-group rollup over unique, quantifiable base peptides only.
    let n_pg = per_group.len() as u64;
    let mut n_quantified_protein_groups = 0u64;
    let prot_written: Option<Written> = if let Some(path) = p.out_protein {
        let mut g_name = Vec::with_capacity(per_group.len());
        let mut g_val = Vec::with_capacity(per_group.len());
        let mut g_status = Vec::with_capacity(per_group.len());
        let mut g_npep = Vec::with_capacity(per_group.len());
        for (group, bases) in &per_group {
            let (quantity, n_bases, status) =
                rollup_protein_bases(bases, p.cfg.rollup, p.cfg.top_n_peptides);
            if quantity.is_some() {
                n_quantified_protein_groups += 1;
            }
            g_name.push(group.clone());
            g_val.push(quantity);
            g_status.push(status.to_string());
            g_npep.push(n_bases as i32);
        }
        Some(write_table_hashed(
            path,
            vec![
                Col::Str("protein_group".into(), g_name),
                Col::OptF64("quantity".into(), g_val),
                Col::Str("quant_status".into(), g_status),
                Col::I32("n_peptides".into(), g_npep),
            ],
        )?)
    } else {
        for bases in per_group.values() {
            let (quantity, _, _) = rollup_protein_bases(bases, p.cfg.rollup, p.cfg.top_n_peptides);
            if quantity.is_some() {
                n_quantified_protein_groups += 1;
            }
        }
        None
    };
    drop((per_group, selected, selections, base));

    // Optional per-fragment area export streamed in `WRITE_TABLE_CHUNK_ROWS` chunks.
    let mut fragment_output: Option<(&str, Written)> = None;
    if let Some(fpath) = p.out_fragment {
        let export_coel = pattern_export && p.cfg.needs_coelution_export();
        let export_prof = pattern_export && p.cfg.needs_elution_profile();
        let mut total_frag_rows = 0usize;
        for &c in &acc_cid {
            if let Some(ci) = index.find(c) {
                for slot in index.slots(ci) {
                    let a = area_by_slot[slot];
                    if a.is_finite() && a >= 0.0 && (a != 0.0 || export) {
                        total_frag_rows += 1;
                    }
                }
            }
        }
        let (mut cur_k, mut cur_ci, mut cur_first_slot, mut cur_slot, mut cur_end) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let written = write_table_chunked_hashed(fpath, total_frag_rows, |range| {
            let len = range.len();
            let mut f_cid = Vec::with_capacity(len);
            let mut f_pf = Vec::with_capacity(len);
            let mut f_z = Vec::with_capacity(len);
            let mut f_pg = Vec::with_capacity(len);
            let mut f_name = Vec::with_capacity(len);
            let mut f_area = Vec::with_capacity(len);
            let xcap = if export { len } else { 0 };
            let mut f_corr = Vec::with_capacity(xcap);
            let mut f_flank = Vec::with_capacity(xcap);
            let mut f_hwhm = Vec::with_capacity(xcap);
            let mut f_flank_h: Vec<Vec<f64>> = (0..CROSS_RUN_HALFWIDTHS)
                .map(|_| Vec::with_capacity(xcap))
                .collect();
            let pcap = if pattern_export { len } else { 0 };
            let mut f_parea = Vec::with_capacity(pcap);
            let mut f_pobs = Vec::with_capacity(pcap);
            let mut f_prt = Vec::with_capacity(pcap);
            let calcap = if export_calib { len } else { 0 };
            let mut f_ppred = Vec::with_capacity(calcap);
            let mut f_pmz = Vec::with_capacity(calcap);
            let profcap = if export_prof { len } else { 0 };
            let mut f_eprof = Vec::with_capacity(profcap);
            let mut f_ega = Vec::with_capacity(profcap);
            let coelcap = if export_coel { len } else { 0 };
            let mut f_erw = Vec::with_capacity(coelcap);
            let mut f_ecorr = Vec::with_capacity(coelcap);
            let mut emitted = 0usize;
            while emitted < len {
                while cur_slot >= cur_end {
                    let c = acc_cid[cur_k];
                    if let Some(ci) = index.find(c) {
                        let r = index.slots(ci);
                        if !r.is_empty() {
                            cur_ci = ci;
                            cur_first_slot = r.start;
                            cur_slot = r.start;
                            cur_end = r.end;
                            break;
                        }
                    }
                    cur_k += 1;
                }
                let k = cur_k;
                let c = acc_cid[k];
                let ci = cur_ci;
                let slot = cur_slot;
                let first_slot = cur_first_slot;
                let rel_slot = slot - first_slot;
                cur_slot += 1;
                if cur_slot >= cur_end {
                    cur_k += 1;
                }
                // The export keeps zero areas too so the experiment background averages flanks
                // over every run; directLFQ, weights and the MBR guard skip them.
                let a = area_by_slot[slot];
                if !a.is_finite() || a < 0.0 || (a == 0.0 && !export) {
                    continue;
                }
                f_cid.push(c);
                f_pf.push(pform.get(k).to_string());
                f_z.push(charge[k]);
                f_pg.push(pg.get(k).to_string());
                f_name.push(store.name(index.rows[slot]).to_string());
                f_area.push(a);
                if export {
                    f_corr.push(corr_by_slot[slot]);
                    f_flank.push(flank_by_slot[slot]);
                    for (j, col) in f_flank_h.iter_mut().enumerate() {
                        col.push(flank_h_by_slot[slot][j]);
                    }
                    f_hwhm.push(applied[ci].hwhm);
                }
                if pattern_export {
                    f_parea.push(parea_by_slot[slot]);
                    f_pobs.push(pobs_by_slot[slot]);
                    f_prt.push(if slot == first_slot {
                        applied[ci].window_rt.clone()
                    } else {
                        Vec::new()
                    });
                    if export_calib {
                        f_ppred.push(store.pred[index.rows[slot]]);
                        f_pmz.push(store.mz(index.rows[slot]));
                    }
                }
                if export_prof {
                    f_eprof.push(if slot == first_slot {
                        applied[ci].elution_profile.clone()
                    } else {
                        Vec::new()
                    });
                    f_ega.push(applied[ci].elution_g_area);
                }
                if export_coel {
                    f_erw.push(applied[ci].elution_run_weight);
                    f_ecorr.push(
                        applied[ci]
                            .elution_corr
                            .get(rel_slot)
                            .copied()
                            .unwrap_or(f64::NAN),
                    );
                }
                emitted += 1;
            }
            let mut cols = vec![
                Col::U32("candidate_id".into(), f_cid),
                Col::Str("peptidoform".into(), f_pf),
                Col::I32("charge".into(), f_z),
                Col::Str("protein_group".into(), f_pg),
                Col::Str("fragment_name".into(), f_name),
                Col::F64("quantity".into(), f_area),
            ];
            if export {
                cols.push(Col::F64("apex_corr".into(), f_corr));
                cols.push(Col::F64("flank_mean".into(), f_flank));
                for (j, col) in f_flank_h.into_iter().enumerate() {
                    cols.push(Col::F64(
                        format!("flank_mean_h{}", CROSS_RUN_HALFWIDTH_MIN + j),
                        col,
                    ));
                }
                cols.push(Col::F64("peak_hwhm".into(), f_hwhm));
            }
            if pattern_export {
                cols.push(Col::F64("pattern_area".into(), f_parea));
                cols.push(Col::Bool("observed".into(), f_pobs));
                cols.push(Col::ListF32("window_rt".into(), f_prt));
                if export_calib {
                    cols.push(Col::F32("predicted_intensity".into(), f_ppred));
                    cols.push(Col::F32("frag_mz".into(), f_pmz));
                }
                if export_prof {
                    cols.push(Col::ListF32("elution_profile".into(), f_eprof));
                    cols.push(Col::F64("elution_g_area".into(), f_ega));
                }
                if export_coel {
                    cols.push(Col::F64("elution_run_weight".into(), f_erw));
                    cols.push(Col::F64("elution_corr".into(), f_ecorr));
                }
            }
            Ok(cols)
        })?;
        fragment_output = Some((fpath, written));
    }
    drop((
        pform,
        charge,
        pg,
        acc_cid,
        corr_by_slot,
        flank_by_slot,
        flank_h_by_slot,
        parea_by_slot,
        pobs_by_slot,
    ));

    // Optional account of the fragments behind every quantity (`quant_fragments` v2), streamed
    // in `WRITE_TABLE_CHUNK_ROWS` chunks with a stateful cursor across chunk boundaries.
    struct PendingDetail {
        c: u32,
        apex: f64,
        start_slot: usize,
        len: usize,
        pos: usize,
        account: FragmentAccount,
    }
    let mut detail_output: Option<(&str, Written, u64, u64)> = None;
    if let Some(dpath) = p.out_quant_fragments {
        detail_rules.sort_by_key(|d| d.0);
        let n_rows: usize = detail_rules
            .iter()
            .map(|&(ci, _, _)| index.slots(ci).len())
            .sum();
        let mut rule_idx = 0usize;
        let mut pending: Option<PendingDetail> = None;
        let mut n_selected = 0u64;
        let written = write_table_chunked_hashed(dpath, n_rows, |range| {
            let len = range.len();
            let mut d_cid: Vec<u32> = Vec::with_capacity(len);
            let mut d_name: Vec<String> = Vec::with_capacity(len);
            let mut d_apex: Vec<Option<f64>> = Vec::with_capacity(len);
            let mut d_area: Vec<f64> = Vec::with_capacity(len);
            let mut d_sel: Vec<bool> = Vec::with_capacity(len);
            let mut d_weight: Vec<f64> = Vec::with_capacity(len);
            let mut d_rank: Vec<i32> = Vec::with_capacity(len);
            let mut d_bg: Vec<f64> = Vec::with_capacity(len);
            let mut d_rule: Vec<String> = Vec::with_capacity(len);
            let mut emitted = 0usize;
            while emitted < len {
                if pending.is_none() {
                    let (ci, rule, used) = detail_rules[rule_idx];
                    rule_idx += 1;
                    let r = index.slots(ci);
                    if r.is_empty() {
                        continue;
                    }
                    let c = index.cids[ci];
                    let names: Vec<&str> = r.clone().map(|s| store.name(index.rows[s])).collect();
                    let cmask = q1a.as_ref().and_then(|a| a.mask_of(&index, ci));
                    let eligible: Vec<bool> = match (rule, pattern_fit) {
                        (DetailRule::Pattern, Some(fit)) => {
                            let seen = fit.observed.candidate_slice(c);
                            r.clone()
                                .map(|s| {
                                    let Some(fids) = seen else {
                                        return false;
                                    };
                                    let Some(fid) =
                                        obs_frag_map[store.name_id[index.rows[s]] as usize]
                                    else {
                                        return false;
                                    };
                                    fids.binary_search(&fid).is_ok()
                                })
                                .collect()
                        }
                        _ => vec![false; names.len()],
                    };
                    let masked_areas = q1a
                        .as_ref()
                        .and_then(|a| a.masked_areas(&index, ci, &area_by_slot));
                    let account = fragment_account(
                        &FragmentAccountInput {
                            areas: masked_areas.as_deref().unwrap_or(&area_by_slot[r.clone()]),
                            preds: &index.slot_pred[r.clone()],
                            names: &names,
                            weights: weights.map(|fw| (fw, c)),
                            eligible: &eligible,
                            masked: cmask.as_deref().unwrap_or(&[]),
                        },
                        rule,
                        used,
                        p.cfg.fragment_selection,
                    );
                    pending = Some(PendingDetail {
                        c,
                        apex: applied[ci].apex,
                        start_slot: r.start,
                        len: r.len(),
                        pos: 0,
                        account,
                    });
                }
                let pd = pending.as_mut().expect("just populated");
                let take = (len - emitted).min(pd.len - pd.pos);
                for offset in 0..take {
                    let k = pd.pos + offset;
                    let slot = pd.start_slot + k;
                    let sel = pd.account.selected[k];
                    if sel {
                        n_selected += 1;
                    }
                    d_cid.push(pd.c);
                    d_name.push(store.name(index.rows[slot]).to_string());
                    d_area.push(area_by_slot[slot]);
                    // Sample the fragment at the reported precursor centre, never its own maximum.
                    let row = index.rows[slot];
                    let rt = store.rt(row);
                    d_apex.push(if pd.apex.is_finite() && !rt.is_empty() {
                        let i = nearest_index(rt, pd.apex, store.rt_sorted);
                        store
                            .trace(row)
                            .get(i)
                            .and_then(|v| finite_option(f64::from(v)))
                    } else {
                        None
                    });
                    d_sel.push(sel);
                    d_weight.push(pd.account.weight[k]);
                    d_rank.push(pd.account.rank[k]);
                    d_bg.push(bg_by_slot[slot]);
                    d_rule.push(pd.account.rule.to_string());
                }
                pd.pos += take;
                emitted += take;
                if pd.pos >= pd.len {
                    pending = None;
                }
            }
            Ok(vec![
                Col::U32("candidate_id".into(), d_cid),
                Col::Str("fragment_name".into(), d_name),
                Col::F64("area".into(), d_area),
                Col::Bool("selected".into(), d_sel),
                Col::F64("weight".into(), d_weight),
                Col::I32("rank".into(), d_rank),
                Col::F64("background".into(), d_bg),
                Col::Str("rule".into(), d_rule),
                Col::OptF64("apex_intensity".into(), d_apex),
            ])
        })?;
        detail_output = Some((dpath, written, detail_rules.len() as u64, n_selected));
    }
    drop((
        area_by_slot,
        bg_by_slot,
        detail_rules,
        applied,
        index,
        store,
        bg_frag_map,
        obs_frag_map,
        wt_frag_map,
    ));

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("peptide_rows".to_string(), json!(n_pep));
    stats.insert(
        "quantified_peptides".to_string(),
        json!(n_quantified_peptides),
    );
    stats.insert(
        "nonquantifiable_peptides".to_string(),
        json!(n_pep.saturating_sub(n_quantified_peptides)),
    );
    stats.insert("protein_group_rows".to_string(), json!(n_pg));
    stats.insert(
        "quantified_protein_groups".to_string(),
        json!(n_quantified_protein_groups),
    );
    let whole_table = p.chromatograms.len() == 1 && p.chromatograms[0].drop.is_empty();
    let chromatograms_param = if whole_table {
        json!(p.chromatograms[0].path)
    } else {
        json!(p
            .chromatograms
            .iter()
            .map(|t| t.path.as_str())
            .collect::<Vec<&str>>())
    };
    let mut report_params = json!({
        "q_threshold": p.cfg.q_threshold,
        "top_n_fragments": p.cfg.top_n_fragments,
        "fragment_selection": format!("{:?}", p.cfg.fragment_selection),
        "fixed_scan_halfwidth": p.cfg.fixed_scan_halfwidth,
        "fixed_window_s": p.cfg.fixed_window_s,
        "baseline_subtract": p.cfg.baseline_subtract,
        "baseline_flank_scans": p.cfg.baseline_flank_scans,
        "baseline_quantile": p.cfg.baseline_quantile,
        "top_n_peptides": p.cfg.top_n_peptides,
        "rollup": format!("{:?}", p.cfg.rollup),
        "bound_peak": p.cfg.bound_peak,
        "peak_fraction": p.cfg.peak_fraction,
        "peak_grace": p.cfg.peak_grace,
        "peak_window_mode": format!("{:?}", p.cfg.peak_window_mode),
        "reliable_q": p.cfg.reliable_q,
        "q_filter": format!("{:?}", p.cfg.q_filter),
        "config_hash": p.config_hash,
        "psms_scored": p.psms_scored,
        "chromatograms": chromatograms_param,
        "apex_rt_column_present": apex_column_present,
        "candidates_with_scored_apex": candidates_with_scored_apex,
    });
    if let Some(params) = report_params.as_object_mut() {
        if let Some(fit) = p.cross_run {
            params.insert(
                "cross_run_fit".to_string(),
                json!({
                    "weights_candidates": fit.weights.as_ref().map(|w| w.len()),
                    "background_candidates": fit.background.as_ref().map(|b| b.len()),
                    "halfwidth_candidates": fit.halfwidth.as_ref().map(|h| h.len()),
                }),
            );
            params.insert(
                "baseline_source".to_string(),
                json!(format!("{:?}", p.cfg.baseline_source)),
            );
            params.insert(
                "fixed_scan_halfwidth_scale".to_string(),
                json!(p.cfg.fixed_scan_halfwidth_scale),
            );
            params.insert("candidates_weighted".to_string(), json!(n_weighted));
            if pooled_bg.is_some() {
                params.insert(
                    "cross_run_background_fallback_fragments".to_string(),
                    json!(bg_fallback_fragments),
                );
            }
        } else if p.cfg.needs_cross_run_fit() {
            params.insert("cross_run_fit".to_string(), json!(null));
        }
        if p.cfg.fragment_selection == FragmentSelection::CrossRun && weights.is_none() {
            params.insert(
                "fragment_selection_fallback".to_string(),
                json!(format!("{:?}", FragmentSelection::Predicted)),
            );
        }
        if p.cfg.fragment_selection.uses_pattern_fit() {
            match pattern_fit {
                Some(fit) => {
                    params.insert(
                        "pattern_fit".to_string(),
                        json!({
                            "phi": fit.phi,
                            "dt_s": fit.dt,
                            "cells": fit.n_cells,
                            "cells_eligible": fit.n_cells_eligible,
                            "candidates": fit.observed.len(),
                        }),
                    );
                    params.insert("candidates_pattern".to_string(), json!(n_pattern));
                }
                None => {
                    params.insert(
                        "fragment_selection_fallback".to_string(),
                        json!(format!("{:?}", FragmentSelection::Predicted)),
                    );
                }
            }
        }
        if p.cfg.window_centre != WindowCentre::Apex {
            params.insert(
                "window_centre".to_string(),
                json!(format!("{:?}", p.cfg.window_centre)),
            );
        }
        if export {
            params.insert("cross_run_export".to_string(), json!(true));
        }
        if zero_stat {
            params.insert("flank_zero_share".to_string(), json!(flank_zero_share));
        }
        if let Some(a) = auto_decision {
            params.insert("baseline_auto".to_string(), a.to_json());
        }
        if !p.cfg.resolved.is_empty() {
            params.insert("recipe_resolved".to_string(), json!(p.cfg.resolved));
        }
        // `quant.pattern_source`, only when a table was read, so every other report keeps
        // its bytes.
        if let (Some((matched, rows)), Some(path)) = (pattern_rows, p.pattern_fragments) {
            params.insert(
                "pattern_source".to_string(),
                json!({
                    "source": p.cfg.pattern_source,
                    "pattern_fragments": path,
                    "rows": rows,
                    "rows_matched": matched,
                }),
            );
        }
        // `quant.trace_tol_scale`, only above 1, so every other report keeps its bytes.
        if let (Some(w), Some(q1)) = (&widened, p.q1) {
            params.insert("trace_tol".to_string(), w.to_json(q1.spectra_ms2));
        }
        // `quant.trace_tol_min_snr`, only above 0, so every other report keeps its bytes.
        if p.cfg.snr_rule() {
            params.insert(
                "trace_tol_snr_rule".to_string(),
                json!({
                    "min_snr": p.cfg.trace_tol_min_snr,
                    "floor": WEAK_FLOOR,
                    "weak_candidates": weak.len(),
                    "applied": pattern_fit.is_some() && !export,
                }),
            );
        }
        // `quant.huber_two_sided`, only when a pattern rule quantified with it.
        if p.cfg.huber_two_sided && pattern_fit.is_some() {
            params.insert("huber_two_sided".to_string(), json!(true));
        }
        // `quant.profile_centre_scaled`, only when the profile-centred window ran with it.
        if p.cfg.profile_centre_scaled && p.cfg.window_centre == WindowCentre::Profile {
            params.insert("profile_centre_scaled".to_string(), json!(true));
        }
        // `quant.pattern_coelution_weight`, only when a pattern rule quantified with it.
        if p.cfg.pattern_coelution_weight && pattern_fit.is_some() {
            params.insert("pattern_coelution_weight".to_string(), json!(true));
        }
        // `quant.pattern_elution_kernel`, only when enabled and a pattern rule quantified with it.
        if p.cfg.uses_elution_kernel() && pattern_fit.is_some() {
            params.insert(
                "pattern_elution_kernel".to_string(),
                json!(p.cfg.pattern_elution_kernel),
            );
        }
        // `quant.pattern_edge_baseline`, only when enabled and a pattern rule quantified with it.
        if p.cfg.pattern_edge_baseline && pattern_fit.is_some() {
            params.insert("pattern_edge_baseline".to_string(), json!(true));
        }
        // `quant.quant_confidence`, only when enabled and a pattern rule quantified with it.
        if want_conf {
            params.insert("quant_confidence".to_string(), json!(true));
        }
        // `quant.q1_cycle_halfwidth`, only then, so every other report keeps its bytes.
        if let Some(w_stats) = &cycle_win_stats {
            params.insert("q1_cycle_window".to_string(), w_stats.clone());
        }
        if let (Some(a), Some(inp)) = (&q1a, p.q1) {
            params.insert(
                "q1_fragments".to_string(),
                json!({
                    "psms_extracted": inp.psms_extracted,
                    "spectra_ms2": inp.spectra_ms2,
                    "min_belonging": p.cfg.q1_min_belonging,
                    "step_mz": a.model.step_mz,
                    "half_width_mz": a.model.half_width_mz,
                    "edge_width_mz": a.model.edge_width_mz,
                    "sweep_scans": a.scans,
                    "candidates": {
                        "belonging": a.status.iter().filter(|&&s| s == Q1Status::Belonging).count(),
                        "fallback": a.status.iter().filter(|&&s| s == Q1Status::Fallback).count(),
                        "uncollapsed_no_decision": a.no_decision,
                        "uncollapsed_mismatched_rows": a.mismatched,
                        "uncollapsed_off_sweep": a.unlocated,
                    },
                    "masked_fragments": a.masked_rows,
                    "rows": n_q1_rows,
                    "pattern_no_belonging": pattern_fallbacks,
                }),
            );
        }
    }
    if !whole_table {
        if let Some(params) = report_params.as_object_mut() {
            params.insert(
                "chromatogram_dropped_candidates".to_string(),
                json!(p
                    .chromatograms
                    .iter()
                    .map(|t| t.drop.len())
                    .collect::<Vec<usize>>()),
            );
        }
    }
    let mut pep_stats = stats.clone();
    if let Some(n) = n_first_pass_rows {
        pep_stats.insert("first_pass_id_rows".to_string(), json!(n));
    }
    if let Some(m) = quant_confidence_median {
        pep_stats.insert("quant_confidence_median".to_string(), json!(m));
    }
    let mut peptide: Option<Written> = None;
    if let (Some(path), Some(w)) = (p.out_peptide, pep_written) {
        let schema =
            artifact::peptide_quant_v(p.first_pass_ids.is_some(), q1a.is_some(), want_conf);
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "quant".to_string(),
            rows: w.rows,
            content_hash: w.content_hash,
            params: report_params.clone(),
            stats: pep_stats,
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        peptide = Some(report.written());
    }
    let mut protein: Option<Written> = None;
    if let (Some(path), Some(w)) = (p.out_protein, prot_written) {
        let schema = artifact::PROTEIN_GROUP_QUANT;
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "quant".to_string(),
            rows: w.rows,
            content_hash: w.content_hash,
            params: report_params.clone(),
            stats: stats.clone(),
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        protein = Some(report.written());
    }
    let mut detail_written: Option<Written> = None;
    if let Some((path, w, candidates, selected_n)) = detail_output {
        let mut detail_stats = stats.clone();
        detail_stats.insert("candidates".to_string(), json!(candidates));
        detail_stats.insert("selected_fragments".to_string(), json!(selected_n));
        let report = ArtifactReport {
            logical_name: artifact::QUANT_FRAGMENTS.0.to_string(),
            schema_name: artifact::QUANT_FRAGMENTS.0.to_string(),
            schema_version: artifact::QUANT_FRAGMENTS.1,
            stage: "quant".to_string(),
            rows: w.rows,
            content_hash: w.content_hash,
            params: report_params.clone(),
            stats: detail_stats,
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        detail_written = Some(report.written());
    }
    let mut fragment_written: Option<Written> = None;
    if let Some((path, w)) = fragment_output {
        let schema = artifact::fragment_quant(export, pattern_export);
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "quant".to_string(),
            rows: w.rows,
            content_hash: w.content_hash,
            params: report_params,
            stats,
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        fragment_written = Some(report.written());
    }

    info!(
        peptide_rows = n_pep,
        quantified_peptides = n_quantified_peptides,
        protein_group_rows = n_pg,
        quantified_protein_groups = n_quantified_protein_groups,
        elapsed_ms = elapsed,
        "quant: done"
    );
    Ok(QuantWritten {
        peptide,
        protein,
        fragment: fragment_written,
        quant_fragments: detail_written,
    })
}

/// Which rule made one candidate's quantity, for the fragment account
/// ([`QuantParams::out_quant_fragments`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DetailRule {
    /// The top-N sum of [`select_fragment_areas`], ranked by `quant.fragment_selection`
    /// (`observed_area`, or `predicted`, which `cross_run` and the pattern rules fall back
    /// to).
    Ranked,
    /// `sum(weight x area)` of [`weighted_quantity`], with the cross-run weights.
    Weighted,
    /// The pattern fit of [`quant_pattern::pattern_quantity`].
    Pattern,
}

/// One candidate's fragments as the account reads them, parallel per slot.
struct FragmentAccountInput<'a> {
    areas: &'a [f64],
    preds: &'a [f32],
    names: &'a [&'a str],
    /// The candidate's cross-run weights table and id, when it has any.
    weights: Option<(&'a FragmentLevels, u32)>,
    /// The pattern rules' eligibility per slot (the experiment observed the fragment).
    eligible: &'a [bool],
    /// Per slot, a fragment the pattern fit leaves out although it is in its set (the Q1
    /// decision gave it to another precursor, `quant.q1_fragments`); empty without a mask.
    masked: &'a [bool],
}

/// Per slot of one candidate: whether the rule selected the fragment, its weight and its
/// rank (1-based, 0 when the rule did not rank it), with the rule's configuration name.
#[derive(Debug, PartialEq)]
struct FragmentAccount {
    selected: Vec<bool>,
    weight: Vec<f64>,
    rank: Vec<i32>,
    rule: &'static str,
}

/// The fragment account of one candidate under the rule that made its quantity, `used`
/// being the fragment count that rule reported (`n_fragments_used`).
///
/// - `Ranked`: every fragment with a positive finite area (and, ranked by library
///   intensity, a finite one) is ranked in the order [`select_fragment_areas`] sorts it;
///   the first `used` are selected and every weight is 1, so the selected areas summed in
///   rank order are the quantity, bit for bit.
/// - `Weighted`: the fragments [`weighted_quantity`] sums (positive finite area, positive
///   weight) are selected and ranked by their contribution `weight x area`; a fragment
///   without a fitted weight has weight NaN. The selected `weight x area` summed in
///   chromatogram order are the quantity, bit for bit.
/// - `Pattern`: the fragments [`quant_pattern::pattern_quantity`] fits are selected and
///   ranked by library intensity; a masked fragment of its set is ranked and not selected. Their quantity is a fit of the window samples to the
///   library pattern rather than a sum of areas, so every weight is NaN.
fn fragment_account(
    inp: &FragmentAccountInput,
    rule: DetailRule,
    used: usize,
    selection: FragmentSelection,
) -> FragmentAccount {
    let n = inp.areas.len();
    let mut selected = vec![false; n];
    let mut rank = vec![0i32; n];
    let (weight, name) = match rule {
        DetailRule::Ranked => {
            let order = ranked_fragment_slots(inp.areas, inp.preds, selection);
            for (j, &s) in order.iter().enumerate() {
                rank[s] = j as i32 + 1;
                selected[s] = j < used;
            }
            let name = if selection == FragmentSelection::ObservedArea {
                "observed_area"
            } else {
                "predicted"
            };
            (vec![1.0; n], name)
        }
        DetailRule::Weighted => {
            let w: Vec<f64> = match inp.weights {
                Some((fw, cid)) => match fw.candidate_slice(cid) {
                    Some(sl) => inp
                        .names
                        .iter()
                        .map(|nm| {
                            fw.frag_id_of(nm)
                                .and_then(|fid| lookup_level(sl, fid))
                                .unwrap_or(f64::NAN)
                        })
                        .collect(),
                    None => vec![f64::NAN; n],
                },
                None => vec![f64::NAN; n],
            };
            let mut order: Vec<usize> = (0..n)
                .filter(|&k| {
                    let a = inp.areas[k];
                    a.is_finite() && a > 0.0 && w[k] > 0.0
                })
                .collect();
            order.sort_by(|&a, &b| (w[b] * inp.areas[b]).total_cmp(&(w[a] * inp.areas[a])));
            for (j, &s) in order.iter().enumerate() {
                rank[s] = j as i32 + 1;
                selected[s] = true;
            }
            (w, "cross_run")
        }
        DetailRule::Pattern => {
            // The set is chosen first and the masked fragments then left out of the fit, as
            // `pattern_quantity` does: a masked one keeps its rank and is not selected.
            let fitted = quant_pattern::pattern_fragments(inp.preds, inp.eligible);
            for (j, &s) in fitted.iter().enumerate() {
                rank[s] = j as i32 + 1;
                selected[s] = !inp.masked.get(s).copied().unwrap_or(false);
            }
            let name = if selection == FragmentSelection::PatternProfile {
                "pattern_profile"
            } else {
                "pattern_fit"
            };
            (vec![f64::NAN; n], name)
        }
    };
    FragmentAccount {
        selected,
        weight,
        rank,
        rule: name,
    }
}

/// The slots [`select_fragment_areas`] ranks, in its order: the fragments with a positive
/// finite area, by area under `observed_area`, and by library intensity (finite only), then
/// area, under every other selection. The sorts are stable over slot order, as that
/// function's are over its values, so ties fall the same way and the first `used` slots are
/// the fragments its sum took.
fn ranked_fragment_slots(areas: &[f64], preds: &[f32], selection: FragmentSelection) -> Vec<usize> {
    let positive = |k: usize| areas[k].is_finite() && areas[k] > 0.0;
    match selection {
        FragmentSelection::ObservedArea => {
            let mut order: Vec<usize> = (0..areas.len()).filter(|&k| positive(k)).collect();
            order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
            order
        }
        FragmentSelection::Predicted
        | FragmentSelection::CrossRun
        | FragmentSelection::PatternFit
        | FragmentSelection::PatternProfile => {
            let mut order: Vec<usize> = (0..areas.len())
                .filter(|&k| positive(k) && preds[k].is_finite())
                .collect();
            order.sort_by(|&a, &b| {
                preds[b]
                    .total_cmp(&preds[a])
                    .then(areas[b].total_cmp(&areas[a]))
            });
            order
        }
    }
}

/// Weighted quantity of one candidate using interned CSR ids (`sum(weight x area)`).
fn weighted_quantity_ids(
    areas: &[f64],
    name_ids: impl Iterator<Item = u16>,
    weights: (&[u16], &[f64]),
    frag_map: &[Option<u16>],
) -> Option<(Option<f64>, usize, &'static str)> {
    let (mut q, mut used) = (0.0f64, 0usize);
    for (&a, nid) in areas.iter().zip(name_ids) {
        if let Some(fid) = frag_map.get(nid as usize).copied().flatten() {
            if let Some(w) = lookup_level(weights, fid) {
                if a.is_finite() && a > 0.0 && w > 0.0 {
                    q += w * a;
                    used += 1;
                }
            }
        }
    }
    (q.is_finite() && q > 0.0).then_some((Some(q), used, "quantified"))
}

/// Weighted quantity of one candidate: `sum(weight x area)` over its fragments with a
/// positive area. `None` (the caller keeps the `predicted` top-N rule) when no weighted
/// fragment has a positive area in this run.
#[cfg(test)]
fn weighted_quantity<'a>(
    areas: &[f64],
    names: impl Iterator<Item = &'a str>,
    weights: &BTreeMap<String, f64>,
) -> Option<(Option<f64>, usize, &'static str)> {
    let (mut q, mut used) = (0.0f64, 0usize);
    for (&a, name) in areas.iter().zip(names) {
        if let Some(&w) = weights.get(name) {
            if a.is_finite() && a > 0.0 && w > 0.0 {
                q += w * a;
                used += 1;
            }
        }
    }
    (q.is_finite() && q > 0.0).then_some((Some(q), used, "quantified"))
}

/// Per row of a run's fragment table, whether [`fit_cross_run`] reads it: every row of a
/// candidate's first block of consecutive rows, and none of a later block of the same
/// candidate.
#[cfg(test)]
fn first_candidate_blocks(cid: &[u32]) -> Vec<bool> {
    let mut seen = CidSet::over(cid);
    let mut keep = vec![true; cid.len()];
    let mut i = 0;
    while i < cid.len() {
        let mut j = i;
        while j < cid.len() && cid[j] == cid[i] {
            j += 1;
        }
        if !seen.insert(cid[i]) {
            keep[i..j].fill(false);
        }
        i = j;
    }
    keep
}

const MAX_CROSS_RUN_READERS: usize = 6;
type PerHalfwidth = [(f64, u32); CROSS_RUN_HALFWIDTHS];

struct RunCrossSummary {
    repeated: usize,
    names: Vec<String>,
    flank: FastMap<u64, (f64, u32)>,
    flank_h: FastMap<u64, PerHalfwidth>,
    brightest: Vec<(u32, f64, f64)>,
    obs: Vec<(u64, f64, f64)>,
}

fn build_fragment_levels(
    present_cids: FastSet<u32>,
    entries: FastMap<u64, f64>,
    raw_names: &[String],
) -> Result<FragmentLevels> {
    let mut used = vec![false; raw_names.len()];
    for &key in entries.keys() {
        used[(key & 0xffff) as usize] = true;
    }
    let mut ordered: Vec<(u16, &str)> = used
        .iter()
        .enumerate()
        .filter_map(|(i, &u)| u.then_some((i as u16, raw_names[i].as_str())))
        .collect();
    ordered.sort_by(|a, b| a.1.cmp(b.1));

    let mut names = Vec::with_capacity(ordered.len());
    let mut name_to_id = BTreeMap::new();
    let mut old_to_new = vec![u16::MAX; raw_names.len()];
    for (new_idx, &(old_id, nm)) in ordered.iter().enumerate() {
        let new_id = u16::try_from(new_idx).map_err(|_| {
            anyhow!(
                "the cross-run fit supports at most {} distinct fragment names",
                u16::MAX
            )
        })?;
        names.push(nm.to_owned());
        name_to_id.insert(nm.to_owned(), new_id);
        old_to_new[old_id as usize] = new_id;
    }

    let mut cids: Vec<u32> = present_cids.into_iter().collect();
    cids.sort_unstable();
    let mut flat: Vec<(u32, u16, f64)> = Vec::with_capacity(entries.len());
    for (key, val) in entries {
        let c = (key >> 16) as u32;
        let old_fid = (key & 0xffff) as usize;
        flat.push((c, old_to_new[old_fid], val));
    }
    flat.sort_unstable_by_key(|&(c, fid, _)| (c, fid));

    let mut cand_off = Vec::with_capacity(cids.len() + 1);
    cand_off.push(0u32);
    let mut frag_id = Vec::with_capacity(flat.len());
    let mut value = Vec::with_capacity(flat.len());
    let mut fi = 0usize;
    for &c in &cids {
        while fi < flat.len() && flat[fi].0 == c {
            frag_id.push(flat[fi].1);
            value.push(flat[fi].2);
            fi += 1;
        }
        let end = u32::try_from(frag_id.len())
            .map_err(|_| anyhow!("fragment levels table exceeds u32 offset capacity"))?;
        cand_off.push(end);
    }
    debug_assert_eq!(fi, flat.len());
    Ok(FragmentLevels {
        names,
        name_to_id,
        cids,
        cand_off,
        frag_id,
        value,
    })
}

fn read_cross_run_table(
    path: &str,
    want_weights: bool,
    want_background: bool,
    want_width: bool,
) -> Result<RunCrossSummary> {
    let t = TableFile::open(path)?;
    let need_err = |col: &str| -> anyhow::Error {
        anyhow!(
            "the cross-run fit reads `{col}` from {path}: pass the first-pass tables of \
             the cross-run export (fragment_quant v5, quant --export-cross-run)"
        )
    };
    let need_total = want_weights || want_width;
    let mut cols: Vec<&str> = vec!["candidate_id", "fragment_name"];
    if !t.has_column("candidate_id") {
        anyhow::bail!("{path} has no column 'candidate_id'");
    }
    if !t.has_column("fragment_name") {
        anyhow::bail!("{path} has no column 'fragment_name'");
    }
    if need_total {
        if !t.has_column("quantity") {
            return Err(need_err("quantity"));
        }
        cols.push("quantity");
    }
    if want_background {
        if !t.has_column("flank_mean") {
            return Err(need_err("flank_mean"));
        }
        cols.push("flank_mean");
    }
    const FH_COLS: [&str; CROSS_RUN_HALFWIDTHS] = [
        "flank_mean_h3",
        "flank_mean_h4",
        "flank_mean_h5",
        "flank_mean_h6",
        "flank_mean_h7",
    ];
    if want_width {
        if !t.has_column("peak_hwhm") {
            return Err(need_err("peak_hwhm"));
        }
        cols.push("peak_hwhm");
        for &c in &FH_COLS {
            if !t.has_column(c) {
                return Err(need_err(c));
            }
            cols.push(c);
        }
    }
    if want_weights {
        if !t.has_column("apex_corr") {
            return Err(need_err("apex_corr"));
        }
        cols.push("apex_corr");
    }

    let reader = t.batches_dict(Some(&cols), 1 << 16, &["fragment_name"])?;
    let sch = reader.schema();
    let i_cid = sch.index_of("candidate_id")?;
    let i_name = sch.index_of("fragment_name")?;
    let i_area = need_total.then(|| sch.index_of("quantity")).transpose()?;
    let i_fm = want_background
        .then(|| sch.index_of("flank_mean"))
        .transpose()?;
    let i_hw = want_width.then(|| sch.index_of("peak_hwhm")).transpose()?;
    let i_fh: Option<[usize; CROSS_RUN_HALFWIDTHS]> = if want_width {
        let mut arr = [0usize; CROSS_RUN_HALFWIDTHS];
        for (j, &c) in FH_COLS.iter().enumerate() {
            arr[j] = sch.index_of(c)?;
        }
        Some(arr)
    } else {
        None
    };
    let i_corr = want_weights
        .then(|| sch.index_of("apex_corr"))
        .transpose()?;

    let mut interner = StrInterner::new();
    let mut seen: FastSet<u32> = FastSet::default();
    let mut prev_cid: Option<u32> = None;
    let mut cur_keep = false;
    let mut cur_tot = 0.0f64;
    let mut cur_hw = f64::NAN;
    let mut cur_block: Vec<(u16, f64, f64)> = Vec::new();
    let mut repeated = 0usize;
    let mut flank: FastMap<u64, (f64, u32)> = FastMap::default();
    let mut flank_h: FastMap<u64, PerHalfwidth> = FastMap::default();
    let mut brightest: Vec<(u32, f64, f64)> = Vec::new();
    let mut obs: Vec<(u64, f64, f64)> = Vec::new();

    let flush = |prev: u32,
                 tot: f64,
                 hw: f64,
                 block: &mut Vec<(u16, f64, f64)>,
                 brightest: &mut Vec<(u32, f64, f64)>,
                 obs: &mut Vec<(u64, f64, f64)>| {
        if want_width {
            brightest.push((prev, tot, hw));
        }
        if want_weights {
            for (fid, a, corr) in block.drain(..) {
                if a > 0.0 && tot > 0.0 {
                    let ls = (a / tot).ln();
                    if ls.is_finite() {
                        obs.push((pack_cid_fid(prev, fid), ls, corr));
                    }
                }
            }
        }
    };

    for b in reader {
        let b = b?;
        let cid_col = b
            .column(i_cid)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("column 'candidate_id' is not u32 in {path}"))?;
        let name_col = StrBatch::of(b.column(i_name))
            .ok_or_else(|| anyhow!("column 'fragment_name' is not utf8 in {path}"))?;
        interner.begin(&name_col);
        let area_col = i_area
            .map(|ix| {
                b.column(ix)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err("quantity"))
            })
            .transpose()?;
        let fm_col = i_fm
            .map(|ix| {
                b.column(ix)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err("flank_mean"))
            })
            .transpose()?;
        let hw_col = i_hw
            .map(|ix| {
                b.column(ix)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err("peak_hwhm"))
            })
            .transpose()?;
        let fh_cols: Option<[&Float64Array; CROSS_RUN_HALFWIDTHS]> = match i_fh {
            Some(ixs) => Some([
                b.column(ixs[0])
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err(FH_COLS[0]))?,
                b.column(ixs[1])
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err(FH_COLS[1]))?,
                b.column(ixs[2])
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err(FH_COLS[2]))?,
                b.column(ixs[3])
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err(FH_COLS[3]))?,
                b.column(ixs[4])
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err(FH_COLS[4]))?,
            ]),
            None => None,
        };
        let corr_col = i_corr
            .map(|ix| {
                b.column(ix)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| need_err("apex_corr"))
            })
            .transpose()?;
        let cid_nulls = cid_col.null_count() > 0;
        let area_nulls = area_col.is_some_and(|a| a.null_count() > 0);
        let fm_nulls = fm_col.is_some_and(|a| a.null_count() > 0);
        let hw_nulls = hw_col.is_some_and(|a| a.null_count() > 0);
        let corr_nulls = corr_col.is_some_and(|a| a.null_count() > 0);

        for k in 0..b.num_rows() {
            if cid_nulls && cid_col.is_null(k) {
                anyhow::bail!("column 'candidate_id' contains a null in {path}");
            }
            let c = cid_col.value(k);
            if prev_cid != Some(c) {
                if cur_keep {
                    if let Some(prev) = prev_cid {
                        flush(
                            prev,
                            cur_tot,
                            cur_hw,
                            &mut cur_block,
                            &mut brightest,
                            &mut obs,
                        );
                    }
                }
                prev_cid = Some(c);
                cur_keep = seen.insert(c);
                cur_tot = 0.0;
                cur_hw = hw_col.map_or(f64::NAN, |a| {
                    if hw_nulls && a.is_null(k) {
                        f64::NAN
                    } else {
                        a.value(k)
                    }
                });
                cur_block.clear();
            }
            if !cur_keep {
                repeated += 1;
                continue;
            }
            let fid_u32 = interner
                .row(&name_col, k)
                .ok_or_else(|| anyhow!("column 'fragment_name' contains a null in {path}"))?;
            let fid = u16::try_from(fid_u32).map_err(|_| {
                anyhow!(
                    "the cross-run fit supports at most {} distinct fragment names",
                    u16::MAX
                )
            })?;
            let key = pack_cid_fid(c, fid);
            if let Some(fm_a) = fm_col {
                let v = if fm_nulls && fm_a.is_null(k) {
                    f64::NAN
                } else {
                    fm_a.value(k)
                };
                if v.is_finite() {
                    let e = flank.entry(key).or_insert((0.0, 0));
                    e.0 += v;
                    e.1 += 1;
                }
            }
            if let Some(fh_arr) = &fh_cols {
                let e = flank_h
                    .entry(key)
                    .or_insert([(0.0, 0); CROSS_RUN_HALFWIDTHS]);
                for (j, col) in fh_arr.iter().enumerate() {
                    let v = if col.null_count() > 0 && col.is_null(k) {
                        f64::NAN
                    } else {
                        col.value(k)
                    };
                    if v.is_finite() {
                        e[j].0 += v;
                        e[j].1 += 1;
                    }
                }
            }
            if let Some(area_a) = area_col {
                let a = if area_nulls && area_a.is_null(k) {
                    f64::NAN
                } else {
                    area_a.value(k)
                };
                cur_tot += a;
                if let Some(corr_a) = corr_col {
                    let corr = if corr_nulls && corr_a.is_null(k) {
                        f64::NAN
                    } else {
                        corr_a.value(k)
                    };
                    cur_block.push((fid, a, corr));
                }
            }
        }
    }
    if cur_keep {
        if let Some(prev) = prev_cid {
            flush(
                prev,
                cur_tot,
                cur_hw,
                &mut cur_block,
                &mut brightest,
                &mut obs,
            );
        }
    }
    Ok(RunCrossSummary {
        repeated,
        names: interner.into_values(),
        flank,
        flank_h,
        brightest,
        obs,
    })
}

/// Fit the cross-run step from the first-pass `fragment_quant` tables of every run (the
/// cross-run export, v5), in run order, including the pattern fit when `cfg` asks for it.
pub fn fit_cross_run(fragment_tables: &[String], cfg: &QuantConfig) -> Result<CrossRunFit> {
    fit_cross_run_opts(fragment_tables, cfg, true)
}

/// [`fit_cross_run`] with explicit control over whether [`quant_pattern::fit_pattern`] runs.
pub fn fit_cross_run_opts(
    fragment_tables: &[String],
    cfg: &QuantConfig,
    include_pattern: bool,
) -> Result<CrossRunFit> {
    let want_weights = cfg.fragment_selection == FragmentSelection::CrossRun;
    let baseline_auto =
        (cfg.baseline_subtract.is_auto() && cfg.fragment_selection.uses_pattern_fit()).then(|| {
            let shares: Vec<Option<f64>> = fragment_tables
                .iter()
                .map(|t| flank_zero_share_of(t))
                .collect();
            let a = BaselineAuto::decide(shares, cfg.baseline_auto_zero_share);
            match a.median {
                Some(m) => info!(
                    experiment_flank_zero_share = m,
                    threshold = a.threshold,
                    applied = a.applied,
                    "quant: baseline_subtract = auto: the experiment background is {}",
                    if a.applied {
                        "subtracted (the flanks carry a floor)"
                    } else {
                        "not subtracted (the flanks are mostly exact zeros)"
                    }
                ),
                None => warn!(
                    "quant: baseline_subtract = auto: no first-pass table records its share of \
                 exactly-zero flank samples (written by quant --export-cross-run since \
                 2026-11-07), so no background is subtracted"
                ),
            }
            a
        });
    let want_background = cfg.baseline_source == BaselineSource::Experiment
        || baseline_auto.as_ref().is_some_and(|a| a.applied);
    let scale = cfg.fixed_scan_halfwidth_scale;
    let want_width = scale > 0.0;

    let mut weights: Option<FragmentLevels> = None;
    let mut half: Option<CandidateHalfwidths> = None;
    let mut background: Option<FragmentLevels> = None;

    if want_weights || want_background || want_width {
        let mut global_interner = StrInterner::new();
        let mut brightest: FastMap<u32, (f64, f64)> = FastMap::default();
        let mut flank_acc: FastMap<u64, (f64, u32)> = FastMap::default();
        let mut flank_h_acc: FastMap<u64, PerHalfwidth> = FastMap::default();
        let mut obs_acc: FastMap<u64, Vec<(f64, f64)>> = FastMap::default();

        let readers = rayon::current_num_threads().clamp(1, MAX_CROSS_RUN_READERS);
        for wave in fragment_tables.chunks(readers) {
            let wave_res: Vec<Result<RunCrossSummary>> = wave
                .par_iter()
                .map(|path| read_cross_run_table(path, want_weights, want_background, want_width))
                .collect();
            for (path, res) in wave.iter().zip(wave_res) {
                let run = res?;
                if run.repeated > 0 {
                    warn!(
                        table = %path,
                        rows = run.repeated,
                        "quant: the cross-run fit read a candidate's fragment rows once; the table \
                         holds them more than once"
                    );
                }
                let mut name_map: Vec<u16> = Vec::with_capacity(run.names.len());
                for s in &run.names {
                    let id = u16::try_from(global_interner.intern(s)).map_err(|_| {
                        anyhow!(
                            "the cross-run fit supports at most {} distinct fragment names",
                            u16::MAX
                        )
                    })?;
                    name_map.push(id);
                }
                for (key, (s, k)) in run.flank {
                    let c = (key >> 16) as u32;
                    let nf = name_map[(key & 0xffff) as usize];
                    let e = flank_acc.entry(pack_cid_fid(c, nf)).or_insert((0.0, 0));
                    e.0 += s;
                    e.1 += k;
                }
                for (key, per) in run.flank_h {
                    let c = (key >> 16) as u32;
                    let nf = name_map[(key & 0xffff) as usize];
                    let e = flank_h_acc
                        .entry(pack_cid_fid(c, nf))
                        .or_insert([(0.0, 0); CROSS_RUN_HALFWIDTHS]);
                    for j in 0..CROSS_RUN_HALFWIDTHS {
                        e[j].0 += per[j].0;
                        e[j].1 += per[j].1;
                    }
                }
                for (c, tot, hw) in run.brightest {
                    if !hw.is_finite() {
                        continue;
                    }
                    let e = brightest.entry(c).or_insert((f64::NEG_INFINITY, f64::NAN));
                    if tot > e.0 {
                        *e = (tot, hw);
                    }
                }
                for (key, ls, corr) in run.obs {
                    let c = (key >> 16) as u32;
                    let nf = name_map[(key & 0xffff) as usize];
                    obs_acc
                        .entry(pack_cid_fid(c, nf))
                        .or_default()
                        .push((ls, corr));
                }
            }
        }

        let global_names = global_interner.into_values();
        if want_weights {
            let mut by_cid: FastMap<u32, Vec<(u16, f64)>> = FastMap::default();
            let mut present_cids: FastSet<u32> = FastSet::default();
            for (key, v) in obs_acc {
                let mut ls: Vec<f64> = v.iter().map(|x| x.0).collect();
                let med = quant_pattern::median_in_place_or(&mut ls, 0.0);
                let mut dev: Vec<f64> = v.iter().map(|x| (x.0 - med).abs()).collect();
                let dev = quant_pattern::median_in_place_or(&mut dev, 0.0);
                let mut corr: Vec<f64> = v.iter().map(|x| x.1).filter(|x| x.is_finite()).collect();
                let corr = quant_pattern::median_in_place_or(&mut corr, 0.0);
                let c = (key >> 16) as u32;
                let fid = (key & 0xffff) as u16;
                present_cids.insert(c);
                by_cid
                    .entry(c)
                    .or_default()
                    .push((fid, corr.max(0.0) / (dev + 0.1)));
            }
            let mut w_entries: FastMap<u64, f64> = FastMap::default();
            for (c, mut list) in by_cid {
                if list.iter().all(|&(_, x)| x <= 0.0) {
                    list.iter_mut().for_each(|(_, x)| *x = 1.0);
                }
                for (fid, val) in list {
                    w_entries.insert(pack_cid_fid(c, fid), val);
                }
            }
            weights = Some(build_fragment_levels(
                present_cids,
                w_entries,
                &global_names,
            )?);
        } else {
            drop(obs_acc);
        }
        if want_width {
            let mut hw_pairs: Vec<(u32, u8)> = brightest
                .into_iter()
                .map(|(c, (_, hw))| {
                    let h = (scale * hw).round().clamp(
                        CROSS_RUN_HALFWIDTH_MIN as f64,
                        CROSS_RUN_HALFWIDTH_MAX as f64,
                    );
                    (c, h as u8)
                })
                .collect();
            hw_pairs.sort_unstable_by_key(|&(c, _)| c);
            let mut cids = Vec::with_capacity(hw_pairs.len());
            let mut vals = Vec::with_capacity(hw_pairs.len());
            for (c, h) in hw_pairs {
                cids.push(c);
                vals.push(h);
            }
            half = Some(CandidateHalfwidths { cids, vals });
        } else {
            drop(brightest);
        }
        if want_background {
            let mut present_cids: FastSet<u32> = FastSet::default();
            let mut bg_entries: FastMap<u64, f64> = FastMap::default();
            for (key, (s, k)) in flank_acc {
                present_cids.insert((key >> 16) as u32);
                bg_entries.insert(key, s / k as f64);
            }
            if let Some(half_map) = &half {
                for (key, per) in flank_h_acc {
                    let c = (key >> 16) as u32;
                    let Some(h) = half_map.get(c) else {
                        continue;
                    };
                    present_cids.insert(c);
                    let (sum, k) = per[h - CROSS_RUN_HALFWIDTH_MIN];
                    if k > 0 {
                        bg_entries.insert(key, sum / k as f64);
                    } else {
                        bg_entries.remove(&key);
                    }
                }
            }
            background = Some(build_fragment_levels(
                present_cids,
                bg_entries,
                &global_names,
            )?);
        } else {
            drop((flank_acc, flank_h_acc));
        }
        drop(global_names);
    }

    let pattern = if include_pattern && cfg.fragment_selection.uses_pattern_fit() {
        let fit = quant_pattern::fit_pattern_with_options(
            fragment_tables,
            cfg.snr_rule(),
            cfg.pattern_coelution_weight,
            cfg.uses_elution_kernel() || cfg.pattern_edge_baseline,
            cfg.quant_confidence,
            cfg.pattern_frag_cal,
        )?;
        match &fit {
            Some(f) => info!(
                phi = f.phi,
                dt_s = f.dt,
                cells = f.n_cells,
                candidates = f.observed.len(),
                "quant: pattern fit (label-free dispersion)"
            ),
            None => warn!(
                runs = fragment_tables.len(),
                "quant: the pattern dispersion could not be estimated (no candidate in at \
                 least 3 runs, or runs that do not vary); the pattern rule falls back to \
                 predicted"
            ),
        }
        fit
    } else {
        None
    };
    Ok(CrossRunFit {
        weights,
        background,
        halfwidth: half,
        pattern,
        baseline_auto,
    })
}

/// Distinct values of the scored table's `source` column, or `None` when the column is
/// absent (a single-run table from before pooled rescoring stamped it).
///
/// `rescore` writes `source` as u32. The previous guard read it as i32 and treated the
/// resulting type error like an absent column, so the pooled-table refusal above never
/// ran on the engine's own output: a pooled table quantified against one run's
/// chromatograms produced one identical row per run without a word (docs/29 #1). A
/// present column that is neither u32 nor i32 is an error now, not a shrug.
pub(crate) fn pooled_source_count(ps: &TableFile, path: &str) -> Result<Option<usize>> {
    if !ps.has_column("source") {
        return Ok(None);
    }
    let idx = ps.schema.index_of("source")?;
    let dtype = ps.schema.field(idx).data_type().clone();
    let is_u32 = match dtype {
        DataType::UInt32 => true,
        DataType::Int32 => false,
        other => anyhow::bail!(
            "column `source` in {path} is present but neither u32 (what rescore writes) \
             nor i32: column 'source' is not u32 (found {other:?})"
        ),
    };
    if ps.nrows == 0 {
        return Ok(Some(0));
    }
    // Zero-I/O fast path: every leaf is REQUIRED (no nulls possible) and every non-empty
    // row group has identical finite min == max.
    if ps.all_leaves_required() {
        if let Ok(stats) = ps.row_group_stats("source") {
            let mut single: Option<f64> = None;
            let mut all_equal = true;
            let mut saw_nonempty = false;
            for s in &stats {
                if s.rows == 0 {
                    continue;
                }
                saw_nonempty = true;
                match (s.min, s.max) {
                    (Some(lo), Some(hi)) if lo.is_finite() && lo == hi => match single {
                        None => single = Some(lo),
                        Some(v) if v == lo => {}
                        _ => {
                            all_equal = false;
                            break;
                        }
                    },
                    _ => {
                        all_equal = false;
                        break;
                    }
                }
            }
            if saw_nonempty && all_equal {
                return Ok(Some(1));
            }
        }
    }
    let mut row_off = 0usize;
    if is_u32 {
        let mut seen: FastSet<u32> = FastSet::default();
        for b in ps.batches(Some(&["source"]), 1 << 16)? {
            let b = b?;
            let a = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("column 'source' in {path} is not u32"))?;
            mumdia_io::table::require_no_nulls(a, "source", path, row_off)?;
            for &v in a.values().iter() {
                seen.insert(v);
            }
            row_off += a.len();
        }
        Ok(Some(seen.len()))
    } else {
        let mut seen: FastSet<i32> = FastSet::default();
        for b in ps.batches(Some(&["source"]), 1 << 16)? {
            let b = b?;
            let a = b
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow!("column 'source' in {path} is not i32"))?;
            mumdia_io::table::require_no_nulls(a, "source", path, row_off)?;
            for &v in a.values().iter() {
                seen.insert(v);
            }
            row_off += a.len();
        }
        Ok(Some(seen.len()))
    }
}

#[cfg(test)]
mod tests;

pub(crate) mod trace_tol;

#[cfg(test)]
mod source_guard_tests;

/// `quant.window_centre = profile` and the pattern rules, end to end through [`run`] and
/// [`fit_cross_run`] on a synthetic three-run experiment, against the values the prototype
/// the methods were confirmed with gives on the same data
/// (`bench/quant_methods/synth_ref.py`, case 1).
#[cfg(test)]
mod pattern_tests;
