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
use arrow::array::{Array, Float32Array, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{
    BaselineSource, FragmentSelection, PatternSource, QuantConfig, QuantQColumn, RollupMethod,
    WindowCentre,
};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{column_names, write_table, Col, ListF32, TableFile};

use super::q1quant::{self, Q1QuantInputs, Q1Status};
use super::quant_pattern::{self, ElutionKernel, PatternFit, PatternInput, PatternQuantity};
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
/// `first_pass_accepted` for `source` (`(source, first-pass candidate_id)` pairs at
/// `run_psm_q <= mbr.q_anchor`, targets only). A decoy row maps to its paired target's
/// entry, so it can be in the set too; quant reads target rows only, so that never reaches
/// a quantity.
pub fn first_pass_ids_of_run(
    entry_of: &[u32],
    first_pass_accepted: &BTreeSet<(u32, u32)>,
    source: u32,
) -> BTreeSet<u32> {
    entry_of
        .iter()
        .enumerate()
        .filter(|(_, &e)| first_pass_accepted.contains(&(source, e)))
        .map(|(c, _)| c as u32)
        .collect()
}

/// One value per (candidate, fragment name), fitted over every run of an experiment.
pub type FragmentLevels = BTreeMap<u32, BTreeMap<String, f64>>;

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
    pub halfwidth: Option<BTreeMap<u32, usize>>,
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
fn flank_zero_counts(inten: &[f32], lo: usize, hi: usize, flank: usize) -> (u16, u16) {
    let left = &inten[lo.saturating_sub(flank)..lo];
    let right = &inten[hi..(hi + flank).min(inten.len())];
    let (mut z, mut n) = (0u16, 0u16);
    for &x in left.iter().chain(right) {
        if x.is_finite() {
            n = n.saturating_add(1);
            if x == 0.0 {
                z = z.saturating_add(1);
            }
        }
    }
    (z, n)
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
    let right: Vec<f64> = s[CROSS_RUN_HALFWIDTH_MAX..].to_vec();
    let left: Vec<f64> = s[..=CROSS_RUN_HALFWIDTH_MAX]
        .iter()
        .rev()
        .copied()
        .collect();
    (side(&right) + side(&left)) / 2.0
}

/// Interned fragment names. A chromatogram table has tens of millions of rows and only a
/// few dozen distinct fragment names (`y1`..`y30`, `b1`..), so a row carries a name id and
/// each string is stored once instead of the `String` per row this stage used to keep.
#[derive(Default)]
struct NameTab {
    ids: HashMap<String, u32>,
    names: Vec<String>,
}

impl NameTab {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.ids.get(s) {
            return i;
        }
        let i = self.names.len() as u32;
        self.names.push(s.to_string());
        self.ids.insert(s.to_string(), i);
        i
    }

    fn get(&self, id: u32) -> &str {
        &self.names[id as usize]
    }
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

    /// An empty set over `min(ids)..=max(ids)`; every id later inserted must lie there.
    fn over(ids: &[u32]) -> CidSet {
        let (Some(&base), Some(&top)) = (ids.iter().min(), ids.iter().max()) else {
            return CidSet::empty();
        };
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
    name_id: Vec<u32>,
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
    /// Row `r`'s intensities are `int_vals[int_off[r]..int_off[r + 1]]`.
    int_off: Vec<usize>,
    int_vals: Vec<f32>,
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

    /// Store `rt` as an axis id, reusing an axis already stored for the open candidate
    /// when the values are identical (the common case: one grid per candidate).
    fn axis_for(&mut self, cid: u32, rt: &[f32]) -> Result<u32> {
        if self.open_cid != Some(cid) {
            self.open_cid = Some(cid);
            self.open_axis_lo = self.axis_off.len() - 1;
        }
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

    #[cfg_attr(not(test), allow(dead_code))]
    fn push(&mut self, cid: u32, name: &str, pred: f32, rt: &[f32], inten: &[f32]) -> Result<()> {
        self.push_with_mz(cid, name, pred, None, rt, inten)
    }

    fn push_with_mz(
        &mut self,
        cid: u32,
        name: &str,
        pred: f32,
        mz: Option<f32>,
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
        let axis_id = self.axis_for(cid, rt)?;
        let name_id = self.names.intern(name);
        self.cid.push(cid);
        self.name_id.push(name_id);
        self.pred.push(pred);
        if let Some(m) = mz {
            self.mz.push(m);
        }
        self.axis_id.push(axis_id);
        self.int_vals.extend_from_slice(inten);
        self.int_off.push(self.int_vals.len());
        Ok(())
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
        // `other`'s axis ids, in this store's numbering. A prefix axis that the open window
        // already holds maps onto it and is not copied; everything else is minted in
        // `other`'s order, which is the order the single pass mints it in.
        let mut minted_prefix = 0usize;
        let mut map: Vec<u32> = Vec::with_capacity(n_axes);
        for a in 0..n_axes {
            let vals = &other.axis_vals[other.axis_off[a]..other.axis_off[a + 1]];
            let reuse = if a < prefix_axes {
                self.open_axis_matching(vals)
            } else {
                None
            };
            match reuse {
                Some(existing) => map.push(existing),
                None => {
                    map.push((self.axis_off.len() - 1) as u32);
                    self.axis_vals.extend_from_slice(vals);
                    self.axis_off.push(self.axis_vals.len());
                    self.axis_strict.push(other.axis_strict[a]);
                    minted_prefix += usize::from(a < prefix_axes);
                }
            }
        }
        let name_map: Vec<u32> = other
            .names
            .names
            .iter()
            .map(|n| self.names.intern(n))
            .collect();
        let int_base = self.int_vals.len();
        self.int_off
            .extend(other.int_off[1..].iter().map(|o| int_base + o));
        self.int_vals.extend_from_slice(&other.int_vals);
        self.cid.extend_from_slice(&other.cid);
        self.pred.extend_from_slice(&other.pred);
        self.mz.extend_from_slice(&other.mz);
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

    fn inten(&self, row: usize) -> &[f32] {
        &self.int_vals[self.int_off[row]..self.int_off[row + 1]]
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
        (0..self.nrows()).find(|&r| {
            self.axis_len(self.axis_id[r]) != Some(self.int_off[r + 1] - self.int_off[r])
        })
    }

    fn name(&self, row: usize) -> &str {
        self.names.get(self.name_id[row])
    }

    /// Payload bytes by part, for [`crate::memlog::report`].
    fn mem_parts(&self) -> Vec<(&'static str, usize)> {
        use crate::memlog::bytes_of;
        vec![
            ("intensities", bytes_of(&self.int_vals)),
            ("rt_axes", bytes_of(&self.axis_vals)),
            (
                "row_index",
                bytes_of(&self.cid)
                    + bytes_of(&self.name_id)
                    + bytes_of(&self.pred)
                    + bytes_of(&self.axis_id)
                    + bytes_of(&self.int_off),
            ),
            (
                "axis_index",
                bytes_of(&self.axis_off) + bytes_of(&self.axis_strict),
            ),
        ]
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

/// Trapezoidal integral of one fragment trace restricted to RT in `[lo, hi]`.
/// Reuses [`trapezoid`] on the in-window samples so the single-sample rule is
/// identical; an empty window integrates to 0. When `envelope` is set, the
/// in-window intensities are passed through [`center_envelope_1d`] first to strip
/// co-eluting interference in the peak wings before integration.
///
/// `sorted` says `rt` is non-decreasing and NaN-free ([`ChromStore::rt_sorted`]): the
/// in-window samples are then one run, found by binary search and integrated in place.
fn trapezoid_window(
    rt: &[f32],
    inten: &[f32],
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
            return trapezoid(&rt[a..b], &inten[a..b]);
        }
        let mut wi = inten[a..b].to_vec();
        center_envelope_1d(&mut wi);
        return trapezoid(&rt[a..b], &wi);
    }
    let mut wr: Vec<f32> = Vec::new();
    let mut wi: Vec<f32> = Vec::new();
    for k in 0..rt.len() {
        let r = rt[k] as f64;
        if r >= lo && r <= hi {
            wr.push(rt[k]);
            wi.push(inten[k]);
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

/// Background level for a fixed-scan window `[lo, hi)`: the `quantile` quantile of
/// the intensities in the flanks (`flank` samples on each side, clipped to the
/// trace). Returns 0 when no flank sample exists.
fn flank_baseline(inten: &[f32], lo: usize, hi: usize, flank: usize, quantile: f64) -> f32 {
    let mut v: Vec<f32> = Vec::with_capacity(2 * flank);
    let fl = lo.saturating_sub(flank);
    v.extend_from_slice(&inten[fl..lo]);
    let fh = (hi + flank).min(inten.len());
    if hi < fh {
        v.extend_from_slice(&inten[hi..fh]);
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
    baseline_window(&mut w, inten, lo, hi, baseline);
    integrate_window(&rt[lo..hi], &mut w, envelope)
}

/// Samples `[lo, hi)` after the optional flank-baseline subtraction
/// (`baseline = Some((flank, quantile))`), clipped at zero, before any envelope: what
/// [`integrate_window`] integrates and what [`window_correlations`] correlates. Written
/// into `w`, the caller's buffer, so a candidate's fragments share one allocation.
fn baseline_window(
    w: &mut Vec<f32>,
    inten: &[f32],
    lo: usize,
    hi: usize,
    baseline: Option<(usize, f64)>,
) {
    w.clear();
    w.extend_from_slice(&inten[lo..hi]);
    if let Some((flank, quantile)) = baseline {
        let b = flank_baseline(inten, lo, hi, flank, quantile);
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
fn flank_mean(inten: &[f32], lo: usize, hi: usize, flank: usize) -> f64 {
    let left = &inten[lo.saturating_sub(flank)..lo];
    let right = &inten[hi..(hi + flank).min(inten.len())];
    let n = left.len() + right.len();
    if n == 0 {
        return f64::NAN;
    }
    left.iter().chain(right).map(|&x| x as f64).sum::<f64>() / n as f64
}

/// Correlation of each fragment with the sum of the candidate's other fragments, over the
/// fixed-window samples (positionally aligned from each window's first sample; shorter
/// windows are zero-padded). NaN where a fragment has no window. Population Pearson
/// ([`crate::stats::pearson`]), so a flat window correlates 0. The `apex_corr` of the
/// cross-run export.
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
fn peak_window(
    rows: &[usize],
    store: &ChromStore,
    frac: f64,
    grace: usize,
    apex_hint: Option<f64>,
) -> (f64, f64, f64) {
    // Does every non-empty row of this candidate sample the same strictly increasing
    // axis? An empty trace contributes no sample and so cannot widen the union.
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
    let shared = shared.filter(|&a| uniform && store.axis_strict[a as usize]);

    let mut owned_axis: Vec<f32> = Vec::new();
    let (prof, cnt) = if let Some(a) = shared {
        let n = store.axis(a).len();
        let mut prof = vec![0.0f64; n];
        let mut cnt = vec![0u32; n];
        for &i in rows {
            for (k, &v) in store.inten(i).iter().enumerate() {
                prof[k] += v as f64;
                if v > 0.0 {
                    cnt[k] += 1;
                }
            }
        }
        (prof, cnt)
    } else {
        let total: usize = rows.iter().map(|&i| store.inten(i).len()).sum();
        let mut samples: Vec<(u32, f32)> = Vec::with_capacity(total);
        for &i in rows {
            let rts = store.rt(i);
            let ins = store.inten(i);
            for k in 0..rts.len() {
                samples.push((rts[k].to_bits(), ins[k]));
            }
        }
        // Stable, so within one RT the contributions keep their (row, sample) order --
        // the order the map accumulated them in.
        samples.sort_by_key(|s| s.0);
        let mut prof: Vec<f64> = Vec::new();
        let mut cnt: Vec<u32> = Vec::new();
        let mut k = 0usize;
        while k < samples.len() {
            let bits = samples[k].0;
            let mut sum = 0.0f64;
            let mut c = 0u32;
            while k < samples.len() && samples[k].0 == bits {
                sum += samples[k].1 as f64;
                if samples[k].1 > 0.0 {
                    c += 1;
                }
                k += 1;
            }
            owned_axis.push(f32::from_bits(bits));
            prof.push(sum);
            cnt.push(c);
        }
        (prof, cnt)
    };
    let axis: &[f32] = match shared {
        Some(a) => store.axis(a),
        None => &owned_axis,
    };
    if axis.len() < 2 {
        // Nothing to bound; apex is the lone RT if present, else NaN.
        let apex = axis.first().map_or(f64::NAN, |&r| r as f64);
        return (f64::NEG_INFINITY, f64::INFINITY, apex);
    }
    // [`nearest_index`] may binary-search only an ascending axis. The shared one was
    // checked strictly increasing when it was stored ([`ChromStore::axis_strict`]). The
    // merged one is ordered by BIT PATTERN, which is value order only while no RT is
    // negative or NaN -- and the previous test, "the last sample is `>= 0.0`", passes for
    // `-0.0`, whose bits sort after every positive f32. An axis ending in `-0.0` was
    // therefore declared sorted while descending at its last step, and the search and the
    // scan then disagreed on `ai`, which is the apex index that sizes the integration
    // window. Check the order itself instead: one pass over an axis the sort above already
    // paid O(n log n) for, and it needs no argument about the bit layout. Strict `<` is
    // right because the merge already deduped by bits, so the only way two neighbours can
    // compare equal is `0.0` against `-0.0`.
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
        let max_cnt = cnt.iter().copied().max().unwrap_or(0);
        let thresh = max_cnt.saturating_sub(1).max(1);
        let mut ai = 0usize;
        let mut best = f64::NEG_INFINITY;
        let mut found = false;
        for (i, &v) in prof.iter().enumerate() {
            if cnt[i] >= thresh && v > best {
                best = v;
                ai = i;
                found = true;
            }
        }
        if !found {
            best = f64::NEG_INFINITY;
            for (i, &v) in prof.iter().enumerate() {
                if v > best {
                    best = v;
                    ai = i;
                }
            }
        }
        ai
    };
    let (mut lo, mut hi) = super::features::peak_bounds(&prof, ai, frac, grace);
    // Guarantee a nonzero-width window. A near-1-scan summed XIC (both apex
    // shoulders below the threshold) collapses to lo==hi; trapezoid_window would
    // then hit the single-sample rule and return the apex HEIGHT, not an area
    // (intensity x seconds), mixing units against broad-peak peptides in the same
    // run and corrupting relative/LFQ quantities. Widen to the adjacent grid scans
    // so at least two samples are always integrated (prof.len() >= 2 here).
    if lo == hi {
        if hi + 1 < prof.len() {
            hi += 1;
        }
        lo = lo.saturating_sub(1);
    }
    (axis[lo] as f64, axis[hi] as f64, axis[ai] as f64)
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

/// Assumed decompression factor of the chromatogram parquet, for sizing readers off the
/// file's compressed size. Measured 4.5x on the six-run HYE artifact (802 MB of snappy to
/// 3.62 GB of f32); 6 is used so the estimate errs towards fewer readers.
const CHROM_DECOMPRESSION_FACTOR: u64 = 6;

/// Readers the byte budget allows for row groups of `widest` rows, from the file's
/// compressed bytes per row. `usize::MAX` when the size cannot be taken, which leaves
/// [`CHROM_ROWS_IN_FLIGHT`] in charge rather than refusing to plan.
fn chrom_byte_readers(path: &str, nrows: usize, widest: usize) -> usize {
    let Ok(meta) = std::fs::metadata(path) else {
        return usize::MAX;
    };
    if nrows == 0 {
        return usize::MAX;
    }
    let per_row = (meta.len() / nrows as u64).max(1) * CHROM_DECOMPRESSION_FACTOR;
    let per_group = per_row.saturating_mul(widest as u64).max(1);
    (CHROM_BYTES_IN_FLIGHT / per_group).max(1) as usize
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
    keep_all: bool,
    wanted: &CidSet,
    drop: &CidSet,
    path: &str,
    threads: usize,
) -> Result<ChromStore> {
    // The trace columns, whose names follow the layout, are added per table
    // ([`ChromRead::projection`]).
    let has_mz = want_mz && ch.has_column("frag_mz");
    let mut cols: Vec<&str> = if has_pred {
        vec!["candidate_id", "frag_name", "predicted_intensity"]
    } else {
        vec!["candidate_id", "frag_name"]
    };
    if has_mz {
        cols.push("frag_mz");
    }
    let read = ChromRead {
        cols: &cols,
        has_pred,
        has_mz,
        keep_all,
        wanted,
        drop,
        path,
    };
    // Loaded once for every span: the row selection skips pages through it.
    let ch = &ch.with_offset_index()?;
    let Some((spans, readers)) = chrom_spans(ch, keep_all, wanted, threads, path) else {
        return read.one_pass(ch);
    };
    let mut store = ChromStore::new();
    // Chunked rather than one `par_iter` over every span, because that bounds two things
    // at once: the arrow buffers in flight, and the number of finished per-span stores
    // waiting to be merged, which held all at once would be a second copy of the store.
    for chunk in spans.chunks(readers) {
        let parts: Vec<Result<ChromStore>> =
            chunk.par_iter().map(|span| read.one_pass(span)).collect();
        // Consumed in span order, so a malformed row is reported by the same error the
        // single pass reports and not by whichever thread happened to finish first.
        for part in parts {
            store.append(part?)?;
        }
    }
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
            store.inten(row).len()
        );
    }
    Ok((store, table_end))
}

/// Plan the chromatogram read as row-group spans, with the number to read concurrently, or
/// `None` to read the file in one pass. `threads` is the caller's rayon pool width; it is
/// a parameter rather than a `rayon::current_num_threads()` call inside so the plan can be
/// asserted on any host.
///
/// Pruning trusts the writer's `candidate_id` statistics, which by the parquet
/// specification describe the group's NON-NULL values. A null `candidate_id` is outside
/// this table's contract -- extract writes the column from a `Vec<u32>`, which has no null
/// -- and the single pass does not read it as a candidate either: it takes
/// `a_cid.value(k)`, the raw slot behind the validity bitmap, whose content the decoder
/// does not define. Closing that last gap needs a null count from `row_group_stats`, which
/// is `mumdia-io`'s to add.
fn chrom_spans(
    ch: &TableFile,
    keep_all: bool,
    wanted: &CidSet,
    threads: usize,
    path: &str,
) -> Option<(Vec<TableFile>, usize)> {
    // Footer only: no column data is touched here.
    let stats = ch.row_group_stats("candidate_id").ok()?;
    if stats.len() < 2 {
        return None;
    }
    let widest = stats.iter().map(|s| s.rows).max().unwrap_or(0).max(1);
    let readers = (CHROM_ROWS_IN_FLIGHT / widest)
        .min(chrom_byte_readers(path, ch.nrows, widest))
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
        // A group whose id range holds no accepted id holds no row this stage would store.
        // Note that the per-row rt/intensity length guard already runs only on kept rows
        // (the filter `continue`s before it), so skipping such a group withdraws no check.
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
    // Every group skipped means the file holds nothing this stage would keep. Read ONE
    // group rather than the whole file: what a full read still does here is check the
    // projection and the column types, which one group checks just as well, while the
    // per-row rt/intensity guard runs only on KEPT rows and so was never going to fire.
    // The store is empty either way, and reading 802 MB to produce an empty store is the
    // case pruning exists for.
    if spans.is_empty() {
        let (start, rows) = probe?;
        spans.push(ch.span(start, rows).ok()?);
    }
    Some((spans, readers))
}

/// What one chromatogram read keeps, and how it reads it: shared by every span of a plan.
struct ChromRead<'a> {
    /// The columns read besides the trace columns, whose names follow each table's layout
    /// ([`ChromRead::projection`]).
    cols: &'a [&'a str],
    has_pred: bool,
    has_mz: bool,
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
    mz_f64: Option<&'a arrow::array::Float64Array>,
    mz_f32: Option<&'a Float32Array>,
}

impl<'a> ChromCols<'a> {
    /// The columns of `b` by name, with the type checks and messages the single pass has
    /// always made, in its order (`frag_name`, `rt`, `intensity`, `predicted_intensity`;
    /// the two lists under their v2 names in a v2 table).
    fn of(
        b: &'a RecordBatch,
        has_pred: bool,
        has_mz: bool,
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
        let (mz_f64, mz_f32) = if has_mz {
            let col = b.column(ix("frag_mz")?);
            if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float64Array>() {
                (Some(a), None)
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                (None, Some(a))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        Ok(ChromCols {
            name,
            rt,
            int,
            pred,
            mz_f64,
            mz_f32,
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
    /// One kept row, for candidate `c`, into `store`: its fragment name, its two traces and
    /// its predicted intensity (`0.0` when the table has none).
    ///
    /// The MS1 isotope XIC pseudo-traces (`frag_name` "ms1_*") are precursor channels, not
    /// fragment ions, and neither the peak-window detection nor the top-N sum ever reads
    /// one, so they are not stored at all rather than loaded and skipped later.
    ///
    /// Zero, not NaN, for an absent `predicted_intensity`: the value is only a ranking key,
    /// and `total_cmp` orders NaN above every real intensity, which would silently invert
    /// the `predicted` ranking rather than fail.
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
    ) -> Result<()> {
        // `rt` and `intensity` are two independent list columns, and every integration
        // below slices `intensity` with indices computed from the LENGTH OF `rt`. Extract
        // writes them from paired vectors so they always match, but a chromatograms table
        // is path-addressable: `mumdia quant --chromatograms` accepts one written by
        // anything, and a shorter intensity trace would panic with a slice-index message
        // naming no candidate. Checked here, per row, while the row can still be named.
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
        // The MS1 isotope XIC pseudo-traces are precursor channels, not fragment ions, and
        // no phase below reads one, so they are dropped rather than stored and skipped
        // later. Dropped AFTER the length check, which is a guard on the table rather than
        // on what this stage happens to consume.
        if nm.starts_with("ms1_") {
            return Ok(());
        }
        // The store dedups the RT axis against the candidate's earlier rows and copies the
        // values it keeps, so the traces are borrowed straight from the decoded batch.
        store.push_with_mz(c, nm, pred, mz, rt, it)
    }

    /// One kept row of a v2 table ([`crate::chromatograms`]), through the span's decoder:
    /// rebuilt into its v1 axis and trace and then stored exactly as [`ChromRead::push_row`]
    /// stores a v1 row. The decoder checks the row against its own `trace_len` (the check
    /// the v1 length guard makes). An MS1 row is checked and its axis followed, since a
    /// later row may need it, but its trace is not rebuilt: it is dropped either way.
    #[allow(clippy::too_many_arguments)]
    fn push_v2_row(
        &self,
        store: &mut ChromStore,
        dec: &mut Decoder,
        c: u32,
        nm: &str,
        stored: (&[f32], &[f32]),
        trace_offset: u32,
        trace_len: u32,
        pred: f32,
        mz: Option<f32>,
    ) -> Result<()> {
        let (rt, it) = stored;
        if nm.starts_with("ms1_") {
            return dec
                .skip(c, rt, it, trace_offset, trace_len)
                .with_context(|| format!("reading {}", self.path));
        }
        let (rt, it) = dec
            .row(c, rt, it, trace_offset, trace_len)
            .with_context(|| format!("reading {}", self.path))?;
        self.push_row(store, c, nm, rt, it, pred, mz)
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
    /// `tf` is the whole file or a span of whole row groups, so a v2 table decodes from the
    /// span's first row with a decoder of its own. Only kept rows reach the decoder, which
    /// is enough: a candidate is kept or dropped as a whole, and a kept candidate's rows in
    /// the span include the row that carries its axis there.
    ///
    /// The trace columns of the rows not kept are never decoded: `candidate_id` is read
    /// first and the rest through a row selection of the kept runs, which hands this loop
    /// the same kept rows in the same order.
    fn one_pass(&self, tf: &TableFile) -> Result<ChromStore> {
        let (layout, cols) = self.projection(tf)?;
        match self.kept_runs(tf)? {
            None => self.read_rows(tf, layout, &cols, None),
            Some(runs) => self.read_rows(tf, layout, &cols, Some(&runs)),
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
        let reader = match runs {
            None => tf.batches(Some(cols), 4096)?,
            Some(runs) => tf.batches_selected(Some(cols), 4096, runs)?,
        };
        let i_cid = reader
            .schema()
            .index_of("candidate_id")
            .map_err(|_| anyhow!("chromatogram table has no column 'candidate_id'"))?;
        if runs.is_some() {
            // A selection that keeps no row yields no batch, so the column types are checked
            // on an empty one, as the unselected read checked them on its first batch.
            let empty = RecordBatch::new_empty(reader.schema());
            ChromCols::of(&empty, self.has_pred, self.has_mz, layout)?;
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
            let v = ChromCols::of(&b, self.has_pred, self.has_mz, layout)?;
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
                match &trace {
                    None => self.push_row(&mut store, c, nm, rt, it, pred, mz)?,
                    Some(t) => self.push_v2_row(
                        &mut store,
                        &mut dec,
                        c,
                        nm,
                        (rt, it),
                        t.offset(k),
                        t.len(k),
                        pred,
                        mz,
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

/// `quant.q1_fragments`: the store with every trace collapsed to one value per Q1 cycle
/// ([`q1quant::collapse_trace`], weighted by the transmission), the candidates in the
/// same order and their rows in the same order, so the index of the new store lists them as
/// `index` did; and per row whether it is left out of the quantity. A candidate keeps its
/// traces as extracted when it has no psms_extracted row, when its decision does not list
/// its chromatogram rows (count or names), or when an axis point is not a scan of the sweep
/// that covers its precursor.
fn q1_apply(
    p: &QuantParams,
    store: ChromStore,
    index: CandIndex,
    acc_cid: &[u32],
    acc_rank: &[i32],
) -> Result<(ChromStore, CandIndex, Q1Applied)> {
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
    let mut rank_of: HashMap<u32, i32> = HashMap::new();
    for (k, &c) in acc_cid.iter().enumerate() {
        rank_of
            .entry(c)
            .or_insert(acc_rank.get(k).copied().unwrap_or(0));
    }
    let wanted: HashMap<u32, i32> = index
        .cids
        .iter()
        .map(|&c| (c, rank_of.get(&c).copied().unwrap_or(0)))
        .collect();
    let rows = q1quant::load_rows(psms_extracted, &wanted)?;
    if !mumdia_io::table::column_names(&p.chromatograms[0].path)?
        .iter()
        .any(|c| c == "frag_mz")
    {
        anyhow::bail!(
            "quant.q1_fragments weighs each fragment's steps by its isotope-conditional \
             transmission, which needs the fragment m/z, and {} has no frag_mz column",
            p.chromatograms[0].path
        );
    }
    let fmz = q1quant::load_fragment_mz(&p.chromatograms[0].path, &wanted)?;
    let sweep = q1quant::SweepScans::load(inp.spectra_ms2)?;
    let min_belong = p.cfg.q1_min_belonging;
    type Traces = Vec<(Vec<f32>, Vec<f32>)>;
    type Collapsed = Result<(Traces, Vec<bool>, Q1Status), Q1Kept>;
    let per: Vec<Collapsed> = (0..index.len())
        .into_par_iter()
        .map(|ci| {
            let c = index.cids[ci];
            let rws = index.rows_of(ci);
            let (Some(row), Some(fr)) = (rows.get(&c), fmz.get(&c)) else {
                return Err(Q1Kept::NoDecision);
            };
            if fr.len() != rws.len()
                || row.class.len() != rws.len()
                || fr.iter().zip(rws).any(|(f, &i)| f.0 != store.name(i))
            {
                return Err(Q1Kept::Mismatched);
            }
            let cand = q1quant::cand_model(&model, row, fr);
            let mut located: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
            for &i in rws {
                let a = store.axis_id[i];
                if a == NO_AXIS || located.contains_key(&a) {
                    continue;
                }
                match sweep.locate_axis(store.axis(a), row.precursor_mz) {
                    Some(v) => {
                        located.insert(a, v);
                    }
                    None => return Err(Q1Kept::OffSweep),
                }
            }
            let traces: Traces = rws
                .iter()
                .enumerate()
                .map(|(k, &i)| {
                    let a = store.axis_id[i];
                    if a == NO_AXIS {
                        return (Vec::new(), Vec::new());
                    }
                    let w = |t: f64| q1quant::step_weight(&model, &cand, k, t);
                    q1quant::collapse_trace(&located[&a], store.rt(i), store.inten(i), &w)
                })
                .collect();
            let restrict = row.n_belong() >= min_belong;
            let mask: Vec<bool> = row
                .class
                .iter()
                .map(|&cl| restrict && cl as u8 != super::q1frag::BELONGS)
                .collect();
            let status = if restrict {
                Q1Status::Belonging
            } else {
                Q1Status::Fallback
            };
            Ok((traces, mask, status))
        })
        .collect();
    let mut out = ChromStore::new();
    let mut masked: Vec<bool> = Vec::with_capacity(store.nrows());
    let mut status: Vec<Q1Status> = Vec::with_capacity(index.len());
    let (mut no_decision, mut mismatched, mut unlocated) = (0u64, 0u64, 0u64);
    for (ci, r) in per.iter().enumerate() {
        let c = index.cids[ci];
        let rws = index.rows_of(ci);
        match r {
            Ok((traces, mask, st)) => {
                for (k, &i) in rws.iter().enumerate() {
                    out.push(c, store.name(i), store.pred[i], &traces[k].0, &traces[k].1)?;
                    masked.push(mask[k]);
                }
                status.push(*st);
            }
            Err(why) => {
                for &i in rws {
                    out.push(c, store.name(i), store.pred[i], store.rt(i), store.inten(i))?;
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
    drop(per);
    let new_index = CandIndex::build(&out);
    if new_index.cids != index.cids {
        anyhow::bail!("quant.q1_fragments: the collapsed store lists other candidates");
    }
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
    info!(
        candidates = index.len(),
        belonging = status.iter().filter(|&&s| s == Q1Status::Belonging).count(),
        fallback = status.iter().filter(|&&s| s == Q1Status::Fallback).count(),
        kept_as_extracted = kept,
        masked_fragments = masked_rows,
        sweep_scans = sweep.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "quant: traces collapsed to Q1 cycles (quant.q1_fragments)"
    );
    let scans = sweep.len();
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
) -> Result<CycleWindow> {
    let k = p.cfg.q1_cycles();
    let spectra = p.q1.map(|q| q.spectra_ms2).ok_or_else(|| {
        anyhow!(
            "quant.q1_cycle_halfwidth reads the run's Q1 sweep from its spectra_ms2 \
             (mumdia quant --spectra-ms2 ...)"
        )
    })?;
    let t0 = Instant::now();
    let Some(sweep) = q1quant::SweepScans::try_load(spectra)? else {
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
            match axis.and_then(|a| q1quant::samples_per_cycle(&sweep, store.axis(a))) {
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
                lib.insert((c, n), v);
            }
        }
    }
    let mut matched = 0usize;
    for row in 0..store.nrows() {
        let Some(&v) = lib.get(&(store.cid[row], store.name_id[row])) else {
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

    // Identified target PSMs below the peptide q threshold.
    //
    // Only the columns that decide which rows pass the filter are read for every row: the
    // candidate id, `label` (as the one bit its readers test), the q column and the MBR
    // flag. The identity columns that reach an output (`peptidoform`, `charge`,
    // `protein_group`, `base_peptide_id`) are read at the accepted rows alone, below, once
    // those rows are known. They used to be read whole and held for the whole stage, which
    // on a per-run split of the immunopeptidomics experiment (tens of millions of scored
    // rows, a few percent accepted) was most of quant's resident set before a
    // chromatogram was read. Same values at the rows that are used, same null and type
    // policy (`TableFile::str_flat_rows` and friends refuse a NULL anywhere in the column,
    // as the whole-column getters do).
    let ps = TableFile::open(p.psms_scored)?;
    let cid = ps.u32("candidate_id")?;
    let is_decoy = ps.str_eq("label", "decoy")?;
    // Q-value column to filter on. Peptide/precursor q is per-run only when the
    // rescore itself is single-run; grouped q-values are experiment-wide otherwise.
    // For per-run slices of a pooled rescore, run_psm_q is the run-local FDR gate.
    let pep_q = match p.cfg.q_filter {
        QuantQColumn::PeptideQ => ps.f64("peptide_q_value")?,
        QuantQColumn::PrecursorQ => ps.f64("precursor_q")?,
        QuantQColumn::PsmQ => ps.f64("q_value")?,
        QuantQColumn::RunPsmQ => ps.f64("run_psm_q")?,
    };
    // Match-between-runs acceptance, if this scored table has been through `mumdia mbr`.
    //
    // The MBR worker lowers the three PSM-level q columns on an accepted transfer, but
    // `q_filter` defaults to `peptide_q` and the report writers filter on
    // `peptide_q_value` / `pg_q_value`, none of which MBR touches. So `mumdia mbr`
    // followed by a manual quant with a default config reported MBR as having done
    // nothing at all. The orchestrator only avoided this by force-setting
    // `q_filter = psm_q`.
    //
    // Lowering the grouped columns instead would be the wrong fix: they are written to a
    // group's single winning row on purpose, so writing one on a transferred loser would
    // make the peptide and precursor counts double-count that group. A transferred row
    // has already passed `mbr.q_transfer` inside the worker, so the honest statement is
    // that acceptance is a second, independent route through the filter.
    // Absent means the table never went through `mumdia mbr`; present means readable. A
    // present column of another type (a nullable boolean or int8, which pandas writes) used
    // to read as "no transfers" at exit 0, so every transfer silently left the quantities
    // while the scored table still showed them: the rule `report` follows (docs/31 F2).
    let is_transferred: Vec<bool> = if ps.has_column("is_transferred") {
        ps.bool("is_transferred").with_context(|| {
            format!(
                "quant: `is_transferred` of {} is present but not a boolean column; it is \
                 written by `mumdia mbr` and decides which rows are quantified",
                p.psms_scored
            )
        })?
    } else {
        vec![false; ps.nrows]
    };
    let n_transferred = is_transferred.iter().filter(|&&b| b).count();
    if n_transferred > 0 {
        info!(
            transferred_psms = n_transferred,
            "quant: including match-between-runs transfers, which the selected q column \
             does not itself reflect"
        );
    }
    // Every map in this stage is keyed on `candidate_id` alone, and `candidate_id` is a
    // library row index, so it repeats across runs. Handed a POOLED scored table
    // (`rescore --competed a b c ...`, which stamps `source` with the input table each
    // PSM came from) together with one run's chromatograms, quant would emit n_runs rows
    // per precursor, every one of them carrying that single run's quantity and apex: no
    // error, no warning, and every cross-run fold change exactly 1.00.
    //
    // `run-experiment` splits by `source` before calling quant, and the docs say to do
    // the same by hand, but nothing enforced it -- and the pooled table is precisely what
    // the recorded multi-run recipe produces. Refuse instead, naming the fix.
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

    // The rows that pass the quant filter, ascending: the only rows whose identity columns
    // reach an output, each visited once by the peptide and fragment tables below.
    let accepted: Vec<usize> = (0..ps.nrows)
        .filter(|&i| {
            passes_quant_filter(is_decoy[i], pep_q[i], p.cfg.q_threshold, is_transferred[i])
        })
        .collect();
    // The identity columns at those rows only (see the note at the top of the scored
    // read). `peptidoform` and `protein_group` stay flat (see [`FlatStr`]).
    let pform = FlatStr::read_rows(&ps, "peptidoform", &accepted)?;
    let charge = ps.i32_rows("charge", &accepted)?;
    let pg = FlatStr::read_rows(&ps, "protein_group", &accepted)?;
    let base = ps.u32_rows("base_peptide_id", &accepted)?;
    let acc_cid: Vec<u32> = accepted.iter().map(|&i| cid[i]).collect();
    // `quant.q1_fragments` joins each accepted row's psms_extracted row on its candidate and
    // the peak it selected (`selected_peak_rank`, 0 in a table without the column).
    let acc_rank: Vec<i32> = if p.cfg.q1_fragments && ps.has_column("selected_peak_rank") {
        ps.i32_rows("selected_peak_rank", &accepted)?
    } else {
        Vec::new()
    };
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

    // Chromatograms, grouped by candidate, for the candidates quant actually uses.
    //
    // The chromatogram table is the largest artifact of a run (every extracted candidate,
    // two traces per fragment), but the outputs below consult only the rows that pass the
    // quant filter; every other candidate's window and areas were computed and discarded.
    // So collect that candidate set first and keep only its rows while streaming the table
    // batch by batch. Each candidate's window and areas depend only on its own rows (in
    // stored order), so the outputs are identical to reading everything, while the
    // resident set is proportional to the accepted rows (a few percent of the table). The
    // peak-window diagnostic export is the one consumer that wants every candidate, so it
    // keeps the full read.
    let keep_all = p.out_peak_bounds.is_some() && p.cfg.bound_peak;
    let wanted: CidSet = if keep_all {
        CidSet::empty()
    } else {
        // Accepted ids, with duplicates: the scored table carries one row per candidate, so
        // this is the accepted row count (53,863 on the six-run HYE table, 215 KB) and a
        // repeat would only set the same bit twice. `CidSet::from_ids` walks it three times
        // -- min, max, fill -- which is three passes over that, not over the table.
        let mut ids: Vec<u32> = Vec::new();
        for i in 0..ps.nrows {
            if passes_quant_filter(is_decoy[i], pep_q[i], p.cfg.q_threshold, is_transferred[i]) {
                ids.push(cid[i]);
            }
        }
        CidSet::from_ids(&ids)
    };
    // `psms_scored` carries the exact identification apex (schema psms_scored v4;
    // the column has been present since v3). Older artifacts, or rows whose apex is
    // null (read as NaN) or non-finite, carry no hint, and quant then re-detects the
    // apex from the chromatogram itself.
    //
    // That fallback is not equivalent: re-detection reproduces the identification's
    // apex only about half the time (CLAUDE.md, "the selected apex was historically
    // correct/strongest only about 48-52% of the time"), so a quantity integrated
    // around a re-detected apex can belong to a different peak than the one that was
    // identified. It must therefore be visible rather than silent: warn, and record
    // the coverage in the artifact report so a downstream reader can tell which apex
    // source a quantity actually used.
    //
    // The identification apex per candidate is the first finite `apex_rt` in row order.
    // It is kept only for the candidates it can be looked up for (the loaded ones; every
    // candidate under `keep_all`). It used to be a map entry for every
    // scored row, which on a large per-run table was the stage's largest structure. The
    // report's `candidates_with_scored_apex` still counts the WHOLE table's candidates with
    // a finite apex, as it always did, through one bit per candidate id.
    let mut apex_by_cid: HashMap<u32, f64> = HashMap::new();
    let mut scored_apex = CidSet::over(&cid);
    let mut candidates_with_scored_apex = 0usize;
    let apex_column_present = ps
        .visit_f64("apex_rt", |first, vals| {
            for (k, &a) in vals.iter().enumerate() {
                let c = cid[first + k];
                if a.is_finite() && scored_apex.insert(c) {
                    candidates_with_scored_apex += 1;
                    if keep_all || wanted.contains(c) {
                        apex_by_cid.insert(c, a);
                    }
                }
            }
            Ok(())
        })
        .is_ok();
    drop(scored_apex);
    if !apex_column_present {
        // A column that is absent or not f64 carries no hint, exactly as before; nothing a
        // failed read left behind may count.
        apex_by_cid.clear();
        candidates_with_scored_apex = 0;
        warn!(
            psms_scored = p.psms_scored,
            "quant: scored table has no apex_rt column (pre-v3 artifact); every \
             quantity will be integrated around a RE-DETECTED apex, which reproduces \
             the identification apex only about half the time"
        );
    }
    // Nothing below reads a column of the scored table per row any more: the outputs walk
    // the accepted rows, whose values were gathered above.
    drop((cid, is_decoy, pep_q, is_transferred));
    // `predicted_intensity` is OPTIONAL. Chromatogram artifacts written before that column
    // existed do not carry it, and the default `observed_area` ranking never reads it, so
    // probe the footer (which decodes no data) and project only what is present. Demanding
    // the column unconditionally made every older artifact unquantifiable.
    //
    // A grouped run's band tables are read as the one table they pool into, so they must
    // agree on it, as the pool's splice demands of them.
    let mut has_pred: Option<bool> = None;
    for t in p.chromatograms {
        let here = column_names(&t.path)?
            .iter()
            .any(|c| c == "predicted_intensity");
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
    // table order within a candidate: the order the `BTreeMap<u32, Vec<usize>>` this
    // replaces iterated in, so every per-candidate reduction below runs over the same rows
    // in the same order.
    let index = CandIndex::build(&store);
    // A candidate is in ONE band's table once the overlap losers are dropped, because the
    // pool gives every overlap candidate to one band. A candidate with rows in two tables
    // means the tables were given without the losers of their overlap (or with another
    // run's), and quantifying it would sum both bands' traces into one quantity. Refuse,
    // naming the fix. A candidate's rows are in store order, which is table order, so its
    // first and last row name the tables it spans.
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
    // cycle, and the fragments that do not belong masked where enough do. The store and its
    // index are replaced; every phase below reads them as it reads any store.
    let (store, index, q1a) = if p.cfg.q1_fragments {
        let (s, i, a) = q1_apply(&p, store, index, &acc_cid, &acc_rank)?;
        (s, i, Some(a))
    } else {
        (store, index, None)
    };
    // `quant.q1_cycle_halfwidth`: each candidate's fixed-window half-width in samples, from its
    // samples per Q1 cycle. `None` with the key off.
    let cycle_win: Option<CycleWindow> = if p.cfg.q1_cycles() > 0 {
        Some(q1_cycle_window(&p, &store, &index, q1a.as_ref())?)
    } else {
        None
    };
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

    // Phase 1: per-candidate summed-XIC window (lo_rt, hi_rt, apex_rt), anchored at
    // the identification apex when available and otherwise using the legacy robust
    // co-elution detector. Indexed by candidate position in `index` for phase 2, which is
    // the same ascending-candidate_id order the `BTreeMap<u32, _>` this replaces iterated
    // in, without its node per candidate.
    //
    // Each candidate's window depends only on its own chromatogram rows, so this is
    // embarrassingly parallel; a range is an indexed parallel iterator, so the collected
    // Vec is in candidate order and every float inside `peak_window` is still reduced per
    // candidate in the same order as before.
    let win: Vec<(f64, f64, f64)> = if p.cfg.bound_peak {
        (0..index.len())
            .into_par_iter()
            .map(|ci| {
                peak_window(
                    index.rows_of(ci),
                    &store,
                    p.cfg.peak_fraction,
                    p.cfg.peak_grace,
                    apex_by_cid.get(&index.cids[ci]).copied(),
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    // Phase 2: integrate each fragment over the chosen window and retain the
    // actually applied apex/bounds for the peptide-quant contract.
    //
    // Integrate each candidate's fragment traces. Parallel across candidates for the same
    // reason the peak-window phase above is: a candidate reads only its own chromatogram
    // rows and every float reduction happens inside one candidate's `trapezoid*` call.
    // The areas go into ONE flat buffer laid out exactly like `index.rows`, so candidate
    // `ci`'s areas are `area_by_slot[index.slots(ci)]` and nothing is allocated per
    // candidate. Rayon writes into disjoint sub-slices of it, carved once below, which is
    // also why the positional pairing the serial fold used to assert is gone: each
    // candidate writes the slice that is its own by construction.
    let want_fixed = p.cfg.fixed_scan_halfwidth > 0 || p.cfg.fixed_window_s > 0.0;
    let baseline = if p.cfg.baseline_subtract.is_on() {
        Some((p.cfg.baseline_flank_scans, p.cfg.baseline_quantile))
    } else {
        None
    };
    let mut area_by_slot: Vec<f64> = vec![0.0; index.rows.len()];
    // The cross-run export's per-slot values, laid out like `area_by_slot` and empty
    // without the export, so a quant that does not export allocates and computes none of
    // them: the window correlation (`apex_corr`), the flank mean beyond the window
    // (`flank_mean`) and beyond every halfwidth the scale can choose (`flank_mean_h*`).
    // NaN outside a fixed window.
    let x_len = if export { index.rows.len() } else { 0 };
    let mut corr_by_slot: Vec<f64> = vec![f64::NAN; x_len];
    let mut flank_by_slot: Vec<f64> = vec![f64::NAN; x_len];
    let mut flank_h_by_slot: Vec<[f64; CROSS_RUN_HALFWIDTHS]> =
        vec![[f64::NAN; CROSS_RUN_HALFWIDTHS]; x_len];
    // `quant.window_centre = profile` and the pattern rules, which validation confines to
    // the scan form of the fixed window. The pattern export (the cross-run export under a
    // pattern rule) adds each slot's pattern-window area and whether it has a trace.
    let profile_centre = p.cfg.window_centre == WindowCentre::Profile && want_fixed;
    let pattern_rule = p.cfg.fragment_selection.uses_pattern_fit() && want_fixed;
    let pattern_export = export && pattern_rule;
    let want_conf = p.cfg.quant_confidence && pattern_rule && pattern_fit.is_some() && !export;
    let p_len = if pattern_export { index.rows.len() } else { 0 };
    let mut parea_by_slot: Vec<f64> = vec![0.0; p_len];
    let mut pobs_by_slot: Vec<bool> = vec![false; p_len];
    // The fragment account's background per slot (`out_quant_fragments`): the level
    // subtracted before integrating, NaN where none was. Empty without the account.
    let detail = p.out_quant_fragments.is_some();
    let d_len = if detail { index.rows.len() } else { 0 };
    let mut bg_by_slot: Vec<f64> = vec![f64::NAN; d_len];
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
            let nx = if export { n } else { 0 };
            let np = if pattern_export { n } else { 0 };
            let nd = if detail { n } else { 0 };
            let (head, tail) = rest.split_at_mut(n);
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
    // Under a pattern rule the experiment background is subtracted from every sample the rule
    // reads: the profile that centres the window, the fitted samples and, through the export,
    // the areas its dispersion is estimated on. A fragment without an experiment level is read
    // as it is. Without a pattern rule only the integrated window is corrected, as before.
    let pattern_bg = pattern_rule && pooled_bg.is_some();
    // `baseline_subtract = "auto"`: the share of exactly-zero flank samples, recorded by the
    // cross-run export (the fit decides on it) and by the pass that applies the decision.
    let auto_decision = p.cross_run.and_then(|x| x.baseline_auto.as_ref());
    let zero_stat = export || auto_decision.is_some();
    // Per candidate: (lo_rt, hi_rt, integration_apex, peak HWHM for the export, fragments
    // whose experiment background was missing and fell back to the per-run quantile).
    let applied: Vec<Applied> = slices
        .par_iter_mut()
        .enumerate()
        .map(|(ci, (out, cout, fout, hout, pout, oout, bout))| {
            let c = index.cids[ci];
            let rows = index.rows_of(ci);
            // `quant.q1_fragments`: the candidate's slots left out of this run's quantity,
            // `None` when none is.
            let cmask: Option<Vec<bool>> = q1a.as_ref().and_then(|a| a.mask_of(&index, ci));
            let (lo_rt, hi_rt, integration_apex) = if !p.cfg.bound_peak {
                // A fixed window needs only an apex to centre on, not the descent walk,
                // so take the identification apex directly. Previously this branch
                // returned NaN unconditionally, which made `fixed` below false and
                // silently integrated the WHOLE trace: `{"bound_peak": false,
                // "fixed_window_s": 5.0}` -- the natural way to ask for a pure fixed
                // window with no walk -- returned whole-chromatogram areas with no
                // warning. `Config::validate` warns about two neighbouring combinations
                // and not about this one.
                //
                // Still NaN when no fixed window is configured, because then the
                // integration really is unbounded and the reported
                // `integration_apex_rt` should say so rather than name a centre that
                // nothing was centred on.
                let apex = if want_fixed {
                    apex_by_cid.get(&c).copied().unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
                (f64::NEG_INFINITY, f64::INFINITY, apex)
            } else {
                win[ci]
            };
            // A fixed window replaces the walked bounds entirely; it needs a finite apex
            // to centre on, so an unknown apex falls back to the configured window.
            let fixed = want_fixed && integration_apex.is_finite();
            // Applied-window contract: under a fixed window the walked bounds are NOT the
            // integration range, so report the RT extent actually covered (union over this
            // candidate's traces, whose sample grids may differ). Otherwise
            // `integration_lo_rt`/`integration_hi_rt` and the peak-bounds diagnostic would
            // describe a window that produced no part of `quantity`. The window indices are
            // computed ONCE per row and serve both the area and this union; the union used
            // to recompute the identical indices in a second pass over the same rows.
            let mut flo = f64::INFINITY;
            let mut fhi = f64::NEG_INFINITY;
            // The candidate's own halfwidth under `fixed_scan_halfwidth_scale`, which
            // validation confines to the scan form of the window.
            // Under `quant.q1_cycle_halfwidth`, the candidate's half-width from its samples per
            // Q1 cycle (validation refuses it with the scale).
            let half = halfwidths
                .and_then(|m| m.get(&c))
                .copied()
                .or_else(|| cycle_win.as_ref().and_then(|w| w.half[ci]))
                .unwrap_or(p.cfg.fixed_scan_halfwidth);
            // Export only: each fragment's window samples, for the correlations, and the
            // candidate's summed trace around the apex, for its peak HWHM.
            let mut windows: Vec<Option<Vec<f32>>> = Vec::new();
            let mut summed = [0.0f64; 2 * CROSS_RUN_HALFWIDTH_MAX + 1];
            let mut conf_flank: Vec<f64> = if want_conf {
                vec![f64::NAN; rows.len()]
            } else {
                Vec::new()
            };
            let mut bg_fallback = 0u32;
            let mut zero_counts: Vec<(u16, u16)> = Vec::new();
            // The window samples of the fragment in hand, one buffer for the candidate.
            let mut w: Vec<f32> = Vec::new();
            // The experiment level of row `i` under `pattern_bg`, 0 without one.
            let level = |i: usize| -> f32 {
                pooled_bg
                    .and_then(|m| m.get(&c))
                    .and_then(|f| f.get(store.name(i)))
                    .map_or(0.0, |&b| b as f32)
            };
            // The profile-centred window and the pattern rules work on the candidate's axis,
            // the axis of its first row with a trace; a row on another axis is centred on its
            // own nearest sample, moved by the same shift, and the pattern rules read it as a
            // fragment without a trace.
            let cand_axis: Option<u32> = if fixed && (profile_centre || pattern_rule) {
                rows.iter()
                    .map(|&i| store.axis_id[i])
                    .find(|&a| a != NO_AXIS)
            } else {
                None
            };
            let cand_k =
                cand_axis.map(|a| nearest_index(store.axis(a), integration_apex, store.rt_sorted));
            let shift: isize = match (cand_axis, cand_k) {
                (Some(a), Some(k)) if profile_centre => {
                    // A masked slot (`quant.q1_fragments`) does not place the window.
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
                        let it = store.inten(i);
                        let b = if pattern_bg { level(i) } else { 0.0 };
                        let pw = if scaled {
                            (preds[sl].max(0.0) as f64).sqrt()
                        } else {
                            1.0
                        };
                        for (j, acc) in prof.iter_mut().enumerate() {
                            if let Some(idx) = (k + j).checked_sub(quant_pattern::PROFILE_SPAN) {
                                if let Some(&v) = it.get(idx) {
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
            for (slot, &i) in rows.iter().enumerate() {
                let rt = store.rt(i);
                let it = store.inten(i);
                out[slot] = if fixed {
                    // The sample nearest the apex, searched once per row: a row on the
                    // candidate's axis takes `cand_k`, and the export below reuses it.
                    let mut near: Option<usize> = match (cand_axis, cand_k) {
                        (Some(a), Some(k)) if store.axis_id[i] == a => Some(k),
                        _ => None,
                    };
                    let window = if profile_centre {
                        let k = *near.get_or_insert_with(|| {
                            nearest_index(rt, integration_apex, store.rt_sorted)
                        });
                        scan_window_at(rt.len(), centre_on(k, rt.len()), half)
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
                                let zc = flank_zero_counts(it, lo, hi, p.cfg.baseline_flank_scans);
                                if zc.1 > 0 {
                                    zero_counts.push(zc);
                                }
                            }
                            if export {
                                let flank = p.cfg.baseline_flank_scans;
                                fout[slot] = flank_mean(it, lo, hi, flank);
                                // One nearest-sample search for every half-width:
                                // `fixed_window_indices` with no seconds bound is the scan
                                // window around it.
                                let k = *near.get_or_insert_with(|| {
                                    nearest_index(rt, integration_apex, store.rt_sorted)
                                });
                                let hs = CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX;
                                for (j, h) in hs.enumerate() {
                                    hout[slot][j] = scan_window_at(rt.len(), k, h)
                                        .map_or(f64::NAN, |(l, u)| flank_mean(it, l, u, flank));
                                }
                                // This run's summed trace around the apex, each fragment
                                // less its flank mean, clipped at zero.
                                let b = if fout[slot].is_finite() {
                                    fout[slot]
                                } else {
                                    0.0
                                };
                                for (d, acc) in summed.iter_mut().enumerate() {
                                    if let Some(idx) = (k + d).checked_sub(CROSS_RUN_HALFWIDTH_MAX)
                                    {
                                        if let Some(&x) = it.get(idx) {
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
                                    if let Some(idx) = (k + d).checked_sub(CROSS_RUN_HALFWIDTH_MAX)
                                    {
                                        if let Some(&x) = it.get(idx) {
                                            *acc += (x as f64 - b).max(0.0);
                                        }
                                    }
                                }
                            }
                            let pooled = pooled_bg
                                .and_then(|m| m.get(&c))
                                .and_then(|f| f.get(store.name(i)));
                            match pooled {
                                Some(&b) => {
                                    w.clear();
                                    w.extend(it[lo..hi].iter().map(|&x| (x - b as f32).max(0.0)));
                                }
                                None => {
                                    if pooled_bg.is_some() {
                                        bg_fallback += 1;
                                    }
                                    baseline_window(&mut w, it, lo, hi, baseline);
                                }
                            }
                            if export {
                                windows.push(Some(w.clone()));
                            }
                            if detail {
                                bout[slot] = match pooled {
                                    Some(&b) => b,
                                    None => baseline.map_or(f64::NAN, |(flank, quantile)| {
                                        flank_baseline(it, lo, hi, flank, quantile) as f64
                                    }),
                                };
                            }
                            integrate_window(&rt[lo..hi], &mut w, p.cfg.interference_envelope)
                        }
                        None => {
                            if export {
                                windows.push(None);
                            }
                            0.0
                        }
                    }
                } else if p.cfg.bound_peak {
                    trapezoid_window(
                        rt,
                        it,
                        lo_rt,
                        hi_rt,
                        p.cfg.interference_envelope,
                        store.rt_sorted,
                    )
                } else {
                    trapezoid(rt, it)
                };
            }
            let hwhm = if fixed && (export || want_conf) {
                if export {
                    cout.copy_from_slice(&window_correlations(&windows));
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
            // The pattern rules: the window samples of every slot around the candidate's
            // centre, for the export's areas and spacings and for the fitted quantity.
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
                        let it = store.inten(i);
                        let b = if pattern_bg { level(i) } else { 0.0 };
                        for t in 0..nt {
                            if let Some(&v) = (c + t).checked_sub(half).and_then(|j| it.get(j)) {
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
                        // A masked slot is exported as unobserved and without an area here,
                        // so it neither makes the fragment eligible nor enters the dispersion.
                        let masked = cmask.as_ref().is_some_and(|m| m[slot]);
                        pout[slot] = if masked {
                            f64::NAN
                        } else {
                            quant_pattern::weighted_area(&x[slot * nt..(slot + 1) * nt], &tw)
                        };
                        oout[slot] = !store.rt(i).is_empty() && !masked;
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
                if let Some(fit) = pattern_fit {
                    let seen = fit.observed.get(&c);
                    let eligible: Vec<bool> = rows
                        .iter()
                        .map(|&i| seen.is_some_and(|s| s.contains(store.name(i))))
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
        })
        .collect();
    drop(slices);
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
    let applied_win: Vec<(f64, f64, f64)> =
        applied.iter().map(|a| (a.lo_rt, a.hi_rt, a.apex)).collect();
    let parea_by_slot = parea_by_slot;
    let pobs_by_slot = pobs_by_slot;
    let area_by_slot = area_by_slot;
    let corr_by_slot = corr_by_slot;
    let flank_by_slot = flank_by_slot;
    let flank_h_by_slot = flank_h_by_slot;
    let bg_by_slot = bg_by_slot;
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
        for (ci, &(lo_rt, hi_rt, _)) in applied_win.iter().enumerate() {
            if lo_rt.is_finite() && hi_rt.is_finite() {
                pb_cid.push(index.cids[ci]);
                pb_lo.push(lo_rt);
                pb_hi.push(hi_rt);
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
    let (
        mut q_cid,
        mut q_base,
        mut q_pform,
        mut q_z,
        mut q_pg,
        mut q_val,
        mut q_status,
        mut q_nfrag,
        mut q_apex,
        mut q_lo,
        mut q_hi,
    ) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut per_group: ProteinBaseQuant = BTreeMap::new();
    let mut n_quantified_peptides = 0u64;
    // The top-N selection depends on the candidate alone, so it is computed once per
    // candidate rather than once per scored row: it collects and SORTS the candidate's
    // areas, and every extra row mapping to the same candidate repeated that.
    let mut selected: HashMap<usize, usize> = HashMap::new();
    let mut selections: Vec<(Option<f64>, usize, &'static str)> = Vec::new();
    // `fragment_selection = cross_run` with fitted weights: `sum(weight x area)`, falling
    // back to the `predicted` top-N rule for a candidate without a positive weighted area.
    let weights = p.cross_run.and_then(|x| x.weights.as_ref());
    let mut n_weighted = 0u64;
    let mut n_pattern = 0u64;
    // Under `out_quant_fragments`: per selection, the candidate position, the rule that made
    // the quantity and the number of fragments it used. Empty otherwise.
    let mut detail_rules: Vec<(usize, DetailRule, usize)> = Vec::new();
    // `quant.q1_fragments`: how each row was quantified (`q1_quant`, peptide_quant v4).
    let mut q_q1: Vec<String> = Vec::new();
    // `quant.quant_confidence`: per-cell confidence in `(0, 1]` (`peptide_quant` v5).
    let fp_gate = p.first_pass_ids.or(p.confidence_first_pass_ids);
    let mut q_conf: Vec<Option<f64>> = if want_conf {
        Vec::with_capacity(acc_cid.len())
    } else {
        Vec::new()
    };
    // One pass over the accepted rows, in table order, which is the order the filter over
    // every row visited them in.
    for (k, &c) in acc_cid.iter().enumerate() {
        let ci = index.find(c);
        if let Some(a) = &q1a {
            q_q1.push(
                ci.map_or(Q1Status::NoTraces, |ci| a.status[ci])
                    .as_str()
                    .to_string(),
            );
        }
        let (quantity, used, status) = match ci {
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
                    let weighted = weights.and_then(|fw| fw.get(&c)).and_then(|w| {
                        weighted_quantity(
                            &area_by_slot[r.clone()],
                            r.clone().map(|s| store.name(index.rows[s])),
                            w,
                        )
                    });
                    let rule = if weighted.is_some() {
                        n_weighted += 1;
                        DetailRule::Weighted
                    } else {
                        DetailRule::Ranked
                    };
                    // A masked slot (`quant.q1_fragments`) is not ranked.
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
        if quantity.is_some() {
            n_quantified_peptides += 1;
        }
        let (integration_lo, integration_hi, integration_apex) = match ci.map(|ci| applied_win[ci])
        {
            Some((lo, hi, apex)) => (finite_option(lo), finite_option(hi), finite_option(apex)),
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
        if want_conf {
            let conf = match (quantity, ci.and_then(|ci| applied[ci].conf_log_sum)) {
                (Some(_), Some(ls)) => Some(quant_pattern::finalize_quant_confidence(
                    ls,
                    acc_run_q[k],
                    fp_gate.map(|ids| ids.contains(&c)),
                )),
                _ => None,
            };
            q_conf.push(conf);
        }
        add_protein_base_quantity(&mut per_group, pg.get(k), base[k], quantity);
    }

    // `first_pass_id`, only when the caller gave the first-pass evidence: whether this
    // row's precursor had a first-pass identification in this run. The column is appended
    // last, so every column of v2 keeps its position.
    let q_first: Option<Vec<bool>> = p
        .first_pass_ids
        .map(|ids| q_cid.iter().map(|c| ids.contains(c)).collect());
    let n_first_pass_rows = q_first
        .as_ref()
        .map(|v| v.iter().filter(|&&x| x).count() as u64);
    let n_pep = q_cid.len() as u64;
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
    let n_q1_rows: BTreeMap<String, u64> = q_q1.iter().fold(BTreeMap::new(), |mut m, s| {
        *m.entry(s.clone()).or_default() += 1;
        m
    });
    if q1a.is_some() {
        pep_cols.push(Col::Str("q1_quant".into(), q_q1));
    }
    let quant_confidence_median: Option<f64> = if want_conf {
        let mut vals: Vec<f64> = q_conf
            .iter()
            .filter_map(|&v| v.filter(|x| x.is_finite()))
            .collect();
        (!vals.is_empty()).then(|| quant_pattern::median(&mut vals))
    } else {
        None
    };
    if want_conf {
        pep_cols.push(Col::OptF64(QUANT_CONFIDENCE.into(), q_conf));
    }
    if let Some(path) = p.out_peptide {
        write_table(path, pep_cols)?;
    }

    // Protein-group rollup over unique, quantifiable base peptides only.
    let (mut g_name, mut g_val, mut g_status, mut g_npep) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut n_quantified_protein_groups = 0u64;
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
    let n_pg = g_name.len() as u64;
    if let Some(path) = p.out_protein {
        write_table(
            path,
            vec![
                Col::Str("protein_group".into(), g_name),
                Col::OptF64("quantity".into(), g_val),
                Col::Str("quant_status".into(), g_status),
                Col::I32("n_peptides".into(), g_npep),
            ],
        )?;
    }

    // Optional per-fragment area export for ion-level directLFQ across runs.
    let mut fragment_output: Option<(&str, u64)> = None;
    if let Some(fpath) = p.out_fragment {
        let (mut f_cid, mut f_pf, mut f_z, mut f_pg, mut f_name, mut f_area) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        // The cross-run export's columns, filled only under the export.
        let (mut f_corr, mut f_flank, mut f_hwhm) = (Vec::new(), Vec::new(), Vec::new());
        // The pattern export's columns, filled only under it.
        let (mut f_parea, mut f_pobs, mut f_prt) = (Vec::new(), Vec::new(), Vec::new());
        let export_calib = pattern_export && p.cfg.pattern_frag_cal && !store.mz.is_empty();
        let (mut f_ppred, mut f_pmz) = (Vec::new(), Vec::new());
        let export_coel = pattern_export && p.cfg.needs_coelution_export();
        let export_prof = pattern_export && p.cfg.needs_elution_profile();
        let (mut f_eprof, mut f_ega) = (Vec::new(), Vec::new());
        let (mut f_erw, mut f_ecorr) = (Vec::new(), Vec::new());
        let mut f_flank_h: Vec<Vec<f64>> = vec![Vec::new(); CROSS_RUN_HALFWIDTHS];
        for (k, &c) in acc_cid.iter().enumerate() {
            // The fragment name comes from the interned table by row rather than from a
            // per-candidate `Vec<(&str, f64)>` built alongside the areas; the rows are the
            // same rows in the same order.
            if let Some(ci) = index.find(c) {
                let first_slot = index.slots(ci).start;
                for (rel_slot, slot) in index.slots(ci).enumerate() {
                    // The export keeps the zero areas too, because the experiment
                    // background averages the flank over every run; directLFQ, the weight
                    // fit and the MBR fragment guard skip them.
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
                        // The window's retention times once per candidate block, on its
                        // first row, so the spacing fit counts each candidate once.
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
                }
            }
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
        let fragment_rows = write_table(fpath, cols)?;
        fragment_output = Some((fpath, fragment_rows));
    }

    // Optional account of the fragments behind every quantity (`quant_fragments` v2), in
    // candidate order and, within a candidate, in chromatogram order.
    let mut detail_output: Option<(&str, u64, u64, u64)> = None;
    if let Some(dpath) = p.out_quant_fragments {
        detail_rules.sort_by_key(|d| d.0);
        let n_rows: usize = detail_rules
            .iter()
            .map(|&(ci, _, _)| index.slots(ci).len())
            .sum();
        let mut d_cid: Vec<u32> = Vec::with_capacity(n_rows);
        let mut d_name: Vec<String> = Vec::with_capacity(n_rows);
        let mut d_apex = Vec::with_capacity(n_rows);
        let mut d_area: Vec<f64> = Vec::with_capacity(n_rows);
        let mut d_sel: Vec<bool> = Vec::with_capacity(n_rows);
        let mut d_weight: Vec<f64> = Vec::with_capacity(n_rows);
        let mut d_rank: Vec<i32> = Vec::with_capacity(n_rows);
        let mut d_bg: Vec<f64> = Vec::with_capacity(n_rows);
        let mut d_rule: Vec<String> = Vec::with_capacity(n_rows);
        for &(ci, rule, used) in &detail_rules {
            let c = index.cids[ci];
            let r = index.slots(ci);
            let names: Vec<&str> = r.clone().map(|s| store.name(index.rows[s])).collect();
            // The pattern rules fit only the fragments the experiment observed, exactly as
            // phase 2 handed them to the fit: a fragment the Q1 decision gave to another
            // precursor (`quant.q1_fragments`) stays eligible and in the set, and is left
            // out of the fit after the set is chosen. Left out before, the set took the next
            // fragment in its place and the account called it selected.
            let cmask = q1a.as_ref().and_then(|a| a.mask_of(&index, ci));
            let eligible: Vec<bool> = match (rule, pattern_fit) {
                (DetailRule::Pattern, Some(fit)) => {
                    let seen = fit.observed.get(&c);
                    names
                        .iter()
                        .map(|nm| seen.is_some_and(|s| s.contains(*nm)))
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
                    weights: weights.and_then(|fw| fw.get(&c)),
                    eligible: &eligible,
                    masked: cmask.as_deref().unwrap_or(&[]),
                },
                rule,
                used,
                p.cfg.fragment_selection,
            );
            for (k, slot) in r.enumerate() {
                d_cid.push(c);
                d_name.push(names[k].to_string());
                d_area.push(area_by_slot[slot]);
                // Sample the fragment at the reported precursor centre, never its own maximum.
                let row = index.rows[slot];
                let rt = store.rt(row);
                let apex = applied[ci].apex;
                d_apex.push(if apex.is_finite() && !rt.is_empty() {
                    let i = nearest_index(rt, apex, store.rt_sorted);
                    finite_option(f64::from(store.inten(row)[i]))
                } else {
                    None
                });
                d_sel.push(account.selected[k]);
                d_weight.push(account.weight[k]);
                d_rank.push(account.rank[k]);
                d_bg.push(bg_by_slot[slot]);
                d_rule.push(account.rule.to_string());
            }
        }
        let n_selected = d_sel.iter().filter(|&&b| b).count() as u64;
        let rows = write_table(
            dpath,
            vec![
                Col::U32("candidate_id".into(), d_cid),
                Col::Str("fragment_name".into(), d_name),
                Col::F64("area".into(), d_area),
                Col::Bool("selected".into(), d_sel),
                Col::F64("weight".into(), d_weight),
                Col::I32("rank".into(), d_rank),
                Col::F64("background".into(), d_bg),
                Col::Str("rule".into(), d_rule),
                Col::OptF64("apex_intensity".into(), d_apex),
            ],
        )?;
        detail_output = Some((dpath, rows, detail_rules.len() as u64, n_selected));
    }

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
    // One table is named as it always was; a grouped run's band tables are listed in
    // order, with the overlap losers each one did not contribute.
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
        // Which apex each quantity was integrated around: `scored_apex` rows reuse the
        // identification apex, `redetected` rows fell back to quant's own peak pick.
        "apex_rt_column_present": apex_column_present,
        "candidates_with_scored_apex": candidates_with_scored_apex,
    });
    // The cross-run parameters, only where the cross-run step (or its export) is involved,
    // so every other report keeps its bytes.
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
        // The recipe defaults the configuration ruled out (`Config::resolve_quant_recipe`),
        // only when there were any, so every other report keeps its bytes.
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
        if let Some(w) = &cycle_win {
            params.insert("q1_cycle_window".to_string(), w.stats.clone());
        }
        // `quant.q1_fragments`, only then, so every other report keeps its bytes.
        if let (Some(a), Some(inp)) = (&q1a, p.q1) {
            let pattern_fallbacks = applied
                .iter()
                .filter(|x| {
                    x.pattern
                        .is_some_and(|q| q.2 == "no_belonging_pattern_fragments")
                })
                .count();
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
    let mut written: Vec<Option<Written>> = Vec::with_capacity(2);
    // The first-pass flag's count goes into the peptide table's report alone, and only when
    // the column was written, so every other report keeps its bytes.
    let mut pep_stats = stats.clone();
    if let Some(n) = n_first_pass_rows {
        pep_stats.insert("first_pass_id_rows".to_string(), json!(n));
    }
    if let Some(m) = quant_confidence_median {
        pep_stats.insert("quant_confidence_median".to_string(), json!(m));
    }
    for (path, schema, rows, table_stats) in [
        (
            p.out_peptide,
            artifact::peptide_quant_v(p.first_pass_ids.is_some(), q1a.is_some(), want_conf),
            n_pep,
            &pep_stats,
        ),
        (p.out_protein, artifact::PROTEIN_GROUP_QUANT, n_pg, &stats),
    ] {
        let Some(path) = path else {
            written.push(None);
            continue;
        };
        let report = ArtifactReport {
            logical_name: schema.0.to_string(),
            schema_name: schema.0.to_string(),
            schema_version: schema.1,
            stage: "quant".to_string(),
            rows,
            content_hash: mumdia_io::hash::blake3_file(path)?,
            params: report_params.clone(),
            stats: table_stats.clone(),
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        written.push(Some(report.written()));
    }
    let mut detail_written: Option<Written> = None;
    if let Some((path, rows, candidates, selected)) = detail_output {
        let mut detail_stats = stats.clone();
        detail_stats.insert("candidates".to_string(), json!(candidates));
        detail_stats.insert("selected_fragments".to_string(), json!(selected));
        let report = ArtifactReport {
            logical_name: artifact::QUANT_FRAGMENTS.0.to_string(),
            schema_name: artifact::QUANT_FRAGMENTS.0.to_string(),
            schema_version: artifact::QUANT_FRAGMENTS.1,
            stage: "quant".to_string(),
            rows,
            content_hash: mumdia_io::hash::blake3_file(path)?,
            params: report_params.clone(),
            stats: detail_stats,
            model_identity: None,
            elapsed_ms: elapsed,
        };
        report.write_for(path)?;
        detail_written = Some(report.written());
    }
    let mut fragment_written: Option<Written> = None;
    if let Some((path, rows)) = fragment_output {
        let report = ArtifactReport {
            logical_name: artifact::fragment_quant(export, pattern_export)
                .0
                .to_string(),
            schema_name: artifact::fragment_quant(export, pattern_export)
                .0
                .to_string(),
            schema_version: artifact::fragment_quant(export, pattern_export).1,
            stage: "quant".to_string(),
            rows,
            content_hash: mumdia_io::hash::blake3_file(path)?,
            params: report_params,
            stats: stats.clone(),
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
    let protein = written.pop().expect("one entry per table");
    let peptide = written.pop().expect("one entry per table");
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
    /// The candidate's cross-run weights by fragment name, when it has any.
    weights: Option<&'a BTreeMap<String, f64>>,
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
            let w: Vec<f64> = inp
                .names
                .iter()
                .map(|nm| {
                    inp.weights
                        .and_then(|m| m.get(*nm))
                        .copied()
                        .unwrap_or(f64::NAN)
                })
                .collect();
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

/// Weighted quantity of one candidate: `sum(weight x area)` over its fragments with a
/// positive area. `None` (the caller keeps the `predicted` top-N rule) when no weighted
/// fragment has a positive area in this run.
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
fn first_candidate_blocks(cid: &[u32]) -> Vec<bool> {
    let mut seen: std::collections::BTreeSet<u32> = Default::default();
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

/// Fit the cross-run step from the first-pass `fragment_quant` tables of every run (the
/// cross-run export, v5), in run order. Each part is fitted only when `cfg` asks for it.
/// Every reduction is keyed on `candidate_id` and fragment name through ordered maps and
/// runs over the tables in the order given, so the fit is deterministic. Label-blind.
///
/// Weights (`fragment_selection = cross_run`), from the positive areas and `apex_corr`. Per
/// candidate and fragment: `dev` is the median over runs of |log-share - its cross-run
/// median|, where the log-share is ln(area / candidate total in that run); `corr` is the
/// median over runs of the finite `apex_corr`; the weight is `max(corr, 0) / (dev + 0.1)`.
/// A candidate whose weights are all zero gets weight 1 on every fragment.
///
/// Background (`baseline_source = experiment`): per candidate and fragment, the mean over
/// runs of the finite `flank_mean`, zero-area rows included. The floor on raw diaPASEF
/// traces is sparse counts (half the flank samples are 0), so a flank quantile
/// underestimates it, and one run's flank mean is noisy where the mean over runs is not.
///
/// Halfwidth (`fixed_scan_halfwidth_scale` > 0): per candidate, the `peak_hwhm` of the run
/// with the largest summed first-pass area (the first such run on a tie) gives
/// `h = clamp(round(scale x hwhm), CROSS_RUN_HALFWIDTH_MIN, CROSS_RUN_HALFWIDTH_MAX)`; the
/// background then pools the `flank_mean_h<h>` column, the flank beyond that window.
pub fn fit_cross_run(fragment_tables: &[String], cfg: &QuantConfig) -> Result<CrossRunFit> {
    let want_weights = cfg.fragment_selection == FragmentSelection::CrossRun;
    // `baseline_subtract = "auto"` decides under a pattern rule, from the first-pass reports.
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
    let need = |t: &TableFile, path: &str, col: &str| -> Result<Vec<f64>> {
        t.f64(col).with_context(|| {
            format!(
                "the cross-run fit reads `{col}` from {path}: pass the first-pass tables of \
                 the cross-run export (fragment_quant v5, quant --export-cross-run)"
            )
        })
    };
    // candidate -> (largest summed area over runs, that run's peak HWHM)
    let mut brightest: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    // (candidate, fragment) -> per-halfwidth (sum of flank means, runs)
    type PerHalfwidth = [(f64, u32); CROSS_RUN_HALFWIDTHS];
    let mut flank_h: BTreeMap<u32, BTreeMap<String, PerHalfwidth>> = BTreeMap::new();
    // (candidate, fragment) -> per-run (log-share, corr), in run order
    let mut obs: BTreeMap<u32, BTreeMap<String, Vec<(f64, f64)>>> = BTreeMap::new();
    // (candidate, fragment) -> (sum of flank means, runs)
    let mut flank: BTreeMap<u32, BTreeMap<String, (f64, u32)>> = BTreeMap::new();
    for path in fragment_tables {
        let t = TableFile::open(path)?;
        let cid = t.u32("candidate_id")?;
        let name = t.str("fragment_name")?;
        let area = t.f64("quantity")?;
        // One block of rows per candidate and run. A table that holds a candidate's block
        // twice counted that run twice in every median and mean below and doubled the
        // candidate's total, so its log-shares were off by ln 2.
        let keep = first_candidate_blocks(&cid);
        let repeated = keep.iter().filter(|k| !**k).count();
        if repeated > 0 {
            warn!(
                table = %path,
                rows = repeated,
                "quant: the cross-run fit read a candidate's fragment rows once; the table \
                 holds them more than once"
            );
        }
        if want_background {
            let fm = need(&t, path, "flank_mean")?;
            for i in 0..t.nrows {
                if keep[i] && fm[i].is_finite() {
                    let e = flank
                        .entry(cid[i])
                        .or_default()
                        .entry(name[i].clone())
                        .or_default();
                    e.0 += fm[i];
                    e.1 += 1;
                }
            }
        }
        let mut total: BTreeMap<u32, f64> = BTreeMap::new();
        for i in (0..t.nrows).filter(|&i| keep[i]) {
            *total.entry(cid[i]).or_default() += area[i];
        }
        if want_width {
            let hw = need(&t, path, "peak_hwhm")?;
            let cols: Vec<Vec<f64>> = (CROSS_RUN_HALFWIDTH_MIN..=CROSS_RUN_HALFWIDTH_MAX)
                .map(|h| need(&t, path, &format!("flank_mean_h{h}")))
                .collect::<Result<_>>()?;
            let mut run_hw: BTreeMap<u32, f64> = BTreeMap::new();
            for i in (0..t.nrows).filter(|&i| keep[i]) {
                run_hw.entry(cid[i]).or_insert(hw[i]);
                let e = flank_h
                    .entry(cid[i])
                    .or_default()
                    .entry(name[i].clone())
                    .or_insert([(0.0, 0); CROSS_RUN_HALFWIDTHS]);
                for (j, col) in cols.iter().enumerate() {
                    if col[i].is_finite() {
                        e[j].0 += col[i];
                        e[j].1 += 1;
                    }
                }
            }
            for (&c, &tot) in &total {
                let hwv = run_hw[&c];
                if !hwv.is_finite() {
                    continue;
                }
                // Strictly larger: on a tie the first run keeps it.
                let e = brightest.entry(c).or_insert((f64::NEG_INFINITY, f64::NAN));
                if tot > e.0 {
                    *e = (tot, hwv);
                }
            }
        }
        if want_weights {
            let corr = need(&t, path, "apex_corr")?;
            for i in (0..t.nrows).filter(|&i| keep[i]) {
                // A zero area (or a zero total) has no finite log-share and is skipped.
                let ls = (area[i] / total[&cid[i]]).ln();
                if ls.is_finite() {
                    obs.entry(cid[i])
                        .or_default()
                        .entry(name[i].clone())
                        .or_default()
                        .push((ls, corr[i]));
                }
            }
        }
    }
    let weights = want_weights.then(|| {
        let mut out: FragmentLevels = BTreeMap::new();
        for (c, frags) in obs {
            let mut w: BTreeMap<String, f64> = frags
                .into_iter()
                .map(|(f, v)| {
                    let mut ls: Vec<f64> = v.iter().map(|x| x.0).collect();
                    let med = crate::stats::median_or(&mut ls, 0.0);
                    let mut dev: Vec<f64> = v.iter().map(|x| (x.0 - med).abs()).collect();
                    let dev = crate::stats::median_or(&mut dev, 0.0);
                    // No finite correlation is a median of 0, so a weight of 0.
                    let mut corr: Vec<f64> =
                        v.iter().map(|x| x.1).filter(|x| x.is_finite()).collect();
                    let corr = crate::stats::median_or(&mut corr, 0.0);
                    (f, corr.max(0.0) / (dev + 0.1))
                })
                .collect();
            if w.values().all(|&x| x <= 0.0) {
                w.values_mut().for_each(|x| *x = 1.0);
            }
            out.insert(c, w);
        }
        out
    });
    let half: Option<BTreeMap<u32, usize>> = want_width.then(|| {
        brightest
            .into_iter()
            .map(|(c, (_, hw))| {
                let h = (scale * hw).round().clamp(
                    CROSS_RUN_HALFWIDTH_MIN as f64,
                    CROSS_RUN_HALFWIDTH_MAX as f64,
                );
                (c, h as usize)
            })
            .collect()
    });
    let background = want_background.then(|| {
        let mut bg: FragmentLevels = flank
            .into_iter()
            .map(|(c, f)| {
                (
                    c,
                    f.into_iter().map(|(n, (s, k))| (n, s / k as f64)).collect(),
                )
            })
            .collect();
        // Under the width the background is the flank beyond the chosen window. Where the
        // window covers the whole trace in every run there is none: the base flank lies
        // inside the wider window, and subtracting it would take peak signal for background.
        if let Some(half) = &half {
            for (c, frags) in flank_h {
                let Some(&h) = half.get(&c) else { continue };
                let lv = bg.entry(c).or_default();
                for (n, per) in frags {
                    let (sum, k) = per[h - CROSS_RUN_HALFWIDTH_MIN];
                    if k > 0 {
                        lv.insert(n, sum / k as f64);
                    } else {
                        lv.remove(&n);
                    }
                }
            }
        }
        bg
    });
    let pattern = if cfg.fragment_selection.uses_pattern_fit() {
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
    let distinct = match ps.u32("source") {
        Ok(v) => v
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        Err(u32_err) => match ps.i32("source") {
            Ok(v) => v
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            Err(_) => anyhow::bail!(
                "column `source` in {path} is present but neither u32 (what rescore writes) \
                 nor i32: {u32_err:#}"
            ),
        },
    };
    Ok(Some(distinct))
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
