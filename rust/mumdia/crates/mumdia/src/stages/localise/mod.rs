//! `localise`: modification site probabilities for the identified peptidoforms
//! (docs/36_ptm_localisation.md). Experimental, opt-in and reporting only.
//!
//! Positional isomers are separate candidates of the search and can all be accepted on the
//! same chromatographic peak. This stage, run on one run's scored table after the final
//! rescore:
//!
//! 1. groups the rows that carry a localised modification into isomer groups (source, base
//!    peptide, modification composition, label) and computes `isomer_group_q`, a picked
//!    target-decoy q over those groups, per localised modification, the unit to count
//!    modified peptides in;
//! 2. cuts each group's accepted rows (`run_psm_q <= localise.q_max`) into chromatographic
//!    peaks, per charge and base form, the peptidoform without the localised modification
//!    (`peaks`); the isomers on one peak share one localisation;
//! 3. enumerates every placement of the modification's count on its candidate slots, and on
//!    the decoy residue, whether or not the library carries that placement;
//! 4. reads every fragment m/z of those placements that lies in the m/z range the run
//!    recorded from the MS2 scans at the apex (`xic`), and scores the placements by the
//!    presence of their site-determining ions (`model`);
//! 5. turns the log-likelihoods into a posterior at a temperature, fixed or fitted to the
//!    decoy residue (`calibrate`), and writes the site probabilities and the model and
//!    decoy-residue false localisation rates to `localisation.parquet`.
//!
//! [`run_experiment`] does the same for every run of an experiment, with one temperature for
//! all of them, and combines the runs into one site probability per consensus peak
//! (`experiment`).
//!
//! Nothing upstream reads the tables: identifications, q-values and quantities are the same
//! with the stage on or off. Every map that orders a fit or a sum is ordered, and peaks are
//! computed in parallel into a vector in peak order, so the output is deterministic.

mod calibrate;
mod experiment;
pub mod hypotheses;
mod ions;
mod model;
mod peaks;
mod xic;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use arrow::array::{Array, Float64Array, Int32Array, StringArray, UInt32Array};
use mumdia_core::config::{LocaliseConfig, LocalisePeakRule, ModPosition, ResidueMod};
use mumdia_core::mass::{parse_peptidoform, unimod_mass, ParsedPeptidoform};
use mumdia_core::schema::artifact;
use mumdia_core::types::{IsolationWindow, Ms2Scan};
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    require_no_nulls, write_table_chunked_hashed, Col, ScanOptions, StrBatch, TableFile,
    TableWriter, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use serde_json::json;
use tracing::{info, warn};

pub use experiment::{
    run_experiment, CombineSummary, ExperimentLocaliseParams, ExperimentLocaliseSummary,
};
use hypotheses::Split;
use ions::N_CLASSES;
use model::Counts;

/// Inputs of [`run`].
pub struct LocaliseParams<'a> {
    /// One run's scored table: a single run's `psms_scored.parquet`, or one run's split of an
    /// experiment (`<run>/scored.parquet`).
    pub scored: &'a str,
    /// That run's `spectra_ms2.parquet`.
    pub spectra_ms2: &'a str,
    /// The run's search-seed `masscal.json` (fragment mass offset and tolerance), if any.
    pub mass_cal: Option<&'a str>,
    /// The `psms_extracted.parquet` the scored rows came from, for each row's apex 1/K0 on
    /// spectra with ion mobility. Without it the apex 1/K0 is read from the spectra.
    pub psms_extracted: Option<&'a str>,
    /// Keep only the rows of this `source`. Required when the table holds several.
    pub source: Option<u32>,
    pub out: &'a str,
    pub cfg: &'a LocaliseConfig,
    /// `peptidoforms.variable_mods`, which give the candidate residues of a modification
    /// (its residue rules) and whether it may sit on the N-terminus (its terminal rules).
    pub variable_mods: &'a [ResidueMod],
    /// The search's FASTA, if any: which peptides start a protein, for a modification whose
    /// N-terminal rule is `protein_n_term`.
    pub fasta: Option<&'a str>,
    /// `digest.n_term_met_excision`: whether the search took a peptide that follows the
    /// initiator methionine as starting its protein. Read with `fasta` only.
    pub n_term_met_excision: bool,
    /// The fragment tolerance when no mass calibration is given (`extract.frag_tol_ppm`).
    pub fallback_tol_ppm: f64,
    pub config_hash: &'a str,
}

/// What [`run`] found, for the orchestrators' log line.
pub struct LocaliseSummary {
    pub written: Written,
    pub rows: u64,
    pub peaks: u64,
    pub ambiguous_target_peaks: u64,
    pub localised_target_peaks: u64,
    pub isomer_groups_at_1pct: u64,
    /// The temperature the posterior was computed at.
    pub temperature: f64,
}

/// Peak-level status strings, written to the `status` column.
mod status {
    pub const LOCALISED: &str = "localised";
    pub const AMBIGUOUS: &str = "ambiguous";
    pub const DECOY_RESIDUE: &str = "decoy_residue";
    pub const UNAMBIGUOUS: &str = "unambiguous";
    pub const NOT_ATTEMPTED_Q: &str = "not_attempted_q";
    pub const TOO_MANY: &str = "too_many_hypotheses";
    pub const NO_SPECTRA: &str = "no_spectra";
    /// Internal: evidence read, posterior not yet computed.
    pub const SCORED: &str = "scored";
}

/// Where a localised modification may sit on the N-terminal amine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NTerm {
    /// Never: the modification has no N-terminal rule.
    No,
    /// On every peptide (a `peptide_n_term` rule).
    Any,
    /// On a peptide that starts a protein (a `protein_n_term` rule; or, for a modification
    /// without any rule, as on an imported library, the N-terminal sites the table carries):
    /// a peptide some row of the table carries the modification on the N-terminus of, or a
    /// target that starts a protein of the FASTA, at its first residue or after the initiator
    /// methionine. A decoy follows its target through the shared base peptide.
    ProteinStart,
}

impl NTerm {
    fn name(self) -> &'static str {
        match self {
            NTerm::No => "none",
            NTerm::Any => "peptide_n_term",
            NTerm::ProteinStart => "protein_n_term",
        }
    }
}

/// The candidate slots of one localised modification.
pub(crate) struct ModRules {
    /// The residues of its residue rules (`position` `anywhere`), upper case, ascending.
    residues: Vec<u8>,
    n_term: NTerm,
}

/// Whether `pep` starts protein `seq`: at its first residue, or, with `met_excision`
/// (`digest.n_term_met_excision`, the rule the digest marked protein starts by), after the
/// initiator methionine.
fn starts_protein(seq: &[u8], pep: &[u8], met_excision: bool) -> bool {
    seq.starts_with(pep)
        || (met_excision && seq.first() == Some(&b'M') && seq[1..].starts_with(pep))
}

/// Decoy-residue placements are enumerated with the real ones while the total stays within
/// this many times `localise.max_hypotheses`, which bounds the real placements alone; beyond
/// it a peak is scored on its real placements only.
const DECOY_HYPOTHESES_FACTOR: usize = 4;

/// Whether two apex 1/K0, both known, lie further apart than `half_width`: the evidence band
/// around one does not hold the apex of the other, so the two are not one peak.
fn im_apart(a: Option<f64>, b: Option<f64>, half_width: f64) -> bool {
    matches!((a, b), (Some(x), Some(y)) if (x - y).abs() > half_width)
}

/// One scored row that carries a localised modification.
struct Row {
    /// Row index in the scored table.
    idx: usize,
    candidate_id: u32,
    source: u32,
    pform: String,
    charge: i32,
    decoy: bool,
    protein: String,
    base_peptide_id: u32,
    apex_rt: f64,
    /// `elution_lo`, `elution_hi` of the scored row, when the table has them.
    elution: Option<(f64, f64)>,
    score: f64,
    run_psm_q: f64,
    peak_rank: i32,
    /// Index into `cfg.mods`.
    modi: usize,
    split: Split,
    /// The peptidoform without the localised modification: the residues and every other
    /// modification where the identification put it. Rows are on one peak, in a run and
    /// across runs, only when they share it.
    base: String,
}

/// One peak: accepted rows of an isomer group, charge and base form that share a
/// chromatographic peak.
struct Peak {
    rows: Vec<usize>,
    rep: usize,
    /// The smallest `elution_lo` and largest `elution_hi` of its rows.
    bounds: Option<(f64, f64)>,
    /// The representative's apex 1/K0 from `psms_extracted`, when the spectra were read and
    /// carry ion mobility.
    im: Option<f64>,
}

/// What a peak's evidence and model gave.
#[derive(Clone, Debug, Default)]
struct PeakResult {
    status: &'static str,
    /// Flattened hypotheses (`on_decoy.len() * k as usize` slots, lexicographic order).
    hyps_flat: Vec<u16>,
    /// Sites per hypothesis (`0` when `TOO_MANY` or empty).
    k: u16,
    /// Whether each hypothesis uses the decoy residue.
    on_decoy: Vec<bool>,
    /// The log-likelihood of each hypothesis, for a peak scored on its evidence.
    ll: Vec<f64>,
    post: Vec<f64>,
    site_prob: Vec<f64>,
    /// Candidate slots (real and decoy), ascending.
    positions: Vec<u16>,
    best: Option<usize>,
    min_site_prob: Option<f64>,
    delta_loglik: Option<f64>,
    n_sdi: u32,
    n_sdi_observed: u32,
    n_common: u32,
    n_common_observed: u32,
    n_real: usize,
    flr_model: Option<f64>,
    flr_decoy: Option<f64>,
}

impl PeakResult {
    #[inline]
    fn n_hyps(&self) -> usize {
        self.on_decoy.len()
    }

    #[inline]
    fn hyp_slice(&self, h: usize) -> &[u16] {
        let k = self.k as usize;
        &self.hyps_flat[h * k..(h + 1) * k]
    }
}

/// Flat bitmatrix evidence: 2 heap allocs per peak (down from `n_sdi + 1`).
struct Evidence {
    common: Counts,
    impossible: Counts,
    /// `(class << 1) | u8::from(present)` per SDI, in ascending m/z order (`class < 8`).
    sdi_meta: Vec<u8>,
    /// Row-major packed bits: length `sdi_meta.len() * n_hyp.div_ceil(64)`, LSB-first
    /// (hypothesis `h` is word `h >> 6`, bit `h & 63`).
    sdi_bits: Vec<u64>,
    n_sdi_observed: u32,
}

/// Compact per-peak scoring output applied back onto `results[pi]` without cloning `PeakResult`.
struct ScoredOutcome {
    ll: Vec<f64>,
    n_sdi: u32,
    n_sdi_observed: u32,
    n_common: u32,
    n_common_observed: u32,
    status: &'static str,
}

fn find_hyp_flat(hyps_flat: &[u16], n_sites: usize, n_hyps: usize, sites: &[u16]) -> Option<usize> {
    if sites.len() != n_sites || n_sites == 0 {
        return None;
    }
    let (mut lo, mut hi) = (0usize, n_hyps);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match hyps_flat[mid * n_sites..(mid + 1) * n_sites].cmp(sites) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Some(mid),
        }
    }
    None
}

/// The temperature a posterior is computed at, and how it was chosen.
#[derive(Clone, Debug)]
pub(crate) struct Temperature {
    pub value: f64,
    /// The fit, under `"auto"`.
    pub fit: Option<calibrate::Fit>,
}

impl Temperature {
    fn fixed(value: f64) -> Temperature {
        Temperature { value, fit: None }
    }

    fn report(&self) -> serde_json::Value {
        match &self.fit {
            None => json!({"mode": "fixed", "value": self.value}),
            Some(f) => json!({"mode": "auto", "value": self.value, "fit": f}),
        }
    }
}

/// One run analysed up to the log-likelihoods of its peaks.
pub(crate) struct RunAnalysis {
    source: u32,
    rows: Vec<Row>,
    group_of: Vec<u32>,
    isomer_group_q: Vec<f64>,
    peaks: Vec<Peak>,
    peak_of_row: Vec<Option<u32>>,
    results: Vec<PeakResult>,
    rules: Vec<ModRules>,
    /// The peak rule actually applied (`apex_tolerance` without elution bounds).
    peak_rule: LocalisePeakRule,
    global_d: [f64; N_CLASSES],
    global_f: [f64; N_CLASSES],
    tol_used: f64,
    /// Wrong real placements per decoy-residue placement over the target peaks with a choice
    /// ([`placement_ratio`]).
    ratio: f64,
    /// The FLR rows (target peaks with a real choice), after [`finish`].
    flr_rows: Vec<usize>,
    analyse_ms: u128,
}

/// Outcome of an unscored peak (`ll.is_empty()` — `unambiguous`, `too_many`, `no_spectra`).
pub(crate) struct UnscoredOutcome {
    pub status: &'static str,
    pub best: Option<usize>,
    pub min_site_prob: Option<f64>,
    pub post: Vec<f64>,
    pub site_prob: Vec<f64>,
}

/// Compact peak metadata + flat `u16` hypotheses retained across runs for `combine`.
pub(crate) struct CombinePeak {
    pub modi: usize,
    pub base: String,
    pub n_sites: usize,
    pub decoy: bool,
    pub charge: i32,
    pub apex_rt: f64,
    pub score: f64,
    pub pform: String,
    pub protein: String,
    /// Stripped `Split`: `base_mods` and `sites` cleared to empty `Vec` (only `residues`
    /// and `delta` are used by `n_slots()`, `slot_label()`, `hypotheses::render()`).
    pub split: Split,
    pub bounds: Option<(f64, f64)>,
    pub im: Option<f64>,
    /// Flattened hypotheses (`n_hyps * n_sites` slots in lexicographic order).
    pub hyp_sites: Vec<u16>,
    pub on_decoy: Vec<bool>,
    pub positions: Vec<u16>,
    pub ll: Vec<f64>,
    pub n_sdi: u32,
    pub n_sdi_observed: u32,
    pub n_real: usize,
    /// `Some` only when `ll.is_empty()`.
    pub unscored: Option<UnscoredOutcome>,
}

impl CombinePeak {
    #[inline]
    pub fn n_hyps(&self) -> usize {
        self.on_decoy.len()
    }

    #[inline]
    pub fn hyp_slice(&self, h: usize) -> &[u16] {
        &self.hyp_sites[h * self.n_sites..(h + 1) * self.n_sites]
    }

    /// Exact match to `PeakResult::error_shares()`.
    pub fn error_shares(&self) -> (f64, f64) {
        let n_hyps = self.n_hyps();
        let wrong = n_hyps.saturating_sub(1);
        if wrong == 0 {
            return (0.0, 0.0);
        }
        let real = self.n_real.saturating_sub(1);
        let decoy = n_hyps - self.n_real;
        (real as f64 / wrong as f64, decoy as f64 / wrong as f64)
    }

    /// O(log H) binary search on lexicographically sorted flat hypotheses.
    pub fn find_hyp_flat(&self, sites: &[u16]) -> Option<usize> {
        find_hyp_flat(&self.hyp_sites, self.n_sites, self.n_hyps(), sites)
    }
}

/// Compact per-run peaks retained for experiment-level combination.
pub(crate) struct CombineRun {
    pub source: u32,
    pub peaks: Vec<CombinePeak>,
}

/// Per-accepted-row metadata stored in [`DeferredRun`] (sorted by `kept_row`).
pub(crate) struct AcceptedRowMeta {
    pub kept_row: u32,
    pub peak_id: u32,
    pub is_rep: bool,
    pub sites_start: u32,
    pub sites_len: u16,
}

/// Per-peak call results computed once the shared run temperature is fitted.
pub(crate) struct PeakCall {
    pub status: &'static str,
    pub best: Option<usize>,
    pub min_site_prob: Option<f64>,
    pub delta_loglik: Option<f64>,
    pub post: Vec<f64>,
    pub site_prob: Vec<f64>,
    pub flr_model: Option<f64>,
    pub flr_decoy: Option<f64>,
}

/// Compact per-run sidecar retained only during multi-run `"auto"` temperature calibration.
pub(crate) struct DeferredRun {
    pub combine: CombineRun,
    pub n_rows: usize,
    pub row_idx: Vec<u32>,
    /// Empty when `cfg.mods.len() == 1` (implicit 0); else length `n_rows`.
    pub row_modi: Vec<u8>,
    pub group_of: Vec<u32>,
    /// Sorted `(kept_row, q)` ONLY for rows where `isomer_group_q != 1.0`.
    pub non_one_group_q: Vec<(u32, f64)>,
    pub accepted_rows: Vec<AcceptedRowMeta>,
    pub accepted_sites: Vec<u16>,
    /// Per-peak `(n_common, n_common_observed)`.
    pub peak_common: Vec<(u32, u32)>,
    pub calls: Vec<PeakCall>,
    pub flr_rows: Vec<usize>,
    pub rules: Vec<ModRules>,
    pub peak_rule: LocalisePeakRule,
    pub global_d: [f64; N_CLASSES],
    pub global_f: [f64; N_CLASSES],
    pub tol_used: f64,
    pub ratio: f64,
    pub n_groups_1pct: u64,
    pub analyse_ms: u128,
}

fn pack_combine_peak(rep: &Row, pk: Peak, res: PeakResult) -> CombinePeak {
    let n_sites = rep.split.sites.len();
    let unscored = if res.ll.is_empty() {
        Some(UnscoredOutcome {
            status: res.status,
            best: res.best,
            min_site_prob: res.min_site_prob,
            post: res.post,
            site_prob: res.site_prob,
        })
    } else {
        None
    };
    let mut split = rep.split.clone();
    split.base_mods = Vec::new();
    split.sites = Vec::new();
    CombinePeak {
        modi: rep.modi,
        base: rep.base.clone(),
        n_sites,
        decoy: rep.decoy,
        charge: rep.charge,
        apex_rt: rep.apex_rt,
        score: rep.score,
        pform: rep.pform.clone(),
        protein: rep.protein.clone(),
        split,
        bounds: pk.bounds,
        im: pk.im,
        hyp_sites: res.hyps_flat,
        on_decoy: res.on_decoy,
        positions: res.positions,
        ll: res.ll,
        n_sdi: res.n_sdi,
        n_sdi_observed: res.n_sdi_observed,
        n_real: res.n_real,
        unscored,
    }
}

impl RunAnalysis {
    pub(crate) fn into_combine_run(self) -> CombineRun {
        let mut peaks = Vec::with_capacity(self.peaks.len());
        for (pk, res) in self.peaks.into_iter().zip(self.results) {
            let rep = &self.rows[pk.rep];
            peaks.push(pack_combine_peak(rep, pk, res));
        }
        CombineRun {
            source: self.source,
            peaks,
        }
    }

    pub(crate) fn into_deferred(self, multi_mod: bool) -> Result<DeferredRun> {
        let n_rows = self.rows.len();
        let n_groups_1pct = self
            .rows
            .iter()
            .zip(&self.isomer_group_q)
            .filter(|(r, &q)| !r.decoy && q <= 0.01)
            .count() as u64;
        let mut row_idx = Vec::with_capacity(n_rows);
        let mut row_modi = if multi_mod {
            Vec::with_capacity(n_rows)
        } else {
            Vec::new()
        };
        let mut non_one_group_q = Vec::new();
        let mut accepted_rows = Vec::new();
        let mut accepted_sites = Vec::new();
        for (r, row) in self.rows.iter().enumerate() {
            let kept_row = u32::try_from(r)
                .with_context(|| format!("localise: kept row index {r} exceeds u32::MAX"))?;
            let src_idx = u32::try_from(row.idx).with_context(|| {
                format!("localise: source row index {} exceeds u32::MAX", row.idx)
            })?;
            row_idx.push(src_idx);
            if multi_mod {
                let mi = u8::try_from(row.modi)
                    .with_context(|| format!("localise: mod index {} exceeds u8::MAX", row.modi))?;
                row_modi.push(mi);
            }
            let q = self.isomer_group_q[r];
            if q != 1.0 {
                non_one_group_q.push((kept_row, q));
            }
            if let Some(pi) = self.peak_of_row[r] {
                let sites_start = u32::try_from(accepted_sites.len()).with_context(|| {
                    format!(
                        "localise: accepted_sites offset {} exceeds u32::MAX",
                        accepted_sites.len()
                    )
                })?;
                let sites_len = u16::try_from(row.split.sites.len()).with_context(|| {
                    format!(
                        "localise: site count {} exceeds u16::MAX",
                        row.split.sites.len()
                    )
                })?;
                for &s in &row.split.sites {
                    accepted_sites
                        .push(u16::try_from(s).with_context(|| {
                            format!("localise: site slot {s} exceeds u16::MAX")
                        })?);
                }
                accepted_rows.push(AcceptedRowMeta {
                    kept_row,
                    peak_id: pi,
                    is_rep: self.peaks[pi as usize].rep == r,
                    sites_start,
                    sites_len,
                });
            }
        }
        let mut peak_common = Vec::with_capacity(self.peaks.len());
        let mut calls = Vec::with_capacity(self.peaks.len());
        let mut combine_peaks = Vec::with_capacity(self.peaks.len());
        for (pk, res) in self.peaks.into_iter().zip(self.results) {
            peak_common.push((res.n_common, res.n_common_observed));
            let call = if res.ll.is_empty() {
                PeakCall {
                    status: res.status,
                    best: res.best,
                    min_site_prob: res.min_site_prob,
                    delta_loglik: None,
                    post: res.post.clone(),
                    site_prob: res.site_prob.clone(),
                    flr_model: None,
                    flr_decoy: None,
                }
            } else {
                PeakCall {
                    status: res.status,
                    best: None,
                    min_site_prob: None,
                    delta_loglik: None,
                    post: Vec::new(),
                    site_prob: Vec::new(),
                    flr_model: None,
                    flr_decoy: None,
                }
            };
            calls.push(call);
            let rep = &self.rows[pk.rep];
            combine_peaks.push(pack_combine_peak(rep, pk, res));
        }
        Ok(DeferredRun {
            combine: CombineRun {
                source: self.source,
                peaks: combine_peaks,
            },
            n_rows,
            row_idx,
            row_modi,
            group_of: self.group_of,
            non_one_group_q,
            accepted_rows,
            accepted_sites,
            peak_common,
            calls,
            flr_rows: Vec::new(),
            rules: self.rules,
            peak_rule: self.peak_rule,
            global_d: self.global_d,
            global_f: self.global_f,
            tol_used: self.tol_used,
            ratio: self.ratio,
            n_groups_1pct,
            analyse_ms: self.analyse_ms,
        })
    }
}

impl DeferredRun {
    pub(crate) fn finish(&mut self, cfg: &LocaliseConfig, temperature: f64) {
        for (pk, call) in self.combine.peaks.iter().zip(self.calls.iter_mut()) {
            if pk.ll.is_empty() {
                continue;
            }
            let c = model::call_flat(
                &pk.ll,
                &pk.hyp_sites,
                pk.n_sites,
                pk.split.n_slots(),
                temperature,
            );
            call.delta_loglik = Some(model::delta_loglik(&pk.ll, c.best));
            call.status = call_status(pk.on_decoy[c.best], c.min_site_prob, cfg.threshold);
            call.best = Some(c.best);
            call.min_site_prob = Some(c.min_site_prob);
            call.post = c.post;
            call.site_prob = c.site_prob;
        }
        self.flr_rows = (0..self.combine.peaks.len())
            .filter(|&pi| {
                let pk = &self.combine.peaks[pi];
                let call = &self.calls[pi];
                !pk.decoy
                    && pk.n_real >= 2
                    && matches!(
                        call.status,
                        status::SCORED
                            | status::LOCALISED
                            | status::AMBIGUOUS
                            | status::DECOY_RESIDUE
                    )
            })
            .collect();
        let flr = flr_of(
            self.flr_rows.iter().map(|&pi| {
                let c = &self.calls[pi];
                (
                    c.min_site_prob,
                    c.best.and_then(|b| c.post.get(b).copied()),
                    c.status,
                )
            }),
            self.ratio,
        );
        for (k, &pi) in self.flr_rows.iter().enumerate() {
            self.calls[pi].flr_model = Some(flr[k].0);
            self.calls[pi].flr_decoy = flr[k].1;
        }
    }

    pub(crate) fn into_combine_run(self) -> CombineRun {
        self.combine
    }
}

/// Borrow row `k` of a required string batch after `require_no_nulls` checked key validity,
/// refusing out-of-bounds dictionary keys or NULL dictionary values.
pub(crate) fn str_batch_value<'a>(
    view: &StrBatch<'a>,
    k: usize,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<&'a str> {
    match view {
        StrBatch::Plain(a) => Ok(a.value(k)),
        StrBatch::Dict { keys, values, .. } => {
            let raw_key = keys[k];
            let key = usize::try_from(raw_key)
                .ok()
                .filter(|&i| i < values.len())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "column '{name}' has out-of-bounds dictionary key {raw_key} at row {} in {path}",
                        row_offset + k
                    )
                })?;
            if values.is_null(key) {
                return Err(anyhow::anyhow!(
                    "column '{name}' has a NULL at row {} in {path}, but it is a required column",
                    row_offset + k
                ));
            }
            Ok(values.value(key))
        }
    }
}

/// Run the stage on one run. See the module documentation.
pub fn run(p: LocaliseParams) -> Result<LocaliseSummary> {
    let t0 = Instant::now();
    let mut a = analyse(&p, &Mutex::new(None))?;
    let temp = match p.cfg.fixed_temperature() {
        Some(t) => Temperature::fixed(t),
        None => calibrate::fit_runs(&[&a], 1.0),
    };
    finish(&mut a, p.cfg, temp.value);
    write(&a, &p, &temp, t0.elapsed().as_millis())
}

/// The proteins of a FASTA by accession, and the path they were read from: read once for
/// the runs of an experiment and shared via `Arc`.
type Proteins = Option<(String, Arc<HashMap<String, String>>)>;

/// Read one run's scored rows and spectra up to the log-likelihood of every placement of
/// every peak that needs evidence.
fn analyse(p: &LocaliseParams, proteins: &Mutex<Proteins>) -> Result<RunAnalysis> {
    let t0 = Instant::now();
    let cfg = p.cfg;
    let t = TableFile::open(p.scored).with_context(|| format!("localise: opening {}", p.scored))?;
    let has_source = t.has_column("source");
    let has_elution = t.has_column("elution_lo") && t.has_column("elution_hi");
    let q_col = if t.has_column("run_psm_q") {
        "run_psm_q"
    } else {
        "q_value"
    };
    let has_peak_rank = t.has_column("selected_peak_rank");
    let mut cols = vec![
        "peptidoform",
        "candidate_id",
        "charge",
        "label",
        "protein",
        "base_peptide_id",
        "apex_rt",
        "score",
        q_col,
    ];
    if has_source {
        cols.push("source");
    }
    if has_elution {
        cols.push("elution_lo");
        cols.push("elution_hi");
    }
    if has_peak_rank {
        cols.push("selected_peak_rank");
    }
    let mod_deltas: Vec<Option<f64>> = cfg.mods.iter().map(|name| unimod_mass(name)).collect();
    let mut fixed_source: Option<u32> = p.source;
    let mut extra_sources: Option<BTreeSet<u32>> = None;
    let mut parsed = ParsedPeptidoform::default();
    let mut comp_buf: Vec<i64> = Vec::new();
    let mut comp_intern: HashMap<Box<[i64]>, u32> = HashMap::new();
    let mut group_ids: HashMap<(u32, u32, u32, bool), u32> = HashMap::new();
    let mut q_keys: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut group_of: Vec<u32> = Vec::new();
    let mut qkey_of: Vec<u32> = Vec::new();
    let mut rows: Vec<Row> = Vec::new();
    let mut row_offset = 0usize;

    let reader = t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label", "protein"])?;
    let schema = reader.schema();
    let pf_i = schema.index_of("peptidoform")?;
    let cid_i = schema.index_of("candidate_id")?;
    let charge_i = schema.index_of("charge")?;
    let label_i = schema.index_of("label")?;
    let prot_i = schema.index_of("protein")?;
    let bpid_i = schema.index_of("base_peptide_id")?;
    let apex_i = schema.index_of("apex_rt")?;
    let score_i = schema.index_of("score")?;
    let q_i = schema.index_of(q_col)?;
    let src_i = has_source.then(|| schema.index_of("source")).transpose()?;
    let elo_i = has_elution
        .then(|| schema.index_of("elution_lo"))
        .transpose()?;
    let ehi_i = has_elution
        .then(|| schema.index_of("elution_hi"))
        .transpose()?;
    let rank_i = has_peak_rank
        .then(|| schema.index_of("selected_peak_rank"))
        .transpose()?;

    for batch in reader {
        let batch = batch?;
        let batch_len = batch.num_rows();
        let src_arr = match src_i {
            Some(i) => {
                let col = batch.column(i);
                let a = col
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| anyhow::anyhow!("column 'source' is not u32 in {}", p.scored))?;
                require_no_nulls(col.as_ref(), "source", p.scored, row_offset)?;
                Some(a)
            }
            None => None,
        };
        let pf_col = batch.column(pf_i);
        let pf_view = StrBatch::of(pf_col)
            .ok_or_else(|| anyhow::anyhow!("column 'peptidoform' is not utf8 in {}", p.scored))?;
        require_no_nulls(pf_col.as_ref(), "peptidoform", p.scored, row_offset)?;
        let cid_col = batch.column(cid_i);
        let cid_arr = cid_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32 in {}", p.scored))?;
        require_no_nulls(cid_col.as_ref(), "candidate_id", p.scored, row_offset)?;
        let charge_col = batch.column(charge_i);
        let charge_arr = charge_col
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'charge' is not i32 in {}", p.scored))?;
        require_no_nulls(charge_col.as_ref(), "charge", p.scored, row_offset)?;
        let label_col = batch.column(label_i);
        let label_view = StrBatch::of(label_col)
            .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8 in {}", p.scored))?;
        require_no_nulls(label_col.as_ref(), "label", p.scored, row_offset)?;
        let prot_col = batch.column(prot_i);
        let prot_view = StrBatch::of(prot_col)
            .ok_or_else(|| anyhow::anyhow!("column 'protein' is not utf8 in {}", p.scored))?;
        require_no_nulls(prot_col.as_ref(), "protein", p.scored, row_offset)?;
        let bpid_col = batch.column(bpid_i);
        let bpid_arr = bpid_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                anyhow::anyhow!("column 'base_peptide_id' is not u32 in {}", p.scored)
            })?;
        require_no_nulls(bpid_col.as_ref(), "base_peptide_id", p.scored, row_offset)?;
        let apex_arr = batch
            .column(apex_i)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'apex_rt' is not f64 in {}", p.scored))?;
        let score_arr = batch
            .column(score_i)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'score' is not f64 in {}", p.scored))?;
        let q_arr = batch
            .column(q_i)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column '{q_col}' is not f64 in {}", p.scored))?;
        let elo_arr = match elo_i {
            Some(i) => Some(
                batch
                    .column(i)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        anyhow::anyhow!("column 'elution_lo' is not f64 in {}", p.scored)
                    })?,
            ),
            None => None,
        };
        let ehi_arr = match ehi_i {
            Some(i) => Some(
                batch
                    .column(i)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        anyhow::anyhow!("column 'elution_hi' is not f64 in {}", p.scored)
                    })?,
            ),
            None => None,
        };
        let rank_arr = match rank_i {
            Some(i) => {
                let col = batch.column(i);
                let a = col.as_any().downcast_ref::<Int32Array>().ok_or_else(|| {
                    anyhow::anyhow!("column 'selected_peak_rank' is not i32 in {}", p.scored)
                })?;
                require_no_nulls(col.as_ref(), "selected_peak_rank", p.scored, row_offset)?;
                Some(a)
            }
            None => None,
        };

        for k in 0..batch_len {
            let row_src = src_arr.map_or(0, |a| a.value(k));
            if let Some(s) = p.source {
                if row_src != s {
                    continue;
                }
            } else {
                match fixed_source {
                    Some(s) if s == row_src => {}
                    Some(s) => {
                        let set = extra_sources.get_or_insert_with(|| {
                            let mut m = BTreeSet::new();
                            m.insert(s);
                            m
                        });
                        set.insert(row_src);
                        continue;
                    }
                    None => fixed_source = Some(row_src),
                }
            }
            let pf = str_batch_value(&pf_view, k, "peptidoform", p.scored, row_offset)?;
            if !pf.as_bytes().contains(&b'[') {
                continue;
            }
            let mut found: Option<(usize, Split)> = None;
            for (mi, name) in cfg.mods.iter().enumerate() {
                if let Some(delta) = mod_deltas[mi] {
                    if let Some(split) = hypotheses::split_with_delta_and_comp(
                        pf,
                        name,
                        delta,
                        &mut parsed,
                        &mut comp_buf,
                    ) {
                        found = Some((mi, split));
                        break;
                    }
                }
            }
            let Some((modi, split)) = found else {
                continue;
            };
            // Keep decoy rows (they compete in isomer_group_q and are localised if q <= q_max);
            // only avoid allocating `label: Vec<String>`.
            let decoy = str_batch_value(&label_view, k, "label", p.scored, row_offset)? != "target";
            let prot = str_batch_value(&prot_view, k, "protein", p.scored, row_offset)?;
            let bpid = bpid_arr.value(k);
            let q_val = if q_arr.is_null(k) {
                f64::NAN
            } else {
                q_arr.value(k)
            };
            let base = if q_val <= cfg.q_max {
                hypotheses::render(pf, &split, &cfg.mods[modi], &[])
            } else {
                String::new()
            };
            let comp_id = match comp_intern.get(comp_buf.as_slice()) {
                Some(&id) => id,
                None => {
                    let id = u32::try_from(comp_intern.len())
                        .context("localise: distinct modification compositions exceed u32::MAX")?;
                    comp_intern.insert(comp_buf.as_slice().into(), id);
                    id
                }
            };
            let next_g = group_ids.len() as u32;
            group_of.push(
                *group_ids
                    .entry((row_src, bpid, comp_id, decoy))
                    .or_insert(next_g),
            );
            let next_q = q_keys.len() as u32;
            qkey_of.push(*q_keys.entry((row_src, bpid, comp_id)).or_insert(next_q));
            let elution = match (elo_arr, ehi_arr) {
                (Some(lo), Some(hi)) => {
                    let a = if lo.is_null(k) { f64::NAN } else { lo.value(k) };
                    let b = if hi.is_null(k) { f64::NAN } else { hi.value(k) };
                    (a.is_finite() && b.is_finite() && a <= b).then_some((a, b))
                }
                _ => None,
            };
            rows.push(Row {
                idx: row_offset + k,
                candidate_id: cid_arr.value(k),
                source: row_src,
                pform: pf.to_string(),
                charge: charge_arr.value(k),
                decoy,
                protein: prot.to_string(),
                base_peptide_id: bpid,
                apex_rt: if apex_arr.is_null(k) {
                    f64::NAN
                } else {
                    apex_arr.value(k)
                },
                elution,
                score: if score_arr.is_null(k) {
                    f64::NAN
                } else {
                    score_arr.value(k)
                },
                run_psm_q: q_val,
                peak_rank: rank_arr.map_or(0, |a| a.value(k)),
                modi,
                split,
                base,
            });
        }
        row_offset += batch_len;
    }
    drop(comp_intern);
    drop(group_ids);
    drop(q_keys);
    drop(comp_buf);
    drop(parsed);
    if let Some(set) = extra_sources {
        bail!(
            "localise: {} holds {} sources; give --source (localisation reads one \
             run's spectra)",
            p.scored,
            set.len()
        );
    }
    let wanted_source = fixed_source.unwrap_or(0);

    // Candidate slots per modification: the residues of its residue rules and the N-terminus
    // where a terminal rule puts it, from the configured variable modifications; without any
    // rule for it (an imported library), the residues and the N-terminus the scored table
    // carries it on. A terminal rule's residue `*` is not a residue.
    let rules: Vec<ModRules> = cfg
        .mods
        .iter()
        .enumerate()
        .map(|(mi, name)| {
            let own: Vec<&ResidueMod> =
                p.variable_mods.iter().filter(|v| &v.name == name).collect();
            if own.is_empty() {
                let mut set: BTreeSet<u8> = BTreeSet::new();
                let mut n_term = false;
                for r in rows.iter().filter(|r| r.modi == mi) {
                    for &s in &r.split.sites {
                        match r.split.residue_at(s) {
                            Some(c) => {
                                set.insert(c);
                            }
                            None => n_term = true,
                        }
                    }
                }
                return ModRules {
                    residues: set.into_iter().collect(),
                    n_term: if n_term {
                        NTerm::ProteinStart
                    } else {
                        NTerm::No
                    },
                };
            }
            let residues: BTreeSet<u8> = own
                .iter()
                .filter(|v| v.position.is_anywhere())
                .filter_map(|v| u8::try_from(v.residue).ok())
                .map(|c| c.to_ascii_uppercase())
                .collect();
            let n_term = if own.iter().any(|v| v.position == ModPosition::PeptideNTerm) {
                NTerm::Any
            } else if own.iter().any(|v| v.position == ModPosition::ProteinNTerm) {
                NTerm::ProteinStart
            } else {
                NTerm::No
            };
            ModRules {
                residues: residues.into_iter().collect(),
                n_term,
            }
        })
        .collect();
    // The peptides (modification, base peptide) whose N-terminus a `ProteinStart`
    // modification may sit on.
    let mut n_term_peptides: BTreeSet<(usize, u32)> = rows
        .iter()
        .filter(|r| r.split.sites.contains(&r.split.n_term_slot()))
        .map(|r| (r.modi, r.base_peptide_id))
        .collect();
    if let Some(fasta) = p.fasta {
        if rules.iter().any(|m| m.n_term == NTerm::ProteinStart) {
            let fasta_map = {
                let mut guard = proteins.lock().unwrap_or_else(|e| e.into_inner());
                if guard.as_ref().is_none_or(|(path, _)| path != fasta) {
                    let map = Arc::new(
                        crate::stages::digest::read_fasta(fasta)
                            .with_context(|| format!("localise: reading {fasta}"))?
                            .into_iter()
                            .collect(),
                    );
                    *guard = Some((fasta.to_string(), map));
                }
                guard.as_ref().expect("populated above").1.clone()
            };
            for r in rows
                .iter()
                .filter(|r| !r.decoy && rules[r.modi].n_term == NTerm::ProteinStart)
            {
                let starts = r.protein.split(';').any(|acc| {
                    fasta_map.get(acc).is_some_and(|seq| {
                        starts_protein(seq.as_bytes(), &r.split.residues, p.n_term_met_excision)
                    })
                });
                if starts {
                    n_term_peptides.insert((r.modi, r.base_peptide_id));
                }
            }
        }
    }
    let n_term_ok = |r: &Row| match rules[r.modi].n_term {
        NTerm::No => false,
        NTerm::Any => true,
        NTerm::ProteinStart => n_term_peptides.contains(&(r.modi, r.base_peptide_id)),
    };
    let decoy_residue: Vec<Option<u8>> = rules
        .iter()
        .zip(&cfg.mods)
        .map(|(m, name)| {
            let d = cfg.decoy_residue.as_bytes().first().copied()?;
            if m.residues.contains(&d) {
                warn!(
                    modification = %name,
                    residue = %(d as char),
                    "localise: the decoy residue carries the modification in this table; no \
                     decoy placements for it"
                );
                return None;
            }
            Some(d)
        })
        .collect();
    // --- isomer groups and their picked target-decoy q ---
    // `group_of` and `qkey_of` were interned during the single streaming pass above.
    // One picked competition per localised modification: each is a modification-subset FDR
    // with its own targets and decoys, so a small class is not accepted on the decoys of a
    // large one. With one modification this is the single call it always was.
    let mut isomer_group_q = vec![1.0; rows.len()];
    for mi in 0..cfg.mods.len() {
        let of: Vec<usize> = (0..rows.len()).filter(|&r| rows[r].modi == mi).collect();
        let none = vec![false; of.len()];
        let q = crate::stages::rescore::grouped_q(
            &of.iter().map(|&r| qkey_of[r]).collect::<Vec<_>>(),
            &of.iter().map(|&r| rows[r].score).collect::<Vec<_>>(),
            &of.iter().map(|&r| rows[r].decoy).collect::<Vec<_>>(),
            &none,
            &none,
            crate::stages::rescore::QMode::Decoy,
            1.0,
        );
        for (&r, q) in of.iter().zip(q) {
            isomer_group_q[r] = q;
        }
    }
    drop(qkey_of);

    // --- the accepted rows of each group, charge and base form, ascending in apex ---
    // The base form (every other modification where it was identified) is in the key: two
    // rows that differ in where an unlocalised modification sits are different peptides to
    // the fragment ladder, and do not share one localisation.
    let mut by_gc: BTreeMap<(u32, i32, &str), Vec<usize>> = BTreeMap::new();
    for (r, row) in rows.iter().enumerate() {
        if row.run_psm_q <= cfg.q_max {
            by_gc
                .entry((group_of[r], row.charge, row.base.as_str()))
                .or_default()
                .push(r);
        }
    }
    for members in by_gc.values_mut() {
        members.sort_by(|&a, &b| {
            rows[a]
                .apex_rt
                .total_cmp(&rows[b].apex_rt)
                .then(rows[a].idx.cmp(&rows[b].idx))
        });
    }
    // The elution-bounds rule needs the bounds; a table without them is cut by tolerance.
    let peak_rule = match cfg.peak_rule {
        LocalisePeakRule::ElutionBounds if rows.iter().all(|r| r.elution.is_none()) => {
            if !rows.is_empty() {
                warn!(
                    scored = p.scored,
                    "localise: the scored table has no elution bounds; peaks are cut by \
                     localise.peak_rt_tol_s"
                );
            }
            LocalisePeakRule::ApexTolerance
        }
        r => r,
    };

    // The spectra: for the evidence, and for the valley test of the elution-bounds rule.
    let needs_valley = peak_rule == LocalisePeakRule::ElutionBounds
        && cfg.peak_valley_ratio > 0.0
        && by_gc.values().any(|m| m.len() > 1);
    let mut scan_meta: Option<ScanMeta> = None;
    let mut fallback_sp: Option<Spectra> = None;
    let mut valley_verdicts: HashMap<(usize, usize), bool> = HashMap::new();
    if needs_valley {
        match ScanMeta::try_load_sorted(p, &rows, cfg.q_max)? {
            Some(meta) => {
                valley_verdicts = evaluate_valleys_streaming(&meta, &rows, &by_gc, cfg)?;
                scan_meta = Some(meta);
            }
            None => {
                fallback_sp = Some(Spectra::load(p, &rows, cfg.q_max)?);
            }
        }
    }

    // --- peaks ---
    let mut peaks: Vec<Peak> = Vec::new();
    {
        let prow: Vec<peaks::PeakRow> = rows
            .iter()
            .map(|r| peaks::PeakRow {
                apex: r.apex_rt,
                bounds: r.elution,
            })
            .collect();
        for members in by_gc.values() {
            let mut valley = |a: usize, b: usize| -> bool {
                if let Some(sp) = &fallback_sp {
                    sp.valley(&rows[a], &rows[b], cfg)
                } else {
                    valley_verdicts.get(&(a, b)).copied().unwrap_or(false)
                }
            };
            for cut in peaks::cut(&prow, members, peak_rule, cfg.peak_rt_tol_s, &mut valley) {
                peaks.push(peak_of(&rows, cut));
            }
        }
    }
    drop(valley_verdicts);
    let mut peak_of_row: Vec<Option<u32>> = vec![None; rows.len()];
    for (pi, pk) in peaks.iter().enumerate() {
        for &r in &pk.rows {
            peak_of_row[r] = Some(pi as u32);
        }
    }

    // --- hypotheses per peak ---
    // The identified placement is always one: configured rules narrower than the library's
    // (an imported library, another configuration) would otherwise move its site.
    // Count-before-enumerate avoids wasting `real_hyps` when `with_decoys` fits in `cap`.
    let peak_hyp_results: Vec<Result<(PeakResult, Option<usize>)>> = peaks
        .par_iter()
        .map(|pk| {
            let r = &rows[pk.rep];
            let dec = decoy_residue[r.modi];
            let mut positions = hypotheses::candidate_positions(
                &r.split,
                &rules[r.modi].residues,
                dec,
                n_term_ok(r),
            );
            let own: Vec<usize> = r
                .split
                .sites
                .iter()
                .copied()
                .filter(|i| !positions.contains(i))
                .collect();
            let added_off_rule = if !own.is_empty() {
                positions.extend(own);
                positions.sort_unstable();
                Some(r.modi)
            } else {
                None
            };
            if let Some(&pos) = positions.last() {
                if pos > usize::from(u16::MAX) {
                    bail!("localise: slot index {pos} exceeds u16::MAX");
                }
            }
            let k = r.split.sites.len();
            let k_u16 = u16::try_from(k)
                .with_context(|| format!("localise: site count {k} exceeds u16::MAX"))?;
            // `max_hypotheses` bounds the real placements. The decoy residue adds none of
            // the peptide's own: counted in, a tri-phospho peptide with 8 candidate residues
            // (56 placements) and 4 alanines (220 with them) was not localised at 200.
            let real: Vec<usize> = positions
                .iter()
                .copied()
                .filter(|&i| !r.split.is_decoy_slot(i, dec))
                .collect();
            if hypotheses::count(real.len(), k) > cfg.max_hypotheses as u128 {
                let positions_u16 = positions.into_iter().map(|pos| pos as u16).collect();
                return Ok((
                    PeakResult {
                        status: status::TOO_MANY,
                        positions: positions_u16,
                        ..Default::default()
                    },
                    added_off_rule,
                ));
            }
            let cap = cfg.max_hypotheses.saturating_mul(DECOY_HYPOTHESES_FACTOR);
            let (chosen_pos, (hyps_flat, n_hyps)) = if real.len() < positions.len()
                && hypotheses::count(positions.len(), k) <= cap as u128
            {
                let h =
                    hypotheses::enumerate_flat(&positions, k, cap).expect("count checked above");
                (positions, h)
            } else {
                let h = hypotheses::enumerate_flat(&real, k, cfg.max_hypotheses)
                    .expect("count checked above");
                (real, h)
            };
            let on_decoy: Vec<bool> = if k == 0 {
                vec![false; n_hyps]
            } else {
                hyps_flat
                    .chunks_exact(k)
                    .map(|h| h.iter().any(|&i| r.split.is_decoy_slot(i as usize, dec)))
                    .collect()
            };
            let n_real = on_decoy.iter().filter(|&&d| !d).count();
            let positions_u16 = chosen_pos.into_iter().map(|pos| pos as u16).collect();
            Ok((
                PeakResult {
                    status: "",
                    hyps_flat,
                    k: k_u16,
                    on_decoy,
                    positions: positions_u16,
                    n_real,
                    ..Default::default()
                },
                added_off_rule,
            ))
        })
        .collect();
    let mut off_rule = vec![0usize; cfg.mods.len()];
    let mut results: Vec<PeakResult> = Vec::with_capacity(peak_hyp_results.len());
    for item in peak_hyp_results {
        let (res, added) = item?;
        if let Some(mi) = added {
            off_rule[mi] += 1;
        }
        results.push(res);
    }
    for (name, &n) in cfg.mods.iter().zip(&off_rule).filter(|x| *x.1 > 0) {
        warn!(
            modification = %name,
            peaks = n,
            "localise: identified sites outside the configured rules of this modification \
             are added to their peaks' candidate slots"
        );
    }
    // Peaks whose placement is fixed by the sequence need no evidence.
    for (pi, res) in results.iter_mut().enumerate() {
        if res.status.is_empty() && res.n_real <= 1 {
            let rep = &rows[peaks[pi].rep];
            res.status = status::UNAMBIGUOUS;
            let real = res.on_decoy.iter().position(|&d| !d);
            let mut sp = vec![0.0; rep.split.n_slots()];
            let mut post = vec![0.0; res.n_hyps()];
            if let Some(h) = real {
                post[h] = 1.0;
                for &i in res.hyp_slice(h) {
                    sp[i as usize] = 1.0;
                }
                res.min_site_prob = Some(1.0);
            }
            res.best = real;
            res.post = post;
            res.site_prob = sp;
        }
    }

    // --- evidence from the spectra ---
    let need: Vec<usize> = (0..peaks.len())
        .filter(|&pi| results[pi].status.is_empty())
        .collect();
    let mut global_d = [0.5; N_CLASSES];
    let mut global_f = [0.5; N_CLASSES];
    let mut tol_used = p.fallback_tol_ppm;
    if !need.is_empty() {
        if scan_meta.is_none() && fallback_sp.is_none() {
            match ScanMeta::try_load_sorted(p, &rows, cfg.q_max)? {
                Some(meta) => scan_meta = Some(meta),
                None => fallback_sp = Some(Spectra::load(p, &rows, cfg.q_max)?),
            }
        }
        let evidence = if let Some(meta) = &scan_meta {
            tol_used = meta.tol;
            collect_evidence_streaming(meta, &rows, &peaks, &results, &need, cfg)?
        } else {
            let sp = fallback_sp.as_ref().expect("loaded above");
            tol_used = sp.tol;
            collect_evidence_fallback(sp, &rows, &peaks, &results, &need, cfg)
        };
        // Populate peak apex 1/K0 and free spectra/metadata before global rates & scoring.
        if let Some(meta) = scan_meta.take() {
            for pk in peaks.iter_mut() {
                pk.im = meta.known_im(&rows[pk.rep]);
            }
        } else if let Some(sp) = fallback_sp.take() {
            for pk in peaks.iter_mut() {
                pk.im = sp.known_im(&rows[pk.rep]);
            }
        }
        // Run-wide rates from the target peaks, summed in peak order.
        let (mut cd, mut cf) = (Counts::default(), Counts::default());
        for (k, &pi) in need.iter().enumerate() {
            if let (Some(ev), false) = (&evidence[k], rows[peaks[pi].rep].decoy) {
                cd.merge(&ev.common);
                cf.merge(&ev.impossible);
            }
        }
        global_d = cd.laplace();
        global_f = cf.laplace();
        let scored: Vec<ScoredOutcome> = need
            .par_iter()
            .zip(evidence.into_par_iter())
            .map(|(&pi, ev)| {
                let Some(ev) = ev else {
                    return ScoredOutcome {
                        ll: Vec::new(),
                        n_sdi: 0,
                        n_sdi_observed: 0,
                        n_common: 0,
                        n_common_observed: 0,
                        status: status::NO_SPECTRA,
                    };
                };
                let d = ev.common.shrunk(&global_d, cfg.prior_strength);
                let f = ev.impossible.shrunk(&global_f, cfg.prior_strength);
                let ll =
                    model::loglik_bits(results[pi].n_hyps(), &ev.sdi_meta, &ev.sdi_bits, &d, &f);
                ScoredOutcome {
                    ll,
                    n_sdi: ev.sdi_meta.len() as u32,
                    n_sdi_observed: ev.n_sdi_observed,
                    n_common: ev.common.total.iter().sum::<u64>() as u32,
                    n_common_observed: ev.common.present.iter().sum::<u64>() as u32,
                    status: status::SCORED,
                }
            })
            .collect();
        for (&pi, out) in need.iter().zip(scored) {
            let res = &mut results[pi];
            res.ll = out.ll;
            res.n_sdi = out.n_sdi;
            res.n_sdi_observed = out.n_sdi_observed;
            res.n_common = out.n_common;
            res.n_common_observed = out.n_common_observed;
            res.status = out.status;
        }
    } else if let Some(meta) = scan_meta.take() {
        for pk in peaks.iter_mut() {
            pk.im = meta.known_im(&rows[pk.rep]);
        }
    } else if let Some(sp) = fallback_sp.take() {
        for pk in peaks.iter_mut() {
            pk.im = sp.known_im(&rows[pk.rep]);
        }
    }

    // The target peaks with a real choice, and their wrong-real to decoy placement ratio.
    let flr_rows = choice_peaks(&rows, &peaks, &results);
    let ratio = placement_ratio(flr_rows.iter().map(|&pi| results[pi].error_shares()));
    Ok(RunAnalysis {
        source: wanted_source,
        rows,
        group_of,
        isomer_group_q,
        peaks,
        peak_of_row,
        results,
        rules,
        peak_rule,
        global_d,
        global_f,
        tol_used,
        ratio,
        flr_rows,
        analyse_ms: t0.elapsed().as_millis(),
    })
}

/// The target peaks with a real choice of site (two or more placements off the decoy
/// residue) that the evidence scored: the population of the false localisation rates and of
/// the temperature fit.
fn choice_peaks(rows: &[Row], peaks: &[Peak], results: &[PeakResult]) -> Vec<usize> {
    (0..peaks.len())
        .filter(|&pi| {
            let res = &results[pi];
            !rows[peaks[pi].rep].decoy
                && res.n_real >= 2
                && matches!(
                    res.status,
                    status::SCORED | status::LOCALISED | status::AMBIGUOUS | status::DECOY_RESIDUE
                )
        })
        .collect()
}

/// The scans at an apex and the 1/K0 band (centre, half-width) of its evidence.
type ApexSelection = (Vec<usize>, Option<(f64, f64)>);

/// Load accepted-only `(candidate_id, peak_rank) -> apex_im` from `psms_extracted.parquet`.
/// Keeps the last finite value per key (exact parity with whole-column `.collect()`).
fn load_apex_im(path: &str, rows: &[Row], q_max: f64) -> Result<HashMap<(u32, i32), f64>> {
    let wanted: HashSet<(u32, i32)> = rows
        .iter()
        .filter(|r| r.run_psm_q <= q_max)
        .map(|r| (r.candidate_id, r.peak_rank))
        .collect();
    if wanted.is_empty() {
        return Ok(HashMap::new());
    }
    let e = TableFile::open(path)?;
    if !e.has_column("apex_im") {
        return Ok(HashMap::new());
    }
    let has_rank = e.has_column("peak_rank");
    let mut cols = vec!["candidate_id", "apex_im"];
    if has_rank {
        cols.push("peak_rank");
    }
    let mut out = HashMap::with_capacity(wanted.len());
    let mut row_offset = 0usize;
    e.for_each_batch(Some(&cols), WRITE_TABLE_CHUNK_ROWS, |batch| {
        let schema = batch.schema();
        let cid_col = batch.column(schema.index_of("candidate_id")?);
        let cid_arr = cid_col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32 in {path}"))?;
        let rank_arr = if has_rank {
            let col = batch.column(schema.index_of("peak_rank")?);
            let a = col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'peak_rank' is not i32 in {path}"))?;
            require_no_nulls(col.as_ref(), "peak_rank", path, row_offset)?;
            Some(a)
        } else {
            None
        };
        let im_arr = batch
            .column(schema.index_of("apex_im")?)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'apex_im' is not f64 in {path}"))?;
        require_no_nulls(cid_col.as_ref(), "candidate_id", path, row_offset)?;
        for k in 0..batch.num_rows() {
            if im_arr.is_null(k) {
                continue;
            }
            let v = im_arr.value(k);
            if !v.is_finite() {
                continue;
            }
            let key = (cid_arr.value(k), rank_arr.map_or(0, |a| a.value(k)));
            if wanted.contains(&key) {
                out.insert(key, v);
            }
        }
        row_offset += batch.num_rows();
        Ok(())
    })?;
    Ok(out)
}

/// Exact recorded fragment m/z range from Parquet `mz` row-group float stats when complete
/// and finite; falls back to streaming only `"mz"` for statless or non-finite files.
fn mz_range_from_stats_or_scan(t: &TableFile) -> Result<Option<(f64, f64)>> {
    if t.nrows == 0 {
        return Ok(None);
    }
    if let Ok(stats) = t.row_group_list_stats("mz") {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut any_peak = false;
        let mut all_exact = true;
        for s in &stats {
            if s.non_null_est() == 0 && s.null_count.is_some() {
                continue;
            }
            match (s.min_f32, s.max_f32) {
                (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a <= b => {
                    any_peak = true;
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
                _ => {
                    all_exact = false;
                    break;
                }
            }
        }
        if all_exact {
            return Ok(any_peak.then_some((lo as f64, hi as f64)));
        }
    }
    let batch_rows = crate::spectra::table_batch_rows(t);
    let mut acc: Option<(f64, f64)> = None;
    t.for_each_batch(Some(&["mz"]), batch_rows, |batch| {
        let mza = crate::spectra::list_col(batch, "mz")?;
        for k in 0..mza.len() {
            let mf = mza.row_slice(k, "mz")?;
            if let (Some(&first), Some(&last)) = (mf.first(), mf.last()) {
                let cur = (first as f64, last as f64);
                acc = Some(match acc {
                    None => cur,
                    Some((a, b)) => (a.min(cur.0), b.max(cur.1)),
                });
            }
        }
        Ok(())
    })?;
    Ok(acc)
}

/// Scalar-only MS2 metadata plus open `TableFile` handle for streaming selected peak lists.
struct ScanMeta {
    table: TableFile,
    rt_seconds: Vec<f64>,
    index: xic::ScanIndex,
    has_im: bool,
    mass: crate::masscal::MassOffset,
    tol: f64,
    apex_im: HashMap<(u32, i32), f64>,
    mz_range: Option<(f64, f64)>,
}

impl ScanMeta {
    /// Returns `Ok(None)` when `rt_seconds` is not non-decreasing, signalling the caller to
    /// fall back to [`Spectra::load`].
    fn try_load_sorted(p: &LocaliseParams, rows: &[Row], q_max: f64) -> Result<Option<ScanMeta>> {
        let table = TableFile::open(p.spectra_ms2)
            .with_context(|| format!("localise: loading {}", p.spectra_ms2))?;
        crate::spectra::refuse_thinned(&table)?;
        let rt_seconds = table.f64("rt_seconds")?;
        let is_rt_sorted = rt_seconds
            .windows(2)
            .all(|w| w[0].total_cmp(&w[1]) != std::cmp::Ordering::Greater);
        if !is_rt_sorted {
            return Ok(None);
        }
        let has_im = table.has_column("im") && table.nrows > 0;
        let wlo = table.f64("window_lower")?;
        let whi = table.f64("window_upper")?;
        let wtarget = table.f64("window_target")?;
        let wim_lo = if table.has_column("window_im_lower") {
            table.opt_f32("window_im_lower")?
        } else {
            vec![None; table.nrows]
        };
        let wim_hi = if table.has_column("window_im_upper") {
            table.opt_f32("window_im_upper")?
        } else {
            vec![None; table.nrows]
        };
        type WinKey = (u64, u64, u32, u32, u64, bool, bool);
        let mut win_map: HashMap<WinKey, u32> = HashMap::new();
        let mut windows: Vec<IsolationWindow> = Vec::new();
        let mut window_id: Vec<u32> = Vec::with_capacity(rt_seconds.len());
        for i in 0..rt_seconds.len() {
            let w = IsolationWindow {
                target_mz: wtarget[i],
                lower_mz: wlo[i],
                upper_mz: whi[i],
                im_lower: wim_lo[i],
                im_upper: wim_hi[i],
            };
            let key = (
                w.lower_mz.to_bits(),
                w.upper_mz.to_bits(),
                w.im_lower.map_or(u32::MAX, f32::to_bits),
                w.im_upper.map_or(u32::MAX, f32::to_bits),
                w.target_mz.to_bits(),
                w.im_lower.is_none(),
                w.im_upper.is_none(),
            );
            let id = match win_map.get(&key) {
                Some(&id) => id,
                None => {
                    let id = windows.len() as u32;
                    windows.push(w);
                    win_map.insert(key, id);
                    id
                }
            };
            window_id.push(id);
        }
        drop(win_map);
        drop(wlo);
        drop(whi);
        drop(wtarget);
        drop(wim_lo);
        drop(wim_hi);
        let index =
            xic::ScanIndex::from_meta(rt_seconds.len(), |i| &windows[window_id[i] as usize]);
        drop(windows);
        drop(window_id);
        let (mass, tol) = crate::masscal::read_mass_cal(p.mass_cal, p.fallback_tol_ppm)?;
        let apex_im = match (has_im, p.psms_extracted) {
            (true, Some(path)) if std::path::Path::new(path).exists() => {
                load_apex_im(path, rows, q_max)?
            }
            _ => HashMap::new(),
        };
        let mz_range = mz_range_from_stats_or_scan(&table)?;
        Ok(Some(ScanMeta {
            table,
            rt_seconds,
            index,
            has_im,
            mass,
            tol,
            apex_im,
            mz_range,
        }))
    }

    fn known_im(&self, r: &Row) -> Option<f64> {
        if self.has_im {
            self.apex_im.get(&(r.candidate_id, r.peak_rank)).copied()
        } else {
            None
        }
    }
}

struct RawScan {
    mz: Vec<f32>,
    intensity: Vec<f32>,
    im: Option<Vec<f32>>,
}

fn rle_needed(needed: &[bool]) -> Vec<(usize, bool)> {
    let mut runs: Vec<(usize, bool)> = Vec::new();
    for &flag in needed {
        match runs.last_mut() {
            Some(last) if last.1 == flag => last.0 += 1,
            _ => runs.push((1, flag)),
        }
    }
    runs
}

fn open_needed_ms2(
    t: &TableFile,
    has_im: bool,
    needed: &[bool],
) -> Result<(mumdia_io::table::BatchReader, Vec<usize>)> {
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let batch_rows = crate::spectra::table_batch_rows(t);
    let runs = rle_needed(needed);
    let needed_scans: Vec<usize> = needed
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| f.then_some(i))
        .collect();
    let reader = t.scan_selected(Some(lists), batch_rows, &runs, &ScanOptions::default())?;
    Ok((reader, needed_scans))
}

fn pack_evidence(
    set: &ions::IonSet,
    n_hyp: usize,
    mz_range: Option<(f64, f64)>,
    mass: &crate::masscal::MassOffset,
    tol: f64,
    mut is_present: impl FnMut((f64, f64)) -> bool,
) -> Evidence {
    let words = n_hyp.div_ceil(64);
    let mut ev = Evidence {
        common: Counts::default(),
        impossible: Counts::default(),
        sdi_meta: Vec::new(),
        sdi_bits: Vec::new(),
        n_sdi_observed: 0,
    };
    // An ion outside the m/z range the run recorded cannot be present whatever the placement.
    for (j, ion) in set.ions.iter().enumerate() {
        let bounds = xic::mz_bounds(ion.mz, mass, tol);
        if let Some((lo, hi)) = mz_range {
            if !(bounds.1 >= lo && bounds.0 <= hi) {
                continue;
            }
        }
        let here = is_present(bounds);
        if set.is_common(j) {
            ev.common.add(ion.class, here);
        } else {
            debug_assert!(ion.class < N_CLASSES);
            ev.sdi_meta.push(((ion.class as u8) << 1) | u8::from(here));
            ev.n_sdi_observed += u32::from(here);
            let base = ev.sdi_bits.len();
            ev.sdi_bits.resize(base + words, 0u64);
            let row = &mut ev.sdi_bits[base..base + words];
            for (h, &m) in ion.member.iter().enumerate() {
                if m {
                    row[h >> 6] |= 1u64 << (h & 63);
                }
            }
        }
    }
    for &(mz, class) in &set.impossible {
        let bounds = xic::mz_bounds(mz, mass, tol);
        if let Some((lo, hi)) = mz_range {
            if !(bounds.1 >= lo && bounds.0 <= hi) {
                continue;
            }
        }
        ev.impossible.add(class, is_present(bounds));
    }
    ev
}

/// Pass 1 incremental valley evaluation: streams only needed scans once and retains zero peaks.
fn evaluate_valleys_streaming(
    meta: &ScanMeta,
    rows: &[Row],
    by_gc: &BTreeMap<(u32, i32, &str), Vec<usize>>,
    cfg: &LocaliseConfig,
) -> Result<HashMap<(usize, usize), bool>> {
    struct ValleyQuery {
        a: usize,
        b: usize,
        shared_bounds: Vec<(f64, f64)>,
        sel: Vec<usize>,
        band: Option<(f64, f64)>,
        trace: Vec<f64>,
    }
    let mut verdicts: HashMap<(usize, usize), bool> = HashMap::new();
    let mut queries: Vec<ValleyQuery> = Vec::new();
    let mut by_scan: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut needed = vec![false; meta.rt_seconds.len()];
    for members in by_gc.values() {
        for pair in members.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let overlap = match (rows[a].elution, rows[b].elution) {
                (Some((alo, ahi)), Some((blo, bhi))) => {
                    (alo <= rows[b].apex_rt && rows[b].apex_rt <= ahi)
                        || (blo <= rows[a].apex_rt && rows[a].apex_rt <= bhi)
                }
                _ => rows[b].apex_rt - rows[a].apex_rt <= cfg.peak_rt_tol_s,
            };
            if !overlap {
                continue;
            }
            let (im_a, im_b) = (meta.known_im(&rows[a]), meta.known_im(&rows[b]));
            if im_apart(im_a, im_b, cfg.im_half_width) {
                verdicts.insert((a, b), true);
                continue;
            }
            if rows[a].split.sites.len() != rows[b].split.sites.len() {
                continue;
            }
            let zmax = if rows[a].charge >= 3 { 2 } else { 1 };
            let hyps = vec![rows[a].split.sites.clone(), rows[b].split.sites.clone()];
            let set = ions::build(&rows[a].split, &hyps, zmax);
            let shared_bounds: Vec<(f64, f64)> = (0..set.ions.len())
                .filter(|&j| set.is_common(j))
                .map(|j| xic::mz_bounds(set.ions[j].mz, &meta.mass, meta.tol))
                .collect();
            if shared_bounds.is_empty() {
                continue;
            }
            let prec_mz = parse_peptidoform(hypotheses::bare(&rows[a].pform))
                .map(|pp| pp.precursor_mz(rows[a].charge))
                .unwrap_or(f64::NAN);
            let im = im_a.or(im_b);
            let sel = meta.index.window_scans_by_rt(
                &meta.rt_seconds,
                prec_mz,
                im,
                rows[a].apex_rt,
                rows[b].apex_rt,
            );
            if sel.len() < 3 {
                continue;
            }
            let qid = queries.len();
            for (pos, &si) in sel.iter().enumerate() {
                by_scan.entry(si).or_default().push((qid, pos));
                needed[si] = true;
            }
            let trace = vec![0.0f64; sel.len()];
            queries.push(ValleyQuery {
                a,
                b,
                shared_bounds,
                sel,
                band: im.map(|c| (c, cfg.im_half_width)),
                trace,
            });
        }
    }
    if !queries.is_empty() {
        let (reader, needed_scans) = open_needed_ms2(&meta.table, meta.has_im, &needed)?;
        let mut scan_cur = 0usize;
        for batch in reader {
            let batch = batch?;
            let mza = crate::spectra::list_col(&batch, "mz")?;
            let ina = crate::spectra::list_col(&batch, "intensity")?;
            let ima = if meta.has_im {
                Some(crate::spectra::list_col(&batch, "im")?)
            } else {
                None
            };
            for k in 0..mza.len() {
                let si = needed_scans[scan_cur];
                scan_cur += 1;
                let mf = mza.row_slice(k, "mz")?;
                let iff = ina.row_slice(k, "intensity")?;
                let n = mf.len().min(iff.len());
                let (mf, iff) = (&mf[..n], &iff[..n]);
                let im_slice = match &ima {
                    Some(a) => {
                        let v = a.row_slice(k, "im")?;
                        if v.len() < n {
                            bail!("scan row {si}: {} 1/K0 values for {n} peaks", v.len());
                        }
                        Some(&v[..n])
                    }
                    None => None,
                };
                if let Some(refs) = by_scan.get(&si) {
                    for &(qid, pos) in refs {
                        let q = &mut queries[qid];
                        q.trace[pos] = q
                            .shared_bounds
                            .iter()
                            .map(|&b| xic::intensity_scan(mf, iff, im_slice, b, q.band))
                            .sum();
                    }
                }
            }
        }
        debug_assert_eq!(scan_cur, needed_scans.len());
        for q in queries {
            let rts: Vec<f64> = q.sel.iter().map(|&si| meta.rt_seconds[si]).collect();
            let v = xic::has_valley(
                &q.trace,
                &rts,
                rows[q.a].apex_rt,
                rows[q.b].apex_rt,
                cfg.peak_valley_ratio,
            );
            verdicts.insert((q.a, q.b), v);
        }
    }
    Ok(verdicts)
}

/// Pass 2 bounded sliding-window evidence extraction: keeps only active scans in memory.
fn collect_evidence_streaming(
    meta: &ScanMeta,
    rows: &[Row],
    peaks: &[Peak],
    results: &[PeakResult],
    need: &[usize],
    cfg: &LocaliseConfig,
) -> Result<Vec<Option<Evidence>>> {
    let sels: Vec<Vec<usize>> = need
        .par_iter()
        .map(|&pi| {
            let r = &rows[peaks[pi].rep];
            let prec_mz = parse_peptidoform(hypotheses::bare(&r.pform))
                .map(|pp| pp.precursor_mz(r.charge))
                .unwrap_or(f64::NAN);
            let known_im = meta.known_im(r);
            meta.index.apex_scans_by_rt(
                &meta.rt_seconds,
                prec_mz,
                r.apex_rt,
                known_im,
                cfg.apex_scans,
            )
        })
        .collect();
    let mut evidence: Vec<Option<Evidence>> = (0..need.len()).map(|_| None).collect();
    let n_scans = meta.rt_seconds.len();
    let mut remaining_refs = vec![0usize; n_scans];
    let mut sorted_peaks: Vec<(usize, usize)> = Vec::new();
    for (k, sel) in sels.iter().enumerate() {
        let Some(&max_si) = sel.iter().max() else {
            continue;
        };
        for &si in sel {
            remaining_refs[si] += 1;
        }
        sorted_peaks.push((max_si, k));
    }
    if sorted_peaks.is_empty() {
        return Ok(evidence);
    }
    sorted_peaks.sort_unstable();
    let needed: Vec<bool> = remaining_refs.iter().map(|&c| c > 0).collect();
    let (reader, needed_scans) = open_needed_ms2(&meta.table, meta.has_im, &needed)?;
    let mut live_scans: HashMap<usize, RawScan> = HashMap::new();
    let mut scan_cur = 0usize;
    let mut ready_cur = 0usize;
    let mut ready: Vec<usize> = Vec::new();
    for batch in reader {
        let last_si = {
            let batch = batch?;
            let mza = crate::spectra::list_col(&batch, "mz")?;
            let ina = crate::spectra::list_col(&batch, "intensity")?;
            let ima = if meta.has_im {
                Some(crate::spectra::list_col(&batch, "im")?)
            } else {
                None
            };
            if batch.num_rows() == 0 {
                continue;
            }
            for k in 0..mza.len() {
                let si = needed_scans[scan_cur];
                scan_cur += 1;
                let mf = mza.row_slice(k, "mz")?;
                let iff = ina.row_slice(k, "intensity")?;
                let n = mf.len().min(iff.len());
                let im = match &ima {
                    Some(a) => {
                        let v = a.row_slice(k, "im")?;
                        if v.len() < n {
                            bail!("scan row {si}: {} 1/K0 values for {n} peaks", v.len());
                        }
                        Some(v[..n].to_vec())
                    }
                    None => None,
                };
                live_scans.insert(
                    si,
                    RawScan {
                        mz: mf[..n].to_vec(),
                        intensity: iff[..n].to_vec(),
                        im,
                    },
                );
            }
            needed_scans[scan_cur - 1]
        };
        ready.clear();
        while ready_cur < sorted_peaks.len() && sorted_peaks[ready_cur].0 <= last_si {
            ready.push(sorted_peaks[ready_cur].1);
            ready_cur += 1;
        }
        if !ready.is_empty() {
            let batch_ev: Vec<(usize, Evidence)> = ready
                .par_iter()
                .map(|&k| {
                    let pi = need[k];
                    let r = &rows[peaks[pi].rep];
                    let res = &results[pi];
                    let zmax = if r.charge >= 3 { 2 } else { 1 };
                    let set = ions::build_flat(&r.split, &res.hyps_flat, res.k as usize, zmax);
                    let sel = &sels[k];
                    let known_im = meta.known_im(r);
                    let band = if meta.has_im {
                        let im = known_im.or_else(|| {
                            let common: Vec<f64> = (0..set.ions.len())
                                .filter(|&j| set.is_common(j))
                                .map(|j| set.ions[j].mz)
                                .collect();
                            let iter = sel.iter().map(|si| {
                                let s = &live_scans[si];
                                (s.mz.as_slice(), s.intensity.as_slice(), s.im.as_deref())
                            });
                            xic::apex_im_of_scans(iter, &common, &meta.mass, meta.tol)
                        });
                        im.map(|c| (c, cfg.im_half_width))
                    } else {
                        None
                    };
                    let ev = pack_evidence(
                        &set,
                        res.n_hyps(),
                        meta.mz_range,
                        &meta.mass,
                        meta.tol,
                        |bounds| {
                            sel.iter().any(|si| {
                                let s = &live_scans[si];
                                xic::present_scan(
                                    &s.mz,
                                    &s.intensity,
                                    s.im.as_deref(),
                                    bounds,
                                    band,
                                )
                            })
                        },
                    );
                    (k, ev)
                })
                .collect();
            for (k, ev) in batch_ev {
                evidence[k] = Some(ev);
            }
            for &k in &ready {
                for &si in &sels[k] {
                    remaining_refs[si] -= 1;
                    if remaining_refs[si] == 0 {
                        live_scans.remove(&si);
                    }
                }
            }
        }
    }
    debug_assert_eq!(scan_cur, needed_scans.len());
    debug_assert_eq!(ready_cur, sorted_peaks.len());
    debug_assert!(live_scans.is_empty());
    Ok(evidence)
}

fn collect_evidence_fallback(
    sp: &Spectra,
    rows: &[Row],
    peaks: &[Peak],
    results: &[PeakResult],
    need: &[usize],
    cfg: &LocaliseConfig,
) -> Vec<Option<Evidence>> {
    need.par_iter()
        .map(|&pi| {
            let r = &rows[peaks[pi].rep];
            let res = &results[pi];
            let zmax = if r.charge >= 3 { 2 } else { 1 };
            let set = ions::build_flat(&r.split, &res.hyps_flat, res.k as usize, zmax);
            let (sel, band) = sp.apex_selection(r, &set, cfg)?;
            Some(pack_evidence(
                &set,
                res.n_hyps(),
                sp.mz_range,
                &sp.mass,
                sp.tol,
                |bounds| xic::present_bounds(&sp.scans, &sel, bounds, band),
            ))
        })
        .collect()
}

/// The run's spectra, kept in memory only as the rare fallback for unsorted `spectra_ms2`.
struct Spectra {
    scans: Vec<Ms2Scan>,
    index: xic::ScanIndex,
    has_im: bool,
    mass: crate::masscal::MassOffset,
    tol: f64,
    /// Apex 1/K0 per `(candidate_id, peak_rank)` from `psms_extracted`.
    apex_im: HashMap<(u32, i32), f64>,
    /// The lowest and highest peak m/z of the run's MS2 scans; `None` without a peak.
    mz_range: Option<(f64, f64)>,
}

impl Spectra {
    fn load(p: &LocaliseParams, rows: &[Row], q_max: f64) -> Result<Spectra> {
        let scans = crate::spectra::load_ms2(p.spectra_ms2)
            .with_context(|| format!("localise: loading {}", p.spectra_ms2))?;
        let has_im = scans.iter().any(|s| s.im.is_some());
        let index = xic::ScanIndex::new(&scans);
        let (mass, tol) = crate::masscal::read_mass_cal(p.mass_cal, p.fallback_tol_ppm)?;
        let apex_im = match (has_im, p.psms_extracted) {
            (true, Some(path)) if std::path::Path::new(path).exists() => {
                load_apex_im(path, rows, q_max)?
            }
            _ => HashMap::new(),
        };
        let mz_range = xic::mz_range(&scans);
        Ok(Spectra {
            scans,
            index,
            has_im,
            mass,
            tol,
            apex_im,
            mz_range,
        })
    }

    /// The row's apex 1/K0 from `psms_extracted`, on spectra with ion mobility.
    fn known_im(&self, r: &Row) -> Option<f64> {
        if self.has_im {
            self.apex_im.get(&(r.candidate_id, r.peak_rank)).copied()
        } else {
            None
        }
    }

    /// The scans at the apex of row `r` and the 1/K0 band of its evidence; `None` when no
    /// scan holds it.
    fn apex_selection(
        &self,
        r: &Row,
        set: &ions::IonSet,
        cfg: &LocaliseConfig,
    ) -> Option<ApexSelection> {
        let prec_mz = parse_peptidoform(hypotheses::bare(&r.pform))
            .map(|pp| pp.precursor_mz(r.charge))
            .unwrap_or(f64::NAN);
        let known_im = self.known_im(r);
        let sel = self
            .index
            .apex_scans(&self.scans, prec_mz, r.apex_rt, known_im, cfg.apex_scans);
        if sel.is_empty() {
            return None;
        }
        let im = if self.has_im {
            known_im.or_else(|| {
                let common: Vec<f64> = (0..set.ions.len())
                    .filter(|&j| set.is_common(j))
                    .map(|j| set.ions[j].mz)
                    .collect();
                xic::apex_im_of(&self.scans, &sel, &common, &self.mass, self.tol)
            })
        } else {
            None
        };
        Some((sel, im.map(|c| (c, cfg.im_half_width))))
    }

    /// Whether rows `a` and `b` (apex `a` first) are two peaks: their apex 1/K0, where both
    /// are known, lie further apart than the evidence band (`localise.im_half_width`), or the
    /// summed profile of the fragments they share has a valley between their apexes
    /// (`localise.peak_valley_ratio`). The profile is read in the band of one of them, so
    /// without the first test an isomer separated in ion mobility alone left no valley and
    /// was merged into the other's peak.
    fn valley(&self, a: &Row, b: &Row, cfg: &LocaliseConfig) -> bool {
        let (im_a, im_b) = (self.known_im(a), self.known_im(b));
        if im_apart(im_a, im_b, cfg.im_half_width) {
            return true;
        }
        let zmax = if a.charge >= 3 { 2 } else { 1 };
        let hyps = vec![a.split.sites.clone(), b.split.sites.clone()];
        if hyps[0].len() != hyps[1].len() {
            return false;
        }
        let set = ions::build(&a.split, &hyps, zmax);
        let shared: Vec<f64> = (0..set.ions.len())
            .filter(|&j| set.is_common(j))
            .map(|j| set.ions[j].mz)
            .collect();
        if shared.is_empty() {
            return false;
        }
        let prec_mz = parse_peptidoform(hypotheses::bare(&a.pform))
            .map(|pp| pp.precursor_mz(a.charge))
            .unwrap_or(f64::NAN);
        let im = im_a.or(im_b);
        let sel = self
            .index
            .window_scans(&self.scans, prec_mz, im, a.apex_rt, b.apex_rt);
        let band = im.map(|c| (c, cfg.im_half_width));
        let trace: Vec<f64> = sel
            .iter()
            .map(|&i| {
                shared
                    .iter()
                    .map(|&mz| xic::intensity(&self.scans, i, mz, &self.mass, self.tol, band))
                    .sum()
            })
            .collect();
        let rts: Vec<f64> = sel.iter().map(|&i| self.scans[i].rt_seconds).collect();
        xic::has_valley(&trace, &rts, a.apex_rt, b.apex_rt, cfg.peak_valley_ratio)
    }
}

/// The posterior at `temperature` of every peak scored on its evidence, its call, and the
/// false localisation rates.
fn finish(a: &mut RunAnalysis, cfg: &LocaliseConfig, temperature: f64) {
    for pi in 0..a.peaks.len() {
        if a.results[pi].ll.is_empty() {
            continue;
        }
        let n_slots = a.rows[a.peaks[pi].rep].split.n_slots();
        let res = &mut a.results[pi];
        let c = model::call_flat(
            &res.ll,
            &res.hyps_flat,
            res.k as usize,
            n_slots,
            temperature,
        );
        res.delta_loglik = Some(model::delta_loglik(&res.ll, c.best));
        res.status = call_status(res.on_decoy[c.best], c.min_site_prob, cfg.threshold);
        res.best = Some(c.best);
        res.min_site_prob = Some(c.min_site_prob);
        res.post = c.post;
        res.site_prob = c.site_prob;
    }
    a.flr_rows = choice_peaks(&a.rows, &a.peaks, &a.results);
    let flr = flr_of(
        a.flr_rows.iter().map(|&pi| {
            let r = &a.results[pi];
            (r.min_site_prob, r.best_posterior(), r.status)
        }),
        a.ratio,
    );
    for (k, &pi) in a.flr_rows.iter().enumerate() {
        a.results[pi].flr_model = Some(flr[k].0);
        a.results[pi].flr_decoy = flr[k].1;
    }
}

fn push_slot_label(out: &mut String, s: &Split, slot: usize) {
    match s.residue_at(slot) {
        Some(r) => {
            out.push(r as char);
            let _ = write!(out, "{}", slot + 1);
        }
        None => out.push_str(hypotheses::N_TERM_LABEL),
    }
}

/// The placements of a peak in `hypothesis_sites`: each placement's slot labels joined by
/// `,`, the placements by `;`, in hypothesis order.
#[cfg(test)]
pub(crate) fn hypothesis_text(s: &Split, hyps: &[Vec<usize>]) -> String {
    let cap = hyps.iter().map(|h| h.len() * 4 + 1).sum();
    let mut out = String::with_capacity(cap);
    for (hi, h) in hyps.iter().enumerate() {
        if hi > 0 {
            out.push(';');
        }
        for (si, &slot) in h.iter().enumerate() {
            if si > 0 {
                out.push(',');
            }
            push_slot_label(&mut out, s, slot);
        }
    }
    out
}

/// Flat `u16` counterpart of [`hypothesis_text`].
pub(crate) fn hypothesis_text_flat(s: &Split, hyp_sites: &[u16], n_sites: usize) -> String {
    if n_sites == 0 || hyp_sites.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(hyp_sites.len() * 4 + hyp_sites.len() / n_sites);
    for (hi, h) in hyp_sites.chunks_exact(n_sites).enumerate() {
        if hi > 0 {
            out.push(';');
        }
        for (si, &slot) in h.iter().enumerate() {
            if si > 0 {
                out.push(',');
            }
            push_slot_label(&mut out, s, slot as usize);
        }
    }
    out
}

struct RowFields<'a> {
    candidate_id: u32,
    source: u32,
    peptidoform: &'a str,
    charge: i32,
    label: &'a str,
    protein: &'a str,
    apex_rt: f64,
    score: f64,
    run_psm_q: f64,
    localised_mod: &'a str,
    isomer_group_id: u32,
    isomer_group_q: f64,
}

struct AcceptedPeakData<'a> {
    peak_id: usize,
    is_rep: bool,
    n_hypotheses: u32,
    best_site_peptidoform: Option<&'a str>,
    site_probabilities: Option<&'a str>,
    min_site_prob: Option<f64>,
    own_prob: Option<f64>,
    own_site: Option<f64>,
    localised: bool,
    on_decoy: bool,
    n_sdi: u32,
    n_sdi_observed: u32,
    delta_loglik: Option<f64>,
    flr_model: Option<f64>,
    flr_decoy: Option<f64>,
    status: &'static str,
    n_common: u32,
    n_common_observed: u32,
    bounds: Option<(f64, f64)>,
    hyps_text: Option<String>,
    hyps_ll: Vec<f64>,
}

struct LocalisationChunkBuf {
    candidate_id: Vec<u32>,
    source: Vec<u32>,
    peptidoform: Vec<String>,
    charge: Vec<i32>,
    label: Vec<String>,
    protein: Vec<String>,
    apex_rt: Vec<f64>,
    score: Vec<f64>,
    run_psm_q: Vec<f64>,
    localised_mod: Vec<String>,
    isomer_group_id: Vec<u32>,
    isomer_group_q: Vec<f64>,
    isomer_peak_id: Vec<Option<i32>>,
    is_peak_representative: Vec<bool>,
    n_hypotheses: Vec<u32>,
    best_site_peptidoform: Vec<Option<String>>,
    site_probabilities: Vec<Option<String>>,
    min_site_prob: Vec<Option<f64>>,
    peptidoform_probability: Vec<Option<f64>>,
    own_site_prob: Vec<Option<f64>>,
    localised: Vec<bool>,
    on_decoy_residue: Vec<bool>,
    n_sdi: Vec<u32>,
    n_sdi_observed: Vec<u32>,
    delta_loglik: Vec<Option<f64>>,
    site_flr_model: Vec<Option<f64>>,
    site_flr_decoy: Vec<Option<f64>>,
    status: Vec<String>,
    n_common: Vec<u32>,
    n_common_observed: Vec<u32>,
    peak_rt_lo: Vec<Option<f64>>,
    peak_rt_hi: Vec<Option<f64>>,
    hypothesis_sites: Vec<Option<String>>,
    hypothesis_loglik: Vec<Vec<f64>>,
}

impl LocalisationChunkBuf {
    fn with_capacity(cap: usize) -> Self {
        Self {
            candidate_id: Vec::with_capacity(cap),
            source: Vec::with_capacity(cap),
            peptidoform: Vec::with_capacity(cap),
            charge: Vec::with_capacity(cap),
            label: Vec::with_capacity(cap),
            protein: Vec::with_capacity(cap),
            apex_rt: Vec::with_capacity(cap),
            score: Vec::with_capacity(cap),
            run_psm_q: Vec::with_capacity(cap),
            localised_mod: Vec::with_capacity(cap),
            isomer_group_id: Vec::with_capacity(cap),
            isomer_group_q: Vec::with_capacity(cap),
            isomer_peak_id: Vec::with_capacity(cap),
            is_peak_representative: Vec::with_capacity(cap),
            n_hypotheses: Vec::with_capacity(cap),
            best_site_peptidoform: Vec::with_capacity(cap),
            site_probabilities: Vec::with_capacity(cap),
            min_site_prob: Vec::with_capacity(cap),
            peptidoform_probability: Vec::with_capacity(cap),
            own_site_prob: Vec::with_capacity(cap),
            localised: Vec::with_capacity(cap),
            on_decoy_residue: Vec::with_capacity(cap),
            n_sdi: Vec::with_capacity(cap),
            n_sdi_observed: Vec::with_capacity(cap),
            delta_loglik: Vec::with_capacity(cap),
            site_flr_model: Vec::with_capacity(cap),
            site_flr_decoy: Vec::with_capacity(cap),
            status: Vec::with_capacity(cap),
            n_common: Vec::with_capacity(cap),
            n_common_observed: Vec::with_capacity(cap),
            peak_rt_lo: Vec::with_capacity(cap),
            peak_rt_hi: Vec::with_capacity(cap),
            hypothesis_sites: Vec::with_capacity(cap),
            hypothesis_loglik: Vec::with_capacity(cap),
        }
    }

    fn len(&self) -> usize {
        self.candidate_id.len()
    }

    fn is_empty(&self) -> bool {
        self.candidate_id.is_empty()
    }

    fn push_base(&mut self, b: RowFields<'_>) {
        self.candidate_id.push(b.candidate_id);
        self.source.push(b.source);
        self.peptidoform.push(b.peptidoform.to_string());
        self.charge.push(b.charge);
        self.label.push(b.label.to_string());
        self.protein.push(b.protein.to_string());
        self.apex_rt.push(b.apex_rt);
        self.score.push(b.score);
        self.run_psm_q.push(b.run_psm_q);
        self.localised_mod.push(b.localised_mod.to_string());
        self.isomer_group_id.push(b.isomer_group_id);
        self.isomer_group_q.push(b.isomer_group_q);
    }

    fn push_unattempted(&mut self, b: RowFields<'_>) {
        self.push_base(b);
        self.isomer_peak_id.push(None);
        self.is_peak_representative.push(false);
        self.n_hypotheses.push(0);
        self.best_site_peptidoform.push(None);
        self.site_probabilities.push(None);
        self.min_site_prob.push(None);
        self.peptidoform_probability.push(None);
        self.own_site_prob.push(None);
        self.localised.push(false);
        self.on_decoy_residue.push(false);
        self.n_sdi.push(0);
        self.n_sdi_observed.push(0);
        self.delta_loglik.push(None);
        self.site_flr_model.push(None);
        self.site_flr_decoy.push(None);
        self.status.push(status::NOT_ATTEMPTED_Q.to_string());
        self.n_common.push(0);
        self.n_common_observed.push(0);
        self.peak_rt_lo.push(None);
        self.peak_rt_hi.push(None);
        self.hypothesis_sites.push(None);
        self.hypothesis_loglik.push(Vec::new());
    }

    fn push_accepted(&mut self, b: RowFields<'_>, d: AcceptedPeakData<'_>) {
        self.push_base(b);
        self.isomer_peak_id.push(Some(d.peak_id as i32));
        self.is_peak_representative.push(d.is_rep);
        self.n_hypotheses.push(d.n_hypotheses);
        self.best_site_peptidoform
            .push(d.best_site_peptidoform.map(str::to_string));
        self.site_probabilities
            .push(d.site_probabilities.map(str::to_string));
        self.min_site_prob.push(d.min_site_prob);
        self.peptidoform_probability.push(d.own_prob);
        self.own_site_prob.push(d.own_site);
        self.localised.push(d.localised);
        self.on_decoy_residue.push(d.on_decoy);
        self.n_sdi.push(d.n_sdi);
        self.n_sdi_observed.push(d.n_sdi_observed);
        self.delta_loglik.push(d.delta_loglik);
        self.site_flr_model.push(d.flr_model);
        self.site_flr_decoy.push(d.flr_decoy);
        self.status.push(d.status.to_string());
        self.n_common.push(d.n_common);
        self.n_common_observed.push(d.n_common_observed);
        self.peak_rt_lo.push(d.bounds.map(|x| x.0));
        self.peak_rt_hi.push(d.bounds.map(|x| x.1));
        self.hypothesis_sites.push(d.hyps_text);
        self.hypothesis_loglik.push(d.hyps_ll);
    }

    fn into_cols(self) -> Vec<Col> {
        vec![
            Col::U32("candidate_id".into(), self.candidate_id),
            Col::U32("source".into(), self.source),
            Col::Str("peptidoform".into(), self.peptidoform),
            Col::I32("charge".into(), self.charge),
            Col::Str("label".into(), self.label),
            Col::Str("protein".into(), self.protein),
            Col::F64("apex_rt".into(), self.apex_rt),
            Col::F64("score".into(), self.score),
            Col::F64("run_psm_q".into(), self.run_psm_q),
            Col::Str("localised_mod".into(), self.localised_mod),
            Col::U32("isomer_group_id".into(), self.isomer_group_id),
            Col::F64("isomer_group_q".into(), self.isomer_group_q),
            Col::OptI32("isomer_peak_id".into(), self.isomer_peak_id),
            Col::Bool("is_peak_representative".into(), self.is_peak_representative),
            Col::U32("n_hypotheses".into(), self.n_hypotheses),
            Col::OptStr("best_site_peptidoform".into(), self.best_site_peptidoform),
            Col::OptStr("site_probabilities".into(), self.site_probabilities),
            Col::OptF64("min_site_prob".into(), self.min_site_prob),
            Col::OptF64(
                "peptidoform_probability".into(),
                self.peptidoform_probability,
            ),
            Col::OptF64("own_site_prob".into(), self.own_site_prob),
            Col::Bool("localised".into(), self.localised),
            Col::Bool("on_decoy_residue".into(), self.on_decoy_residue),
            Col::U32("n_sdi".into(), self.n_sdi),
            Col::U32("n_sdi_observed".into(), self.n_sdi_observed),
            Col::OptF64("delta_loglik".into(), self.delta_loglik),
            Col::OptF64("site_flr_model".into(), self.site_flr_model),
            Col::OptF64("site_flr_decoy".into(), self.site_flr_decoy),
            Col::Str("status".into(), self.status),
            Col::U32("n_common".into(), self.n_common),
            Col::U32("n_common_observed".into(), self.n_common_observed),
            Col::OptF64("peak_rt_lo".into(), self.peak_rt_lo),
            Col::OptF64("peak_rt_hi".into(), self.peak_rt_hi),
            Col::OptStr("hypothesis_sites".into(), self.hypothesis_sites),
            Col::ListF64("hypothesis_loglik".into(), self.hypothesis_loglik),
        ]
    }
}

struct ReportContext<'a> {
    source: u32,
    n_rows: usize,
    n_peaks: usize,
    n_target_peaks: usize,
    n_localised_status: u64,
    n_ambiguous_status: u64,
    n_decoy_residue_status: u64,
    n_unambiguous_status: u64,
    n_too_many_status: u64,
    n_no_spectra_status: u64,
    ambiguous: u64,
    localised_amb: u64,
    at_threshold: Option<(f64, Option<f64>)>,
    ratio: f64,
    global_d: [f64; N_CLASSES],
    global_f: [f64; N_CLASSES],
    n_groups_1pct: u64,
    tol_used: f64,
    peak_rule: LocalisePeakRule,
    rules: &'a [ModRules],
    analyse_ms: u128,
    elapsed_ms: u128,
}

fn write_localisation_report(
    p: &LocaliseParams,
    temp: &Temperature,
    written: Written,
    ctx: ReportContext<'_>,
) -> Result<LocaliseSummary> {
    let cfg = p.cfg;
    let mut stats = BTreeMap::new();
    stats.insert("rows".into(), json!(ctx.n_rows));
    stats.insert("peaks".into(), json!(ctx.n_peaks));
    stats.insert("target_peaks".into(), json!(ctx.n_target_peaks));
    stats.insert(
        "target_peaks_localised".into(),
        json!(ctx.n_localised_status),
    );
    stats.insert(
        "target_peaks_ambiguous".into(),
        json!(ctx.n_ambiguous_status),
    );
    stats.insert(
        "target_peaks_decoy_residue".into(),
        json!(ctx.n_decoy_residue_status),
    );
    stats.insert(
        "target_peaks_unambiguous".into(),
        json!(ctx.n_unambiguous_status),
    );
    stats.insert(
        "target_peaks_too_many_hypotheses".into(),
        json!(ctx.n_too_many_status),
    );
    stats.insert(
        "target_peaks_no_spectra".into(),
        json!(ctx.n_no_spectra_status),
    );
    stats.insert("target_peaks_with_a_choice".into(), json!(ctx.ambiguous));
    stats.insert(
        "localisation_rate".into(),
        json!(share(ctx.localised_amb, ctx.ambiguous)),
    );
    stats.insert(
        "site_flr_model_at_threshold".into(),
        json!(ctx.at_threshold.map(|f| f.0)),
    );
    stats.insert(
        "site_flr_decoy_at_threshold".into(),
        json!(ctx.at_threshold.and_then(|f| f.1)),
    );
    stats.insert("candidate_to_decoy_residue_ratio".into(), json!(ctx.ratio));
    stats.insert("detection_rate_by_class".into(), json!(ctx.global_d));
    stats.insert("false_presence_rate_by_class".into(), json!(ctx.global_f));
    stats.insert("isomer_groups_at_1pct".into(), json!(ctx.n_groups_1pct));
    stats.insert("fragment_tol_ppm".into(), json!(ctx.tol_used));
    stats.insert("temperature".into(), temp.report());
    stats.insert("peak_rule".into(), json!(peak_rule_name(ctx.peak_rule)));
    ArtifactReport {
        logical_name: artifact::LOCALISATION.0.to_string(),
        schema_name: artifact::LOCALISATION.0.to_string(),
        schema_version: artifact::LOCALISATION.1,
        stage: "localise".to_string(),
        rows: written.rows,
        content_hash: written.content_hash.clone(),
        params: json!({
            "config_hash": p.config_hash,
            "scored": p.scored,
            "spectra_ms2": p.spectra_ms2,
            "mass_cal": p.mass_cal,
            "psms_extracted": p.psms_extracted,
            "source": ctx.source,
            "mods": cfg.mods,
            "candidate_residues": ctx.rules
                .iter()
                .map(|m| String::from_utf8_lossy(&m.residues).into_owned())
                .collect::<Vec<_>>(),
            "n_term": ctx.rules.iter().map(|m| m.n_term.name()).collect::<Vec<_>>(),
            "fasta": p.fasta,
            "decoy_residue": cfg.decoy_residue,
            "threshold": cfg.threshold,
            "q_max": cfg.q_max,
            "max_hypotheses": cfg.max_hypotheses,
            "peak_rule": peak_rule_name(cfg.peak_rule),
            "peak_rt_tol_s": cfg.peak_rt_tol_s,
            "peak_valley_ratio": cfg.peak_valley_ratio,
            "apex_scans": cfg.apex_scans,
            "im_half_width": cfg.im_half_width,
            "prior_strength": cfg.prior_strength,
            "temperature": cfg.fixed_temperature().map_or(json!("auto"), |t| json!(t)),
            // Removed in 0.15.0; kept so the report of a localise run stays as it was.
            "neutral_loss": false,
        }),
        stats,
        // v3: ions outside the recorded m/z range are no evidence, and the false localisation
        // rates count wrong placements.
        model_identity: Some("localise-sdi-presence-v3".to_string()),
        elapsed_ms: ctx.elapsed_ms,
    }
    .write_for(p.out)?;
    info!(
        out = p.out,
        rows = ctx.n_rows,
        peaks = ctx.n_peaks,
        with_a_choice = ctx.ambiguous,
        localised = ctx.localised_amb,
        isomer_groups_at_1pct = ctx.n_groups_1pct,
        temperature = temp.value,
        analyse_ms = ctx.analyse_ms as u64,
        elapsed_ms = ctx.elapsed_ms as u64,
        "localise: done"
    );
    Ok(LocaliseSummary {
        written,
        rows: ctx.n_rows as u64,
        peaks: ctx.n_peaks as u64,
        ambiguous_target_peaks: ctx.ambiguous,
        localised_target_peaks: ctx.localised_amb,
        isomer_groups_at_1pct: ctx.n_groups_1pct,
        temperature: temp.value,
    })
}

/// Write `localisation.parquet` and its report in `WRITE_TABLE_CHUNK_ROWS` chunks.
fn write(
    a: &RunAnalysis,
    p: &LocaliseParams,
    temp: &Temperature,
    elapsed_ms: u128,
) -> Result<LocaliseSummary> {
    let cfg = p.cfg;
    let (rows, peaks, results) = (&a.rows, &a.peaks, &a.results);
    let m = rows.len();
    let mut best_buf: Vec<usize> = Vec::new();
    let peak_rendered: Vec<Option<(String, String)>> = peaks
        .iter()
        .zip(results)
        .map(|(pk, res)| match res.best {
            Some(b) if !res.post.is_empty() => {
                let rep = &rows[pk.rep];
                let name = &cfg.mods[rep.modi];
                best_buf.clear();
                best_buf.extend(res.hyp_slice(b).iter().map(|&s| s as usize));
                Some((
                    hypotheses::render(&rep.pform, &rep.split, name, &best_buf),
                    site_string_u16(&rep.split, &res.positions, &res.site_prob),
                ))
            }
            _ => None,
        })
        .collect();
    let written = write_table_chunked_hashed(p.out, m, |range| {
        let mut buf = LocalisationChunkBuf::with_capacity(range.len());
        let mut sites_u16: Vec<u16> = Vec::new();
        for r in range {
            let row = &rows[r];
            let base = RowFields {
                candidate_id: row.candidate_id,
                source: row.source,
                peptidoform: &row.pform,
                charge: row.charge,
                label: if row.decoy { "decoy" } else { "target" },
                protein: &row.protein,
                apex_rt: row.apex_rt,
                score: row.score,
                run_psm_q: row.run_psm_q,
                localised_mod: &cfg.mods[row.modi],
                isomer_group_id: a.group_of[r],
                isomer_group_q: a.isomer_group_q[r],
            };
            let Some(pi) = a.peak_of_row[r] else {
                buf.push_unattempted(base);
                continue;
            };
            let pi = pi as usize;
            let pk = &peaks[pi];
            let res = &results[pi];
            let rep = &rows[pk.rep];
            let is_rep = pk.rep == r;
            let (hyps_text, hyps_ll) = if is_rep && !res.ll.is_empty() {
                (
                    Some(hypothesis_text_flat(
                        &rep.split,
                        &res.hyps_flat,
                        res.k as usize,
                    )),
                    res.ll.clone(),
                )
            } else {
                (None, Vec::new())
            };
            let (
                best_site_peptidoform,
                site_probabilities,
                own_prob,
                own_site,
                localised,
                on_decoy,
            ) = match res.best {
                Some(b) if !res.post.is_empty() => {
                    let rendered = peak_rendered[pi].as_ref();
                    let all_u16 = row.split.sites.iter().all(|&s| s <= usize::from(u16::MAX));
                    let (own, own_site) = if all_u16 {
                        sites_u16.clear();
                        sites_u16.extend(row.split.sites.iter().map(|&s| s as u16));
                        let own =
                            find_hyp_flat(&res.hyps_flat, res.k as usize, res.n_hyps(), &sites_u16);
                        let own_site = if sites_u16
                            .iter()
                            .all(|i| res.positions.binary_search(i).is_ok())
                        {
                            Some(
                                sites_u16
                                    .iter()
                                    .map(|&i| res.site_prob.get(i as usize).copied().unwrap_or(0.0))
                                    .fold(f64::INFINITY, f64::min),
                            )
                        } else {
                            None
                        };
                        (own, own_site)
                    } else {
                        (None, None)
                    };
                    (
                        rendered.map(|x| x.0.as_str()),
                        rendered.map(|x| x.1.as_str()),
                        own.map(|h| res.post[h]),
                        own_site,
                        matches!(res.status, status::LOCALISED | status::UNAMBIGUOUS),
                        res.on_decoy[b],
                    )
                }
                _ => (None, None, None, None, false, false),
            };
            buf.push_accepted(
                base,
                AcceptedPeakData {
                    peak_id: pi,
                    is_rep,
                    n_hypotheses: res.n_hyps() as u32,
                    best_site_peptidoform,
                    site_probabilities,
                    min_site_prob: res.min_site_prob,
                    own_prob,
                    own_site,
                    localised,
                    on_decoy,
                    n_sdi: res.n_sdi,
                    n_sdi_observed: res.n_sdi_observed,
                    delta_loglik: res.delta_loglik,
                    flr_model: res.flr_model,
                    flr_decoy: res.flr_decoy,
                    status: res.status,
                    n_common: res.n_common,
                    n_common_observed: res.n_common_observed,
                    bounds: pk.bounds,
                    hyps_text,
                    hyps_ll,
                },
            );
        }
        Ok(buf.into_cols())
    })?;

    let n_groups_1pct = rows
        .iter()
        .zip(&a.isomer_group_q)
        .filter(|(r, &q)| !r.decoy && q <= 0.01)
        .count() as u64;
    let target_peaks = || {
        peaks
            .iter()
            .enumerate()
            .filter(|(_, pk)| !rows[pk.rep].decoy)
    };
    let count_status = |s: &str| {
        target_peaks()
            .filter(|(pi, _)| results[*pi].status == s)
            .count() as u64
    };
    let ambiguous = a.flr_rows.len() as u64;
    let localised_amb = a
        .flr_rows
        .iter()
        .filter(|&&pi| results[pi].status == status::LOCALISED)
        .count() as u64;
    let at_threshold = rates_at(
        cfg.threshold,
        a.flr_rows.iter().map(|&pi| {
            let r = &results[pi];
            (r.min_site_prob, r.flr_model, r.flr_decoy)
        }),
    );
    write_localisation_report(
        p,
        temp,
        written,
        ReportContext {
            source: a.source,
            n_rows: m,
            n_peaks: peaks.len(),
            n_target_peaks: target_peaks().count(),
            n_localised_status: count_status(status::LOCALISED),
            n_ambiguous_status: count_status(status::AMBIGUOUS),
            n_decoy_residue_status: count_status(status::DECOY_RESIDUE),
            n_unambiguous_status: count_status(status::UNAMBIGUOUS),
            n_too_many_status: count_status(status::TOO_MANY),
            n_no_spectra_status: count_status(status::NO_SPECTRA),
            ambiguous,
            localised_amb,
            at_threshold,
            ratio: a.ratio,
            global_d: a.global_d,
            global_f: a.global_f,
            n_groups_1pct,
            tol_used: a.tol_used,
            peak_rule: a.peak_rule,
            rules: &a.rules,
            analyse_ms: a.analyse_ms,
            elapsed_ms,
        },
    )
}

/// Write `localisation.parquet` and its report from a [`DeferredRun`] by re-streaming
/// `p.scored` once. Byte-identical to [`write`].
pub(crate) fn write_deferred(
    def: &DeferredRun,
    p: &LocaliseParams,
    temp: &Temperature,
) -> Result<LocaliseSummary> {
    let cfg = p.cfg;
    let mut best_buf: Vec<usize> = Vec::new();
    let peak_rendered: Vec<Option<(String, String)>> = def
        .combine
        .peaks
        .iter()
        .zip(&def.calls)
        .map(|(pk, call)| match call.best {
            Some(b) if !call.post.is_empty() => {
                let name = &cfg.mods[pk.modi];
                best_buf.clear();
                best_buf.extend(pk.hyp_slice(b).iter().map(|&s| s as usize));
                Some((
                    hypotheses::render(&pk.pform, &pk.split, name, &best_buf),
                    site_string_u16(&pk.split, &pk.positions, &call.site_prob),
                ))
            }
            _ => None,
        })
        .collect();

    let mut writer = TableWriter::new(p.out).with_content_hash();
    if def.n_rows == 0 {
        writer.write_cols(LocalisationChunkBuf::with_capacity(0).into_cols())?;
    } else {
        let t =
            TableFile::open(p.scored).with_context(|| format!("localise: opening {}", p.scored))?;
        let q_col = if t.has_column("run_psm_q") {
            "run_psm_q"
        } else {
            "q_value"
        };
        let cols = [
            "candidate_id",
            "peptidoform",
            "charge",
            "label",
            "protein",
            "apex_rt",
            "score",
            q_col,
        ];
        let reader = t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label", "protein"])?;
        let schema = reader.schema();
        let cid_i = schema.index_of("candidate_id")?;
        let pf_i = schema.index_of("peptidoform")?;
        let charge_i = schema.index_of("charge")?;
        let label_i = schema.index_of("label")?;
        let prot_i = schema.index_of("protein")?;
        let apex_i = schema.index_of("apex_rt")?;
        let score_i = schema.index_of("score")?;
        let q_i = schema.index_of(q_col)?;

        let mut kept_cur = 0usize;
        let mut q_cur = 0usize;
        let mut acc_cur = 0usize;
        let mut row_offset = 0usize;
        let mut buf = LocalisationChunkBuf::with_capacity(def.n_rows.min(WRITE_TABLE_CHUNK_ROWS));
        for batch in reader {
            if kept_cur >= def.n_rows {
                break;
            }
            let batch = batch?;
            let batch_len = batch.num_rows();
            let batch_end = row_offset + batch_len;
            if def.row_idx[kept_cur] as usize >= batch_end {
                row_offset = batch_end;
                continue;
            }
            let cid_col = batch.column(cid_i);
            let pf_col = batch.column(pf_i);
            let charge_col = batch.column(charge_i);
            let label_col = batch.column(label_i);
            let prot_col = batch.column(prot_i);
            let apex_col = batch.column(apex_i);
            let score_col = batch.column(score_i);
            let q_col_arr = batch.column(q_i);
            require_no_nulls(cid_col.as_ref(), "candidate_id", p.scored, row_offset)?;
            require_no_nulls(pf_col.as_ref(), "peptidoform", p.scored, row_offset)?;
            require_no_nulls(charge_col.as_ref(), "charge", p.scored, row_offset)?;
            require_no_nulls(label_col.as_ref(), "label", p.scored, row_offset)?;
            require_no_nulls(prot_col.as_ref(), "protein", p.scored, row_offset)?;
            let cid_arr = cid_col
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    anyhow::anyhow!("column 'candidate_id' is not u32 in {}", p.scored)
                })?;
            let pf_arr = pf_col
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    anyhow::anyhow!("column 'peptidoform' is not utf8 in {}", p.scored)
                })?;
            let charge_arr = charge_col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'charge' is not i32 in {}", p.scored))?;
            let label_view = StrBatch::of(label_col)
                .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8 in {}", p.scored))?;
            let prot_view = StrBatch::of(prot_col)
                .ok_or_else(|| anyhow::anyhow!("column 'protein' is not utf8 in {}", p.scored))?;
            let apex_arr = apex_col
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'apex_rt' is not f64 in {}", p.scored))?;
            let score_arr = score_col
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'score' is not f64 in {}", p.scored))?;
            let q_arr = q_col_arr
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow::anyhow!("column '{q_col}' is not f64 in {}", p.scored))?;

            while kept_cur < def.n_rows && (def.row_idx[kept_cur] as usize) < batch_end {
                let k = def.row_idx[kept_cur] as usize - row_offset;
                let raw_label = str_batch_value(&label_view, k, "label", p.scored, row_offset)?;
                let label_str = if raw_label != "target" {
                    "decoy"
                } else {
                    "target"
                };
                let prot_str = str_batch_value(&prot_view, k, "protein", p.scored, row_offset)?;
                let modi = if def.row_modi.is_empty() {
                    0usize
                } else {
                    def.row_modi[kept_cur] as usize
                };
                let group_q = if q_cur < def.non_one_group_q.len()
                    && def.non_one_group_q[q_cur].0 as usize == kept_cur
                {
                    let q = def.non_one_group_q[q_cur].1;
                    q_cur += 1;
                    q
                } else {
                    1.0
                };
                let base = RowFields {
                    candidate_id: cid_arr.value(k),
                    source: def.combine.source,
                    peptidoform: pf_arr.value(k),
                    charge: charge_arr.value(k),
                    label: label_str,
                    protein: prot_str,
                    apex_rt: if apex_arr.is_null(k) {
                        f64::NAN
                    } else {
                        apex_arr.value(k)
                    },
                    score: if score_arr.is_null(k) {
                        f64::NAN
                    } else {
                        score_arr.value(k)
                    },
                    run_psm_q: if q_arr.is_null(k) {
                        f64::NAN
                    } else {
                        q_arr.value(k)
                    },
                    localised_mod: &cfg.mods[modi],
                    isomer_group_id: def.group_of[kept_cur],
                    isomer_group_q: group_q,
                };
                if acc_cur < def.accepted_rows.len()
                    && def.accepted_rows[acc_cur].kept_row as usize == kept_cur
                {
                    let meta = &def.accepted_rows[acc_cur];
                    acc_cur += 1;
                    let pi = meta.peak_id as usize;
                    let pk = &def.combine.peaks[pi];
                    let call = &def.calls[pi];
                    let (n_common, n_common_observed) = def.peak_common[pi];
                    let s_start = meta.sites_start as usize;
                    let s_end = s_start + meta.sites_len as usize;
                    let sites = &def.accepted_sites[s_start..s_end];
                    let (hyps_text, hyps_ll) = if meta.is_rep && !pk.ll.is_empty() {
                        (
                            Some(hypothesis_text_flat(&pk.split, &pk.hyp_sites, pk.n_sites)),
                            pk.ll.clone(),
                        )
                    } else {
                        (None, Vec::new())
                    };
                    let (
                        best_site_peptidoform,
                        site_probabilities,
                        own_prob,
                        own_site,
                        localised,
                        on_decoy,
                    ) = match call.best {
                        Some(b) if !call.post.is_empty() => {
                            let rendered = peak_rendered[pi].as_ref();
                            let own = pk.find_hyp_flat(sites);
                            let own_site = if sites
                                .iter()
                                .all(|i| pk.positions.binary_search(i).is_ok())
                            {
                                Some(
                                    sites
                                        .iter()
                                        .map(|&i| {
                                            call.site_prob.get(i as usize).copied().unwrap_or(0.0)
                                        })
                                        .fold(f64::INFINITY, f64::min),
                                )
                            } else {
                                None
                            };
                            (
                                rendered.map(|x| x.0.as_str()),
                                rendered.map(|x| x.1.as_str()),
                                own.map(|h| call.post[h]),
                                own_site,
                                matches!(call.status, status::LOCALISED | status::UNAMBIGUOUS),
                                pk.on_decoy[b],
                            )
                        }
                        _ => (None, None, None, None, false, false),
                    };
                    buf.push_accepted(
                        base,
                        AcceptedPeakData {
                            peak_id: pi,
                            is_rep: meta.is_rep,
                            n_hypotheses: pk.n_hyps() as u32,
                            best_site_peptidoform,
                            site_probabilities,
                            min_site_prob: call.min_site_prob,
                            own_prob,
                            own_site,
                            localised,
                            on_decoy,
                            n_sdi: pk.n_sdi,
                            n_sdi_observed: pk.n_sdi_observed,
                            delta_loglik: call.delta_loglik,
                            flr_model: call.flr_model,
                            flr_decoy: call.flr_decoy,
                            status: call.status,
                            n_common,
                            n_common_observed,
                            bounds: pk.bounds,
                            hyps_text,
                            hyps_ll,
                        },
                    );
                } else {
                    buf.push_unattempted(base);
                }
                kept_cur += 1;
                if buf.len() == WRITE_TABLE_CHUNK_ROWS {
                    writer.write_cols(buf.into_cols())?;
                    buf = LocalisationChunkBuf::with_capacity(
                        (def.n_rows - kept_cur).min(WRITE_TABLE_CHUNK_ROWS),
                    );
                }
            }
            row_offset = batch_end;
        }
        anyhow::ensure!(
            kept_cur == def.n_rows,
            "localise: {} ended after {kept_cur} of {} kept rows",
            p.scored,
            def.n_rows
        );
        if !buf.is_empty() {
            writer.write_cols(buf.into_cols())?;
        }
    }
    let written = writer.close_hashed()?;

    let target_peaks = || {
        def.combine
            .peaks
            .iter()
            .enumerate()
            .filter(|(_, pk)| !pk.decoy)
    };
    let count_status = |s: &str| {
        target_peaks()
            .filter(|(pi, _)| def.calls[*pi].status == s)
            .count() as u64
    };
    let ambiguous = def.flr_rows.len() as u64;
    let localised_amb = def
        .flr_rows
        .iter()
        .filter(|&&pi| def.calls[pi].status == status::LOCALISED)
        .count() as u64;
    let at_threshold = rates_at(
        cfg.threshold,
        def.flr_rows.iter().map(|&pi| {
            let c = &def.calls[pi];
            (c.min_site_prob, c.flr_model, c.flr_decoy)
        }),
    );
    write_localisation_report(
        p,
        temp,
        written,
        ReportContext {
            source: def.combine.source,
            n_rows: def.n_rows,
            n_peaks: def.combine.peaks.len(),
            n_target_peaks: target_peaks().count(),
            n_localised_status: count_status(status::LOCALISED),
            n_ambiguous_status: count_status(status::AMBIGUOUS),
            n_decoy_residue_status: count_status(status::DECOY_RESIDUE),
            n_unambiguous_status: count_status(status::UNAMBIGUOUS),
            n_too_many_status: count_status(status::TOO_MANY),
            n_no_spectra_status: count_status(status::NO_SPECTRA),
            ambiguous,
            localised_amb,
            at_threshold,
            ratio: def.ratio,
            global_d: def.global_d,
            global_f: def.global_f,
            n_groups_1pct: def.n_groups_1pct,
            tol_used: def.tol_used,
            peak_rule: def.peak_rule,
            rules: &def.rules,
            analyse_ms: def.analyse_ms,
            elapsed_ms: def.analyse_ms,
        },
    )
}

fn peak_rule_name(r: LocalisePeakRule) -> &'static str {
    match r {
        LocalisePeakRule::ApexTolerance => "apex_tolerance",
        LocalisePeakRule::ElutionBounds => "elution_bounds",
    }
}

/// A peak of `members` with its representative (the highest score, ties to the earlier row)
/// and its elution bounds.
fn peak_of(rows: &[Row], members: Vec<usize>) -> Peak {
    let mut rep = members[0];
    for &r in &members[1..] {
        if rows[r].score > rows[rep].score
            || (rows[r].score == rows[rep].score && rows[r].idx < rows[rep].idx)
        {
            rep = r;
        }
    }
    let bounds = members
        .iter()
        .filter_map(|&r| rows[r].elution)
        .reduce(|x, y| (x.0.min(y.0), x.1.max(y.1)));
    Peak {
        rows: members,
        rep,
        bounds,
        im: None,
    }
}

/// `S3:0.9120;T5:0.0710;A6:0.0170`: every candidate slot (a residue and its 1-based position,
/// or `N-term`) with its site probability.
#[cfg(test)]
pub(crate) fn site_string(s: &Split, positions: &[usize], sp: &[f64]) -> String {
    let mut out = String::with_capacity(positions.len() * 12);
    for (k, &i) in positions.iter().enumerate() {
        if k > 0 {
            out.push(';');
        }
        push_slot_label(&mut out, s, i);
        let _ = write!(out, ":{:.4}", sp[i]);
    }
    out
}

/// `u16` counterpart of [`site_string`].
pub(crate) fn site_string_u16(s: &Split, positions: &[u16], sp: &[f64]) -> String {
    let mut out = String::with_capacity(positions.len() * 12);
    for (k, &i) in positions.iter().enumerate() {
        if k > 0 {
            out.push(';');
        }
        push_slot_label(&mut out, s, i as usize);
        let _ = write!(out, ":{:.4}", sp[i as usize]);
    }
    out
}

impl PeakResult {
    /// Of the placements a wrong call of this peak can land on (every placement but the
    /// right one, which is a real one), the share off the decoy residue and the share on it:
    /// `(C(R, k) - 1, C(R + D, k) - C(R, k)) / (C(R + D, k) - 1)` for `k` sites on `R` real
    /// and `D` decoy-residue positions, read off the enumerated placements.
    fn error_shares(&self) -> (f64, f64) {
        let n_hyps = self.n_hyps();
        let wrong = n_hyps.saturating_sub(1);
        if wrong == 0 {
            return (0.0, 0.0);
        }
        let real = self.n_real.saturating_sub(1);
        let decoy = n_hyps - self.n_real;
        (real as f64 / wrong as f64, decoy as f64 / wrong as f64)
    }

    /// The posterior of the best placement, where one was called.
    fn best_posterior(&self) -> Option<f64> {
        self.best.and_then(|b| self.post.get(b).copied())
    }
}

/// Wrong real placements per decoy-residue placement over the peaks' `(real, decoy)` shares
/// ([`PeakResult::error_shares`]): the factor that turns decoy-residue wins into the wrong
/// real calls they stand for, if a wrong call lands on any wrong placement of its peak alike
/// and the peaks err alike. For one peak it is `(C(R, k) - 1) / (C(R + D, k) - C(R, k))`,
/// which is `(R - 1) / D` for a single site. NaN without a decoy-residue placement.
///
/// The ratio of positions `R / D` used before counted the right position among the wrong
/// ones (twice the factor for two real positions) and, with two or more sites, ignored that
/// a placement is a decoy win when any one of its sites is on the decoy residue (2 against
/// 5/9 for two sites on four real and two decoy positions).
fn placement_ratio(shares: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (real, decoy) = shares.fold((0.0f64, 0.0f64), |a, c| (a.0 + c.0, a.1 + c.1));
    if decoy > 0.0 {
        real / decoy
    } else {
        f64::NAN
    }
}

/// The status of a call: its best placement on the decoy residue, localised at `threshold`,
/// or ambiguous.
fn call_status(best_on_decoy: bool, min_site_prob: f64, threshold: f64) -> &'static str {
    if best_on_decoy {
        status::DECOY_RESIDUE
    } else if min_site_prob >= threshold {
        status::LOCALISED
    } else {
        status::AMBIGUOUS
    }
}

/// [`flr_curve`] over called peaks `(min_site_prob, posterior of the best placement, status)`.
fn flr_of<'a>(
    peaks: impl Iterator<Item = (Option<f64>, Option<f64>, &'a str)>,
    ratio: f64,
) -> Vec<(f64, Option<f64>)> {
    let peaks: Vec<(f64, f64, bool)> = peaks
        .map(|(p, joint, s)| {
            let p = p.unwrap_or(0.0);
            (p, joint.unwrap_or(p), s == status::DECOY_RESIDUE)
        })
        .collect();
    flr_curve(&peaks, ratio)
}

/// The false localisation rates at `threshold` over peaks `(min_site_prob, flr_model,
/// flr_decoy)`: those of the lowest probability still at or above it, which are the largest,
/// the curves being monotone.
fn rates_at(
    threshold: f64,
    peaks: impl Iterator<Item = (Option<f64>, Option<f64>, Option<f64>)>,
) -> Option<(f64, Option<f64>)> {
    peaks
        .filter(|p| p.0.unwrap_or(0.0) >= threshold)
        .map(|p| (p.1.unwrap_or(0.0), p.2))
        .reduce(|x, y| {
            (
                x.0.max(y.0),
                match (x.1, y.1) {
                    (Some(u), Some(v)) => Some(u.max(v)),
                    (u, v) => u.or(v),
                },
            )
        })
}

/// `n / of`; NaN when `of` is 0.
fn share(n: u64, of: u64) -> f64 {
    if of > 0 {
        n as f64 / of as f64
    } else {
        f64::NAN
    }
}

/// The false localisation rates at each peak's own minimum site probability, for peaks
/// `(min_site_prob, posterior of the best placement, best_on_decoy)`: the model's (over the
/// real localisations at or above it, the mean of one minus the posterior of the placement
/// called) and the decoy residue's (decoy wins at or above it, times the wrong-real to decoy
/// placement ratio, over the real localisations at or above it, at most 1). Both count
/// wrong placements: a call is a decoy win when any of its sites is on the decoy residue, so
/// the model's error is that of the whole placement, which for one site is `1 - p`. Both are
/// made monotone the way q-values are: each is the minimum over every lower threshold.
///
/// The decoy-residue rate is the plain ratio, without the `+ 1` of a q-value: it reads 0
/// where no decoy residue won, as it always has, and with few decoy wins it is a point
/// estimate and not a bound.
pub(crate) fn flr_curve(peaks: &[(f64, f64, bool)], ratio: f64) -> Vec<(f64, Option<f64>)> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| {
        crate::stats::cmp_desc_nan_last_f64(peaks[a].0, peaks[b].0).then(a.cmp(&b))
    });
    let mut raw: Vec<(f64, f64)> = vec![(0.0, f64::NAN); peaks.len()];
    let (mut n_real, mut n_decoy, mut err) = (0usize, 0usize, 0.0f64);
    let mut k = 0;
    while k < order.len() {
        // a block of tied probabilities shares one value
        let p0 = peaks[order[k]].0;
        let mut e = k;
        while e < order.len() && peaks[order[e]].0 == p0 {
            let (_, joint, on_decoy) = peaks[order[e]];
            if on_decoy {
                n_decoy += 1;
            } else {
                n_real += 1;
                err += 1.0 - joint;
            }
            e += 1;
        }
        let model = if n_real > 0 { err / n_real as f64 } else { 0.0 };
        let decoy = if ratio.is_finite() {
            (n_decoy as f64 * ratio / n_real.max(1) as f64).min(1.0)
        } else {
            f64::NAN
        };
        for &i in &order[k..e] {
            raw[i] = (model, decoy);
        }
        k = e;
    }
    // monotone: walk from the lowest probability up, keeping the running minimum
    let (mut mm, mut md) = (f64::INFINITY, f64::INFINITY);
    let mut out = vec![(0.0, None); peaks.len()];
    for &i in order.iter().rev() {
        mm = mm.min(raw[i].0);
        out[i].0 = mm;
        if raw[i].1.is_finite() {
            md = md.min(raw[i].1);
            out[i].1 = Some(md);
        }
    }
    out
}

#[cfg(test)]
mod tests;
