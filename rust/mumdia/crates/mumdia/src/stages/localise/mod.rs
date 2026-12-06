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

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use mumdia_core::config::{LocaliseConfig, LocalisePeakRule, ModPosition, ResidueMod};
use mumdia_core::mass::parse_peptidoform;
use mumdia_core::schema::artifact;
use mumdia_core::types::Ms2Scan;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table_hashed, Col, TableFile};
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
struct ModRules {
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
    comp: Vec<i64>,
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
    hyps: Vec<Vec<usize>>,
    /// Whether each hypothesis uses the decoy residue.
    on_decoy: Vec<bool>,
    /// The log-likelihood of each hypothesis, for a peak scored on its evidence.
    ll: Vec<f64>,
    post: Vec<f64>,
    site_prob: Vec<f64>,
    /// Candidate slots (real and decoy), ascending.
    positions: Vec<usize>,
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

/// A peak's raw evidence: per-ion presence and the class counts the rates come from.
struct Evidence {
    common: Counts,
    impossible: Counts,
    /// For each site-determining ion: class, presence, membership.
    sdi: Vec<(usize, bool, Vec<bool>)>,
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

/// Run the stage on one run. See the module documentation.
pub fn run(p: LocaliseParams) -> Result<LocaliseSummary> {
    let t0 = Instant::now();
    let mut a = analyse(&p, &mut None)?;
    let temp = match p.cfg.fixed_temperature() {
        Some(t) => Temperature::fixed(t),
        None => calibrate::fit_runs(&[&a], 1.0),
    };
    finish(&mut a, p.cfg, temp.value);
    write(&a, &p, &temp, t0.elapsed().as_millis())
}

/// The proteins of a FASTA by accession, and the path they were read from: read once for
/// the runs of an experiment.
type Proteins = Option<(String, std::collections::HashMap<String, String>)>;

/// Read one run's scored rows and spectra up to the log-likelihood of every placement of
/// every peak that needs evidence.
fn analyse(p: &LocaliseParams, proteins: &mut Proteins) -> Result<RunAnalysis> {
    let t0 = Instant::now();
    let cfg = p.cfg;
    let t = TableFile::open(p.scored).with_context(|| format!("localise: opening {}", p.scored))?;
    let n = t.nrows;
    let source: Vec<u32> = if t.has_column("source") {
        t.u32("source")?
    } else {
        vec![0; n]
    };
    let wanted_source = match p.source {
        Some(s) => s,
        None => {
            let distinct: BTreeSet<u32> = source.iter().copied().collect();
            if distinct.len() > 1 {
                bail!(
                    "localise: {} holds {} sources; give --source (localisation reads one \
                     run's spectra)",
                    p.scored,
                    distinct.len()
                );
            }
            distinct.into_iter().next().unwrap_or(0)
        }
    };
    let pform = t.str("peptidoform")?;
    // Parse once; keep only rows of the source carrying a localised modification.
    let mut keep: Vec<(usize, usize, Split)> = Vec::new();
    for i in 0..n {
        if source[i] != wanted_source {
            continue;
        }
        for (mi, name) in cfg.mods.iter().enumerate() {
            if let Some(s) = hypotheses::split(&pform[i], name) {
                keep.push((i, mi, s));
                break;
            }
        }
    }
    let idx: Vec<usize> = keep.iter().map(|k| k.0).collect();
    let candidate_id = t.u32_rows("candidate_id", &idx)?;
    let charge = t.i32_rows("charge", &idx)?;
    let label = t.str_rows("label", &idx)?;
    let protein = t.str_rows("protein", &idx)?;
    let bpid = t.u32_rows("base_peptide_id", &idx)?;
    let apex_rt = t.f64_rows("apex_rt", &idx)?;
    let elution: Vec<Option<(f64, f64)>> =
        if t.has_column("elution_lo") && t.has_column("elution_hi") {
            let lo = t.f64_rows("elution_lo", &idx)?;
            let hi = t.f64_rows("elution_hi", &idx)?;
            lo.into_iter()
                .zip(hi)
                .map(|(a, b)| (a.is_finite() && b.is_finite() && a <= b).then_some((a, b)))
                .collect()
        } else {
            vec![None; idx.len()]
        };
    let score = t.f64_rows("score", &idx)?;
    let q_col = if t.has_column("run_psm_q") {
        "run_psm_q"
    } else {
        "q_value"
    };
    let run_q = t.f64_rows(q_col, &idx)?;
    let peak_rank = if t.has_column("selected_peak_rank") {
        t.i32_rows("selected_peak_rank", &idx)?
    } else {
        vec![0; idx.len()]
    };
    let rows: Vec<Row> = keep
        .into_iter()
        .enumerate()
        .map(|(r, (i, modi, split))| Row {
            idx: i,
            candidate_id: candidate_id[r],
            source: wanted_source,
            comp: hypotheses::composition_key(&pform[i]).unwrap_or_default(),
            base: hypotheses::render(&pform[i], &split, &cfg.mods[modi], &[]),
            pform: pform[i].clone(),
            charge: charge[r],
            decoy: label[r] != "target",
            protein: protein[r].clone(),
            base_peptide_id: bpid[r],
            apex_rt: apex_rt[r],
            elution: elution[r],
            score: score[r],
            run_psm_q: run_q[r],
            peak_rank: peak_rank[r],
            modi,
            split,
        })
        .collect();
    drop(pform);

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
            if proteins.as_ref().is_none_or(|(path, _)| path != fasta) {
                let map = crate::stages::digest::read_fasta(fasta)
                    .with_context(|| format!("localise: reading {fasta}"))?
                    .into_iter()
                    .collect();
                *proteins = Some((fasta.to_string(), map));
            }
            let proteins = &proteins.as_ref().expect("read above").1;
            for r in rows
                .iter()
                .filter(|r| !r.decoy && rules[r.modi].n_term == NTerm::ProteinStart)
            {
                let starts = r.protein.split(';').any(|acc| {
                    proteins.get(acc).is_some_and(|seq| {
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
    let mut group_ids: BTreeMap<(u32, u32, Vec<i64>, bool), u32> = BTreeMap::new();
    let mut q_keys: BTreeMap<(u32, u32, Vec<i64>), u32> = BTreeMap::new();
    for r in &rows {
        let gk = (r.source, r.base_peptide_id, r.comp.clone(), r.decoy);
        let next = group_ids.len() as u32;
        group_ids.entry(gk).or_insert(next);
        let qk = (r.source, r.base_peptide_id, r.comp.clone());
        let next = q_keys.len() as u32;
        q_keys.entry(qk).or_insert(next);
    }
    let group_of: Vec<u32> = rows
        .iter()
        .map(|r| group_ids[&(r.source, r.base_peptide_id, r.comp.clone(), r.decoy)])
        .collect();
    let qkey_of: Vec<u32> = rows
        .iter()
        .map(|r| q_keys[&(r.source, r.base_peptide_id, r.comp.clone())])
        .collect();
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
    let mut spectra: Option<Spectra> = None;
    if needs_valley {
        spectra = Some(Spectra::load(p, &rows)?);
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
                spectra
                    .as_ref()
                    .is_some_and(|sp| sp.valley(&rows[a], &rows[b], cfg))
            };
            for cut in peaks::cut(&prow, members, peak_rule, cfg.peak_rt_tol_s, &mut valley) {
                peaks.push(peak_of(&rows, cut));
            }
        }
    }
    let mut peak_of_row: Vec<Option<u32>> = vec![None; rows.len()];
    for (pi, pk) in peaks.iter().enumerate() {
        for &r in &pk.rows {
            peak_of_row[r] = Some(pi as u32);
        }
    }

    // --- hypotheses per peak ---
    // The identified placement is always one: configured rules narrower than the library's
    // (an imported library, another configuration) would otherwise move its site.
    let mut off_rule = vec![0usize; cfg.mods.len()];
    let mut results: Vec<PeakResult> = peaks
        .iter()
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
            if !own.is_empty() {
                off_rule[r.modi] += 1;
                positions.extend(own);
                positions.sort_unstable();
            }
            let k = r.split.sites.len();
            // `max_hypotheses` bounds the real placements. The decoy residue adds none of
            // the peptide's own: counted in, a tri-phospho peptide with 8 candidate residues
            // (56 placements) and 4 alanines (220 with them) was not localised at 200.
            let real: Vec<usize> = positions
                .iter()
                .copied()
                .filter(|&i| !r.split.is_decoy_slot(i, dec))
                .collect();
            let Some(real_hyps) = hypotheses::enumerate(&real, k, cfg.max_hypotheses) else {
                return PeakResult {
                    status: status::TOO_MANY,
                    positions,
                    ..Default::default()
                };
            };
            let with_decoys = if real.len() == positions.len() {
                None
            } else {
                let cap = cfg.max_hypotheses.saturating_mul(DECOY_HYPOTHESES_FACTOR);
                hypotheses::enumerate(&positions, k, cap)
            };
            let (positions, hyps) = match with_decoys {
                Some(all) => (positions, all),
                None => (real, real_hyps),
            };
            let on_decoy: Vec<bool> = hyps
                .iter()
                .map(|h| h.iter().any(|&i| r.split.is_decoy_slot(i, dec)))
                .collect();
            let n_real = on_decoy.iter().filter(|&&d| !d).count();
            PeakResult {
                status: "",
                hyps,
                on_decoy,
                positions,
                n_real,
                ..Default::default()
            }
        })
        .collect();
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
            let mut post = vec![0.0; res.hyps.len()];
            if let Some(h) = real {
                post[h] = 1.0;
                for &i in &res.hyps[h] {
                    sp[i] = 1.0;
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
        if spectra.is_none() {
            spectra = Some(Spectra::load(p, &rows)?);
        }
        let sp = spectra.as_ref().expect("loaded above");
        tol_used = sp.tol;
        let evidence: Vec<Option<Evidence>> = need
            .par_iter()
            .map(|&pi| {
                let r = &rows[peaks[pi].rep];
                let res = &results[pi];
                let zmax = if r.charge >= 3 { 2 } else { 1 };
                let set = ions::build(&r.split, &res.hyps, zmax);
                let (sel, band) = sp.apex_selection(r, &set, cfg)?;
                let mut ev = Evidence {
                    common: Counts::default(),
                    impossible: Counts::default(),
                    sdi: Vec::new(),
                };
                // An ion outside the m/z range the run recorded cannot be present whatever the
                // placement. Counted absent, it lowered the detection rate, and where only
                // one variant of a fragment lies in range (b1 with and without the
                // modification) it counted against the placements predicting the other.
                for (j, ion) in set.ions.iter().enumerate() {
                    if !sp.observable(ion.mz) {
                        continue;
                    }
                    let here = xic::present(&sp.scans, &sel, ion.mz, &sp.mass, sp.tol, band);
                    if set.is_common(j) {
                        ev.common.add(ion.class, here);
                    } else {
                        ev.sdi.push((ion.class, here, ion.member.clone()));
                    }
                }
                for &(mz, class) in &set.impossible {
                    if !sp.observable(mz) {
                        continue;
                    }
                    ev.impossible.add(
                        class,
                        xic::present(&sp.scans, &sel, mz, &sp.mass, sp.tol, band),
                    );
                }
                Some(ev)
            })
            .collect();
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
        let scored: Vec<(usize, PeakResult)> = need
            .par_iter()
            .zip(evidence.par_iter())
            .map(|(&pi, ev)| {
                let mut res = results[pi].clone();
                let Some(ev) = ev else {
                    res.status = status::NO_SPECTRA;
                    return (pi, res);
                };
                let d = ev.common.shrunk(&global_d, cfg.prior_strength);
                let f = ev.impossible.shrunk(&global_f, cfg.prior_strength);
                let obs: Vec<model::Observed> = ev
                    .sdi
                    .iter()
                    .map(|(c, here, m)| model::Observed {
                        class: *c,
                        present: *here,
                        member: m,
                    })
                    .collect();
                res.ll = model::loglik(res.hyps.len(), &obs, &d, &f);
                res.n_sdi = ev.sdi.len() as u32;
                res.n_sdi_observed = ev.sdi.iter().filter(|x| x.1).count() as u32;
                res.n_common = ev.common.total.iter().sum::<u64>() as u32;
                res.n_common_observed = ev.common.present.iter().sum::<u64>() as u32;
                res.status = status::SCORED;
                (pi, res)
            })
            .collect();
        for (pi, res) in scored {
            results[pi] = res;
        }
    }
    // Each peak's apex 1/K0, for the combination of the runs.
    if let Some(sp) = &spectra {
        for pk in peaks.iter_mut() {
            pk.im = sp.known_im(&rows[pk.rep]);
        }
    }
    drop(spectra);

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

/// The run's spectra, as the evidence reads them.
struct Spectra {
    scans: Vec<Ms2Scan>,
    index: xic::ScanIndex,
    has_im: bool,
    mass: crate::masscal::MassOffset,
    tol: f64,
    /// Apex 1/K0 per `(candidate_id, peak_rank)` from `psms_extracted`.
    apex_im: BTreeMap<(u32, i32), f64>,
    /// The lowest and highest peak m/z of the run's MS2 scans; `None` without a peak.
    mz_range: Option<(f64, f64)>,
}

impl Spectra {
    fn load(p: &LocaliseParams, rows: &[Row]) -> Result<Spectra> {
        let scans = crate::spectra::load_ms2(p.spectra_ms2)
            .with_context(|| format!("localise: loading {}", p.spectra_ms2))?;
        let has_im = scans.iter().any(|s| s.im.is_some());
        let index = xic::ScanIndex::new(&scans);
        let (mass, tol) = crate::masscal::read_mass_cal(p.mass_cal, p.fallback_tol_ppm)?;
        let apex_im: BTreeMap<(u32, i32), f64> = match (has_im, p.psms_extracted) {
            (true, Some(path)) if std::path::Path::new(path).exists() => {
                let e = TableFile::open(path)?;
                let cid = e.u32("candidate_id")?;
                let rank = if e.has_column("peak_rank") {
                    e.i32("peak_rank")?
                } else {
                    vec![0; e.nrows]
                };
                let im = if e.has_column("apex_im") {
                    e.opt_f64("apex_im")?
                } else {
                    vec![None; e.nrows]
                };
                let wanted: BTreeSet<(u32, i32)> =
                    rows.iter().map(|r| (r.candidate_id, r.peak_rank)).collect();
                (0..e.nrows)
                    .filter(|&i| wanted.contains(&(cid[i], rank[i])))
                    .filter_map(|i| {
                        im[i]
                            .filter(|v| v.is_finite())
                            .map(|v| ((cid[i], rank[i]), v))
                    })
                    .collect()
            }
            _ => BTreeMap::new(),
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

    /// Whether a fragment at `mz` could have been recorded: its tolerance window reaches into
    /// the m/z range of the run's MS2 peaks. Always, for a run without a peak.
    fn observable(&self, mz: f64) -> bool {
        self.mz_range.is_none_or(|(lo, hi)| {
            let (a, b) = xic::mz_bounds(mz, &self.mass, self.tol);
            b >= lo && a <= hi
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
        let c = model::call(&res.ll, &res.hyps, n_slots, temperature);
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

/// The placements of a peak in `hypothesis_sites`: each placement's slot labels joined by
/// `,`, the placements by `;`, in hypothesis order.
fn hypothesis_text(s: &Split, hyps: &[Vec<usize>]) -> String {
    hyps.iter()
        .map(|h| {
            h.iter()
                .map(|&i| s.slot_label(i))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Write `localisation.parquet` and its report.
fn write(
    a: &RunAnalysis,
    p: &LocaliseParams,
    temp: &Temperature,
    elapsed_ms: u128,
) -> Result<LocaliseSummary> {
    let cfg = p.cfg;
    let (rows, peaks, results) = (&a.rows, &a.peaks, &a.results);
    let m = rows.len();
    let mut c_status = Vec::with_capacity(m);
    let mut c_peak = Vec::with_capacity(m);
    let mut c_rep = Vec::with_capacity(m);
    let mut c_best = Vec::with_capacity(m);
    let mut c_sites = Vec::with_capacity(m);
    let mut c_min = Vec::with_capacity(m);
    let mut c_own_prob = Vec::with_capacity(m);
    let mut c_own_site = Vec::with_capacity(m);
    let mut c_loc = Vec::with_capacity(m);
    let mut c_ondecoy = Vec::with_capacity(m);
    let mut c_nhyp = Vec::with_capacity(m);
    let mut c_nsdi = Vec::with_capacity(m);
    let mut c_nobs = Vec::with_capacity(m);
    let mut c_ncom = Vec::with_capacity(m);
    let mut c_ncom_obs = Vec::with_capacity(m);
    let mut c_dll = Vec::with_capacity(m);
    let mut c_flrm = Vec::with_capacity(m);
    let mut c_flrd = Vec::with_capacity(m);
    let mut c_lo = Vec::with_capacity(m);
    let mut c_hi = Vec::with_capacity(m);
    let mut c_hyps = Vec::with_capacity(m);
    let mut c_ll = Vec::with_capacity(m);
    for (r, row) in rows.iter().enumerate() {
        let Some(pi) = a.peak_of_row[r] else {
            c_status.push(status::NOT_ATTEMPTED_Q.to_string());
            c_peak.push(None);
            c_rep.push(false);
            c_best.push(None);
            c_sites.push(None);
            c_min.push(None);
            c_own_prob.push(None);
            c_own_site.push(None);
            c_loc.push(false);
            c_ondecoy.push(false);
            c_nhyp.push(0);
            c_nsdi.push(0);
            c_nobs.push(0);
            c_ncom.push(0);
            c_ncom_obs.push(0);
            c_dll.push(None);
            c_flrm.push(None);
            c_flrd.push(None);
            c_lo.push(None);
            c_hi.push(None);
            c_hyps.push(None);
            c_ll.push(Vec::new());
            continue;
        };
        let pk = &peaks[pi as usize];
        let res = &results[pi as usize];
        let rep = &rows[pk.rep];
        let name = &cfg.mods[rep.modi];
        let is_rep = pk.rep == r;
        c_status.push(res.status.to_string());
        c_peak.push(Some(pi as i32));
        c_rep.push(is_rep);
        c_nhyp.push(res.hyps.len() as u32);
        c_nsdi.push(res.n_sdi);
        c_nobs.push(res.n_sdi_observed);
        c_ncom.push(res.n_common);
        c_ncom_obs.push(res.n_common_observed);
        c_dll.push(res.delta_loglik);
        c_flrm.push(res.flr_model);
        c_flrd.push(res.flr_decoy);
        c_min.push(res.min_site_prob);
        c_lo.push(pk.bounds.map(|b| b.0));
        c_hi.push(pk.bounds.map(|b| b.1));
        if is_rep && !res.ll.is_empty() {
            c_hyps.push(Some(hypothesis_text(&rep.split, &res.hyps)));
            c_ll.push(res.ll.clone());
        } else {
            c_hyps.push(None);
            c_ll.push(Vec::new());
        }
        match res.best {
            Some(b) if !res.post.is_empty() => {
                c_best.push(Some(hypotheses::render(
                    &rep.pform,
                    &rep.split,
                    name,
                    &res.hyps[b],
                )));
                c_sites.push(Some(site_string(
                    &rep.split,
                    &res.positions,
                    &res.site_prob,
                )));
                let own = res.hyps.iter().position(|h| *h == row.split.sites);
                c_own_prob.push(own.map(|h| res.post[h]));
                let own_site = if row.split.sites.iter().all(|i| res.positions.contains(i)) {
                    Some(
                        row.split
                            .sites
                            .iter()
                            .map(|&i| res.site_prob.get(i).copied().unwrap_or(0.0))
                            .fold(f64::INFINITY, f64::min),
                    )
                } else {
                    None
                };
                c_own_site.push(own_site);
                c_loc.push(matches!(
                    res.status,
                    status::LOCALISED | status::UNAMBIGUOUS
                ));
                c_ondecoy.push(res.on_decoy[b]);
            }
            _ => {
                c_best.push(None);
                c_sites.push(None);
                c_own_prob.push(None);
                c_own_site.push(None);
                c_loc.push(false);
                c_ondecoy.push(false);
            }
        }
    }
    let n_groups_1pct = rows
        .iter()
        .zip(&a.isomer_group_q)
        .filter(|(r, &q)| !r.decoy && q <= 0.01)
        .count() as u64;
    let written = write_table_hashed(
        p.out,
        vec![
            Col::U32(
                "candidate_id".into(),
                rows.iter().map(|r| r.candidate_id).collect(),
            ),
            Col::U32("source".into(), rows.iter().map(|r| r.source).collect()),
            Col::Str(
                "peptidoform".into(),
                rows.iter().map(|r| r.pform.clone()).collect(),
            ),
            Col::I32("charge".into(), rows.iter().map(|r| r.charge).collect()),
            Col::Str(
                "label".into(),
                rows.iter()
                    .map(|r| if r.decoy { "decoy" } else { "target" }.to_string())
                    .collect(),
            ),
            Col::Str(
                "protein".into(),
                rows.iter().map(|r| r.protein.clone()).collect(),
            ),
            Col::F64("apex_rt".into(), rows.iter().map(|r| r.apex_rt).collect()),
            Col::F64("score".into(), rows.iter().map(|r| r.score).collect()),
            Col::F64(
                "run_psm_q".into(),
                rows.iter().map(|r| r.run_psm_q).collect(),
            ),
            Col::Str(
                "localised_mod".into(),
                rows.iter().map(|r| cfg.mods[r.modi].clone()).collect(),
            ),
            Col::U32("isomer_group_id".into(), a.group_of.clone()),
            Col::F64("isomer_group_q".into(), a.isomer_group_q.clone()),
            Col::OptI32("isomer_peak_id".into(), c_peak),
            Col::Bool("is_peak_representative".into(), c_rep),
            Col::U32("n_hypotheses".into(), c_nhyp),
            Col::OptStr("best_site_peptidoform".into(), c_best),
            Col::OptStr("site_probabilities".into(), c_sites),
            Col::OptF64("min_site_prob".into(), c_min),
            Col::OptF64("peptidoform_probability".into(), c_own_prob),
            Col::OptF64("own_site_prob".into(), c_own_site),
            Col::Bool("localised".into(), c_loc),
            Col::Bool("on_decoy_residue".into(), c_ondecoy),
            Col::U32("n_sdi".into(), c_nsdi),
            Col::U32("n_sdi_observed".into(), c_nobs),
            Col::OptF64("delta_loglik".into(), c_dll),
            Col::OptF64("site_flr_model".into(), c_flrm),
            Col::OptF64("site_flr_decoy".into(), c_flrd),
            Col::Str("status".into(), c_status),
            Col::U32("n_common".into(), c_ncom),
            Col::U32("n_common_observed".into(), c_ncom_obs),
            Col::OptF64("peak_rt_lo".into(), c_lo),
            Col::OptF64("peak_rt_hi".into(), c_hi),
            Col::OptStr("hypothesis_sites".into(), c_hyps),
            Col::ListF64("hypothesis_loglik".into(), c_ll),
        ],
    )?;

    // --- report ---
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
    let mut stats = BTreeMap::new();
    stats.insert("rows".into(), json!(m));
    stats.insert("peaks".into(), json!(peaks.len()));
    stats.insert("target_peaks".into(), json!(target_peaks().count()));
    stats.insert(
        "target_peaks_localised".into(),
        json!(count_status(status::LOCALISED)),
    );
    stats.insert(
        "target_peaks_ambiguous".into(),
        json!(count_status(status::AMBIGUOUS)),
    );
    stats.insert(
        "target_peaks_decoy_residue".into(),
        json!(count_status(status::DECOY_RESIDUE)),
    );
    stats.insert(
        "target_peaks_unambiguous".into(),
        json!(count_status(status::UNAMBIGUOUS)),
    );
    stats.insert(
        "target_peaks_too_many_hypotheses".into(),
        json!(count_status(status::TOO_MANY)),
    );
    stats.insert(
        "target_peaks_no_spectra".into(),
        json!(count_status(status::NO_SPECTRA)),
    );
    stats.insert("target_peaks_with_a_choice".into(), json!(ambiguous));
    stats.insert(
        "localisation_rate".into(),
        json!(share(localised_amb, ambiguous)),
    );
    stats.insert(
        "site_flr_model_at_threshold".into(),
        json!(at_threshold.map(|f| f.0)),
    );
    stats.insert(
        "site_flr_decoy_at_threshold".into(),
        json!(at_threshold.and_then(|f| f.1)),
    );
    stats.insert("candidate_to_decoy_residue_ratio".into(), json!(a.ratio));
    stats.insert("detection_rate_by_class".into(), json!(a.global_d));
    stats.insert("false_presence_rate_by_class".into(), json!(a.global_f));
    stats.insert("isomer_groups_at_1pct".into(), json!(n_groups_1pct));
    stats.insert("fragment_tol_ppm".into(), json!(a.tol_used));
    stats.insert("temperature".into(), temp.report());
    stats.insert("peak_rule".into(), json!(peak_rule_name(a.peak_rule)));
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
            "source": a.source,
            "mods": cfg.mods,
            "candidate_residues": a.rules
                .iter()
                .map(|m| String::from_utf8_lossy(&m.residues).into_owned())
                .collect::<Vec<_>>(),
            "n_term": a.rules.iter().map(|m| m.n_term.name()).collect::<Vec<_>>(),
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
        elapsed_ms,
    }
    .write_for(p.out)?;
    info!(
        out = p.out,
        rows = m,
        peaks = peaks.len(),
        with_a_choice = ambiguous,
        localised = localised_amb,
        isomer_groups_at_1pct = n_groups_1pct,
        temperature = temp.value,
        analyse_ms = a.analyse_ms as u64,
        elapsed_ms = elapsed_ms as u64,
        "localise: done"
    );
    Ok(LocaliseSummary {
        written,
        rows: m as u64,
        peaks: peaks.len() as u64,
        ambiguous_target_peaks: ambiguous,
        localised_target_peaks: localised_amb,
        isomer_groups_at_1pct: n_groups_1pct,
        temperature: temp.value,
    })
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
fn site_string(s: &Split, positions: &[usize], sp: &[f64]) -> String {
    positions
        .iter()
        .map(|&i| format!("{}:{:.4}", s.slot_label(i), sp[i]))
        .collect::<Vec<_>>()
        .join(";")
}

impl PeakResult {
    /// Of the placements a wrong call of this peak can land on (every placement but the
    /// right one, which is a real one), the share off the decoy residue and the share on it:
    /// `(C(R, k) - 1, C(R + D, k) - C(R, k)) / (C(R + D, k) - 1)` for `k` sites on `R` real
    /// and `D` decoy-residue positions, read off the enumerated placements.
    fn error_shares(&self) -> (f64, f64) {
        let wrong = self.hyps.len().saturating_sub(1);
        if wrong == 0 {
            return (0.0, 0.0);
        }
        let real = self.n_real.saturating_sub(1);
        let decoy = self.hyps.len() - self.n_real;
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
