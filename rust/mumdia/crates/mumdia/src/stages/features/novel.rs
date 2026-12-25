//! Extended feature family: novel.
//!
//! Seed corroboration, precursor/charge metadata, and count/intensity
//! summaries. Contract: `NAMES` and `values(&Evidence)` return the same number
//! of items in the same order. Names are globally unique, snake_case, and
//! append-only (part of the frozen extended feature schema). See the `Evidence`
//! struct in `stages/features.rs` for the available per-PSM evidence.
//!
//! Sequence-dependent features from the plan (`n_missed_cleavages`,
//! `frac_missed_cleavages`, `cterm_is_lys`, `cterm_is_arg`, `n_modifications`)
//! are skipped: the `Evidence` struct carries only `seq_len`, not the stripped
//! sequence or the ProForma modification list, so their evidence is unavailable.
use super::Evidence;
use crate::stats::fin as finite;
use mumdia_core::constants::PROTON;

pub const NAMES: &[&str] = &[
    "log_seed_hyperscore",
    "seed_hyperscore_per_matched",
    "seed_identified",
    "peptide_length",
    "precursor_charge",
    "charge_is_2",
    "charge_is_3",
    "charge_is_4plus",
    "precursor_mass",
    "log_total_matched_intensity",
    "n_matched_frags",
    "n_predicted_frags",
];

pub(super) fn values_into(e: &Evidence, _scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    // Seed corroboration.
    let log_seed_hyperscore = (1.0 + e.seed_score.max(0.0)).ln();
    let seed_hyperscore_per_matched = e.seed_score / (e.n_matched.max(1) as f64);
    let seed_identified = e.seed_identified;

    // Peptide / precursor metadata.
    let peptide_length = e.seq_len as f64;
    let precursor_charge = e.charge as f64;
    let charge_is_2 = if e.charge == 2 { 1.0 } else { 0.0 };
    let charge_is_3 = if e.charge == 3 { 1.0 } else { 0.0 };
    let charge_is_4plus = if e.charge >= 4 { 1.0 } else { 0.0 };
    // Neutral monoisotopic precursor mass. Guard nonsensical charge (<=0).
    let precursor_mass = if e.charge > 0 {
        (e.precursor_mz - PROTON) * (e.charge as f64)
    } else {
        0.0
    };

    // Matched apex intensity sum (only fragments observed at the apex).
    let matched_sum: f64 = e.obs_apex.iter().filter(|&&a| a > 0.0).sum();
    let log_total_matched_intensity = (1.0 + matched_sum.max(0.0)).ln();

    // Count passthroughs.
    let n_matched_frags = e.n_matched as f64;
    let n_predicted_frags = e.n_predicted as f64;

    out[0] = finite(log_seed_hyperscore);
    out[1] = finite(seed_hyperscore_per_matched);
    out[2] = finite(seed_identified);
    out[3] = finite(peptide_length);
    out[4] = finite(precursor_charge);
    out[5] = finite(charge_is_2);
    out[6] = finite(charge_is_3);
    out[7] = finite(charge_is_4plus);
    out[8] = finite(precursor_mass);
    out[9] = finite(log_total_matched_intensity);
    out[10] = finite(n_matched_frags);
    out[11] = finite(n_predicted_frags);
}
