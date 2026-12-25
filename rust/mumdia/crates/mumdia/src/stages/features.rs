//! Stage E `mumdia features` (docs/10_features.md).
//! Reads psms_extracted + chromatograms (+ MS1 apex isotopes carried on the
//! PSM rows) and computes a fixed, named, versioned feature vector per PSM.
//! The active feature set is config-driven (`minimal` or `rich`); its ordered
//! list is hashed into a `classifier_feature_schema_id` and written to a
//! companion `<features>.schema.json` so the classifier input is reproducible
//! and never applied under a mismatched set (docs/02_config_and_data_model.md).

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{anyhow, Context as _, Result};
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, Int32Array, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{FeatureSet, FeaturesConfig, ImFeatures, Q1FragTolerances};
use mumdia_core::constants::{ppm_diff, strip_decoy_prefix, PROTON};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{
    require_no_nulls, Col, ListF32, ScanOptions, StrBatch, StrInterner, TableFile, TableWriter,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{info, warn};

use crate::chromatograms::{Decoder, Layout, TraceCols};
use crate::stats::{cosine, pearson, pearson_pairs, pearson_vs, Centered};
use rayon::prelude::*;

// Extended feature battery (FeatureSet::Extended). One module per family; each
// exposes `NAMES: &[&str]` and `values(&Evidence) -> Vec<f64>` in matching order
// and length. The families are DIA-NN / OpenSWATH / AlphaDIA / MS2Rescore /
// OktoberFest analogs plus novel families. Kept separate so they can be built
// and reviewed independently; the registry below concatenates them in a fixed
// order that defines the extended schema.
mod apex_dispersion;
mod chromatographic;
mod coelution;
mod demix;
pub(crate) mod entropy;
pub(crate) mod im;
mod interference;
mod ion_series;
mod mass_accuracy;
mod mass_uncertainty;
mod ms1;
mod nonzero;
mod novel;
mod order_consistency;
mod peak_scans;
mod rt;
mod rt_window;
mod similarity;
mod window;

#[derive(Default)]
pub(super) struct FamilyScratch {
    pub(super) f0: Vec<f64>,
    pub(super) f1: Vec<f64>,
    pub(super) f2: Vec<f64>,
    pub(super) f3: Vec<f64>,
    pub(super) f4: Vec<f64>,
    pub(super) f5: Vec<f64>,
    pub(super) f6: Vec<f64>,
    pub(super) f7: Vec<f64>,
    pub(super) f8: Vec<f64>,
    pub(super) f9: Vec<f64>,
    pub(super) idx0: Vec<usize>,
    pub(super) idx1: Vec<usize>,
    pub(super) idx2: Vec<usize>,
    pub(super) u32_0: Vec<u32>,
    pub(super) u32_1: Vec<u32>,
    pub(super) i64_0: Vec<i64>,
    pub(super) items_0: Vec<(u32, f64, f64)>,
    pub(super) pts_0: Vec<(f64, f64)>,
    pub(super) pts_1: Vec<(f64, f64)>,
    pub(super) rows_tmp: Vec<Vec<f64>>,
}

type FamilyFn = fn(&Evidence, &mut FamilyScratch, &mut [f64]);

/// Ordered family registry. Order is part of the frozen feature schema; append
/// only. Each entry is (feature names, value function).
const FAMILIES: &[(&[&str], FamilyFn)] = &[
    (similarity::NAMES, similarity::values_into),
    (entropy::NAMES, entropy::values_into),
    (coelution::NAMES, coelution::values_into),
    (interference::NAMES, interference::values_into),
    (chromatographic::NAMES, chromatographic::values_into),
    (mass_accuracy::NAMES, mass_accuracy::values_into),
    (ion_series::NAMES, ion_series::values_into),
    (ms1::NAMES, ms1::values_into),
    (rt::NAMES, rt::values_into),
    (novel::NAMES, novel::values_into),
    (nonzero::NAMES, nonzero::values_into),
    (order_consistency::NAMES, order_consistency::values_into),
    (peak_scans::NAMES, peak_scans::values_into),
    (apex_dispersion::NAMES, apex_dispersion::values_into),
    (mass_uncertainty::NAMES, mass_uncertainty::values_into),
    (demix::NAMES, demix::values_into),
];

/// The registry ([`FAMILIES`]) with the fixed-window integrated family ([`window`]) and the
/// window-scaled RT error family ([`rt_window`]) appended. On by default since 2026-10-08;
/// `MUMDIA_WINDOW_FEATURES=0` / `MUMDIA_RTW_FEATURES=0` leave a family out, which restores
/// the previous schema. Read once per process: the `OnceLock` holds only these env-gated
/// families.
fn env_families() -> &'static [(&'static [&'static str], FamilyFn)] {
    static F: std::sync::OnceLock<Vec<(&'static [&'static str], FamilyFn)>> =
        std::sync::OnceLock::new();
    F.get_or_init(|| {
        let mut v = FAMILIES.to_vec();
        if std::env::var("MUMDIA_WINDOW_FEATURES").map_or(true, |x| x != "0") {
            v.push((window::NAMES, window::values_into));
        }
        if std::env::var("MUMDIA_RTW_FEATURES").map_or(true, |x| x != "0") {
            v.push((rt_window::NAMES, rt_window::values_into));
        }
        v
    })
}

/// The ion-mobility columns of the extended battery: none or the ion-mobility family
/// (`features/im.rs`). A plain `bool` converts to `Off` or `On`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImFamily {
    Off,
    On,
}

impl ImFamily {
    /// Whether the ion-mobility family is on.
    pub fn on(self) -> bool {
        self != ImFamily::Off
    }

    fn index(self) -> usize {
        match self {
            ImFamily::Off => 0,
            ImFamily::On => 1,
        }
    }
}

impl From<bool> for ImFamily {
    fn from(im: bool) -> ImFamily {
        if im {
            ImFamily::On
        } else {
            ImFamily::Off
        }
    }
}

/// The families of the extended set: [`env_families`], then the ion-mobility family
/// ([`im`]) when it is on. The switch is `features.im_features` as the run or
/// experiment resolved it ([`FeaturesConfig`]), passed down rather than latched here, so the schema id an orchestrator records, the features stage
/// and the rescore projection read one list. The lists are fixed for the process, so each
/// is built once.
fn families(im: impl Into<ImFamily>) -> &'static [(&'static [&'static str], FamilyFn)] {
    type Families = std::sync::OnceLock<Vec<(&'static [&'static str], FamilyFn)>>;
    static WITH_IM: Families = std::sync::OnceLock::new();
    match im.into() {
        ImFamily::Off => env_families(),
        ImFamily::On => WITH_IM.get_or_init(|| {
            let mut v = env_families().to_vec();
            v.push((im::NAMES, im::values_into));
            v
        }),
    }
}

/// Names already used by the Minimal/Rich sets, which the extended battery must
/// not shadow (a colliding extended feature is dropped, keeping the legacy one).
fn reserved_names() -> std::collections::HashSet<&'static str> {
    MINIMAL_FEATURES
        .iter()
        .chain(RICH_EXTRA.iter())
        .copied()
        .collect()
}

/// Extended-battery feature names as `&'static str`, registry order, globally
/// deduplicated: a name that repeats across families, or collides with a
/// Minimal/Rich name, is kept only on first appearance. This makes the schema
/// robust to independently-authored family modules reusing a name. Read off
/// [`extended_value_plan`], so names and values cannot drift apart.
fn extended_name_refs(im: impl Into<ImFamily>) -> Vec<&'static str> {
    let im = im.into();
    families(im)
        .iter()
        .zip(extended_value_plan(im))
        .flat_map(|((names, _), keep)| keep.iter().map(move |&i| names[i]))
        .collect()
}

/// Extended-battery feature names in registry order (deduplicated), with the ion-mobility
/// columns `im` names ([`ImFamily`]).
pub fn extended_names(im: impl Into<ImFamily>) -> Vec<String> {
    extended_name_refs(im)
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// Precomputed dedup plan for the extended battery: for each family, in registry
/// order, the local value indices that survive the reserved-name and global
/// first-appearance filter. This mask is a compile-time-static invariant, so it
/// is computed once (not rebuilt per PSM). [`extended_name_refs`] reads the
/// names off this plan, keeping names and values in lockstep.
fn extended_value_plan(im: impl Into<ImFamily>) -> &'static Vec<Vec<usize>> {
    let im = im.into();
    static PLAN: [std::sync::OnceLock<Vec<Vec<usize>>>; 2] =
        [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    PLAN[im.index()].get_or_init(|| {
        let reserved = reserved_names();
        let mut seen = std::collections::HashSet::new();
        let mut plan = Vec::with_capacity(families(im).len());
        for (names, _) in families(im) {
            let mut keep = Vec::new();
            for (i, &n) in names.iter().enumerate() {
                if reserved.contains(n) {
                    continue;
                }
                if seen.insert(n) {
                    keep.push(i);
                }
            }
            plan.push(keep);
        }
        plan
    })
}

fn max_family_len(im: impl Into<ImFamily>) -> usize {
    families(im)
        .iter()
        .map(|(names, _)| names.len())
        .max()
        .unwrap_or(0)
}

/// Compute the full extended battery for one PSM into `out`, reusing `family` and
/// `family_out` (length >= `max_family_len(im)`). Truncates if `out` is shorter than the
/// deduplicated count; pre-fills `family_out[..names.len()]` with `0.0` before each call.
fn extended_values_into(
    e: &Evidence,
    im: impl Into<ImFamily>,
    family: &mut FamilyScratch,
    family_out: &mut [f64],
    out: &mut [f64],
) {
    let im = im.into();
    let plan = extended_value_plan(im);
    let mut pos = 0usize;
    for ((names, f), keep) in families(im).iter().zip(plan) {
        if pos >= out.len() {
            break;
        }
        let buf = &mut family_out[..names.len()];
        buf.fill(0.0);
        f(e, family, buf);
        for &i in keep {
            if pos >= out.len() {
                break;
            }
            let v = buf[i];
            out[pos] = if v.is_finite() { v } else { 0.0 };
            pos += 1;
        }
    }
}

/// Compute the full extended battery for one PSM, in the same deduplicated order
/// as [`extended_name_refs`]. Each family returns exactly `NAMES.len()` values;
/// the registry applies the identical dedup predicate to values so names and
/// values stay in lockstep.
#[cfg(test)]
fn extended_values(e: &Evidence, im: impl Into<ImFamily>) -> Vec<f64> {
    let im = im.into();
    let plan = extended_value_plan(im);
    let total: usize = plan.iter().map(|keep| keep.len()).sum();
    let mut out = vec![0.0; total];
    let mut family = FamilyScratch::default();
    let mut family_out = vec![0.0; max_family_len(im)];
    extended_values_into(e, im, &mut family, &mut family_out, &mut out);
    out
}

/// The minimal feature set (docs/10_features.md).
pub const MINIMAL_FEATURES: &[&str] = &[
    "rt_error_abs",
    "rt_error_rel",
    "n_matched_fragments",
    "coelution_run",
    "log_apex_intensity",
    "frag_corr",
    "frag_cosine",
    "spectral_angle",
    "coelution_mean",
    "coelution_best",
    "n_coelution_above",
    "charge",
    "peptide_length",
    "n_proteins",
];

/// Additional features for the `rich`/`standard` set (docs/10_features.md).
pub const RICH_EXTRA: &[&str] = &[
    "library_norm_manhattan",
    "library_rmsd",
    "xcorr_coelution",
    "xcorr_shape",
    "sum_b_intensity",
    "sum_y_intensity",
    "diff_by_intensity",
    "n_b_ions",
    "n_y_ions",
    "weighted_mass_error",
    "mean_mass_error",
    "isotope_corr",
    "ms1_isom1_ratio",
    "log_mono_ms1",
    "has_ms1",
    "log_sn",
    "n_observations",
    "base_width_rt",
    "seed_score",
    "seed_identified",
    "matched_fraction",
    "profile_cos",
    "ref_corr",
    "best_ref_corr",
    "low_frag_coel",
    "evidence",
    "contrast_min",
    "resid_corr",
    "coel_clean",
    "shadow_frac",
];

/// The per-fragment Q1 decision family of scanning-quadrupole spectra
/// (`features.q1_fragment_features`): the psms_extracted v6 columns of the same names
/// (`extract.q1_fragments`), appended after every other column of the `extended` set.
pub const Q1F_FEATURES: &[&str] = &[
    "q1f_n_belong",
    "q1f_belong_share",
    "q1f_interfered_share",
    "q1f_offset_median",
    "q1f_offset_mad",
    "q1f_corr2d",
    "q1f_fit_resid",
    "q1f_centre",
];

/// The unfragmented-precursor family (`features.q1_precursor`, [`super::q1score`]): the
/// psms_extracted v8 columns of the same names, appended after every other column of the
/// `extended` set (after [`Q1F_FEATURES`] when that is on).
pub const Q1P_FEATURES: &[&str] = super::q1score::Q1P_COLUMNS;

/// The Q1-deconvolved evidence family (`features.q1_deconvolved`, [`super::q1dec`]): the
/// psms_extracted v8 columns of the same names, appended after [`q1m_features`] (before
/// [`Q1C_FEATURES`] when that is on).
pub const Q1D_FEATURES: &[&str] = super::q1dec::Q1D_COLUMNS;

/// The multi-scale Q1 family (`features.q1_multiscale`, [`super::q1score`]): the psms_extracted
/// v8 columns of the same names, with the precursor-referenced ones when `q1p` is on as well,
/// appended after [`Q1P_FEATURES`].
pub fn q1m_features(q1p: bool) -> Vec<&'static str> {
    super::q1score::q1m_columns(q1p)
}

/// The Q1-consistency family (`features.q1_consistency`, [`super::q1consist`]): the
/// per-fragment Q1 decisions of psms_extracted v6 read against each fragment's expected Q1
/// centre, appended last, after every other column of the `extended` set and every other
/// family that is on.
pub const Q1C_FEATURES: &[&str] = super::q1consist::NAMES;

/// The ordered active feature list for the configured set. `im` is the resolved
/// `features.im_features` ([`ImFamily`]): under `extended` it appends the ion-mobility
/// columns after the other families (`families`); the smaller sets have no family battery
/// and ignore it.
pub fn active_features(set: FeatureSet, im: impl Into<ImFamily>) -> Vec<String> {
    active_features_fam(set, im, Q1Families::default())
}

/// The switches of the families appended last under `extended`, in their order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Q1Families {
    /// `features.q1_fragment_features` ([`Q1F_FEATURES`]).
    pub q1f: bool,
    /// `features.q1_precursor` ([`Q1P_FEATURES`]).
    pub q1p: bool,
    /// `features.q1_multiscale` ([`q1m_features`]).
    pub q1m: bool,
    /// `features.q1_deconvolved` ([`Q1D_FEATURES`]).
    pub q1d: bool,
    /// `features.q1_consistency` ([`Q1C_FEATURES`]).
    pub q1c: bool,
}

impl Q1Families {
    /// The switches of a features configuration.
    pub fn of(cfg: &FeaturesConfig) -> Q1Families {
        Q1Families {
            q1f: cfg.q1_fragment_features.on(),
            q1p: cfg.q1_precursor.on(),
            q1m: cfg.q1_multiscale.on(),
            q1d: cfg.q1_deconvolved.on(),
            q1c: cfg.q1_consistency.on(),
        }
    }
}

/// [`active_features`] with every family switch ([`Q1Families`]): under `extended`, the
/// families it names appended last in its order, each only when on.
pub fn active_features_fam(
    set: FeatureSet,
    im: impl Into<ImFamily>,
    fam: Q1Families,
) -> Vec<String> {
    let Q1Families {
        q1f,
        q1p,
        q1m,
        q1d,
        q1c,
    } = fam;
    let mut v: Vec<String> = MINIMAL_FEATURES.iter().map(|s| s.to_string()).collect();
    if matches!(set, FeatureSet::Rich | FeatureSet::Extended) {
        v.extend(RICH_EXTRA.iter().map(|s| s.to_string()));
    }
    if matches!(set, FeatureSet::Extended) {
        v.extend(extended_names(im));
        // psms-derived (not an Evidence family): the co-elution peak-contest metrics.
        // A peak-borrowing decoy loses most contested intensity/fragments to the real
        // co-eluting peptide, so these three separate borrowers from genuine IDs.
        v.push("peak_contested_frac".to_string());
        v.push("peak_contested_count_frac".to_string());
        v.push("peak_apportioned_frac".to_string());
        // Cross-candidate charge-state corroboration (aggregated across the charge
        // states of one peptidoform, not visible to the per-PSM Evidence families):
        // a real peptide co-occurs at multiple charges more than a shift decoy.
        v.push("n_charge_states".to_string());
        v.push("charge_multi_flag".to_string());
        v.push("cross_charge_intensity_log".to_string());
        if q1f {
            v.extend(Q1F_FEATURES.iter().map(|s| s.to_string()));
        }
        if q1p {
            v.extend(Q1P_FEATURES.iter().map(|s| s.to_string()));
        }
        if q1m {
            v.extend(q1m_features(q1p).into_iter().map(|s| s.to_string()));
        }
        if q1d {
            v.extend(Q1D_FEATURES.iter().map(|s| s.to_string()));
        }
        if q1c {
            v.extend(Q1C_FEATURES.iter().map(|s| s.to_string()));
        }
    }
    v
}

/// The `q1p_*` and `q1m*` features a features configuration appends (the v8 columns it
/// reads), in feature order.
fn q1s_feature_names(cfg: &FeaturesConfig) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    if cfg.q1_precursor.on() {
        v.extend_from_slice(Q1P_FEATURES);
    }
    if cfg.q1_multiscale.on() {
        v.extend(q1m_features(cfg.q1_precursor.on()));
    }
    if cfg.q1_deconvolved.on() {
        v.extend_from_slice(Q1D_FEATURES);
    }
    v
}

/// The active feature list of a run's search pass, for the schema id an orchestrator
/// records: [`active_features_fam`] for the configuration, the ion-mobility switch resolved
/// for spectra that do (`has_im`) or do not carry 1/K0 (an orchestrator resolves it once,
/// `Config::resolve_im_features`, so `has_im` then changes nothing).
pub fn active_features_of(cfg: &mumdia_core::config::Config, has_im: bool) -> Vec<String> {
    let im = cfg.features.im_features.on(has_im);
    let mut v = active_features_fam(
        cfg.features.set,
        ImFamily::from(im),
        Q1Families::of(&cfg.features),
    );
    append_ms1_mass_err_features(&mut v, &cfg.features);
    v
}

/// Insert [`mass_accuracy::MS1_MASS_ERR_FEATURES`] under `extended` when
/// `features.ms1_mass_error` is on, before any trailing Q1 family so `Q1*` columns remain
/// strictly last and `active_features_of` and `run_chunked` stay in lockstep.
fn append_ms1_mass_err_features(cols: &mut Vec<String>, cfg: &FeaturesConfig) {
    if matches!(cfg.set, FeatureSet::Extended) && cfg.ms1_mass_error {
        let pos = cols
            .iter()
            .position(|c| {
                c.starts_with("q1f_")
                    || c.starts_with("q1p_")
                    || c.starts_with("q1m")
                    || c.starts_with("q1d_")
                    || c.starts_with("q1c_")
            })
            .unwrap_or(cols.len());
        cols.splice(
            pos..pos,
            mass_accuracy::MS1_MASS_ERR_FEATURES
                .iter()
                .map(|s| s.to_string()),
        );
    }
}

/// Read `params.effective_frag_tol_ppm` (fallback `20.0`) and `params.prec_tol_ppm` (fallback
/// `PREC_TOL_PPM`) from `<psms>.report.json`.
fn read_extract_mass_tols(psms_path: &str, dynamic_mass_tol: bool) -> (f64, f64) {
    let report = format!("{psms_path}.report.json");
    let parsed: Option<serde_json::Value> = std::path::Path::new(&report)
        .exists()
        .then(|| mumdia_io::json::read_json(&report).ok())
        .flatten();
    let param = |key: &str| {
        parsed
            .as_ref()
            .and_then(|v| v.get("params")?.get(key)?.as_f64())
            .filter(|v| v.is_finite() && *v > 0.0)
    };
    let eff_frag = if dynamic_mass_tol {
        match param("effective_frag_tol_ppm") {
            Some(v) => {
                info!(
                    effective_frag_tol_ppm = v,
                    report = %report,
                    "features: features.dynamic_mass_tol reading learned fragment tolerance"
                );
                v
            }
            None => {
                warn!(
                    report = %report,
                    "features: features.dynamic_mass_tol is on, but {report} has no positive \
                     effective_frag_tol_ppm; falling back to 20.0 ppm"
                );
                20.0
            }
        }
    } else {
        20.0
    };
    let prec = param("prec_tol_ppm").unwrap_or(mumdia_core::config::PREC_TOL_PPM);
    (eff_frag, prec)
}

/// Whether the ion-mobility family is on for the features stage reading `chromatograms`:
/// the resolved switch, or for an unresolved `auto` (a standalone `mumdia features`) the
/// TIMS predicate as extract copied it into the table's report
/// (`instrument::spectra_has_im`).
fn im_family_on(cfg: &FeaturesConfig, chromatograms: &str) -> bool {
    match cfg.im_features {
        ImFeatures::Auto => crate::instrument::spectra_has_im(chromatograms),
        f => f.on(false),
    }
}

pub fn feature_schema_id(cols: &[String]) -> String {
    mumdia_io::hash::blake3_str(&cols.join(","))
}

/// Companion schema record written next to features.parquet and carried forward.
#[derive(Serialize, Deserialize)]
pub struct FeatureSchema {
    pub feature_columns: Vec<String>,
    pub schema_id: String,
}

impl FeatureSchema {
    pub fn read(artifact_path: &str) -> Result<FeatureSchema> {
        let companion = format!("{artifact_path}.schema.json");
        match mumdia_io::json::read_json::<FeatureSchema>(&companion) {
            Ok(s) => Ok(s),
            Err(e) => {
                // The companion is a convenience, not the source of truth: the feature
                // column list is recoverable from the parquet's own schema (every column
                // that is not one of the fixed metadata columns). A missing/corrupt
                // companion used to abort the run outright -- observed this session when a
                // competed table was rewritten by an external tool that did not know to
                // copy the sidecar. Reconstruct instead, and say so.
                // Footer only: the column list lives in the parquet metadata, so there is
                // no reason to decode ~390 columns of data to read their names.
                let names = mumdia_io::table::column_names(artifact_path).with_context(|| {
                    format!(
                        "reading {companion} failed ({e}) and the artifact itself could \
                         not be read to reconstruct the feature schema"
                    )
                })?;
                let feature_columns: Vec<String> = names
                    .into_iter()
                    .filter(|c| !NON_FEATURE_COLUMNS.contains(&c.as_str()))
                    .collect();
                if feature_columns.is_empty() {
                    anyhow::bail!(
                        "reading {companion} failed ({e}) and {artifact_path} contains no \
                         feature columns to reconstruct it from"
                    );
                }
                tracing::warn!(
                    companion = %companion,
                    n_features = feature_columns.len(),
                    "feature schema companion unreadable; reconstructed the feature list \
                     from the artifact's own parquet schema"
                );
                // schema_id is provenance only; mark it as reconstructed rather than
                // inventing a hash that would collide with a real one.
                Ok(FeatureSchema {
                    feature_columns,
                    schema_id: "reconstructed-from-parquet".to_string(),
                })
            }
        }
    }
}

/// Columns of a competed/features artifact that are metadata, not rescoring features.
/// Used to reconstruct a feature list when the `.schema.json` companion is missing.
///
/// Verified against a real artifact: excluding exactly these reproduces the recorded
/// `feature_columns` list byte-for-byte. Two traps this encodes: `charge` IS a feature
/// (carried as an f64), while `elution_lo`/`elution_hi` are peak-bound metadata carried
/// for quantification, not features. Getting either wrong changes the trained population.
pub const NON_FEATURE_COLUMNS: &[&str] = &[
    "candidate_id",
    "peptidoform_id",
    "base_peptide_id",
    "peptidoform",
    "protein",
    "label",
    "precursor_mz",
    "prelim_score",
    "apex_rt",
    "elution_lo",
    "elution_hi",
    "peak_rank",
    "source",
    "unique_evidence",
];

/// The feature columns that `features.parquet` (schema v2) and `psms_competed.parquet`
/// (schema v4) keep as Float64. Every other feature column is stored as Float32.
///
/// Every classifier narrows every feature to f32 before it sees it: the native
/// `FeatureMatrix` is flat f32 and the sidecar handoff is Float32, both built by `v as
/// f32`. Storing a feature as `v as f32` therefore hands the rescorer the value it used
/// before, bit for bit, at half the bytes. The columns listed here are the ones something
/// reads as f64 BEFORE that narrowing, so they keep their width:
///
/// - `charge` is compete's `peptidoform_charge` key and rescore's scored charge (a small
///   integer, exact in f32 too, kept so neither reader changes);
/// - `n_matched_fragments`, `unique_fragment_count`, `peak_contested_frac` and
///   `contested_frac` feed compete's opt-in `unique_evidence` estimate
///   `n * (1 - c)`, computed in f64, where an f32 `c` could move a value that sits
///   exactly on the integer threshold.
///
/// This build writes neither `unique_fragment_count` nor `contested_frac` as a feature;
/// they are listed so that an artifact carrying them keeps them at full width.
pub const F64_FEATURE_COLUMNS: &[&str] = &[
    "charge",
    "n_matched_fragments",
    "unique_fragment_count",
    "peak_contested_frac",
    "contested_frac",
];

/// Whether the feature column `name` is stored as Float64 ([`F64_FEATURE_COLUMNS`]) rather
/// than Float32.
pub fn feature_stored_as_f64(name: &str) -> bool {
    F64_FEATURE_COLUMNS.contains(&name)
}

/// The Arrow type the feature column `name` is stored as in `features.parquet` v2 and
/// `psms_competed.parquet` v4.
pub fn feature_storage_type(name: &str) -> arrow::datatypes::DataType {
    if feature_stored_as_f64(name) {
        arrow::datatypes::DataType::Float64
    } else {
        arrow::datatypes::DataType::Float32
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only: write every feature column as Float64, the layout of `features.parquet`
    /// v1. The two golden digests are claims about the f64 feature values of earlier
    /// commits, so they are still checked on this layout, and the v2 file is then checked
    /// against it narrowed. Per thread, because the harness runs tests concurrently and the
    /// columns are assembled on the thread that calls the stage.
    static V1_LAYOUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the writer stores the feature column `name` as Float64: the kept columns, and in
/// a test that asked for the v1 layout, every column.
fn writes_as_f64(name: &str) -> bool {
    #[cfg(test)]
    if V1_LAYOUT.with(|v| v.get()) {
        return true;
    }
    feature_stored_as_f64(name)
}

fn peptide_length(peptidoform: &str) -> i32 {
    // Strip the decoy marker so its letters (D,E,C,O,Y) are not counted as residues.
    // seq_len feeds the peptide_length feature and length-normalized features (e.g.
    // mean_matched_ordinal_norm), so a decoy-only +5 offset is a target/decoy label leak.
    let peptidoform = strip_decoy_prefix(peptidoform);
    let mut n = 0;
    let mut in_brackets = false;
    for c in peptidoform.chars() {
        match c {
            '[' => in_brackets = true,
            ']' => in_brackets = false,
            c if c.is_ascii_alphabetic() && !in_brackets => n += 1,
            _ => {}
        }
    }
    n
}

/// Stage B marks unavailable RT calibration as NaN when fewer than two anchors
/// exist. Treat that sentinel as no RT evidence instead of allowing NaN to
/// contaminate the feature matrix or preliminary competition score.
fn calibrated_rt_error(apex_rt: f64, rt_pred_cal: f64) -> f64 {
    if apex_rt.is_finite() && rt_pred_cal.is_finite() {
        (apex_rt - rt_pred_cal).abs()
    } else {
        0.0
    }
}

/// One chromatogram row as the feature code sees it. The trace slices and the fragment
/// name are borrowed from the chunk store ([`ChromChunk`]), which owns one flat buffer
/// per array instead of a `Vec` per row, and shares one RT axis across the rows of a
/// candidate (extract samples every fragment of a candidate on the same window grid).
#[derive(Clone, Copy)]
struct ChromRow<'a> {
    frag_name: &'a str,
    frag_mz: f64,
    frag_obs_mz: f64,
    pred_int: f32,
    rt: &'a [f32],
    inten: &'a [f32],
    /// Per-point 1/K0 parallel to `inten` (a 4D chromatogram table, schema v3 or v4, read
    /// for the ion-mobility family), empty when not read.
    im: &'a [f32],
}

/// `rows` cut to the RT window `[lo, hi]` ([`crate::chromatograms::window_span`]): what the
/// features read from a table whose traces reach beyond the window (a trace pad, recorded in
/// the table's report). Every feature then sees the points it sees without the pad. A window
/// with a NaN bound leaves the rows as they are.
fn clip_rows<'a>(rows: &[ChromRow<'a>], lo: f64, hi: f64) -> Vec<ChromRow<'a>> {
    if lo.is_nan() || hi.is_nan() {
        return rows.to_vec();
    }
    rows.iter()
        .map(|r| {
            let span = crate::chromatograms::window_span(r.rt, lo, hi);
            let cut = |v: &'a [f32]| -> &'a [f32] {
                if v.len() == r.rt.len() {
                    &v[span.clone()]
                } else {
                    v
                }
            };
            ChromRow {
                rt: &r.rt[span.clone()],
                inten: cut(r.inten),
                im: cut(r.im),
                ..*r
            }
        })
        .collect()
}

#[inline]
fn angle_from_cos(cos: f64) -> f64 {
    let c = cos.clamp(-1.0, 1.0);
    1.0 - 2.0 * c.acos() / std::f64::consts::PI
}

fn resize_vec2d_pooled(v: &mut Vec<Vec<f64>>, pool: &mut Vec<Vec<f64>>, k: usize) {
    while v.len() > k {
        if let Some(mut inner) = v.pop() {
            inner.clear();
            pool.push(inner);
        }
    }
    while v.len() < k {
        v.push(pool.pop().unwrap_or_default());
    }
}

/// One PSM's fragment traces on a single union RT axis: `axis_full` ascending and
/// deduplicated, `traces_full[i]` the intensities of row `i` sampled on it (zero where
/// that row has no point).
///
/// Both feature paths need exactly this, and both used to rebuild it independently, each
/// row through its own `HashMap<u32, f32>` keyed on the RT bit pattern -- two maps per
/// fragment per PSM. It is built once per PSM now and handed to both.
#[derive(Default)]
struct TraceAlign {
    axis_full: Vec<f32>,
    traces_full: Vec<Vec<f64>>,
    /// True when `axis_full` is every non-empty row's own strictly ascending RT axis, so
    /// per-point 1/K0 can be sliced directly over the elution peak without a map or full copy.
    shared_axis: bool,
}

/// Build the union alignment of a PSM's rows into `al`, reusing inner buffers from `pool`
/// and `map`. Uses the shared-axis fast path when it applies and union-and-map otherwise.
fn align_traces_into(
    rows: &[ChromRow],
    al: &mut TraceAlign,
    pool: &mut Vec<Vec<f64>>,
    map: &mut HashMap<u32, f32>,
) {
    if !align_shared_axis_into(rows, al, pool) {
        align_union_into(rows, al, pool, map);
    }
}

/// Build the union alignment of a PSM's rows, by the shared-axis fast path when it
/// applies and by the union-and-map build otherwise.
#[cfg(test)]
fn align_traces(rows: &[ChromRow]) -> TraceAlign {
    let mut al = TraceAlign::default();
    let mut pool = Vec::new();
    let mut map = HashMap::new();
    align_traces_into(rows, &mut al, &mut pool, &mut map);
    al
}

/// Fast path: every row with a trace samples the SAME stored axis, and that axis is
/// strictly ascending. This is the normal case -- [`ChromChunk::axis_for`] stores one
/// axis per candidate because extract samples every fragment of a candidate on the same
/// window grid -- and then the union axis IS that slice and every per-fragment map is
/// the identity, so the sort, the dedup and the maps are all pure overhead.
///
/// Returns `false` unless the precondition holds, and the two builds then agree bit for
/// bit: sorting and deduplicating a strictly ascending axis returns it unchanged, and
/// looking a row's own RT value up in its own map returns that row's intensity at the
/// same position. A row with no trace at all gets zeros either way (its map is empty).
///
/// "Same axis" is decided by VALUE, not by provenance. Comparing bit patterns rather than
/// `==` keeps `-0.0` and `+0.0` distinct, so the accepted set is the one the union build
/// reproduces exactly.
fn align_shared_axis_into(
    rows: &[ChromRow],
    al: &mut TraceAlign,
    pool: &mut Vec<Vec<f64>>,
) -> bool {
    let mut shared: Option<&[f32]> = None;
    for r in rows {
        if r.rt.is_empty() {
            continue;
        }
        // A row whose value count does not match its axis is aligned by the map build,
        // which truncates or zero-fills; that is rare enough not to be worth mirroring.
        if r.rt.len() != r.inten.len() {
            return false;
        }
        match shared {
            None => shared = Some(r.rt),
            Some(a) => {
                if a.len() != r.rt.len() {
                    return false;
                }
                if !std::ptr::eq(a.as_ptr(), r.rt.as_ptr())
                    && !a.iter().zip(r.rt).all(|(x, y)| x.to_bits() == y.to_bits())
                {
                    return false;
                }
            }
        }
    }
    let Some(axis) = shared else {
        return false;
    };
    // Strictly ascending rules out the two cases the sort-and-dedup build would change:
    // an out-of-order axis, and repeated RT values (where the map keeps the last).
    if !axis.windows(2).all(|w| w[0] < w[1]) {
        return false;
    }
    al.axis_full.clear();
    al.axis_full.extend_from_slice(axis);
    resize_vec2d_pooled(&mut al.traces_full, pool, rows.len());
    for (dst, r) in al.traces_full.iter_mut().zip(rows) {
        dst.clear();
        if r.rt.is_empty() {
            dst.resize(axis.len(), 0.0);
        } else {
            dst.reserve(r.inten.len());
            dst.extend(r.inten.iter().map(|&v| v as f64));
        }
    }
    al.shared_axis = true;
    true
}

#[cfg(test)]
fn align_shared_axis(rows: &[ChromRow]) -> Option<TraceAlign> {
    let mut al = TraceAlign::default();
    let mut pool = Vec::new();
    align_shared_axis_into(rows, &mut al, &mut pool).then_some(al)
}

/// General path: the sorted, deduplicated union of every row's RT values, with each row
/// resampled onto it through a bit-pattern-keyed map.
fn align_union_into(
    rows: &[ChromRow],
    al: &mut TraceAlign,
    pool: &mut Vec<Vec<f64>>,
    map: &mut HashMap<u32, f32>,
) {
    al.axis_full.clear();
    for r in rows {
        al.axis_full.extend_from_slice(r.rt);
    }
    al.axis_full.sort_by(|a, b| a.total_cmp(b));
    // By bit pattern, the key of the maps below (and what `align_shared_axis_into` compares):
    // `dedup()` uses `==`, under which -0.0 equals +0.0, so it kept -0.0 alone and every
    // row's point at +0.0 then missed its lookup, and under which a NaN equals nothing, so
    // every NaN stayed.
    al.axis_full.dedup_by(|a, b| a.to_bits() == b.to_bits());
    resize_vec2d_pooled(&mut al.traces_full, pool, rows.len());
    for (dst, r) in al.traces_full.iter_mut().zip(rows) {
        map.clear();
        for (&t, &v) in r.rt.iter().zip(r.inten.iter()) {
            map.insert(t.to_bits(), v);
        }
        dst.clear();
        dst.reserve(al.axis_full.len());
        dst.extend(
            al.axis_full
                .iter()
                .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0) as f64),
        );
    }
    al.shared_axis = false;
}

#[cfg(test)]
fn align_union(rows: &[ChromRow]) -> TraceAlign {
    let mut al = TraceAlign::default();
    let mut pool = Vec::new();
    let mut map = HashMap::new();
    align_union_into(rows, &mut al, &mut pool, &mut map);
    al
}

/// Per-PSM evidence handed to the extended feature families. All arrays are
/// f64. Fragment-indexed arrays share one order; time-series share `axis`
/// (elution-peak-bounded) or `axis_full` (whole extracted window). Built once
/// per PSM by `evidence_from` from the parts the chunked pass builds once
/// (`apex_intensities`, `peak_window`, `PeakTraces`), then scalar fields are
/// filled by the caller. `build_evidence` is the test-only wrapper that builds those
/// parts and calls `evidence_from` in one step.
/// The family modules in `stages/features/` read this and return feature values.
pub struct Evidence {
    /// RT axis (seconds) restricted to the detected elution peak.
    pub axis: Vec<f64>,
    /// Per-fragment intensity over `axis` (zero-filled), fragment order.
    pub traces: Vec<Vec<f64>>,
    /// Full extracted-window RT axis (seconds).
    pub axis_full: Vec<f64>,
    /// Per-fragment intensity over `axis_full`.
    pub traces_full: Vec<Vec<f64>>,
    /// Predicted (library) intensity per fragment.
    pub pred: Vec<f64>,
    /// Observed intensity at the apex scan per fragment.
    pub obs_apex: Vec<f64>,
    /// b-ion (true) vs y-ion (false) per fragment.
    pub is_b: Vec<bool>,
    /// Ion ordinal per fragment.
    pub ordinal: Vec<u32>,
    /// Fragment charge per fragment.
    pub frag_charge: Vec<u32>,
    /// Theoretical fragment m/z per fragment.
    pub frag_mz: Vec<f64>,
    /// Intensity-weighted observed fragment m/z per fragment.
    pub frag_obs_mz: Vec<f64>,
    /// Signed mass error (ppm) per fragment.
    pub mass_err_ppm: Vec<f64>,
    /// Index of the apex within `axis`.
    pub apex_idx: usize,
    /// Predicted-intensity-weighted reference elution profile over `axis`.
    pub ref_profile: Vec<f64>,
    /// The same profile over `axis_full`, and therefore `axis_full.len()` long: both
    /// readers index it with a position on that axis. Built once here instead of once in
    /// `coelution` and again in `interference`. Those two builds were bit-identical --
    /// both weight by the raw `pred[f]`, both accumulate fragment-outer and time-inner
    /// over `traces_full` -- so this is `weighted_reference_full` called once.
    /// `chromatographic` is NOT folded in: it clamps the weights at zero and falls back
    /// to an unweighted sum when they are all zero, which differs whenever a predicted
    /// intensity is negative (`index.rs` rejects only non-finite ones), so it keeps its
    /// own build.
    ///
    /// The length is a contract of `evidence_from` (the profile comes from
    /// `PeakTraces::new` over the same alignment), not of the type, so both readers
    /// CHECK it and rebuild rather than trust it: this struct is `pub` with `pub` fields,
    /// several test fixtures fill it with `vec![]`, and a short profile would degrade
    /// silently rather than fail (see the comment in `interference::values`).
    pub ref_profile_full: Vec<f64>,
    /// The pairwise and reference correlations several families and `fragment_features`
    /// all computed from `traces`, `ref_profile`, `traces_full` and `ref_profile_full`,
    /// computed once per PSM by `PairStats::new` from exactly those fields. `Some` only
    /// from `evidence_from`; a reader uses it when its shape matches the evidence it is
    /// reading (`PairStats::fits`) and computes the value itself otherwise, which is
    /// what the `vec![]`-filled test fixtures (with `None`) exercise.
    pub pair_stats: Option<PairStats>,
    // --- scalars (filled by the caller after build) ---
    pub apex_rt: f64,
    pub rt_pred_cal: f64,
    /// The candidate's RT window (`extract.emit_rt_window`) and the run's global half-width
    /// (the smallest half-width over all candidates); NaN when the table lacks them.
    pub rt_lo: f64,
    pub rt_hi: f64,
    pub rt_w_global: f64,
    pub rt_err: f64,
    pub gradient: f64,
    pub precursor_mz: f64,
    pub charge: i32,
    pub seq_len: i32,
    pub n_matched: i32,
    pub n_predicted: i32,
    pub seed_score: f64,
    pub seed_identified: f64,
    pub apex_intensity: f64,
    // --- MS1 apex isotopes (None when no MS1 provided) ---
    pub ms1_mono: Option<f64>,
    pub ms1_iso1: Option<f64>,
    pub ms1_iso2: Option<f64>,
    pub ms1_isom1: Option<f64>,
    /// MS1 isotope XICs [mono, +1, +2] resampled onto `axis`. Populated when the
    /// extract stage emits MS1 window-grid chromatograms (default on with MS1).
    pub ms1_xic: Vec<Vec<f64>>,
    /// Opt-in `ms1_precursor_features` gate (config). When false the ms1 family's
    /// `ms1_isotope_height_corr` returns 0.0 (default), keeping the vector effect
    /// unchanged; when true it computes the apex-isotope Pearson.
    pub ms1_precursor_features: bool,
    /// Spectrum-centric demix features (D2), from the extract stage. All 0 unless
    /// `extract.emit_demix_features` populated the columns.
    pub deconv_explained: f64,
    pub deconv_active: f64,
    pub deconv_share: f64,
    pub deconv_max_collin: f64,
    pub deconv_shadow: f64,
    /// The 1/K0 evidence of extract (psms_extracted v4), `None` where it is missing (3D
    /// data, a table older than v4, or the ion-mobility family off): the apex 1/K0, its
    /// fragment dispersion, the MS1 precursor's 1/K0 and the calibrated prediction.
    pub apex_im: Option<f64>,
    pub apex_im_mad: Option<f64>,
    pub ms1_apex_im: Option<f64>,
    pub im_pred_cal: Option<f64>,
    /// Per-fragment per-point 1/K0 over `axis` (0.0 where a point has none), fragment
    /// order; empty when the chromatograms carry no 1/K0 or it was not read.
    pub im_traces: Vec<Vec<f64>>,
    /// Learned or fallback fragment mass tolerance (ppm) read by `mass_accuracy` when
    /// `features.dynamic_mass_tol` is on (default `20.0`).
    pub frag_tol_ppm: f64,
}

/// Parse a fragment name like `b3`, `y7`, `b3^2` into (is_b, ordinal, charge).
fn parse_ion(name: &str) -> (bool, u32, u32) {
    let is_b = name.starts_with('b');
    let rest = name.get(1..).unwrap_or("");
    let (ord_str, chg) = match rest.split_once('^') {
        Some((o, c)) => (o, c.parse::<u32>().unwrap_or(1)),
        None => (rest, 1),
    };
    (is_b, ord_str.parse::<u32>().unwrap_or(0), chg)
}

/// Predicted-intensity-weighted reference profile over the FULL extraction window, with
/// the raw (unclamped) weights.
///
/// [`Evidence::ref_profile_full`] is this; the function exists so the one build is
/// written once and the equality of the two it replaced can be read off it. It reproduces
/// `interference`'s inline loop exactly (`for f in 0..k` under an `f < traces_full.len()`
/// guard, `n = x.len().min(t)`), and `coelution`'s `weighted_reference` whenever
/// `traces_full.len() == pred.len()` -- which the Evidence build guarantees
/// ([`PeakTraces::new`] and [`evidence_from`] take `al.traces_full` and `pred` from the
/// same `rows`, one entry per row), and which coelution's `has_full` guard requires
/// anyway. Fragment-outer, time-inner, so the f64 accumulation order is the old one.
fn weighted_reference_full(traces_full: &[Vec<f64>], pred: &[f64], t: usize) -> Vec<f64> {
    let mut r = vec![0.0f64; t];
    for (f, x) in traces_full.iter().enumerate().take(pred.len()) {
        let w = pred[f];
        for (dst, v) in r.iter_mut().zip(x.iter()) {
            *dst += w * v;
        }
    }
    r
}

/// Observed intensity at the scan nearest the apex, per row (the first of two equally near
/// scans, by the strict `<`), widened to f64. `fragment_features` and the Evidence build
/// each ran this K x T search over the same rows; the caller now runs it once per PSM and
/// hands the result to both.
fn apex_intensities_into(rows: &[ChromRow], apex_rt: f64, out: &mut Vec<f64>) {
    out.clear();
    out.reserve(rows.len());
    for r in rows {
        let mut best = 0.0f32;
        let mut bestd = f64::MAX;
        // Zipped: a row whose intensity list is shorter than its RT list ends there
        // instead of indexing past it.
        for (&rt, &inten) in r.rt.iter().zip(r.inten) {
            let d = (rt as f64 - apex_rt).abs();
            if d < bestd {
                bestd = d;
                best = inten;
            }
        }
        out.push(best as f64);
    }
}

#[cfg(test)]
fn apex_intensities(rows: &[ChromRow], apex_rt: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len());
    apex_intensities_into(rows, apex_rt, &mut out);
    out
}

/// The elution-peak window `lo..=hi` on the union axis: the walk down the smoothed
/// top-3-predicted profile from the apex-nearest scan; the whole axis below three points.
/// An empty axis has no window: `0..=0` is what comes back, which no slice of it holds, so
/// the callers return the default features before they get here.
#[allow(clippy::too_many_arguments)]
fn peak_window_into(
    axis_full: &[f32],
    traces_full: &[Vec<f64>],
    pred: &[f64],
    apex_rt: f64,
    frac: f64,
    grace: usize,
    ord: &mut Vec<usize>,
    prof_raw: &mut Vec<f64>,
    prof_smooth: &mut Vec<f64>,
) -> (usize, usize) {
    if axis_full.len() < 3 {
        return (0, axis_full.len().saturating_sub(1));
    }
    let ai = axis_full
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (**a as f64 - apex_rt)
                .abs()
                .total_cmp(&(**b as f64 - apex_rt).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    ord.clear();
    ord.extend(0..pred.len());
    ord.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(pred[a], pred[b]));
    let k3 = &ord[..ord.len().min(3)];
    prof_raw.clear();
    prof_raw
        .extend((0..axis_full.len()).map(|k| k3.iter().map(|&i| traces_full[i][k]).sum::<f64>()));
    smooth3_into(prof_raw, prof_smooth);
    peak_bounds(prof_smooth, ai, frac, grace)
}

#[cfg(test)]
fn peak_window(
    axis_full: &[f32],
    traces_full: &[Vec<f64>],
    pred: &[f64],
    apex_rt: f64,
    frac: f64,
    grace: usize,
) -> (usize, usize) {
    let mut ord = Vec::with_capacity(pred.len());
    let mut prof_raw = Vec::with_capacity(axis_full.len());
    let mut prof_smooth = Vec::with_capacity(axis_full.len());
    peak_window_into(
        axis_full,
        traces_full,
        pred,
        apex_rt,
        frac,
        grace,
        &mut ord,
        &mut prof_raw,
        &mut prof_smooth,
    )
}

/// Compact upper-triangular index for `0 <= a < b < k` into a `k * (k - 1) / 2` slice.
#[inline]
fn tri_idx(a: usize, b: usize, k: usize) -> usize {
    debug_assert!(a < b && b < k);
    a * (2 * k - 1 - a) / 2 + (b - a - 1)
}

/// The pairwise and fragment-vs-reference statistics of one PSM's peak-window traces,
/// computed once and read by `fragment_features` and the `coelution`, `interference`,
/// `ion_series` and `nonzero` families.
///
/// Pearson is exactly symmetric, so `corr(b, a)` serves a pair asked for the other way
/// round; the cross-correlation is not, and is stored packed upper-triangularly for `a < b`
/// only (`tri_idx`), the one order every reader uses.
#[derive(Default)]
pub struct PairStats {
    k: usize,
    np: usize,
    /// `k x k` row-major, `pearson(traces[a], traces[b])` off the diagonal, 1.0 on it.
    corr: Vec<f64>,
    /// Upper triangle (`a < b`, indexed by [`tri_idx`]), `best_xcorr_normed(traces[a], traces[b], 5, ..)`.
    xcorr: Vec<(i32, f64)>,
    /// `xcorr_norm(traces[f])`.
    norms: Vec<f64>,
    /// `pearson(traces[f], ref_profile)`.
    ref_corr: Vec<f64>,
    /// `pearson(traces_full[f], ref_profile_full)`, or empty when `traces_full` does not
    /// have one row per fragment.
    ref_corr_full: Vec<f64>,
}

impl PairStats {
    fn fill_from(
        &mut self,
        traces: &[Vec<f64>],
        np: usize,
        ref_profile: &[f64],
        traces_full: &[Vec<f64>],
        ref_profile_full: &[f64],
        pairs_buf: &mut Vec<f64>,
    ) {
        let k = traces.len();
        let n_pairs = k * k.saturating_sub(1) / 2;
        self.k = k;
        self.np = np;
        pairs_buf.clear();
        pairs_buf.reserve(n_pairs);
        pearson_pairs(traces, pairs_buf);
        debug_assert_eq!(pairs_buf.len(), n_pairs);
        self.norms.clear();
        self.norms.reserve(k);
        self.norms.extend(traces.iter().map(|t| xcorr_norm(t)));
        self.corr.clear();
        self.corr.resize(k * k, 0.0f64);
        self.xcorr.clear();
        self.xcorr.resize(n_pairs, (0i32, 0.0f64));
        let mut pi = 0usize;
        for a in 0..k {
            self.corr[a * k + a] = 1.0;
            for b in (a + 1)..k {
                let p = pairs_buf[pi];
                pi += 1;
                self.corr[a * k + b] = p;
                self.corr[b * k + a] = p;
                let idx = tri_idx(a, b, k);
                self.xcorr[idx] = best_xcorr_normed(
                    &traces[a],
                    &traces[b],
                    XCORR_MAXLAG as i32,
                    self.norms[a],
                    self.norms[b],
                );
            }
        }
        let rc = Centered::new(ref_profile);
        self.ref_corr.clear();
        self.ref_corr.reserve(k);
        self.ref_corr
            .extend(traces.iter().map(|t| pearson_vs(t, ref_profile, &rc)));
        self.ref_corr_full.clear();
        if traces_full.len() == k {
            let rfc = Centered::new(ref_profile_full);
            self.ref_corr_full.reserve(k);
            self.ref_corr_full.extend(
                traces_full
                    .iter()
                    .map(|t| pearson_vs(t, ref_profile_full, &rfc)),
            );
        }
    }

    #[cfg(test)]
    fn new(
        traces: &[Vec<f64>],
        np: usize,
        ref_profile: &[f64],
        traces_full: &[Vec<f64>],
        ref_profile_full: &[f64],
    ) -> PairStats {
        let mut st = PairStats::default();
        let mut pairs_buf = Vec::new();
        st.fill_from(
            traces,
            np,
            ref_profile,
            traces_full,
            ref_profile_full,
            &mut pairs_buf,
        );
        st
    }

    /// Whether these statistics describe `k` fragments on an `np`-point peak window. A
    /// reader checks it before trusting a read: `Evidence` has `pub` fields and could be
    /// assembled around statistics of other traces.
    pub(crate) fn fits(&self, k: usize, np: usize) -> bool {
        self.k == k && self.np == np
    }

    /// `pearson(traces[a], traces[b])`, either order; 1.0 when `a == b`.
    pub(crate) fn corr(&self, a: usize, b: usize) -> f64 {
        self.corr[a * self.k + b]
    }

    /// The `k x k` pair matrix, row-major, 1.0 on the diagonal.
    pub(crate) fn corr_matrix(&self) -> &[f64] {
        &self.corr
    }

    /// `best_xcorr(traces[a], traces[b], 5)` for `a < b`.
    pub(crate) fn xcorr(&self, a: usize, b: usize) -> (i32, f64) {
        debug_assert!(a < b, "the cross-correlation is stored for a < b only");
        self.xcorr[tri_idx(a, b, self.k)]
    }

    pub(crate) fn norms(&self) -> &[f64] {
        &self.norms
    }

    pub(crate) fn ref_corr(&self) -> &[f64] {
        &self.ref_corr
    }

    /// `pearson(traces_full[f], ref_profile_full)` per fragment, when it was computed.
    pub(crate) fn ref_corr_full(&self) -> Option<&[f64]> {
        (self.ref_corr_full.len() == self.k).then_some(&self.ref_corr_full[..])
    }
}

/// One PSM's elution-peak window and everything `fragment_features` and
/// [`evidence_from_into`] both need from it: the window, the traces sliced to it, the
/// predicted-intensity-weighted reference profile over it (clamped weights) and over the
/// whole window (raw weights), and the [`PairStats`].
#[derive(Default)]
struct PeakTraces {
    lo: usize,
    hi: usize,
    traces: Vec<Vec<f64>>,
    ref_profile: Vec<f64>,
    ref_profile_full: Vec<f64>,
    stats: PairStats,
}

impl PeakTraces {
    fn fill_from(
        &mut self,
        al: &TraceAlign,
        pred: &[f64],
        (lo, hi): (usize, usize),
        pool: &mut Vec<Vec<f64>>,
        pairs_buf: &mut Vec<f64>,
    ) {
        self.lo = lo;
        self.hi = hi;
        resize_vec2d_pooled(&mut self.traces, pool, al.traces_full.len());
        // `get`: the window of an empty axis (`0..=0`) is past its end, and gives no points.
        for (dst, src) in self.traces.iter_mut().zip(&al.traces_full) {
            dst.clear();
            if let Some(sl) = src.get(lo..=hi) {
                dst.extend_from_slice(sl);
            }
        }
        let np = al.axis_full.get(lo..=hi).map_or(0, |a| a.len());
        self.ref_profile.clear();
        self.ref_profile.resize(np, 0.0f64);
        for (fi, tr) in self.traces.iter().enumerate() {
            let w = pred[fi].max(0.0);
            for (dst, &x) in self.ref_profile.iter_mut().zip(tr.iter()).take(np) {
                *dst += w * x;
            }
        }
        let tf = al.axis_full.len();
        self.ref_profile_full.clear();
        self.ref_profile_full.resize(tf, 0.0f64);
        for (f, x) in al.traces_full.iter().enumerate().take(pred.len()) {
            let w = pred[f];
            for (dst, v) in self.ref_profile_full.iter_mut().zip(x.iter()) {
                *dst += w * v;
            }
        }
        self.stats.fill_from(
            &self.traces,
            np,
            &self.ref_profile,
            &al.traces_full,
            &self.ref_profile_full,
            pairs_buf,
        );
    }

    #[cfg(test)]
    fn new(al: &TraceAlign, pred: &[f64], win: (usize, usize)) -> PeakTraces {
        let mut pk = PeakTraces::default();
        let mut pool = Vec::new();
        let mut pairs_buf = Vec::new();
        pk.fill_from(al, pred, win, &mut pool, &mut pairs_buf);
        pk
    }
}

fn empty_evidence() -> Evidence {
    Evidence {
        axis: Vec::new(),
        traces: Vec::new(),
        axis_full: Vec::new(),
        traces_full: Vec::new(),
        pred: Vec::new(),
        obs_apex: Vec::new(),
        is_b: Vec::new(),
        ordinal: Vec::new(),
        frag_charge: Vec::new(),
        frag_mz: Vec::new(),
        frag_obs_mz: Vec::new(),
        mass_err_ppm: Vec::new(),
        apex_idx: 0,
        ref_profile: Vec::new(),
        ref_profile_full: Vec::new(),
        pair_stats: None,
        apex_rt: 0.0,
        rt_pred_cal: 0.0,
        rt_lo: f64::NAN,
        rt_hi: f64::NAN,
        rt_w_global: f64::NAN,
        rt_err: 0.0,
        gradient: 1.0,
        precursor_mz: 0.0,
        charge: 0,
        seq_len: 0,
        n_matched: 0,
        n_predicted: 0,
        seed_score: 0.0,
        seed_identified: 0.0,
        apex_intensity: 0.0,
        ms1_mono: None,
        ms1_iso1: None,
        ms1_iso2: None,
        ms1_isom1: None,
        ms1_xic: Vec::new(),
        ms1_precursor_features: false,
        deconv_explained: 0.0,
        deconv_active: 0.0,
        deconv_share: 0.0,
        deconv_max_collin: 0.0,
        deconv_shadow: 0.0,
        apex_im: None,
        apex_im_mad: None,
        ms1_apex_im: None,
        im_pred_cal: None,
        im_traces: Vec::new(),
        frag_tol_ppm: 20.0,
    }
}

/// Populate the trace-derived fields of `ev` from `rows`, `axis_full`, `shared_axis`,
/// `lo_i..=hi_i`, and `ms1_rows`, reusing `vec2d_pool`, `align_map`, and `ms1_map`.
/// The caller swaps `traces_full`, `traces`, `ref_profile`, `ref_profile_full`, `pred`,
/// `obs_apex`, and `pair_stats` into `ev` before calling and swaps them back after.
#[allow(clippy::too_many_arguments)]
fn fill_evidence_derived(
    ev: &mut Evidence,
    rows: &[ChromRow],
    axis_full: &[f32],
    shared_axis: bool,
    lo_i: usize,
    hi_i: usize,
    ms1_rows: &[ChromRow],
    apex_rt: f64,
    vec2d_pool: &mut Vec<Vec<f64>>,
    align_map: &mut HashMap<u32, f32>,
    ms1_map: &mut HashMap<u32, f32>,
) {
    let m = rows.len();
    ev.is_b.clear();
    ev.ordinal.clear();
    ev.frag_charge.clear();
    ev.frag_mz.clear();
    ev.frag_obs_mz.clear();
    ev.mass_err_ppm.clear();
    ev.is_b.reserve(m);
    ev.ordinal.reserve(m);
    ev.frag_charge.reserve(m);
    ev.frag_mz.reserve(m);
    ev.frag_obs_mz.reserve(m);
    ev.mass_err_ppm.reserve(m);
    for r in rows {
        let (b, o, c) = parse_ion(r.frag_name);
        ev.is_b.push(b);
        ev.ordinal.push(o);
        ev.frag_charge.push(c);
        ev.frag_mz.push(r.frag_mz);
        ev.frag_obs_mz.push(r.frag_obs_mz);
        ev.mass_err_ppm.push(ppm_diff(r.frag_obs_mz, r.frag_mz));
    }

    let peak_len = hi_i + 1 - lo_i;
    ev.axis.clear();
    ev.axis.reserve(peak_len);
    ev.axis
        .extend(axis_full[lo_i..=hi_i].iter().map(|&x| x as f64));
    ev.axis_full.clear();
    ev.axis_full.reserve(axis_full.len());
    ev.axis_full.extend(axis_full.iter().map(|&x| x as f64));

    // Per-point 1/K0 over the elution peak only (no `im_full` copy).
    if rows.iter().any(|r| !r.im.is_empty()) {
        resize_vec2d_pooled(&mut ev.im_traces, vec2d_pool, rows.len());
        if shared_axis {
            for (dst, r) in ev.im_traces.iter_mut().zip(rows) {
                dst.clear();
                if r.rt.is_empty() || r.im.len() != r.rt.len() {
                    dst.resize(peak_len, 0.0);
                } else {
                    dst.reserve(peak_len);
                    dst.extend(r.im[lo_i..=hi_i].iter().map(|&x| x as f64));
                }
            }
        } else {
            for (dst, r) in ev.im_traces.iter_mut().zip(rows) {
                dst.clear();
                dst.reserve(peak_len);
                if r.im.len() == r.rt.len() {
                    align_map.clear();
                    for (&t, &v) in r.rt.iter().zip(r.im.iter()) {
                        align_map.insert(t.to_bits(), v);
                    }
                    dst.extend(
                        axis_full[lo_i..=hi_i]
                            .iter()
                            .map(|t| *align_map.get(&t.to_bits()).unwrap_or(&0.0) as f64),
                    );
                } else {
                    dst.resize(peak_len, 0.0);
                }
            }
        }
    } else {
        resize_vec2d_pooled(&mut ev.im_traces, vec2d_pool, 0);
    }

    ev.apex_idx = ev
        .axis
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - apex_rt).abs().total_cmp(&(*b - apex_rt).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // MS1 isotope XICs [mono, +1, +2] sampled onto the elution peak.
    let axis_ascending = axis_full.windows(2).all(|w| w[0] < w[1]);
    let ms1_on_axis = |r: &ChromRow| -> bool {
        axis_ascending
            && r.rt.len() == axis_full.len()
            && r.inten.len() == r.rt.len()
            && r.rt
                .iter()
                .zip(axis_full)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    resize_vec2d_pooled(&mut ev.ms1_xic, vec2d_pool, 0);
    let mut ms1_count = 0usize;
    for name in ["ms1_mono", "ms1_iso1", "ms1_iso2"] {
        if let Some(r) = ms1_rows.iter().find(|r| r.frag_name == name) {
            let mut slot = vec2d_pool.pop().unwrap_or_default();
            slot.clear();
            slot.reserve(peak_len);
            if ms1_on_axis(r) {
                slot.extend(r.inten[lo_i..=hi_i].iter().map(|&v| v as f64));
            } else {
                ms1_map.clear();
                for (&t, &v) in r.rt.iter().zip(r.inten.iter()) {
                    ms1_map.insert(t.to_bits(), v);
                }
                slot.extend(
                    axis_full[lo_i..=hi_i]
                        .iter()
                        .map(|t| *ms1_map.get(&t.to_bits()).unwrap_or(&0.0) as f64),
                );
            }
            ev.ms1_xic.push(slot);
            ms1_count += 1;
        }
    }
    if ms1_count != 3 {
        resize_vec2d_pooled(&mut ev.ms1_xic, vec2d_pool, 0);
    }
    ev.apex_rt = apex_rt;
}

/// Build the trace-derived fields of [`Evidence`] from a PSM's chromatogram
/// rows (scalar fields default; the caller fills them), in one call.
#[cfg(test)]
fn build_evidence(
    rows: &[ChromRow],
    al: TraceAlign,
    ms1_rows: &[ChromRow],
    apex_rt: f64,
    frac: f64,
    grace: usize,
) -> Evidence {
    let obs = apex_intensities(rows, apex_rt);
    let pred: Vec<f64> = rows.iter().map(|r| r.pred_int as f64).collect();
    let win = peak_window(&al.axis_full, &al.traces_full, &pred, apex_rt, frac, grace);
    let peak = PeakTraces::new(&al, &pred, win);
    evidence_from(rows, al, obs, pred, peak, ms1_rows, apex_rt)
}

#[cfg(test)]
fn evidence_from(
    rows: &[ChromRow],
    al: TraceAlign,
    obs_apex: Vec<f64>,
    pred: Vec<f64>,
    peak: PeakTraces,
    ms1_rows: &[ChromRow],
    apex_rt: f64,
) -> Evidence {
    let mut ev = empty_evidence();
    let TraceAlign {
        axis_full,
        traces_full,
        shared_axis,
    } = al;
    let PeakTraces {
        lo: lo_i,
        hi: hi_i,
        traces,
        ref_profile,
        ref_profile_full,
        stats,
    } = peak;
    ev.traces_full = traces_full;
    ev.traces = traces;
    ev.ref_profile = ref_profile;
    ev.ref_profile_full = ref_profile_full;
    ev.pair_stats = Some(stats);
    ev.pred = pred;
    ev.obs_apex = obs_apex;
    let mut vec2d_pool = Vec::new();
    let mut align_map = HashMap::new();
    let mut ms1_map = HashMap::new();
    fill_evidence_derived(
        &mut ev,
        rows,
        &axis_full,
        shared_axis,
        lo_i,
        hi_i,
        ms1_rows,
        apex_rt,
        &mut vec2d_pool,
        &mut align_map,
        &mut ms1_map,
    );
    ev
}

pub struct FeaturesParams<'a> {
    pub psms: &'a str,
    pub chromatograms: &'a str,
    /// Optional seed_psms for search-engine corroboration features
    /// (docs/10_features.md).
    pub seed: Option<&'a str>,
    pub out: &'a str,
    pub out_pin: &'a str,
    pub cfg: &'a FeaturesConfig,
    /// The run's per-fragment Q1 decision tolerances (`cal.json`, `q1frag::read_model`),
    /// which `features.q1_consistency` reads; `None` elsewhere. With the family on and none
    /// given the stage is an error.
    pub q1_tolerances: Option<Q1FragTolerances>,
}

/// Chromatogram rows resident at once in the chunked feature pass. At the ~200-point
/// traces of a 2 h gradient a chunk of 2^20 rows is about 1 GiB of trace payload; the
/// whole-run store this replaced held 62.7 GiB at 31.1M rows on the HYE benchmark.
const CHUNK_CHROM_ROWS: usize = 1 << 20;

/// PSM rows resident at once in the same pass. A chunk closes on whichever limit binds
/// first, because the two quantities are only loosely related and the value buffers are
/// sized in PSM rows, not chromatogram rows.
///
/// The chunk was closed on chromatogram rows alone, while `ValueMatrix`, `ext_vals`,
/// `frag_feats`, `prelim`, `elu_lo` and `elu_hi` are all `rows_in_chunk = psm_hi - psm_lo`
/// long. The ratio between the two is data-dependent and unbounded: docs/27 measured
/// 2,603,894 PSM rows in 38 chunks, so 68,523 PSM rows per chunk at 15.3 chromatogram rows
/// each, and 387 x 68,523 x 8 = 212 MB of value matrix (the 0.21 GiB the stage reported).
/// At the engine default `top_n_fragments = 6` plus three MS1 rows the ratio is 9 and the
/// same constant gives 116,508 PSM rows per chunk; with `retain_top_peaks = 5`, which
/// multiplies PSM rows but not chromatogram rows (several PSM rows share one candidate's
/// traces), it gives 582,542 and about 5.2 GB in flight -- matrix, `ext_vals` and the
/// previous chunk still owned by the writer thread. 2^16 bounds that at ~203 MB per
/// matrix whatever the shape, and matches `FEATURE_ROW_GROUP_ROWS`, the row group the
/// writer buffers anyway.
///
/// It binds at the docs/27 shape (68,523 PSM rows per chunk against this 65,536, so 39
/// chunks rather than 38) and therefore moves production chunk boundaries. What that
/// preserves is the VALUES, and only the values: the third arm of
/// `extended_features_are_chunk_invariant` closes chunks on this limit and compares every
/// f64 column bit for bit. The features.parquet BYTES are NOT preserved, which is measured
/// rather than conceded -- a chunk is one `TableWriter::write_cols` call, and
/// `moving_a_chunk_boundary_moves_parquet_bytes_above_one_row_group` shows a 300,000-row
/// table written in 68,523-row calls differs from the same table written in one. Nothing
/// downstream of features reads those bytes; the artifact hash in the manifest is
/// provenance, and it moves. `ci/smoke.sh` cannot speak to this either way: it is orders
/// of magnitude below 65,536 PSM rows, so it runs one chunk with the limit and without it.
const CHUNK_PSM_ROWS: usize = 1 << 16;

/// Single-run ceiling for one resident `ChromChunk`'s estimated payload (512 MiB).
/// Standard 3D v2 chunks (<=65,536 PSMs) sit at ~170-430 MiB after compact trimmed storage,
/// preserving standard 3D single-run boundaries while capping wide RT windows, ZT Scan,
/// rt-bootstrap, and 4D ion-mobility runs.
const CHUNK_TRACE_BYTES_MAX: usize = 512 << 20;

/// Lower floor per chunk (32 MiB) to prevent excessive Parquet row-group overlap under high
/// concurrency on tight hosts.
const CHUNK_TRACE_BYTES_MIN: usize = 32 << 20;

/// Maximum share of available RAM headroom (`sched::MemoryReading::available`) dedicated to
/// all concurrent chains' resident chromatogram chunks (`chains * (loaders + 1)`).
const CHROM_STORE_MEM_FRACTION: f64 = 0.25;

/// Fixed per-row scalar/offset overhead in `ChromChunk::frag` (conservative upper bound for MS1).
const CHROM_ROW_FIXED_BYTES: usize = 56;

/// Rows per parquet row group of the features table: the encoder buffers
/// `rows x n_features x 8` bytes, so 2^16 rows of the 387-feature Extended set is
/// ~200 MB in flight instead of the writer default's ~3 GB.
const FEATURE_ROW_GROUP_ROWS: usize = 1 << 16;

/// Rows per column-major micro-block during fused compute+assembly (`64 * n_cols * 8` B,
/// ~235 KiB at 459 columns, fits inside L2).
const FUSE_BLOCK_ROWS: usize = 64;

/// Maximum outer rayon stripe size for fused compute+assembly (matches previous block bound).
const FUSE_STRIPE_MAX: usize = 2048;

/// Rows per decoded chromatogram batch. Matches the list-column batch size of the IO
/// layer, so a batch is tens of MB whatever the chunk size is.
const CHROM_BATCH_ROWS: usize = 1 << 12;

/// Interned fragment names. A chromatogram table has tens of millions of rows but only
/// a few dozen distinct names (`y1`..`y30`, `b1`.., `ms1_mono`..), so rows carry a name
/// id and each string is stored once.
#[derive(Clone, Default)]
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

/// One row's values as the chunk store receives them: a whole trace, or a v2 row's stored
/// trimmed run kept compact until a worker expands it via [`crate::chromatograms::append_dense`].
#[derive(Clone, Copy)]
enum Trace<'a> {
    Whole(&'a [f32]),
    Run {
        stored: &'a [f32],
        offset: u32,
        len: u32,
    },
}

impl<'a> Trace<'a> {
    /// Returns `(stored_slice, trace_offset, trace_len)` without expanding v2 zero margins.
    #[inline]
    fn stored_and_span(self) -> (&'a [f32], u32, u32) {
        match self {
            Trace::Whole(v) => (v, 0, v.len() as u32),
            Trace::Run {
                stored,
                offset,
                len,
            } => (stored, offset, len),
        }
    }
}

/// Marker for an empty trace: the row carries no RT axis at all (extract emits an empty
/// trace, not a zero-filled one, for a predicted fragment that was never observed).
const NO_AXIS: u32 = u32::MAX;

#[inline]
fn reserve_total<T>(v: &mut Vec<T>, target: usize) {
    if target > v.capacity() {
        v.reserve_exact(target - v.len());
    }
}

/// One flat set of fragment chromatogram rows, grouped by candidate. One allocation per
/// array instead of two `Vec`s per row, storing v2 trimmed runs without zero-padding.
#[derive(Default)]
struct RowSet {
    name_id: Vec<u32>,
    frag_mz: Vec<f64>,
    frag_obs_mz: Vec<f64>,
    pred_int: Vec<f32>,
    /// Index into [`ChromChunk::axis_off`], or [`NO_AXIS`] for an empty trace.
    axis_id: Vec<u32>,
    /// Row `r`'s stored (possibly trimmed) intensities are `int_vals[int_off[r]..int_off[r + 1]]`.
    int_off: Vec<usize>,
    int_vals: Vec<f32>,
    /// Per-point 1/K0 on the same stored offsets as `int_vals` when `has_im` is true, else empty.
    im_vals: Vec<f32>,
    /// True when the chunk stream decoded per-point 1/K0 for fragment rows (keeps `im_vals`
    /// aligned with `int_vals` even when every stored v2 slice in the chunk is empty).
    has_im: bool,
    /// Start index of the stored run inside the full trace (0 for v1 / whole traces).
    trace_offset: Vec<u32>,
    /// Full (untrimmed) trace length in points.
    trace_len: Vec<u32>,
    /// Candidate `c`'s rows are `cand_off[c]..cand_off[c + 1]`.
    cand_off: Vec<usize>,
}

impl RowSet {
    fn new(has_im: bool) -> RowSet {
        RowSet {
            int_off: vec![0],
            cand_off: vec![0],
            has_im,
            ..Default::default()
        }
    }

    fn nrows(&self) -> usize {
        self.name_id.len()
    }

    fn payload_bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.name_id)
            + crate::memlog::bytes_of(&self.frag_mz)
            + crate::memlog::bytes_of(&self.frag_obs_mz)
            + crate::memlog::bytes_of(&self.pred_int)
            + crate::memlog::bytes_of(&self.axis_id)
            + crate::memlog::bytes_of(&self.int_off)
            + crate::memlog::bytes_of(&self.int_vals)
            + crate::memlog::bytes_of(&self.im_vals)
            + crate::memlog::bytes_of(&self.trace_offset)
            + crate::memlog::bytes_of(&self.trace_len)
            + crate::memlog::bytes_of(&self.cand_off)
    }

    fn reserve_totals(&mut self, cands: usize, rows: usize, vals: usize) {
        reserve_total(&mut self.name_id, rows);
        reserve_total(&mut self.frag_mz, rows);
        reserve_total(&mut self.frag_obs_mz, rows);
        reserve_total(&mut self.pred_int, rows);
        reserve_total(&mut self.axis_id, rows);
        reserve_total(&mut self.int_off, rows.saturating_add(1));
        reserve_total(&mut self.int_vals, vals);
        if self.has_im {
            reserve_total(&mut self.im_vals, vals);
        }
        reserve_total(&mut self.trace_offset, rows);
        reserve_total(&mut self.trace_len, rows);
        reserve_total(&mut self.cand_off, cands.saturating_add(1));
    }

    fn shrink_to_fit(&mut self) {
        self.name_id.shrink_to_fit();
        self.frag_mz.shrink_to_fit();
        self.frag_obs_mz.shrink_to_fit();
        self.pred_int.shrink_to_fit();
        self.axis_id.shrink_to_fit();
        self.int_off.shrink_to_fit();
        self.int_vals.shrink_to_fit();
        self.im_vals.shrink_to_fit();
        self.trace_offset.shrink_to_fit();
        self.trace_len.shrink_to_fit();
        self.cand_off.shrink_to_fit();
    }
}

/// Minimal MS1 XIC row set: `evidence_from` reads only `frag_name`, `rt`, and `inten`, so
/// MS1 rows never decode or store `im_vals`, `frag_mz`, `frag_obs_mz`, or `pred_int`.
#[derive(Default)]
struct Ms1RowSet {
    name_id: Vec<u32>,
    axis_id: Vec<u32>,
    int_off: Vec<usize>,
    int_vals: Vec<f32>,
    trace_offset: Vec<u32>,
    trace_len: Vec<u32>,
    cand_off: Vec<usize>,
}

impl Ms1RowSet {
    fn new() -> Ms1RowSet {
        Ms1RowSet {
            int_off: vec![0],
            cand_off: vec![0],
            ..Default::default()
        }
    }

    fn nrows(&self) -> usize {
        self.name_id.len()
    }

    fn payload_bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.name_id)
            + crate::memlog::bytes_of(&self.axis_id)
            + crate::memlog::bytes_of(&self.int_off)
            + crate::memlog::bytes_of(&self.int_vals)
            + crate::memlog::bytes_of(&self.trace_offset)
            + crate::memlog::bytes_of(&self.trace_len)
            + crate::memlog::bytes_of(&self.cand_off)
    }

    fn reserve_totals(&mut self, cands: usize, rows: usize, vals: usize) {
        if rows == 0 {
            return;
        }
        reserve_total(&mut self.name_id, rows);
        reserve_total(&mut self.axis_id, rows);
        reserve_total(&mut self.int_off, rows.saturating_add(1));
        reserve_total(&mut self.int_vals, vals);
        reserve_total(&mut self.trace_offset, rows);
        reserve_total(&mut self.trace_len, rows);
        reserve_total(&mut self.cand_off, cands.saturating_add(1));
    }

    fn shrink_to_fit(&mut self) {
        self.name_id.shrink_to_fit();
        self.axis_id.shrink_to_fit();
        self.int_off.shrink_to_fit();
        self.int_vals.shrink_to_fit();
        self.trace_offset.shrink_to_fit();
        self.trace_len.shrink_to_fit();
        self.cand_off.shrink_to_fit();
    }
}

/// Per-worker scratch buffer for expanding trimmed v2 rows into dense slices on demand.
#[derive(Default)]
struct TraceExpandBuf {
    inten: Vec<f32>,
    im: Vec<f32>,
    /// `(lo, hi)` into `inten`/`im`, or `(usize::MAX, 0)` when the row is untrimmed and
    /// borrows directly from `ChromChunk`.
    spans: Vec<(usize, usize)>,
}

impl TraceExpandBuf {
    fn clear(&mut self) {
        self.inten.clear();
        self.im.clear();
        self.spans.clear();
    }
}

/// Disjoint fragment and MS1 expansion buffers so both row views stay borrowed simultaneously.
#[derive(Default)]
struct ExpandScratch {
    frag: TraceExpandBuf,
    ms1: TraceExpandBuf,
}

/// One chunk of the chromatogram table: a contiguous run of candidates, with the RT axis
/// shared by every row of a candidate that samples the same grid (extract's window-grid
/// mode gives every fragment of a candidate the identical axis, so this halves the store)
/// and one flat buffer per array.
#[derive(Default)]
struct ChromChunk {
    /// Candidate ids in table order.
    cids: Vec<u32>,
    index: HashMap<u32, usize>,
    frag: RowSet,
    ms1: Ms1RowSet,
    /// Axis `a` is `axis_vals[axis_off[a]..axis_off[a + 1]]`.
    axis_off: Vec<usize>,
    axis_vals: Vec<f32>,
    /// First axis of the candidate being filled, so dedup only compares within it.
    open_axis_lo: usize,
}

impl ChromChunk {
    fn new(has_im: bool) -> ChromChunk {
        ChromChunk {
            frag: RowSet::new(has_im),
            ms1: Ms1RowSet::new(),
            axis_off: vec![0],
            ..Default::default()
        }
    }

    fn open_candidate(&mut self, cid: u32) {
        self.index.insert(cid, self.cids.len());
        self.cids.push(cid);
        self.open_axis_lo = self.axis_off.len() - 1;
    }

    fn close_candidate(&mut self) {
        self.frag.cand_off.push(self.frag.nrows());
        self.ms1.cand_off.push(self.ms1.nrows());
    }

    /// Store `rt` as an axis id, reusing an axis already stored for the open candidate
    /// when the values are identical (the common case: one grid per candidate).
    fn axis_for(&mut self, rt: &[f32]) -> u32 {
        if rt.is_empty() {
            return NO_AXIS;
        }
        for a in self.open_axis_lo..self.axis_off.len() - 1 {
            let (lo, hi) = (self.axis_off[a], self.axis_off[a + 1]);
            if hi - lo == rt.len() && self.axis_vals[lo..hi] == *rt {
                return a as u32;
            }
        }
        self.axis_vals.extend_from_slice(rt);
        self.axis_off.push(self.axis_vals.len());
        (self.axis_off.len() - 2) as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn push_frag_row(
        &mut self,
        name_id: u32,
        frag_mz: f64,
        frag_obs_mz: f64,
        pred_int: f32,
        rt: &[f32],
        inten: Trace,
        im: Option<Trace>,
    ) {
        let axis_id = self.axis_for(rt);
        let (stored, offset, len) = inten.stored_and_span();
        self.frag.name_id.push(name_id);
        self.frag.frag_mz.push(frag_mz);
        self.frag.frag_obs_mz.push(frag_obs_mz);
        self.frag.pred_int.push(pred_int);
        self.frag.axis_id.push(axis_id);
        self.frag.int_vals.extend_from_slice(stored);
        self.frag.trace_offset.push(offset);
        self.frag.trace_len.push(len);
        if self.frag.has_im {
            if let Some(im_trace) = im {
                let (im_stored, _, _) = im_trace.stored_and_span();
                self.frag.im_vals.extend_from_slice(im_stored);
            }
            // An absent fragment has an empty 1/K0 list beside its empty trace; any other is
            // parallel to the intensities, so the two share `int_off`.
            self.frag.im_vals.resize(self.frag.int_vals.len(), 0.0);
        }
        self.frag.int_off.push(self.frag.int_vals.len());
    }

    fn push_ms1_row(&mut self, name_id: u32, rt: &[f32], inten: Trace) {
        let axis_id = self.axis_for(rt);
        let (stored, offset, len) = inten.stored_and_span();
        self.ms1.name_id.push(name_id);
        self.ms1.axis_id.push(axis_id);
        self.ms1.int_vals.extend_from_slice(stored);
        self.ms1.trace_offset.push(offset);
        self.ms1.trace_len.push(len);
        self.ms1.int_off.push(self.ms1.int_vals.len());
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_totals(
        &mut self,
        cands: usize,
        frag_rows: usize,
        frag_vals: usize,
        ms1_rows: usize,
        ms1_vals: usize,
        axes: usize,
        axis_vals: usize,
    ) {
        reserve_total(&mut self.cids, cands);
        if cands > self.index.capacity() {
            self.index.reserve(cands - self.index.len());
        }
        reserve_total(&mut self.axis_off, axes.saturating_add(1));
        reserve_total(&mut self.axis_vals, axis_vals);
        self.frag.reserve_totals(cands, frag_rows, frag_vals);
        self.ms1.reserve_totals(cands, ms1_rows, ms1_vals);
    }

    fn shrink_to_fit(&mut self) {
        self.cids.shrink_to_fit();
        self.index.shrink_to_fit();
        self.axis_off.shrink_to_fit();
        self.axis_vals.shrink_to_fit();
        self.frag.shrink_to_fit();
        self.ms1.shrink_to_fit();
    }

    fn axis(&self, id: u32) -> &[f32] {
        if id == NO_AXIS {
            return &[];
        }
        let a = id as usize;
        &self.axis_vals[self.axis_off[a]..self.axis_off[a + 1]]
    }

    /// Candidate `ci`'s fragment rows as borrowed views, borrowing untrimmed rows directly
    /// and expanding trimmed v2 runs into `buf`.
    fn frag_rows<'a>(
        &'a self,
        ci: usize,
        names: &'a NameTab,
        buf: &'a mut TraceExpandBuf,
    ) -> Vec<ChromRow<'a>> {
        let set = &self.frag;
        let range = set.cand_off[ci]..set.cand_off[ci + 1];
        buf.clear();
        buf.spans.reserve(range.len());
        for r in range.clone() {
            let (s_lo, s_hi) = (set.int_off[r], set.int_off[r + 1]);
            let off = set.trace_offset[r];
            let len = set.trace_len[r];
            if off == 0 && (s_hi - s_lo) == len as usize {
                buf.spans.push((usize::MAX, 0));
            } else {
                let start = buf.inten.len();
                crate::chromatograms::append_dense(
                    &set.int_vals[s_lo..s_hi],
                    off,
                    len,
                    &mut buf.inten,
                );
                if set.has_im {
                    crate::chromatograms::append_dense(
                        &set.im_vals[s_lo..s_hi],
                        off,
                        len,
                        &mut buf.im,
                    );
                }
                buf.spans.push((start, buf.inten.len()));
            }
        }
        let buf_int: &[f32] = &buf.inten;
        let buf_im: &[f32] = &buf.im;
        let buf_spans: &[(usize, usize)] = &buf.spans;
        range
            .zip(buf_spans)
            .map(|(r, &(b_lo, b_hi))| {
                let (s_lo, s_hi) = (set.int_off[r], set.int_off[r + 1]);
                let (inten, im) = if b_lo == usize::MAX {
                    (
                        &set.int_vals[s_lo..s_hi],
                        if set.has_im {
                            &set.im_vals[s_lo..s_hi]
                        } else {
                            &[]
                        },
                    )
                } else {
                    (
                        &buf_int[b_lo..b_hi],
                        if set.has_im { &buf_im[b_lo..b_hi] } else { &[] },
                    )
                };
                ChromRow {
                    frag_name: names.get(set.name_id[r]),
                    frag_mz: set.frag_mz[r],
                    frag_obs_mz: set.frag_obs_mz[r],
                    pred_int: set.pred_int[r],
                    rt: self.axis(set.axis_id[r]),
                    inten,
                    im,
                }
            })
            .collect()
    }

    /// Candidate `ci`'s MS1 rows as borrowed views (scalar metadata and `im` are empty).
    fn ms1_rows<'a>(
        &'a self,
        ci: usize,
        names: &'a NameTab,
        buf: &'a mut TraceExpandBuf,
    ) -> Vec<ChromRow<'a>> {
        let set = &self.ms1;
        let range = set.cand_off[ci]..set.cand_off[ci + 1];
        buf.clear();
        buf.spans.reserve(range.len());
        for r in range.clone() {
            let (s_lo, s_hi) = (set.int_off[r], set.int_off[r + 1]);
            let off = set.trace_offset[r];
            let len = set.trace_len[r];
            if off == 0 && (s_hi - s_lo) == len as usize {
                buf.spans.push((usize::MAX, 0));
            } else {
                let start = buf.inten.len();
                crate::chromatograms::append_dense(
                    &set.int_vals[s_lo..s_hi],
                    off,
                    len,
                    &mut buf.inten,
                );
                buf.spans.push((start, buf.inten.len()));
            }
        }
        let buf_int: &[f32] = &buf.inten;
        let buf_spans: &[(usize, usize)] = &buf.spans;
        range
            .zip(buf_spans)
            .map(|(r, &(b_lo, b_hi))| {
                let (s_lo, s_hi) = (set.int_off[r], set.int_off[r + 1]);
                let inten = if b_lo == usize::MAX {
                    &set.int_vals[s_lo..s_hi]
                } else {
                    &buf_int[b_lo..b_hi]
                };
                ChromRow {
                    frag_name: names.get(set.name_id[r]),
                    frag_mz: 0.0,
                    frag_obs_mz: 0.0,
                    pred_int: 0.0,
                    rt: self.axis(set.axis_id[r]),
                    inten,
                    im: &[],
                }
            })
            .collect()
    }

    fn payload_bytes(&self) -> (usize, usize) {
        let axes =
            crate::memlog::bytes_of(&self.axis_vals) + crate::memlog::bytes_of(&self.axis_off);
        (self.frag.payload_bytes() + axes, self.ms1.payload_bytes())
    }
}

/// Sequential reader over the chromatogram table that hands out one [`ChromChunk`] of a
/// requested row count at a time. One decoded batch is resident beyond the chunk; a batch
/// straddling a chunk boundary is sliced and its remainder kept for the next chunk.
///
/// Reads either chromatogram layout ([`crate::chromatograms`]). A v2 row keeps its stored
/// trimmed run inside [`ChromChunk`] and is expanded on demand in [`ChromChunk::frag_rows`]
/// and [`ChromChunk::ms1_rows`], so every feature computed from it is identical to v1. The
/// decoder follows the rows in order, so a stream must start at a row group or at a
/// candidate's first row.
///
/// Opened with `want_im` on a table that has the per-point 1/K0 list, the stream also
/// reads each row's list, which the decoder rebuilds with the trace's `+0.0` margins
/// ([`Decoder::row_im`]). Otherwise it projects and stores exactly what it did without it.
struct ChromStream {
    inner: Batches,
    pending: Option<RecordBatch>,
    has_obs_mz: bool,
    /// Read each row's per-point 1/K0 (asked for and present): `im` in v1, `im_trimmed` in
    /// v2 ([`Layout::im_column`]).
    has_im: bool,
    layout: Layout,
    dec: Decoder,
}

impl ChromStream {
    /// `ch` may be a whole-file handle or a [`TableFile::span`] of one; a span carries the
    /// whole file's schema, so the optional column is decided from the handle either way.
    ///
    /// This used to call `mumdia_io::table::column_names(path)`, which opens the file and
    /// parses its footer a SECOND time for a question the handle can already answer. The
    /// confident-bounds pass (removed in 0.15.0) opened one stream per span, so that was two
    /// full footer parses per span on a table whose footer is not small.
    ///
    /// `want_im` also projects the per-point 1/K0 list where the table has one; without it,
    /// or on a table without the list, the projection is the one the stream always read.
    #[cfg(test)]
    fn open(ch: &TableFile, want_im: bool) -> Result<ChromStream> {
        ChromStream::open_opts(ch, want_im, false, None)
    }

    /// [`ChromStream::open`], with optional single-batch prefetch and explicit decode-group
    /// cap (`None` keeps automatic sizing and `MUMDIA_PARQUET_DECODE_THREADS`).
    fn open_opts(
        ch: &TableFile,
        want_im: bool,
        prefetch: bool,
        decode_threads: Option<usize>,
    ) -> Result<ChromStream> {
        let has_obs_mz = ch.has_column("frag_obs_mz");
        let layout = Layout::of(ch)?;
        let has_im = want_im && ch.has_column(layout.im_column());
        let mut cols = vec![
            "candidate_id",
            "frag_name",
            "frag_mz",
            "predicted_intensity",
        ];
        if has_obs_mz {
            cols.push("frag_obs_mz");
        }
        // `rt` and `intensity` in v1; the v2 lists and trace columns in v2.
        cols.extend_from_slice(layout.trace_columns());
        if has_im {
            cols.push(layout.im_column());
        }
        let opts = match decode_threads {
            Some(t) => ScanOptions::default().with_decode_threads(t),
            None => ScanOptions::default(),
        };
        // `frag_name` through its dictionary: a few dozen distinct names over tens of
        // millions of rows, so a row is a key and each name is interned once per batch.
        let reader = ch.scan_dict(Some(&cols), CHROM_BATCH_ROWS, &["frag_name"], &opts)?;
        Ok(ChromStream {
            inner: if prefetch {
                Batches::prefetch(reader)?
            } else {
                Batches::Direct(reader)
            },
            pending: None,
            has_obs_mz,
            has_im,
            layout,
            dec: Decoder::new(),
        })
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if let Some(b) = self.pending.take() {
            return Ok(Some(b));
        }
        match self.inner.next() {
            None => Ok(None),
            Some(b) => Ok(Some(b?)),
        }
    }

    /// Read exactly `want` rows into a chunk. `names` is shared across chunks so the same
    /// fragment name interns to the same id for the whole run.
    fn read_chunk(&mut self, want: usize, names: &mut NameTab) -> Result<ChromChunk> {
        let mut chunk = ChromChunk::new(self.has_im);
        let mut open: Option<u32> = None;
        let mut taken = 0usize;
        let mut reserved = false;
        while taken < want {
            // Every caller asks for the rows its plan counted, so running out is an error: a
            // prefetch thread that panicked ends its channel exactly like the end of the table.
            let b = self.next_batch()?.ok_or_else(|| {
                anyhow!("chromatograms: the table ended {} rows early", want - taken)
            })?;
            let n = b.num_rows().min(want - taken);
            if n < b.num_rows() {
                self.pending = Some(b.slice(n, b.num_rows() - n));
            }
            let s = b.schema();
            let col = |name: &str| -> Result<&ArrayRef> {
                let i = s
                    .index_of(name)
                    .map_err(|_| anyhow!("chromatograms batch has no column '{name}'"))?;
                Ok(b.column(i))
            };
            let cid = col("candidate_id")?
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("chromatograms column 'candidate_id' is not u32"))?;
            let name_col = col("frag_name")?;
            let name = StrBatch::of(name_col)
                .ok_or_else(|| anyhow!("chromatograms column 'frag_name' is not utf8"))?;
            // Dictionary key -> name id for this batch, `u32::MAX` until resolved.
            let mut key_id: Vec<u32> = match &name {
                StrBatch::Dict { values, .. } => vec![u32::MAX; values.len()],
                StrBatch::Plain(_) => Vec::new(),
            };
            let fmz = col("frag_mz")?
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("chromatograms column 'frag_mz' is not f64"))?;
            let obsmz = if self.has_obs_mz {
                Some(
                    col("frag_obs_mz")?
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| anyhow!("chromatograms column 'frag_obs_mz' is not f64"))?,
                )
            } else {
                None
            };
            let pint = col("predicted_intensity")?
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow!("chromatograms column 'predicted_intensity' is not f32"))?;
            let (rc, ic) = (self.layout.rt_column(), self.layout.intensity_column());
            let rt = ListF32::of(col(rc)?, rc)?;
            let inten = ListF32::of(col(ic)?, ic)?;
            let mc = self.layout.im_column();
            let im = if self.has_im {
                Some(ListF32::of(col(mc)?, mc)?)
            } else {
                None
            };
            let trace = match self.layout {
                Layout::V1 => None,
                Layout::V2 => Some(TraceCols::of(&b)?),
            };
            // Trace values are read as slices of the decoded batch and copied ONCE, by
            // `push_frag_row` / `push_ms1_row` (the axis is deduplicated against the candidate's
            // earlier rows before it is stored, and stored runs stay compact until expanded).
            for k in 0..n {
                let c = cid.value(k);
                if open != Some(c) {
                    if open.is_some() {
                        chunk.close_candidate();
                    }
                    chunk.open_candidate(c);
                    open = Some(c);
                }
                // A NULL name reads as "", as `StringArray::value` read it.
                let (nm, id) = match &name {
                    StrBatch::Dict { keys, values, .. } if !name_col.is_null(k) => {
                        let key = keys[k] as usize;
                        let nm = values.value(key);
                        let id = match key_id[key] {
                            u32::MAX => {
                                let id = names.intern(nm);
                                key_id[key] = id;
                                id
                            }
                            id => id,
                        };
                        (nm, id)
                    }
                    StrBatch::Dict { .. } => ("", names.intern("")),
                    StrBatch::Plain(a) => {
                        let nm = a.value(k);
                        (nm, names.intern(nm))
                    }
                };
                let is_ms1 = nm.starts_with("ms1_");
                let rt_row = rt.row_slice(k, rc)?;
                let int_row = inten.row_slice(k, ic)?;
                let im_row = if is_ms1 {
                    None
                } else {
                    match &im {
                        Some(a) => Some(a.row_slice(k, mc)?),
                        None => None,
                    }
                };
                // A v1 1/K0 list is parallel to its trace as stored; a v2 one keeps its stored
                // run until `frag_rows` expands it with `+0.0` margins.
                let (rt_row, int_row, im_row) = match &trace {
                    None => (rt_row, Trace::Whole(int_row), im_row.map(Trace::Whole)),
                    Some(t) => {
                        let (offset, len) = (t.offset(k), t.len(k));
                        if let Some(m) = im_row {
                            if m.len() != int_row.len() {
                                anyhow::bail!(
                                    "chromatogram row for candidate_id {c} stores {} mobility values beside {} intensity values",
                                    m.len(),
                                    int_row.len()
                                );
                            }
                        }
                        let axis = self.dec.axis(c, rt_row, int_row, offset, len)?;
                        let run = |stored| Trace::Run {
                            stored,
                            offset,
                            len,
                        };
                        (axis, run(int_row), im_row.map(run))
                    }
                };
                if is_ms1 {
                    chunk.push_ms1_row(id, rt_row, int_row);
                } else {
                    chunk.push_frag_row(
                        id,
                        fmz.value(k),
                        obsmz.map(|a| a.value(k)).unwrap_or_else(|| fmz.value(k)),
                        pint.value(k),
                        rt_row,
                        int_row,
                        im_row,
                    );
                }
            }
            taken += n;
            if !reserved && taken > 0 && taken < want {
                let scale = |obs: usize| {
                    let est = usize::try_from((obs as u128 * want as u128) / taken as u128)
                        .unwrap_or(usize::MAX);
                    est.saturating_add(est >> 4)
                };
                chunk.reserve_totals(
                    scale(chunk.cids.len()).min(want),
                    scale(chunk.frag.nrows()).min(want),
                    scale(chunk.frag.int_vals.len()),
                    scale(chunk.ms1.nrows()).min(want),
                    scale(chunk.ms1.int_vals.len()),
                    scale(chunk.axis_off.len().saturating_sub(1)),
                    scale(chunk.axis_vals.len()),
                );
                reserved = true;
            }
        }
        if open.is_some() {
            chunk.close_candidate();
        }
        chunk.shrink_to_fit();
        Ok(chunk)
    }
}

/// Where a [`ChromStream`] takes its decoded batches from.
enum Batches {
    /// Decoded on the calling thread, when it asks for the next one.
    Direct(mumdia_io::table::BatchReader),
    /// Decoded one ahead on a joined thread of its own, in order.
    Prefetch {
        rx: Option<std::sync::mpsc::Receiver<Result<RecordBatch>>>,
        join: Option<std::thread::JoinHandle<()>>,
    },
}

impl Drop for Batches {
    fn drop(&mut self) {
        if let Batches::Prefetch { rx, join } = self {
            // Disconnect first so a sender blocked in `tx.send` wakes immediately.
            drop(rx.take());
            if let Some(h) = join.take() {
                let _ = h.join();
            }
        }
    }
}

impl Batches {
    /// Decode `reader` on a joined thread of its own, at most one batch ahead of the
    /// consumer (the one in the channel) plus the one being decoded.
    fn prefetch(reader: mumdia_io::table::BatchReader) -> Result<Batches> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<RecordBatch>>(1);
        let join = std::thread::Builder::new()
            .name("mumdia-chrom-prefetch".into())
            .spawn(move || {
                for b in reader {
                    let failed = b.is_err();
                    if tx.send(b).is_err() || failed {
                        break;
                    }
                }
            })
            .context("spawning the chromatogram prefetch thread")?;
        Ok(Batches::Prefetch {
            rx: Some(rx),
            join: Some(join),
        })
    }

    fn next(&mut self) -> Option<Result<RecordBatch>> {
        match self {
            Batches::Direct(r) => r.next(),
            Batches::Prefetch { rx, join } => {
                let r = rx.as_ref()?.recv().ok();
                if r.is_none() {
                    drop(rx.take());
                    if let Some(h) = join.take() {
                        if h.join().is_err() {
                            return Some(Err(anyhow!("chromatograms: prefetch thread panicked")));
                        }
                    }
                }
                r
            }
        }
    }
}

/// Per-row-group estimated decoded payload bytes per chromatogram row, derived from the
/// Parquet footer alone (zero data pages decoded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowGroupBytes {
    row_start: usize,
    rows: usize,
    bytes_per_row: usize,
}

fn chrom_row_group_bytes(path: &str, layout: Layout, want_im: bool) -> Result<Vec<RowGroupBytes>> {
    use parquet::file::metadata::ParquetMetaDataReader;
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let meta = ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .with_context(|| format!("reading parquet footer {path}"))?;
    let descr = meta.file_metadata().schema_descr();
    let fields = descr.root_schema().get_fields();
    let int_name = layout.intensity_column();
    let rt_name = layout.rt_column();
    let im_name = layout.im_column();
    let mut int_col = None;
    let mut rt_col = None;
    let mut im_col = None;
    for c in 0..descr.num_columns() {
        let name = fields[descr.get_column_root_idx(c)].name();
        if name == int_name {
            int_col = Some(c);
        } else if name == rt_name {
            rt_col = Some(c);
        } else if want_im && name == im_name {
            im_col = Some(c);
        }
    }
    let col_bytes = |rg: &parquet::file::metadata::RowGroupMetaData, col: Option<usize>| -> u64 {
        let Some(c) = col else { return 0 };
        let cc = rg.column(c);
        let total = cc.num_values().max(0) as u64;
        let nulls = cc
            .statistics()
            .and_then(|s| s.null_count_opt())
            .unwrap_or(0)
            .min(total);
        total.saturating_sub(nulls).saturating_mul(4)
    };
    let mut out = Vec::with_capacity(meta.num_row_groups());
    let mut row_start = 0usize;
    for g in 0..meta.num_row_groups() {
        let rg = meta.row_group(g);
        let rows = rg.num_rows().max(0) as usize;
        if rows == 0 {
            continue;
        }
        let int_b = col_bytes(rg, int_col);
        let im_b = col_bytes(rg, im_col);
        let rt_raw_b = col_bytes(rg, rt_col);
        let rt_b = match layout {
            Layout::V2 => rt_raw_b,
            Layout::V1 => rt_raw_b / 2,
        };
        let per_row =
            usize::try_from(int_b.saturating_add(im_b).saturating_add(rt_b) / rows as u64)
                .unwrap_or(usize::MAX);
        out.push(RowGroupBytes {
            row_start,
            rows,
            bytes_per_row: CHROM_ROW_FIXED_BYTES.saturating_add(per_row),
        });
        row_start = row_start.saturating_add(rows);
    }
    Ok(out)
}

/// One unit of work: a contiguous run of PSM rows and the chromatogram rows they own.
#[derive(Debug)]
struct Chunk {
    psm_lo: usize,
    psm_hi: usize,
    chrom_rows: usize,
    est_bytes: usize,
}

/// Split the run into chunks that never cut a candidate.
///
/// Extract emits a PSM row and that row's chromatogram rows in one pass, so both tables
/// carry the same candidates in the same order and each candidate's rows are contiguous
/// (`extract.rs`, the per-candidate emission loop). The chunked pass depends on that, so
/// it is verified here rather than assumed: a violation is a hard error naming the
/// artifact, not a silently mis-joined feature table.
///
/// A chunk closes when ANY limit is reached: `chunk_rows` bounds chromatogram row counts,
/// `max_chunk_bytes` bounds estimated decoded payload bytes, and `max_psm_rows` bounds the
/// value buffers (what the compute and writer hold). All are closed at the end of the
/// current candidate's PSM rows, so none ever cuts a candidate.
fn est_span_bytes_at(
    rg_bytes: &[RowGroupBytes],
    rg_i: &mut usize,
    start: usize,
    count: usize,
) -> usize {
    if count == 0 || rg_bytes.is_empty() {
        return 0;
    }
    let end = start.saturating_add(count);
    while *rg_i < rg_bytes.len()
        && rg_bytes[*rg_i]
            .row_start
            .saturating_add(rg_bytes[*rg_i].rows)
            <= start
    {
        *rg_i += 1;
    }
    let mut total = 0usize;
    let mut k = *rg_i;
    while k < rg_bytes.len() && rg_bytes[k].row_start < end {
        let rg = rg_bytes[k];
        let rg_end = rg.row_start.saturating_add(rg.rows);
        let ov = end.min(rg_end).saturating_sub(start.max(rg.row_start));
        total = total.saturating_add(ov.saturating_mul(rg.bytes_per_row));
        if rg_end >= end {
            break;
        }
        k += 1;
    }
    *rg_i = k;
    total
}

fn contiguity_err(what: &str, chrom_path: &str, c: u32) -> anyhow::Error {
    anyhow!(
        "{what}: candidate {c} appears in more than one run; the chunked \
         feature pass needs each candidate's rows contiguous. Re-run extract \
         to regenerate {chrom_path} and psms_extracted.parquet."
    )
}

/// Streaming run-length cursor over `chromatograms.candidate_id` with zero whole-file `Vec`
/// and zero `HashSet` on strictly ascending inputs.
struct ChromRunIter<'a> {
    ch: &'a TableFile,
    chrom_path: &'a str,
    reader: mumdia_io::table::BatchReader,
    cid_idx: usize,
    batch: Option<RecordBatch>,
    batch_base: usize,
    pos: usize,
    row_base: usize,
    chrom_rows_total: usize,
    pending: Option<(u32, usize, usize)>,
    prev_c: Option<u32>,
    seen: Option<std::collections::HashSet<u32>>,
}

impl<'a> ChromRunIter<'a> {
    fn open(ch: &'a TableFile, chrom_path: &'a str) -> Result<ChromRunIter<'a>> {
        let opts = ScanOptions::default().with_decode_threads(1);
        let reader = ch.scan(Some(&["candidate_id"]), 65_536, &opts)?;
        let cid_idx = reader.schema().index_of("candidate_id").map_err(|_| {
            anyhow!("column 'candidate_id' missing from batch schema of {chrom_path}")
        })?;
        Ok(ChromRunIter {
            ch,
            chrom_path,
            reader,
            cid_idx,
            batch: None,
            batch_base: 0,
            pos: 0,
            row_base: 0,
            chrom_rows_total: 0,
            pending: None,
            prev_c: None,
            seen: None,
        })
    }

    fn check_run(&mut self, run: (u32, usize, usize)) -> Result<(u32, usize, usize)> {
        let (c, run_start, _) = run;
        if self.seen.is_none() && self.prev_c.is_none_or(|p| c > p) {
            self.prev_c = Some(c);
            return Ok(run);
        }
        if self.seen.is_none() {
            let mut s = std::collections::HashSet::new();
            let opts = ScanOptions::default().with_decode_threads(1);
            let prior = self
                .ch
                .span(0, run_start)?
                .scan(Some(&["candidate_id"]), 65_536, &opts)?;
            let idx = prior.schema().index_of("candidate_id").map_err(|_| {
                anyhow!(
                    "column 'candidate_id' missing from batch schema of {}",
                    self.chrom_path
                )
            })?;
            let mut base = 0usize;
            for b in prior {
                let b = b?;
                let col = b.column(idx);
                require_no_nulls(col.as_ref(), "candidate_id", self.chrom_path, base)?;
                let arr = col
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| anyhow!("column 'candidate_id' is not u32"))?;
                for &v in arr.values() {
                    s.insert(v);
                }
                base += b.num_rows();
            }
            self.seen = Some(s);
        }
        if !self.seen.as_mut().expect("just initialized").insert(c) {
            return Err(contiguity_err(self.chrom_path, self.chrom_path, c));
        }
        Ok(run)
    }

    fn next_run(&mut self) -> Result<Option<(u32, usize, usize)>> {
        loop {
            if self.batch.is_none() {
                match self.reader.next() {
                    Some(Ok(b)) => {
                        let col = b.column(self.cid_idx);
                        require_no_nulls(
                            col.as_ref(),
                            "candidate_id",
                            self.chrom_path,
                            self.row_base,
                        )?;
                        if col.as_any().downcast_ref::<UInt32Array>().is_none() {
                            return Err(anyhow!("column 'candidate_id' is not u32"));
                        }
                        self.batch_base = self.row_base;
                        self.row_base += b.num_rows();
                        self.chrom_rows_total += b.num_rows();
                        self.pos = 0;
                        if b.num_rows() > 0 {
                            self.batch = Some(b);
                        }
                        continue;
                    }
                    Some(Err(e)) => return Err(e),
                    None => {
                        return match self.pending.take() {
                            Some(run) => self.check_run(run).map(Some),
                            None => Ok(None),
                        };
                    }
                }
            }
            let (c, abs_pos, run_len, exhausted) = {
                let b = self.batch.as_ref().expect("batch present");
                let arr = b
                    .column(self.cid_idx)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .expect("validated u32");
                let vals = arr.values();
                let start = self.pos;
                let c = vals[start];
                let mut i = start + 1;
                while i < vals.len() && vals[i] == c {
                    i += 1;
                }
                self.pos = i;
                (c, self.batch_base + start, i - start, i == vals.len())
            };
            if exhausted {
                self.batch = None;
            }
            match self.pending {
                Some((pc, plo, plen)) if pc == c => {
                    self.pending = Some((pc, plo, plen + run_len));
                }
                Some(done) => {
                    self.pending = Some((c, abs_pos, run_len));
                    return self.check_run(done).map(Some);
                }
                None => {
                    self.pending = Some((c, abs_pos, run_len));
                }
            }
        }
    }
}

/// Stream-plan chunk boundaries from `psm_cid` and `ch`'s `candidate_id` column without
/// materialising `ch_cid`, `pg`, `cg`, or (on strictly ascending IDs) any `HashSet`.
fn plan_chunks_streaming(
    psm_cid: &[u32],
    ch: &TableFile,
    chrom_path: &str,
    chunk_rows: usize,
    max_psm_rows: usize,
    max_chunk_bytes: usize,
    rg_bytes: &[RowGroupBytes],
) -> Result<(Vec<Chunk>, usize)> {
    // 1. Verify `psm_cid` contiguity first (matches `plan_chunks_budgeted` error order).
    let mut prev_pc: Option<u32> = None;
    let mut seen_psm: Option<std::collections::HashSet<u32>> = None;
    let mut pi = 0usize;
    while pi < psm_cid.len() {
        let pc = psm_cid[pi];
        let plo = pi;
        while pi < psm_cid.len() && psm_cid[pi] == pc {
            pi += 1;
        }
        if seen_psm.is_none() && prev_pc.is_none_or(|p| pc > p) {
            prev_pc = Some(pc);
        } else {
            let s = seen_psm.get_or_insert_with(|| {
                let mut set = std::collections::HashSet::new();
                for &v in &psm_cid[..plo] {
                    set.insert(v);
                }
                set
            });
            if !s.insert(pc) {
                return Err(contiguity_err("psms_extracted.parquet", chrom_path, pc));
            }
        }
    }
    drop(seen_psm);

    // 2. Lockstep streaming merge against `ch`'s runs.
    let mut ch_iter = ChromRunIter::open(ch, chrom_path)?;
    let mut cur_ch = ch_iter.next_run()?;
    let mut rg_i = 0usize;
    let mut chunks: Vec<Chunk> = Vec::new();
    let (mut lo, mut acc, mut acc_bytes) = (0usize, 0usize, 0usize);
    pi = 0;
    while pi < psm_cid.len() {
        let pc = psm_cid[pi];
        let plo = pi;
        while pi < psm_cid.len() && psm_cid[pi] == pc {
            pi += 1;
        }
        let plen = pi - plo;
        if let Some((cc, ch_lo, ch_len)) = cur_ch {
            if cc == pc {
                acc += ch_len;
                acc_bytes =
                    acc_bytes.saturating_add(est_span_bytes_at(rg_bytes, &mut rg_i, ch_lo, ch_len));
                cur_ch = ch_iter.next_run()?;
            }
        }
        let last = pi == psm_cid.len();
        if acc >= chunk_rows
            || acc_bytes >= max_chunk_bytes
            || plo + plen - lo >= max_psm_rows
            || last
        {
            chunks.push(Chunk {
                psm_lo: lo,
                psm_hi: plo + plen,
                chrom_rows: acc,
                est_bytes: acc_bytes,
            });
            lo = plo + plen;
            acc = 0;
            acc_bytes = 0;
        }
    }
    if let Some((unmatched, _, _)) = cur_ch {
        // Finish contiguity checking remaining chromatogram runs before reporting mismatch.
        while ch_iter.next_run()?.is_some() {}
        return Err(anyhow!(
            "{chrom_path} holds candidate {unmatched} which is not in psms_extracted.parquet in \
             table order; the chunked feature pass needs both tables emitted by the same \
             extract run."
        ));
    }
    let chrom_rows_total = ch_iter.chrom_rows_total;
    if chunks.is_empty() {
        chunks.push(Chunk {
            psm_lo: 0,
            psm_hi: psm_cid.len(),
            chrom_rows: 0,
            est_bytes: 0,
        });
    }
    Ok((chunks, chrom_rows_total))
}

#[cfg(test)]
fn plan_chunks(
    psm_cid: &[u32],
    ch_cid: &[u32],
    chrom_path: &str,
    chunk_rows: usize,
    max_psm_rows: usize,
) -> Result<Vec<Chunk>> {
    plan_chunks_budgeted(
        psm_cid,
        ch_cid,
        chrom_path,
        chunk_rows,
        max_psm_rows,
        usize::MAX,
        &[],
    )
}

#[cfg(test)]
fn plan_chunks_budgeted(
    psm_cid: &[u32],
    ch_cid: &[u32],
    chrom_path: &str,
    chunk_rows: usize,
    max_psm_rows: usize,
    max_chunk_bytes: usize,
    rg_bytes: &[RowGroupBytes],
) -> Result<Vec<Chunk>> {
    // Run-length groups of both tables, with a contiguity check on each.
    let groups = |v: &[u32], what: &str| -> Result<Vec<(u32, usize, usize)>> {
        let mut out: Vec<(u32, usize, usize)> = Vec::new();
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut i = 0usize;
        while i < v.len() {
            let c = v[i];
            let lo = i;
            while i < v.len() && v[i] == c {
                i += 1;
            }
            if !seen.insert(c) {
                return Err(contiguity_err(what, chrom_path, c));
            }
            out.push((c, lo, i - lo));
        }
        Ok(out)
    };
    let pg = groups(psm_cid, "psms_extracted.parquet")?;
    let cg = groups(ch_cid, chrom_path)?;

    let mut rg_i = 0usize;
    // The chromatogram candidates must be a subsequence of the PSM candidates, in order
    // (a PSM row can have no chromatogram rows; the reverse cannot happen).
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut ci = 0usize;
    let (mut lo, mut acc, mut acc_bytes) = (0usize, 0usize, 0usize);
    for (gi, &(pc, plo, plen)) in pg.iter().enumerate() {
        if ci < cg.len() && cg[ci].0 == pc {
            let (_, ch_lo, ch_len) = cg[ci];
            acc += ch_len;
            acc_bytes =
                acc_bytes.saturating_add(est_span_bytes_at(rg_bytes, &mut rg_i, ch_lo, ch_len));
            ci += 1;
        }
        let last = gi + 1 == pg.len();
        if acc >= chunk_rows
            || acc_bytes >= max_chunk_bytes
            || plo + plen - lo >= max_psm_rows
            || last
        {
            chunks.push(Chunk {
                psm_lo: lo,
                psm_hi: plo + plen,
                chrom_rows: acc,
                est_bytes: acc_bytes,
            });
            lo = plo + plen;
            acc = 0;
            acc_bytes = 0;
        }
    }
    if ci != cg.len() {
        return Err(anyhow!(
            "{chrom_path} holds candidate {} which is not in psms_extracted.parquet in \
             table order; the chunked feature pass needs both tables emitted by the same \
             extract run.",
            cg[ci].0
        ));
    }
    if chunks.is_empty() {
        chunks.push(Chunk {
            psm_lo: 0,
            psm_hi: psm_cid.len(),
            chrom_rows: 0,
            est_bytes: 0,
        });
    }
    Ok(chunks)
}

/// Feature values of one chunk, one owned column per feature. Replaces the
/// `HashMap<&str, Vec<f64>>` that held one `Vec` per feature for the WHOLE RUN (7.5 GiB
/// at 2.6M rows x 387 features); a chunk's columns are a few hundred blocks, not a few
/// hundred thousand.
///
/// The columns are owned rather than slices of one flat buffer so that
/// [`ValueMatrix::take_column`] can hand each one to the parquet writer by move. The
/// flat layout it replaced had to copy every column (`column(c).to_vec()`), which meant
/// the whole matrix existed twice at the moment of the write -- the memory report said
/// `largest_chunk` and meant half of the real peak.
///
/// One allocation per column rather than one for the matrix does cut against this stage's
/// stated problem (the NUMBER of live medium blocks, not bytes), so the arithmetic is
/// worth stating: 387 columns of one chunk are 387 blocks and at most two matrices are in
/// flight, so 774 -- 0.07% of the kernel's 1,048,576 mappings per process, against the
/// 92,030 + 36,368 medium mappings measured on the process that hit the limit. What it
/// buys is a whole matrix (hundreds of MB) not copied at every write. The trade is
/// lopsided in favour of the columns; `value_matrix_columns_are_one_block_each` pins the
/// count so a future widening cannot creep past it unnoticed.
enum ValueCol {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

struct ValueMatrix {
    cols: Vec<ValueCol>,
}

impl ValueMatrix {
    /// Allocate columns in parallel across rayon workers (avoids serial page-faulting).
    /// `wide[c]` is computed on the calling thread (`emit_pin || writes_as_f64(name)`) so
    /// the test-only thread-local `V1_LAYOUT` is observed.
    fn new_typed(wide: &[bool], rows: usize) -> ValueMatrix {
        let cols = wide
            .par_iter()
            .map(|&w| {
                if w {
                    ValueCol::F64(vec![0.0; rows])
                } else {
                    ValueCol::F32(vec![0.0; rows])
                }
            })
            .collect();
        ValueMatrix { cols }
    }

    #[cfg(test)]
    fn new(n_cols: usize, rows: usize) -> ValueMatrix {
        ValueMatrix {
            cols: (0..n_cols)
                .map(|_| ValueCol::F64(vec![0.0; rows]))
                .collect(),
        }
    }

    #[cfg(test)]
    fn set(&mut self, c: Option<usize>, r: usize, v: f64) {
        if let Some(c) = c {
            match &mut self.cols[c] {
                ValueCol::F64(col) => col[r] = v,
                ValueCol::F32(_) => panic!("ValueMatrix::set called on f32 column {c}"),
            }
        }
    }

    fn column_f64(&self, c: usize) -> &[f64] {
        match &self.cols[c] {
            ValueCol::F64(v) => v,
            ValueCol::F32(_) => panic!("ValueMatrix column {c} is f32, expected f64"),
        }
    }

    #[cfg(test)]
    fn column(&self, c: usize) -> &[f64] {
        self.column_f64(c)
    }

    #[cfg(test)]
    fn take_column(&mut self, c: usize) -> Vec<f64> {
        match &mut self.cols[c] {
            ValueCol::F64(v) => std::mem::take(v),
            ValueCol::F32(_) => panic!("ValueMatrix::take_column called on f32 column {c}"),
        }
    }

    /// Move column `c` out as its typed [`Col`], leaving an empty `Vec` behind.
    /// When `emit_pin` widened a Float32 storage column to `ValueCol::F64` for `PinWriter`,
    /// narrow it back to `Col::F32` here so `features.parquet` retains the exact v2 schema.
    fn take_col(&mut self, c: usize, name: String, write_f64: bool) -> Col {
        match &mut self.cols[c] {
            ValueCol::F64(v) if write_f64 => Col::F64(name, std::mem::take(v)),
            ValueCol::F64(v) => {
                let raw = std::mem::take(v);
                Col::F32(name, raw.into_iter().map(|x| x as f32).collect())
            }
            ValueCol::F32(v) => Col::F32(name, std::mem::take(v)),
        }
    }

    /// Actual allocated capacity in bytes across all remaining columns (4 B/elem for F32,
    /// 8 B/elem for F64).
    fn payload_bytes(&self) -> usize {
        self.cols
            .iter()
            .map(|c| match c {
                ValueCol::F64(v) => v.capacity() * std::mem::size_of::<f64>(),
                ValueCol::F32(v) => v.capacity() * std::mem::size_of::<f32>(),
            })
            .sum()
    }
}

/// Column index of every feature the serial assembly writes, resolved ONCE from the
/// active feature list.
///
/// The assembly used to name each feature as a string and hash it per row: ~390 lookups
/// for every PSM in the Extended set, all resolving to the same fixed permutation. The
/// permutation is known before the loop, so it is taken once here; `None` is a feature
/// the configured set does not carry, which the assembly then drops exactly as the
/// name-keyed setter did.
///
/// The field name IS the feature name, so the list below cannot drift from the names it
/// resolves, and `colix_covers_every_active_column` checks that the fields of one set
/// account for every column of that set exactly once.
macro_rules! col_ix {
    ($($field:ident),* $(,)?) => {
        struct ColIx {
            $($field: Option<usize>,)*
            /// One entry per extended-battery feature, in registry order.
            ext: Vec<Option<usize>>,
            // One entry per name of `Q1F_FEATURES` and `Q1C_FEATURES`, in list order: a
            // family's k-th value goes under its k-th name.
            q1f: Vec<Option<usize>>,
            q1c: Vec<Option<usize>>,
        }

        impl ColIx {
            fn new(cols_active: &[String], ext_names: &[&'static str]) -> ColIx {
                let idx: std::collections::HashMap<&str, usize> = cols_active
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.as_str(), i))
                    .collect();
                let by_name = |names: &[&'static str]| -> Vec<Option<usize>> {
                    names.iter().map(|n| idx.get(n).copied()).collect()
                };
                ColIx {
                    $($field: idx.get(stringify!($field)).copied(),)*
                    ext: by_name(ext_names),
                    q1f: by_name(Q1F_FEATURES),
                    q1c: by_name(Q1C_FEATURES),
                }
            }

            /// Every non-extended column this resolved, for the coverage test.
            #[cfg(test)]
            fn named(&self) -> Vec<Option<usize>> {
                let mut v = vec![$(self.$field,)*];
                for f in [&self.q1f, &self.q1c] {
                    v.extend(f.iter().copied());
                }
                v
            }

            /// Each field paired with the feature name it is spelled as, so a test can
            /// check that a field resolves to the column its OWN name denotes rather than
            /// only that the resolved columns form a permutation. `stringify!` takes the
            /// names from the field list itself, so this cannot drift from it.
            #[cfg(test)]
            fn named_pairs(&self) -> Vec<(&'static str, Option<usize>)> {
                vec![$((stringify!($field), self.$field),)*]
            }
        }
    };
}

col_ix!(
    rt_error_abs,
    rt_error_rel,
    n_matched_fragments,
    coelution_run,
    log_apex_intensity,
    frag_corr,
    frag_cosine,
    spectral_angle,
    coelution_mean,
    coelution_best,
    n_coelution_above,
    charge,
    peptide_length,
    n_proteins,
    library_norm_manhattan,
    library_rmsd,
    xcorr_coelution,
    xcorr_shape,
    sum_b_intensity,
    sum_y_intensity,
    diff_by_intensity,
    n_b_ions,
    n_y_ions,
    weighted_mass_error,
    mean_mass_error,
    isotope_corr,
    ms1_isom1_ratio,
    log_mono_ms1,
    has_ms1,
    log_sn,
    n_observations,
    base_width_rt,
    seed_score,
    seed_identified,
    matched_fraction,
    profile_cos,
    ref_corr,
    best_ref_corr,
    low_frag_coel,
    evidence,
    contrast_min,
    resid_corr,
    coel_clean,
    shadow_frac,
    peak_contested_frac,
    peak_contested_count_frac,
    peak_apportioned_frac,
    n_charge_states,
    charge_multi_flag,
    cross_charge_intensity_log,
    precursor_mass_error_ppm_abs,
    precursor_mass_error_ppm_signed,
    ms1_mass_evidence_gauss,
);

/// Percolator-style PIN written row by row as the chunks are computed. Nothing in the
/// pipeline reads it (rescore builds its own), so it is gated by `features.emit_pin`;
/// the byte output is unchanged from the single-shot writer it replaced.
struct PinWriter {
    w: std::io::BufWriter<std::fs::File>,
}

impl PinWriter {
    fn create(path: &str, feature_cols: &[String]) -> Result<PinWriter> {
        use std::io::Write as _;
        if let Some(parent) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"SpecId\tLabel\tScanNr\tExpMass\tCalcMass\t")?;
        w.write_all(feature_cols.join("\t").as_bytes())?;
        w.write_all(b"\tPeptide\tProteins\n")?;
        Ok(PinWriter { w })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_chunk(
        &mut self,
        n_cols: usize,
        m: &ValueMatrix,
        cid: &[u32],
        label: &[String],
        pform: &[String],
        protein: &[String],
        mz: &[f64],
    ) -> Result<()> {
        use std::io::Write as _;
        for i in 0..cid.len() {
            let lab = if label[i] == "decoy" { -1 } else { 1 };
            write!(
                self.w,
                "cand_{}\t{}\t{}\t{:.5}\t{:.5}\t",
                cid[i], lab, cid[i], mz[i], mz[i]
            )?;
            for c in 0..n_cols {
                let v = m.column_f64(c)[i];
                write!(self.w, "{v:.6}\t")?;
            }
            // A tab or a line break in either would shift every later column of the row.
            writeln!(
                self.w,
                "-.{}.-\t{}",
                crate::protein_annotations::tsv_safe(&pform[i]),
                crate::protein_annotations::tsv_safe(&protein[i])
            )?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        use std::io::Write as _;
        self.w.flush()?;
        Ok(())
    }
}

/// Number of distinct charge states of each row's peptidoform, indexed by the dense
/// peptidoform id of that row.
///
/// Prefers the bitmask build and falls back to the set-per-peptidoform build, which is
/// what this used to do for every run: one `HashSet<i32>` heap block per distinct
/// peptidoform, about a million live for the whole run on a real library.
#[cfg(test)]
fn charge_states_per_row(pf_of_row: &[u32], n_pf: usize, charge: &[i32]) -> Vec<f64> {
    // Both builds zip the two columns, which TRUNCATES where the old `charge[i]` indexing
    // panicked. A short charge column is an artifact-shape error, so it stays loud rather
    // than becoming a silent partial reduction over the rows that happened to line up.
    assert_eq!(
        pf_of_row.len(),
        charge.len(),
        "features: the charge column does not cover every PSM row"
    );
    charge_states_by_mask(pf_of_row, n_pf, charge)
        .unwrap_or_else(|| charge_states_by_set(pf_of_row, n_pf, charge))
}

/// Bitmask build: exact for charges in `0..32`, which covers every real precursor charge.
/// `None` when any charge falls outside that range, so the caller takes the set build and
/// the count is provably the same either way.
#[cfg(test)]
fn charge_states_by_mask(pf_of_row: &[u32], n_pf: usize, charge: &[i32]) -> Option<Vec<f64>> {
    if !charge.iter().all(|&z| (0..32).contains(&z)) {
        return None;
    }
    let mut mask: Vec<u32> = vec![0; n_pf];
    for (&pf, &z) in pf_of_row.iter().zip(charge) {
        mask[pf as usize] |= 1u32 << z;
    }
    Some(
        pf_of_row
            .iter()
            .map(|&pf| mask[pf as usize].count_ones() as f64)
            .collect(),
    )
}

/// Reference build: one set of charges per peptidoform.
#[cfg(test)]
fn charge_states_by_set(pf_of_row: &[u32], n_pf: usize, charge: &[i32]) -> Vec<f64> {
    let mut sets: Vec<std::collections::HashSet<i32>> = vec![Default::default(); n_pf];
    for (&pf, &z) in pf_of_row.iter().zip(charge) {
        sets[pf as usize].insert(z);
    }
    pf_of_row
        .iter()
        .map(|&pf| sets[pf as usize].len() as f64)
        .collect()
}

// The main-pass loader budget is leased through `crate::sched::DecoderLease`.
use crate::sched::DecoderLease;

/// Compact read-only seed corroboration table (`candidate_id` strictly ascending, unique).
/// 13 B/entry (`4 + 8 + 1` in parallel Vecs) vs ~40 B/entry for two `HashMap<u32, f64>`s,
/// loaded once and lent across all B bands of a grouped run.
/// Preserves exact `f64` bit patterns (including `-0.0`, `NaN`) and last-row-wins
/// semantics matching `HashMap::insert`.
pub struct SeedCorroboration {
    cids: Vec<u32>,
    scores: Vec<f64>,
    identified: Vec<u8>,
}

impl SeedCorroboration {
    pub fn empty() -> Self {
        Self {
            cids: Vec::new(),
            scores: Vec::new(),
            identified: Vec::new(),
        }
    }

    pub fn load(path: &str) -> Result<Self> {
        let s = TableFile::open(path)?;
        let mut cids = Vec::with_capacity(s.nrows);
        let mut scores = Vec::with_capacity(s.nrows);
        let mut identified = Vec::with_capacity(s.nrows);
        let mut sorted_unique = true;
        let mut prev: Option<u32> = None;
        let reader = s.batches(Some(&["candidate_id", "score", "spectrum_q"]), 1 << 16)?;
        let sch = reader.schema();
        let cid_ix = sch.index_of("candidate_id")?;
        let sc_ix = sch.index_of("score")?;
        let q_ix = sch.index_of("spectrum_q")?;
        for batch in reader {
            let batch = batch?;
            let c_arr = batch
                .column(cid_ix)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("{path}: candidate_id is not u32"))?;
            if c_arr.null_count() > 0 {
                anyhow::bail!("{path}: candidate_id has nulls");
            }
            let sc_arr = batch
                .column(sc_ix)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("{path}: score is not f64"))?;
            let q_arr = batch
                .column(q_ix)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("{path}: spectrum_q is not f64"))?;
            for k in 0..batch.num_rows() {
                let c = c_arr.value(k);
                let sc = if sc_arr.is_null(k) {
                    f64::NAN
                } else {
                    sc_arr.value(k)
                };
                let q = if q_arr.is_null(k) {
                    f64::NAN
                } else {
                    q_arr.value(k)
                };
                let id = u8::from(q <= 0.01);
                if let Some(p) = prev {
                    if c < p {
                        sorted_unique = false;
                    } else if c == p {
                        let last = scores.len() - 1;
                        scores[last] = sc;
                        identified[last] = id;
                        continue;
                    }
                }
                prev = Some(c);
                cids.push(c);
                scores.push(sc);
                identified.push(id);
            }
        }
        if !sorted_unique {
            // Stable sort by `cid` so the last row for any duplicate `cid` lands last.
            let mut ord: Vec<usize> = (0..cids.len()).collect();
            ord.sort_by_key(|&i| cids[i]);
            let mut nc = Vec::with_capacity(ord.len());
            let mut ns = Vec::with_capacity(ord.len());
            let mut ni = Vec::with_capacity(ord.len());
            for idx in ord {
                let c = cids[idx];
                if nc.last() == Some(&c) {
                    let last = ns.len() - 1;
                    ns[last] = scores[idx];
                    ni[last] = identified[idx];
                } else {
                    nc.push(c);
                    ns.push(scores[idx]);
                    ni.push(identified[idx]);
                }
            }
            cids = nc;
            scores = ns;
            identified = ni;
        }
        cids.shrink_to_fit();
        scores.shrink_to_fit();
        identified.shrink_to_fit();
        Ok(Self {
            cids,
            scores,
            identified,
        })
    }

    #[inline]
    pub fn get(&self, cid: u32) -> (f64, f64) {
        match self.cids.binary_search(&cid) {
            Ok(i) => (self.scores[i], f64::from(self.identified[i])),
            Err(_) => (0.0, 0.0),
        }
    }
}

pub fn run(p: FeaturesParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
/// The pass runs at the shipped chunk limits, once neither output is one of the inputs
/// (docs/31 F6).
pub fn run_hashed(p: FeaturesParams) -> Result<Written> {
    run_hashed_with_seed(p, None)
}

/// [`run_hashed`], optionally reusing a preloaded [`SeedCorroboration`] table across
/// bands of a grouped run instead of re-reading `p.seed` per band.
pub fn run_hashed_with_seed(
    p: FeaturesParams<'_>,
    seed: Option<&SeedCorroboration>,
) -> Result<Written> {
    run_with_hash_seed(p, true, seed)
}

pub(crate) fn run_with_hash(p: FeaturesParams, hash_outputs: bool) -> Result<Written> {
    run_with_hash_seed(p, hash_outputs, None)
}

fn run_with_hash_seed(
    p: FeaturesParams<'_>,
    hash_outputs: bool,
    shared_seed: Option<&SeedCorroboration>,
) -> Result<Written> {
    let mut inputs = vec![("--psms", p.psms), ("--chromatograms", p.chromatograms)];
    if let Some(seed) = p.seed {
        inputs.push(("--seed-psms", seed));
    }
    mumdia_io::refuse_output_over_input(p.out, &inputs)?;
    if !p.out_pin.is_empty() {
        mumdia_io::refuse_output_over_input(p.out_pin, &inputs)?;
    }
    run_chunked_budgeted(
        p,
        CHUNK_CHROM_ROWS,
        CHUNK_PSM_ROWS,
        None,
        PinFinish::Normal,
        LoaderSource::Leased,
        hash_outputs,
        shared_seed,
    )
}

/// [`run_with_chunk_rows`] with the PSM-row bound exposed as well; see `CHUNK_PSM_ROWS`.
/// Both limits only move chunk boundaries, which move no value.
#[cfg(test)]
fn run_with_chunk_limits(p: FeaturesParams, chunk_rows: usize, max_psm_rows: usize) -> Result<u64> {
    run_chunked_budgeted(
        p,
        chunk_rows,
        max_psm_rows,
        Some(usize::MAX),
        PinFinish::Normal,
        LoaderSource::Leased,
        true,
        None,
    )
    .map(|w| w.rows)
}

/// [`run_with_chunk_limits`] with an explicit chunk payload byte cap.
#[cfg(test)]
fn run_with_chunk_budget(
    p: FeaturesParams,
    chunk_rows: usize,
    max_psm_rows: usize,
    max_chunk_bytes: usize,
) -> Result<u64> {
    run_chunked_budgeted(
        p,
        chunk_rows,
        max_psm_rows,
        Some(max_chunk_bytes),
        PinFinish::Normal,
        LoaderSource::Leased,
        true,
        None,
    )
    .map(|w| w.rows)
}

/// How the PIN is closed. `Fail` exists only under `cfg(test)` and injects a failure at
/// the flush, which is the one step of the stage that can fail after every chunk has been
/// computed but before the features table is published. It is a parameter rather than a
/// global so that `a_failed_pin_finish_does_not_publish_the_features_table` cannot
/// interfere with any other test in this binary.
#[derive(Clone, Copy)]
enum PinFinish {
    Normal,
    #[cfg(test)]
    Fail,
}

impl PinFinish {
    fn apply(self, w: PinWriter) -> Result<()> {
        match self {
            PinFinish::Normal => w.finish(),
            #[cfg(test)]
            PinFinish::Fail => {
                drop(w);
                Err(anyhow!("features: injected PIN flush failure"))
            }
        }
    }
}

/// [`run`] with an explicit chunk size. Only the chunk boundaries change with it: the
/// feature VALUES, the row order and the PIN bytes do not, which is what the
/// `features_chunking_is_value_preserving` test asserts -- the PIN by hash, the table
/// column by column, because a chunk is one `TableWriter::write_cols` call and the parquet
/// encoder places its data-page boundaries by accumulated bytes within each call. A run
/// whose chunk boundaries move therefore writes a features.parquet with the same values
/// and different BYTES once the table exceeds one row group
/// (`moving_a_chunk_boundary_moves_parquet_bytes_above_one_row_group` measures it), and
/// both chunk limits move boundaries. No stage decodes a different value because of it,
/// but the bytes are not private to this stage: when compete keeps every row it publishes
/// these exact bytes as `psms_competed.parquet` (docs/11 "compete: how the competed table
/// is published"), so a change to `CHUNK_CHROM_ROWS`, `CHUNK_PSM_ROWS` or the writer
/// thread's chunking also moves the competed table's bytes and its recorded content hash,
/// and on a grouped run the pooled competed table's. `psms_scored.parquet` and everything
/// after it are unaffected.
pub fn run_with_chunk_rows(p: FeaturesParams, chunk_rows: usize) -> Result<u64> {
    run_chunked_budgeted(
        p,
        chunk_rows,
        CHUNK_PSM_ROWS,
        Some(usize::MAX),
        PinFinish::Normal,
        LoaderSource::Leased,
        true,
        None,
    )
    .map(|w| w.rows)
}

/// Returns `true` when the chromatogram table's traces reach beyond the RT windows (a
/// trace pad in its report, `chromatograms::recorded_trace_pad`), validating that `rt_lo`
/// and `rt_hi` exist without reading the full columns up front.
fn check_trace_pad(psms: &TableFile, chromatograms: &str) -> Result<bool> {
    let pad = crate::chromatograms::recorded_trace_pad(chromatograms);
    if pad <= 0.0 {
        return Ok(false);
    }
    if !(psms.has_column("rt_lo") && psms.has_column("rt_hi")) {
        anyhow::bail!(
            "{chromatograms}: the traces reach {pad} s beyond the RT windows, and the extracted \
             rows carry no rt_lo / rt_hi to cut them back to (extract.emit_rt_window)"
        );
    }
    Ok(true)
}

/// Main-pass loaders beyond each pass's first, PROCESS-WIDE: [`run`] is called from inside a rayon `par_iter` when
/// `groups.parallel > 1` or `experiment.parallel_runs > 1`, and each loader holds one
/// decoded chunk (0.92 GiB of traces at the HYE benchmark shape), so a per-pass allowance
/// would multiply with the concurrency. Every pass keeps the one loader it always had and
/// takes up to `features.chrom_loaders - 1` more from this pool, whatever is left of it, so
/// `C` concurrent passes run at most `C + MAIN_LOADER_EXTRAS` loaders.
const MAIN_LOADER_EXTRAS: usize = 4;

/// Extra main-pass loaders of the [`MAIN_LOADER_EXTRAS`] pool not currently leased.
static MAIN_LOADER_BUDGET: crate::sched::BudgetPool =
    crate::sched::BudgetPool::new(MAIN_LOADER_EXTRAS);

/// Fair per-chain cap on extra loader permits so early chains cannot starve later chains to
/// one loader when total pool capacity is below `want_extra * chains`.
fn fair_extra_loaders_for_chain(
    want_extra: usize,
    total_extra_capacity: usize,
    chains: usize,
) -> usize {
    if chains <= 1 {
        return want_extra;
    }
    want_extra.min(total_extra_capacity / chains)
}

/// Per-chunk payload byte budget given concurrent chains, per-chain loaders, and available RAM.
fn chunk_byte_budget_for(
    chains: usize,
    loaders_per_chain: usize,
    avail_bytes: Option<u64>,
) -> usize {
    let chains = chains.max(1);
    let slots_per_chain = loaders_per_chain.max(1).saturating_add(1);
    let by_chains = CHUNK_TRACE_BYTES_MAX / chains;
    let cap = match avail_bytes {
        Some(avail) if avail > 0 => {
            let total_store_cap = (avail as f64 * CHROM_STORE_MEM_FRACTION) as u64;
            let total_slots = (chains as u64)
                .saturating_mul(slots_per_chain as u64)
                .max(1);
            let by_mem = usize::try_from(total_store_cap / total_slots).unwrap_or(usize::MAX);
            by_chains.min(by_mem)
        }
        _ => by_chains,
    };
    cap.clamp(CHUNK_TRACE_BYTES_MIN, CHUNK_TRACE_BYTES_MAX)
}

/// Extra slots to add to [`MAIN_LOADER_BUDGET`] without pushing concurrent chunk stores
/// past [`CHROM_STORE_MEM_FRACTION`] of available RAM (conservative `0` when unreadable).
fn grow_loaders_addition(chrom_loaders: usize, chains: usize, avail_bytes: Option<u64>) -> usize {
    let need = chrom_loaders
        .max(1)
        .saturating_sub(1)
        .saturating_mul(chains);
    if need <= MAIN_LOADER_EXTRAS {
        return 0;
    }
    let Some(avail) = avail_bytes else {
        return 0;
    };
    let slot_bytes = (CHUNK_TRACE_BYTES_MAX / chains.max(1))
        .clamp(CHUNK_TRACE_BYTES_MIN, CHUNK_TRACE_BYTES_MAX) as u64;
    let total_slots_fit = ((avail as f64 * CHROM_STORE_MEM_FRACTION) as u64 / slot_bytes) as usize;
    let base_slots = chains.saturating_mul(2);
    let max_extra_fit = total_slots_fit.saturating_sub(base_slots);
    need.min(max_extra_fit).saturating_sub(MAIN_LOADER_EXTRAS)
}

/// Cap one pass's requested loader count so its resident slots (`loaders + 1`) stay within
/// its share of [`CHROM_STORE_MEM_FRACTION`] of available RAM.
fn loaders_capped_by_memory(
    want: usize,
    chains: usize,
    est_chunk_bytes: usize,
    avail_bytes: Option<u64>,
) -> usize {
    let want = want.max(1);
    if want == 1 || est_chunk_bytes == 0 {
        return want;
    }
    let Some(avail) = avail_bytes else {
        return want;
    };
    let chain_store_cap = ((avail as f64 * CHROM_STORE_MEM_FRACTION) as u64) / chains.max(1) as u64;
    let total_slots = (chain_store_cap / est_chunk_bytes as u64) as usize;
    want.min(total_slots.saturating_sub(1).max(1))
}

/// Grow the main-pass loader pool so that `chains` concurrent passes can each take the
/// `chrom_loaders - 1` extra loaders a pass alone takes, until the guard drops; `None` when
/// the pool already holds that many or memory headroom does not permit expanding it. For the
/// per-run chains of an automatic `run-experiment` plan, which were sized on the peak of a
/// pass that had its loaders (`sched::BudgetGrowth`).
pub(crate) fn grow_loaders_for_chains(
    chrom_loaders: usize,
    chains: usize,
) -> Option<crate::sched::BudgetGrowth> {
    let avail = crate::sched::memory_reading().map(|m| m.available);
    let add = grow_loaders_addition(chrom_loaders, chains, avail);
    (add > 0).then(|| crate::sched::BudgetGrowth::add(&MAIN_LOADER_BUDGET, add))
}

/// The main pass's loader request before the pool lease: `features.chrom_loaders` (at
/// least one), and no more than there are chunks to decode or threads in the rayon pool.
/// The pool is what `--threads` sizes, so a run held to one thread decodes on one loader,
/// as it did before the loaders were parallel, instead of adding decode threads the
/// thread budget did not grant. Under `groups.parallel` or `experiment.parallel_runs` the
/// pool is the whole pool, and [`MAIN_LOADER_EXTRAS`] is the bound that applies there.
fn main_loaders_wanted(chrom_loaders: usize, chunks: usize, threads: usize) -> usize {
    chrom_loaders.max(1).min(chunks.max(1)).min(threads.max(1))
}

/// How a main pass gets its loaders.
#[derive(Clone, Copy)]
enum LoaderSource {
    /// Every production call: [`main_loaders_wanted`], the loaders beyond the first
    /// leased from [`MAIN_LOADER_BUDGET`], so a pass may run fewer than it asked for.
    Leased,
    /// Exactly `loaders` loaders (capped by the chunk count only), nothing leased, and an
    /// optional injected failure. Tests use it so that a test of the multi-loader
    /// hand-over cannot quietly run one loader because another test in the same process
    /// holds the shared pool, and so that the failure paths can be driven on purpose.
    #[cfg(test)]
    Exact {
        loaders: usize,
        fault: Option<LoadFault>,
    },
}

/// A failure injected into one chunk's decode ([`LoaderSource::Exact`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct LoadFault {
    /// The chunk whose decode fails.
    at: usize,
    /// Panic in the loader instead of returning an error.
    panic: bool,
    /// Hold chunk `at - 1`'s decode until the failure at `at` has stopped the pass, so
    /// the failure lands while the chunk before it is still being decoded: the
    /// out-of-order case the in-order hand-over exists for. Needs two loaders or more
    /// (with one, chunk `at` is only claimed after `at - 1`); the hold gives up after ten
    /// seconds so a wrong setup fails its test instead of hanging it.
    hold_prev: bool,
}

/// Decode one planned chunk (`n_rows` chromatogram rows from `first`) on its own, from
/// its row span, with a fragment-name table of its own.
///
/// The chunk is the same whichever thread reads it and whatever was read before it: its
/// rows are fixed by the plan, [`ChromChunk`] is built from them in table order, and the
/// candidate grouping, the axis dedup and every stored value depend on those rows alone.
/// The name ids do differ from a table shared across chunks, but nothing reads an id
/// except to look its string up in the table the chunk travels with
/// ([`ChromChunk::frag_rows`], [`ChromChunk::ms1_rows`]). A zero-row chunk (PSM rows with
/// no chromatogram rows) is an empty chunk, as the sequential stream returned for it.
///
/// A span decodes whole row groups, so a chunk that starts or ends inside one decodes
/// and discards the rest of it: at most one 65,536-row group at each end of a ~1M-row
/// chunk, against the single sequential stream that decoded every row once.
///
/// `want_im` also reads each row's per-point 1/K0 where the table has it (the ion-mobility
/// family, [`ChromStream::open`]).
#[cfg(test)]
fn load_chunk(
    ch: &TableFile,
    first: usize,
    n_rows: usize,
    want_im: bool,
) -> Result<(ChromChunk, NameTab)> {
    load_chunk_opts(ch, first, n_rows, want_im, false, None)
}

#[cfg(test)]
fn load_chunk_with(
    ch: &TableFile,
    first: usize,
    n_rows: usize,
    want_im: bool,
    prefetch: bool,
) -> Result<(ChromChunk, NameTab)> {
    load_chunk_opts(ch, first, n_rows, want_im, prefetch, None)
}

/// [`load_chunk`], with optional single-batch prefetch and explicit decode-group cap.
fn load_chunk_opts(
    ch: &TableFile,
    first: usize,
    n_rows: usize,
    want_im: bool,
    prefetch: bool,
    decode_threads: Option<usize>,
) -> Result<(ChromChunk, NameTab)> {
    let mut names = NameTab::default();
    if n_rows == 0 {
        return Ok((ChromChunk::new(want_im), names));
    }
    let span = ch.span(first, n_rows)?;
    let mut stream = ChromStream::open_opts(&span, want_im, prefetch, decode_threads)?;
    let chunk = stream.read_chunk(n_rows, &mut names)?;
    Ok((chunk, names))
}

/// The main pass's chromatogram loaders and the ordered hand-over to the computation.
///
/// `loaders` threads each claim the next unclaimed chunk, decode it with [`load_chunk`] and
/// park it; the computation takes chunk `j` only after chunk `j - 1`, so the features are
/// computed, assembled and written in table order exactly as with one sequential loader.
/// A loader may claim chunk `j` only while `j < taken + loaders`, where `taken` is the
/// number of chunks the computation has taken, so at most `loaders` chunks are decoded or
/// being decoded ahead of it, and `loaders + 1` are resident with the one it is computing.
/// With one loader that is the previous bound exactly: one chunk computed, one decoded.
///
/// Errors keep the order too. A failed chunk is parked like any other and no further chunk
/// is claimed; the chunks before it were claimed earlier (claims are in order), so the
/// computation receives them first and then the error, at the same chunk as before. A
/// loader that dies without parking its chunk (a panic) is counted out, so the computation
/// reports that the loaders stopped instead of waiting for a chunk that will never come.
struct ChunkLoader<'a> {
    ch: &'a TableFile,
    first: &'a [usize],
    rows: &'a [usize],
    loaders: usize,
    /// Read the per-point 1/K0 as well ([`load_chunk`]).
    want_im: bool,
    /// Decode each chunk's batches one ahead of the copy ([`load_chunk_opts`]).
    prefetch: bool,
    /// Optional explicit decode-group cap passed to [`ChromStream::open_opts`].
    decode_threads: Option<usize>,
    state: std::sync::Mutex<LoadState>,
    cv: std::sync::Condvar,
    #[cfg(test)]
    fault: Option<LoadFault>,
}

/// [`ChunkLoader`]'s shared state; see there.
struct LoadState {
    /// The next chunk no loader has claimed.
    next: usize,
    /// Chunks the computation has taken.
    taken: usize,
    /// Decoded chunks the computation has not taken yet, by chunk index. An ordered map so
    /// that nothing about the hand-over depends on hash iteration.
    ready: std::collections::BTreeMap<usize, Result<(ChromChunk, NameTab)>>,
    /// Claim nothing more: a chunk failed, or the computation has stopped.
    stop: bool,
    /// Loaders still running.
    live: usize,
}

impl<'a> ChunkLoader<'a> {
    fn new(
        ch: &'a TableFile,
        first: &'a [usize],
        rows: &'a [usize],
        loaders: usize,
        want_im: bool,
    ) -> ChunkLoader<'a> {
        ChunkLoader {
            ch,
            first,
            rows,
            loaders: loaders.max(1),
            want_im,
            prefetch: false,
            decode_threads: None,
            state: std::sync::Mutex::new(LoadState {
                next: 0,
                taken: 0,
                ready: std::collections::BTreeMap::new(),
                stop: false,
                live: loaders.max(1),
            }),
            cv: std::sync::Condvar::new(),
            #[cfg(test)]
            fault: None,
        }
    }

    /// Decode each chunk's batches one ahead of the copy into the chunk, on a thread of
    /// each loader's own ([`Batches::prefetch`]).
    fn with_prefetch(mut self, prefetch: bool) -> ChunkLoader<'a> {
        self.prefetch = prefetch;
        self
    }

    fn with_decode_threads(mut self, decode_threads: Option<usize>) -> ChunkLoader<'a> {
        self.decode_threads = decode_threads;
        self
    }

    #[cfg(test)]
    fn with_fault(mut self, fault: Option<LoadFault>) -> ChunkLoader<'a> {
        self.fault = fault;
        self
    }

    /// The injected failure's effect on chunk `j` before its decode: hold it (see
    /// [`LoadFault::hold_prev`]) or panic.
    #[cfg(test)]
    fn inject_before(&self, j: usize) {
        let Some(f) = self.fault else { return };
        if f.hold_prev && j + 1 == f.at {
            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            let mut st = self.lock();
            while !st.stop {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                st = self
                    .cv
                    .wait_timeout(st, left)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
            }
        }
        if f.panic && j == f.at {
            panic!("features: injected loader panic at chunk {j}");
        }
    }

    /// The injected failure's effect on chunk `j`'s decode result.
    #[cfg(test)]
    fn inject_after(
        &self,
        j: usize,
        r: Result<(ChromChunk, NameTab)>,
    ) -> Result<(ChromChunk, NameTab)> {
        match self.fault {
            Some(f) if !f.panic && j == f.at => {
                Err(anyhow!("features: injected load failure at chunk {j}"))
            }
            _ => r,
        }
    }

    /// The state, whether or not another thread panicked holding it: every update below
    /// leaves the state consistent before it can panic, and the only panics possible while
    /// the lock is held are allocation failures.
    fn lock(&self) -> std::sync::MutexGuard<'_, LoadState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn wait<'g>(
        &self,
        g: std::sync::MutexGuard<'g, LoadState>,
    ) -> std::sync::MutexGuard<'g, LoadState> {
        self.cv
            .wait(g)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// One loader thread's loop: claim, decode, park, until every chunk is claimed or the
    /// pass stops.
    fn run(&self, timers: &PassTimers) {
        // Counted out on every exit, a panic included, so `take` cannot wait forever. A
        // panic also stops the pass: the chunk it was decoding is never parked, so the
        // other loaders would otherwise fill the window past it and wait for a computation
        // that is itself waiting for the missing chunk.
        struct Exit<'l, 'a>(&'l ChunkLoader<'a>);
        impl Drop for Exit<'_, '_> {
            fn drop(&mut self) {
                let mut st = self.0.lock();
                st.live -= 1;
                if std::thread::panicking() {
                    st.stop = true;
                }
                drop(st);
                self.0.cv.notify_all();
            }
        }
        let _exit = Exit(self);
        let mut seq_stream: Option<ChromStream> = None;
        loop {
            let j = {
                let mut st = self.lock();
                loop {
                    if st.stop || st.next >= self.rows.len() {
                        return;
                    }
                    if st.next < st.taken + self.loaders {
                        break;
                    }
                    let blocked = Instant::now();
                    st = self.wait(st);
                    timers.add(&timers.loader_blocked_ns, blocked);
                }
                st.next += 1;
                // The window: never more than `loaders` chunks claimed ahead of the
                // computation, which is what bounds the resident chunks at `loaders + 1`.
                debug_assert!(st.next - st.taken <= self.loaders);
                st.next - 1
            };
            #[cfg(test)]
            self.inject_before(j);
            let busy = Instant::now();
            let r = if self.loaders == 1 {
                if self.rows[j] == 0 {
                    Ok((ChromChunk::new(self.want_im), NameTab::default()))
                } else {
                    let mut names = NameTab::default();
                    let opened = if seq_stream.is_none() {
                        match ChromStream::open_opts(
                            self.ch,
                            self.want_im,
                            self.prefetch,
                            self.decode_threads,
                        ) {
                            Ok(s) => {
                                seq_stream = Some(s);
                                Ok(())
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        Ok(())
                    };
                    match opened {
                        Err(e) => Err(e),
                        Ok(()) => seq_stream
                            .as_mut()
                            .expect("sequential stream open")
                            .read_chunk(self.rows[j], &mut names)
                            .map(|chunk| (chunk, names)),
                    }
                }
            } else {
                load_chunk_opts(
                    self.ch,
                    self.first[j],
                    self.rows[j],
                    self.want_im,
                    false,
                    self.decode_threads,
                )
            };
            #[cfg(test)]
            let r = self.inject_after(j, r);
            timers.add(&timers.loader_busy_ns, busy);
            let failed = r.is_err();
            let mut st = self.lock();
            if failed {
                st.stop = true;
            }
            st.ready.insert(j, r);
            drop(st);
            if failed {
                drop(seq_stream.take());
            }
            self.cv.notify_all();
        }
    }

    /// Chunk `j`, blocking until a loader has parked it. `None` when every loader has
    /// exited without parking it, which only a loader panic can cause.
    fn take(&self, j: usize) -> Option<Result<(ChromChunk, NameTab)>> {
        let mut st = self.lock();
        loop {
            if let Some(r) = st.ready.remove(&j) {
                st.taken += 1;
                drop(st);
                self.cv.notify_all();
                return Some(r);
            }
            if st.live == 0 {
                return None;
            }
            st = self.wait(st);
        }
    }

    /// Stop the loaders when the returned guard drops: nothing more is claimed and every
    /// loader waiting for the window wakes and exits. A loader in the middle of a decode
    /// finishes it first, and its chunk is dropped with the loader.
    fn release_on_drop(&self) -> impl Drop + '_ {
        struct Release<'l, 'a>(&'l ChunkLoader<'a>);
        impl Drop for Release<'_, '_> {
            fn drop(&mut self) {
                self.0.lock().stop = true;
                self.0.cv.notify_all();
            }
        }
        Release(self)
    }
}

/// Where the chunked pass spends its time (perf survey P0), so the next optimisation can
/// be sized from a log line instead of from a cost model.
///
/// The pass is a three-stage pipeline (loader thread(s) decoding chromatogram chunks,
/// the calling thread computing and assembling the features of one chunk, a writer thread
/// encoding the previous chunk's columns), and its wall time is set by whichever stage is
/// busiest. Each stage records its BUSY time and the time it spent BLOCKED on a
/// neighbour, so the binding stage is the one that is busy while the others wait on it: a
/// pass whose `wait_for_loader_ms` is large and whose `loader_blocked_ms` is small is
/// decode-bound, and one whose `loader_blocked_ms` and `writer_idle_ms` are both large
/// while `compute_ms` dominates is compute-bound. Busy time is summed over threads, so
/// with several loaders it can exceed the wall time.
///
/// Relaxed atomics: the counters are read once, after every thread has been joined.
/// Nothing here feeds a value, a file or a hash; the only output is the log line.
#[derive(Default)]
struct PassTimers {
    /// Loader threads decoding and storing chunks, summed over loaders.
    loader_busy_ns: std::sync::atomic::AtomicU64,
    /// Loader threads waiting for the computation to take a chunk, because the decode
    /// window ([`ChunkLoader`]) is full; summed over loaders.
    loader_blocked_ns: std::sync::atomic::AtomicU64,
    /// The computation waiting for the next chunk to be decoded.
    wait_loader_ns: std::sync::atomic::AtomicU64,
    /// The parallel per-PSM kernels (`fragment_features`, the Evidence build through
    /// [`PeakTraces`] and [`evidence_from`], the families).
    compute_ns: std::sync::atomic::AtomicU64,
    /// The serial assembly of the value matrix, the PIN and the output columns.
    assemble_ns: std::sync::atomic::AtomicU64,
    /// The computation waiting for the writer to take the finished columns.
    wait_writer_ns: std::sync::atomic::AtomicU64,
    /// The writer encoding columns (and closing the file).
    writer_busy_ns: std::sync::atomic::AtomicU64,
    /// The writer waiting for the next chunk's columns.
    writer_idle_ns: std::sync::atomic::AtomicU64,
}

impl PassTimers {
    fn add(&self, slot: &std::sync::atomic::AtomicU64, since: Instant) {
        let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        slot.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }

    fn ms(slot: &std::sync::atomic::AtomicU64) -> u64 {
        slot.load(std::sync::atomic::Ordering::Relaxed) / 1_000_000
    }

    /// The stage that was busiest per thread: the loaders' busy time is shared across
    /// `loaders` threads, the computation's and the writer's belong to one thread each.
    fn binding(&self, loaders: usize) -> &'static str {
        let loader = Self::ms(&self.loader_busy_ns) / loaders.max(1) as u64;
        let compute = Self::ms(&self.compute_ns) + Self::ms(&self.assemble_ns);
        let writer = Self::ms(&self.writer_busy_ns);
        if loader >= compute && loader >= writer {
            "loader"
        } else if writer >= compute {
            "writer"
        } else {
            "compute"
        }
    }

    fn log(&self, wall: std::time::Duration, loaders: usize, chunks: usize) {
        info!(
            wall_ms = u64::try_from(wall.as_millis()).unwrap_or(u64::MAX),
            chunks,
            loaders,
            loader_busy_ms = Self::ms(&self.loader_busy_ns),
            loader_blocked_ms = Self::ms(&self.loader_blocked_ns),
            wait_for_loader_ms = Self::ms(&self.wait_loader_ns),
            compute_ms = Self::ms(&self.compute_ns),
            assemble_ms = Self::ms(&self.assemble_ns),
            wait_for_writer_ms = Self::ms(&self.wait_writer_ns),
            writer_busy_ms = Self::ms(&self.writer_busy_ns),
            writer_idle_ms = Self::ms(&self.writer_idle_ns),
            binding = self.binding(loaders),
            "features: pass timers"
        );
    }
}

#[cfg(test)]
fn run_chunked(
    p: FeaturesParams,
    chunk_rows: usize,
    max_psm_rows: usize,
    pin_finish: PinFinish,
    loaders: LoaderSource,
) -> Result<Written> {
    run_chunked_budgeted(
        p,
        chunk_rows,
        max_psm_rows,
        Some(usize::MAX),
        pin_finish,
        loaders,
        true,
        None,
    )
}

type FlatList = (Vec<usize>, Vec<f32>);

fn reject_str_null(name: &str, row: usize) -> anyhow::Error {
    anyhow!(
        "column '{name}' has a NULL at row {row}, but it is a required column. Nullable \
         columns are written through the Opt* variants and read through the opt_* \
         accessors; a NULL here would otherwise be substituted with 0 or an empty string. \
         Fix or drop the row"
    )
}

#[inline]
fn opt_from_nan(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

#[inline]
fn opt_f64_or(col: &Option<Vec<f64>>, r: usize, default: f64) -> f64 {
    col.as_deref().map_or(default, |v| v[r])
}

#[inline]
fn opt_f32_or(col: &Option<Vec<f32>>, r: usize, default: f32) -> f32 {
    col.as_deref().map_or(default, |v| v[r])
}

#[inline]
fn opt_i32_or(col: &Option<Vec<i32>>, r: usize, default: i32) -> i32 {
    col.as_deref().map_or(default, |v| v[r])
}

#[inline]
fn opt_nan_at(col: &Option<Vec<f64>>, r: usize) -> Option<f64> {
    col.as_deref().and_then(|v| opt_from_nan(v[r]))
}

#[inline]
fn f64_at(a: &Float64Array, k: usize) -> f64 {
    if a.is_null(k) {
        f64::NAN
    } else {
        a.value(k)
    }
}

fn push_f64_col(out: &mut Vec<f64>, col: &ArrayRef, name: &str) -> Result<()> {
    let a = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not f64"))?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        out.reserve(a.len());
        for k in 0..a.len() {
            out.push(f64_at(a, k));
        }
    }
    Ok(())
}

fn push_f32_col(out: &mut Vec<f32>, col: &ArrayRef, name: &str) -> Result<()> {
    let a = col
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not f32"))?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        out.reserve(a.len());
        for k in 0..a.len() {
            out.push(if a.is_null(k) { f32::NAN } else { a.value(k) });
        }
    }
    Ok(())
}

fn push_i32_col(
    out: &mut Vec<i32>,
    col: &ArrayRef,
    name: &str,
    path: &str,
    row_base: usize,
) -> Result<()> {
    require_no_nulls(col.as_ref(), name, path, row_base)?;
    let a = col
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not i32"))?;
    out.extend_from_slice(a.values());
    Ok(())
}

fn push_u32_col(
    out: &mut Vec<u32>,
    col: &ArrayRef,
    name: &str,
    path: &str,
    row_base: usize,
) -> Result<()> {
    require_no_nulls(col.as_ref(), name, path, row_base)?;
    let a = col
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("column '{name}' is not u32"))?;
    out.extend_from_slice(a.values());
    Ok(())
}

fn push_list_f32_flat_col(
    offsets: &mut Vec<usize>,
    values: &mut Vec<f32>,
    col: &ArrayRef,
    name: &str,
) -> Result<()> {
    if offsets.is_empty() {
        offsets.push(0);
    }
    let list = ListF32::of(col, name)?;
    offsets.reserve(list.len());
    for k in 0..list.len() {
        let row = list.row_slice(k, name)?;
        values.extend_from_slice(row);
        offsets.push(values.len());
    }
    Ok(())
}

fn push_str_col(out: &mut Vec<String>, col: &ArrayRef, name: &str, row_base: usize) -> Result<()> {
    let view = StrBatch::of(col).ok_or_else(|| anyhow!("column '{name}' is not utf8"))?;
    if col.null_count() > 0 {
        let row = (0..col.len()).find(|&i| col.is_null(i)).unwrap_or(0);
        return Err(reject_str_null(name, row_base + row));
    }
    out.reserve(col.len());
    match view {
        StrBatch::Plain(a) => {
            for k in 0..a.len() {
                if a.is_null(k) {
                    return Err(reject_str_null(name, row_base + k));
                }
                out.push(a.value(k).to_string());
            }
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            for (k, &key_raw) in keys.iter().enumerate() {
                if key_nulls.is_some_and(|n| n.is_null(k)) {
                    return Err(reject_str_null(name, row_base + k));
                }
                let key = usize::try_from(key_raw)
                    .ok()
                    .filter(|&i| i < values.len())
                    .ok_or_else(|| reject_str_null(name, row_base + k))?;
                if values.is_null(key) {
                    return Err(reject_str_null(name, row_base + k));
                }
                out.push(values.value(key).to_string());
            }
        }
    }
    Ok(())
}

fn push_str_memo_col<T: Copy + PartialEq>(
    out: &mut Vec<String>,
    meta: &mut Vec<T>,
    col: &ArrayRef,
    name: &str,
    row_base: usize,
    unset: T,
    compute: fn(&str) -> T,
) -> Result<()> {
    let view = StrBatch::of(col).ok_or_else(|| anyhow!("column '{name}' is not utf8"))?;
    if col.null_count() > 0 {
        let row = (0..col.len()).find(|&i| col.is_null(i)).unwrap_or(0);
        return Err(reject_str_null(name, row_base + row));
    }
    out.reserve(col.len());
    meta.reserve(col.len());
    match view {
        StrBatch::Plain(a) => {
            for k in 0..a.len() {
                if a.is_null(k) {
                    return Err(reject_str_null(name, row_base + k));
                }
                let s = a.value(k);
                out.push(s.to_string());
                meta.push(compute(s));
            }
        }
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            let mut memo = vec![unset; values.len()];
            for (k, &key_raw) in keys.iter().enumerate() {
                if key_nulls.is_some_and(|n| n.is_null(k)) {
                    return Err(reject_str_null(name, row_base + k));
                }
                let key = usize::try_from(key_raw)
                    .ok()
                    .filter(|&i| i < values.len())
                    .ok_or_else(|| reject_str_null(name, row_base + k))?;
                if values.is_null(key) {
                    return Err(reject_str_null(name, row_base + k));
                }
                let s = values.value(key);
                let v = if memo[key] == unset {
                    let computed = compute(s);
                    memo[key] = computed;
                    computed
                } else {
                    memo[key]
                };
                out.push(s.to_string());
                meta.push(v);
            }
        }
    }
    Ok(())
}

fn protein_count(p: &str) -> usize {
    p.matches(';').count() + 1
}

struct PsmSchema {
    has_peak_rank: bool,
    has_deconv_expl: bool,
    has_deconv_act: bool,
    has_deconv_shr: bool,
    has_deconv_col: bool,
    has_deconv_sha: bool,
    has_n_pred: bool,
    has_rt_window: bool,
    has_contested: bool,
    has_contested_count: bool,
    has_apportioned: bool,
    has_ms1_isom1: bool,
    has_ms1_mono: bool,
    has_ms1_iso1: bool,
    has_ms1_iso2: bool,
    has_ms1_mono_ppm: bool,
    has_apex_im: bool,
    has_apex_im_mad: bool,
    has_ms1_apex_im: bool,
    has_im_pred_cal: bool,
    q1f_names: &'static [&'static str],
    q1s_names: Vec<&'static str>,
    q1c_tol: Option<Q1FragTolerances>,
}

impl PsmSchema {
    fn inspect(
        ps: &TableFile,
        psms_path: &str,
        cfg: &FeaturesConfig,
        im_on: bool,
        extended: bool,
        q1_tolerances: Option<Q1FragTolerances>,
    ) -> Result<PsmSchema> {
        let check_cols = |names: &[&str], key: &str, how: &str| -> Result<()> {
            for c in names {
                if !ps.has_column(c) {
                    anyhow::bail!(
                        "features: {key} is on, but {psms_path} has no {c} column; {how}"
                    );
                }
            }
            Ok(())
        };
        let q1f_names: &'static [&'static str] = if cfg.q1_fragment_features.on() {
            check_cols(
                Q1F_FEATURES,
                "features.q1_fragment_features",
                "extract writes the per-fragment Q1 decision columns under extract.q1_fragments",
            )?;
            Q1F_FEATURES
        } else {
            &[]
        };
        let q1s_names = q1s_feature_names(cfg);
        if !q1s_names.is_empty() {
            check_cols(
                &q1s_names,
                "features.q1_precursor / q1_multiscale / q1_deconvolved",
                "extract writes it under the same key with extract.q1_fragments",
            )?;
        }
        let q1c_tol = if cfg.q1_consistency.on() && extended {
            let tol = q1_tolerances.ok_or_else(|| {
                anyhow!(
                    "features: features.q1_consistency reads the per-fragment Q1 decisions \
                     against the run's learned tolerances, and none were given; pass the \
                     run's cal.json (mumdia features --q1-cal)"
                )
            })?;
            for c in super::q1consist::LISTS {
                if !ps.has_column(c) {
                    anyhow::bail!(
                        "features: features.q1_consistency is on, but {psms_path} has no {c} \
                         column; extract writes the per-fragment Q1 decisions under \
                         extract.q1_fragments"
                    );
                }
            }
            Some(tol)
        } else {
            None
        };
        let has_ms1_mono_ppm = if cfg.ms1_mass_error {
            if !ps.has_column("ms1_mono_ppm") {
                warn!(
                    psms = %psms_path,
                    "features: features.ms1_mass_error is on, but {psms_path} has no ms1_mono_ppm column; \
                     emitted neutral 0.0 MS1 mass-error features"
                );
                false
            } else {
                true
            }
        } else {
            false
        };
        Ok(PsmSchema {
            has_peak_rank: ps.has_column("peak_rank"),
            has_deconv_expl: ps.has_column("deconv_explained_frac"),
            has_deconv_act: ps.has_column("deconv_active"),
            has_deconv_shr: ps.has_column("deconv_share"),
            has_deconv_col: ps.has_column("deconv_max_collinearity"),
            has_deconv_sha: ps.has_column("shadow_kept_frac"),
            has_n_pred: ps.has_column("n_predicted_fragments"),
            has_rt_window: ps.has_column("rt_lo") && ps.has_column("rt_hi"),
            has_contested: ps.has_column("contested_frac"),
            has_contested_count: ps.has_column("contested_count_frac"),
            has_apportioned: ps.has_column("apportioned_frac"),
            has_ms1_isom1: ps.has_column("ms1_isom1"),
            has_ms1_mono: ps.has_column("ms1_mono"),
            has_ms1_iso1: ps.has_column("ms1_iso1"),
            has_ms1_iso2: ps.has_column("ms1_iso2"),
            has_ms1_mono_ppm,
            has_apex_im: im_on && ps.has_column("apex_im"),
            has_apex_im_mad: im_on && ps.has_column("apex_im_mad"),
            has_ms1_apex_im: im_on && ps.has_column("ms1_apex_im"),
            has_im_pred_cal: im_on && ps.has_column("im_pred_cal"),
            q1f_names,
            q1s_names,
            q1c_tol,
        })
    }
}

enum PfChargeCount {
    Empty,
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl PfChargeCount {
    #[inline]
    fn get(&self, pf: usize) -> u32 {
        match self {
            PfChargeCount::Empty => 0,
            PfChargeCount::U16(v) => v[pf] as u32,
            PfChargeCount::U32(v) => v[pf],
        }
    }
}

struct PrepassSummary {
    psm_cid: Vec<u32>,
    gradient: f64,
    w_global: f64,
    pform_id: Vec<u32>,
    pf_int: Vec<f64>,
    pf_charge_count: PfChargeCount,
}

/// One streaming pre-pass over `psms_extracted.parquet`: collects `candidate_id` for chunk
/// planning, `w_global` (if RT windows exist), `gradient` (only if Parquet row-group stats
/// are missing/NaN), and cross-charge peptidoform aggregates (only when `extended`).
fn run_prepass(
    ps: &TableFile,
    psms_path: &str,
    has_rt_window: bool,
    extended: bool,
) -> Result<PrepassSummary> {
    let rg_stats = ps.row_group_stats("apex_rt")?;
    let stats_ok = rg_stats
        .iter()
        .all(|s| s.rows == 0 || s.max.is_some_and(|v| !v.is_nan()));
    let mut pre_cols: Vec<&str> = vec!["candidate_id"];
    if has_rt_window {
        pre_cols.extend_from_slice(&["rt_pred_cal", "rt_lo", "rt_hi"]);
    }
    if !stats_ok {
        pre_cols.push("apex_rt");
    }
    let dict_cols: &[&str] = if extended {
        pre_cols.extend_from_slice(&["peptidoform", "charge", "apex_intensity"]);
        &["peptidoform"]
    } else {
        &[]
    };
    let reader = ps.scan_dict(
        Some(&pre_cols),
        65_536,
        dict_cols,
        &ScanOptions::default().with_decode_threads(1),
    )?;
    let rschema = reader.schema();
    let col_idx = |name: &str| -> Result<usize> {
        rschema
            .index_of(name)
            .map_err(|_| anyhow!("column '{name}' missing from batch schema of {psms_path}"))
    };
    let idx_cid = col_idx("candidate_id")?;
    let idx_rt_win = if has_rt_window {
        Some((
            col_idx("rt_pred_cal")?,
            col_idx("rt_lo")?,
            col_idx("rt_hi")?,
        ))
    } else {
        None
    };
    let idx_apex_rt = if !stats_ok {
        Some(col_idx("apex_rt")?)
    } else {
        None
    };
    let idx_ext = if extended {
        Some((
            col_idx("peptidoform")?,
            col_idx("charge")?,
            col_idx("apex_intensity")?,
        ))
    } else {
        None
    };

    let mut psm_cid = Vec::with_capacity(ps.nrows);
    let mut grad_acc = 0.0f64;
    let mut w_min = f64::INFINITY;
    let mut pform_id = if extended {
        Vec::with_capacity(ps.nrows)
    } else {
        Vec::new()
    };
    let mut interner = StrInterner::new();
    let mut pf_int: Vec<f64> = Vec::new();
    let mut pf_mask: Vec<u32> = Vec::new();
    let mut pf_sets: Option<Vec<std::collections::HashSet<i32>>> = None;

    let mut row_base = 0usize;
    for b in reader {
        let b = b?;
        let nrows = b.num_rows();
        push_u32_col(
            &mut psm_cid,
            b.column(idx_cid),
            "candidate_id",
            psms_path,
            row_base,
        )?;
        if let Some((i_cal, i_lo, i_hi)) = idx_rt_win {
            let a_cal = b
                .column(i_cal)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'rt_pred_cal' is not f64"))?;
            let a_lo = b
                .column(i_lo)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'rt_lo' is not f64"))?;
            let a_hi = b
                .column(i_hi)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'rt_hi' is not f64"))?;
            for k in 0..nrows {
                let rc = f64_at(a_cal, k);
                let rl = f64_at(a_lo, k);
                let rh = f64_at(a_hi, k);
                let w = (rc - rl).min(rh - rc);
                if w.is_finite() && w > 0.0 {
                    w_min = w_min.min(w);
                }
            }
        }
        if let Some(i_art) = idx_apex_rt {
            let a = b
                .column(i_art)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("column 'apex_rt' is not f64"))?;
            if a.null_count() == 0 {
                for &v in a.values() {
                    grad_acc = grad_acc.max(v);
                }
            } else {
                for k in 0..nrows {
                    if !a.is_null(k) {
                        grad_acc = grad_acc.max(a.value(k));
                    }
                }
            }
        }
        if let Some((i_pf, i_chg, i_aint)) = idx_ext {
            let pf_col = b.column(i_pf);
            let pf_view =
                StrBatch::of(pf_col).ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
            if pf_col.null_count() > 0 {
                let row = (0..pf_col.len()).find(|&i| pf_col.is_null(i)).unwrap_or(0);
                return Err(reject_str_null("peptidoform", row_base + row));
            }
            let chg_col = b.column(i_chg);
            require_no_nulls(chg_col.as_ref(), "charge", psms_path, row_base)?;
            let chg_arr = chg_col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow!("column 'charge' is not i32"))?;
            let aint_arr = b
                .column(i_aint)
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow!("column 'apex_intensity' is not f32"))?;
            interner.begin(&pf_view);
            for k in 0..nrows {
                let pf = interner
                    .row(&pf_view, k)
                    .ok_or_else(|| reject_str_null("peptidoform", row_base + k))?;
                pform_id.push(pf);
                let pfu = pf as usize;
                if pfu == pf_int.len() {
                    pf_int.push(0.0);
                    if let Some(sets) = pf_sets.as_mut() {
                        sets.push(std::collections::HashSet::new());
                    } else {
                        pf_mask.push(0);
                    }
                }
                let ai = if aint_arr.is_null(k) {
                    f32::NAN
                } else {
                    aint_arr.value(k)
                };
                pf_int[pfu] += ai as f64;
                let z = chg_arr.value(k);
                if let Some(sets) = pf_sets.as_mut() {
                    sets[pfu].insert(z);
                } else if (0..32).contains(&z) {
                    pf_mask[pfu] |= 1u32 << z;
                } else {
                    let mut sets: Vec<std::collections::HashSet<i32>> = pf_mask
                        .iter()
                        .map(|&m| {
                            let mut s = std::collections::HashSet::new();
                            let mut bits = m;
                            while bits != 0 {
                                s.insert(bits.trailing_zeros() as i32);
                                bits &= bits - 1;
                            }
                            s
                        })
                        .collect();
                    pf_mask = Vec::new();
                    sets[pfu].insert(z);
                    pf_sets = Some(sets);
                }
            }
        }
        row_base += nrows;
    }
    drop(interner);

    let gradient = if stats_ok {
        rg_stats
            .iter()
            .filter_map(|s| s.max)
            .fold(0.0f64, f64::max)
            .max(1.0)
    } else {
        grad_acc.max(1.0)
    };
    let w_global = if w_min.is_finite() { w_min } else { f64::NAN };
    let pf_charge_count = if !extended {
        PfChargeCount::Empty
    } else if let Some(sets) = pf_sets {
        PfChargeCount::U32(sets.into_iter().map(|s| s.len() as u32).collect())
    } else {
        PfChargeCount::U16(pf_mask.into_iter().map(|m| m.count_ones() as u16).collect())
    };
    Ok(PrepassSummary {
        psm_cid,
        gradient,
        w_global,
        pform_id,
        pf_int,
        pf_charge_count,
    })
}

struct ChunkPsms {
    cid: Vec<u32>,
    peak_rank: Option<Vec<i32>>,
    deconv_expl: Option<Vec<f32>>,
    deconv_act: Option<Vec<f32>>,
    deconv_shr: Option<Vec<f32>>,
    deconv_col: Option<Vec<f32>>,
    deconv_sha: Option<Vec<f32>>,
    apex_rt: Vec<f64>,
    apex_int: Vec<f32>,
    n_matched: Vec<i32>,
    n_pred: Option<Vec<i32>>,
    corun: Vec<i32>,
    rt_cal: Vec<f64>,
    win_lo: Option<Vec<f64>>,
    win_hi: Option<Vec<f64>>,
    charge: Vec<i32>,
    base: Vec<u32>,
    mz: Vec<f64>,
    label: Vec<String>,
    pform: Vec<String>,
    protein: Vec<String>,
    pform_len: Vec<i32>,
    protein_n: Vec<usize>,
    contested: Option<Vec<f64>>,
    contested_count: Option<Vec<f64>>,
    apportioned: Option<Vec<f64>>,
    // Nullable floats encoded with f64::NAN sentinel (None == NaN).
    ms1_m1: Option<Vec<f64>>,
    ms1_mono: Option<Vec<f64>>,
    ms1_i1: Option<Vec<f64>>,
    ms1_i2: Option<Vec<f64>>,
    ms1_mono_ppm: Option<Vec<f64>>,
    apex_im: Option<Vec<f64>>,
    apex_im_mad: Option<Vec<f64>>,
    ms1_apex_im: Option<Vec<f64>>,
    im_cal: Option<Vec<f64>>,
    q1f_cols: Vec<Vec<f64>>,
    q1s_cols: Vec<Vec<f64>>,
    q1c_lists: Vec<FlatList>,
}

fn read_chunk_psms(
    ps: &TableFile,
    psms_path: &str,
    schema: &PsmSchema,
    lo: usize,
    hi: usize,
) -> Result<ChunkPsms> {
    let cap = hi - lo;
    fn opt_vec<T>(present: bool, cap: usize) -> Option<Vec<T>> {
        present.then(|| Vec::with_capacity(cap))
    }
    let mut out = ChunkPsms {
        cid: Vec::with_capacity(cap),
        peak_rank: opt_vec(schema.has_peak_rank, cap),
        deconv_expl: opt_vec(schema.has_deconv_expl, cap),
        deconv_act: opt_vec(schema.has_deconv_act, cap),
        deconv_shr: opt_vec(schema.has_deconv_shr, cap),
        deconv_col: opt_vec(schema.has_deconv_col, cap),
        deconv_sha: opt_vec(schema.has_deconv_sha, cap),
        apex_rt: Vec::with_capacity(cap),
        apex_int: Vec::with_capacity(cap),
        n_matched: Vec::with_capacity(cap),
        n_pred: opt_vec(schema.has_n_pred, cap),
        corun: Vec::with_capacity(cap),
        rt_cal: Vec::with_capacity(cap),
        win_lo: opt_vec(schema.has_rt_window, cap),
        win_hi: opt_vec(schema.has_rt_window, cap),
        charge: Vec::with_capacity(cap),
        base: Vec::with_capacity(cap),
        mz: Vec::with_capacity(cap),
        label: Vec::with_capacity(cap),
        pform: Vec::with_capacity(cap),
        protein: Vec::with_capacity(cap),
        pform_len: Vec::with_capacity(cap),
        protein_n: Vec::with_capacity(cap),
        contested: opt_vec(schema.has_contested, cap),
        contested_count: opt_vec(schema.has_contested_count, cap),
        apportioned: opt_vec(schema.has_apportioned, cap),
        ms1_m1: opt_vec(schema.has_ms1_isom1, cap),
        ms1_mono: opt_vec(schema.has_ms1_mono, cap),
        ms1_i1: opt_vec(schema.has_ms1_iso1, cap),
        ms1_i2: opt_vec(schema.has_ms1_iso2, cap),
        ms1_mono_ppm: opt_vec(schema.has_ms1_mono_ppm, cap),
        apex_im: opt_vec(schema.has_apex_im, cap),
        apex_im_mad: opt_vec(schema.has_apex_im_mad, cap),
        ms1_apex_im: opt_vec(schema.has_ms1_apex_im, cap),
        im_cal: opt_vec(schema.has_im_pred_cal, cap),
        q1f_cols: (0..schema.q1f_names.len())
            .map(|_| Vec::with_capacity(cap))
            .collect(),
        q1s_cols: (0..schema.q1s_names.len())
            .map(|_| Vec::with_capacity(cap))
            .collect(),
        q1c_lists: if schema.q1c_tol.is_some() {
            super::q1consist::LISTS
                .iter()
                .map(|_| (Vec::with_capacity(cap + 1), Vec::new()))
                .collect()
        } else {
            Vec::new()
        },
    };
    if cap == 0 {
        for (offsets, _) in &mut out.q1c_lists {
            offsets.push(0);
        }
        return Ok(out);
    }

    let mut chunk_cols: Vec<&str> = vec![
        "candidate_id",
        "apex_rt",
        "apex_intensity",
        "n_matched_fragments",
        "coelution_run",
        "rt_pred_cal",
        "charge",
        "base_peptide_id",
        "precursor_mz",
        "label",
        "peptidoform",
        "protein",
    ];
    let push_opt = |cols: &mut Vec<&'static str>, present: bool, name: &'static str| {
        if present {
            cols.push(name);
        }
    };
    push_opt(&mut chunk_cols, schema.has_peak_rank, "peak_rank");
    push_opt(
        &mut chunk_cols,
        schema.has_deconv_expl,
        "deconv_explained_frac",
    );
    push_opt(&mut chunk_cols, schema.has_deconv_act, "deconv_active");
    push_opt(&mut chunk_cols, schema.has_deconv_shr, "deconv_share");
    push_opt(
        &mut chunk_cols,
        schema.has_deconv_col,
        "deconv_max_collinearity",
    );
    push_opt(&mut chunk_cols, schema.has_deconv_sha, "shadow_kept_frac");
    push_opt(&mut chunk_cols, schema.has_n_pred, "n_predicted_fragments");
    if schema.has_rt_window {
        chunk_cols.push("rt_lo");
        chunk_cols.push("rt_hi");
    }
    push_opt(&mut chunk_cols, schema.has_contested, "contested_frac");
    push_opt(
        &mut chunk_cols,
        schema.has_contested_count,
        "contested_count_frac",
    );
    push_opt(&mut chunk_cols, schema.has_apportioned, "apportioned_frac");
    push_opt(&mut chunk_cols, schema.has_ms1_isom1, "ms1_isom1");
    push_opt(&mut chunk_cols, schema.has_ms1_mono, "ms1_mono");
    push_opt(&mut chunk_cols, schema.has_ms1_iso1, "ms1_iso1");
    push_opt(&mut chunk_cols, schema.has_ms1_iso2, "ms1_iso2");
    push_opt(&mut chunk_cols, schema.has_ms1_mono_ppm, "ms1_mono_ppm");
    push_opt(&mut chunk_cols, schema.has_apex_im, "apex_im");
    push_opt(&mut chunk_cols, schema.has_apex_im_mad, "apex_im_mad");
    push_opt(&mut chunk_cols, schema.has_ms1_apex_im, "ms1_apex_im");
    push_opt(&mut chunk_cols, schema.has_im_pred_cal, "im_pred_cal");
    chunk_cols.extend_from_slice(schema.q1f_names);
    chunk_cols.extend_from_slice(&schema.q1s_names);
    if schema.q1c_tol.is_some() {
        chunk_cols.extend_from_slice(&super::q1consist::LISTS);
    }

    let batch_size = if schema.q1c_tol.is_some() {
        4096
    } else {
        CHUNK_PSM_ROWS
    };
    let span = ps.span(lo, cap)?;
    let reader = span.scan_dict(
        Some(&chunk_cols),
        batch_size,
        &["label", "peptidoform", "protein"],
        &ScanOptions::default().with_decode_threads(1),
    )?;
    // Batches arrive in file order, not projection order: resolve every column index once.
    let rschema = reader.schema();
    let idx = |name: &str| -> Result<usize> {
        rschema
            .index_of(name)
            .map_err(|_| anyhow!("column '{name}' missing from batch schema of {psms_path}"))
    };
    let opt_idx = |present: bool, name: &str| -> Result<Option<usize>> {
        if present {
            idx(name).map(Some)
        } else {
            Ok(None)
        }
    };
    let i_cid = idx("candidate_id")?;
    let i_apex_rt = idx("apex_rt")?;
    let i_apex_int = idx("apex_intensity")?;
    let i_n_matched = idx("n_matched_fragments")?;
    let i_corun = idx("coelution_run")?;
    let i_rt_cal = idx("rt_pred_cal")?;
    let i_charge = idx("charge")?;
    let i_base = idx("base_peptide_id")?;
    let i_mz = idx("precursor_mz")?;
    let i_label = idx("label")?;
    let i_pform = idx("peptidoform")?;
    let i_protein = idx("protein")?;
    let i_peak_rank = opt_idx(schema.has_peak_rank, "peak_rank")?;
    let i_deconv_expl = opt_idx(schema.has_deconv_expl, "deconv_explained_frac")?;
    let i_deconv_act = opt_idx(schema.has_deconv_act, "deconv_active")?;
    let i_deconv_shr = opt_idx(schema.has_deconv_shr, "deconv_share")?;
    let i_deconv_col = opt_idx(schema.has_deconv_col, "deconv_max_collinearity")?;
    let i_deconv_sha = opt_idx(schema.has_deconv_sha, "shadow_kept_frac")?;
    let i_n_pred = opt_idx(schema.has_n_pred, "n_predicted_fragments")?;
    let i_win_lo = opt_idx(schema.has_rt_window, "rt_lo")?;
    let i_win_hi = opt_idx(schema.has_rt_window, "rt_hi")?;
    let i_contested = opt_idx(schema.has_contested, "contested_frac")?;
    let i_contested_count = opt_idx(schema.has_contested_count, "contested_count_frac")?;
    let i_apportioned = opt_idx(schema.has_apportioned, "apportioned_frac")?;
    let i_ms1_m1 = opt_idx(schema.has_ms1_isom1, "ms1_isom1")?;
    let i_ms1_mono = opt_idx(schema.has_ms1_mono, "ms1_mono")?;
    let i_ms1_i1 = opt_idx(schema.has_ms1_iso1, "ms1_iso1")?;
    let i_ms1_i2 = opt_idx(schema.has_ms1_iso2, "ms1_iso2")?;
    let i_ms1_mono_ppm = opt_idx(schema.has_ms1_mono_ppm, "ms1_mono_ppm")?;
    let i_apex_im = opt_idx(schema.has_apex_im, "apex_im")?;
    let i_apex_im_mad = opt_idx(schema.has_apex_im_mad, "apex_im_mad")?;
    let i_ms1_apex_im = opt_idx(schema.has_ms1_apex_im, "ms1_apex_im")?;
    let i_im_cal = opt_idx(schema.has_im_pred_cal, "im_pred_cal")?;
    let i_q1f: Vec<usize> = schema
        .q1f_names
        .iter()
        .map(|n| idx(n))
        .collect::<Result<_>>()?;
    let i_q1s: Vec<usize> = schema
        .q1s_names
        .iter()
        .map(|n| idx(n))
        .collect::<Result<_>>()?;
    let i_q1c: Vec<usize> = if schema.q1c_tol.is_some() {
        super::q1consist::LISTS
            .iter()
            .map(|n| idx(n))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };

    let mut row_base = lo;
    for b in reader {
        let b = b?;
        let nrows = b.num_rows();
        push_u32_col(
            &mut out.cid,
            b.column(i_cid),
            "candidate_id",
            psms_path,
            row_base,
        )?;
        if let (Some(i), Some(v)) = (i_peak_rank, out.peak_rank.as_mut()) {
            push_i32_col(v, b.column(i), "peak_rank", psms_path, row_base)?;
        }
        if let (Some(i), Some(v)) = (i_deconv_expl, out.deconv_expl.as_mut()) {
            push_f32_col(v, b.column(i), "deconv_explained_frac")?;
        }
        if let (Some(i), Some(v)) = (i_deconv_act, out.deconv_act.as_mut()) {
            push_f32_col(v, b.column(i), "deconv_active")?;
        }
        if let (Some(i), Some(v)) = (i_deconv_shr, out.deconv_shr.as_mut()) {
            push_f32_col(v, b.column(i), "deconv_share")?;
        }
        if let (Some(i), Some(v)) = (i_deconv_col, out.deconv_col.as_mut()) {
            push_f32_col(v, b.column(i), "deconv_max_collinearity")?;
        }
        if let (Some(i), Some(v)) = (i_deconv_sha, out.deconv_sha.as_mut()) {
            push_f32_col(v, b.column(i), "shadow_kept_frac")?;
        }
        push_f64_col(&mut out.apex_rt, b.column(i_apex_rt), "apex_rt")?;
        push_f32_col(&mut out.apex_int, b.column(i_apex_int), "apex_intensity")?;
        push_i32_col(
            &mut out.n_matched,
            b.column(i_n_matched),
            "n_matched_fragments",
            psms_path,
            row_base,
        )?;
        if let (Some(i), Some(v)) = (i_n_pred, out.n_pred.as_mut()) {
            push_i32_col(v, b.column(i), "n_predicted_fragments", psms_path, row_base)?;
        }
        push_i32_col(
            &mut out.corun,
            b.column(i_corun),
            "coelution_run",
            psms_path,
            row_base,
        )?;
        push_f64_col(&mut out.rt_cal, b.column(i_rt_cal), "rt_pred_cal")?;
        if let (Some(i), Some(v)) = (i_win_lo, out.win_lo.as_mut()) {
            push_f64_col(v, b.column(i), "rt_lo")?;
        }
        if let (Some(i), Some(v)) = (i_win_hi, out.win_hi.as_mut()) {
            push_f64_col(v, b.column(i), "rt_hi")?;
        }
        push_i32_col(
            &mut out.charge,
            b.column(i_charge),
            "charge",
            psms_path,
            row_base,
        )?;
        push_u32_col(
            &mut out.base,
            b.column(i_base),
            "base_peptide_id",
            psms_path,
            row_base,
        )?;
        push_f64_col(&mut out.mz, b.column(i_mz), "precursor_mz")?;
        push_str_col(&mut out.label, b.column(i_label), "label", row_base)?;
        push_str_memo_col(
            &mut out.pform,
            &mut out.pform_len,
            b.column(i_pform),
            "peptidoform",
            row_base,
            -1i32,
            peptide_length,
        )?;
        push_str_memo_col(
            &mut out.protein,
            &mut out.protein_n,
            b.column(i_protein),
            "protein",
            row_base,
            0usize,
            protein_count,
        )?;
        if let (Some(i), Some(v)) = (i_contested, out.contested.as_mut()) {
            push_f64_col(v, b.column(i), "contested_frac")?;
        }
        if let (Some(i), Some(v)) = (i_contested_count, out.contested_count.as_mut()) {
            push_f64_col(v, b.column(i), "contested_count_frac")?;
        }
        if let (Some(i), Some(v)) = (i_apportioned, out.apportioned.as_mut()) {
            push_f64_col(v, b.column(i), "apportioned_frac")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_m1, out.ms1_m1.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_isom1")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_mono, out.ms1_mono.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_mono")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_i1, out.ms1_i1.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_iso1")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_i2, out.ms1_i2.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_iso2")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_mono_ppm, out.ms1_mono_ppm.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_mono_ppm")?;
        }
        if let (Some(i), Some(v)) = (i_apex_im, out.apex_im.as_mut()) {
            push_f64_col(v, b.column(i), "apex_im")?;
        }
        if let (Some(i), Some(v)) = (i_apex_im_mad, out.apex_im_mad.as_mut()) {
            push_f64_col(v, b.column(i), "apex_im_mad")?;
        }
        if let (Some(i), Some(v)) = (i_ms1_apex_im, out.ms1_apex_im.as_mut()) {
            push_f64_col(v, b.column(i), "ms1_apex_im")?;
        }
        if let (Some(i), Some(v)) = (i_im_cal, out.im_cal.as_mut()) {
            push_f64_col(v, b.column(i), "im_pred_cal")?;
        }
        for ((&i, &name), dst) in i_q1f.iter().zip(schema.q1f_names).zip(&mut out.q1f_cols) {
            push_f64_col(dst, b.column(i), name)?;
        }
        for ((&i, &name), dst) in i_q1s.iter().zip(&schema.q1s_names).zip(&mut out.q1s_cols) {
            push_f64_col(dst, b.column(i), name)?;
        }
        for ((&i, &name), (offsets, values)) in i_q1c
            .iter()
            .zip(&super::q1consist::LISTS)
            .zip(&mut out.q1c_lists)
        {
            push_list_f32_flat_col(offsets, values, b.column(i), name)?;
        }
        row_base += nrows;
    }
    for (offsets, _) in &mut out.q1c_lists {
        if offsets.is_empty() {
            offsets.push(0);
        }
    }
    Ok(out)
}

enum ColPart<'b> {
    F64(&'b mut [f64]),
    F32(&'b mut [f32]),
}

#[inline]
fn stage_put(stage: &mut [f64], bl: usize, c: Option<usize>, v: f64) {
    if let Some(c) = c {
        stage[c * FUSE_BLOCK_ROWS + bl] = v;
    }
}

struct PsmScratch {
    expand: ExpandScratch,
    stage: Vec<f64>,
    ext_row: Vec<f64>,
    family_out: Vec<f64>,
    family: FamilyScratch,
    al: TraceAlign,
    peak: PeakTraces,
    ev: Evidence,
    pred: Vec<f64>,
    obs: Vec<f64>,
    obs_peak: Vec<f64>,
    ff_traces: Vec<Vec<f64>>,
    vec2d_pool: Vec<Vec<f64>>,
    align_map: HashMap<u32, f32>,
    ms1_map: HashMap<u32, f32>,
    frag: FragScratch,
}

impl PsmScratch {
    fn new(n_cols: usize, n_buf: usize, fam_len: usize) -> PsmScratch {
        PsmScratch {
            expand: ExpandScratch::default(),
            stage: vec![0.0; n_cols * FUSE_BLOCK_ROWS],
            ext_row: vec![0.0; n_buf],
            family_out: vec![0.0; fam_len],
            family: FamilyScratch::default(),
            al: TraceAlign::default(),
            peak: PeakTraces::default(),
            ev: empty_evidence(),
            pred: Vec::new(),
            obs: Vec::new(),
            obs_peak: Vec::new(),
            ff_traces: Vec::new(),
            vec2d_pool: Vec::new(),
            align_map: HashMap::new(),
            ms1_map: HashMap::new(),
            frag: FragScratch::default(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chunked_budgeted(
    p: FeaturesParams,
    chunk_rows: usize,
    max_psm_rows: usize,
    max_chunk_bytes: Option<usize>,
    pin_finish: PinFinish,
    loaders: LoaderSource,
    hash_outputs: bool,
    shared_seed: Option<&SeedCorroboration>,
) -> Result<Written> {
    let t0 = Instant::now();
    let ps = TableFile::open(p.psms)?.with_offset_index()?;
    let padded = check_trace_pad(&ps, p.chromatograms)?;
    let extended = matches!(p.cfg.set, FeatureSet::Extended);
    let im_on = im_family_on(p.cfg, p.chromatograms);
    let im_fam = ImFamily::from(im_on);
    if im_on && !extended {
        warn!(
            set = ?p.cfg.set,
            "features: im_features is on, but the ion-mobility family is part of the \
             extended set only; this set has no family battery and gets none of it"
        );
    }
    let schema = PsmSchema::inspect(&ps, p.psms, p.cfg, im_on, extended, p.q1_tolerances)?;
    let (eff_frag_tol, prec_tol_ppm) = if p.cfg.dynamic_mass_tol || p.cfg.ms1_mass_error {
        read_extract_mass_tols(p.psms, p.cfg.dynamic_mass_tol)
    } else {
        (20.0, mumdia_core::config::PREC_TOL_PPM)
    };
    let PrepassSummary {
        psm_cid,
        gradient,
        w_global,
        pform_id,
        pf_int,
        pf_charge_count,
    } = run_prepass(&ps, p.psms, schema.has_rt_window, extended)?;
    let q1c_mismatch = std::sync::atomic::AtomicUsize::new(0);

    // The chromatogram table is the largest artifact of the run. Plan chunks by streaming
    // `candidate_id` with zero whole-file `Vec` and open with the offset index so chunk
    // seam spans skip non-overlapping pages.
    let ch = TableFile::open(p.chromatograms)?.with_offset_index()?;
    let chains = crate::sched::chains_in_flight();
    let avail = crate::sched::memory_reading().map(|m| m.available);
    let byte_cap = max_chunk_bytes
        .unwrap_or_else(|| chunk_byte_budget_for(chains, p.cfg.chrom_loaders.max(1), avail));
    let rg_bytes = if byte_cap < usize::MAX || matches!(loaders, LoaderSource::Leased) {
        chrom_row_group_bytes(p.chromatograms, Layout::of(&ch)?, im_on)?
    } else {
        Vec::new()
    };
    let (chunks, chrom_rows_total) = plan_chunks_streaming(
        &psm_cid,
        &ch,
        p.chromatograms,
        chunk_rows.max(1),
        max_psm_rows.max(1),
        byte_cap,
        &rg_bytes,
    )?;
    drop(psm_cid);

    // Seed corroboration table (candidate_id -> seed score / identified flag).
    let owned_seed: Option<SeedCorroboration> = match shared_seed {
        Some(_) => None,
        None => match p.seed {
            Some(path) => Some(SeedCorroboration::load(path)?),
            None => Some(SeedCorroboration::empty()),
        },
    };
    let seed_corr: &SeedCorroboration = shared_seed
        .or(owned_seed.as_ref())
        .expect("seed_corr initialized");

    let mut cols_active = active_features_fam(p.cfg.set, im_fam, Q1Families::of(p.cfg));
    append_ms1_mass_err_features(&mut cols_active, p.cfg);
    // Compute column storage widths on the calling thread so test-only thread-local
    // `V1_LAYOUT` is observed; PIN output requires full f64 columns in memory while
    // `features.parquet` still writes each column in `writes_as_f64(name)` width.
    let store_f64: Vec<bool> = cols_active.iter().map(|name| writes_as_f64(name)).collect();
    let wide: Vec<bool> = store_f64.iter().map(|&w| p.cfg.emit_pin || w).collect();
    let n_cols = cols_active.len();
    let q1s_ix: Vec<Option<usize>> = schema
        .q1s_names
        .iter()
        .map(|n| cols_active.iter().position(|c| c == n))
        .collect();
    let ext_names = extended_name_refs(im_fam);
    let n_ext = if extended { ext_names.len() } else { 0 };
    let n_q1c = if schema.q1c_tol.is_some() {
        Q1C_FEATURES.len()
    } else {
        0
    };
    let n_buf = n_ext + n_q1c;
    let fam_len = if extended { max_family_len(im_fam) } else { 0 };
    let ix = ColIx::new(&cols_active, &ext_names);

    let mut writer = TableWriter::new(p.out).with_row_group_rows(FEATURE_ROW_GROUP_ROWS);
    if hash_outputs {
        writer = writer.with_content_hash();
    }
    let mut pin = if p.cfg.emit_pin {
        Some(PinWriter::create(p.out_pin, &cols_active)?)
    } else {
        tracing::debug!(
            path = %p.out_pin,
            "features: PIN emission disabled (features.emit_pin = false)"
        );
        None
    };

    let (mut max_frag_bytes, mut max_ms1_bytes, mut max_matrix_bytes) = (0usize, 0usize, 0usize);
    let (mut max_inflight_bytes, mut in_writer) = (0usize, 0usize);
    let (mut tot_frag_bytes, mut tot_ms1_bytes) = (0usize, 0usize);
    let (mut n_cand, mut n_frag_rows, mut n_ms1_rows) = (0usize, 0usize, 0usize);
    let mut saw_im_pair = false;

    let chunk_rows_plan: Vec<usize> = chunks.iter().map(|c| c.chrom_rows).collect();
    let chunk_first: Vec<usize> = chunk_rows_plan
        .iter()
        .scan(0usize, |acc, &n| {
            let first = *acc;
            *acc += n;
            Some(first)
        })
        .collect();
    let (extra_lease, n_loaders) = match loaders {
        LoaderSource::Leased => {
            let want = main_loaders_wanted(
                p.cfg.chrom_loaders,
                chunks.len(),
                rayon::current_num_threads(),
            );
            let max_est = chunks.iter().map(|c| c.est_bytes).max().unwrap_or(0);
            let want = loaders_capped_by_memory(want, chains, max_est, avail);
            let want_extra =
                fair_extra_loaders_for_chain(want - 1, MAIN_LOADER_BUDGET.capacity(), chains);
            let lease = DecoderLease::take_from(&MAIN_LOADER_BUDGET, want_extra);
            let n = 1 + lease.granted();
            (Some(lease), n)
        }
        #[cfg(test)]
        LoaderSource::Exact { loaders, .. } => (None, loaders.max(1).min(chunks.len().max(1))),
    };
    let codec_threads = mumdia_io::codec::codec_threads();
    let decode_threads = if n_loaders > 1 || chains > 1 {
        Some((codec_threads / (chains.max(1) * n_loaders.max(1))).max(1))
    } else {
        None
    };
    // Single loader keeps one persistent prefetch thread across the whole pass; multiple
    // loaders decode inline without spawning nested prefetch threads.
    let prefetch = n_loaders == 1 && rayon::current_num_threads() > 1;
    let loader = ChunkLoader::new(&ch, &chunk_first, &chunk_rows_plan, n_loaders, im_on)
        .with_prefetch(prefetch)
        .with_decode_threads(decode_threads);
    #[cfg(test)]
    let loader = loader.with_fault(match loaders {
        LoaderSource::Exact { fault, .. } => fault,
        LoaderSource::Leased => None,
    });
    let timers = PassTimers::default();
    let pass_start = Instant::now();
    let written = std::thread::scope(|sc| -> Result<Written> {
        let _release = loader.release_on_drop();
        let (wtx, wrx) = std::sync::mpsc::sync_channel::<Option<Vec<Col>>>(0);
        let timers_w = &timers;
        let wh = sc.spawn(move || -> Result<Written> {
            let mut writer = writer;
            let mut commit = false;
            loop {
                let idle = Instant::now();
                let Ok(msg) = wrx.recv() else { break };
                timers_w.add(&timers_w.writer_idle_ns, idle);
                match msg {
                    Some(cols) => {
                        let busy = Instant::now();
                        writer.write_cols(cols)?;
                        timers_w.add(&timers_w.writer_busy_ns, busy);
                    }
                    None => {
                        commit = true;
                        break;
                    }
                }
            }
            if !commit {
                drop(writer);
                return Err(anyhow!(
                    "features: the chunk loop stopped before the last chunk; \
                     the features table was not written"
                ));
            }
            let busy = Instant::now();
            let written = if hash_outputs {
                writer.close_hashed()
            } else {
                writer.close().map(|rows| Written {
                    rows,
                    content_hash: String::new(),
                })
            };
            timers_w.add(&timers_w.writer_busy_ns, busy);
            written
        });
        for _ in 0..n_loaders {
            let (loader, timers) = (&loader, &timers);
            sc.spawn(move || loader.run(timers));
        }
        for (j, chunk) in chunks.iter().enumerate() {
            let waited = Instant::now();
            let (store, names) = loader.take(j).ok_or_else(|| {
                anyhow!(
                    "features: the chromatogram loaders stopped before chunk {}..{}",
                    chunk.psm_lo,
                    chunk.psm_hi
                )
            })??;
            timers.add(&timers.wait_loader_ns, waited);
            let (lo, hi) = (chunk.psm_lo, chunk.psm_hi);
            let rows_in_chunk = hi - lo;
            let chunk_psms = read_chunk_psms(&ps, p.psms, &schema, lo, hi)?;
            if im_on && extended && !saw_im_pair {
                if let (Some(aim), Some(ic)) = (&chunk_psms.apex_im, &chunk_psms.im_cal) {
                    if aim
                        .iter()
                        .zip(ic)
                        .any(|(&a, &c)| !a.is_nan() && !c.is_nan())
                    {
                        saw_im_pair = true;
                    }
                }
            }

            let (fb, mb) = store.payload_bytes();
            max_frag_bytes = max_frag_bytes.max(fb);
            max_ms1_bytes = max_ms1_bytes.max(mb);
            tot_frag_bytes += fb;
            tot_ms1_bytes += mb;
            n_cand += store.cids.len();
            n_frag_rows += store.frag.nrows();
            n_ms1_rows += store.ms1.nrows();

            let per_psm = |r: usize, rt_err: f64, scratch: &mut PsmScratch| -> FragFeatures {
                let ci = store.index.get(&chunk_psms.cid[r]).copied();
                let rows = ci
                    .map(|c| store.frag_rows(c, &names, &mut scratch.expand.frag))
                    .unwrap_or_default();
                let rows = if padded {
                    clip_rows(
                        &rows,
                        opt_f64_or(&chunk_psms.win_lo, r, f64::NAN),
                        opt_f64_or(&chunk_psms.win_hi, r, f64::NAN),
                    )
                } else {
                    rows
                };
                if rows.is_empty() {
                    scratch.ext_row.fill(0.0);
                    return FragFeatures::default();
                }
                align_traces_into(
                    &rows,
                    &mut scratch.al,
                    &mut scratch.vec2d_pool,
                    &mut scratch.align_map,
                );
                if scratch.al.axis_full.is_empty() {
                    scratch.ext_row.fill(0.0);
                    return FragFeatures::default();
                }
                let apex_rt_r = chunk_psms.apex_rt[r];
                apex_intensities_into(&rows, apex_rt_r, &mut scratch.obs);
                scratch.pred.clear();
                scratch.pred.reserve(rows.len());
                scratch
                    .pred
                    .extend(rows.iter().map(|row| row.pred_int as f64));
                if n_buf == 0 {
                    return fragment_features_into(
                        &rows,
                        &scratch.al,
                        &scratch.obs,
                        &scratch.pred,
                        None,
                        apex_rt_r,
                        p.cfg.coelution_corr_threshold,
                        p.cfg.bound_features,
                        p.cfg.bound_peak_fraction,
                        p.cfg.bound_peak_grace,
                        &mut scratch.ff_traces,
                        &mut scratch.vec2d_pool,
                        &mut scratch.frag,
                    );
                }
                scratch.ext_row.fill(0.0);
                let win = peak_window_into(
                    &scratch.al.axis_full,
                    &scratch.al.traces_full,
                    &scratch.pred,
                    apex_rt_r,
                    p.cfg.bound_peak_fraction,
                    p.cfg.bound_peak_grace,
                    &mut scratch.frag.ord,
                    &mut scratch.frag.prof_raw,
                    &mut scratch.frag.prof_smooth,
                );
                scratch.peak.fill_from(
                    &scratch.al,
                    &scratch.pred,
                    win,
                    &mut scratch.vec2d_pool,
                    &mut scratch.frag.pairs_buf,
                );
                if let Some(tol) = schema.q1c_tol {
                    scratch.obs_peak.clear();
                    scratch.obs_peak.reserve(scratch.al.traces_full.len());
                    for t in &scratch.al.traces_full {
                        scratch
                            .obs_peak
                            .push(t.get(win.0..=win.1).map_or(0.0, |s| s.iter().sum()));
                    }
                    let row_list = |k: usize| -> &[f32] {
                        let (o, v) = &chunk_psms.q1c_lists[k];
                        &v[o[r]..o[r + 1]]
                    };
                    let input = super::q1consist::Input {
                        class: row_list(0),
                        offset: row_list(1),
                        corr2d: row_list(2),
                        pred: &scratch.pred,
                        obs: &scratch.obs_peak,
                    };
                    if !input.lengths_agree() {
                        q1c_mismatch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    scratch.ext_row[n_ext..]
                        .copy_from_slice(&super::q1consist::compute(&input, &tol));
                }
                let ff = fragment_features_into(
                    &rows,
                    &scratch.al,
                    &scratch.obs,
                    &scratch.pred,
                    p.cfg.bound_features.then_some(&scratch.peak),
                    apex_rt_r,
                    p.cfg.coelution_corr_threshold,
                    p.cfg.bound_features,
                    p.cfg.bound_peak_fraction,
                    p.cfg.bound_peak_grace,
                    &mut scratch.ff_traces,
                    &mut scratch.vec2d_pool,
                    &mut scratch.frag,
                );
                let ms1_rows = ci
                    .map(|c| store.ms1_rows(c, &names, &mut scratch.expand.ms1))
                    .unwrap_or_default();
                let ms1_rows = if padded {
                    clip_rows(
                        &ms1_rows,
                        opt_f64_or(&chunk_psms.win_lo, r, f64::NAN),
                        opt_f64_or(&chunk_psms.win_hi, r, f64::NAN),
                    )
                } else {
                    ms1_rows
                };
                std::mem::swap(&mut scratch.ev.traces_full, &mut scratch.al.traces_full);
                std::mem::swap(&mut scratch.ev.traces, &mut scratch.peak.traces);
                std::mem::swap(&mut scratch.ev.ref_profile, &mut scratch.peak.ref_profile);
                std::mem::swap(
                    &mut scratch.ev.ref_profile_full,
                    &mut scratch.peak.ref_profile_full,
                );
                std::mem::swap(&mut scratch.ev.pred, &mut scratch.pred);
                std::mem::swap(&mut scratch.ev.obs_apex, &mut scratch.obs);
                scratch.ev.pair_stats = Some(std::mem::take(&mut scratch.peak.stats));

                fill_evidence_derived(
                    &mut scratch.ev,
                    &rows,
                    &scratch.al.axis_full,
                    scratch.al.shared_axis,
                    scratch.peak.lo,
                    scratch.peak.hi,
                    &ms1_rows,
                    apex_rt_r,
                    &mut scratch.vec2d_pool,
                    &mut scratch.align_map,
                    &mut scratch.ms1_map,
                );
                scratch.ev.rt_pred_cal = chunk_psms.rt_cal[r];
                scratch.ev.rt_lo = opt_f64_or(&chunk_psms.win_lo, r, f64::NAN);
                scratch.ev.rt_hi = opt_f64_or(&chunk_psms.win_hi, r, f64::NAN);
                scratch.ev.rt_w_global = w_global;
                scratch.ev.rt_err = rt_err;
                scratch.ev.gradient = gradient;
                scratch.ev.precursor_mz = chunk_psms.mz[r];
                scratch.ev.charge = chunk_psms.charge[r];
                scratch.ev.seq_len = chunk_psms.pform_len[r];
                scratch.ev.n_matched = chunk_psms.n_matched[r];
                scratch.ev.n_predicted = opt_i32_or(&chunk_psms.n_pred, r, 6);
                let (seed_score, seed_identified) = seed_corr.get(chunk_psms.cid[r]);
                scratch.ev.seed_score = seed_score;
                scratch.ev.seed_identified = seed_identified;
                scratch.ev.apex_intensity = chunk_psms.apex_int[r] as f64;
                scratch.ev.ms1_mono = opt_nan_at(&chunk_psms.ms1_mono, r);
                scratch.ev.ms1_iso1 = opt_nan_at(&chunk_psms.ms1_i1, r);
                scratch.ev.ms1_iso2 = opt_nan_at(&chunk_psms.ms1_i2, r);
                scratch.ev.ms1_isom1 = opt_nan_at(&chunk_psms.ms1_m1, r);
                scratch.ev.ms1_precursor_features = p.cfg.ms1_precursor_features;
                scratch.ev.frag_tol_ppm = eff_frag_tol;
                scratch.ev.deconv_explained = opt_f32_or(&chunk_psms.deconv_expl, r, 0.0) as f64;
                scratch.ev.deconv_active = opt_f32_or(&chunk_psms.deconv_act, r, 0.0) as f64;
                scratch.ev.deconv_share = opt_f32_or(&chunk_psms.deconv_shr, r, 0.0) as f64;
                scratch.ev.deconv_max_collin = opt_f32_or(&chunk_psms.deconv_col, r, 0.0) as f64;
                scratch.ev.deconv_shadow = opt_f32_or(&chunk_psms.deconv_sha, r, 0.0) as f64;
                if im_on {
                    scratch.ev.apex_im = opt_nan_at(&chunk_psms.apex_im, r);
                    scratch.ev.apex_im_mad = opt_nan_at(&chunk_psms.apex_im_mad, r);
                    scratch.ev.ms1_apex_im = opt_nan_at(&chunk_psms.ms1_apex_im, r);
                    scratch.ev.im_pred_cal = opt_nan_at(&chunk_psms.im_cal, r);
                }
                extended_values_into(
                    &scratch.ev,
                    im_fam,
                    &mut scratch.family,
                    &mut scratch.family_out,
                    &mut scratch.ext_row[..n_ext],
                );
                if let Some(st) = scratch.ev.pair_stats.take() {
                    scratch.peak.stats = st;
                }
                std::mem::swap(&mut scratch.ev.traces_full, &mut scratch.al.traces_full);
                std::mem::swap(&mut scratch.ev.traces, &mut scratch.peak.traces);
                std::mem::swap(&mut scratch.ev.ref_profile, &mut scratch.peak.ref_profile);
                std::mem::swap(
                    &mut scratch.ev.ref_profile_full,
                    &mut scratch.peak.ref_profile_full,
                );
                std::mem::swap(&mut scratch.ev.pred, &mut scratch.pred);
                std::mem::swap(&mut scratch.ev.obs_apex, &mut scratch.obs);
                ff
            };

            let assembling_alloc = Instant::now();
            let mut m = ValueMatrix::new_typed(&wide, rows_in_chunk);
            let mut prelim = vec![0.0f64; rows_in_chunk];
            let mut elu_lo = vec![0.0f64; rows_in_chunk];
            let mut elu_hi = vec![0.0f64; rows_in_chunk];
            timers.add(&timers.assemble_ns, assembling_alloc);

            let computing = Instant::now();
            let n_threads = rayon::current_num_threads().max(1);
            let stripe = (rows_in_chunk / (n_threads * 4))
                .clamp(FUSE_BLOCK_ROWS, FUSE_STRIPE_MAX)
                .div_ceil(FUSE_BLOCK_ROWS)
                * FUSE_BLOCK_ROWS;
            {
                type Stripe<'b> = (
                    usize,
                    Vec<ColPart<'b>>,
                    &'b mut [f64],
                    &'b mut [f64],
                    &'b mut [f64],
                );
                let mut blocks: Vec<Stripe<'_>> = prelim
                    .chunks_mut(stripe)
                    .zip(elu_lo.chunks_mut(stripe))
                    .zip(elu_hi.chunks_mut(stripe))
                    .enumerate()
                    .map(|(k, ((pr, l), h))| (k * stripe, Vec::with_capacity(n_cols), pr, l, h))
                    .collect();
                for col in m.cols.iter_mut() {
                    match col {
                        ValueCol::F64(v) => {
                            for (blk, part) in blocks.iter_mut().zip(v.chunks_mut(stripe)) {
                                blk.1.push(ColPart::F64(part));
                            }
                        }
                        ValueCol::F32(v) => {
                            for (blk, part) in blocks.iter_mut().zip(v.chunks_mut(stripe)) {
                                blk.1.push(ColPart::F32(part));
                            }
                        }
                    }
                }
                let stage_len = n_cols * FUSE_BLOCK_ROWS;
                blocks.into_par_iter().for_each_init(
                    || PsmScratch::new(n_cols, n_buf, fam_len),
                    |scratch, (r0, mut cs, pr, el, eh)| {
                        for b0 in (0..pr.len()).step_by(FUSE_BLOCK_ROWS) {
                            let len = (pr.len() - b0).min(FUSE_BLOCK_ROWS);
                            scratch.stage[..stage_len].fill(0.0);
                            for bl in 0..len {
                                let r = r0 + b0 + bl;
                                let i = lo + r;
                                let rt_err = calibrated_rt_error(
                                    chunk_psms.apex_rt[r],
                                    chunk_psms.rt_cal[r],
                                );
                                let ff = per_psm(r, rt_err, scratch);
                                el[b0 + bl] = ff.elution_lo;
                                eh[b0 + bl] = ff.elution_hi;
                                let rt_err_rel = rt_err / gradient;
                                let log_apex_int = (1.0 + chunk_psms.apex_int[r] as f64).ln();
                                let neutral = chunk_psms.mz[r] * chunk_psms.charge[r] as f64
                                    - chunk_psms.charge[r] as f64 * PROTON;
                                let (iso_corr, isom1_ratio, log_mono, has_ms1) = isotope_features(
                                    opt_nan_at(&chunk_psms.ms1_m1, r),
                                    opt_nan_at(&chunk_psms.ms1_mono, r),
                                    opt_nan_at(&chunk_psms.ms1_i1, r),
                                    opt_nan_at(&chunk_psms.ms1_i2, r),
                                    neutral,
                                );
                                let stage = &mut scratch.stage;
                                stage_put(stage, bl, ix.rt_error_abs, rt_err);
                                stage_put(stage, bl, ix.rt_error_rel, rt_err_rel);
                                stage_put(
                                    stage,
                                    bl,
                                    ix.n_matched_fragments,
                                    chunk_psms.n_matched[r] as f64,
                                );
                                stage_put(stage, bl, ix.coelution_run, chunk_psms.corun[r] as f64);
                                stage_put(stage, bl, ix.log_apex_intensity, log_apex_int);
                                stage_put(stage, bl, ix.frag_corr, ff.frag_corr);
                                stage_put(stage, bl, ix.frag_cosine, ff.frag_cosine);
                                stage_put(stage, bl, ix.spectral_angle, ff.spectral_angle);
                                stage_put(stage, bl, ix.coelution_mean, ff.coelution_mean);
                                stage_put(stage, bl, ix.coelution_best, ff.coelution_best);
                                stage_put(stage, bl, ix.n_coelution_above, ff.n_coelution_above);
                                stage_put(stage, bl, ix.charge, chunk_psms.charge[r] as f64);
                                stage_put(
                                    stage,
                                    bl,
                                    ix.peptide_length,
                                    chunk_psms.pform_len[r] as f64,
                                );
                                stage_put(stage, bl, ix.n_proteins, chunk_psms.protein_n[r] as f64);
                                stage_put(stage, bl, ix.library_norm_manhattan, ff.norm_manhattan);
                                stage_put(stage, bl, ix.library_rmsd, ff.rmsd);
                                stage_put(stage, bl, ix.xcorr_coelution, ff.xcorr_coelution);
                                stage_put(stage, bl, ix.xcorr_shape, ff.xcorr_shape);
                                stage_put(stage, bl, ix.sum_b_intensity, ff.sum_b);
                                stage_put(stage, bl, ix.sum_y_intensity, ff.sum_y);
                                stage_put(stage, bl, ix.diff_by_intensity, ff.sum_b - ff.sum_y);
                                stage_put(stage, bl, ix.n_b_ions, ff.n_b);
                                stage_put(stage, bl, ix.n_y_ions, ff.n_y);
                                stage_put(
                                    stage,
                                    bl,
                                    ix.weighted_mass_error,
                                    ff.weighted_mass_error,
                                );
                                stage_put(stage, bl, ix.mean_mass_error, ff.mean_mass_error);
                                stage_put(stage, bl, ix.isotope_corr, iso_corr);
                                stage_put(stage, bl, ix.ms1_isom1_ratio, isom1_ratio);
                                stage_put(stage, bl, ix.log_mono_ms1, log_mono);
                                stage_put(stage, bl, ix.has_ms1, has_ms1);
                                stage_put(stage, bl, ix.log_sn, ff.log_sn);
                                stage_put(stage, bl, ix.n_observations, ff.n_observations);
                                stage_put(stage, bl, ix.base_width_rt, ff.base_width_rt);
                                let cid_r = chunk_psms.cid[r];
                                let (seed_score, seed_identified) = seed_corr.get(cid_r);
                                stage_put(stage, bl, ix.seed_score, seed_score);
                                stage_put(stage, bl, ix.seed_identified, seed_identified);
                                stage_put(
                                    stage,
                                    bl,
                                    ix.matched_fraction,
                                    chunk_psms.n_matched[r] as f64
                                        / (opt_i32_or(&chunk_psms.n_pred, r, 6).max(1) as f64),
                                );
                                stage_put(stage, bl, ix.profile_cos, ff.profile_cos);
                                stage_put(stage, bl, ix.ref_corr, ff.ref_corr);
                                stage_put(stage, bl, ix.best_ref_corr, ff.best_ref_corr);
                                stage_put(stage, bl, ix.low_frag_coel, ff.low_frag_coel);
                                stage_put(stage, bl, ix.evidence, ff.evidence);
                                stage_put(stage, bl, ix.contrast_min, ff.contrast_min);
                                stage_put(stage, bl, ix.resid_corr, ff.resid_corr);
                                stage_put(stage, bl, ix.coel_clean, ff.coel_clean);
                                stage_put(stage, bl, ix.shadow_frac, ff.shadow_frac);
                                stage_put(
                                    stage,
                                    bl,
                                    ix.peak_contested_frac,
                                    opt_f64_or(&chunk_psms.contested, r, 0.0),
                                );
                                stage_put(
                                    stage,
                                    bl,
                                    ix.peak_contested_count_frac,
                                    opt_f64_or(&chunk_psms.contested_count, r, 0.0),
                                );
                                stage_put(
                                    stage,
                                    bl,
                                    ix.peak_apportioned_frac,
                                    opt_f64_or(&chunk_psms.apportioned, r, 0.0),
                                );
                                if n_ext > 0 {
                                    for (c, &v) in ix.ext.iter().zip(&scratch.ext_row[..n_ext]) {
                                        stage_put(stage, bl, *c, v);
                                    }
                                }
                                if extended {
                                    let pf = pform_id[i] as usize;
                                    let n_chg = pf_charge_count.get(pf) as f64;
                                    let chg_multi = if n_chg >= 2.0 { 1.0 } else { 0.0 };
                                    let cross_log = (1.0
                                        + (pf_int[pf] - chunk_psms.apex_int[r] as f64).max(0.0))
                                    .ln();
                                    stage_put(stage, bl, ix.n_charge_states, n_chg);
                                    stage_put(stage, bl, ix.charge_multi_flag, chg_multi);
                                    stage_put(stage, bl, ix.cross_charge_intensity_log, cross_log);
                                }
                                if p.cfg.ms1_mass_error {
                                    let ppm = opt_nan_at(&chunk_psms.ms1_mono_ppm, r);
                                    let [abs_ppm, signed_ppm, ms1_gauss] =
                                        mass_accuracy::ms1_mass_err_values(ppm, prec_tol_ppm);
                                    stage_put(stage, bl, ix.precursor_mass_error_ppm_abs, abs_ppm);
                                    stage_put(
                                        stage,
                                        bl,
                                        ix.precursor_mass_error_ppm_signed,
                                        signed_ppm,
                                    );
                                    stage_put(stage, bl, ix.ms1_mass_evidence_gauss, ms1_gauss);
                                }
                                for (cs_ix, vals) in [
                                    (&ix.q1f, &chunk_psms.q1f_cols),
                                    (&q1s_ix, &chunk_psms.q1s_cols),
                                ] {
                                    for (c, col) in cs_ix.iter().zip(vals) {
                                        stage_put(stage, bl, *c, col[r]);
                                    }
                                }
                                if n_q1c > 0 {
                                    for (c, &v) in ix.q1c.iter().zip(&scratch.ext_row[n_ext..n_buf])
                                    {
                                        stage_put(stage, bl, *c, v);
                                    }
                                }
                                pr[b0 + bl] = chunk_psms.n_matched[r] as f64
                                    * (0.5 + ff.frag_corr.max(0.0))
                                    + ff.coelution_mean.max(0.0)
                                    + log_apex_int * 0.1
                                    - rt_err_rel;
                            }
                            for (c, dst) in cs.iter_mut().enumerate() {
                                let src =
                                    &scratch.stage[c * FUSE_BLOCK_ROWS..c * FUSE_BLOCK_ROWS + len];
                                match dst {
                                    ColPart::F64(slice) => {
                                        slice[b0..b0 + len].copy_from_slice(src);
                                    }
                                    ColPart::F32(slice) => {
                                        for (d, &s) in slice[b0..b0 + len].iter_mut().zip(src) {
                                            *d = s as f32;
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            }
            timers.add(&timers.compute_ns, computing);
            drop(store);
            drop(names);

            let assembling = Instant::now();
            let matrix_bytes = m.payload_bytes();
            max_matrix_bytes = max_matrix_bytes.max(matrix_bytes);
            max_inflight_bytes = max_inflight_bytes.max(matrix_bytes + in_writer);

            // PIN first: reads `m` (all f64 when `emit_pin`) and chunk strings before move.
            if let Some(w) = pin.as_mut() {
                w.write_chunk(
                    n_cols,
                    &m,
                    &chunk_psms.cid,
                    &chunk_psms.label,
                    &chunk_psms.pform,
                    &chunk_psms.protein,
                    &chunk_psms.mz,
                )?;
            }

            let ChunkPsms {
                cid,
                peak_rank,
                label,
                base,
                pform,
                protein,
                apex_rt,
                mz,
                ..
            } = chunk_psms;
            let mut cols: Vec<Col> = Vec::with_capacity(11 + n_cols);
            cols.push(Col::U32("candidate_id".into(), cid));
            cols.push(Col::I32(
                "peak_rank".into(),
                peak_rank.unwrap_or_else(|| vec![0; rows_in_chunk]),
            ));
            cols.push(Col::Str("label".into(), label));
            cols.push(Col::U32("base_peptide_id".into(), base));
            cols.push(Col::Str("peptidoform".into(), pform));
            cols.push(Col::Str("protein".into(), protein));
            cols.push(Col::F64("apex_rt".into(), apex_rt));
            cols.push(Col::F64("elution_lo".into(), elu_lo));
            cols.push(Col::F64("elution_hi".into(), elu_hi));
            cols.push(Col::F64("precursor_mz".into(), mz));
            cols.push(Col::F64("prelim_score".into(), prelim));

            let mut sent_bytes = 0usize;
            for (c, name) in cols_active.iter().enumerate() {
                let col = m.take_col(c, name.clone(), store_f64[c]);
                sent_bytes += match &col {
                    Col::F64(_, v) => crate::memlog::bytes_of(v),
                    Col::F32(_, v) => crate::memlog::bytes_of(v),
                    _ => 0,
                };
                cols.push(col);
            }
            drop(m);
            timers.add(&timers.assemble_ns, assembling);

            let handing = Instant::now();
            let sent = wtx.send(Some(cols)).is_ok();
            timers.add(&timers.wait_writer_ns, handing);
            if !sent {
                break;
            }
            in_writer = sent_bytes;
        }
        if let Some(w) = pin.take() {
            pin_finish.apply(w)?;
        }
        let _ = wtx.send(None);
        drop(wtx);
        wh.join()
            .map_err(|_| anyhow!("features: the parquet writer thread panicked"))?
    })?;
    let rows = written.rows;
    drop(extra_lease);
    drop(ch);
    drop(ps);
    if im_on && extended && !saw_im_pair {
        warn!(
            psms = p.psms,
            "features: im_features is on, but no row has both apex_im and im_pred_cal (3D \
             data, no ion-mobility calibration, or psms_extracted older than v4); the \
             ion-mobility features are zero"
        );
    }
    timers.log(pass_start.elapsed(), n_loaders, chunks.len());
    let q1c_mismatched = q1c_mismatch.into_inner();
    if q1c_mismatched > 0 {
        tracing::warn!(
            rows = q1c_mismatched,
            "features: features.q1_consistency: rows whose Q1 decision lists do not have one \
             entry per chromatogram fragment row read as having no decision"
        );
    }

    crate::memlog::report(
        "features chromatogram store",
        &[
            ("largest_chunk_fragment_traces", max_frag_bytes),
            ("largest_chunk_ms1_xic_traces", max_ms1_bytes),
            ("run_total_streamed", tot_frag_bytes + tot_ms1_bytes),
        ],
    );
    info!(
        chunks = chunks.len(),
        candidates = n_cand,
        fragment_rows = n_frag_rows,
        ms1_rows = n_ms1_rows,
        chrom_rows = chrom_rows_total,
        "mem: features chromatogram store shape"
    );
    // `in_flight_peak` tracks this chunk's typed value matrix overlapping with the
    // previous chunk's moved columns held by the writer thread (fused assembly eliminates
    // the separate `ext_vals` and `frag_feats` buffers).
    crate::memlog::report(
        "features value matrix",
        &[
            ("largest_chunk", max_matrix_bytes),
            ("in_flight_peak", max_inflight_bytes),
        ],
    );

    // Feature schema companion.
    let schema_id = feature_schema_id(&cols_active);
    mumdia_io::json::write_json(
        &format!("{}.schema.json", p.out),
        &FeatureSchema {
            feature_columns: cols_active.clone(),
            schema_id: schema_id.clone(),
        },
    )?;

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("feature_schema_id".to_string(), json!(schema_id));
    stats.insert("n_features".to_string(), json!(cols_active.len()));
    stats.insert("set".to_string(), json!(format!("{:?}", p.cfg.set)));
    let report = ArtifactReport {
        logical_name: artifact::FEATURES.0.to_string(),
        schema_name: artifact::FEATURES.0.to_string(),
        schema_version: artifact::FEATURES.1,
        stage: "features".to_string(),
        rows,
        // Computed while the table was written.
        content_hash: written.content_hash,
        params: json!({"set": format!("{:?}", p.cfg.set), "coelution_corr_threshold": p.cfg.coelution_corr_threshold}),
        stats,
        model_identity: None,
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    info!(rows, features = cols_active.len(), set = ?p.cfg.set, elapsed_ms = elapsed, "features: done");
    Ok(report.written())
}

#[derive(Clone, Default)]
struct FragFeatures {
    frag_corr: f64,
    frag_cosine: f64,
    spectral_angle: f64,
    coelution_mean: f64,
    coelution_best: f64,
    n_coelution_above: f64,
    norm_manhattan: f64,
    rmsd: f64,
    xcorr_coelution: f64,
    xcorr_shape: f64,
    sum_b: f64,
    sum_y: f64,
    n_b: f64,
    n_y: f64,
    weighted_mass_error: f64,
    mean_mass_error: f64,
    log_sn: f64,
    n_observations: f64,
    base_width_rt: f64,
    // DIA-NN-style profile features (computed over the elution window, not apex).
    profile_cos: f64,   // pCos: elution^2-weighted spectral cosine over the profile
    ref_corr: f64,      // pTimeCorr: mean fragment-vs-reference-profile correlation
    best_ref_corr: f64, // strongest fragment-vs-reference correlation
    low_frag_coel: f64, // pResCorr proxy: co-elution of the low-intensity fragments
    // DIA-NN interference-correction-style features (OpenSWATH/mProphet analogs).
    evidence: f64,     // summed fragment-vs-reference correlations (DIA-NN `Evidence`)
    contrast_min: f64, // min fragment-vs-(sum of others) correlation; low = interfered fragment
    resid_corr: f64, // mean pairwise corr of residuals f_k - proj_k*ref; high = shared interferent
    coel_clean: f64, // pairwise co-elution after interference capping at 1.5*r*ref
    shadow_frac: f64, // fraction of intensity above the 1.5*r*ref cap (interference shadow)
    // Elution-peak boundaries the engine computed and used to bound the features
    // above; emitted so downstream (and plotting) read them rather than re-derive.
    elution_lo: f64,
    elution_hi: f64,
}

/// Fragment-intensity agreement, co-elution, ion-series, and mass-accuracy
/// features for one PSM from its chromatogram rows.
/// 3-point smooth into `out` (matches the extract/DIA-NN kernel) for boundary finding.
fn smooth3_into(v: &[f64], out: &mut Vec<f64>) {
    let n = v.len();
    out.clear();
    out.reserve(n);
    if n < 3 {
        out.extend_from_slice(v);
        return;
    }
    out.push(2.0 / 3.0 * v[0] + 1.0 / 3.0 * v[1]);
    for i in 1..n - 1 {
        out.push(0.5 * v[i] + 0.25 * v[i - 1] + 0.25 * v[i + 1]);
    }
    out.push(2.0 / 3.0 * v[n - 1] + 1.0 / 3.0 * v[n - 2]);
}

/// 3-point smooth (matches the extract/DIA-NN kernel) for boundary finding.
fn smooth3(v: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len());
    smooth3_into(v, &mut out);
    out
}

/// Elution-peak boundary indices: descend from the apex until the profile drops
/// below `frac` * apex height (DIA-NN-style peak/3; benchmarked best vs DIA-NN RT).
///
/// `grace` bridges zig-zag: up to `grace` consecutive sub-threshold scans are
/// stepped over, so the boundary triggers only on the `grace + 1`th consecutive
/// sub-threshold scan. `grace = 0` reproduces the plain descend-to-first-miss
/// walk (the feature-set default); `grace = 1` stops on 2 consecutive misses.
pub(crate) fn peak_bounds(prof: &[f64], ai: usize, frac: f64, grace: usize) -> (usize, usize) {
    let n = prof.len();
    if n < 3 {
        return (0, n.saturating_sub(1));
    }
    // If the supplied apex sits at zero profile height, relocate it to the global
    // maximum. Using the max only for the threshold while walking from the zero
    // `ai` collapses both walks to a zero-width window around the wrong scan.
    let mut ai = ai;
    if prof[ai] <= 0.0 {
        ai = prof
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv {
                    (i, v)
                } else {
                    (bi, bv)
                }
            })
            .0;
    }
    let peak = prof[ai];
    if peak <= 0.0 {
        return (0, n - 1);
    }
    let thr = frac * peak;
    // Walk left: `lo` tracks the furthest above-threshold scan; sub-threshold scans
    // are counted and bridged while the run of consecutive misses stays <= grace.
    let mut lo = ai;
    let mut miss = 0usize;
    let mut i = ai;
    while i > 0 {
        i -= 1;
        if prof[i] >= thr {
            lo = i;
            miss = 0;
        } else {
            miss += 1;
            if miss > grace {
                break;
            }
        }
    }
    let mut hi = ai;
    miss = 0;
    i = ai;
    while i + 1 < n {
        i += 1;
        if prof[i] >= thr {
            hi = i;
            miss = 0;
        } else {
            miss += 1;
            if miss > grace {
                break;
            }
        }
    }
    (lo, hi)
}

#[derive(Default)]
struct FragScratch {
    ord: Vec<usize>,
    prof_raw: Vec<f64>,
    prof_smooth: Vec<f64>,
    on: Vec<f64>,
    pn: Vec<f64>,
    pairs_buf: Vec<f64>,
    norms: Vec<f64>,
    refp_owned: Vec<f64>,
    obs_k: Vec<f64>,
    rc: Vec<f64>,
    order: Vec<usize>,
    total: Vec<f64>,
    others: Vec<f64>,
    cleaned: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
    clean_corrs: Vec<f64>,
    res_corrs: Vec<f64>,
    all_points: Vec<f64>,
}

// The peak-bounding knobs (`bound`, `frac`, `grace`) are passed through
// from the config as they always were; the alignment, the apex intensities, the predicted
// intensities, and the shared peak window are built once per PSM.
#[allow(clippy::too_many_arguments)]
fn fragment_features_into(
    rows: &[ChromRow],
    al: &TraceAlign,
    obs: &[f64],
    pred: &[f64],
    shared: Option<&PeakTraces>,
    apex_rt: f64,
    coel_thresh: f64,
    bound: bool,
    frac: f64,
    grace: usize,
    traces_tmp: &mut Vec<Vec<f64>>,
    vec2d_pool: &mut Vec<Vec<f64>>,
    frag: &mut FragScratch,
) -> FragFeatures {
    debug_assert!(
        bound || shared.is_none(),
        "the whole-window path must not share"
    );
    let mut f = FragFeatures::default();
    if al.axis_full.is_empty() {
        // No point on any trace: the window below would be `0..=0` of an empty axis.
        return f;
    }
    let mut wsum = 0.0f64;
    let mut pe_w_sum = 0.0f64;
    let mut pe_sum = 0.0f64;
    let mut pe_cnt = 0usize;
    for (r, &best) in rows.iter().zip(obs) {
        let pe = ppm_diff(r.frag_obs_mz, r.frag_mz).abs();
        pe_sum += pe;
        pe_w_sum += pe * best;
        wsum += best;
        pe_cnt += 1;
        if r.frag_name.starts_with('b') {
            f.sum_b += best;
            f.n_b += 1.0;
        } else {
            f.sum_y += best;
            f.n_y += 1.0;
        }
    }
    f.frag_corr = pearson(obs, pred);
    f.frag_cosine = cosine(obs, pred);
    f.spectral_angle = angle_from_cos(f.frag_cosine);

    // normalized manhattan + rmsd on sum-normalized vectors
    normalize_sum_into(obs, &mut frag.on);
    normalize_sum_into(pred, &mut frag.pn);
    f.norm_manhattan = frag
        .on
        .iter()
        .zip(&frag.pn)
        .map(|(a, b)| (a - b).abs())
        .sum();
    let m = frag.on.len().max(1) as f64;
    f.rmsd = (frag
        .on
        .iter()
        .zip(&frag.pn)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / m)
        .sqrt();

    // mass accuracy (intensity-weighted and unweighted mean |ppm|)
    f.weighted_mass_error = if wsum > 0.0 { pe_w_sum / wsum } else { 0.0 };
    f.mean_mass_error = if pe_cnt > 0 {
        pe_sum / pe_cnt as f64
    } else {
        0.0
    };

    let axis_full = &al.axis_full;
    let traces_full = &al.traces_full;
    let (lo_i, hi_i) = match shared {
        Some(pk) => (pk.lo, pk.hi),
        None if bound => peak_window_into(
            axis_full,
            traces_full,
            pred,
            apex_rt,
            frac,
            grace,
            &mut frag.ord,
            &mut frag.prof_raw,
            &mut frag.prof_smooth,
        ),
        None => (0, axis_full.len().saturating_sub(1)),
    };
    let axis: &[f32] = &axis_full[lo_i..=hi_i];
    let traces: &[Vec<f64>] = match shared {
        Some(pk) => &pk.traces,
        None => {
            resize_vec2d_pooled(traces_tmp, vec2d_pool, traces_full.len());
            for (dst, src) in traces_tmp.iter_mut().zip(traces_full) {
                dst.clear();
                dst.extend_from_slice(&src[lo_i..=hi_i]);
            }
            &*traces_tmp
        }
    };
    f.n_observations = axis.len() as f64;
    f.elution_lo = axis.first().map(|&x| x as f64).unwrap_or(0.0);
    f.elution_hi = axis.last().map(|&x| x as f64).unwrap_or(0.0);
    f.base_width_rt = if axis.len() >= 2 {
        (axis[axis.len() - 1] - axis[0]) as f64
    } else {
        0.0
    };
    let (mut corr_sum, mut corr_cnt) = (0.0f64, 0usize);
    let mut corr_best = f64::MIN;
    let mut n_above = 0usize;
    let (mut lag_sum, mut shape_sum) = (0.0f64, 0.0f64);
    if axis.len() >= 2 {
        if let Some(pk) = shared {
            let st = &pk.stats;
            for a in 0..traces.len() {
                for b in (a + 1)..traces.len() {
                    let c = st.corr(a, b);
                    corr_sum += c;
                    corr_cnt += 1;
                    corr_best = corr_best.max(c);
                    if c >= coel_thresh {
                        n_above += 1;
                    }
                    let (lag, shape) = st.xcorr(a, b);
                    lag_sum += lag.abs() as f64;
                    shape_sum += shape;
                }
            }
        } else {
            frag.pairs_buf.clear();
            pearson_pairs(traces, &mut frag.pairs_buf);
            frag.norms.clear();
            frag.norms.reserve(traces.len());
            frag.norms.extend(traces.iter().map(|t| xcorr_norm(t)));
            let mut pi = 0usize;
            for a in 0..traces.len() {
                for b in (a + 1)..traces.len() {
                    let c = frag.pairs_buf[pi];
                    pi += 1;
                    corr_sum += c;
                    corr_cnt += 1;
                    corr_best = corr_best.max(c);
                    if c >= coel_thresh {
                        n_above += 1;
                    }
                    let (lag, shape) =
                        best_xcorr_normed(&traces[a], &traces[b], 5, frag.norms[a], frag.norms[b]);
                    lag_sum += lag.abs() as f64;
                    shape_sum += shape;
                }
            }
        }
    }
    if corr_cnt > 0 {
        let denom = corr_cnt as f64;
        f.coelution_mean = corr_sum / denom;
        f.coelution_best = corr_best.max(0.0);
        f.xcorr_coelution = lag_sum / denom;
        f.xcorr_shape = shape_sum / denom;
    }
    f.n_coelution_above = n_above as f64;

    // --- DIA-NN-style profile features (pCos / pTimeCorr / pResCorr analogs) ---
    if !traces.is_empty() && axis.len() >= 2 {
        let np = axis.len();
        let refp: &[f64] = match shared {
            Some(pk) => &pk.ref_profile,
            None => {
                frag.refp_owned.clear();
                frag.refp_owned.resize(np, 0.0f64);
                for (fi, tr) in traces.iter().enumerate() {
                    let w = pred[fi].max(0.0);
                    for (dst, &x) in frag.refp_owned.iter_mut().zip(tr.iter()).take(np) {
                        *dst += w * x;
                    }
                }
                &frag.refp_owned
            }
        };
        let (mut num, mut den) = (0.0, 0.0);
        frag.obs_k.clear();
        frag.obs_k.reserve(traces.len());
        for k in 0..np {
            let w = refp[k] * refp[k];
            if w <= 0.0 {
                continue;
            }
            frag.obs_k.clear();
            frag.obs_k.extend(traces.iter().map(|tr| tr[k]));
            num += cosine(&frag.obs_k, pred) * w;
            den += w;
        }
        f.profile_cos = if den > 0.0 { num / den } else { 0.0 };
        let rc: &[f64] = match shared {
            Some(pk) => pk.stats.ref_corr(),
            None => {
                let refp_c = Centered::new(refp);
                frag.rc.clear();
                frag.rc.reserve(traces.len());
                frag.rc
                    .extend(traces.iter().map(|tr| pearson_vs(tr, refp, &refp_c)));
                &frag.rc
            }
        };
        f.ref_corr = mean(rc);
        f.best_ref_corr = rc.iter().cloned().fold(f64::MIN, f64::max).max(0.0);
        frag.order.clear();
        frag.order.extend(0..pred.len());
        frag.order.sort_by(|&a, &b| pred[a].total_cmp(&pred[b]));
        let take = (frag.order.len() / 2).max(1);
        let mut low_sum = 0.0f64;
        let mut low_cnt = 0usize;
        for &i in frag.order.iter().take(take) {
            low_sum += rc[i];
            low_cnt += 1;
        }
        f.low_frag_coel = if low_cnt > 0 {
            low_sum / low_cnt as f64
        } else {
            0.0
        };

        // --- DIA-NN interference-correction-style features ---
        f.evidence = rc.iter().sum();
        frag.total.clear();
        frag.total.reserve(np);
        for k in 0..np {
            frag.total.push(traces.iter().map(|tr| tr[k]).sum::<f64>());
        }
        frag.others.clear();
        frag.others.reserve(np);
        let mut contrast_min = f64::MAX;
        for tr in traces {
            frag.others.clear();
            frag.others.extend((0..np).map(|k| frag.total[k] - tr[k]));
            contrast_min = contrast_min.min(pearson(tr, &frag.others));
        }
        f.contrast_min = if contrast_min == f64::MAX {
            0.0
        } else {
            contrast_min
        };
        let rr: f64 = refp.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        resize_vec2d_pooled(&mut frag.cleaned, vec2d_pool, traces.len());
        resize_vec2d_pooled(&mut frag.residuals, vec2d_pool, traces.len());
        let mut shadow_num = 0.0;
        let mut total_int = 0.0;
        for (fi, tr) in traces.iter().enumerate() {
            let rk: f64 = tr.iter().zip(refp).map(|(a, b)| a * b).sum::<f64>() / rr;
            let cl = &mut frag.cleaned[fi];
            cl.clear();
            cl.reserve(np);
            let res = &mut frag.residuals[fi];
            res.clear();
            res.reserve(np);
            for k in 0..np {
                let cap = (1.5 * rk * refp[k]).max(0.0);
                cl.push(tr[k].min(cap));
                res.push(tr[k] - rk * refp[k]);
                shadow_num += (tr[k] - (1.5 * rk * refp[k]).max(0.0)).max(0.0);
                total_int += tr[k];
            }
        }
        f.shadow_frac = if total_int > 0.0 {
            shadow_num / total_int
        } else {
            0.0
        };
        frag.clean_corrs.clear();
        frag.res_corrs.clear();
        pearson_pairs(&frag.cleaned, &mut frag.clean_corrs);
        pearson_pairs(&frag.residuals, &mut frag.res_corrs);
        f.coel_clean = mean(&frag.clean_corrs);
        f.resid_corr = mean(&frag.res_corrs);
    }

    // chromatographic log S/N: apex vs median trace point.
    let apex_val = obs.iter().cloned().fold(0.0, f64::max);
    frag.all_points.clear();
    frag.all_points
        .extend(traces.iter().flatten().copied().filter(|v| *v > 0.0));
    let noise = if frag.all_points.is_empty() {
        1.0
    } else {
        let mid = frag.all_points.len() / 2;
        order_stat(&mut frag.all_points, mid).max(1.0)
    };
    f.log_sn = ((apex_val + 1.0) / (noise + 1.0)).ln();
    f
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn fragment_features(
    rows: &[ChromRow],
    al: &TraceAlign,
    obs: &[f64],
    shared: Option<&PeakTraces>,
    apex_rt: f64,
    coel_thresh: f64,
    bound: bool,
    frac: f64,
    grace: usize,
) -> FragFeatures {
    let pred: Vec<f64> = rows.iter().map(|r| r.pred_int as f64).collect();
    let mut traces_tmp = Vec::new();
    let mut vec2d_pool = Vec::new();
    let mut frag = FragScratch::default();
    fragment_features_into(
        rows,
        al,
        obs,
        &pred,
        shared,
        apex_rt,
        coel_thresh,
        bound,
        frac,
        grace,
        &mut traces_tmp,
        &mut vec2d_pool,
        &mut frag,
    )
}

fn normalize_sum_into(v: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.reserve(v.len());
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        out.extend(v.iter().map(|x| x / s));
    } else {
        out.extend_from_slice(v);
    }
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// The `k`-th smallest value of `v` under `f64::total_cmp`, by selection (O(n)) rather than
/// by sorting a copy (O(n log n)). `v` is permuted.
///
/// Bit-identical to `sorted[k]` of the sort it replaces: `total_cmp` is a total order in
/// which two values compare equal only when their bit patterns are equal, so the sorted
/// sequence of a multiset is unique bit for bit, whatever algorithm produced it (stable or
/// not), and every order statistic is determined by the multiset alone.
fn order_stat(v: &mut [f64], k: usize) -> f64 {
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

/// The median of a NON-EMPTY `v` exactly as the families computed it from a sorted copy:
/// the middle value, or for an even length `0.5 * (s[n / 2 - 1] + s[n / 2])`. After
/// selecting position `n / 2`, the lower half holds the `n / 2` smallest values, so its
/// maximum under `total_cmp` is `s[n / 2 - 1]`. `v` is permuted.
fn median_select(v: &mut [f64]) -> f64 {
    let n = v.len();
    let hi = order_stat(v, n / 2);
    if n % 2 == 1 {
        hi
    } else {
        let lo = v[..n / 2]
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("an even-length median has a lower half");
        0.5 * (lo + hi)
    }
}

/// The linearly interpolated `q`-quantile exactly as a sorted copy gave it (position
/// `q * (n - 1)`, `s[lo] * (1 - frac) + s[hi] * frac` between the two neighbouring order
/// statistics; 0 for an empty `v`, the value itself for one). After selecting `lo`, every
/// value to its right is at least `s[lo]`, so their minimum is `s[lo + 1]`. `v` is
/// permuted, and two calls on the same buffer are as good as two sorted copies, because
/// selection depends on the multiset only.
#[cfg(test)]
fn quantile_select(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return v[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let s_lo = order_stat(v, lo);
    if lo == hi {
        s_lo
    } else {
        let s_hi = v[lo + 1..]
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .expect("a value above the lower neighbour");
        let frac = pos - lo as f64;
        s_lo * (1.0 - frac) + s_hi * frac
    }
}

/// Best cross-correlation of two traces over integer lags in [-maxlag, maxlag].
/// Returns (lag_of_max, normalized_max_value).
///
/// The one-call form the tests check against. Every caller correlates every pair of a PSM
/// and passes cached norms to [`best_xcorr_normed`] (through [`PairStats`] or directly).
#[cfg(test)]
fn best_xcorr(a: &[f64], b: &[f64], maxlag: i32) -> (i32, f64) {
    if a.len() < 2 {
        return (0, 0.0);
    }
    best_xcorr_normed(a, b, maxlag, xcorr_norm(a), xcorr_norm(b))
}

/// The Euclidean norm of one trace. A pair matrix correlates each trace K - 1 times, so
/// the norms are computed once per trace with this and handed to [`best_xcorr_normed`].
fn xcorr_norm(a: &[f64]) -> f64 {
    (a.iter().map(|x| x * x).sum::<f64>()).sqrt()
}

/// The lag at which every call site cross-correlates, and the lag-window width.
const XCORR_MAXLAG: usize = 5;
const XCORR_LAGS: usize = 2 * XCORR_MAXLAG + 1;

/// Best cross-correlation of two traces over integer lags in [-maxlag, maxlag], as
/// (lag_of_max, normalized_max_value), with both norms supplied: `na` and `nb` must be
/// [`xcorr_norm`] of `a` and `b`.
///
/// The correlation used to be one serial pass per lag: each lag's dot product a single
/// dependent chain of adds with a bounds branch inside, 11 chains one after another.
/// [`lag_dots`] runs the 11 accumulators side by side instead. Every accumulator still
/// receives exactly its old terms in ascending `i`, starting from `0.0`, each a separate
/// multiply and add (Rust never contracts them into a fused multiply-add), so every dot
/// product, every `dot / (na * nb)` and the strict `>` first-maximum selection are
/// unchanged. Any other lag window, or a `b` shorter than `a` (which indexed out of
/// bounds before and still does), takes the per-lag loop as it was.
fn best_xcorr_normed(a: &[f64], b: &[f64], maxlag: i32, na: f64, nb: f64) -> (i32, f64) {
    let n = a.len();
    if n < 2 {
        return (0, 0.0);
    }
    if na <= 0.0 || nb <= 0.0 {
        return (0, 0.0);
    }
    let (mut best_lag, mut best_val) = (0i32, f64::MIN);
    if maxlag == XCORR_MAXLAG as i32 && b.len() >= n {
        // `b[..n]`: the old loop never read past `n`, whatever `b.len()` was.
        let dots = lag_dots(a, &b[..n]);
        for (li, &dot) in dots.iter().enumerate() {
            let v = dot / (na * nb);
            if v > best_val {
                best_val = v;
                best_lag = li as i32 - maxlag;
            }
        }
        return (best_lag, best_val.max(0.0));
    }
    for lag in -maxlag..=maxlag {
        let mut dot = 0.0;
        #[allow(clippy::needless_range_loop)] // i also drives j = i + lag
        for i in 0..n {
            let j = i as i32 + lag;
            if j >= 0 && (j as usize) < n {
                dot += a[i] * b[j as usize];
            }
        }
        let v = dot / (na * nb);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }
    (best_lag, best_val.max(0.0))
}

/// The dot products `sum_i a[i] * b[i + lag]` for every lag in
/// `-XCORR_MAXLAG..=XCORR_MAXLAG`, in that order, over the `i` where `i + lag` is inside
/// `0..n`. `b` must be exactly as long as `a`.
///
/// `i` is the outer loop, so each accumulator gets its terms in ascending `i` exactly as
/// the one-lag-at-a-time loop gave them. Away from the two ends every lag is valid and
/// the body is branch-free over an 11-wide window of `b`; within `XCORR_MAXLAG` of either
/// end each lag keeps its bounds test.
fn lag_dots(a: &[f64], b: &[f64]) -> [f64; XCORR_LAGS] {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    let l = XCORR_MAXLAG;
    let mut acc = [0.0f64; XCORR_LAGS];
    for (i, &ai) in a.iter().enumerate() {
        if i >= l && i + l < n {
            let w: &[f64; XCORR_LAGS] =
                b[i - l..=i + l].try_into().expect("an 11-wide window of b");
            for (dst, &bj) in acc.iter_mut().zip(w) {
                *dst += ai * bj;
            }
        } else {
            for (li, dst) in acc.iter_mut().enumerate() {
                // lag = li - l, so j = i + li - l.
                if i + li >= l && i + li - l < n {
                    *dst += ai * b[i + li - l];
                }
            }
        }
    }
    acc
}

/// Averagine isotope-envelope agreement from MS1 apex intensities.
/// Returns (isotope_corr, isom1_ratio, log_mono, has_ms1).
fn isotope_features(
    m1: Option<f64>,
    mono: Option<f64>,
    i1: Option<f64>,
    i2: Option<f64>,
    neutral_mass: f64,
) -> (f64, f64, f64, f64) {
    match (mono, i1, i2) {
        (Some(mono), Some(i1), Some(i2)) => {
            // Poisson averagine: lambda ~ 0.00052 * mass (expected extra neutrons).
            let lambda = 0.000_52 * neutral_mass;
            let theo = [1.0, lambda, lambda * lambda / 2.0];
            let obs = [mono, i1, i2];
            let corr = pearson(&obs, &theo);
            let ratio = m1.unwrap_or(0.0) / (mono + 1.0);
            (corr, ratio, (1.0 + mono).ln(), 1.0)
        }
        _ => (0.0, 0.0, 0.0, 0.0),
    }
}

#[cfg(test)]
mod t3d5_tests {
    use super::*;
    use mumdia_io::table::write_table;

    #[test]
    fn fair_extra_loaders_prevents_chain_starvation() {
        assert_eq!(fair_extra_loaders_for_chain(2, 4, 4), 1);
        assert_eq!(fair_extra_loaders_for_chain(2, 4, 6), 0);
        assert_eq!(fair_extra_loaders_for_chain(2, 12, 4), 2);
        assert_eq!(fair_extra_loaders_for_chain(2, 4, 1), 2);
    }

    #[test]
    fn seed_corroboration_preserves_bits_and_last_row_wins() {
        assert_eq!(
            std::mem::size_of::<f64>() + std::mem::size_of::<u32>() + std::mem::size_of::<u8>(),
            13
        );
        let empty = SeedCorroboration::empty();
        assert_eq!(empty.get(0), (0.0, 0.0));
        assert_eq!(empty.get(42), (0.0, 0.0));

        let dir =
            std::env::temp_dir().join(format!("mumdia_seed_corr_bits_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Sorted unique with -0.0, NaN, boundary q values.
        let p_sorted = dir.join("sorted.parquet").to_string_lossy().into_owned();
        write_table(
            &p_sorted,
            vec![
                Col::U32("candidate_id".into(), vec![1, 2, 3, 4]),
                Col::F64("score".into(), vec![-0.0, f64::NAN, 1.5, 2.5]),
                Col::F64("spectrum_q".into(), vec![0.01, 0.010_000_1, f64::NAN, 0.0]),
            ],
        )
        .unwrap();
        let sc = SeedCorroboration::load(&p_sorted).unwrap();
        let (s1, i1) = sc.get(1);
        assert_eq!(s1.to_bits(), (-0.0f64).to_bits());
        assert_eq!(i1, 1.0);
        let (s2, i2) = sc.get(2);
        assert!(s2.is_nan());
        assert_eq!(i2, 0.0);
        assert_eq!(sc.get(3), (1.5, 0.0));
        assert_eq!(sc.get(4), (2.5, 1.0));
        assert_eq!(sc.get(99), (0.0, 0.0));

        // Consecutive duplicates + non-consecutive out-of-order duplicates: last row wins.
        let cids = vec![10u32, 10, 5, 10, 2, 5, 2, 2];
        let scores = vec![1.0, 2.0, 3.0, -0.0, 5.0, 6.0, f64::NAN, 8.0];
        let qs = vec![0.001, 0.5, 0.005, 0.01, 0.5, 0.2, 0.001, 0.02];
        let p_dup = dir.join("dup.parquet").to_string_lossy().into_owned();
        write_table(
            &p_dup,
            vec![
                Col::U32("candidate_id".into(), cids.clone()),
                Col::F64("score".into(), scores.clone()),
                Col::F64("spectrum_q".into(), qs.clone()),
            ],
        )
        .unwrap();
        let mut ref_s = HashMap::new();
        let mut ref_i = HashMap::new();
        for ((&c, &s), &q) in cids.iter().zip(&scores).zip(&qs) {
            ref_s.insert(c, s);
            ref_i.insert(c, if q <= 0.01 { 1.0 } else { 0.0 });
        }
        let sd = SeedCorroboration::load(&p_dup).unwrap();
        for c in [0u32, 2, 5, 10, 11] {
            let (gs, gi) = sd.get(c);
            let rs = *ref_s.get(&c).unwrap_or(&0.0);
            let ri: f64 = *ref_i.get(&c).unwrap_or(&0.0);
            assert_eq!(gs.to_bits(), rs.to_bits(), "score mismatch for cid {c}");
            assert_eq!(gi.to_bits(), ri.to_bits(), "id mismatch for cid {c}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod tests;
