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
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{FeatureSet, FeaturesConfig, ImFeatures, Q1FragTolerances};
use mumdia_core::constants::{ppm_diff, strip_decoy_prefix, PROTON};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{Col, ListF32, StrBatch, TableFile, TableWriter};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{info, warn};

use crate::chromatograms::{Decoder, Layout, TraceCols};
use crate::stats::{cosine, pearson, pearson_pairs, pearson_vs, spectral_angle, Centered};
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

type FamilyFn = fn(&Evidence) -> Vec<f64>;

/// Ordered family registry. Order is part of the frozen feature schema; append
/// only. Each entry is (feature names, value function).
const FAMILIES: &[(&[&str], FamilyFn)] = &[
    (similarity::NAMES, similarity::values),
    (entropy::NAMES, entropy::values),
    (coelution::NAMES, coelution::values),
    (interference::NAMES, interference::values),
    (chromatographic::NAMES, chromatographic::values),
    (mass_accuracy::NAMES, mass_accuracy::values),
    (ion_series::NAMES, ion_series::values),
    (ms1::NAMES, ms1::values),
    (rt::NAMES, rt::values),
    (novel::NAMES, novel::values),
    (nonzero::NAMES, nonzero::values),
    (order_consistency::NAMES, order_consistency::values),
    (peak_scans::NAMES, peak_scans::values),
    (apex_dispersion::NAMES, apex_dispersion::values),
    (mass_uncertainty::NAMES, mass_uncertainty::values),
    (demix::NAMES, demix::values),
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
            v.push((window::NAMES, window::values));
        }
        if std::env::var("MUMDIA_RTW_FEATURES").map_or(true, |x| x != "0") {
            v.push((rt_window::NAMES, rt_window::values));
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
            v.push((im::NAMES, im::values));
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

/// Compute the full extended battery for one PSM, in the same deduplicated order
/// as [`extended_name_refs`]. Each family returns exactly `NAMES.len()` values;
/// the registry applies the identical dedup predicate to values so names and
/// values stay in lockstep.
fn extended_values(e: &Evidence, im: impl Into<ImFamily>) -> Vec<f64> {
    let im = im.into();
    let plan = extended_value_plan(im);
    let mut out = Vec::with_capacity(plan.iter().map(|keep| keep.len()).sum());
    for ((names, f), keep) in families(im).iter().zip(plan) {
        let vals = f(e);
        debug_assert_eq!(
            vals.len(),
            names.len(),
            "extended feature family returned {} values for {} names",
            vals.len(),
            names.len()
        );
        for &i in keep {
            out.push(if vals[i].is_finite() { vals[i] } else { 0.0 });
        }
    }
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

/// One PSM's fragment traces on a single union RT axis: `axis_full` ascending and
/// deduplicated, `traces_full[i]` the intensities of row `i` sampled on it (zero where
/// that row has no point).
///
/// Both feature paths need exactly this, and both used to rebuild it independently, each
/// row through its own `HashMap<u32, f32>` keyed on the RT bit pattern -- two maps per
/// fragment per PSM. It is built once per PSM now and handed to both.
struct TraceAlign {
    axis_full: Vec<f32>,
    traces_full: Vec<Vec<f64>>,
    /// Each row's per-point 1/K0 sampled on `axis_full` (0.0 where it has none), or empty
    /// when no row carries one (a 3D table, or the ion-mobility family off).
    im_full: Vec<Vec<f32>>,
}

/// Build the union alignment of a PSM's rows, by the shared-axis fast path when it
/// applies and by the union-and-map build otherwise.
fn align_traces(rows: &[ChromRow]) -> TraceAlign {
    align_shared_axis(rows).unwrap_or_else(|| align_union(rows))
}

/// Fast path: every row with a trace samples the SAME stored axis, and that axis is
/// strictly ascending. This is the normal case -- [`ChromChunk::axis_for`] stores one
/// axis per candidate because extract samples every fragment of a candidate on the same
/// window grid -- and then the union axis IS that slice and every per-fragment map is
/// the identity, so the sort, the dedup and the maps are all pure overhead.
///
/// Returns `None` unless the precondition holds, and the two builds then agree bit for
/// bit: sorting and deduplicating a strictly ascending axis returns it unchanged, and
/// looking a row's own RT value up in its own map returns that row's intensity at the
/// same position. A row with no trace at all gets zeros either way (its map is empty).
///
/// "Same axis" is decided by VALUE, not by provenance. The pointer check is kept only as
/// the cheap accept for the case the store actually produces; a `ptr::eq` + length test
/// would otherwise make the fast path's correctness depend on an invariant of
/// [`ChromChunk::axis_for`] -- that a shared slice is exactly the row's own trace grid --
/// which nothing here can see, and any future store that handed out a longer shared buffer
/// would move every extended feature of every PSM at once with no test failing. Comparing
/// bit patterns rather than `==` keeps `-0.0` and `+0.0` distinct, so the accepted set is
/// the one the union build reproduces exactly.
fn align_shared_axis(rows: &[ChromRow]) -> Option<TraceAlign> {
    let mut shared: Option<&[f32]> = None;
    for r in rows {
        if r.rt.is_empty() {
            continue;
        }
        // A row whose value count does not match its axis is aligned by the map build,
        // which truncates or zero-fills; that is rare enough not to be worth mirroring.
        if r.rt.len() != r.inten.len() {
            return None;
        }
        match shared {
            None => shared = Some(r.rt),
            Some(a) => {
                if a.len() != r.rt.len() {
                    return None;
                }
                if !std::ptr::eq(a.as_ptr(), r.rt.as_ptr())
                    && !a.iter().zip(r.rt).all(|(x, y)| x.to_bits() == y.to_bits())
                {
                    return None;
                }
            }
        }
    }
    let axis = shared?;
    // Strictly ascending rules out the two cases the sort-and-dedup build would change:
    // an out-of-order axis, and repeated RT values (where the map keeps the last).
    if !axis.windows(2).all(|w| w[0] < w[1]) {
        return None;
    }
    let traces_full = rows
        .iter()
        .map(|r| {
            if r.rt.is_empty() {
                vec![0.0; axis.len()]
            } else {
                r.inten.iter().map(|&v| v as f64).collect()
            }
        })
        .collect();
    // The per-point 1/K0 lies on the row's own axis, which is this one.
    let im_full = if rows.iter().any(|r| !r.im.is_empty()) {
        rows.iter()
            .map(|r| {
                if r.rt.is_empty() || r.im.len() != r.rt.len() {
                    vec![0.0; axis.len()]
                } else {
                    r.im.to_vec()
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    Some(TraceAlign {
        axis_full: axis.to_vec(),
        traces_full,
        im_full,
    })
}

/// General path: the sorted, deduplicated union of every row's RT values, with each row
/// resampled onto it through a bit-pattern-keyed map.
fn align_union(rows: &[ChromRow]) -> TraceAlign {
    let mut axis_full: Vec<f32> = rows.iter().flat_map(|r| r.rt.iter().cloned()).collect();
    axis_full.sort_by(|a, b| a.total_cmp(b));
    // By bit pattern, the key of the maps below (and what `align_shared_axis` compares):
    // `dedup()` uses `==`, under which -0.0 equals +0.0, so it kept -0.0 alone and every
    // row's point at +0.0 then missed its lookup, and under which a NaN equals nothing, so
    // every NaN stayed.
    axis_full.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let traces_full: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let map: HashMap<u32, f32> =
                r.rt.iter()
                    .zip(r.inten.iter())
                    .map(|(&t, &v)| (t.to_bits(), v))
                    .collect();
            axis_full
                .iter()
                .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0) as f64)
                .collect()
        })
        .collect();
    // The per-point 1/K0 through the same map, keyed on the row's own RT values.
    let im_full = if rows.iter().any(|r| !r.im.is_empty()) {
        rows.iter()
            .map(|r| {
                let map: HashMap<u32, f32> = if r.im.len() == r.rt.len() {
                    r.rt.iter()
                        .zip(r.im.iter())
                        .map(|(&t, &v)| (t.to_bits(), v))
                        .collect()
                } else {
                    HashMap::new()
                };
                axis_full
                    .iter()
                    .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0))
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    TraceAlign {
        axis_full,
        traces_full,
        im_full,
    }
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
fn apex_intensities(rows: &[ChromRow], apex_rt: f64) -> Vec<f64> {
    rows.iter()
        .map(|r| {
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
            best as f64
        })
        .collect()
}

/// The elution-peak window `lo..=hi` on the union axis: the walk down the smoothed
/// top-3-predicted profile from the apex-nearest scan; the whole axis below three points.
/// An empty axis has no window: `0..=0` is what comes back, which no slice of it holds, so
/// the callers return the default features before they get here.
/// `fragment_features` (under `bound_features`) and the Evidence build each carried this
/// block, identical term for term, and computed it twice per PSM.
fn peak_window(
    axis_full: &[f32],
    traces_full: &[Vec<f64>],
    pred: &[f64],
    apex_rt: f64,
    frac: f64,
    grace: usize,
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
    let mut ord: Vec<usize> = (0..pred.len()).collect();
    ord.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(pred[a], pred[b]));
    let k3: Vec<usize> = ord.into_iter().take(3).collect();
    let prof_raw: Vec<f64> = (0..axis_full.len())
        .map(|k| k3.iter().map(|&i| traces_full[i][k]).sum::<f64>())
        .collect();
    let prof = smooth3(&prof_raw);
    peak_bounds(&prof, ai, frac, grace)
}

/// The pairwise and fragment-vs-reference statistics of one PSM's peak-window traces,
/// computed once and read by `fragment_features` and the `coelution`, `interference`,
/// `ion_series` and `nonzero` families.
///
/// Each of them computed some of these itself, from the same traces: the pair Pearson
/// matrix and the lag-optimised cross-correlation of every pair (in `fragment_features`
/// and again in `coelution`, which docs/28 section 3.1 found bit-identical as columns),
/// subsets of the same pair matrix (`ion_series` per series and for complementary pairs,
/// `nonzero` when every scan carries signal), every fragment against the reference
/// profile (four times per fragment) and every full-window trace against the full-window
/// reference (twice). Every entry here is produced by the same kernel call the reader made
/// (`pearson_pairs`, `best_xcorr_normed`, `pearson_vs`), on the same arguments in the same
/// order, so a read is bit-identical to the computation it replaces. Pearson is exactly
/// symmetric, so `corr(b, a)` serves a pair asked for the other way round; the
/// cross-correlation is not, and is stored for `a < b` only, the one order every reader uses.
pub struct PairStats {
    k: usize,
    np: usize,
    /// `k x k` row-major, `pearson(traces[a], traces[b])` off the diagonal, 1.0 on it.
    corr: Vec<f64>,
    /// `k x k` row-major, `best_xcorr_normed(traces[a], traces[b], 5, ..)` for `a < b`.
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
    fn new(
        traces: &[Vec<f64>],
        np: usize,
        ref_profile: &[f64],
        traces_full: &[Vec<f64>],
        ref_profile_full: &[f64],
    ) -> PairStats {
        let k = traces.len();
        let mut pairs: Vec<f64> = Vec::with_capacity(k * k.saturating_sub(1) / 2);
        pearson_pairs(traces, &mut pairs);
        let mut pairs = pairs.into_iter();
        let norms: Vec<f64> = traces.iter().map(|t| xcorr_norm(t)).collect();
        let mut corr = vec![0.0f64; k * k];
        let mut xcorr = vec![(0i32, 0.0f64); k * k];
        for a in 0..k {
            corr[a * k + a] = 1.0;
            for b in (a + 1)..k {
                let p = pairs.next().expect("one correlation per pair");
                corr[a * k + b] = p;
                corr[b * k + a] = p;
                xcorr[a * k + b] = best_xcorr_normed(
                    &traces[a],
                    &traces[b],
                    XCORR_MAXLAG as i32,
                    norms[a],
                    norms[b],
                );
            }
        }
        let rc = Centered::new(ref_profile);
        let ref_corr = traces
            .iter()
            .map(|t| pearson_vs(t, ref_profile, &rc))
            .collect();
        let ref_corr_full = if traces_full.len() == k {
            let rfc = Centered::new(ref_profile_full);
            traces_full
                .iter()
                .map(|t| pearson_vs(t, ref_profile_full, &rfc))
                .collect()
        } else {
            Vec::new()
        };
        PairStats {
            k,
            np,
            corr,
            xcorr,
            norms,
            ref_corr,
            ref_corr_full,
        }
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
        self.xcorr[a * self.k + b]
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
/// [`evidence_from`] both need from it: the window, the traces sliced to it, the
/// predicted-intensity-weighted reference profile over it (clamped weights) and over the
/// whole window (raw weights), and the [`PairStats`]. Built once per PSM from the
/// alignment; `fragment_features` borrows it when `bound_features` makes its window the
/// same one, and the Evidence then takes it over.
struct PeakTraces {
    lo: usize,
    hi: usize,
    traces: Vec<Vec<f64>>,
    ref_profile: Vec<f64>,
    ref_profile_full: Vec<f64>,
    stats: PairStats,
}

impl PeakTraces {
    fn new(al: &TraceAlign, pred: &[f64], (lo, hi): (usize, usize)) -> PeakTraces {
        // `get`: the window of an empty axis (`0..=0`) is past its end, and gives no points.
        let traces: Vec<Vec<f64>> = al
            .traces_full
            .iter()
            .map(|t| t.get(lo..=hi).unwrap_or(&[]).to_vec())
            .collect();
        let np = al.axis_full.get(lo..=hi).map_or(0, |a| a.len());
        let mut ref_profile = vec![0.0f64; np];
        for (fi, tr) in traces.iter().enumerate() {
            let w = pred[fi].max(0.0);
            for k in 0..np {
                ref_profile[k] += w * tr[k];
            }
        }
        let ref_profile_full = weighted_reference_full(&al.traces_full, pred, al.axis_full.len());
        let stats = PairStats::new(
            &traces,
            np,
            &ref_profile,
            &al.traces_full,
            &ref_profile_full,
        );
        PeakTraces {
            lo,
            hi,
            traces,
            ref_profile,
            ref_profile_full,
            stats,
        }
    }
}

/// Build the trace-derived fields of [`Evidence`] from a PSM's chromatogram
/// rows (scalar fields default; the caller fills them), in one call. The chunked pass
/// builds the same parts itself ([`apex_intensities`], [`peak_window`], [`PeakTraces`])
/// so that `fragment_features` can share them, then calls [`evidence_from`]; this is the
/// one-call form the tests use.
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

/// The trace-derived fields of [`Evidence`] from parts built once per PSM: the apex
/// intensities, the predicted intensities, the alignment (moved in: the Evidence owns it)
/// and the peak window with its statistics. The families therefore see the same elution
/// peak the legacy features use.
fn evidence_from(
    rows: &[ChromRow],
    al: TraceAlign,
    obs_apex: Vec<f64>,
    pred: Vec<f64>,
    peak: PeakTraces,
    ms1_rows: &[ChromRow],
    apex_rt: f64,
) -> Evidence {
    let m = rows.len();
    let mut is_b = Vec::with_capacity(m);
    let mut ordinal = Vec::with_capacity(m);
    let mut frag_charge = Vec::with_capacity(m);
    let mut frag_mz = Vec::with_capacity(m);
    let mut frag_obs_mz = Vec::with_capacity(m);
    let mut mass_err_ppm = Vec::with_capacity(m);
    for r in rows {
        let (b, o, c) = parse_ion(r.frag_name);
        is_b.push(b);
        ordinal.push(o);
        frag_charge.push(c);
        frag_mz.push(r.frag_mz);
        frag_obs_mz.push(r.frag_obs_mz);
        mass_err_ppm.push(ppm_diff(r.frag_obs_mz, r.frag_mz));
    }

    // The alignment is built once per PSM by the caller and read by `fragment_features`
    // first; [`Evidence`] then owns it, so it is moved in rather than rebuilt here.
    let TraceAlign {
        axis_full,
        traces_full,
        im_full,
    } = al;
    let PeakTraces {
        lo: lo_i,
        hi: hi_i,
        traces,
        ref_profile,
        ref_profile_full,
        stats,
    } = peak;
    let axis: Vec<f64> = axis_full[lo_i..=hi_i].iter().map(|&x| x as f64).collect();
    let axis_full_f: Vec<f64> = axis_full.iter().map(|&x| x as f64).collect();
    // The per-point 1/K0 sliced to the elution peak, as the traces are.
    let im_traces: Vec<Vec<f64>> = im_full
        .iter()
        .map(|t| t[lo_i..=hi_i].iter().map(|&x| x as f64).collect())
        .collect();

    let apex_idx = axis
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - apex_rt).abs().total_cmp(&(*b - apex_rt).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // MS1 isotope XICs [mono, +1, +2] sampled on the same grid as the fragments,
    // mapped onto axis_full then sliced to the elution peak. Present only when the
    // extract stage emitted them (grid mode + MS1 data); else empty.
    //
    // Extract writes an MS1 row on the fragments' own window grid (the same `grid_rt` every
    // fragment row carries), so the usual row samples `axis_full` itself and the map below
    // is the identity. `ms1_on_axis` recognises that case and slices the row directly: the
    // map built three SipHash tables and a full-window vector per PSM to return, at every
    // position, the value already stored there. Bit-identical: on a strictly ascending axis
    // every bit pattern is distinct, so `map[axis_full[k]]` is exactly `r.inten[k]`, and
    // both paths widen the same f32 to f64. Any other row (another grid, a length
    // mismatch, an axis that is not strictly ascending) still goes through the map.
    let axis_ascending = axis_full.windows(2).all(|w| w[0] < w[1]);
    let ms1_on_axis = |r: &ChromRow| -> bool {
        axis_ascending
            && r.rt.len() == axis_full.len()
            && r.inten.len() == r.rt.len()
            && r.rt
                .iter()
                .zip(&axis_full)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    let ms1_xic: Vec<Vec<f64>> = {
        let mut out = Vec::new();
        for name in ["ms1_mono", "ms1_iso1", "ms1_iso2"] {
            if let Some(r) = ms1_rows.iter().find(|r| r.frag_name == name) {
                if ms1_on_axis(r) {
                    out.push(r.inten[lo_i..=hi_i].iter().map(|&v| v as f64).collect());
                    continue;
                }
                let map: HashMap<u32, f32> =
                    r.rt.iter()
                        .zip(r.inten.iter())
                        .map(|(&t, &v)| (t.to_bits(), v))
                        .collect();
                let full: Vec<f64> = axis_full
                    .iter()
                    .map(|t| *map.get(&t.to_bits()).unwrap_or(&0.0) as f64)
                    .collect();
                out.push(full[lo_i..=hi_i].to_vec());
            }
        }
        if out.len() == 3 {
            out
        } else {
            Vec::new()
        }
    };

    Evidence {
        axis,
        traces,
        axis_full: axis_full_f,
        traces_full,
        pred,
        obs_apex,
        is_b,
        ordinal,
        frag_charge,
        frag_mz,
        frag_obs_mz,
        mass_err_ppm,
        apex_idx,
        ref_profile,
        ref_profile_full,
        pair_stats: Some(stats),
        apex_rt,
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
        ms1_xic,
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
        im_traces,
        frag_tol_ppm: 20.0,
    }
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

/// Rows per parquet row group of the features table: the encoder buffers
/// `rows x n_features x 8` bytes, so 2^16 rows of the 387-feature Extended set is
/// ~200 MB in flight instead of the writer default's ~3 GB.
const FEATURE_ROW_GROUP_ROWS: usize = 1 << 16;

/// Rows per block of the parallel assembly of a chunk's value columns: each block writes
/// its own rows of every column, 2,048 x 8 bytes per column, so a block's slices of a few
/// hundred columns stay in cache while its rows are written.
const ASSEMBLE_BLOCK_ROWS: usize = 2048;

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
/// run, which [`crate::chromatograms::append_dense`] rebuilds with its `+0.0` margins
/// straight into the store instead of through the decoder's buffer and a second copy.
#[derive(Clone, Copy)]
enum Trace<'a> {
    Whole(&'a [f32]),
    Run {
        stored: &'a [f32],
        offset: u32,
        len: u32,
    },
}

impl Trace<'_> {
    fn append_to(self, out: &mut Vec<f32>) {
        match self {
            Trace::Whole(v) => out.extend_from_slice(v),
            Trace::Run {
                stored,
                offset,
                len,
            } => crate::chromatograms::append_dense(stored, offset, len, out),
        }
    }
}

/// Marker for an empty trace: the row carries no RT axis at all (extract emits an empty
/// trace, not a zero-filled one, for a predicted fragment that was never observed).
const NO_AXIS: u32 = u32::MAX;

/// One flat set of chromatogram rows (fragments, or the MS1 isotope XICs), grouped by
/// candidate. One allocation per array instead of two `Vec`s per row.
#[derive(Default)]
struct RowSet {
    name_id: Vec<u32>,
    frag_mz: Vec<f64>,
    frag_obs_mz: Vec<f64>,
    pred_int: Vec<f32>,
    /// Index into [`ChromChunk::axis_off`], or [`NO_AXIS`] for an empty trace.
    axis_id: Vec<u32>,
    /// Row `r`'s intensities are `int_vals[int_off[r]..int_off[r + 1]]`.
    int_off: Vec<usize>,
    int_vals: Vec<f32>,
    /// Per-point 1/K0 on the same offsets as `int_vals`, or empty when not read.
    im_vals: Vec<f32>,
    /// Candidate `c`'s rows are `cand_off[c]..cand_off[c + 1]`.
    cand_off: Vec<usize>,
}

impl RowSet {
    fn new() -> RowSet {
        RowSet {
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
            + crate::memlog::bytes_of(&self.frag_mz)
            + crate::memlog::bytes_of(&self.frag_obs_mz)
            + crate::memlog::bytes_of(&self.pred_int)
            + crate::memlog::bytes_of(&self.axis_id)
            + crate::memlog::bytes_of(&self.int_off)
            + crate::memlog::bytes_of(&self.int_vals)
            + crate::memlog::bytes_of(&self.im_vals)
            + crate::memlog::bytes_of(&self.cand_off)
    }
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
    ms1: RowSet,
    /// Axis `a` is `axis_vals[axis_off[a]..axis_off[a + 1]]`.
    axis_off: Vec<usize>,
    axis_vals: Vec<f32>,
    /// First axis of the candidate being filled, so dedup only compares within it.
    open_axis_lo: usize,
}

impl ChromChunk {
    fn new() -> ChromChunk {
        ChromChunk {
            frag: RowSet::new(),
            ms1: RowSet::new(),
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
    fn push_row(
        &mut self,
        is_ms1: bool,
        name_id: u32,
        frag_mz: f64,
        frag_obs_mz: f64,
        pred_int: f32,
        rt: &[f32],
        inten: Trace,
        im: Option<Trace>,
    ) {
        let axis_id = self.axis_for(rt);
        let set = if is_ms1 {
            &mut self.ms1
        } else {
            &mut self.frag
        };
        set.name_id.push(name_id);
        set.frag_mz.push(frag_mz);
        set.frag_obs_mz.push(frag_obs_mz);
        set.pred_int.push(pred_int);
        set.axis_id.push(axis_id);
        inten.append_to(&mut set.int_vals);
        if let Some(im) = im {
            // An absent fragment has an empty 1/K0 list beside its empty trace; any other is
            // parallel to the intensities, so the two share `int_off`.
            im.append_to(&mut set.im_vals);
            set.im_vals.resize(set.int_vals.len(), 0.0);
        }
        set.int_off.push(set.int_vals.len());
    }

    fn axis(&self, id: u32) -> &[f32] {
        if id == NO_AXIS {
            return &[];
        }
        let a = id as usize;
        &self.axis_vals[self.axis_off[a]..self.axis_off[a + 1]]
    }

    /// Candidate `ci`'s rows of one set as the borrowed view the feature code takes.
    fn rows<'a>(&'a self, set: &'a RowSet, ci: usize, names: &'a NameTab) -> Vec<ChromRow<'a>> {
        (set.cand_off[ci]..set.cand_off[ci + 1])
            .map(|r| ChromRow {
                frag_name: names.get(set.name_id[r]),
                frag_mz: set.frag_mz[r],
                frag_obs_mz: set.frag_obs_mz[r],
                pred_int: set.pred_int[r],
                rt: self.axis(set.axis_id[r]),
                inten: &set.int_vals[set.int_off[r]..set.int_off[r + 1]],
                im: set
                    .im_vals
                    .get(set.int_off[r]..set.int_off[r + 1])
                    .unwrap_or(&[]),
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
/// Reads either chromatogram layout ([`crate::chromatograms`]). A v2 row is turned back into
/// its v1 row by the stream's [`Decoder`] before it reaches [`ChromChunk::push_row`], so the
/// chunk, and every feature computed from it, is the one the v1 table gives. The decoder
/// follows the rows in order, so a stream must start at a row group or at a candidate's
/// first row.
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
        ChromStream::open_with(ch, want_im, false)
    }

    /// [`ChromStream::open`], with the batches decoded one ahead on a thread of their own
    /// when `prefetch` is set ([`Batches::prefetch`]).
    fn open_with(ch: &TableFile, want_im: bool, prefetch: bool) -> Result<ChromStream> {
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
        // `frag_name` through its dictionary: a few dozen distinct names over tens of
        // millions of rows, so a row is a key and each name is interned once per batch.
        let reader = ch.batches_dict(Some(&cols), CHROM_BATCH_ROWS, &["frag_name"])?;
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
        let mut chunk = ChromChunk::new();
        let mut open: Option<u32> = None;
        let mut taken = 0usize;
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
            // `push_row` (the axis is deduplicated against the candidate's earlier rows
            // before it is stored, and the intensities are appended to the flat buffer).
            // They used to go through a per-row scratch buffer, which was a second full
            // copy of the payload plus an `Arc` allocation per row per column; see
            // [`ListF32::row_slice`]. A v2 row's trace with its zero margins is rebuilt once, in the
            // decoder's buffer, and borrowed from there the same way.
            for k in 0..n {
                let c = cid.value(k);
                if open != Some(c) {
                    if open.is_some() {
                        chunk.close_candidate();
                    }
                    chunk.open_candidate(c);
                    open = Some(c);
                }
                let rt_row = rt.row_slice(k, rc)?;
                let int_row = inten.row_slice(k, ic)?;
                let im_row = match &im {
                    Some(a) => Some(a.row_slice(k, mc)?),
                    None => None,
                };
                // A v1 1/K0 list is parallel to its trace as stored; a v2 one is rebuilt with
                // the trace, `+0.0` outside the stored run, as `Decoder::row_im` rebuilds it.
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
                chunk.push_row(
                    nm.starts_with("ms1_"),
                    id,
                    fmz.value(k),
                    obsmz.map(|a| a.value(k)).unwrap_or_else(|| fmz.value(k)),
                    pint.value(k),
                    rt_row,
                    int_row,
                    im_row,
                );
            }
            taken += n;
        }
        if open.is_some() {
            chunk.close_candidate();
        }
        Ok(chunk)
    }
}

/// Where a [`ChromStream`] takes its decoded batches from.
enum Batches {
    /// Decoded on the calling thread, when it asks for the next one.
    Direct(mumdia_io::table::BatchReader),
    /// Decoded one ahead on a thread of its own, in order: while the stream copies batch `i`
    /// into its chunk, the next is already being decoded.
    Prefetch(std::sync::mpsc::Receiver<Result<RecordBatch>>),
}

impl Batches {
    /// Decode `reader` on a thread of its own, at most one batch ahead of the consumer
    /// (the one in the channel) plus the one being decoded: two 4,096-row batches, a few MB.
    ///
    /// The main pass's loaders spent 73% of their time waiting for their own batch to
    /// decode on the codec pool and 27% copying it into the chunk, one after the other
    /// (gdb samples of a standalone features pass on a HYE diaPASEF run). The thread
    /// overlaps the two. It mostly waits on the codec pool, which does the decoding, so it
    /// adds little CPU. It stops at the end of the table, after an error, or when the stream
    /// is dropped (the send fails).
    fn prefetch(reader: mumdia_io::table::BatchReader) -> Result<Batches> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<RecordBatch>>(1);
        std::thread::Builder::new()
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
        Ok(Batches::Prefetch(rx))
    }

    fn next(&mut self) -> Option<Result<RecordBatch>> {
        match self {
            Batches::Direct(r) => r.next(),
            Batches::Prefetch(rx) => rx.recv().ok(),
        }
    }
}

/// One unit of work: a contiguous run of PSM rows and the chromatogram rows they own.
#[derive(Debug)]
struct Chunk {
    psm_lo: usize,
    psm_hi: usize,
    chrom_rows: usize,
}

/// Split the run into chunks that never cut a candidate.
///
/// Extract emits a PSM row and that row's chromatogram rows in one pass, so both tables
/// carry the same candidates in the same order and each candidate's rows are contiguous
/// (`extract.rs`, the per-candidate emission loop). The chunked pass depends on that, so
/// it is verified here rather than assumed: a violation is a hard error naming the
/// artifact, not a silently mis-joined feature table.
///
/// A chunk closes when EITHER limit is reached: `chunk_rows` bounds the traces resident
/// (what the loader holds) and `max_psm_rows` bounds the value buffers (what the compute
/// and the writer hold). See `CHUNK_PSM_ROWS` for why one limit is not enough. Both are
/// closed at the end of the current candidate's PSM rows, so neither ever cuts a
/// candidate.
fn plan_chunks(
    psm_cid: &[u32],
    ch_cid: &[u32],
    chrom_path: &str,
    chunk_rows: usize,
    max_psm_rows: usize,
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
                return Err(anyhow!(
                    "{what}: candidate {c} appears in more than one run; the chunked \
                     feature pass needs each candidate's rows contiguous. Re-run extract \
                     to regenerate {chrom_path} and psms_extracted.parquet."
                ));
            }
            out.push((c, lo, i - lo));
        }
        Ok(out)
    };
    let pg = groups(psm_cid, "psms_extracted.parquet")?;
    let cg = groups(ch_cid, chrom_path)?;

    // The chromatogram candidates must be a subsequence of the PSM candidates, in order
    // (a PSM row can have no chromatogram rows; the reverse cannot happen).
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut ci = 0usize;
    let (mut lo, mut acc) = (0usize, 0usize);
    for (gi, &(pc, plo, plen)) in pg.iter().enumerate() {
        if ci < cg.len() && cg[ci].0 == pc {
            acc += cg[ci].2;
            ci += 1;
        }
        let last = gi + 1 == pg.len();
        if acc >= chunk_rows || plo + plen - lo >= max_psm_rows || last {
            chunks.push(Chunk {
                psm_lo: lo,
                psm_hi: plo + plen,
                chrom_rows: acc,
            });
            lo = plo + plen;
            acc = 0;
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
struct ValueMatrix {
    cols: Vec<Vec<f64>>,
}

impl ValueMatrix {
    fn new(n_cols: usize, rows: usize) -> ValueMatrix {
        ValueMatrix {
            cols: (0..n_cols).map(|_| vec![0.0; rows]).collect(),
        }
    }

    /// Set the column `c` (as resolved once by [`ColIx`]) for chunk-local row `r`. A
    /// feature outside the active set resolves to `None` and is dropped. The pass assembles
    /// its rows in parallel blocks instead; the tests build matrices with it.
    #[cfg(test)]
    fn set(&mut self, c: Option<usize>, r: usize, v: f64) {
        if let Some(c) = c {
            self.cols[c][r] = v;
        }
    }

    fn column(&self, c: usize) -> &[f64] {
        &self.cols[c]
    }

    /// Move column `c` out, leaving an empty Vec behind. The matrix is dropped straight
    /// after, so the emptied columns are never read again.
    fn take_column(&mut self, c: usize) -> Vec<f64> {
        std::mem::take(&mut self.cols[c])
    }

    /// What the columns actually hold, summed over them rather than computed from the
    /// shape, so a column already moved out by [`ValueMatrix::take_column`] counts as the
    /// zero it is. `vec![0.0; rows]` allocates capacity exactly `rows`, so on a full matrix
    /// this equals `cols * rows * 8`.
    fn payload_bytes(&self) -> usize {
        self.cols
            .iter()
            .map(|c| c.capacity() * std::mem::size_of::<f64>())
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
                let v = m.column(c)[i];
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

pub fn run(p: FeaturesParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
/// The pass runs at the shipped chunk limits, once neither output is one of the inputs
/// (docs/31 F6).
pub fn run_hashed(p: FeaturesParams) -> Result<Written> {
    let mut inputs = vec![("--psms", p.psms), ("--chromatograms", p.chromatograms)];
    if let Some(seed) = p.seed {
        inputs.push(("--seed-psms", seed));
    }
    mumdia_io::refuse_output_over_input(p.out, &inputs)?;
    if !p.out_pin.is_empty() {
        mumdia_io::refuse_output_over_input(p.out_pin, &inputs)?;
    }
    run_chunked(
        p,
        CHUNK_CHROM_ROWS,
        CHUNK_PSM_ROWS,
        PinFinish::Normal,
        LoaderSource::Leased,
    )
}

/// [`run_with_chunk_rows`] with the PSM-row bound exposed as well; see `CHUNK_PSM_ROWS`.
/// Both limits only move chunk boundaries, which move no value.
#[cfg(test)]
fn run_with_chunk_limits(p: FeaturesParams, chunk_rows: usize, max_psm_rows: usize) -> Result<u64> {
    run_chunked(
        p,
        chunk_rows,
        max_psm_rows,
        PinFinish::Normal,
        LoaderSource::Leased,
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
    run_chunked(
        p,
        chunk_rows,
        CHUNK_PSM_ROWS,
        PinFinish::Normal,
        LoaderSource::Leased,
    )
    .map(|w| w.rows)
}

/// The PSM rows' RT windows (`rt_lo`, `rt_hi` of `psms`) when the chromatogram table's traces
/// reach beyond them (a trace pad in its report, `chromatograms::recorded_trace_pad`);
/// `None` for a table without a pad, which is every table but a padded second pass's.
fn trace_window(psms: &TableFile, chromatograms: &str) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let pad = crate::chromatograms::recorded_trace_pad(chromatograms);
    if pad <= 0.0 {
        return Ok(None);
    }
    if !(psms.has_column("rt_lo") && psms.has_column("rt_hi")) {
        anyhow::bail!(
            "{chromatograms}: the traces reach {pad} s beyond the RT windows, and the extracted \
             rows carry no rt_lo / rt_hi to cut them back to (extract.emit_rt_window)"
        );
    }
    Ok(Some((psms.f64("rt_lo")?, psms.f64("rt_hi")?)))
}

/// Main-pass loaders beyond each pass's first, PROCESS-WIDE: [`run`] is called from inside a rayon `par_iter` when
/// `groups.parallel > 1` or `experiment.parallel_runs > 1`, and each loader holds one
/// decoded chunk (0.92 GiB of traces at the HYE benchmark shape), so a per-pass allowance
/// would multiply with the concurrency. Every pass keeps the one loader it always had and
/// takes up to `features.chrom_loaders - 1` more from this pool, whatever is left of it, so
/// `C` concurrent passes run at most `C + MAIN_LOADER_EXTRAS` loaders.
const MAIN_LOADER_EXTRAS: usize = 4;

/// Extra main-pass loaders of the [`MAIN_LOADER_EXTRAS`] pool not currently leased.
static MAIN_LOADER_BUDGET: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(MAIN_LOADER_EXTRAS);

/// Grow the main-pass loader pool so that `chains` concurrent passes can each take the
/// `chrom_loaders - 1` extra loaders a pass alone takes, until the guard drops; `None` when
/// the pool already holds that many. For the per-run chains of an automatic
/// `run-experiment` plan, which were sized on the peak of a pass that had its loaders
/// (`sched::BudgetGrowth`).
pub(crate) fn grow_loaders_for_chains(
    chrom_loaders: usize,
    chains: usize,
) -> Option<crate::sched::BudgetGrowth> {
    let need = chrom_loaders
        .max(1)
        .saturating_sub(1)
        .saturating_mul(chains);
    let add = need.saturating_sub(MAIN_LOADER_EXTRAS);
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
/// ([`ChromChunk::rows`]). A zero-row chunk (PSM rows with no chromatogram rows) is an
/// empty chunk, as the sequential stream returned for it.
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
    load_chunk_with(ch, first, n_rows, want_im, false)
}

/// [`load_chunk`], with the chunk's batches decoded one ahead of the copy into the chunk
/// when `prefetch` is set ([`Batches::prefetch`]). The chunk is the same either way: the
/// batches arrive in order, and only when they are decoded changes.
fn load_chunk_with(
    ch: &TableFile,
    first: usize,
    n_rows: usize,
    want_im: bool,
    prefetch: bool,
) -> Result<(ChromChunk, NameTab)> {
    let mut names = NameTab::default();
    if n_rows == 0 {
        return Ok((ChromChunk::new(), names));
    }
    let span = ch.span(first, n_rows)?;
    let mut stream = ChromStream::open_with(&span, want_im, prefetch)?;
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
    /// Decode each chunk's batches one ahead of the copy ([`load_chunk_with`]).
    prefetch: bool,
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
            let r = load_chunk_with(
                self.ch,
                self.first[j],
                self.rows[j],
                self.want_im,
                self.prefetch,
            );
            #[cfg(test)]
            let r = self.inject_after(j, r);
            timers.add(&timers.loader_busy_ns, busy);
            let mut st = self.lock();
            if r.is_err() {
                st.stop = true;
            }
            st.ready.insert(j, r);
            drop(st);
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

fn run_chunked(
    p: FeaturesParams,
    chunk_rows: usize,
    max_psm_rows: usize,
    pin_finish: PinFinish,
    loaders: LoaderSource,
) -> Result<Written> {
    let t0 = Instant::now();
    let ps = TableFile::open(p.psms)?;
    let cid = ps.u32("candidate_id")?;
    // Top-K peak rank (#7), passed through untouched. Missing in pre-v2 extracted
    // artifacts -> 0 (the selected apex), so old inputs behave exactly as before.
    let peak_rank = ps.i32("peak_rank").unwrap_or_else(|_| vec![0; ps.nrows]);
    // Demix features (D2), absent unless extract.emit_demix_features -> 0.
    let deconv_expl = ps
        .f32("deconv_explained_frac")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let deconv_act = ps
        .f32("deconv_active")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let deconv_shr = ps
        .f32("deconv_share")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let deconv_col = ps
        .f32("deconv_max_collinearity")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let deconv_sha = ps
        .f32("shadow_kept_frac")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let apex_rt = ps.f64("apex_rt")?;
    let apex_int = ps.f32("apex_intensity")?;
    let n_matched = ps.i32("n_matched_fragments")?;
    let n_pred = ps
        .i32("n_predicted_fragments")
        .unwrap_or_else(|_| vec![6; ps.nrows]);
    let corun = ps.i32("coelution_run")?;
    let rt_cal = ps.f64("rt_pred_cal")?;
    // The candidates' RT windows, when extract wrote them (`extract.emit_rt_window`). The
    // windows only ever widen from the global one, so the smallest half-width over all
    // rows is the run's global `w_rt`.
    let (win_lo, win_hi) = if ps.has_column("rt_lo") && ps.has_column("rt_hi") {
        (ps.f64("rt_lo")?, ps.f64("rt_hi")?)
    } else {
        (vec![f64::NAN; ps.nrows], vec![f64::NAN; ps.nrows])
    };
    // A padded chromatogram table is cut back to these windows before any feature reads it.
    let padded = trace_window(&ps, p.chromatograms)?.is_some();
    let clip_window: Option<(&[f64], &[f64])> = padded.then_some((&win_lo[..], &win_hi[..]));
    let w_global = (0..ps.nrows)
        .map(|i| (rt_cal[i] - win_lo[i]).min(win_hi[i] - rt_cal[i]))
        .filter(|w| w.is_finite() && *w > 0.0)
        .fold(f64::INFINITY, f64::min);
    let w_global = if w_global.is_finite() {
        w_global
    } else {
        f64::NAN
    };
    let charge = ps.i32("charge")?;
    // The three string columns as one id per row and their distinct values (first-appearance
    // order), read through the parquet dictionary: a `String` per distinct value instead of
    // one per row. Each chunk rebuilds its rows' strings for the writer, as the per-row
    // `to_vec` did.
    let (label_id, label_val) = ps.str_interned("label")?;
    let base = ps.u32("base_peptide_id")?;
    let (pform_id, pform_val) = ps.str_interned("peptidoform")?;
    let (protein_id, protein_val) = ps.str_interned("protein")?;
    // Per distinct value: what the per-row features read off the strings.
    let pform_len: Vec<i32> = pform_val.iter().map(|p| peptide_length(p)).collect();
    let protein_n: Vec<usize> = protein_val
        .iter()
        .map(|p| p.matches(';').count() + 1)
        .collect();
    let seq_len = |i: usize| pform_len[pform_id[i] as usize];
    let mz = ps.f64("precursor_mz")?;
    // The optional families' psms_extracted columns, read by name in list order. The switch
    // comes from the configuration, as the schema id the orchestrator records does, so with
    // the family on a table without the columns is an error rather than a column of zeros.
    let read_on = |on: bool, names: &[&str], key: &str, how: &str| -> Result<Vec<Vec<f64>>> {
        if !on {
            return Ok(Vec::new());
        }
        names
            .iter()
            .map(|c| {
                if !ps.has_column(c) {
                    anyhow::bail!(
                        "features: {key} is on, but {} has no {c} column; {how}",
                        p.psms
                    );
                }
                ps.f64(c)
            })
            .collect()
    };
    // The per-fragment Q1 decision family (`features.q1_fragment_features`) from
    // psms_extracted v6.
    let q1f_cols = read_on(
        p.cfg.q1_fragment_features.on(),
        Q1F_FEATURES,
        "features.q1_fragment_features",
        "extract writes the per-fragment Q1 decision columns under extract.q1_fragments",
    )?;
    // The unfragmented-precursor and multi-scale Q1 families (`features.q1_precursor`,
    // `features.q1_multiscale`) from psms_extracted v8; empty with every key off.
    let q1s_names = q1s_feature_names(p.cfg);
    let q1s_cols = read_on(
        true,
        &q1s_names[..],
        "features.q1_precursor / q1_multiscale / q1_deconvolved",
        "extract writes it under the same key with extract.q1_fragments",
    )?;
    // The Q1-consistency family (`features.q1_consistency`): the per-fragment Q1 decision
    // lists of psms_extracted v6, one flat buffer each, and the run's decision tolerances.
    // Only the extended set carries the family. An error without the lists or the
    // tolerances, as for the other Q1 families.
    type FlatList = (Vec<usize>, Vec<f32>);
    let q1c_in: Option<(Q1FragTolerances, Vec<FlatList>)> =
        if p.cfg.q1_consistency.on() && matches!(p.cfg.set, FeatureSet::Extended) {
            let tol = p.q1_tolerances.ok_or_else(|| {
                anyhow!(
                    "features: features.q1_consistency reads the per-fragment Q1 decisions \
                     against the run's learned tolerances, and none were given; pass the \
                     run's cal.json (mumdia features --q1-cal)"
                )
            })?;
            let lists = super::q1consist::LISTS
                .iter()
                .map(|c| {
                    if !ps.has_column(c) {
                        anyhow::bail!(
                            "features: features.q1_consistency is on, but {} has no {c} \
                             column; extract writes the per-fragment Q1 decisions under \
                             extract.q1_fragments",
                            p.psms
                        );
                    }
                    ps.list_f32_flat(c)
                })
                .collect::<Result<Vec<_>>>()?;
            Some((tol, lists))
        } else {
            None
        };
    let q1c_mismatch = std::sync::atomic::AtomicUsize::new(0);
    let contested = ps
        .f64("contested_frac")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    // Richer soft-competition columns (present only with emit_contested_features;
    // default to 0 so the feature vector length is stable when absent).
    let contested_count = ps
        .f64("contested_count_frac")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let apportioned = ps
        .f64("apportioned_frac")
        .unwrap_or_else(|_| vec![0.0; ps.nrows]);
    let ms1_m1 = ps
        .opt_f64("ms1_isom1")
        .unwrap_or_else(|_| vec![None; ps.nrows]);
    let ms1_mono = ps
        .opt_f64("ms1_mono")
        .unwrap_or_else(|_| vec![None; ps.nrows]);
    let ms1_i1 = ps
        .opt_f64("ms1_iso1")
        .unwrap_or_else(|_| vec![None; ps.nrows]);
    let ms1_i2 = ps
        .opt_f64("ms1_iso2")
        .unwrap_or_else(|_| vec![None; ps.nrows]);
    let (eff_frag_tol, prec_tol_ppm) = if p.cfg.dynamic_mass_tol || p.cfg.ms1_mass_error {
        read_extract_mass_tols(p.psms, p.cfg.dynamic_mass_tol)
    } else {
        (20.0, mumdia_core::config::PREC_TOL_PPM)
    };
    let ms1_mono_ppm: Vec<Option<f64>> = if p.cfg.ms1_mass_error {
        if !ps.has_column("ms1_mono_ppm") {
            warn!(
                psms = %p.psms,
                "features: features.ms1_mass_error is on, but {} has no ms1_mono_ppm column; \
                 emitted neutral 0.0 MS1 mass-error features",
                p.psms
            );
            vec![None; ps.nrows]
        } else {
            ps.opt_f64("ms1_mono_ppm")?
        }
    } else {
        Vec::new()
    };
    // The ion-mobility family, resolved once (`im_family_on`), and its inputs from
    // psms_extracted v4, read only when it is on. A missing column reads as all null, which
    // the family turns into zeros.
    let im_on = im_family_on(p.cfg, p.chromatograms);
    let im_col = |name: &str| -> Vec<Option<f64>> {
        if im_on {
            ps.opt_f64(name).unwrap_or_else(|_| vec![None; ps.nrows])
        } else {
            Vec::new()
        }
    };
    let (apex_im, apex_im_mad, ms1_apex_im, im_cal) = (
        im_col("apex_im"),
        im_col("apex_im_mad"),
        im_col("ms1_apex_im"),
        im_col("im_pred_cal"),
    );
    let im_fam = ImFamily::from(im_on);
    if im_on && !matches!(p.cfg.set, FeatureSet::Extended) {
        warn!(
            set = ?p.cfg.set,
            "features: im_features is on, but the ion-mobility family is part of the \
             extended set only; this set has no family battery and gets none of it"
        );
    }
    if im_on
        && matches!(p.cfg.set, FeatureSet::Extended)
        && !apex_im
            .iter()
            .zip(&im_cal)
            .any(|(a, c)| a.is_some() && c.is_some())
    {
        warn!(
            psms = p.psms,
            "features: im_features is on, but no row has both apex_im and im_pred_cal (3D \
             data, no ion-mobility calibration, or psms_extracted older than v4); the \
             ion-mobility features are zero"
        );
    }

    // The chromatogram table is the largest artifact of the run: 62.7 GiB of traces at
    // 2.6M candidates on the HYE benchmark, where the whole store used to be materialised
    // before the first feature was computed. It is now processed in chunks of
    // CHUNK_CHROM_ROWS rows, so what is resident is one chunk of traces (about 1 GiB) plus
    // that chunk's feature values. The plan below fixes the chunk boundaries from the
    // candidate_id column alone, which is the only part of the table read up front.
    let ch = TableFile::open(p.chromatograms)?;
    let ch_cid = ch.u32("candidate_id")?;
    let chrom_rows_total = ch_cid.len();
    let chunks = plan_chunks(
        &cid,
        &ch_cid,
        p.chromatograms,
        chunk_rows.max(1),
        max_psm_rows.max(1),
    )?;
    drop(ch_cid);

    // Seed corroboration maps (candidate_id -> seed score / identified flag).
    let (seed_score_map, seed_id_map): (HashMap<u32, f64>, HashMap<u32, f64>) = match p.seed {
        Some(path) => {
            let s = TableFile::open(path)?;
            let scid = s.u32("candidate_id")?;
            let ssc = s.f64("score")?;
            let sq = s.f64("spectrum_q")?;
            let mut sm = HashMap::new();
            let mut im = HashMap::new();
            for i in 0..s.nrows {
                sm.insert(scid[i], ssc[i]);
                im.insert(scid[i], if sq[i] <= 0.01 { 1.0 } else { 0.0 });
            }
            (sm, im)
        }
        None => (HashMap::new(), HashMap::new()),
    };

    let gradient = apex_rt.iter().cloned().fold(0.0f64, f64::max).max(1.0);
    let mut cols_active = active_features_fam(p.cfg.set, im_fam, Q1Families::of(p.cfg));
    append_ms1_mass_err_features(&mut cols_active, p.cfg);
    // The `q1p_*` / `q1m*` columns (psms_extracted v8) and their feature columns, resolved by
    // name; empty with both keys off.
    let q1s_ix: Vec<Option<usize>> = q1s_names
        .iter()
        .map(|n| cols_active.iter().position(|c| c == n))
        .collect();
    let n = ps.nrows;

    // --- Cross-candidate charge-state corroboration (Extended set) ---
    // Group the extracted PSMs by peptidoform (the ProForma string is charge-
    // independent; DECOY_ peptidoforms group among themselves, so this is not a
    // target/decoy label leak). A real peptide co-occurs at multiple charge states
    // more than a shift decoy, and this evidence axis is invisible to the per-PSM
    // Evidence families since each charge is a separate candidate. It is a whole-run
    // reduction over PSM columns only, so it is computed before the chunk loop.
    //
    // The grouping used to be a `HashMap<&str, HashSet<i32>>` plus a `HashMap<&str, f64>`:
    // ONE HashSet heap block per distinct peptidoform, about a million of them, live for
    // the whole run. Peptidoforms get a dense id here instead -- the same thing compete.rs
    // does with `pform_id` -- and the two reductions become a `Vec<u32>` charge bitmask and
    // a `Vec<f64>` of sums, three allocations in total. The sums are accumulated in the same
    // row order as before, so the f64 addition order, and therefore the value, is unchanged.
    // The peptidoform ids are the first-appearance ids of the interned column, which is
    // the numbering the row-order map that built them here assigned.
    let pf_of_row: &[u32] = &pform_id;
    let n_pf = pform_val.len();
    let mut pf_int: Vec<f64> = vec![0.0; n_pf];
    for i in 0..n {
        pf_int[pf_of_row[i] as usize] += apex_int[i] as f64;
    }
    let f_n_charge = charge_states_per_row(pf_of_row, n_pf, &charge);
    let f_charge_multi: Vec<f64> = f_n_charge
        .iter()
        .map(|&c| if c >= 2.0 { 1.0 } else { 0.0 })
        .collect();
    // ln(1 + summed apex intensity of the OTHER charge states of this peptidoform):
    // how much independent charge-state evidence reinforces this PSM (unbounded).
    let f_cross_charge_int: Vec<f64> = (0..n)
        .map(|i| (1.0 + (pf_int[pf_of_row[i] as usize] - apex_int[i] as f64).max(0.0)).ln())
        .collect();
    drop(pf_int);

    let extended = matches!(p.cfg.set, FeatureSet::Extended);
    let ext_names = extended_name_refs(im_fam);

    // The two expensive per-PSM computations (`fragment_features` and, when the
    // extended set is active, `PeakTraces` + `evidence_from` + `extended_values`) are pure
    // functions of that PSM's own inputs, so they are computed in parallel over the
    // chunk and indexed by row. The serial assembly below reads them back by row and
    // is otherwise unchanged, so the feature values are identical to the whole-run
    // version this replaced.
    //
    // The extended values used to come back as one `Vec<f64>` PER PSM inside a
    // `Vec<PerPsm>`: 337 f64 (2,696 B) in its own heap block, 70k-175k of them live
    // from the `collect()` to the `drop` at the end of the chunk. That is the single
    // largest producer of medium-sized live mappings in the stage, and mimalloc maps
    // blocks of that size individually, so it counts against the kernel's per-process
    // mapping limit (1,048,576) rather than against bytes. They are one flat
    // `rows x n_ext` buffer now, filled by `par_chunks_mut` and addressed by offset;
    // the values, their order and their row assignment are unchanged.
    let n_ext = if extended { ext_names.len() } else { 0 };
    // The Q1-consistency values ride at the tail of each row's extended buffer.
    let n_q1c = if q1c_in.is_some() {
        Q1C_FEATURES.len()
    } else {
        0
    };
    let n_buf = n_ext + n_q1c;
    // The feature -> column permutation, taken once instead of once per value per row.
    let ix = ColIx::new(&cols_active, &ext_names);

    // Hashed as it is written, so the report's content hash needs no read-back of the table
    // (docs/03_io_layer.md, "Hash on write").
    let writer = TableWriter::new(p.out)
        .with_row_group_rows(FEATURE_ROW_GROUP_ROWS)
        .with_content_hash();
    let mut pin = if p.cfg.emit_pin {
        Some(PinWriter::create(p.out_pin, &cols_active)?)
    } else {
        tracing::debug!(
            path = %p.out_pin,
            "features: PIN emission disabled (features.emit_pin = false)"
        );
        None
    };
    // Accounting for the audit (docs/27): the largest chunk in flight against the run
    // total streamed is exactly the quantity chunking changes.
    let (mut max_frag_bytes, mut max_ms1_bytes, mut max_matrix_bytes) = (0usize, 0usize, 0usize);
    // Value-buffer high-water mark across the overlap, and the bytes the writer thread is
    // holding right now (the previous chunk's moved columns; 0 before the first send).
    let (mut max_inflight_bytes, mut in_writer) = (0usize, 0usize);
    let (mut tot_frag_bytes, mut tot_ms1_bytes) = (0usize, 0usize);
    let (mut n_cand, mut n_frag_rows, mut n_ms1_rows) = (0usize, 0usize, 0usize);

    // The chunk decode is single-threaded parquet work and it ran in series with the
    // feature computation, which is what left a 24-thread features process at 1.6-2.8 cores
    // (measured on the 8-12-mer immunopeptidomics run: 3.7 of a 4-minute stage were the
    // load). It then moved onto one loader thread, one chunk ahead of the computation, so
    // decode and compute overlapped but the decode itself stayed on one core. Now
    // `chrom_loaders` threads each decode a whole chunk from that chunk's row span (see
    // [`ChunkLoader`]), and the computation takes the chunks in table order.
    let chunk_rows: Vec<usize> = chunks.iter().map(|c| c.chrom_rows).collect();
    let chunk_first: Vec<usize> = chunk_rows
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
            // Loaders beyond the first come from the process-wide pool; this pass's own
            // first loader is never leased, so a pass always runs even when the pool is
            // empty.
            let lease = DecoderLease::take_from(&MAIN_LOADER_BUDGET, want - 1);
            let n = 1 + lease.granted();
            (Some(lease), n)
        }
        #[cfg(test)]
        LoaderSource::Exact { loaders, .. } => (None, loaders.max(1).min(chunks.len().max(1))),
    };
    // The per-point 1/K0 is decoded only for the ion-mobility family; without it the
    // loaders project exactly the columns they did before.
    // Each loader decodes its chunk's next batch while it copies the current one, except
    // on one thread (`--threads 1`), which adds no decode thread the budget did not grant.
    let loader = ChunkLoader::new(&ch, &chunk_first, &chunk_rows, n_loaders, im_on)
        .with_prefetch(rayon::current_num_threads() > 1);
    #[cfg(test)]
    let loader = loader.with_fault(match loaders {
        LoaderSource::Exact { fault, .. } => fault,
        LoaderSource::Leased => None,
    });
    let timers = PassTimers::default();
    let pass_start = Instant::now();
    let written = std::thread::scope(|sc| -> Result<Written> {
        // The queue is created outside the scope (the loaders borrow it), so its stop
        // flag, not the drop of a channel, is what releases them when this closure returns
        // early. The guard is declared FIRST so it drops LAST among this closure's locals,
        // and it drops before the scope joins the loaders: an error return here therefore
        // wakes every loader waiting for the window to open instead of leaving the scope
        // to join threads that would never wake: the hang the rendezvous channel was
        // once fixed for, in its new form.
        let _release = loader.release_on_drop();
        // The parquet encode is single-threaded; on its own thread it overlaps with the
        // next chunk's computation instead of stalling it. Rendezvous again, so the
        // encoder never queues a backlog of value matrices.
        //
        // `None` is the commit marker: the writer publishes the artifact only after the
        // chunk loop has sent every chunk. Without it, an error anywhere in this closure
        // would drop `wtx`, end the writer's loop normally and publish a TRUNCATED table
        // over the previous good one, where the old in-line write simply returned before
        // `close` and let `AtomicPath` remove its temp file.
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
                // Dropping the writer unpublished takes its temp file with it.
                drop(writer);
                return Err(anyhow!(
                    "features: the chunk loop stopped before the last chunk; \
                     the features table was not written"
                ));
            }
            let busy = Instant::now();
            let written = writer.close_hashed();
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
            let (fb, mb) = store.payload_bytes();
            max_frag_bytes = max_frag_bytes.max(fb);
            max_ms1_bytes = max_ms1_bytes.max(mb);
            tot_frag_bytes += fb;
            tot_ms1_bytes += mb;
            n_cand += store.cids.len();
            n_frag_rows += store.frag.nrows();
            n_ms1_rows += store.ms1.nrows();

            // One PSM's work, writing its extended values into `ext` (already zeroed and
            // exactly `n_ext` wide) rather than returning a fresh Vec.
            let per_psm = |i: usize, ext: &mut [f64]| -> FragFeatures {
                let ci = store.index.get(&cid[i]).copied();
                let rows = ci
                    .map(|c| store.rows(&store.frag, c, &names))
                    .unwrap_or_default();
                let rows = match clip_window {
                    Some((lo, hi)) => clip_rows(&rows, lo[i], hi[i]),
                    None => rows,
                };
                if rows.is_empty() {
                    // No chromatogram rows: default features and all-zero extended
                    // values, as before.
                    return FragFeatures::default();
                }
                // One alignment and one apex-intensity search per PSM, read by
                // `fragment_features` and then moved into the Evidence: they used to be
                // rebuilt inside each of them.
                let al = align_traces(&rows);
                if al.axis_full.is_empty() {
                    // Rows without a single point (every trace empty, or clipped to nothing
                    // by the RT window): no chromatographic evidence, as with no rows. The
                    // peak window of an empty axis is `0..=0` and slicing it panicked.
                    return FragFeatures::default();
                }
                let obs = apex_intensities(&rows, apex_rt[i]);
                if ext.is_empty() {
                    return fragment_features(
                        &rows,
                        &al,
                        &obs,
                        None,
                        apex_rt[i],
                        p.cfg.coelution_corr_threshold,
                        p.cfg.bound_features,
                        p.cfg.bound_peak_fraction,
                        p.cfg.bound_peak_grace,
                    );
                }
                // The Extended set: the peak window, its traces, the reference profiles
                // and the pair statistics once. `fragment_features` shares them when
                // `bound_features` makes its window this one; without it, it scores the
                // whole extracted window and computes its own.
                let pred: Vec<f64> = rows.iter().map(|r| r.pred_int as f64).collect();
                let win = peak_window(
                    &al.axis_full,
                    &al.traces_full,
                    &pred,
                    apex_rt[i],
                    p.cfg.bound_peak_fraction,
                    p.cfg.bound_peak_grace,
                );
                let peak = PeakTraces::new(&al, &pred, win);
                if let Some((tol, lists)) = q1c_in.as_ref() {
                    // Each fragment's observed intensity summed over the elution peak, in
                    // the chromatogram rows' order, which is the library order of the lists.
                    let obs_peak: Vec<f64> = al
                        .traces_full
                        .iter()
                        .map(|t| t.get(win.0..=win.1).map_or(0.0, |s| s.iter().sum()))
                        .collect();
                    let row = |k: usize| -> &[f32] {
                        let (o, v) = &lists[k];
                        &v[o[i]..o[i + 1]]
                    };
                    let input = super::q1consist::Input {
                        class: row(0),
                        offset: row(1),
                        corr2d: row(2),
                        pred: &pred,
                        obs: &obs_peak,
                    };
                    if !input.lengths_agree() {
                        q1c_mismatch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    ext[n_ext..].copy_from_slice(&super::q1consist::values(&input, tol));
                }
                let ff = fragment_features(
                    &rows,
                    &al,
                    &obs,
                    p.cfg.bound_features.then_some(&peak),
                    apex_rt[i],
                    p.cfg.coelution_corr_threshold,
                    p.cfg.bound_features,
                    p.cfg.bound_peak_fraction,
                    p.cfg.bound_peak_grace,
                );
                {
                    let ms1_rows = ci
                        .map(|c| store.rows(&store.ms1, c, &names))
                        .unwrap_or_default();
                    let ms1_rows = match clip_window {
                        Some((lo, hi)) => clip_rows(&ms1_rows, lo[i], hi[i]),
                        None => ms1_rows,
                    };
                    let mut ev = evidence_from(&rows, al, obs, pred, peak, &ms1_rows, apex_rt[i]);
                    ev.rt_pred_cal = rt_cal[i];
                    ev.rt_lo = win_lo[i];
                    ev.rt_hi = win_hi[i];
                    ev.rt_w_global = w_global;
                    ev.rt_err = calibrated_rt_error(apex_rt[i], rt_cal[i]);
                    ev.gradient = gradient;
                    ev.precursor_mz = mz[i];
                    ev.charge = charge[i];
                    ev.seq_len = seq_len(i);
                    ev.n_matched = n_matched[i];
                    ev.n_predicted = n_pred[i];
                    ev.seed_score = *seed_score_map.get(&cid[i]).unwrap_or(&0.0);
                    ev.seed_identified = *seed_id_map.get(&cid[i]).unwrap_or(&0.0);
                    ev.apex_intensity = apex_int[i] as f64;
                    ev.ms1_mono = ms1_mono[i];
                    ev.ms1_iso1 = ms1_i1[i];
                    ev.ms1_iso2 = ms1_i2[i];
                    ev.ms1_isom1 = ms1_m1[i];
                    ev.ms1_precursor_features = p.cfg.ms1_precursor_features;
                    ev.frag_tol_ppm = eff_frag_tol;
                    ev.deconv_explained = deconv_expl[i] as f64;
                    ev.deconv_active = deconv_act[i] as f64;
                    ev.deconv_share = deconv_shr[i] as f64;
                    ev.deconv_max_collin = deconv_col[i] as f64;
                    ev.deconv_shadow = deconv_sha[i] as f64;
                    if im_on {
                        ev.apex_im = apex_im[i];
                        ev.apex_im_mad = apex_im_mad[i];
                        ev.ms1_apex_im = ms1_apex_im[i];
                        ev.im_pred_cal = im_cal[i];
                    }
                    // Truncating zip, exactly as the name/value zip in the assembly
                    // did: a family that returned fewer values leaves the tail at 0.0.
                    for (dst, v) in ext[..n_ext].iter_mut().zip(extended_values(&ev, im_fam)) {
                        *dst = v;
                    }
                }
                ff
            };

            let computing = Instant::now();
            let mut frag_feats: Vec<FragFeatures> = vec![FragFeatures::default(); rows_in_chunk];
            let mut ext_vals: Vec<f64> = vec![0.0; rows_in_chunk * n_buf];
            if n_buf > 0 {
                frag_feats
                    .par_iter_mut()
                    .zip(ext_vals.par_chunks_mut(n_buf))
                    .enumerate()
                    .for_each(|(r, (ff, ext))| *ff = per_psm(lo + r, ext));
            } else {
                frag_feats
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(r, ff)| *ff = per_psm(lo + r, &mut []));
            }
            timers.add(&timers.compute_ns, computing);

            let assembling = Instant::now();
            let mut m = ValueMatrix::new(cols_active.len(), rows_in_chunk);
            let mut prelim = vec![0.0f64; rows_in_chunk];
            let mut elu_lo = vec![0.0f64; rows_in_chunk];
            let mut elu_hi = vec![0.0f64; rows_in_chunk];
            // The rows are independent, so they are assembled in blocks of
            // ASSEMBLE_BLOCK_ROWS in parallel, each block writing its own rows of every
            // column: the same values in the same places as the row loop it replaces, which
            // took 20-31 s of one core per pass on a HYE diaPASEF run while the pass's pool
            // waited (per row: string parses, hash lookups and a scattered write per column).
            {
                type Block<'b> = (
                    usize,
                    Vec<&'b mut [f64]>,
                    &'b mut [f64],
                    &'b mut [f64],
                    &'b mut [f64],
                );
                let mut blocks: Vec<Block<'_>> = prelim
                    .chunks_mut(ASSEMBLE_BLOCK_ROWS)
                    .zip(elu_lo.chunks_mut(ASSEMBLE_BLOCK_ROWS))
                    .zip(elu_hi.chunks_mut(ASSEMBLE_BLOCK_ROWS))
                    .enumerate()
                    .map(|(k, ((p, l), h))| {
                        (
                            k * ASSEMBLE_BLOCK_ROWS,
                            Vec::with_capacity(m.cols.len()),
                            p,
                            l,
                            h,
                        )
                    })
                    .collect();
                for col in m.cols.iter_mut() {
                    for (blk, part) in blocks.iter_mut().zip(col.chunks_mut(ASSEMBLE_BLOCK_ROWS)) {
                        blk.1.push(part);
                    }
                }
                blocks.into_par_iter().for_each(|(r0, mut cs, pr, el, eh)| {
                    for rl in 0..pr.len() {
                        let r = r0 + rl;
                        let i = lo + r;
                        let ff = &frag_feats[r];
                        el[rl] = ff.elution_lo;
                        eh[rl] = ff.elution_hi;
                        let put = &mut |c: Option<usize>, v: f64| {
                            if let Some(c) = c {
                                cs[c][rl] = v;
                            }
                        };
                        let rt_err = calibrated_rt_error(apex_rt[i], rt_cal[i]);
                        // MS1 isotope features.
                        let neutral = mz[i] * charge[i] as f64 - charge[i] as f64 * PROTON;
                        let (iso_corr, isom1_ratio, log_mono, has_ms1) =
                            isotope_features(ms1_m1[i], ms1_mono[i], ms1_i1[i], ms1_i2[i], neutral);

                        put(ix.rt_error_abs, rt_err);
                        put(ix.rt_error_rel, rt_err / gradient);
                        put(ix.n_matched_fragments, n_matched[i] as f64);
                        put(ix.coelution_run, corun[i] as f64);
                        put(ix.log_apex_intensity, (1.0 + apex_int[i] as f64).ln());
                        put(ix.frag_corr, ff.frag_corr);
                        put(ix.frag_cosine, ff.frag_cosine);
                        put(ix.spectral_angle, ff.spectral_angle);
                        put(ix.coelution_mean, ff.coelution_mean);
                        put(ix.coelution_best, ff.coelution_best);
                        put(ix.n_coelution_above, ff.n_coelution_above);
                        put(ix.charge, charge[i] as f64);
                        put(ix.peptide_length, seq_len(i) as f64);
                        put(ix.n_proteins, protein_n[protein_id[i] as usize] as f64);
                        put(ix.library_norm_manhattan, ff.norm_manhattan);
                        put(ix.library_rmsd, ff.rmsd);
                        put(ix.xcorr_coelution, ff.xcorr_coelution);
                        put(ix.xcorr_shape, ff.xcorr_shape);
                        put(ix.sum_b_intensity, ff.sum_b);
                        put(ix.sum_y_intensity, ff.sum_y);
                        put(ix.diff_by_intensity, ff.sum_b - ff.sum_y);
                        put(ix.n_b_ions, ff.n_b);
                        put(ix.n_y_ions, ff.n_y);
                        put(ix.weighted_mass_error, ff.weighted_mass_error);
                        put(ix.mean_mass_error, ff.mean_mass_error);
                        put(ix.isotope_corr, iso_corr);
                        put(ix.ms1_isom1_ratio, isom1_ratio);
                        put(ix.log_mono_ms1, log_mono);
                        put(ix.has_ms1, has_ms1);
                        put(ix.log_sn, ff.log_sn);
                        put(ix.n_observations, ff.n_observations);
                        put(ix.base_width_rt, ff.base_width_rt);
                        put(ix.seed_score, *seed_score_map.get(&cid[i]).unwrap_or(&0.0));
                        put(
                            ix.seed_identified,
                            *seed_id_map.get(&cid[i]).unwrap_or(&0.0),
                        );
                        put(
                            ix.matched_fraction,
                            n_matched[i] as f64 / (n_pred[i].max(1) as f64),
                        );
                        put(ix.profile_cos, ff.profile_cos);
                        put(ix.ref_corr, ff.ref_corr);
                        put(ix.best_ref_corr, ff.best_ref_corr);
                        put(ix.low_frag_coel, ff.low_frag_coel);
                        put(ix.evidence, ff.evidence);
                        put(ix.contrast_min, ff.contrast_min);
                        put(ix.resid_corr, ff.resid_corr);
                        put(ix.coel_clean, ff.coel_clean);
                        put(ix.shadow_frac, ff.shadow_frac);
                        put(ix.peak_contested_frac, contested[i]);
                        put(ix.peak_contested_count_frac, contested_count[i]);
                        put(ix.peak_apportioned_frac, apportioned[i]);

                        // Extended battery (opt-in). Built once per PSM above and fanned
                        // out to the family modules; written here under the fixed
                        // registry-order columns.
                        if n_ext > 0 {
                            let row = &ext_vals[r * n_buf..r * n_buf + n_ext];
                            for (c, v) in ix.ext.iter().zip(row) {
                                put(*c, *v);
                            }
                        }

                        // Cross-charge corroboration features (whole-run reductions,
                        // indexed by row).
                        put(ix.n_charge_states, f_n_charge[i]);
                        put(ix.charge_multi_flag, f_charge_multi[i]);
                        put(ix.cross_charge_intensity_log, f_cross_charge_int[i]);
                        if let Some(ppm) = ms1_mono_ppm.get(i).copied() {
                            let [abs_ppm, signed_ppm, ms1_gauss] =
                                mass_accuracy::ms1_mass_err_values(ppm, prec_tol_ppm);
                            put(ix.precursor_mass_error_ppm_abs, abs_ppm);
                            put(ix.precursor_mass_error_ppm_signed, signed_ppm);
                            put(ix.ms1_mass_evidence_gauss, ms1_gauss);
                        }
                        // The families appended last, by name: value k under the k-th
                        // column its list names (none while a family is off).
                        for (cs_ix, vals) in [(&ix.q1f, &q1f_cols), (&q1s_ix, &q1s_cols)] {
                            for (c, col) in cs_ix.iter().zip(vals) {
                                put(*c, col[i]);
                            }
                        }
                        if n_q1c > 0 {
                            let q = &ext_vals[r * n_buf + n_ext..(r + 1) * n_buf];
                            for (c, v) in ix.q1c.iter().zip(q) {
                                put(*c, *v);
                            }
                        }

                        pr[rl] = n_matched[i] as f64 * (0.5 + ff.frag_corr.max(0.0))
                            + ff.coelution_mean.max(0.0)
                            + (1.0 + apex_int[i] as f64).ln() * 0.1
                            - rt_err / gradient;
                    }
                });
            }
            drop(frag_feats);
            // `ext_vals` and the matrix are both live for the whole assembly above, so the
            // stage's real high-water mark is not one matrix. Measure the three value-shaped
            // buffers that overlap rather than asserting a multiple of one of them: this
            // chunk's matrix, this chunk's extended buffer, and the PREVIOUS chunk's columns,
            // which the writer thread still owns until it has encoded them.
            let ext_bytes = crate::memlog::bytes_of(&ext_vals);
            drop(ext_vals);
            let matrix_bytes = m.payload_bytes();
            max_matrix_bytes = max_matrix_bytes.max(matrix_bytes);
            max_inflight_bytes = max_inflight_bytes.max(matrix_bytes + ext_bytes + in_writer);

            let strings = |ids: &[u32], vals: &[String]| -> Vec<String> {
                ids[lo..hi]
                    .iter()
                    .map(|&k| vals[k as usize].clone())
                    .collect()
            };
            let (label, pform, protein) = (
                strings(&label_id, &label_val),
                strings(&pform_id, &pform_val),
                strings(&protein_id, &protein_val),
            );
            // PIN first: it reads the same values the columns below move into Arrow.
            if let Some(w) = pin.as_mut() {
                w.write_chunk(
                    cols_active.len(),
                    &m,
                    &cid[lo..hi],
                    &label,
                    &pform,
                    &protein,
                    &mz[lo..hi],
                )?;
            }

            let mut cols: Vec<Col> = vec![
                Col::U32("candidate_id".into(), cid[lo..hi].to_vec()),
                Col::I32("peak_rank".into(), peak_rank[lo..hi].to_vec()),
                Col::Str("label".into(), label),
                Col::U32("base_peptide_id".into(), base[lo..hi].to_vec()),
                Col::Str("peptidoform".into(), pform),
                Col::Str("protein".into(), protein),
                Col::F64("apex_rt".into(), apex_rt[lo..hi].to_vec()),
                Col::F64("elution_lo".into(), elu_lo),
                Col::F64("elution_hi".into(), elu_hi),
                Col::F64("precursor_mz".into(), mz[lo..hi].to_vec()),
                Col::F64("prelim_score".into(), prelim),
            ];
            // Moved, not copied: the matrix is dropped once its columns are taken, and
            // copying every column is what made the matrix exist twice at this point. A
            // feature is stored narrowed, `v as f32`, the conversion every classifier applies
            // when it reads the value (`feature_stored_as_f64` has the few that stay f64), so
            // the column the writer receives is half the matrix column's bytes. The PIN
            // above was written from the f64 matrix, so its text does not change.
            //
            // The columns are independent, so they are narrowed on the pool; `collect` keeps
            // their order. Each column's width is decided here, on this thread, because a
            // test's v1 layout is a thread-local switch the pool's threads do not see.
            let taken: Vec<(Vec<f64>, bool)> = cols_active
                .iter()
                .enumerate()
                .map(|(c, name)| (m.take_column(c), writes_as_f64(name)))
                .collect();
            drop(m);
            let narrowed: Vec<(Col, usize)> = taken
                .into_par_iter()
                .zip(cols_active.par_iter())
                .map(|((v, wide), name)| {
                    if wide {
                        let b = crate::memlog::bytes_of(&v);
                        (Col::F64(name.clone(), v), b)
                    } else {
                        let v: Vec<f32> = v.into_iter().map(|x| x as f32).collect();
                        let b = crate::memlog::bytes_of(&v);
                        (Col::F32(name.clone(), v), b)
                    }
                })
                .collect();
            let mut sent_bytes = 0usize;
            for (col, b) in narrowed {
                sent_bytes += b;
                cols.push(col);
            }
            timers.add(&timers.assemble_ns, assembling);
            // The parquet encode is single-threaded and ran here, between one chunk's
            // computation and the next chunk's: the writer thread below takes it off the
            // critical path, the way the loader thread took the decode off it. The
            // channel is a rendezvous, so at most one chunk's columns wait behind the
            // one being written.
            let handing = Instant::now();
            let sent = wtx.send(Some(cols)).is_ok();
            timers.add(&timers.wait_writer_ns, handing);
            if !sent {
                // The writer failed; its error is the real one, so surface that.
                break;
            }
            // The send has returned, so the writer now owns this chunk's columns and holds
            // them while the next chunk is assembled: the matrix's f64 columns, moved, and
            // its narrowed f32 columns.
            in_writer = sent_bytes;
        }
        // The PIN is flushed BEFORE the commit marker, because `writer.close()` publishes
        // `features.parquet` over the previous good one and the PIN write is the last thing
        // that can still fail. The in-line version ran `pin.finish()` and then
        // `writer.close()`, so a PIN that failed at flush (a full disk, a lost permission on
        // `out_pin`) left the previous features table untouched. Moving `close` onto the
        // writer thread silently reversed that: the table was published and the stage then
        // errored, leaving a published features table with no matching PIN. Failing here
        // returns without sending the marker, so the writer drops unpublished exactly as it
        // does for any other error in this closure.
        if let Some(w) = pin.take() {
            pin_finish.apply(w)?;
        }
        // Commit only after every chunk went out AND the PIN is on disk; a `break` above
        // leaves this send failing, and the writer's own error is what `join` then returns.
        let _ = wtx.send(None);
        drop(wtx);
        wh.join()
            .map_err(|_| anyhow!("features: the parquet writer thread panicked"))?
    })?;
    let rows = written.rows;
    drop(extra_lease);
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
    // `in_flight_peak` is MEASURED, not a multiple of `largest_chunk`. The in-line write
    // this replaced held one matrix plus the `column(c).to_vec()` copy of it, so 2x was the
    // right figure for it; the writer thread holds no copy but does hold the previous
    // chunk's columns while this chunk is assembled, and the assembly also has the extended
    // buffer live (337 of 387 columns wide at Extended, so ~0.87x a matrix). The overlap
    // peaked near 2.9x a matrix, ABOVE the 2x it replaced -- the encode came off the
    // critical path at the cost of bytes, and the report says so rather than asserting the
    // old figure. Since the feature columns are stored as f32 the writer's copy is about
    // half a matrix, so the peak is nearer 2.4x. `max_inflight_bytes` covers only these
    // three buffers; the chromatogram store is reported separately above and the Arrow
    // encode's own buffers are the writer's.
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
/// 3-point smooth (matches the extract/DIA-NN kernel) for boundary finding.
fn smooth3(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    if n < 3 {
        return v.to_vec();
    }
    let mut o = v.to_vec();
    for i in 1..n - 1 {
        o[i] = 0.5 * v[i] + 0.25 * v[i - 1] + 0.25 * v[i + 1];
    }
    o[0] = 2.0 / 3.0 * v[0] + 1.0 / 3.0 * v[1];
    o[n - 1] = 2.0 / 3.0 * v[n - 1] + 1.0 / 3.0 * v[n - 2];
    o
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

// The peak-bounding knobs (`bound`, `frac`, `grace`) are passed through
// from the config as they always were; the alignment, the apex intensities and the shared
// peak window are the others.
//
// `shared` is the PSM's [`PeakTraces`] when the caller built one AND `bound` is set, which
// is exactly when this function's own peak window is that one: both walk the same profile
// with the same knobs (`peak_window`). Without `bound` it scores the whole extracted window
// and must not share.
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
    debug_assert!(
        bound || shared.is_none(),
        "the whole-window path must not share"
    );
    let mut f = FragFeatures::default();
    if al.axis_full.is_empty() {
        // No point on any trace: the window below would be `0..=0` of an empty axis.
        return f;
    }
    // Observed apex intensity per fragment (nearest scan to apex): `obs`, from
    // `apex_intensities`, the f64 widening of the value this loop used to find itself.
    let mut pred = Vec::with_capacity(rows.len());
    let mut mass_err = Vec::new();
    let mut mass_w = Vec::new();
    for (r, &best) in rows.iter().zip(obs) {
        pred.push(r.pred_int as f64);
        let pe = ppm_diff(r.frag_obs_mz, r.frag_mz).abs();
        mass_err.push(pe);
        mass_w.push(best);
        let is_b = r.frag_name.starts_with('b');
        if is_b {
            f.sum_b += best;
            f.n_b += 1.0;
        } else {
            f.sum_y += best;
            f.n_y += 1.0;
        }
    }
    f.frag_corr = pearson(obs, &pred);
    f.frag_cosine = cosine(obs, &pred);
    f.spectral_angle = spectral_angle(obs, &pred);

    // normalized manhattan + rmsd on sum-normalized vectors
    let (on, pn) = (normalize_sum(obs), normalize_sum(&pred));
    f.norm_manhattan = on.iter().zip(&pn).map(|(a, b)| (a - b).abs()).sum();
    let m = on.len().max(1) as f64;
    f.rmsd = (on
        .iter()
        .zip(&pn)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / m)
        .sqrt();

    // mass accuracy (intensity-weighted and unweighted mean |ppm|)
    let wsum: f64 = mass_w.iter().sum();
    f.weighted_mass_error = if wsum > 0.0 {
        mass_err
            .iter()
            .zip(&mass_w)
            .map(|(e, w)| e * w)
            .sum::<f64>()
            / wsum
    } else {
        0.0
    };
    f.mean_mass_error = if !mass_err.is_empty() {
        mass_err.iter().sum::<f64>() / mass_err.len() as f64
    } else {
        0.0
    };

    // Traces aligned on the union RT axis (built once per PSM by the caller), then
    // restricted to the elution PEAK so the trace-based features below are computed over
    // the peak, not the whole extracted RT window (which spans +/- w_rt and would dilute
    // co-elution/profile scores).
    let axis_full = &al.axis_full;
    let traces_full = &al.traces_full;
    // boundary on the smoothed summed top-3-predicted-fragment profile, around apex
    let (lo_i, hi_i) = match shared {
        Some(pk) => (pk.lo, pk.hi),
        None if bound => peak_window(axis_full, traces_full, &pred, apex_rt, frac, grace),
        None => (0, axis_full.len().saturating_sub(1)),
    };
    let axis: &[f32] = &axis_full[lo_i..=hi_i];
    let traces_owned: Vec<Vec<f64>>;
    let traces: &[Vec<f64>] = match shared {
        Some(pk) => &pk.traces,
        None => {
            traces_owned = traces_full
                .iter()
                .map(|t| t[lo_i..=hi_i].to_vec())
                .collect();
            &traces_owned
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
    let mut corrs = Vec::new();
    let mut lags = Vec::new();
    let mut shapes = Vec::new();
    if axis.len() >= 2 {
        if let Some(pk) = shared {
            // The PSM's pair statistics, computed by the same calls on the same traces.
            let st = &pk.stats;
            for a in 0..traces.len() {
                for b in (a + 1)..traces.len() {
                    corrs.push(st.corr(a, b));
                    let (lag, shape) = st.xcorr(a, b);
                    lags.push(lag.abs() as f64);
                    shapes.push(shape);
                }
            }
        } else {
            // Every pair's correlation from traces centred once (`pearson_pairs`,
            // bit-identical to `pearson` pair by pair), in the (a, b) order below.
            pearson_pairs(traces, &mut corrs);
            // Each trace's norm once, not once per pair it is in.
            let norms: Vec<f64> = traces.iter().map(|t| xcorr_norm(t)).collect();
            for a in 0..traces.len() {
                for b in (a + 1)..traces.len() {
                    let (lag, shape) =
                        best_xcorr_normed(&traces[a], &traces[b], 5, norms[a], norms[b]);
                    lags.push(lag.abs() as f64);
                    shapes.push(shape);
                }
            }
        }
    }
    f.coelution_mean = mean(&corrs);
    f.coelution_best = corrs.iter().cloned().fold(f64::MIN, f64::max).max(0.0);
    if corrs.is_empty() {
        f.coelution_best = 0.0;
    }
    f.n_coelution_above = corrs.iter().filter(|c| **c >= coel_thresh).count() as f64;
    f.xcorr_coelution = mean(&lags); // ideal 0
    f.xcorr_shape = mean(&shapes); // ideal 1

    // --- DIA-NN-style profile features (pCos / pTimeCorr / pResCorr analogs) ---
    // Reference elution profile = predicted-intensity-weighted sum of fragment XICs.
    if !traces.is_empty() && axis.len() >= 2 {
        let np = axis.len();
        // The shared window's reference profile is this one, term for term.
        let refp_owned: Vec<f64>;
        let refp: &[f64] = match shared {
            Some(pk) => &pk.ref_profile,
            None => {
                let mut r = vec![0.0f64; np];
                for (fi, tr) in traces.iter().enumerate() {
                    let w = pred[fi].max(0.0);
                    for k in 0..np {
                        r[k] += w * tr[k];
                    }
                }
                refp_owned = r;
                &refp_owned
            }
        };
        // pCos: at each scan, cosine(observed fragment vector, predicted vector),
        // weighted by reference-profile^2 (concentrates on the elution peak).
        let (mut num, mut den) = (0.0, 0.0);
        // One scratch vector for the whole scan loop; it used to be a fresh allocation
        // per scan, tens of millions of them over a run.
        let mut obs_k: Vec<f64> = Vec::with_capacity(traces.len());
        for k in 0..np {
            let w = refp[k] * refp[k];
            if w <= 0.0 {
                continue;
            }
            obs_k.clear();
            obs_k.extend(traces.iter().map(|tr| tr[k]));
            num += cosine(&obs_k, &pred) * w;
            den += w;
        }
        f.profile_cos = if den > 0.0 { num / den } else { 0.0 };
        // pTimeCorr: each fragment XIC correlated with the reference profile, which is
        // centred once for all of them (or read from the shared statistics, which made
        // the same calls).
        let rc: Vec<f64> = match shared {
            Some(pk) => pk.stats.ref_corr().to_vec(),
            None => {
                let refp_c = Centered::new(refp);
                traces
                    .iter()
                    .map(|tr| pearson_vs(tr, refp, &refp_c))
                    .collect()
            }
        };
        f.ref_corr = mean(&rc);
        f.best_ref_corr = rc.iter().cloned().fold(f64::MIN, f64::max).max(0.0);
        // pResCorr proxy: co-elution of the low-predicted-intensity fragments.
        // Real peptides show their minor fragments co-eluting; chimeras do not.
        let mut order: Vec<usize> = (0..pred.len()).collect();
        // `unwrap_or(Equal)`, matching the two other sorts of this same array in this file.
        // The bare `unwrap()` here panicked on a non-finite predicted intensity, inside a
        // rayon closure and after extract, so one NULL cell in a library discarded the most
        // expensive stage in the pipeline with a message that named neither the column nor
        // the row. Library load now rejects non-finite intensities, which is the real fix;
        // this keeps the three sorts consistent so the next reader does not have to work
        // out why one of them differed.
        order.sort_by(|&a, &b| pred[a].total_cmp(&pred[b]));
        let take = (order.len() / 2).max(1);
        let low: Vec<f64> = order.iter().take(take).map(|&i| rc[i]).collect();
        f.low_frag_coel = mean(&low);

        // --- DIA-NN interference-correction-style features ---
        // Evidence: summed fragment-vs-reference correlations (aggregate confidence).
        f.evidence = rc.iter().sum();
        // Contrast: each fragment vs the summed profile of the other fragments.
        let total: Vec<f64> = (0..np)
            .map(|k| traces.iter().map(|tr| tr[k]).sum::<f64>())
            .collect();
        let mut contrasts = Vec::with_capacity(traces.len());
        // Scratch reused across fragments; the per-fragment allocation it replaces was
        // one heap block per fragment per PSM.
        let mut others: Vec<f64> = Vec::with_capacity(np);
        for tr in traces {
            others.clear();
            others.extend((0..np).map(|k| total[k] - tr[k]));
            contrasts.push(pearson(tr, &others));
        }
        f.contrast_min = contrasts.iter().cloned().fold(f64::MAX, f64::min);
        // Empty contrasts fold to f64::MAX; treat "no contrast computed" as 0.0.
        if f.contrast_min == f64::MAX {
            f.contrast_min = 0.0;
        }
        // Interference capping (shadow removal): r_k = <f_k,ref>/<ref,ref>, cap at 1.5*r*ref.
        let rr: f64 = refp.iter().map(|x| x * x).sum::<f64>().max(1e-9);
        let mut cleaned: Vec<Vec<f64>> = Vec::with_capacity(traces.len());
        let mut residuals: Vec<Vec<f64>> = Vec::with_capacity(traces.len());
        let mut shadow_num = 0.0;
        let mut total_int = 0.0;
        for tr in traces {
            let rk: f64 = tr.iter().zip(refp).map(|(a, b)| a * b).sum::<f64>() / rr;
            let cl: Vec<f64> = (0..np)
                .map(|k| {
                    let cap = (1.5 * rk * refp[k]).max(0.0);
                    tr[k].min(cap)
                })
                .collect();
            let res: Vec<f64> = (0..np).map(|k| tr[k] - rk * refp[k]).collect();
            for k in 0..np {
                shadow_num += (tr[k] - (1.5 * rk * refp[k]).max(0.0)).max(0.0);
                total_int += tr[k];
            }
            cleaned.push(cl);
            residuals.push(res);
        }
        f.shadow_frac = if total_int > 0.0 {
            shadow_num / total_int
        } else {
            0.0
        };
        // co-elution of cleaned traces and correlation of residuals (shared interferent),
        // each a pair matrix over rows centred once, in the old (a, b) order.
        let mut clean_corrs = Vec::new();
        let mut res_corrs = Vec::new();
        pearson_pairs(&cleaned, &mut clean_corrs);
        pearson_pairs(&residuals, &mut res_corrs);
        f.coel_clean = mean(&clean_corrs);
        f.resid_corr = mean(&res_corrs);
    }

    // chromatographic log S/N: apex vs median trace point.
    let apex_val = obs.iter().cloned().fold(0.0, f64::max);
    let mut all_points: Vec<f64> = traces
        .iter()
        .flatten()
        .cloned()
        .filter(|v| *v > 0.0)
        .collect();
    let noise = if all_points.is_empty() {
        1.0
    } else {
        // One order statistic, by selection: bit-identical to indexing the sorted copy.
        let mid = all_points.len() / 2;
        order_stat(&mut all_points, mid).max(1.0)
    };
    f.log_sn = ((apex_val + 1.0) / (noise + 1.0)).ln();
    f
}

fn normalize_sum(v: &[f64]) -> Vec<f64> {
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        v.iter().map(|x| x / s).collect()
    } else {
        v.to_vec()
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
mod tests;
