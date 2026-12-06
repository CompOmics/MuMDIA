//! Typed configuration (docs/02_config_and_data_model.md).
//!
//! One serde structure with per-stage sections, `#[serde(default)]` on every
//! section, and `deny_unknown_fields` so misconfiguration fails loudly. Every
//! choice point is an enum backed by a strategy. [`Config::validate`] refuses, at
//! load, every value and combination the file alone shows to be out of range or
//! contradictory.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Strategy enums
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoyStrategy {
    /// Reverse the sequence keeping the C-terminal residue fixed. Documented,
    /// clean-room default for MVP (docs/14_build_test_deploy_gotchas.md). No
    /// borrowed map.
    #[default]
    Reverse,
    /// Deterministic seeded shuffle of the interior residues.
    Scramble,
    /// DIA-NN terminal-residue fragment m/z shift. Deferred: license-checked
    /// addition (docs/14_build_test_deploy_gotchas.md), not part of MVP.
    DiannShift,
    None,
}

/// Fragment-matcher backend for search-seed and extract (docs/06_predict_frag_index_matchers.md).
/// Default `Fragindex` (log-bin CSR matcher): on narrow-window DIA it is ~1.95x
/// faster in search-seed and ~1.26x in extract with essentially unchanged IDs
/// (HYE B_01: peptides -0.1%); `Bucketed` is the previous `Library::page_search`
/// path (retained for A/B and for the AIF full-range-window case, where the
/// predicate difference shifts IDs more).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatcherKind {
    Bucketed,
    #[default]
    Fragindex,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Enzyme {
    /// Trypsin/P: cut after K or R (including before P). Rule `K*,R*`.
    #[default]
    TrypsinP,
    /// Classic trypsin: cut after K or R but not before P. Rule `K*,R*,!*P`.
    Trypsin,
    /// Lys-C: cut after K. Rule `K*`.
    LysC,
    /// Lys-N: cut before K. Rule `*K`.
    LysN,
    /// Arg-C: cut after R, not before P. Rule `R*,!*P`.
    ArgC,
    /// Asp-N: cut before D. Rule `*D`.
    AspN,
    /// Glu-C: cut after E (bicarbonate buffer). Rule `E*`; `E*,D*` as a custom rule.
    GluC,
    /// Chymotrypsin, high specificity: cut after F, Y or W, not before P.
    /// Rule `F*,Y*,W*,!*P`.
    Chymotrypsin,
    /// Non-specific: every peptide bond (rule `**`). Peptides are enumerated by length
    /// (`digest.min_len..=digest.max_len`), so `digest.missed_cleavages` does not apply,
    /// and N-terminal Met excision adds nothing (every start position is enumerated).
    /// For immunopeptidomics and peptidomics; the search space grows with the length
    /// range, about one peptide per residue and length.
    NonSpecific,
    /// The rule in `digest.cleavage_rule` (residue pairs around the cut, `*` any, `!`
    /// never; the syntax of DIA-NN `--cut`), e.g. `K*,R*,D*,!*P`.
    Custom,
}

impl Enzyme {
    /// The configuration name (`trypsin_p`, ...), the key of `enzymes.json`.
    pub fn name(&self) -> &'static str {
        match self {
            Enzyme::TrypsinP => "trypsin_p",
            Enzyme::Trypsin => "trypsin",
            Enzyme::LysC => "lys_c",
            Enzyme::LysN => "lys_n",
            Enzyme::ArgC => "arg_c",
            Enzyme::AspN => "asp_n",
            Enzyme::GluC => "glu_c",
            Enzyme::Chymotrypsin => "chymotrypsin",
            Enzyme::NonSpecific => "non_specific",
            Enzyme::Custom => "custom",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationMethod {
    #[default]
    Loess,
    Linear,
    None,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureSet {
    /// MVP feature set (docs/10_features.md).
    #[default]
    Minimal,
    Rich,
    /// Minimal + Rich + the extended battery (DIA-NN / OpenSWATH / AlphaDIA /
    /// MS2Rescore / OktoberFest analogs + novel families) from the per-family
    /// modules in `stages/features/`. Superset, opt-in; the classifier picks the
    /// signal it can use (esp. under the nonlinear `Entrapment` rescorer).
    Extended,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RtPredictorKind {
    /// Native additive retention-coefficient model (no Python). MVP default so
    /// the engine runs with zero external runtime dependencies.
    #[default]
    Native,
    /// DeepLC Python sidecar (docs/13_sidecars.md).
    Deeplc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FragPredictorKind {
    /// Native heuristic intensity model (no Python). MVP default.
    #[default]
    Native,
    /// MS2PIP Python sidecar (docs/13_sidecars.md).
    Ms2pip,
    /// AlphaPeptDeep Python sidecar (`peptdeep_worker.py`, docs/13_sidecars.md).
    ///
    /// A transformer intensity model conditioned on collision energy and instrument,
    /// which MS2PIP is not. It supplies intensities for the same `(ion_type, ordinal,
    /// charge)` triples the engine already enumerates, so it changes the numbers on the
    /// fragments rather than which fragments exist: the engine generates b and y only
    /// (`mumdia_core::mass::IonType`), and AlphaPeptDeep's a/c/x/z and neutral-loss
    /// series have nowhere to go until that changes.
    ///
    /// Benchmark-gated. It is opt-in until there is entrapment plus a second
    /// acquisition, and a seed-PSM count alone does not promote it.
    Peptdeep,
}

/// Where a FASTA-built library's `predicted_im` (1/K0) comes from; see
/// [`PredictFragConfig::im_predictor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImPredictorKind {
    /// No ion-mobility prediction. The library has no `predicted_im` column and is the
    /// version-1 table.
    #[default]
    None,
    /// IM2Deep Python sidecar (`im2deep_worker.py`, docs/13_sidecars.md): one CCS per
    /// (peptidoform, charge) from the single-conformer model, converted to 1/K0 at the
    /// precursor m/z. A hard requirement: the run fails without an IM2Deep interpreter.
    Im2deep,
    /// `im2deep` when the run's spectra carry 1/K0 (a diaPASEF `.d`, `mumdia::instrument`)
    /// AND an IM2Deep interpreter resolves (`predict_frag.im2deep_python`, its environment
    /// variable or discovery), otherwise `none`, with a log line.
    Auto,
}

impl ImPredictorKind {
    /// Whether this is the default, which the canonical configuration omits.
    pub fn is_none(&self) -> bool {
        matches!(self, ImPredictorKind::None)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RescorerKind {
    /// Native semi-supervised linear rescorer + target-decoy q-values. MVP
    /// default (always available).
    #[default]
    NativeTda,
    /// Mokapot Python sidecar (docs/13_sidecars.md).
    Mokapot,
    /// PyTorch semi-supervised MLP sidecar (`nn_rescore_worker.py`): a nonlinear
    /// Percolator/mokapot-style rescorer (CV folds + iterative positive
    /// re-selection). On the E.coli benchmark it beats the linear mokapot model on
    /// the same PIN, and — being robust to an unfiltered pool — gains further when
    /// the extraction gate is opened. Same positional-CLI PIN contract as Mokapot;
    /// requires `rescore.python` to point at an interpreter with torch.
    NnTorch,
    /// Spike-in (entrapment) negative rescorer: treat foreign-proteome PSMs
    /// (identified by `entrapment_marker`) as real negatives, train a nonlinear
    /// GBM sidecar (out-of-fold by base peptide) or a native linear fallback,
    /// and report entrapment-calibrated q-values. The chimeric false matches
    /// that in-silico decoys under-model appear as real negatives here, so it
    /// closes the FDR-validity gap the decoy schemes cannot.
    Entrapment,
}

/// Fragment-peak apportionment when one observed MS2 peak matches the fragments
/// of several co-isolated, co-eluting candidates (near-universal in wide-window
/// DIA: ~98% of fragment m/z collide within tolerance). Decides how the peak's
/// intensity is shared, to stop a chimeric candidate borrowing a real peptide's
/// peak wholesale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeakClaim {
    /// Every matching candidate gets the full peak intensity (legacy default).
    #[default]
    None,
    /// Winner-take-all: only the candidate with the highest predicted intensity
    /// for its matching fragment gets the peak; the rest get nothing.
    WinnerPredictedIntensity,
    /// Soft apportionment: split the peak intensity across claimants in
    /// proportion to their predicted intensity for the matching fragment.
    Proportional,
    /// Presence-aware winner-take-all (two-pass): a first pass builds each
    /// candidate's per-scan elution profile (summed matched intensity); the peak
    /// then goes to the claimant most eluting at that scan (highest profile
    /// height, i.e. best corroborated by its OTHER fragments), not the one that
    /// merely predicts the brightest ion there.
    CoelutionWinner,
    /// Presence-aware soft apportionment (two-pass): split the peak across
    /// claimants in proportion to their per-scan elution-profile height.
    CoelutionProportional,
    /// Margin-gated co-elution winner (two-pass): winner-take-all ONLY when the
    /// top eluter's profile height dominates the runner-up by `peak_claim_margin`
    /// (else the peak stays shared among all claimants, as in `None`). Avoids
    /// stripping real peptides at ambiguous peaks where no candidate clearly owns
    /// the elution.
    CoelutionWinnerMargin,
    /// Multi-cue co-elution winner (two-pass, modular fragment-competition framework).
    /// The per-claimant competition weight is the elution profile height multiplied
    /// by the composable cues enabled in [`ClaimCues`] (sub-tolerance m/z proximity,
    /// RT prior, isotope coherence, MS1 precursor support, ...), each defaulting to
    /// 1.0 so this reduces to `CoelutionWinner` when no cue is enabled. Winner-take-all
    /// on the composite weight when `reassign` is set.
    CoelutionMultiCue,
    /// Spectrum-centric demix redistribution (two-pass, destructive). At each scan the
    /// co-isolated candidate x fragment design matrix is assembled and solved by
    /// non-negative least squares; each shared peak's intensity is then split among its
    /// claimants in proportion to `beta_c * D[peak,c]` (the joint deconvolution) instead
    /// of stripped winner-take-all. The smooth, principled destructive mode - the CHIMERYS
    /// coefficient split, made chromatographic and clean-room. Always redistributes; the
    /// demix FEATURES are the separate `emit_demix_features` path. Deterministic (sorted
    /// candidate columns, ridge NNLS).
    CoelutionDemix,
    /// Shadow-subtraction redistribution (two-pass, destructive, no solver). At each scan,
    /// each co-eluter's abundance is estimated from the channels it ALONE claims (its unique
    /// ions, `a_p = median y/D` over those); every candidate then keeps, at each of its
    /// channels, `max(0, y - sum_{p != c} a_p * D[peak,p])` - its intensity minus the
    /// interferers' estimated contributions. Unlike winner-take-all, several real co-eluters
    /// can both retain signal at a shared peak; unlike the NNLS demix it needs no solve, so
    /// it is cheap. A candidate with no unique ion cannot be estimated and contributes no
    /// subtraction. The gentle destructive mode. Deterministic; default off.
    CoelutionShadow,
}

/// Composable per-claimant weight cues for [`PeakClaim::CoelutionMultiCue`] (the
/// modular fragment-competition framework). Each cue is label-blind (reads only
/// observed/predicted m/z + intensity, RT, MS1) so target/decoy exchangeability is
/// preserved, and each defaults OFF (weight 1.0) so the composite weight reduces to
/// the plain elution-profile height. Enable cues incrementally and validate as
/// non-destructive features before any destructive/default use.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClaimCues {
    /// Sub-tolerance m/z proximity (S3): weight a claimant by
    /// `exp(-(ppm_err/sigma)^2)`, where `ppm_err` is the signed ppm offset of the
    /// observed peak from this claimant's predicted fragment m/z. Two collided
    /// fragments share a peak only because both fall within `frag_tol`, but the
    /// observed peak sits at the true owner's m/z; the sub-tolerance offset is a
    /// novel apportionment weight (engines use ppm only as a binary gate).
    pub mz_close: bool,
    /// Gaussian sigma (ppm) for the `mz_close` cue. Default 5 ppm.
    pub mz_close_sigma_ppm: f64,
    /// DeepLC retention-time prior (S3): weight a claimant by
    /// `exp(-(rt - rt_pred)^2 / 2 tau^2)`, where `rt_pred` is the candidate's
    /// calibrated predicted RT. A co-isolated interferent whose predicted RT is far
    /// from the current scan gets a low weight even if it briefly co-elutes, so a
    /// shared peak is apportioned toward the candidate the RT model actually places
    /// there. No-op where the predicted RT is unset (0).
    pub rt_prior: bool,
    /// Gaussian sigma (seconds) for the `rt_prior` cue. Default 30 s.
    pub rt_prior_tau_s: f64,
    /// MS1 precursor-envelope support (S4, cross-dimension): weight a claimant by
    /// whether its own precursor isotope envelope (mono + a plausible +1/mono ratio)
    /// is actually present in the nearest MS1 scan. A shift/reverse decoy has a
    /// well-defined precursor m/z but no real co-eluting MS1 precursor, so its support
    /// is noise, starving its MS2 claim via an orthogonal dimension that is nearly
    /// impossible to fake. No-op when no MS1 is provided. Down-weights (never zeroes)
    /// so a genuinely MS1-poor real peptide is not eliminated.
    pub ms1_support: bool,
    /// DESTRUCTIVE redistribution for `CoelutionMultiCue`. When true, the cue-weighted
    /// arbitration rewrites the extracted peak intensities (winner-take-all on the
    /// composite weight), instead of only emitting the apportioned/contested features.
    /// The competed evidence then feeds EVERY downstream feature (co-elution, spectral,
    /// mass-accuracy, ...), so this is the impactful form. Off by default; changes the
    /// search/FDR evidence, so it is entrapment-gated per CLAUDE.md.
    pub reassign: bool,
    /// Uniqueness-seeded EM apportionment (S2): number of fixed-point iterations that
    /// re-seed each candidate's per-scan elution profile from its APPORTIONED (not full)
    /// intensity before the final arbitration. The plain profile is built from full
    /// intensities, so a borrowing candidate's profile is inflated by the very peaks it
    /// borrows; re-seeding from the cue-weighted share removes that feedback, while
    /// uncontested (single-claimant) peaks contribute full intensity every iteration as
    /// an immovable anchor. 0 (default) disables EM (single-pass profile). Deterministic
    /// (fixed N); applies under `CoelutionMultiCue`.
    pub apportion_em_iters: u32,
}
impl Default for ClaimCues {
    fn default() -> Self {
        Self {
            mz_close: false,
            mz_close_sigma_ppm: 5.0,
            rt_prior: false,
            rt_prior_tau_s: 30.0,
            ms1_support: false,
            reassign: false,
            apportion_em_iters: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-stage config
// ---------------------------------------------------------------------------

fn t<T>() -> T
where
    T: Default,
{
    T::default()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecoyConfig {
    pub strategy: DecoyStrategy,
}
impl Default for DecoyConfig {
    fn default() -> Self {
        Self { strategy: t() }
    }
}

/// Vendor-format conversion, read by every subcommand that takes a spectra path
/// (`raw.rs`; docs/04_convert.md, "Vendor formats").
///
/// The engine reads two vendor formats natively: a timsTOF diaPASEF `.d`, always, and a
/// Thermo `.raw` under `thermo_native`, only in an engine built with the `thermo` feature.
/// Otherwise `mzdata` is pinned to its pure-Rust `mzml` + `miniz_oxide` features so the
/// build needs no vendor SDK, C++ or .NET toolchain, which its vendor readers would
/// reintroduce. Every other vendor file is therefore converted to mzML first by an
/// external converter run as a child process, in the same way the Python sidecars are:
/// ThermoRawFileParser for Thermo `.raw`, ProteoWizard `msconvert` for everything else
/// and as the Thermo fallback.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConvertConfig {
    /// Path to the ThermoRawFileParser executable, or `"auto"` to search.
    ///
    /// `"auto"` looks at `MUMDIA_THERMO_PARSER`, then beside the engine binary,
    /// then on `PATH`. Empty means the same as `"auto"`; a real path is used
    /// verbatim and its absence is an error rather than a silent fallback, because
    /// a fallback would convert with a different program than the one asked for and
    /// vendor conversion is not reproducible across converters.
    pub thermo_raw_parser: String,
    /// Read a Thermo `.raw` directly instead of converting it to mzML first: through mzdata
    /// and Thermo's RawFileReader, with the vendor centroiding ThermoRawFileParser also
    /// uses. No mzML is written. Needs an engine built with the `thermo` feature and a
    /// .NET 8 runtime on the machine, and is subject to Thermo's RawFileReader licence.
    /// Off by default (benchmark-gated, docs/04_convert.md, "Native Thermo reading").
    #[serde(skip_serializing_if = "is_false")]
    pub thermo_native: bool,
    /// Path to ProteoWizard `msconvert`, or `"auto"` to search.
    ///
    /// Used for every vendor format except Thermo, which prefers
    /// ThermoRawFileParser: Bruker `.d`, SCIEX `.wiff`, Agilent `.d` and Waters
    /// `.raw`. It is also the Thermo fallback when no ThermoRawFileParser is found.
    ///
    /// `"auto"` searches `MUMDIA_MSCONVERT`, beside the engine binary, the
    /// version-stamped ProteoWizard directories under Program Files on Windows
    /// (newest first), then `PATH`.
    ///
    /// MuMDIA never ships or downloads ProteoWizard. Its vendor readers bundle the
    /// instrument vendors' own libraries under the vendors' licence terms, which the
    /// user accepts when obtaining it, and automating that acceptance is not
    /// MuMDIA's to do.
    pub msconvert: String,
    /// Extra arguments appended to every `msconvert` invocation.
    ///
    /// An escape hatch, not a tuning surface. The per-vendor defaults already
    /// request indexed 64-bit zlib mzML, vendor peak picking where it exists, and
    /// `--combineIonMobilitySpectra` for Bruker. Use this for something the defaults
    /// cannot express, such as an `--filter` that trims an acquisition. Arguments
    /// are passed through verbatim and are not validated.
    pub msconvert_args: Vec<String>,
    /// Reuse an mzML that already sits beside the `.raw` and is newer than it.
    ///
    /// On by default: conversion is minutes per file and its output is
    /// deterministic given the same converter, so re-running a search should not
    /// pay for it twice. Turn it off when the neighbouring mzML may have come from
    /// a different converter or a different `.raw` of the same name.
    pub reuse_converted: bool,
    /// Keep the mzML converted from a vendor input beside it. On by default.
    ///
    /// `false` deletes each converted mzML as soon as its spectra (`<run>/spectra/`) are
    /// written and its input hash is taken: nothing reads it after that, and on a six-run
    /// Astral experiment the six mzML were larger than the whole output directory. A later
    /// search of the same vendor file converts it again instead of reusing it
    /// (`reuse_converted`). An mzML given as the input is never deleted. On Thermo input
    /// `thermo_native` writes no mzML at all. Not part of the canonical configuration: it
    /// changes which files stay, not what any stage computes.
    #[serde(skip_serializing)]
    pub keep_converted_mzml: bool,
    /// How many vendor files `run` and `run-experiment` convert to mzML at once. Default 4.
    ///
    /// Every vendor input is converted before the first run starts, and the conversions
    /// used to run one after another, so an experiment of N `.raw` files paid N converter
    /// runs of several minutes each on the critical path. Each conversion is a separate
    /// child process writing its own destination under its own lock, and its output does
    /// not depend on what else runs beside it, so running them concurrently changes the
    /// wall time only. The bound is there because a converter reads a multi-GB file and
    /// writes a larger one: more at once than the disk can feed is slower, not faster.
    /// `1` converts one at a time, as before. Only the first conversion of an input pays
    /// this at all; `reuse_converted` skips the rest. Not measured at scale.
    pub parallel_conversions: usize,
    /// Native diaPASEF reader (`stages::convert::tdf`): m/z merge tolerance in ppm between
    /// neighbouring TOF points of one centroid (single linkage). Default 10.
    ///
    /// Read only for a timsTOF `.d` whose frames are diaPASEF, which `convert` reads
    /// natively; every other input ignores the `tdf_*` keys. Each `tdf_*` key is omitted
    /// from the canonical configuration at its default, so it changes no config hash.
    #[serde(skip_serializing_if = "is_default_tdf_mz_ppm")]
    pub tdf_mz_ppm: f64,
    /// Native diaPASEF reader: a gap of more than this many TIMS scans without signal
    /// splits one m/z trace into separate centroids. Default 30. Provisional: it rests on a
    /// peak census of one run and the seed plateau, not on an end-to-end sweep.
    #[serde(skip_serializing_if = "is_default_tdf_im_gap_scans")]
    pub tdf_im_gap_scans: u32,
    /// Native diaPASEF reader: a centroid built from fewer raw TOF x scan points than this
    /// is dropped. Default `"auto"` (below): 1 or 2 per search. 1 keeps every centroid,
    /// including those of a single ion event, which at low load is most of the real fragment
    /// signal (the default of the 0.16.0 release candidates; 2 in 0.14.0 and 0.15.1).
    ///
    /// With the support gate kept (`extract.gate_support_min` 0.845 on 1/K0 spectra),
    /// 1 measured against 2, three NN seeds, precursors per run at
    /// `run_psm_q` 1%: 200 pg HeLa 1,847 -> 5,418, 250 pg 5-min Ultra 4,775 -> 8,828, 1 ng
    /// 7,154 -> 16,279, ProteoBench HYE 90,702 -> 91,826; E. coli entrapment 16,139 -> 16,333
    /// real precursors at an FDP of 0.43-0.47% against 0.41-0.42%; process-tree peaks within
    /// 19 GB on the low-input sets and 66 GB against 36 on ProteoBench HYE (docs/35_diapasef.md
    /// section 11, "Low input"). 1 with `extract.gate_support_min` 0, as in 0.15.0, is the
    /// low-input opt-in: more precursors again, but 10 of 52 timsTOF diaPASEF benchmark jobs
    /// that 0.14.0 ran failed on memory under it. 2 restores 0.15.1. Measured
    /// for that opt-in with the diaPASEF recipe (`extract.gate_min_score` 0.6,
    /// `presence_min_coelution` 1, no support gate), three NN seeds, precursors per run at
    /// `run_psm_q` 1% against 2: 200 pg HeLa 3,422 -> 7,689, 1 ng 12,542 -> 19,270, 250 pg
    /// Ultra 6,912 -> 9,544, 50 ng 5-min Ultra 2 35,710 -> 35,346; E. coli entrapment FDP 0.97%
    /// (0.83-1.12%); 0 IDs in three blank runs. The other-species share rose on the 250 pg
    /// Ultra set only (1.17% -> 1.40%) and fell elsewhere. The earlier -17% for 1 (docs/35
    /// section 12) was measured under the 0.845 support gate and without the recipe's presence
    /// rule.
    ///
    /// `"auto"` (the default, also written `0`) chooses 1 or 2 per
    /// search from the MS2 load of its runs ([`TDF_MIN_POINTS_AUTO`]): `run` and
    /// `run-experiment` decode a sample of each diaPASEF run's MS2 frames before the
    /// configuration is hashed and keep single ion events (1) on low-load runs, where they are
    /// most of the fragment signal, and drop them (2) on high-load runs, where they cost
    /// memory and wall for few identifications, and in a search space of more than 100 M
    /// library precursors, a non-specific digest (immunopeptidomics) or a semi-specific one,
    /// where they cost the
    /// seed its anchors. One value for every run of an experiment;
    /// the measure, threshold and choice are logged and recorded in the manifest
    /// (`tdf_min_points_auto`), and the resolved value is what the configuration hashes and
    /// the spectra reports record (docs/35_diapasef.md, "Automatic centroid floor").
    #[serde(
        deserialize_with = "de_tdf_min_points",
        skip_serializing_if = "is_default_tdf_min_points"
    )]
    pub tdf_min_points: u32,
    /// Native diaPASEF reader: split each m/z x mobility cluster at the valleys of its
    /// m/z profile. A local minimum of the smoothed profile is a cut when it is below this
    /// fraction of the smaller of the two humps beside it, so one ion stays one centroid and
    /// two neighbouring ions become two. Must be in [0, 1); 0 (default) is off and leaves
    /// the centroids unchanged. Benchmark-gated (docs/35_diapasef.md).
    #[serde(skip_serializing_if = "is_default_tdf_mz_valley")]
    pub tdf_mz_valley: f64,
    /// Native diaPASEF reader: half-width in ppm of the triangular smoothing applied to the
    /// m/z profile before `tdf_mz_valley` looks for valleys; 0 is no smoothing. Default 8.
    /// Unused while `tdf_mz_valley` is 0.
    #[serde(skip_serializing_if = "is_default_tdf_mz_smooth_ppm")]
    pub tdf_mz_smooth_ppm: f64,
    /// Native diaPASEF reader: split each cluster (after the m/z valley split, when that is
    /// on) at the valleys of its mobility profile, the summed intensity per TIMS scan after
    /// a triangular smoothing of half-width `tdf_im_smooth_scans`. Separates ions of one m/z
    /// whose mobility profiles touch without a `tdf_im_gap_scans` gap. Must be in [0, 1);
    /// 0 (default) is off and leaves the centroids unchanged. Benchmark-gated.
    #[serde(skip_serializing_if = "is_default_tdf_im_valley")]
    pub tdf_im_valley: f64,
    /// Native diaPASEF reader: half-width in TIMS scans of the mobility profile smoothing
    /// used by `tdf_im_valley`; 0 is no smoothing. Default 8. Unused while `tdf_im_valley`
    /// is 0.
    #[serde(skip_serializing_if = "is_default_tdf_im_smooth_scans")]
    pub tdf_im_smooth_scans: f64,
    /// Native diaPASEF reader: remove MS1 noise before centroiding, with the method and
    /// default MS1 settings of dnoise (Garrett, Diedrich and Yates, bioRxiv 2026,
    /// doi:10.64898/2026.08.27.747603): keep only MS1 points on runs of at least 5 occupied
    /// mobility scans (TOF neighbourhood +/- 3, gaps of up to 2 scans bridged, two passes),
    /// drop features no diaPASEF window reaches (windows padded by 3 Th and 0.015 1/K0), and
    /// drop the weak m/z halo of bright ions. Retrace applies the same filter to the raw MS1
    /// frames it holds, so both read the same MS1 events. MS/MS spectra are never filtered.
    /// Only the native diaPASEF reader reads it. Default false (true from 2026-10-17 to
    /// 0.15.1): part of the diaPASEF default, with `extract.prec_tol_ppm` 10 on 1/K0 spectra
    /// and the second pass without the support gate (docs/35_diapasef.md section 16). With
    /// the filter's 3 ppm MS1 tolerance it kept 8.7% of the MS1 points at identical
    /// identifications on the six ProteoBench HYE diaPASEF runs. Off with 10 ppm, against on
    /// with 3 ppm (measured together, not apart), three NN seeds, precursors per run at
    /// `run_psm_q` 1%: 200 pg HeLa 7,262 -> 8,680, ProteoBench HYE 96,356 -> 98,306; E. coli
    /// entrapment 16,415 real precursors at an FDP of 0.41%.
    /// `true` restores the filtered MS1.
    #[serde(skip_serializing_if = "is_false")]
    pub tdf_ms1_denoise: bool,
    /// Half-width in m/z of the quadrupole isolation window, for MS2 spectra that name an
    /// isolation window target but no lower or upper offset (docs/04_convert.md, "SCIEX ZT
    /// Scan DIA").
    ///
    /// Set, each such spectrum is read as the window `[target - h, target + h]`, computed in
    /// the same f32 arithmetic the mzML reader applies to explicit offsets, so a file with
    /// offsets of `h` and the same file without them read with `h` give the same windows.
    /// The case it is for is SCIEX ZT Scan DIA (scanning-quadrupole DIA) as the SCIEX MS
    /// Data Converter writes it: every Q1 bin of a cycle is a spectrum carrying only its
    /// target, and `h` is half of the method's Q1 window (1.9 for a 3.8 m/z window). On a
    /// ZenoTOF 8600 K562 run, 1.5, 1.9 and 2.3 were equal within one-seed noise. Spectra
    /// that carry offsets keep them. Must be finite and > 0.
    ///
    /// Unset (`null` or `"auto"`, the default since 0.12.0) it is automatic: `run`,
    /// `run-experiment` and `convert` read a file whose isolation census calls it a scanning
    /// quadrupole (SCIEX ZT Scan DIA) with the half-width the census suggests (2.5 steps of
    /// the sweep, rounded to 0.05 m/z: 1.9 for the K562 method), and refuse any other file
    /// whose spectra name differing targets and no offsets, as before, because the m/z range
    /// each one isolated is unknown. Omitted from the canonical configuration while unset,
    /// so a search of any other file keeps its config hash; the resolved value is part of it,
    /// and recorded in the spectra reports (`params.isolation_half_width`).
    #[serde(
        deserialize_with = "de_half_width",
        skip_serializing_if = "Option::is_none"
    )]
    pub isolation_half_width: Option<f64>,
}
impl Default for ConvertConfig {
    fn default() -> Self {
        Self {
            thermo_raw_parser: "auto".to_string(),
            thermo_native: false,
            msconvert: "auto".to_string(),
            msconvert_args: Vec::new(),
            reuse_converted: true,
            keep_converted_mzml: true,
            parallel_conversions: 4,
            tdf_mz_ppm: 10.0,
            tdf_im_gap_scans: 30,
            tdf_min_points: 0, // TDF_MIN_POINTS_AUTO; a literal for the config reference
            tdf_mz_valley: 0.0,
            tdf_mz_smooth_ppm: 8.0,
            tdf_im_valley: 0.0,
            tdf_im_smooth_scans: 8.0,
            tdf_ms1_denoise: false,
            isolation_half_width: None,
        }
    }
}

/// An m/z limit pair (`<what>_min`, `<what>_max`, either unset): each one set must be finite
/// and positive, and with both set the lower must lie below the upper.
fn check_mz_limits(what: &str, lo: Option<f64>, hi: Option<f64>) -> Result<(), String> {
    for (end, v) in [("min", lo), ("max", hi)] {
        if let Some(v) = v {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!(
                    "{what}_{end} must be a finite, positive m/z (got {v})"
                ));
            }
        }
    }
    if let (Some(lo), Some(hi)) = (lo, hi) {
        if lo >= hi {
            return Err(format!(
                "{what}_min must be below {what}_max (got {lo} and {hi}); the range is \
                 inclusive at both ends and would keep nothing"
            ));
        }
    }
    Ok(())
}

// The `rt_im_train` ion-mobility keys at their defaults, which the canonical configuration
// omits.
fn is_default_im_min_anchors_per_charge(v: &usize) -> bool {
    *v == RtImTrainConfig::default().im_min_anchors_per_charge
}
fn is_default_p_im(v: &f64) -> bool {
    *v == RtImTrainConfig::default().p_im
}
fn is_default_im_window_multiplier(v: &f64) -> bool {
    *v == RtImTrainConfig::default().im_window_multiplier
}
fn is_default_im_window_min(v: &f64) -> bool {
    *v == RtImTrainConfig::default().im_window_min
}
fn is_default_im_window_sizing(v: &ImWindowSizing) -> bool {
    *v == ImWindowSizing::default()
}
fn is_default_im_window_sizing_q(v: &f64) -> bool {
    *v == RtImTrainConfig::default().im_window_sizing_q
}
fn is_default_fallback_rt_gradient_fraction(v: &f64) -> bool {
    *v == RtImTrainConfig::default().fallback_rt_gradient_fraction
}
fn is_default_fallback_im_window(v: &f64) -> bool {
    *v == RtImTrainConfig::default().fallback_im_window
}

/// What `rt-im-train` gives a run the seed left without a calibration
/// (`rt_im_train.fallback_windows`, docs/08_rt_im_train.md section 4i).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackWindows {
    /// `library` on a run whose spectra carry per-peak 1/K0 (its seed records `observed_im`),
    /// `unbounded` otherwise, so a run without 1/K0 is unchanged. The default.
    #[default]
    Auto,
    /// Fewer than two RT anchors: every candidate is searched over the whole gradient; no
    /// 1/K0 calibration: no 1/K0 window. The behaviour before the key existed.
    Unbounded,
    /// Bounded windows from the library: its iRT mapped onto the run's gradient, and on a
    /// run with 1/K0 its predicted 1/K0, each with a fixed half-width.
    Library,
    /// Fail the run at `rt-im-train` instead of searching it over the whole gradient.
    Refuse,
}

impl FallbackWindows {
    /// The default, omitted from the canonical configuration.
    pub fn is_auto(&self) -> bool {
        matches!(self, FallbackWindows::Auto)
    }

    /// The value a run uses: `auto` is `library` on spectra with 1/K0, `unbounded` without.
    pub fn resolve(self, has_im: bool) -> FallbackWindows {
        match self {
            FallbackWindows::Auto if has_im => FallbackWindows::Library,
            FallbackWindows::Auto => FallbackWindows::Unbounded,
            v => v,
        }
    }

    /// The name the configuration spells it with.
    pub fn as_str(self) -> &'static str {
        match self {
            FallbackWindows::Auto => "auto",
            FallbackWindows::Unbounded => "unbounded",
            FallbackWindows::Library => "library",
            FallbackWindows::Refuse => "refuse",
        }
    }
}

/// How `rt-im-train` sizes the ion-mobility half-window `w_im`
/// (`rt_im_train.im_window_sizing`, docs/08_rt_im_train.md "Ion-mobility calibration").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImWindowSizing {
    /// The `p_im` percentile of the held-out confident seed anchors' residuals. The default
    /// until 2026-10-22.
    Anchors,
    /// The `p_im` percentile of the TRUE-hit residuals among every seed PSM up to
    /// `im_window_sizing_q`, targets and decoys: the cumulative count of targets minus that
    /// of decoys within a residual, over targets minus decoys, is the true hits' residual
    /// distribution, because a false target is distributed as a decoy. The seed search
    /// matches peaks without a 1/K0 window, so these residuals are not truncated by one, and
    /// a run whose confident anchors are only its best-predicted peptides (few anchors, an
    /// unusual peptide class) gets the window its identifiable population needs. Never
    /// below the anchors' value; the anchors' value when targets minus decoys are fewer
    /// than 100. The search-seed stage then records `observed_im` for every PSM up to the
    /// cut instead of only the confident targets. Targets and decoys are windowed alike.
    /// The default since 2026-10-22; without 1/K0 in the spectra it does nothing.
    #[default]
    SeedDecoyCorrected,
}

// The `convert.tdf_*` keys at their defaults, which the canonical configuration omits.
fn is_default_tdf_mz_ppm(v: &f64) -> bool {
    *v == ConvertConfig::default().tdf_mz_ppm
}
fn is_default_tdf_im_gap_scans(v: &u32) -> bool {
    *v == ConvertConfig::default().tdf_im_gap_scans
}
// The default is `"auto"`, which a search resolves before hashing; resolved to 1 it hashes as
// 1 did when 1 was the default, so a search that keeps single ion events keeps its hash.
fn is_default_tdf_min_points(v: &u32) -> bool {
    *v == TDF_MIN_POINTS_AUTO || *v == 1
}

/// `convert.tdf_min_points = "auto"`, as stored: chosen per search from the MS2 load of its
/// runs (`mumdia::stages::convert::resolve_tdf_min_points`).
pub const TDF_MIN_POINTS_AUTO: u32 = 0;

/// `convert.tdf_min_points`: a number of raw points, or `"auto"`, which is stored as `0`
/// (as `extract.apex_count_window` is, so the canonical configuration stays numeric).
fn de_tdf_min_points<'de, D>(d: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Points {
        N(u32),
        Word(String),
    }
    match Points::deserialize(d)? {
        Points::N(n) => Ok(n),
        Points::Word(w) if w.trim().eq_ignore_ascii_case("auto") => Ok(TDF_MIN_POINTS_AUTO),
        Points::Word(w) => Err(serde::de::Error::custom(format!(
            "convert.tdf_min_points must be a number of raw points or \"auto\" (got \"{w}\")"
        ))),
    }
}
fn is_default_tdf_mz_valley(v: &f64) -> bool {
    *v == ConvertConfig::default().tdf_mz_valley
}
fn is_default_tdf_mz_smooth_ppm(v: &f64) -> bool {
    *v == ConvertConfig::default().tdf_mz_smooth_ppm
}
fn is_default_tdf_im_valley(v: &f64) -> bool {
    *v == ConvertConfig::default().tdf_im_valley
}
fn is_default_tdf_im_smooth_scans(v: &f64) -> bool {
    *v == ConvertConfig::default().tdf_im_smooth_scans
}

/// Sequence-tag prescan (`mumdia prescan`). Prunes modification-bearing candidates that have no
/// anchored tag support in a given run, before the per-run library is assembled.
///
/// The screen is deliberately blind to target/decoy label: tags are emitted in both orientations
/// and a reverse decoy preserves composition and precursor m/z, so a decoy survives exactly when
/// its target does. That keeps exchangeability, and therefore downstream FDR, intact.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrescanConfig {
    /// Peak-delta match tolerance in Da. Permissive on purpose: a false tag only fails to prune,
    /// while a missed tag discards a real candidate with no way to recover it downstream.
    pub tol_da: f64,
    /// Widen each candidate's RT window by this many seconds before binning. The window comes
    /// from a calibration fitted on a different run, and `cal.json` residuals are in-sample and
    /// roughly 3x optimistic, so size this from out-of-sample RT error, not from the reported fit.
    pub rt_slack_s: f64,
    /// RT bin width for the observed-tag index.
    pub rt_bin_s: f64,
    /// Most intense peaks per MS2 used to build tags (0 = all). This bounds the O(peaks^2) delta
    /// search and is NOT destructive: it only affects tag construction, never the spectra artifact
    /// that extraction later reads.
    pub top_peaks: usize,
    /// Residue:UniModName entries that may appear in a screened peptidoform, e.g. `C:Carbamidomethyl`.
    /// A peptidoform carrying anything outside this set plus `anchor_mods` is dropped rather than
    /// screened on a partially understood sequence.
    pub mods: Vec<String>,
    /// Residue:UniModName entries the screen anchors ON. Only trimers covering one of these
    /// positions count as evidence, so backbone signal cannot keep a modified hypothesis alive.
    pub anchor_mods: Vec<String>,
    /// Screen EVERY candidate on every trimer of its sequence, modified or not, instead of only
    /// the modification-bearing candidates on their anchored trimers. This turns the prescan
    /// from a modform pruner into a per-run library pruner for a search space that is large
    /// on its own, such as a predicted immunopeptidomics library of 10^8 precursors, where a
    /// run supports only a small fraction of the enumeration. The screen stays label-blind
    /// (both orientations of every trimer; a reverse decoy's tag set is its target's), so it
    /// remains a compute reduction and never a discriminator. `anchor_mods` may be empty when
    /// this is set. Default off: the anchored screen is the measured one.
    pub anchor_all: bool,
}
impl Default for PrescanConfig {
    fn default() -> Self {
        Self {
            tol_da: 0.005,
            rt_slack_s: 150.0,
            rt_bin_s: 25.0,
            top_peaks: 150,
            mods: vec!["C:Carbamidomethyl".to_string(), "M:Oxidation".to_string()],
            anchor_mods: Vec::new(),
            anchor_all: false,
        }
    }
}

/// Calibration presets of the fragment-rarity prescreen (`prescreen.preset`). Each names a
/// calibration rejection target, the share of the calibration half's scores at or below the
/// cutoff. Measured on six Astral HYE runs (exploratory screening on sampled candidates,
/// tagbench PHASE10): reduction / reference retention / weak-reference retention 50.29% /
/// 99.70% / 99.24% (sensitive), 52.28% / 99.66% / 99.20% (balanced), 74.62% / 96.94% /
/// 94.22% (stringent), 90.30% / 90.58% / 82.67% (aggressive). A target does not guarantee the
/// same reduction on another run or library; the report records the measured one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrescreenPreset {
    /// Target 0.52.
    Sensitive,
    /// Target 0.54.
    #[default]
    Balanced,
    /// Target 0.75.
    Stringent,
    /// Target 0.90.
    Aggressive,
    /// Use `prescreen.target`.
    Custom,
}

impl PrescreenPreset {
    /// The calibration rejection target this preset names; `None` for `Custom`.
    pub fn target(self) -> Option<f64> {
        match self {
            PrescreenPreset::Sensitive => Some(0.52),
            PrescreenPreset::Balanced => Some(0.54),
            PrescreenPreset::Stringent => Some(0.75),
            PrescreenPreset::Aggressive => Some(0.90),
            PrescreenPreset::Custom => None,
        }
    }
}

/// Which candidates the prescreen filters (`prescreen.scope`). Candidates outside the scope
/// pass through unscored, and the cutoff is calibrated within the scope only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrescreenScope {
    /// Every candidate form.
    #[default]
    All,
    /// Only forms carrying the modifications in `prescreen.scope_mods` (`scope_match` says
    /// whether any or all of them).
    Modified,
}

/// How several `prescreen.scope_mods` combine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrescreenScopeMatch {
    /// A form is in scope when it carries at least one of the listed modifications.
    #[default]
    Any,
    /// A form is in scope only when it carries every listed modification.
    All,
}

/// Database-free tag discovery used by the tag prefilter.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrescreenTagsConfig {
    /// Neutral residue-mass tolerance of a tag edge (Da); `edge_tol_da / z` in m/z.
    pub edge_tol_da: f64,
    /// Highest fragment charge of a tag edge: 1 or 2, the charges a tag key holds.
    pub max_charge: i32,
    /// Variable states added to the chemistry configuration's alphabet, `RESIDUE:Name`.
    pub extra_mods: Vec<String>,
}
impl Default for PrescreenTagsConfig {
    fn default() -> Self {
        Self {
            edge_tol_da: 0.005,
            max_charge: 2,
            extra_mods: Vec::new(),
        }
    }
}

/// Fragment-rarity candidate prescreen (`mumdia prescreen`, and `run`/`run-experiment` when
/// `enabled`). Each candidate is scored on the spectra of its own isolation window inside its
/// calibrated RT bounds: its b/y fragments at charges `1..=min(max_frag_charge, z)`, in both the
/// forward and the fully reversed sequence, are matched to the observed peaks within
/// `frag_tol_da`; each matched peak counts once, weighted by `-ln p`, where `p` is the share of
/// that window's spectra with a peak within +/-0.01 Da of it (0.01 Da bins, spectrum-only,
/// no identifications), and by `low_mz_weight` below `low_mz_threshold`; the sum is divided by
/// the square root of the peptide length; the candidate's score is the maximum over its
/// eligible spectra. A cutoff is the `target` quantile ("higher" method) of the scores of a
/// seeded calibration half of the in-scope candidates, labels never used; a candidate is kept
/// when its score exceeds it. Targets and decoys are scored by the identical rule, each on its
/// own sequence, m/z and RT window. Default off.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrescreenConfig {
    /// Run the prescreen inside `run` / `run-experiment`, between rt-im-train and extract, and
    /// extract only its survivors. Default false.
    pub enabled: bool,
    /// Calibration preset; `custom` takes `target`.
    pub preset: PrescreenPreset,
    /// Calibration rejection target in (0, 1) when `preset = "custom"`.
    pub target: f64,
    /// Seed of the calibration/reporting split.
    pub seed: u64,
    /// Fewer in-scope calibration candidates than this bypasses the filter (everything kept),
    /// with the reason in the report.
    pub min_calibration: usize,
    pub scope: PrescreenScope,
    /// `RESIDUE:UniModName` entries defining `scope = "modified"`, e.g. `M:Oxidation`.
    pub scope_mods: Vec<String>,
    pub scope_match: PrescreenScopeMatch,
    /// Candidate fragment matching tolerance, absolute m/z (Da).
    pub frag_tol_da: f64,
    /// Highest fragment charge; each candidate uses `1..=min(this, precursor charge)`.
    pub max_frag_charge: i32,
    /// Matched peaks below this m/z are weighted by `low_mz_weight`.
    pub low_mz_threshold: f64,
    pub low_mz_weight: f64,
    /// Also score the fully reversed sequence and keep the larger score, as the measured
    /// prototype did. The same rule applies to targets and decoys.
    pub both_orientations: bool,
    /// Widen each candidate's calibrated RT bounds by this many seconds on both sides.
    pub rt_slack_s: f64,
    /// Crowding adjustment: divide each spectrum's score by (its peak count / the window's mean
    /// peak count)^exponent, the ratio clamped to [0.25, 4]; 0 (default) = off, 0.25 = the
    /// prototype's phase-11 setting.
    pub crowding_exponent: f64,
    /// Repeat bonus: `score / q95 + w * repeat / q95`, where `repeat` counts each matched
    /// fragment as strongly as its weaker appearance in a neighbouring scan (two eligible scans,
    /// 8 s); 0 (default) = off, 0.1 = the prototype's phase-11 setting.
    pub repeat_bonus: f64,
    /// Write the per-candidate scores beside the survivors (`<out>.scores.parquet`).
    pub write_scores: bool,
    pub tags: PrescreenTagsConfig,
    /// Database-free tag prefilter before any prediction, without retention times. Tags are
    /// discovered from the spectra alone (`prescreen.tags`); a candidate is kept when one of its
    /// trimers, in its own residue states and at a fragment charge it can carry, was observed in
    /// its isolation window anywhere in the run, or when no trimer of it can be expressed in the
    /// tag alphabet. No fragment score is computed. In FASTA mode only the kept peptidoforms go
    /// to MS2PIP and DeepLC; with an imported library the kept candidates become a sub-library
    /// before the seed search and the multi-head calibration. Everything after it uses the
    /// predicted retention times as usual, including the fragment-rarity score when `enabled`.
    /// Single-file `run` only for now. Default false.
    pub tag_prefilter: bool,
    /// The fragment-rarity score before any prediction and without retention times: every
    /// candidate is scored over the whole gradient of its isolation window, with the preset /
    /// target and `crowding_exponent` of this block, and only the candidates kept go to
    /// prediction (FASTA mode) or into the sub-library (imported library), as for
    /// `tag_prefilter`; with both set a candidate must pass both. Uses no predicted fragment
    /// intensity and no retention time. Measured on the 8-12-mer immunopeptidomics library
    /// with `crowding_exponent = 0.25`: 54% removed, 99.0% of an unfiltered search's accepted
    /// precursors kept (Astral HYE: 52% removed, 95.2% kept, so data-dependent). Single-file
    /// `run` only. Default false.
    pub score_before_prediction: bool,
}
impl Default for PrescreenConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            preset: PrescreenPreset::Balanced,
            target: 0.54,
            seed: 20261003,
            min_calibration: 100,
            scope: PrescreenScope::All,
            scope_mods: Vec::new(),
            scope_match: PrescreenScopeMatch::Any,
            frag_tol_da: 0.005,
            max_frag_charge: 2,
            low_mz_threshold: 300.0,
            low_mz_weight: 0.5,
            both_orientations: true,
            rt_slack_s: 0.0,
            crowding_exponent: 0.0,
            repeat_bonus: 0.0,
            write_scores: false,
            tags: t(),
            tag_prefilter: false,
            score_before_prediction: false,
        }
    }
}

impl PrescreenConfig {
    /// The calibration rejection target in force: the preset's, or `target` for `custom`.
    pub fn effective_target(&self) -> f64 {
        self.preset.target().unwrap_or(self.target)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DigestConfig {
    pub enzyme: Enzyme,
    /// The cleavage rule of `enzyme = "custom"`: residue pairs around the cut separated by
    /// commas, `*` for any residue, a leading `!` for a pair never cut (the syntax of
    /// DIA-NN `--cut`), e.g. `K*,R*,D*,!*P`. Only with `enzyme = "custom"`. Omitted from the
    /// canonical configuration when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cleavage_rule: Option<String>,
    pub missed_cleavages: u32,
    pub min_len: usize,
    pub max_len: usize,
    pub decoy: DecoyConfig,
    /// N-terminal methionine excision: when a protein begins with `M`, also emit
    /// the initiator-Met-removed form of its N-terminal peptides. The initiator
    /// methionine is cleaved in vivo for most proteins, so search engines
    /// (including DIA-NN via `--met-excision`) enumerate both forms. Omitting it
    /// makes the search database structurally miss those excised peptides.
    pub n_term_met_excision: bool,
    /// Semi-specific digestion: also emit every peptide that is specific at one terminus
    /// only, i.e. starts at a cleavage site (or the protein N-terminus, or position 1 after
    /// an initiator Met under `n_term_met_excision`) and ends anywhere, or ends at a
    /// cleavage site (or the protein C-terminus) and starts anywhere. Missed cleavages count
    /// the cleavage sites inside the peptide, as for a specific peptide, and the specific
    /// peptides are kept. The search space grows about seventeenfold on a human FASTA (Trypsin/P,
    /// one missed cleavage, 7-30 residues: 1.34 M -> 22.5 M target peptides), and
    /// `convert.tdf_min_points = "auto"` counts it as a large search space. Refused with a rule
    /// that cuts every bond, which is already non-specific. Omitted from the canonical
    /// configuration when off.
    #[serde(skip_serializing_if = "is_false")]
    pub semi_specific: bool,
}
impl DigestConfig {
    /// The cleavage rule this digest applies: the preset of `enzyme`, or
    /// `cleavage_rule` under `enzyme = "custom"`.
    pub fn rule(&self) -> Result<crate::cleavage::CleavageRule, String> {
        let text = match self.enzyme {
            Enzyme::Custom => self.cleavage_rule.as_deref().ok_or_else(|| {
                "digest.enzyme = \"custom\" needs digest.cleavage_rule (e.g. \"K*,R*,!*P\")"
                    .to_string()
            })?,
            e => crate::cleavage::preset_rule(e.name())
                .ok_or_else(|| format!("no preset rule for digest.enzyme = {}", e.name()))?,
        };
        crate::cleavage::CleavageRule::parse(text).map_err(|m| format!("digest.cleavage_rule: {m}"))
    }
}
impl Default for DigestConfig {
    fn default() -> Self {
        Self {
            enzyme: t(),
            cleavage_rule: None,
            missed_cleavages: 2,
            min_len: 5,
            max_len: 50,
            decoy: t(),
            n_term_met_excision: true,
            semi_specific: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeptidoformsConfig {
    /// UniMod names applied to every matching residue (residue -> mod name).
    pub fixed_mods: Vec<ResidueMod>,
    pub variable_mods: Vec<ResidueMod>,
    pub max_variable_mods: usize,
    pub charge_min: i32,
    pub charge_max: i32,
    /// Composition-based precursor charge range. When true, ignore
    /// `charge_min`/`charge_max` and emit every charge from 1 up to
    /// `1 (N-terminus) + (#R + #H + #K)`, the proton-carrying capacity of the
    /// peptide. Peptides therefore never receive a charge state they cannot
    /// physically hold, and each peptide's range depends on its own basic-residue
    /// count. Default false (fixed `charge_min..=charge_max` for every peptide).
    /// Pairs with `predict_frag.charge_by_basic_residues` for fragments. Changing
    /// the enumerated charge states changes the search/training/FDR population, so
    /// this remains benchmark-gated.
    pub charge_by_basic_residues: bool,
    /// Lowest precursor m/z the library keeps (Th, inclusive). Unset by default: every
    /// charge state of every peptidoform is emitted, as before. Set, a charge state whose
    /// precursor m/z lies below it is not emitted, so it is never predicted, written or
    /// searched; set it to the low edge of the acquisition's isolation windows. The
    /// decision is made per target/decoy pair (from the target's composition and the form's
    /// modifications), so a pair is kept or dropped together. Never part of the canonical
    /// configuration while unset, so the configuration hash, the library cache key and every
    /// artifact of a search without it stay as they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precursor_mz_min: Option<f64>,
    /// Highest precursor m/z the library keeps (Th, inclusive). Unset by default; see
    /// `precursor_mz_min`. Set it to the high edge of the acquisition's isolation windows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precursor_mz_max: Option<f64>,
    /// `error` (default) or `skip` for unknown modifications.
    pub unknown_modification: UnknownModPolicy,
}
impl Default for PeptidoformsConfig {
    fn default() -> Self {
        Self {
            fixed_mods: vec![ResidueMod {
                residue: 'C',
                name: "Carbamidomethyl".to_string(),
                position: ModPosition::Anywhere,
            }],
            variable_mods: vec![ResidueMod {
                residue: 'M',
                name: "Oxidation".to_string(),
                position: ModPosition::Anywhere,
            }],
            max_variable_mods: 1,
            charge_min: 2,
            charge_max: 3,
            charge_by_basic_residues: false,
            precursor_mz_min: None,
            precursor_mz_max: None,
            unknown_modification: UnknownModPolicy::Error,
        }
    }
}

impl PeptidoformsConfig {
    /// Whether any fixed or variable rule is placed at the protein N-terminus. The digest
    /// then records which peptides start a protein (`protein_n_term`, peptides v2); without
    /// such a rule it writes the v1 table, byte for byte.
    pub fn has_protein_n_term_rule(&self) -> bool {
        self.fixed_mods
            .iter()
            .chain(&self.variable_mods)
            .any(|m| m.position == ModPosition::ProteinNTerm)
    }

    /// The first terminal rule the peptidoform stage cannot place, as a message naming it.
    ///
    /// A terminal rule takes the residue `*`; a terminal modification restricted to one
    /// residue (N-terminal acetylation of S only, say) and the C-terminal positions are
    /// refused rather than approximated. At most one fixed rule may sit on the N-terminus,
    /// and a fixed N-terminal rule excludes every variable one, because a terminus carries
    /// one group.
    pub fn terminal_rule_problem(&self) -> Option<String> {
        let mut fixed_n_term: Vec<&ResidueMod> = Vec::new();
        let mut variable_n_term: Vec<&ResidueMod> = Vec::new();
        for (kind, list) in [
            ("fixed", &self.fixed_mods),
            ("variable", &self.variable_mods),
        ] {
            for m in list.iter().filter(|m| !m.position.is_anywhere()) {
                if !m.position.is_n_term() {
                    return Some(format!(
                        "peptidoforms.{kind}_mods: '{}' at position {}: C-terminal \
                         modifications are not implemented (peptide_n_term and \
                         protein_n_term are)",
                        m.name,
                        m.position.name()
                    ));
                }
                if m.residue != '*' {
                    return Some(format!(
                        "peptidoforms.{kind}_mods: '{}' at position {} names residue '{}'; a \
                         terminal rule takes residue '*' (any first residue), and a terminal \
                         modification restricted to one residue is not implemented",
                        m.name,
                        m.position.name(),
                        m.residue
                    ));
                }
                if kind == "fixed" {
                    fixed_n_term.push(m);
                } else {
                    variable_n_term.push(m);
                }
            }
        }
        let show = |m: &ResidueMod| format!("'{}' ({})", m.name, m.position.name());
        if fixed_n_term.len() > 1 {
            return Some(format!(
                "peptidoforms.fixed_mods: two fixed N-terminal modifications ({} and {}); a \
                 terminus carries one group",
                show(fixed_n_term[0]),
                show(fixed_n_term[1])
            ));
        }
        if let (Some(f), Some(v)) = (fixed_n_term.first(), variable_n_term.first()) {
            return Some(format!(
                "peptidoforms: fixed N-terminal modification {} and variable N-terminal \
                 modification {}; a terminus carries one group, so fixed and variable \
                 N-terminal rules cannot be combined",
                show(f),
                show(v)
            ));
        }
        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidueMod {
    /// Target residue; `*` for a terminal rule (any first residue).
    pub residue: char,
    /// UniMod name.
    pub name: String,
    /// Where the modification sits: on `residue` wherever it occurs (`anywhere`, the
    /// default, omitted from the canonical configuration so the hash of every existing
    /// configuration is unchanged), on the N-terminus of every peptide (`peptide_n_term`),
    /// or on the N-terminus of a peptide that starts its protein (`protein_n_term`, with or
    /// without the initiator methionine). A terminal rule takes residue `*`.
    /// `peptide_c_term` and `protein_c_term` are recognised only to be refused.
    #[serde(default, skip_serializing_if = "ModPosition::is_anywhere")]
    pub position: ModPosition,
}

/// The position of a [`ResidueMod`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModPosition {
    /// On the rule's residue wherever it occurs.
    #[default]
    Anywhere,
    /// On the N-terminal amine of every peptide.
    PeptideNTerm,
    /// On the N-terminal amine of a peptide that starts its protein: at protein position 0,
    /// or at position 1 after the initiator methionine (`digest.n_term_met_excision`).
    ProteinNTerm,
    /// Refused at load: C-terminal modifications are not implemented.
    PeptideCTerm,
    /// Refused at load: C-terminal modifications are not implemented.
    ProteinCTerm,
}

impl ModPosition {
    pub fn is_anywhere(&self) -> bool {
        *self == ModPosition::Anywhere
    }

    /// Whether the rule sits on the N-terminal amine rather than on a residue.
    pub fn is_n_term(&self) -> bool {
        matches!(self, ModPosition::PeptideNTerm | ModPosition::ProteinNTerm)
    }

    /// The configuration spelling.
    pub fn name(&self) -> &'static str {
        match self {
            ModPosition::Anywhere => "anywhere",
            ModPosition::PeptideNTerm => "peptide_n_term",
            ModPosition::ProteinNTerm => "protein_n_term",
            ModPosition::PeptideCTerm => "peptide_c_term",
            ModPosition::ProteinCTerm => "protein_c_term",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownModPolicy {
    #[default]
    Error,
    Skip,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PredictFragConfig {
    pub predictor: FragPredictorKind,
    pub rt_predictor: RtPredictorKind,
    /// Fragment charges rule: charge 1 always; charge 2 added for precursor
    /// charge >= this threshold (docs/18_findings_and_decisions.md). Default 2:
    /// DIA-NN uses doubly-charged fragments for ~16% of charge-2 precursors'
    /// transitions, so blocking them (the old default of 3) discarded real
    /// signal.
    pub charge2_from_precursor_charge: i32,
    /// Composition-based fragment charge cap. When true, a b/y fragment is kept
    /// at charge z only if `z <= 1 (its N-terminal amine) + (#R + #H + #K within
    /// that fragment)`, and never above the precursor charge. This supersedes the
    /// `charge2_from_precursor_charge` rule when set. Default false. Pairs with
    /// `peptidoforms.charge_by_basic_residues` for precursors; benchmark-gated
    /// because it changes the scored transition set.
    pub charge_by_basic_residues: bool,
    pub top_n_fragments: usize,
    /// MS2PIP model name, as `ms2pip.predict_batch` takes it (`HCD`, `HCD2021`,
    /// `HCDch2`, `CID`, `CIDch2`, `TTOF5600`, `timsTOF2024`, ...). Single-charge models
    /// predict the b/y series at charge 1; charge-2 fragments then take the native
    /// heuristic, normalised per charge group. The `*ch2` models also predict the
    /// doubly charged series, and every fragment then carries a model intensity on one
    /// scale. Default `HCDch2` since 2026-09-07, on correctness grounds: with `HCD2021`
    /// (6 fragments, charge-2 fragments from precursor charge 2) the heuristic charge-2
    /// values, each group normalised to 1.0, filled 78.6% of the fragment slots on the
    /// HYE FASTA library and the seed search found 0 confident PSMs at 1% on a real run
    /// (41.6% decoys among the top 1,000 seed scores). `HCDch2` with 12 fragments gave
    /// 19,308 confident seeds on the same run against 21,856 with the DIA-NN library.
    pub ms2pip_model: String,
    /// Python executable for the MS2PIP sidecar (env with ms2pip + pyarrow).
    pub ms2pip_python: Option<String>,
    /// AlphaPeptDeep MS2 model, as `peptdeep.pretrained_models.ModelManager` names it:
    /// `generic`, `phospho`, `digly` or `HLA`. Default `generic`. The specialised models
    /// are trained on their own enrichment chemistry and are not a better `generic`.
    pub peptdeep_model: String,
    /// Normalised collision energy the AlphaPeptDeep MS2 model is conditioned on.
    ///
    /// There is no neutral value. The model was trained across a range of energies and
    /// predicts a different spectrum at each, so this is an instrument setting that has
    /// to match the data, not a tuning knob: b/y ratios move with it. Default 30.0,
    /// AlphaPeptDeep's own. Read the value the acquisition used; where the vendor
    /// reports a stepped or absolute energy, convert it before writing it here.
    pub peptdeep_nce: f64,
    /// Instrument the AlphaPeptDeep MS2 model is conditioned on, as its own vocabulary
    /// spells it (`Lumos`, `QE`, `QEHFX`, `Exploris`, `Fusion`, `Eclipse`, `timsTOF`,
    /// `SciexTOF`, ...). Unknown names fall back to the model's default instrument
    /// inside AlphaPeptDeep rather than failing, so the worker checks the name against
    /// the installed vocabulary and refuses one it does not recognise.
    pub peptdeep_instrument: String,
    /// Python executable for the AlphaPeptDeep sidecar (env with peptdeep + pyarrow).
    ///
    /// Its own environment rather than a shared one, for the same reason MS2PIP has one:
    /// AlphaPeptDeep pins the alphabase/alpharaw stack alongside torch, and a resolver
    /// conflict with DeepLC would otherwise take out the retention-time model too.
    pub peptdeep_python: Option<String>,
    /// Python executable for the DeepLC sidecar (env with deeplc + pyarrow).
    pub deeplc_python: Option<String>,
    /// Ion-mobility predictor for the library's `predicted_im` (1/K0, V s cm^-2) in a FASTA
    /// build. `none` (the default): the library has no `predicted_im` column. `im2deep`:
    /// IM2Deep predicts one 1/K0 per (peptidoform, charge), and the run fails without an
    /// IM2Deep interpreter (`im2deep_python`). `auto`: `im2deep` when the run's spectra
    /// carry 1/K0 (a diaPASEF `.d`) and an IM2Deep interpreter resolves, otherwise `none` with
    /// a log line; a standalone `predict-frag` has no run, so there it is `none`. Decoys built by the native digest get their
    /// own prediction, as they get their own iRT. A candidate IM2Deep returns no value for is
    /// dropped with its pair, under the same 2% ceiling as a missing iRT or intensity.
    /// Library-input mode ignores the key: an imported library carries its own 1/K0. Omitted
    /// from the canonical configuration at its default.
    #[serde(skip_serializing_if = "ImPredictorKind::is_none")]
    pub im_predictor: ImPredictorKind,
    /// Python executable for the IM2Deep sidecar (env with im2deep >= 2.0.0, psm_utils, torch
    /// and pyarrow), or `"auto"` to discover one (`MUMDIA_PYTHON_IM2DEEP`). Used only when
    /// `im_predictor` is `im2deep` or `auto`. Omitted from the canonical configuration when
    /// unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub im2deep_python: Option<String>,
    /// Directory holding the sidecar worker scripts.
    pub sidecar_script_dir: String,
    /// Skip DeepLC in a FASTA library build (`rt_predictor = deeplc`) when the multi-head
    /// calibration will re-predict every row anyway. Default `true` since 2026-09-27
    /// (previously `false`).
    ///
    /// With `rt_predictor = deeplc` the automatic multi-head calibration runs, and it
    /// rewrites the `predicted_irt` of every standard-residue row against the run's anchors
    /// (the only rows it keeps are non-standard ones, and a FASTA digest emits none), so the
    /// library's own DeepLC pass is work whose only output is overwritten: about 19 minutes
    /// on the 9.8M-peptidoform HYE FASTA library. Nothing reads the library's iRT before the
    /// calibration: the seed is iRT-independent and only passes the column through. Set, the
    /// orchestrators (`run`, `run-experiment`, and their grouped path) write the native
    /// model's iRT as a placeholder, the library's model identity says so, and the run fails
    /// if the calibration's summary reports any row it did not re-predict
    /// (`retained_imported > 0`), because such a row would keep the placeholder. Ignored
    /// where the multi-head calibration does not run, and by the standalone `predict-frag`.
    ///
    /// Final outputs are then byte-identical to a run with `false`; the intermediate library
    /// table, the seed's pass-through iRT column and the predict-frag report differ. The
    /// library table is then not a DeepLC library, which matters to anyone who reuses it as
    /// `--lib-precursors` elsewhere: set `false` for a build meant to be reused that way.
    /// Measured before the default changed, on the E. coli entries of the ProteoBench HYE
    /// FASTA against `LFQ_Orbitrap_AIF_Ecoli_01` (MS2PIP `HCDch2`, DeepLC 4.4.0, CPU):
    /// `psms_scored.parquet`, the three quant tables and both TSVs byte-identical to a run
    /// with `false`, and the run 14:56 -> 12:29.
    pub defer_deeplc_to_multihead: bool,
    /// Where `run` and `run-experiment` keep the library they build from a FASTA, to reuse
    /// it on a later run. `"auto"` (the default since 2026-09-28): `libraries/` under the
    /// engine's cache root, which is `MUMDIA_CACHE_DIR` when it is set and otherwise the
    /// per-user cache directory (`$XDG_CACHE_HOME/mumdia` or `~/.cache/mumdia` on Linux,
    /// `~/Library/Caches/mumdia` on macOS, `%LOCALAPPDATA%\mumdia\cache` on Windows;
    /// `MUMDIA_CACHE_DIR=off` turns `"auto"` off). A path: that directory, as given. `null`
    /// or `"off"`: every FASTA run builds its library, the behaviour before 2026-09-28.
    ///
    /// A FASTA-mode run digests, expands peptidoforms and predicts the library on every
    /// invocation, and one `run` per file is the way to search files separately, so each
    /// file paid the whole build again (about an hour of predict-frag on the
    /// 9.8M-peptidoform HYE library). Set, the orchestrator looks the library up under a key
    /// of everything that determines it: the FASTA's content hash, the `digest`,
    /// `peptidoforms` and `predict_frag` sections (all but this field), `rng_seed`, whether
    /// the iRT is a deferred DeepLC placeholder, the installed MS2PIP, AlphaPeptDeep,
    /// DeepLC or IM2Deep version the build uses, the worker scripts' content and the running
    /// executable's content. A hit is copied to the paths a build writes (a byte copy, never
    /// a hard link, and checked against the blake3 recorded when it was stored) and digest,
    /// peptidoforms and predict-frag are skipped; a miss is built and then stored. When a
    /// predictor version cannot be read, nothing is looked up or stored. The run stays in
    /// FASTA mode, so every other decision is the one a rebuild makes.
    ///
    /// A hit is byte-identical to a rebuild when the build is deterministic, which the
    /// native predictors are; with a sidecar predictor it reuses the stored prediction. The
    /// manifest records the two library tables with the stage `library-cache`, and the run
    /// directory then holds no `peptides.parquet` or `peptidoforms.parquet` (an earlier
    /// build's are removed). Validate by running one FASTA search twice with the same cache
    /// directory and comparing `peptides.tsv` and `proteins.tsv` (the smoke test does this).
    /// A stored entry whose files changed is rebuilt and replaced, and temporary
    /// directories left by a killed store are removed after an hour. The cache is bounded:
    /// after a run stores into it, the least recently used entries of this cache and of
    /// `rt_im_train.deeplc_projection_cache` are removed until the two together are within
    /// `MUMDIA_CACHE_MAX_GB` (default 100 GiB; an entry used within the last hour is kept).
    /// The key covers the running executable, so every engine build stores its own entries
    /// and the bound is what removes the old ones. `mumdia doctor` reports the directory
    /// and its size.
    pub library_cache: Option<String>,
    /// Let a FASTA search build its library with the native fallback models. Default
    /// `false`: `run`, `run-experiment`, `build-library` and `predict-frag` refuse, before
    /// the digest, a FASTA library whose fragment intensities are native
    /// (`predictor = native`) or whose retention times are native (`rt_predictor = native`)
    /// with nothing that replaces them (`rt_im_train.finetune_deeplc`, or an explicit
    /// `rt_im_train.multihead_calibration` head count). The native models are a fallback:
    /// they usually leave the seed search without confident anchors, so the retention-time
    /// window is unbounded and the search is slow and finds far fewer peptides than one on
    /// MS2PIP or AlphaPeptDeep with DeepLC, or on an imported library.
    ///
    /// `true` runs the native models anyway, with the start-of-search warning; it is for a
    /// machine without the predictor environments, a test fixture, or a comparison of the
    /// predictors. Imported-library searches never read it. Never part of the canonical
    /// configuration: it decides whether a search may start, not what any artifact
    /// contains, so the configuration hash and every artifact are the same either way.
    #[serde(default, skip_serializing)]
    pub allow_native_predictors: bool,
    /// Lowest fragment m/z the library keeps (Th, inclusive). Unset by default. Set, a
    /// predicted fragment below it is removed after prediction and before the
    /// `top_n_fragments` selection, so its slot goes to a fragment the MS2 scan range can
    /// record; the kept fragments keep their predicted intensities (no renormalisation). A
    /// candidate left with no fragment is dropped together with its target/decoy pair. It
    /// changes which fragments are scored, so it is opt-in and benchmark-gated. Never part
    /// of the canonical configuration while unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_mz_min: Option<f64>,
    /// Highest fragment m/z the library keeps (Th, inclusive). Unset by default; see
    /// `fragment_mz_min`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment_mz_max: Option<f64>,
}
impl Default for PredictFragConfig {
    fn default() -> Self {
        Self {
            predictor: t(),
            rt_predictor: t(),
            charge2_from_precursor_charge: 2,
            charge_by_basic_residues: false,
            top_n_fragments: 6,
            ms2pip_model: "HCDch2".to_string(),
            ms2pip_python: None,
            peptdeep_model: "generic".to_string(),
            peptdeep_nce: 30.0,
            peptdeep_instrument: "Lumos".to_string(),
            peptdeep_python: None,
            deeplc_python: None,
            im_predictor: ImPredictorKind::None,
            im2deep_python: None,
            sidecar_script_dir: "scripts".to_string(),
            defer_deeplc_to_multihead: true,
            library_cache: Some("auto".to_string()),
            allow_native_predictors: false,
            fragment_mz_min: None,
            fragment_mz_max: None,
        }
    }
}

impl PredictFragConfig {
    /// The ion-mobility predictor a library build runs for a run whose spectra do
    /// (`run_has_im`) or do not carry 1/K0: `auto` becomes `im2deep` only when they do and an
    /// IM2Deep interpreter resolved, and `none` otherwise. An explicit choice is returned as
    /// it is. `run_has_im` is `mumdia::instrument`'s one predicate; a build with no run (a
    /// standalone `predict-frag`) passes false. Meaningful after interpreter resolution
    /// (`mumdia::python::resolve`), which leaves `im2deep_python` either a concrete path or
    /// unset.
    pub fn im_predictor_for(&self, run_has_im: bool) -> ImPredictorKind {
        match self.im_predictor {
            ImPredictorKind::Auto if run_has_im && self.im2deep_python.is_some() => {
                ImPredictorKind::Im2deep
            }
            ImPredictorKind::Auto => ImPredictorKind::None,
            kind => kind,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchSeedConfig {
    pub fdr_seed: f64,
    /// Fragment tolerance of the seed search in ppm. At least 0.01: the fragment index has
    /// one bin per tolerance width.
    pub fragment_tol_ppm: f64,
    /// Max reported PSMs per spectrum (wide-window DIA, docs/07_search_seed.md).
    pub report_psms: usize,
    /// Minimum matched fragments for a seed PSM.
    pub min_matched_peaks: usize,
    /// If > 0, probe only the `top_n_peaks` most intense peaks per MS2 scan
    /// (0 = all peaks). The seed only produces calibration anchors (RT/mass/IM),
    /// which come from abundant peptides, so this cuts the dominant per-peak index
    /// probing cost without discarding peaks from the downstream extraction
    /// artifact. Default 300; set to 0 to probe every converted peak.
    pub top_n_peaks: usize,
    /// Fragment-matcher backend (docs/06_predict_frag_index_matchers.md).
    /// Default `Fragindex`.
    pub matcher: MatcherKind,
    /// Robust two-pass fragment mass calibration (sensitivity_plan P3.1). After the
    /// first median-offset + tolerance fit, re-fit on only the deviations inside the
    /// first-pass tolerance window (rejecting outliers), giving a tighter, more
    /// robust offset + local uncertainty. Falls back to the single-pass result when
    /// too few in-window calibrants remain. Default true since 2026-10-11. Against the 0.6.0
    /// defaults, mean of three NN seeds: Astral HYE +1.8% peptides, the ProteoBench Astral
    /// entrapment module +1.1% precursors, an Astral HeLa entrapment run +2.0% human
    /// precursors at a measured FDP of 1%, Orbitrap AIF HYE +0.5%. It costs an Astral single
    /// cell 2.9% of its precursors, and the measured FDP at a reported 1% rises slightly in
    /// every entrapment test (AIF 0.99% -> 1.02%, ProteoBench paired 0.86% -> 0.88%, HeLa
    /// 0.89% -> 0.97%). Set false for single-cell input or where that margin matters.
    pub two_pass_mass_cal: bool,
    /// m/z-dependent fragment mass calibration. When true, fit a LOESS of the
    /// calibrant ppm deviation versus fragment m/z and emit a sampled correction
    /// grid to `<seed>.masscal.json`; extract then applies an m/z-interpolated
    /// offset per peak instead of the single scalar `frag_ppm_offset`. This
    /// removes any m/z-correlated curvature the flat offset leaves. Default false
    /// (scalar offset unchanged), opt-in and benchmark-gated.
    pub mass_cal_loess: bool,
    /// Floor (ppm) on the fragment tolerance learned from the seed's calibrants, which
    /// `extract` then searches with. Default 5, the value that was hard-coded. The learned
    /// tolerance is `1.5 x p95(|deviation - median|)`; on an instrument whose fragment mass
    /// error is well under a ppm (Astral) the floor, not the data, sets it. Must be > 0.
    pub frag_tol_floor_ppm: f64,
    /// Count each predicted fragment of a candidate at most once per spectrum, with the
    /// intensity of its most intense matching peak, instead of once per matching peak. On
    /// diaPASEF slot spectra the mobility pieces of one fragment ion sit at one m/z and
    /// would otherwise count as several fragments in the hyperscore's `ln(matched!)`
    /// (docs/07_search_seed.md). Needs `matcher = fragindex`, whose seed index then also
    /// holds each posting's fragment ordinal (2 bytes per posting). Default false: the seed
    /// is unchanged. Benchmark-gated (docs/35_diapasef.md). Omitted from the canonical
    /// configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub count_fragments_once: bool,
    /// Size the learned fragment tolerance from the robust spread of the calibrant
    /// deviations, `frag_tol_mad_k x 1.4826 x MAD`, instead of `1.5 x p95`, where MAD is
    /// the median of `|deviation - median|`. Still floored at `frag_tol_floor_ppm`. Under
    /// `two_pass_mass_cal` the second pass refits only the offset on the deviations inside
    /// the first-pass window and keeps the first-pass width: a MAD re-estimated on inliers
    /// truncated at that width is narrower than the spread it was cut from. A p95 is set by
    /// the tail of the deviations, so a 10% shoulder of random matches can widen it
    /// several-fold, where the MAD follows the core. Default 0: the p95 estimator,
    /// bit-identical to before the key existed. Benchmark-gated (docs/07_search_seed.md).
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub frag_tol_mad_k: f64,
    /// When fewer than this many targets pass `fdr_seed` at `fragment_tol_ppm`, search the run
    /// once more at `fragment_tol_ppm x widen_tol_factor` and keep that search when it finds
    /// more confident targets; its tolerance then also sets the mass calibration and the
    /// observed 1/K0. An acquisition whose fragment m/z are off by about the tolerance (+19.6
    /// ppm on the timsTOF Pro HYE runs of PXD028735) otherwise matches nothing: 0 confident
    /// seed PSMs at 20 ppm against 3,937 at 40, so no retention-time anchors, unbounded
    /// windows and an extraction over every candidate. 50 is the anchor count the retention
    /// time fit needs. A run that reaches it at `fragment_tol_ppm` searches once, as before.
    /// Not applied to the bands of a grouped run, whose calibrants `seed-pool` pools at one
    /// tolerance. 0 turns the retry off. Omitted from the canonical configuration at its
    /// default.
    #[serde(skip_serializing_if = "is_default_widen_tol_below")]
    pub widen_tol_below: usize,
    /// The factor of the retry's fragment tolerance (`widen_tol_below`); must be > 1.
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_widen_tol_factor")]
    pub widen_tol_factor: f64,
    /// Retention-time prior on the seed's ranking (docs/07_search_seed.md, "Retention-time
    /// prior"). After the search, fit a robust LOESS of observed RT on the library's
    /// predicted iRT over the `rt_prior_n_start` best-scoring rows (labels unseen), with `s`
    /// the median absolute residual of the fit rows. `soft`: subtract
    /// `rt_prior_lambda x sd x max(0, |residual| / s - rt_prior_c)` from every PSM's score,
    /// `sd` being 1.4826 x the MAD of the decoys' scores, and recompute q; the written
    /// `score` is the penalised one. `filter`: take the PSMs with `|residual| > rt_prior_k x
    /// s` out of the q pool (`spectrum_q` 1) and recompute q over the rest. Both refit on the
    /// targets at `rt_prior_q_fit` up to `rt_prior_max_iter` times while the count at
    /// `fdr_seed` rises, and keep the plain ranking when the prior ends below it. Every
    /// reader of the seed's `score` and `spectrum_q` (mass calibration, 1/K0 and RT anchors,
    /// the tolerance retry's decision) then sees the prior. On a library whose iRT is the native model's or the
    /// deferred placeholder, DeepLC (`predict_frag.deeplc_python`) predicts the seed rows'
    /// iRT for the fit; without it an explicit prior is an error and `auto` a no-op. A no-op
    /// with a warning when the fit is degenerate. Refused with
    /// `groups.window_groups > 1`. Default `auto`: `run` and `run-experiment` resolve it
    /// before hashing to `soft` when every input is a diaPASEF `.d` (and the run is not
    /// grouped) and to `off` otherwise ([`Config::resolve_seed_rt_prior`]); a standalone
    /// `search-seed` reads `auto` as `off`. An explicit `off` is kept on diaPASEF. Part of
    /// the diaPASEF default (docs/35_diapasef.md section 11). Omitted from the canonical
    /// configuration when `off` or `auto`, like the five keys below at their defaults, so a
    /// search without 1/K0 hashes as before.
    #[serde(skip_serializing_if = "SeedRtPrior::is_off")]
    pub rt_prior: SeedRtPrior,
    /// `filter`: the window half-width in median absolute residuals (> 0).
    #[serde(skip_serializing_if = "is_default_rt_prior_k")]
    pub rt_prior_k: f64,
    /// `soft`: the penalty per median absolute residual beyond `rt_prior_c`, in robust
    /// standard deviations of the decoy scores (>= 0).
    #[serde(skip_serializing_if = "is_default_rt_prior_lambda")]
    pub rt_prior_lambda: f64,
    /// `soft`: residuals up to this many median absolute residuals carry no penalty (>= 0).
    #[serde(skip_serializing_if = "is_default_rt_prior_c")]
    pub rt_prior_c: f64,
    /// Rows of the first, label-blind fit, and the fewest targets a refit needs (>= 10).
    #[serde(skip_serializing_if = "is_default_rt_prior_n_start")]
    pub rt_prior_n_start: usize,
    /// The q at which targets enter a refit, in (0, 1].
    #[serde(skip_serializing_if = "is_default_rt_prior_q_fit")]
    pub rt_prior_q_fit: f64,
    /// Refits after the label-blind fit (0 = that fit only).
    #[serde(skip_serializing_if = "is_default_rt_prior_max_iter")]
    pub rt_prior_max_iter: usize,
    /// `rt_prior` was `auto` and resolved to `soft` ([`Config::resolve_seed_rt_prior`]),
    /// not set: where the seed rows' iRT cannot be predicted (below) the prior then stands
    /// down with a warning instead of failing. Never read from a configuration file.
    #[serde(skip)]
    pub rt_prior_from_default: bool,
    /// The DeepLC interpreter and worker directory (`predict_frag.deeplc_python`,
    /// `predict_frag.sidecar_script_dir`) with which the prior predicts the iRT of the seed's
    /// rows when the library's iRT is the native model's or the placeholder of a deferred
    /// DeepLC pass. Set by [`Config::resolve_seed_rt_prior`]. Never read from a
    /// configuration file.
    #[serde(skip)]
    pub rt_prior_deeplc: Option<(String, String)>,
}

/// `search_seed.rt_prior`: what the seed does with retention time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedRtPrior {
    /// `soft` on diaPASEF input, `off` otherwise ([`Config::resolve_seed_rt_prior`]).
    #[default]
    Auto,
    /// The seed never reads retention time (the behaviour before the key existed).
    Off,
    /// A score penalty that grows with the distance from a self-calibrated iRT-to-RT curve.
    Soft,
    /// PSMs far off that curve leave the q pool.
    Filter,
}

impl SeedRtPrior {
    /// `off`, or `auto` left unresolved (a standalone stage), which reads as `off`.
    pub fn is_off(&self) -> bool {
        matches!(self, SeedRtPrior::Off | SeedRtPrior::Auto)
    }
}

const DEFAULT_RT_PRIOR_K: f64 = 4.0;
const DEFAULT_RT_PRIOR_LAMBDA: f64 = 0.5;
const DEFAULT_RT_PRIOR_C: f64 = 2.0;
const DEFAULT_RT_PRIOR_N_START: usize = 30;
const DEFAULT_RT_PRIOR_Q_FIT: f64 = 0.02;
const DEFAULT_RT_PRIOR_MAX_ITER: usize = 3;

fn is_default_rt_prior_k(v: &f64) -> bool {
    *v == DEFAULT_RT_PRIOR_K
}

fn is_default_rt_prior_lambda(v: &f64) -> bool {
    *v == DEFAULT_RT_PRIOR_LAMBDA
}

fn is_default_rt_prior_c(v: &f64) -> bool {
    *v == DEFAULT_RT_PRIOR_C
}

fn is_default_rt_prior_n_start(v: &usize) -> bool {
    *v == DEFAULT_RT_PRIOR_N_START
}

fn is_default_rt_prior_q_fit(v: &f64) -> bool {
    *v == DEFAULT_RT_PRIOR_Q_FIT
}

fn is_default_rt_prior_max_iter(v: &usize) -> bool {
    *v == DEFAULT_RT_PRIOR_MAX_ITER
}

impl Default for SearchSeedConfig {
    fn default() -> Self {
        Self {
            fdr_seed: 0.01,
            fragment_tol_ppm: 20.0,
            report_psms: 5,
            min_matched_peaks: 4,
            top_n_peaks: 300,
            matcher: MatcherKind::Fragindex,
            two_pass_mass_cal: true,
            mass_cal_loess: false,
            frag_tol_floor_ppm: 5.0,
            count_fragments_once: false,
            frag_tol_mad_k: 0.0,
            widen_tol_below: DEFAULT_WIDEN_TOL_BELOW,
            widen_tol_factor: DEFAULT_WIDEN_TOL_FACTOR,
            rt_prior: SeedRtPrior::Auto,
            rt_prior_k: DEFAULT_RT_PRIOR_K,
            rt_prior_lambda: DEFAULT_RT_PRIOR_LAMBDA,
            rt_prior_c: DEFAULT_RT_PRIOR_C,
            rt_prior_n_start: DEFAULT_RT_PRIOR_N_START,
            rt_prior_q_fit: DEFAULT_RT_PRIOR_Q_FIT,
            rt_prior_max_iter: DEFAULT_RT_PRIOR_MAX_ITER,
            rt_prior_from_default: false,
            rt_prior_deeplc: None,
        }
    }
}

/// `search_seed.widen_tol_below` at its default.
const DEFAULT_WIDEN_TOL_BELOW: usize = 50;
/// `search_seed.widen_tol_factor` at its default.
const DEFAULT_WIDEN_TOL_FACTOR: f64 = 2.0;

fn is_default_widen_tol_below(v: &usize) -> bool {
    *v == DEFAULT_WIDEN_TOL_BELOW
}

fn is_default_widen_tol_factor(v: &f64) -> bool {
    *v == DEFAULT_WIDEN_TOL_FACTOR
}

/// A `false` flag, which the canonical configuration omits for keys added after the
/// configuration hash was frozen for their section.
fn is_false(v: &bool) -> bool {
    !*v
}

/// A `true` flag, which the canonical configuration omits for a key whose default is on.
fn is_true(v: &bool) -> bool {
    *v
}

/// A number left at 0 ("off"), which the canonical configuration omits for keys added
/// after the configuration hash was frozen for their section.
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

/// A switch of the ZT Scan analysis (docs/37_ztscan.md, "Automatic for ZT Scan files"):
/// `"auto"` (the default), `true` or `false`.
///
/// `run` and `run-experiment` resolve `"auto"` once per search, before the configuration is
/// hashed ([`Config::resolve_ztscan`]): on when every input is a SCIEX ZT Scan run, which is
/// what the isolation census `convert` refuses by says of its MS2 spectra (a scanning
/// quadrupole: many isolation targets, repeating every cycle, in steps far finer than any
/// window), and off for every other search. A standalone stage reads `"auto"` as off. `true`
/// asks for the key whatever the inputs are, and is refused when one of them is not a ZT Scan
/// run, because every key of the analysis reads the Q1 sweep; `false` turns it off. The
/// canonical configuration carries the key only when it is on, as `true`, so a search of any
/// other data hashes as it did before the key was automatic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZtSwitch {
    /// Decided by the search (`"auto"`, the default).
    #[default]
    Auto,
    /// On (`true`).
    On,
    /// Off (`false`).
    Off,
}

impl ZtSwitch {
    /// On: `true`, or `"auto"` resolved on. An unresolved `"auto"` reads as off.
    pub fn on(self) -> bool {
        self == Self::On
    }

    /// Off by request (`false`) or by resolution; an unresolved `"auto"` is not.
    pub fn is_off(self) -> bool {
        self == Self::Off
    }

    /// Not yet decided (`"auto"`).
    pub fn is_auto(self) -> bool {
        self == Self::Auto
    }

    /// The canonical configuration carries the key only when it is on.
    fn omitted(&self) -> bool {
        !self.on()
    }

    /// Resolve `"auto"` to `on`; an explicit value is kept.
    fn resolve(&mut self, on: bool) {
        if self.is_auto() {
            *self = if on { Self::On } else { Self::Off };
        }
    }
}

impl From<bool> for ZtSwitch {
    fn from(on: bool) -> Self {
        if on {
            Self::On
        } else {
            Self::Off
        }
    }
}

impl Serialize for ZtSwitch {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => s.serialize_bool(false),
            Self::On => s.serialize_bool(true),
            Self::Auto => s.serialize_str("auto"),
        }
    }
}

impl<'de> Deserialize<'de> for ZtSwitch {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = ZtSwitch;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("true, false or \"auto\"")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(ZtSwitch::from(v))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.trim().eq_ignore_ascii_case("auto") {
                    Ok(ZtSwitch::Auto)
                } else {
                    Err(E::invalid_value(serde::de::Unexpected::Str(v), &self))
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// `convert.isolation_half_width`: a half-width in m/z, or `"auto"` or `null`, both stored
/// as `None`: the search decides ([`Config::resolve_ztscan`]).
fn de_half_width<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Width {
        Mz(f64),
        Word(String),
    }
    match Option::<Width>::deserialize(d)? {
        None => Ok(None),
        Some(Width::Mz(h)) => Ok(Some(h)),
        Some(Width::Word(w)) if w.trim().eq_ignore_ascii_case("auto") => Ok(None),
        Some(Width::Word(w)) => Err(serde::de::Error::custom(format!(
            "convert.isolation_half_width must be a half-width in m/z or \"auto\" (got \"{w}\")"
        ))),
    }
}

/// `quant.q1_cycle_halfwidth`: a number of cycles (0 is off), or `"auto"` or `null`, both
/// stored as `None`: the search decides ([`Config::resolve_ztscan`]).
fn de_q1_cycle_halfwidth<'de, D>(d: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Cycles {
        Count(usize),
        Word(String),
    }
    match Option::<Cycles>::deserialize(d)? {
        None => Ok(None),
        Some(Cycles::Count(n)) => Ok(Some(n)),
        Some(Cycles::Word(w)) if w.trim().eq_ignore_ascii_case("auto") => Ok(None),
        Some(Cycles::Word(w)) => Err(serde::de::Error::custom(format!(
            "quant.q1_cycle_halfwidth must be a number of Q1 cycles or \"auto\" (got \"{w}\")"
        ))),
    }
}

/// A count that is unset (automatic) or 0 (off), which the canonical configuration omits.
fn is_unset_or_zero(v: &Option<usize>) -> bool {
    v.unwrap_or(0) == 0
}

/// What the inputs of a search are, for the automatic ZT Scan analysis
/// ([`Config::resolve_ztscan`]). `mumdia::ztscan` reads it from the files: a ZT Scan run is
/// one whose isolation census (`stages::convert::IsolationCensus`, the rule `convert` refuses
/// by) calls its MS2 spectra a scanning quadrupole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZtScanInputs {
    /// No input is a ZT Scan run.
    None,
    /// Every input is one; the half-width the census suggests for them, in m/z.
    All { half_width: f64 },
    /// `zt` of the `total` inputs are; the half-width the census suggests for those.
    Mixed {
        half_width: f64,
        zt: usize,
        total: usize,
    },
}

/// The quantification window, in Q1 cycles, that `quant.q1_cycle_halfwidth = "auto"` takes on
/// a ZT Scan run (docs/37_ztscan.md, section 6).
pub const ZTSCAN_Q1_CYCLE_HALFWIDTH: usize = 4;

/// Heads `rt_im_train.multihead_calibration` uses when it is left to decide.
///
/// DeepLC's own default for `MultiHeadRidgeCalibration`, and the value both measured
/// acquisitions ran at. It never fits more head weights than half the reference, so a
/// small anchor set degrades to fewer heads rather than overfitting, which is why one
/// number serves runs with very different numbers of confident seed PSMs.
pub const DEFAULT_MULTIHEAD_HEADS: usize = 80;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RtImTrainConfig {
    pub calibration_method: CalibrationMethod,
    pub q_train: f64,
    /// Percentile of |obs - calibrated_pred| residuals for the RT window.
    pub p_rt: f64,
    pub rt_window_multiplier: f64,
    pub min_seed_for_calibration: usize,
    /// Relaxed `spectrum_q` cuts tried, in order, when fewer than
    /// `min_seed_for_calibration` target anchors pass `q_train`. Rungs at or below
    /// `q_train` are ignored; empty keeps the strict cut. When even the last rung is short,
    /// the multi-head calibration is skipped (the library keeps base-model retention times)
    /// instead of failing on an empty reference.
    pub anchor_q_ladder: Vec<f64>,
    /// LOESS span (fraction of points in each local fit).
    pub loess_span: f64,
    /// Robustness iterations of the RT LOESS (bisquare reweighting on six median absolute
    /// residuals). 0 (default) is the plain fit; 2 keeps a handful of false seed anchors
    /// from pulling the curve (single-cell runs: residuals of +14 to +82 s moved the
    /// calibration 2-3 s across the mid-gradient).
    pub loess_robust_iters: usize,
    /// Drop the anchors whose predicted iRT lies outside `[Q1 - 3 IQR, Q3 + 3 IQR]` of the
    /// anchors' predicted iRT before anything is fitted to them: the linear and LOESS fits,
    /// the window sizing (in-sample, held-out and local) and the composition correction all
    /// see the same filtered anchors. A few anchors with an absurd predicted iRT stretch the
    /// LOESS grid over the whole x range, so the gradient falls into one or two grid cells;
    /// `loess_robust_iters` reweights residuals and does not stop that. `cal.json` records
    /// `n_rt_outliers_removed` when anchors were removed. Default false: every anchor is
    /// fitted, as before. Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub anchor_x_filter: bool,
    /// Correct each candidate's calibrated RT for the composition-dependent residual that
    /// the predicted RT leaves (a per-run Huber regression of the anchors' residuals on
    /// charge 3, charge >= 4, length, internal K/R, His and Met-ox): on the single-cell
    /// Astral runs found charge-4 precursors elute 4.6-8.1 s before their calibrated
    /// prediction and 8-14% of them fell outside the window. The window width is unchanged;
    /// only its centre moves. Decoys share their target's composition, so their windows move
    /// with it. On by default since 2026-10-08.
    pub composition_correction: bool,
    /// Fallback fixed RT window in seconds when calibration cannot be fit.
    pub fallback_rt_window_s: f64,
    /// What a run gets when its seed leaves it without a calibration
    /// (docs/08_rt_im_train.md section 4i). `auto` (the default) is `library` on a run whose
    /// spectra carry per-peak 1/K0 and `unbounded` otherwise. `unbounded`: fewer than two RT
    /// anchors search every candidate over the whole gradient, and a run with 1/K0 but no
    /// ion-mobility calibration has no 1/K0 window, as before the key existed. `library`:
    /// such a run is searched in bounded windows from the library instead. The RT window is
    /// the library's `predicted_irt`, its 1st to 99th percentile mapped linearly onto the 1st
    /// to 99th percentile of the seed's observed retention times, with a half-width of
    /// `fallback_rt_gradient_fraction` of that span (`calibration_status`
    /// `fallback_library`); the 1/K0 window, on a run with 1/K0 whose ion mobility could not
    /// be calibrated (too few anchors at the seed's cut), is the library's `predicted_im`
    /// plus or minus `fallback_im_window`. Both are recorded in `cal.json`. `refuse`: a run
    /// with fewer than two RT anchors fails at `rt-im-train` rather than being searched over
    /// the whole gradient. Neither applies to a grouped run (`groups.window_groups > 1`),
    /// whose unbounded windows `groups.allow_unbounded_rt` governs. On by default on diaPASEF
    /// only (after 0.15.1): on single-cell HeLa diaPASEF plates whose seed left most cells
    /// without anchors it held precursors per run (1,282 -> 1,352 and 1,454 -> 1,453) and
    /// took the process-tree peak from 193 to 48 GB and 182 to 44 GB, one NN seed; no
    /// low-input entrapment set exists yet. Measured on 18
    /// calibrated single-cell diaPASEF runs: the confident anchors' residual to the map had
    /// a 99th percentile of 0.10-0.26 of the span, and their uncalibrated 1/K0 residual one
    /// of 0.054-0.081 (up to 0.145 on runs with 99-196 anchors). Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "FallbackWindows::is_auto")]
    pub fallback_windows: FallbackWindows,
    /// Under `fallback_windows = library`: the RT half-width as a fraction of the seed's
    /// observed retention-time span (1st to 99th percentile). Default 0.25; in (0, 1].
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_fallback_rt_gradient_fraction")]
    pub fallback_rt_gradient_fraction: f64,
    /// Under `fallback_windows = library`: the 1/K0 half-width around the library's
    /// `predicted_im`, in V s cm^-2. Default 0.07; > 0. Omitted from the canonical
    /// configuration at its default.
    #[serde(skip_serializing_if = "is_default_fallback_im_window")]
    pub fallback_im_window: f64,
    /// Fine-tune the DeepLC multitask model on this run's confident seed PSMs
    /// and rewrite the library's `predicted_irt` before RT calibration. Requires
    /// `predict_frag.deeplc_python` (the DeepLC interpreter). Off by default; the
    /// main use is library-input mode, where the base iRT comes from the imported
    /// library rather than a DeepLC prediction.
    pub finetune_deeplc: bool,
    /// Calibrate the DeepLC base model against this run's confident seed PSMs across this
    /// many of its best-correlating LC-setup heads, instead of fine-tuning.
    ///
    /// `null` (the default) is AUTOMATIC: [`DEFAULT_MULTIHEAD_HEADS`] heads when a DeepLC
    /// interpreter is available and `finetune_deeplc` is off, and nothing otherwise. `0`
    /// turns it off explicitly; any other number asks for exactly that many heads and is
    /// then a hard requirement, so a run without a `predict_frag.deeplc_python` fails
    /// rather than quietly doing without.
    ///
    /// Automatic rather than a plain number because a default that a native, Python-free
    /// run cannot satisfy would turn "no interpreter" from a supported configuration into
    /// a startup error, and because `finetune_deeplc` occupies the same slot: a
    /// configuration that asks for the fine-tune keeps it instead of being refused for a
    /// conflict it never wrote.
    ///
    /// `deeplc.predict` returns ONE of the model's 6,543 heads, the setup named by its
    /// `DEFAULT_TASK_NAME`, on that setup's gradient. The per-run LOESS then maps that
    /// column onto observed RT, and a smooth increasing curve can stretch and bend the
    /// axis but cannot reorder two peptides: whatever elution order that one setup
    /// produces survives into the calibrated result. Different chromatography reorders
    /// peptides, which is what the multitask model exists to represent, so the ordering is
    /// the part the curve cannot repair. `MultiHeadRidgeCalibration` ranks every head
    /// against this run's anchors, spline-calibrates the best ones and ridge-combines
    /// them. It never fits more head weights than half the reference, so a small anchor
    /// set degrades to fewer heads rather than overfitting.
    ///
    /// Measured on two acquisitions, six pooled runs each, at an unchanged empirical decoy
    /// fraction of 0.0100 in every arm (`docs/08_rt_im_train.md` section 4d): AIF +4.8%
    /// peptides, Astral +14.3%, protein groups +2.4% and +7.1%. The mechanism is ordering,
    /// not thresholds -- fewer candidates reach rescore and more of them are real -- and
    /// the cost is 1.4x to 1.7x wall clock, because the calibration is fitted against a run's
    /// own anchors. Under `experiment.rt_library_scope = first_run_only` (the default) the
    /// first run of an experiment fits it and the others reuse the adapted library.
    pub multihead_calibration: Option<usize>,
    /// Which anchors the multi-head calibration of the run that adapts the library is
    /// fitted on. `seed` is the run's confident seed PSMs at `q_train`. `search` adds a
    /// bootstrap pass on that run: the seed-anchored library is searched (rt-im-train,
    /// extract, features, compete and a single-run rescore, in `<run>/rt_bootstrap/`), the
    /// targets at `precursor_q <= q_train` of that search become the anchors (observed RT =
    /// `apex_rt`), the multi-head calibration is refitted on them, and the run is searched
    /// again on the refitted library. `auto` (the default since 2026-10-12) chooses per
    /// adapting run: `search` when its seed search found fewer than
    /// `multihead_search_below` anchors (distinct target base peptides at `q_train`, the
    /// count `rt_im_train::plan_anchors` makes) or had to relax `q_train` through
    /// `anchor_q_ladder` to find enough, and on every run whose spectra carry 1/K0
    /// (diaPASEF, whatever its anchor count), else `seed`. Under `run-experiment` with
    /// `experiment.rt_library_scope = first_run_only` only the first run adapts the library,
    /// so only it is ever searched twice; under `per_run` every run decides for itself. The
    /// per-run LOESS still fits on the seed anchors.
    ///
    /// Measured through the engine (2026-10-12, three NN seeds per arm, entrapment FDP
    /// unchanged or lower in every set): the gain falls as the seed anchors rise. Single-cell
    /// Astral HeLa, 1,249 seed anchors: +5.1% real precursors at entrapment FDP 1%; a
    /// 216-cell single-cell plate (100-250 seed anchors per cell): +7.8% / +5.5% precursors;
    /// Orbitrap AIF E. coli entrapment, 5,025: +0.9%; ProteoBench Astral entrapment, 13,786:
    /// +0.46%. On diaPASEF the gain does not fall with the anchor count (2026-10-14): the six
    /// 60 min HYE runs of the ProteoBench diaPASEF module, 11,144 seed anchors, +5.7% peptides
    /// and +6.5% ProteoBench ions (one seed); the 15 min E. coli run, 4,639 seed anchors,
    /// +0.6% peptides over three seeds with the entrapment FDP 0.43% against 0.46%; hence the
    /// 1/K0 rule. The cost is a fixed extract-to-rescore pass and a second library prediction
    /// on the adapting run, which reads the DeepLC projection cache the first one wrote: +63
    /// s on a single-cell run, +4 to 5 min (+51% wall) on a three-run bulk Astral experiment
    /// with a 17M-row library. `auto` buys the large gain where seed anchors are scarce and
    /// leaves bulk runs at their previous speed (`docs/08_rt_im_train.md` section 4f).
    ///
    /// Fewer search anchors than `min_seed_for_calibration` (distinct target base peptides)
    /// or a failure anywhere in the bootstrap pass keeps the seed-anchored library, with a
    /// warning. Where no multi-head calibration runs (no DeepLC interpreter, a native
    /// retention-time source, `finetune_deeplc`, `multihead_calibration = 0`) or for a
    /// grouped run (`groups.window_groups > 1`), `auto` is `seed`; an explicit `search` is
    /// refused there by validation, or inert with a warning under the automatic head count.
    /// The default, `auto`, is omitted from the canonical configuration, so the config hash
    /// of every configuration that does not set the field is unchanged.
    #[serde(skip_serializing_if = "MultiheadAnchors::is_auto")]
    pub multihead_anchors: MultiheadAnchors,
    /// Under `multihead_anchors = auto`: an adapting run whose seed search found fewer
    /// target anchors than this (distinct target base peptides at `q_train`) uses search
    /// anchors. Chosen between the measured points: 1,249 seed anchors gained +5.1%, 5,025
    /// gained +0.9% (`docs/08_rt_im_train.md` section 4f). `0` makes `auto` behave as `seed`
    /// except on a run that had to relax `q_train`. Ignored under `seed` and `search`.
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_multihead_search_below")]
    pub multihead_search_below: usize,
    /// On spectra with 1/K0: when the seed search is short of anchors and the retention-time
    /// anchor cut is relaxed through `anchor_q_ladder` (fewer than
    /// `min_seed_for_calibration` distinct target base peptides at `q_train`, enough at a
    /// relaxed rung), the ion-mobility anchors and the seed's fragment mass calibrants follow
    /// the same relaxed cut, instead of staying at `search_seed.fdr_seed`. A seed still short
    /// at the last rung keeps the seed's cut for both. One extra high-scoring decoy can
    /// move a hard run's seed q floor past 1% and leave it with no target at the seed cut, so
    /// the retention time is calibrated at the relaxed cut while ion mobility stays
    /// uncalibrated (no 1/K0 window) and the mass calibration keeps 0 ppm and the search
    /// tolerance. A seed that reaches the cut is unchanged, and so is every run without 1/K0.
    /// Default on (0.16.0, measurement pending; docs/08_rt_im_train.md section 4j). Omitted
    /// from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_true")]
    pub relax_im_mass_anchors: bool,
    /// On spectra with 1/K0, on a run that took the bootstrap pass (`multihead_anchors`):
    /// the final pass takes its ion-mobility calibration and 1/K0 window (anchors and the
    /// `seed_decoy_corrected` sizing) and its fragment mass calibration from the bootstrap
    /// search's PSMs at `q_train` (1%), not from the seed. The bootstrap pass writes them in
    /// the seed's column shape (`rt_bootstrap/recal_psms.parquet`, observed 1/K0 = the
    /// extraction's `apex_im`) with a `masscal.json` fitted on the fragment deviations at
    /// each confident target's apex scan, as the seed fits its own. The 1/K0 window is never
    /// narrower than the bootstrap pass's calibrated one, which bounded what that pass could
    /// observe. The retention-time LOESS keeps the seed anchors. Only the bootstrap pass of
    /// the same invocation counts: a recalibration an earlier invocation left in the
    /// directory is cleared and never read. Fewer than `min_seed_for_calibration` confident
    /// targets with a 1/K0, an unreadable table or mass calibration, or any other failure,
    /// keeps the seed's calibrations with a warning. Opt-in, default off (0.16.0): it fires on
    /// every run that takes the bootstrap pass, including well-anchored bulk runs, where it
    /// cost real entrapment precursors (docs/08_rt_im_train.md section 4k). Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub bootstrap_im_mass_anchors: bool,
    /// DeepLC fine-tune training epochs (passed to `deeplc_finetune.py --epochs`).
    /// Early stopping with `finetune_patience` usually halts before this cap, so it
    /// is an upper bound rather than a fixed count. Only used when `finetune_deeplc`.
    pub finetune_epochs: usize,
    /// DeepLC fine-tune early-stopping patience (`--patience`): epochs without
    /// validation-loss improvement before stopping. Only used when `finetune_deeplc`.
    pub finetune_patience: usize,
    /// DeepLC fine-tune batch size (`--batch`). 0 (default) auto-scales to the confident
    /// seed size so each epoch has >= ~30 gradient steps; a fixed large batch underfits
    /// small seeds (a ~4k-peptide reference at batch 512 is ~8 steps/epoch and never
    /// converges). Only used when `finetune_deeplc`.
    pub finetune_batch: usize,
    /// Adaptive RT window (sensitivity_plan spec 03 §3.5, backlog P3.2/P3.3):
    /// instead of one global residual-percentile half-width for every candidate,
    /// bin the calibration anchors by calibrated RT and give each candidate the
    /// LOCAL residual percentile of its RT region, clamped to
    /// `[rt_window_min_s, fallback_rt_window_s]` and scaled by
    /// `rt_window_multiplier`. A fixed window is simultaneously too wide for
    /// well-calibrated regions and too narrow for poorly-calibrated ones; this
    /// tightens clean regions (less interference) and widens noisy ones (more
    /// recall). Empty/sparse bins fall back to the global width. Default false.
    pub adaptive_rt_window: bool,
    /// Number of equal-width calibrated-RT bins for the adaptive window.
    pub adaptive_rt_bins: usize,
    /// Widen-only local RT window: for every calibrated RT, the `local_window_anchors`
    /// anchors nearest in calibrated RT give a signed-residual quantile on each side
    /// (`(1 - p_rt) / 2` early, `(1 + p_rt) / 2` late) times `local_window_multiplier`, and
    /// each side of the window becomes the larger of that and the global `w_rt`, capped at
    /// `fallback_rt_window_s`. Where the predicted retention time loses the elution order
    /// (typically the gradient ends) the anchors' residuals are one-sided and large, and the
    /// window widens on that side only; elsewhere it stays the global window. Default 100
    /// since 2026-10-08; 0 is off. An explicit `adaptive_rt_window` takes its place: the
    /// local window is then not used.
    pub local_window_anchors: usize,
    /// Write `run_windows.parquet` with Float32 window columns (`rt_pred_cal`, `rt_lo`,
    /// `rt_hi`, `im_pred_cal`, `im_lo`, `im_hi`; schema version 2) instead of Float64. Off
    /// by default. About half the size of the table, which on a large library is the widest
    /// file of a run (one row per library precursor, targets and decoys). Extract takes the
    /// fitted windows in memory at full precision, so its candidates are unchanged; the
    /// readers of the file (retrace, the prescreen, the prescan, `mumdia mobilogram`, a
    /// standalone `extract`) widen the stored values, which are rounded to float32 (a
    /// relative 6e-8, far below any window width). Every reader takes both versions.
    #[serde(skip_serializing_if = "is_false")]
    pub run_windows_f32: bool,
    /// Multiplier on the local one-sided quantiles of `local_window_anchors`. Must be > 0.
    pub local_window_multiplier: f64,
    /// Lower clamp (seconds) for any RT half-window (the existing 1 s floor).
    pub rt_window_min_s: f64,
    /// Size `w_rt` from HELD-OUT residuals instead of in-sample ones. A fraction of
    /// anchor peptides (`base_peptide_id % 1000 < round(frac*1000)`, so the split is
    /// deterministic and shared with `deeplc_finetune.py`) is excluded from the sizing
    /// fit and, when `finetune_deeplc` runs, from the fine-tune reference; `w_rt` is
    /// then the residual percentile of those held-out anchors against the fit they
    /// never entered. The final calibration curve still uses every anchor. In-sample
    /// sizing underestimates the tail and rewards a memorizing RT model with a window
    /// it does not deserve (measured: it inverted the 4.0.0a2/4.1.0 ranking); held-out
    /// sizing measured +0.9% peptides with DeepLC 4.1.0 and -1.5% with 4.0.0a2 on the
    /// AIF benchmark, both at 0.98% decoy, so enable it only with a generalizing RT
    /// model. 0.0 (default) keeps in-sample sizing; at most 0.9. Mutually exclusive with
    /// `adaptive_rt_window`. Benchmark-gated; do not default on.
    pub window_holdout_frac: f64,
    /// Where an imported library's `predicted_irt` comes from. `auto` (the default)
    /// re-predicts every peptidoform with the DeepLC base model when
    /// `predict_frag.deeplc_python` is configured and keeps the imported values, with a
    /// warning, when it is not; `deeplc` requires the interpreter; `library` keeps the
    /// imported values. Ignored under `finetune_deeplc` (the fine-tune re-predicts every
    /// peptidoform itself) and in FASTA mode (predict-frag already produces DeepLC
    /// predictions). Measured on the AIF benchmark with calibration only and native_tda:
    /// 10,416 peptides at 1% from DeepLC 4.1.1 base predictions against 10,015 from the
    /// DIA-NN library iRT and 10,181 from a per-run fine-tune, with `w_rt` 343 s against
    /// 632 s and 472 s (docs/08 section 4c). `run-experiment` predicts once per experiment.
    pub library_irt: LibraryIrt,
    /// Ion-mobility calibration (docs/08_rt_im_train.md, "Ion-mobility calibration"): a
    /// charge with fewer anchors than this uses the global CCS fit rather than its own.
    /// The calibration runs only when the seed carries `observed_im` (spectra with 1/K0)
    /// and the library `predicted_im`. Default 50. Omitted from the canonical configuration
    /// at its default.
    #[serde(skip_serializing_if = "is_default_im_min_anchors_per_charge")]
    pub im_min_anchors_per_charge: usize,
    /// Percentile of the held-out |observed - calibrated| 1/K0 residuals that sizes the IM
    /// half-window `w_im`, as `p_rt` sizes `w_rt`. Default 0.95. Omitted from the canonical
    /// configuration at its default.
    #[serde(skip_serializing_if = "is_default_p_im")]
    pub p_im: f64,
    /// Multiplier on that percentile, and on the decoy-corrected seed estimate of
    /// `im_window_sizing = "seed_decoy_corrected"`. Default 1.3 since 2026-10-22 (1.0
    /// before). Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_im_window_multiplier")]
    pub im_window_multiplier: f64,
    /// Lower clamp of the IM half-window, in V s cm^-2. Default 0.005. Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_im_window_min")]
    pub im_window_min: f64,
    /// How `w_im` is sized: `seed_decoy_corrected` (default since 2026-10-22) or `anchors`
    /// (the previous default) ([`ImWindowSizing`]). Measured on diaPASEF
    /// immunopeptidomics, two HYE acquisitions and an E. coli entrapment run. Omitted from
    /// the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_im_window_sizing")]
    pub im_window_sizing: ImWindowSizing,
    /// Highest seed `spectrum_q` a PSM enters `seed_decoy_corrected` sizing with. Default
    /// 0.1, where the estimate had settled on every run measured (0.05 to 0.3 checked).
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_im_window_sizing_q")]
    pub im_window_sizing_q: f64,
    /// Worker processes for the whole-library DeepLC prediction: the multi-head
    /// calibration, the base-model re-prediction under `library_irt`, and the prediction
    /// after `finetune_deeplc` (`deeplc_finetune.py --shards`). The calibration or the
    /// fine-tuned model is fitted once and handed to every process, and each process
    /// predicts a contiguous slice of the unique sequences cut at a multiple of the
    /// 100,000-sequence prediction call, so it makes the calls one process would have made.
    /// The thread budget (the engine's thread count after the DeepLC thread cap) is divided
    /// evenly, so `K` processes get `budget / K` torch threads each. `0`, the default since
    /// 2026-09-27, is automatic: one process per 8 threads of the budget, so a budget of 8
    /// or fewer threads (a desktop under the DeepLC thread cap) is one process, as before.
    /// `1`, the previous default, is always one process. A GPU always gets one process.
    ///
    /// Measured before the default changed (EPYC 9354, 128 threads, a budget of 64 capped
    /// threads, so 8 processes of 8): a six-run Astral experiment 26:00 -> 18:02, a five-run
    /// Orbitrap AIF experiment 29:47 -> 21:04 and an entrapment run 6:27 -> 3:32. The adapted
    /// library moved in 413 and 414 of 10,881,402 rows by at most 0.05 and 0.42 s (298 of
    /// 5,828,348 by at most 1.8 s on the entrapment library), with the same 80 heads, and the
    /// peptides at 1% moved by -0.09%, -0.04% and -0.05% over 10 seeds each, inside the seed
    /// spread, at an unchanged entrapment FDP (0.988 -> 0.984%). On the one desktop measured
    /// before (an i9, docs/08, "Sharded whole-library prediction") the forward pass
    /// dominated at 8 threads or fewer and scaled with threads inside one process, so four
    /// processes of two threads were no faster than one of eight: there the automatic count
    /// is one process. With `K`
    /// processes at the same threads each as one process the `predicted_irt` column is
    /// bit-identical (`tests/python/test_deeplc_predict.py`). At the same engine thread
    /// count the fit is the same, but each process predicts on `budget / K` threads
    /// instead of `budget`, and torch's CPU kernels round differently at a different thread
    /// count: most rows move in the last bits, and under the multi-head calibration a few
    /// sequences at the edge of the reference range move by up to about two minutes (129 s
    /// measured, docs/13, "DeepLC thread cap"). A sharded run is therefore float-equivalent
    /// to an unsharded one, not bit-identical. Each process is its own Python process with
    /// torch and DeepLC loaded (0.57 GB resident after the model load on the desktop
    /// measured, of which the model is about 35 MB), and this step can hold the
    /// process-tree peak.
    pub deeplc_predict_shards: usize,
    /// Directory for DeepLC's run-independent trunk projection (`deeplc_finetune.py
    /// --projection-cache`). `"auto"` (the default since 2026-09-28): `deeplc_projections/`
    /// under the engine's cache root (`MUMDIA_CACHE_DIR`, else the per-user cache
    /// directory, as for `predict_frag.library_cache`). A path: that directory. `null` or
    /// `"off"`: off, the behaviour before 2026-09-28. The two caches share the
    /// `MUMDIA_CACHE_MAX_GB` bound (default 100 GiB, least recently used entries removed
    /// first).
    ///
    /// Calibrated RT is `ridge(spline_h(head_h(proj(trunk(x)))))` over the selected heads,
    /// and only the head selection, the splines and the ridge depend on a run. The
    /// projection, 64 float32 per sequence, depends on the sequence and the model alone, yet
    /// every multi-head calibration and base-model re-prediction recomputed it, which is
    /// essentially the whole of the step (10:41 of the HYE multi-head step at 96 threads).
    /// Set, the first call over a sequence list writes `<dir>/<key>/projections.npy` (the
    /// key covers the DeepLC version, the model file and the exact list; 256 B per
    /// sequence, about 1.26 GB for HYE's 4.91M) and later calls over the same list read it
    /// and evaluate only the heads they need: `rt_library_scope = per_run`, every rerun of
    /// an experiment, and the bands of `groups.rt_adaptation = once_per_run` across runs.
    /// A miss computes the projection in the prediction's own shard plan
    /// (`deeplc_predict_shards`), each shard filling its rows of the entry's file, and the
    /// heads are evaluated from the projection in the same plan on a miss and a hit alike.
    /// Measured on server A (128 threads, whole runs, DeepLC 4.5.0): an Orbitrap AIF entrapment
    /// run 3:15 without the cache, 3:16 on a miss, 0:56 on a hit; an Astral run on the HYE
    /// library 5:14, 5:42 and 2:33. In one process the miss had taken 6:28 and 11:29.
    /// Base model only: a fine-tune has no factored head and ignores it.
    ///
    /// Needs DeepLC 4.5.0 or newer, which added the factored prediction matrix it reads, and
    /// 4.5.0 is the engine's floor since 2026-09-28. A later release that moves that private
    /// API makes the worker record why in the summary, write nothing and predict exactly as
    /// without it; it warns only when the directory was named explicitly, since `"auto"`
    /// asks for the cache wherever it is available.
    ///
    /// Float-equivalent, not bit-identical: the heads are evaluated in numpy from the cached
    /// factors instead of in torch. Measured with DeepLC 4.5.0 on CPU: the base-model
    /// re-prediction bit-identical on every row of the smoke library (3,820 rows) but not in
    /// general (on the 572-row test fixture 109 rows moved, by at most 1.5e-5 s); the
    /// multi-head calibration bit-identical on 3,782 of those rows and within 7.6e-6 s on
    /// the rest, and on a synthetic 572-row library with sequences outside the anchors'
    /// range 402 rows identical and 7 above 1e-3 s, the largest 3.7 s, which is the spline
    /// edge amplification a thread-count change shows too (docs/13). A hit took 0.12 s
    /// against 7.0 s for the prediction. Validate at scale as a DeepLC version change:
    /// per-row max |delta predicted_irt|, the selected heads, and peptides at 1% inside the
    /// seed spread on two acquisitions. That gate ran before it became the default (DeepLC
    /// 4.5.0, multi-head calibration, 10 NN seeds a run): an Orbitrap AIF entrapment run gave
    /// the same peptides at 1% seed for seed with and without the cache (mean 10,131.5, FDP
    /// 0.984% either way), and an Astral run -0.016% (81,167.0 -> 81,154.0, Welch t -0.18).
    /// Hits there took the entrapment run from 8:04 to 1:40 and the Astral run from 12:46
    /// to 5:12.
    pub deeplc_projection_cache: Option<String>,
    /// Scanning-quadrupole spectra (SCIEX ZT Scan DIA read with
    /// `convert.isolation_half_width`): calibrate the Q1 dimension on the confident seed
    /// PSMs (`stages::q1cal`). For each anchor's strongest library fragments, the matched
    /// intensity in every Q1 step near its precursor over the cycles around its seed scan
    /// gives the fragment's observed Q1 centre; the expected centre is that of the
    /// transmission, summed over the precursor's isotopes weighted by their abundance. The
    /// window-centre offset is fitted as a smooth function of precursor m/z (and of
    /// fragment m/z and retention time when they reduce the residuals), with the effective
    /// half-width and edge width, and written to `cal.json` (`q1_calibration`), with the
    /// residual distribution in steps before and after and which reading of the target
    /// (centre or edge) fits; `extract.q1_fragments` and `features.q1_deconvolved` decide
    /// with it. Refused on any other layout, on spectra with 1/K0 and with
    /// `groups.window_groups > 1`. `"auto"` (the default since 0.12.0): on for a ZT Scan
    /// search unless `groups.window_groups > 1` or `extract.q1_fragments = false` leave
    /// nothing to read it, off for every other search
    /// ([`ZtSwitch`], docs/37_ztscan.md, "Automatic for ZT Scan files"; docs/08_rt_im_train.md,
    /// section 4h). Omitted from the canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_calibrate: ZtSwitch,
}

/// Source of `predicted_irt` for an imported library; see `RtImTrainConfig::library_irt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryIrt {
    #[default]
    Auto,
    Library,
    Deeplc,
}

/// Anchors of the multi-head calibration; see `RtImTrainConfig::multihead_anchors`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiheadAnchors {
    /// `search` when the adapting run's seed search is short of anchors
    /// (`RtImTrainConfig::multihead_search_below`) or its spectra carry 1/K0, else `seed`.
    #[default]
    Auto,
    /// The run's confident seed PSMs (`spectrum_q <= q_train`).
    Seed,
    /// The confident targets of a bootstrap search of the run on the seed-anchored library
    /// (`precursor_q <= q_train`, observed RT = `apex_rt`).
    Search,
}

impl MultiheadAnchors {
    /// The default. Omitted from the canonical configuration, so a configuration that does
    /// not set the field keeps its config hash.
    pub fn is_auto(&self) -> bool {
        matches!(self, MultiheadAnchors::Auto)
    }
}

/// `ExtractConfig::gate_support_peaks` at its default, which the canonical configuration
/// omits.
fn is_default_gate_support_peaks(v: &usize) -> bool {
    *v == ExtractConfig::default().gate_support_peaks
}

/// `RtImTrainConfig::multihead_search_below` at its default, which the canonical
/// configuration omits.
fn is_default_multihead_search_below(v: &usize) -> bool {
    *v == RtImTrainConfig::default().multihead_search_below
}

impl RtImTrainConfig {
    /// The seed `spectrum_q` up to which search-seed records `observed_im` for every PSM
    /// (targets and decoys): `Some(im_window_sizing_q)` under `seed_decoy_corrected`, `None`
    /// otherwise, when only the confident targets carry it.
    pub fn seed_observed_im_q(&self) -> Option<f64> {
        (self.im_window_sizing == ImWindowSizing::SeedDecoyCorrected)
            .then_some(self.im_window_sizing_q)
    }

    /// What search-seed needs to relax its mass calibrants with the retention-time anchor
    /// cut (`relax_im_mass_anchors`): this configuration when the key is on, `None` when off.
    pub fn seed_anchor_ladder(&self) -> Option<&RtImTrainConfig> {
        self.relax_im_mass_anchors.then_some(self)
    }

    /// How many LC-setup heads this run should calibrate over: 0 when it should not.
    ///
    /// The single place that turns the configured value into a decision, so the two
    /// orchestrators and the `library_irt` predicate below cannot disagree about whether
    /// multi-head is running. `has_deeplc` is whether an interpreter actually resolved,
    /// which is only known after discovery.
    ///
    /// `finetune_deeplc` wins its own slot rather than colliding with the default: both
    /// adapt the same step against the same anchors, and a configuration that asked for
    /// the fine-tune asked for it on purpose. Asking for BOTH explicitly is still refused
    /// by validation.
    /// `deeplc_rt_source` is [`Config::deeplc_rt_source`]: whether this run's library
    /// retention times come from DeepLC at all. The AUTOMATIC default is scoped to that,
    /// because multi-head calibration replaces the library's iRT with DeepLC predictions
    /// fitted to this run, and doing that to a configuration that asked for the NATIVE
    /// retention-time model would change its RT source for no reason other than an
    /// unrelated interpreter being discoverable. An EXPLICIT count ignores the scope:
    /// asking for it is asking for it.
    pub fn multihead_heads(&self, has_deeplc: bool, deeplc_rt_source: bool) -> usize {
        if self.finetune_deeplc || !has_deeplc {
            return 0;
        }
        match self.multihead_calibration {
            Some(n) => n,
            None if deeplc_rt_source => DEFAULT_MULTIHEAD_HEADS,
            None => 0,
        }
    }

    /// Whether an imported library's `predicted_irt` is re-predicted with the DeepLC base
    /// model before RT calibration. False in FASTA mode, under a fine-tune (which
    /// re-predicts by itself), under `library_irt = library`, and under `auto` without a
    /// DeepLC interpreter (the orchestrator warns in that case). `deeplc` without an
    /// interpreter is a preflight error, so it resolves to true here.
    pub fn repredicts_library_irt(&self, library_input: bool, has_deeplc: bool) -> bool {
        if !library_input || self.finetune_deeplc {
            return false;
        }
        let would_be_deeplc = match self.library_irt {
            LibraryIrt::Library => false,
            LibraryIrt::Deeplc => true,
            LibraryIrt::Auto => has_deeplc,
        };
        // Multi-head calibration re-predicts the library itself, from the same base model
        // and against this run's anchors, so a base-model re-prediction before it is 27
        // minutes of work whose only output it overwrites. The scope is passed in as
        // `would_be_deeplc` rather than recomputed, which is what keeps this non-circular.
        if would_be_deeplc && self.multihead_heads(has_deeplc, true) > 0 {
            return false;
        }
        would_be_deeplc
    }
}
impl Default for RtImTrainConfig {
    fn default() -> Self {
        Self {
            calibration_method: t(),
            q_train: 0.01,
            p_rt: 0.95,
            rt_window_multiplier: 1.0,
            min_seed_for_calibration: 50,
            anchor_q_ladder: vec![0.02, 0.05],
            loess_span: 0.3,
            loess_robust_iters: 0,
            anchor_x_filter: false,
            composition_correction: true,
            fallback_rt_window_s: 120.0,
            fallback_windows: FallbackWindows::Auto,
            fallback_rt_gradient_fraction: 0.25,
            fallback_im_window: 0.07,
            finetune_deeplc: false,
            multihead_calibration: None,
            multihead_anchors: MultiheadAnchors::Auto,
            multihead_search_below: 2500,
            relax_im_mass_anchors: true,
            bootstrap_im_mass_anchors: false,
            finetune_epochs: 25,   // deeplc_finetune.py default
            finetune_patience: 10, // deeplc_finetune.py default
            finetune_batch: 0,     // 0 = auto-scale to seed size
            adaptive_rt_window: false,
            adaptive_rt_bins: 12,
            local_window_anchors: 100,
            run_windows_f32: false,
            local_window_multiplier: 1.0,
            rt_window_min_s: 1.0,
            window_holdout_frac: 0.0,
            library_irt: LibraryIrt::Auto,
            im_min_anchors_per_charge: 50,
            p_im: 0.95,
            im_window_multiplier: 1.3,
            im_window_min: 0.005,
            im_window_sizing: ImWindowSizing::SeedDecoyCorrected,
            im_window_sizing_q: 0.1,
            deeplc_predict_shards: 0,
            deeplc_projection_cache: Some("auto".to_string()),
            q1_calibrate: ZtSwitch::Auto,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExtractConfig {
    /// Isolation windows probed per batch before the candidates no later window can touch
    /// are scored and written. `None` (the default) uses the rayon thread count capped at
    /// 16, and at 4 on spectra that carry 1/K0 (diaPASEF), and half that on a run whose RT
    /// windows are the library fallback of `rt_im_train.fallback_windows` (a run without
    /// anchors, docs/08_rt_im_train.md section 4i), never below 1. The hit accumulator holds the
    /// windows in flight, so this sets the stage's peak almost linearly: on the HYE benchmark
    /// at 32 threads, 32 in flight is 24.65 GiB, 16 is 16.57 GiB and 8 is 12.31 GiB, with
    /// identical output (docs/27 section 3.10). A diaPASEF run has few, dense window groups,
    /// and one 60 min HYE run at 20 threads took 45.1 GiB at 16, 31.9 at 8 and 21.4 at 4,
    /// fastest at 4, with identical output (docs/35_diapasef.md section 16). It is a memory
    /// knob only: each window is probed in parallel over sub-ranges of its candidates, so a
    /// small batch still uses every thread. Set 8 or 4 on a memory-bound machine. Not a
    /// sensitivity knob. It does move the chromatogram table's parquet row
    /// group boundaries, which follow the flush batches, so two runs at different settings
    /// produce files that differ byte for byte while holding the same rows in the same
    /// order with the same values (measured on one band: 29,028,466 rows, 10.4 billion
    /// trace elements, every per-column sum equal). Compare values, not bytes, across
    /// settings.
    pub windows_in_flight: Option<usize>,
    /// Refuse an extraction whose hit store is estimated, before anything is probed, to
    /// hold more than this many GiB at once. Unset (the default) is `auto`: the machine's
    /// physical memory (the tightest cgroup limit on the process's path when smaller: a
    /// container's, or a SLURM or systemd job's), checked only once the estimate passes 4 GiB, and no check when the memory cannot be read. `0`
    /// turns the check off; a number is a ceiling of your own. Under `groups.parallel` each
    /// band in flight gets its share of the ceiling.
    ///
    /// The estimate is the stage's largest structure, the fragment-peak matches each window
    /// collects, for the windows held at once: a batch of `windows_in_flight` on the
    /// streamed path, the whole run under a two-pass peak claim, the contested features or
    /// the bucketed matcher. Per window it sums, over (a sample of) the candidates the
    /// window reaches, their fragments times the peaks of the window's scans inside their
    /// RT (and 1/K0) windows times the chance that a peak falls within the fragment
    /// tolerance, with the peaks spread evenly over the log m/z span of the scans, at 20
    /// bytes a match. It is an order-of-magnitude estimate, logged on every run
    /// (`extract: estimated hit store`), not a prediction of the peak RSS.
    ///
    /// The case it exists for is an all-ion layout: spectra whose isolation window is the
    /// whole m/z range, so that every spectrum reaches every candidate and nothing can be
    /// written before the end of the run. A SCIEX ZT Scan DIA run converted without
    /// isolation offsets was such a layout (one window, 2.15 million spectra) and grew past
    /// 521 GB in extract before it was killed. Not part of the canonical configuration: it
    /// changes whether the stage runs, not what it computes.
    #[serde(skip_serializing)]
    pub max_footprint_gib: Option<f64>,
    /// Bound the fragment-peak matches the streamed extraction holds at once to about this
    /// many GiB (docs/09_extract.md, "Bounded hit memory"). When a batch of
    /// `windows_in_flight` is estimated (as for `max_footprint_gib`) to hold more, its
    /// candidate sub-ranges are cut into smaller pieces and probed in waves that fit the
    /// budget, each finished before the next starts. Every table is the same byte for byte at
    /// any budget: the candidates are written in the same batches, so only the memory and
    /// the wall clock change. Unset (the default) or `0`: no bound of its own, only the one
    /// `memory_budget_gib` derives. Under `groups.parallel` each band in flight gets its
    /// share. The floor is one candidate per piece, and under a per-peak `peak_claim`
    /// (`winner_predicted_intensity`, `proportional`) one window, which is not cut. Not part
    /// of the canonical configuration.
    #[serde(skip_serializing)]
    pub hit_budget_gib: Option<f64>,
    /// Bound the whole extraction's resident memory, not only its hit store, to this many
    /// GiB (docs/09_extract.md, "Memory budget"). Once the library, the spectra and the RT
    /// windows are loaded their bytes are known, and the rest of the budget becomes the hit
    /// budget (`hit_budget_gib`, the smaller of the two when both are set), read against
    /// twice the estimated matches until a batch has measured how far the estimate reads
    /// low. The footprint guard then compares the corrected estimate (what is loaded plus
    /// the bounded hit store) with the budget. Every table is the same byte for byte: only
    /// the memory and the wall clock change. The budget is the process's extractions
    /// together: each takes its share of the run-experiment chains and the `groups.parallel`
    /// bands in flight. `"auto"`: 0.7 of the memory the process can count on (what it holds
    /// plus what the system or its cgroup still has). A corrected estimate past an `auto`
    /// budget is a warning, past a number a refusal. Unset is `"auto"` (the default since
    /// 0.16.0; off before, when an oversized extraction ran until the system killed it);
    /// `0` or `null`: off. Without a memory reading `"auto"` is off. Not part of the
    /// canonical configuration.
    #[serde(skip_serializing)]
    pub memory_budget_gib: MemoryBudget,
    /// Scanning-quadrupole spectra: decide for every library fragment of an accepted
    /// candidate whether its signal belongs to the candidate's precursor (`stages::q1frag`,
    /// psms_extracted v6). For each fragment the matched intensity is read in every Q1 step
    /// whose calibrated window reaches the precursor (plus two steps either side) over the
    /// seven cycles around the apex: an RT x step patch, with every step kept apart. One Q1
    /// centre and width shared by the candidate's fragments are fitted to the patch with a
    /// height per fragment, each fragment's own centre and residual are read against it, and
    /// its 2D correlation with the other fragments' elution times the expected transmission;
    /// a fragment is then `belongs`, `interfered` or `absent` by tolerances
    /// `rt_im_train.q1_calibrate` learns from the confident seed PSMs, and the fit is
    /// repeated once on the fragments that belong. Writes per row the decision of every
    /// library fragment (`q1f_frag_*` lists) and its summary (`q1f_*`), which
    /// `features.q1_fragment_features`, `retrace.q1_repick` and `rescore.shadow_q1` read.
    /// Needs `rt_im_train.q1_calibrate` and spectra_ms2 v3 (a run converted with
    /// `convert.isolation_half_width`); refused on any other layout and on spectra that
    /// carry 1/K0. `"auto"` (the default since 0.12.0): on for a ZT Scan search with the Q1
    /// calibration on, off for every other search
    /// ([`ZtSwitch`]; docs/09_extract.md, "Per-fragment Q1 decisions"). Omitted from the
    /// canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_fragments: ZtSwitch,
    /// Scanning-quadrupole spectra: write every accepted candidate's traces once more, on Q1
    /// cycles, into `chromatograms_q1.parquet` beside the chromatograms (`stages::q1trace`): one
    /// point per cycle per fragment, the least-squares amplitude of its covering steps under its
    /// calibrated expected Q1 profile, at the retention time of the cycle's step nearest the
    /// precursor's expected Q1 centre, with each fragment's Q1 decision as a `q1_class` column
    /// (chromatograms schema 5 in layout 1, 6 in layout 2). For drawing and for analysis: no
    /// stage reads it, so every other table is unchanged (reading elution on cycles instead of
    /// the interleaved steps measured 1.2-4.7% fewer identifications, docs/37_ztscan.md, section
    /// 15). It costs about 3% of a run's wall time and 7.7 GB on a 15 min ZT Scan run. Needs
    /// `extract.q1_fragments`. Opt-in since 0.16.0: `"auto"` (the default) is off for every
    /// search, a ZT Scan search included (it was on there before), and only `true` writes
    /// the table, for drawing ([`ZtSwitch`], docs/37_ztscan.md, "Automatic for ZT Scan files"). Omitted
    /// from the canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_traces: ZtSwitch,
    /// What `stages::q1frag` read from the run's `cal.json` (`q1_calibration`) under
    /// `q1_fragments`: the calibrated window and the decision tolerances, set by `run` /
    /// `run-experiment` (and `mumdia extract --q1-cal`) before extract. Never read from a
    /// configuration file.
    #[serde(skip)]
    pub q1_model: Option<Q1FragModel>,
    /// `retrace.q1_repick`, handed to extract by the same callers (the re-pick runs inside
    /// extract, where the Q1 patches are read). Never read from a configuration file.
    #[serde(skip)]
    pub q1_repick: bool,
    /// `retrace.q1_repick_peaks`, handed to extract with `q1_repick`. Never read from a
    /// configuration file.
    #[serde(skip)]
    pub q1_repick_peaks: usize,
    /// What extract read from the run's `cal.json` under `features.q1_deconvolved`: the tolerance
    /// (steps) the Q1 calibration learned. Set by `run` / `run-experiment` (and `mumdia
    /// extract --q1-cal`). Never read from a configuration file.
    #[serde(skip)]
    pub q1_dec_tol_steps: Option<f64>,
    /// `features.q1_precursor`, handed to extract by the same callers: extract reads the
    /// unfragmented precursor's isotopes in each row's Q1 patch (`stages::q1score`,
    /// psms_extracted v8). Never read from a configuration file.
    #[serde(skip)]
    pub q1_precursor: bool,
    /// `features.q1_multiscale`, handed to extract by the same callers: extract writes the
    /// multi-scale Q1 scores of each row's patch (`stages::q1score`, psms_extracted v8).
    /// Never read from a configuration file.
    #[serde(skip)]
    pub q1_multiscale: bool,
    /// `features.q1_deconvolved`, handed to extract by the same callers: extract reads the
    /// Q1-deconvolved evidence at each row's apex (`stages::q1dec::row_evidence`,
    /// psms_extracted v8). Never read from a configuration file.
    #[serde(skip)]
    pub q1_dec_features: bool,
    /// Fewest consecutive scan groups over which `presence_min_coelution` fragments must be
    /// present (the co-elution run) for a candidate to be accepted; values below 1 read as 1.
    /// `min_coelution_run` floors the same run, so the larger of the two applies.
    pub fixed_scan_window: usize,
    /// Fragment tolerance in ppm. At least 0.01: the fragment index has one bin per
    /// tolerance width.
    pub frag_tol_ppm: f64,
    /// MS1 precursor tolerance in ppm. Unset (`null` or `"auto"`, the default) it is
    /// [`PREC_TOL_PPM_IM`] (10) on spectra that carry per-peak 1/K0 and [`PREC_TOL_PPM`] (3)
    /// otherwise ([`ExtractConfig::prec_tol_ppm_for`]); an explicit value always wins.
    /// `run` and `run-experiment` resolve it before hashing when every input is a diaPASEF
    /// `.d` ([`Config::resolve_prec_tol_ppm`]), so the manifest records 10; a standalone
    /// `extract` resolves it from the reader `convert` recorded. Unset is written as 3 in the
    /// canonical configuration, so the config hash of a search without 1/K0 is unchanged.
    /// 10 on diaPASEF is part of the diaPASEF default with `convert.tdf_ms1_denoise` off
    /// (docs/35_diapasef.md section 16).
    #[serde(
        deserialize_with = "de_prec_tol_ppm",
        serialize_with = "ser_prec_tol_ppm"
    )]
    pub prec_tol_ppm: Option<f64>,
    /// Fewest distinct matched fragments a candidate needs before its peak is looked at
    /// (tier b), and a promoted alternative peak (`promote_top_peaks > 1`) within its own
    /// bounds. For the selected peak it floors the same count as `presence_min_fragments`, so
    /// the larger of the two applies there.
    pub presence_min_matched: usize,
    /// Fewest distinct matched fragments for acceptance (tier c). It floors the same count as
    /// `presence_min_matched`, and the larger of the two applies.
    pub presence_min_fragments: usize,
    /// minimum simultaneously-present fragments over the consecutive-scan run.
    pub presence_min_coelution: usize,
    /// tier-(d) spectral-agreement gate: reject a candidate whose score under the active
    /// `gate_mode` is below this value. Under the default `window_mean` it scores the
    /// spectrum summed over the apex +-2 scans, less an RT-error term (`gate_rt_weight`);
    /// under `apex_pearson` it is an intensity correlation at ONE apex scan rather than a
    /// chromatographic co-elution correlation; under `spectral_entropy` it is not a
    /// correlation at all.
    ///
    /// Renamed from `min_frag_corr`, which was accurate for none of the `gate_mode`
    /// values. The old name is not accepted (`deny_unknown_fields`), so an old config
    /// fails loudly with the offending key named rather than silently reverting to a
    /// default.
    /// Applied symmetrically to targets and decoys, but that alone does not prove
    /// null exchangeability in chimeric DIA; validate every threshold with an
    /// independent entrapment. 0 disables.
    pub gate_min_score: f64,
    /// tier-(c) minimum fraction of the candidate's predicted fragments that
    /// must be observed. With enough predicted fragments (top_n>=~10) this is a
    /// strong, symmetric discriminator: real peptides match a large fraction,
    /// chimeric false matches and decoys match a small fraction alike, so the
    /// target-decoy null stays valid.
    pub min_matched_fraction: f64,
    /// Shape-aware apex selection: choose the apex scan group by the summed
    /// observed intensity of only the top-K predicted (signature) fragments,
    /// rather than all matched fragments. In chimeric DIA a bright co-eluting
    /// interferent contributing to arbitrary channels wins a max-over-all-fragments
    /// apex; restricting to the peptide's strongest predicted ions locks onto its
    /// true elution instead. 0 selects the implementation default of the top 3
    /// predicted fragments.
    pub apex_top_fragments: usize,
    /// Optional Gaussian RT prior on apex selection: weight each scan group by
    /// exp(-0.5*((rt - rt_cal)/sigma)^2) with sigma = this value in seconds, so a
    /// distant interferent inside a wide RT window cannot define the apex. 0 = off.
    pub apex_rt_prior_s: f64,
    /// Fragment-count apex: pick the scan with the most distinct matched fragments,
    /// allowing scans within `apex_count_tol` of that maximum (so a slightly-lower-
    /// count but much more intense scan can still win), then the max summed-top-3
    /// intensity among them. Supersedes the summed-intensity apex when set.
    pub apex_count_tol: usize,
    /// Rolling-window width (in scan groups, centered, odd) for the distinct-
    /// fragment count that drives apex selection. Low-intensity fragments flicker
    /// in and out scan-to-scan; a single-scan count then spikes at noise scans and
    /// misplaces the apex. This sums the per-scan distinct-fragment count over a
    /// centered window so the apex lands in the region of *sustained* fragment
    /// presence, not an isolated flicker. A sum (not a mean) is used deliberately:
    /// edge truncation makes interior positions accumulate more, center-weighting
    /// the apex toward the RT-window centre (~= predicted RT) as a mild RT-prior;
    /// measured to beat a mean by ~+300 IDs on AIF. 1 = no smoothing (per-scan).
    ///
    /// `"auto"` (also written `0`, the default since 2026-10-11) chooses by the instrument
    /// `convert` recorded for the run (`crate::instrument` in the engine): 1 on an Orbitrap
    /// Astral, 5 on every other instrument and when none is recorded. Measured one setting
    /// at a time against the 0.6.0 defaults, window 1 against 5, mean of three NN seeds:
    /// Astral HYE +1.3% peptides, the ProteoBench Astral entrapment module +1.0% precursors
    /// (paired FDP 0.84% against 0.86%), an Astral single cell +2.4% precursors and an
    /// Astral HeLa entrapment run +3.6% human precursors at a measured FDP of 1% (FDP at the
    /// reported 1%: 0.71% against 0.89%); on the Orbitrap (one seed), AIF HYE -0.9% and the
    /// AIF entrapment run -0.8%.
    /// Astral scans are fast enough that a fragment rarely flickers out, so smoothing over
    /// five of them blurs the apex instead of steadying it. A number is used as given.
    #[serde(deserialize_with = "de_apex_count_window")]
    pub apex_count_window: usize,
    /// Gaussian matched-filter smoothing of the per-scan fragment-count series
    /// before apex selection, as a sigma in scan units. 0.0 (default) keeps the
    /// `apex_count_window` rolling-sum smoother unchanged. When > 0, the count
    /// series is convolved with a Gaussian kernel (radius = 3*sigma) instead,
    /// which localizes the apex more robustly than a uniform window against
    /// scan-to-scan flicker. Opt-in and benchmark-gated: it changes apex
    /// selection and therefore identifications. At most 1000.
    pub apex_gaussian_sigma_scans: f64,
    /// Emit per-fragment chromatograms on the FULL isolation-window scan grid with
    /// 0.0 where a fragment is absent (aggregating scans of the same isolation
    /// window), so the elution profile drops to zero between peaks and the
    /// features-stage boundary calling is not misled by interpolated gaps.
    pub emit_window_grid: bool,
    /// On-disk layout of `chromatograms.parquet` (docs/15_data_dictionary.md). `2`, the
    /// default since 2026-09-27, stores the axis once per candidate per parquet row group
    /// (`rt_axis`) and each trace from its first to its last nonzero value
    /// (`intensity_trimmed`), with two extra columns (`trace_offset`, `trace_len`) that
    /// rebuild it. `1`, the previous default, stores every row's retention-time axis and its
    /// whole trace, zero-filled over the candidate's window in window-grid mode. Every reader
    /// (features, quant, the pool) accepts both layouts and rebuilds the same rows bit for
    /// bit, so every table downstream of extract is byte-identical; only the chromatogram
    /// table changes (smaller, with a different content hash). A reader outside the engine,
    /// or an engine binary from before v2, reads only `rt` and `intensity` and stops at their
    /// absence from a v2 table: set `1` for such a reader. The pool splices band tables of
    /// one layout only, so all bands of a grouped run share it.
    ///
    /// Measured before the default changed: on a six-run Astral experiment and a five-run
    /// Orbitrap AIF experiment (imported HYE library, multi-head calibration, `nn_torch`)
    /// every output after extract was byte-identical to v1, and the chromatogram tables went
    /// from 4.75 to 3.95 GB and from 21.7 to 15.4 GB.
    pub chromatogram_schema: u32,
    /// m/z bucket size (power of two).
    pub bucket_size: usize,
    /// How a shared observed peak's intensity is apportioned among co-isolated,
    /// co-eluting candidates that all match it (see [`PeakClaim`]).
    pub peak_claim: PeakClaim,
    /// Composable claim-weight cues for `PeakClaim::CoelutionMultiCue` (modular
    /// fragment-competition framework). All default off (weight 1.0).
    pub claim_cues: ClaimCues,
    /// Spectrum-centric NNLS demixing (D2, fragment-competition report). When true,
    /// at each accepted candidate's apex scan, assemble the co-isolated candidate x
    /// fragment design matrix, solve non-negative least squares (deterministic
    /// ridge-regularized), and emit non-destructive demix features (deconv_explained_frac,
    /// deconv_active, deconv_share) so the rescorer sees each candidate's
    /// interference-corrected abundance. Default false; changes no extracted intensity.
    pub emit_demix_features: bool,
    /// Ridge for the demix NNLS passive solve (keeps it PD/deterministic under the
    /// ~98% wide-window column collinearity). Default 1.0.
    pub demix_lambda: f64,
    /// Cap on the number of co-isolated candidates (design-matrix columns) in a single
    /// demix solve, to bound compute on crowded windows. Default 64.
    pub demix_max_candidates: usize,
    /// Scan stride for the DESTRUCTIVE `CoelutionDemix` redistribution: solve the
    /// per-scan NNLS every Nth scan and reuse the resulting candidate abundances to
    /// apportion the intervening scans (a re-solve is forced whenever a new candidate
    /// enters the co-isolated set, so accuracy is preserved where the population
    /// changes). This is the practicality lever - a full per-scan solve over the ~465k
    /// scans of a wide-window run is impractical. 1 (default) solves at every scan.
    /// Only affects `CoelutionDemix`; the non-destructive demix FEATURES are unaffected.
    pub demix_scan_stride: usize,
    /// Emit a non-destructive `contested_frac` per PSM: the fraction of a
    /// candidate's matched intensity that a co-eluting competitor claims more
    /// strongly (by the two-pass elution-profile arbitration). Does not alter the
    /// extracted intensities; feeds a rescorer feature. Forces the two-pass path.
    pub emit_contested_features: bool,
    /// Dominance factor for `CoelutionWinnerMargin`: a shared peak is claimed
    /// winner-take-all only if the top eluter's profile height is at least this
    /// multiple of the runner-up's; otherwise the peak stays shared.
    pub peak_claim_margin: f64,
    /// Fragment-matcher backend (docs/06_predict_frag_index_matchers.md).
    /// Default `Fragindex`.
    pub matcher: MatcherKind,
    /// Minimum-PSMs-per-peptide evidence filter: reject a candidate whose fragments
    /// co-elute over fewer than this many consecutive scan groups (`coelution_run`).
    /// A single/double-scan spike is a transient (likely-interferent) match; a real
    /// peptide persists across its elution. 0 disables (the `scan_window` floor still
    /// applies). This is the DIA analog of a "seen in >= N PSMs" requirement.
    pub min_coelution_run: usize,
    /// Rescue a candidate that fails the extraction gate (`gate_min_score`, under any
    /// `gate_mode`) when it has at least `presence_min_fragments` distinct matched
    /// fragments AND MS1 isotope-pattern support (mono + a
    /// plausible +1/mono ratio). Off by default: it relaxes acceptance, so enable
    /// it only with target-decoy/entrapment FDR validation. MS1 evidence is now
    /// computed before the gate so this can take effect.
    pub ms1_rescue: bool,
    /// MS1 scans either side of the nearest one read for a precursor isotope: the apex
    /// isotope intensities and every point of the MS1 grid traces take the maximum over
    /// the nearest MS1 scan +- this many (default 1 since 2026-10-08). 0 reads the nearest scan only. At low
    /// ion counts a mono peak present in both neighbouring MS1 scans is often missing from
    /// the one nearest the apex, which then reads as no MS1 signal at all.
    pub ms1_scan_halfwidth: usize,
    /// Write each candidate's RT window (`rt_lo`, `rt_hi`) into `psms_extracted`, so the
    /// features stage can scale the RT error by the window it was searched in (the
    /// `rtw_*` family). On by default since 2026-10-08; false keeps the previous schema.
    pub emit_rt_window: bool,
    /// Learn the MS1 precursor mass offset from the confident seed anchors before extract
    /// and centre every MS1 isotope read on it (`stages::ms1cal`). On by default since 2026-10-08.
    /// `true` (the default) learns one offset, the median signed ppm error of the anchors;
    /// `false` reads at the library m/z.
    pub ms1_calibrate: Ms1Calibrate,
    /// MS1 precursor mass offset in ppm (observed - theoretical) applied to every MS1
    /// isotope read. Set by `ms1_calibrate` in `run` / `run-experiment`; 0 by default.
    pub ms1_ppm_offset: f64,
    /// Number of chromatographic peak hypotheses to enumerate per candidate.
    /// `K>1` writes up to K local maxima to the diagnostic
    /// `<out-psms>.peaks.parquet` sidecar. The primary PSM still contains only the
    /// selected apex, so these extra hypotheses are not currently rescored or used
    /// to improve identifications. K=1 preserves the single-apex behaviour. At most 255
    /// (the peak rank is stored in one byte).
    pub retain_top_peaks: usize,
    /// Number of chromatographic peaks PROMOTED to real feature/rescore rows per
    /// candidate (AlphaDIA plan #7, top-K). `1` (default) emits only the selected
    /// apex, so the pipeline is byte-identical. `>1` additionally emits the next
    /// strongest non-overlapping `enumerate_peaks` groups (each a full re-sliced PSM
    /// record carrying `peak_rank`), so the rescorer can pick the correct-but-not-apex
    /// peak; the selected apex stays `peak_rank = 0`. Must be `<= retain_top_peaks`.
    /// Behaviour-changing and benchmark/entrapment-gated: it changes the extracted
    /// row population, and compete/rescore must collapse per candidate so the decoy
    /// null is not K-inflated.
    pub promote_top_peaks: usize,
    /// Minimum integrated area of a promoted alternate peak (rank >= 1) as a fraction
    /// of the rank-0 peak's area. Suppresses noise-level alternates. Only used when
    /// `promote_top_peaks > 1`.
    pub alt_peak_min_area_frac: f64,
    /// Minimum apex-RT separation (seconds) between a promoted alternate peak and the
    /// rank-0 apex, so a near-duplicate of the selected peak is not re-emitted. Only
    /// used when `promote_top_peaks > 1`.
    pub alt_peak_min_separation_s: f64,
    /// Diagnostic candidate audit: `run` writes `candidate_audit.parquet`, the
    /// per-candidate identification-loss ladder rebuilt from the artifact chain
    /// (`stages::audit`), and a grouped run keeps its pooled extracted and competed
    /// tables for it. Extract itself writes no per-candidate table, so every candidate
    /// it rejects carries one label, `DID_NOT_SURVIVE_EXTRACTION`. Default false.
    pub emit_candidate_audit: bool,
    /// Evidence-count apex selection: choose the apex scan by the NUMBER of distinct
    /// co-eluting predicted fragments present (breadth of evidence), using observed
    /// signature-ion intensity only as a sub-integer tiebreak. In wide-window DIA a
    /// single fragment m/z channel is chimeric, so the tallest scan is often a
    /// co-isolated interferent; the scan where the most of the peptide's own
    /// predicted transitions co-elute is a more reliable apex. Must be `true`: `false`, the
    /// legacy signature-intensity apex, was removed in 0.15.0 and is refused. Its score was
    /// 0.0 at every qualifying scan when none of the top-K predicted fragments is observed,
    /// so the apex silently became the LOWEST-RT qualifying scan. The rolling
    /// distinct-fragment count (`apex_count_window`) gates which scans qualify.
    pub apex_evidence_rank: bool,
    /// Choose the apex by intensity INSIDE the region the fragment count selects. The
    /// qualifying scans (rolling distinct-fragment count within `apex_count_tol` of its
    /// maximum) are widened by the rolling half-width (`apex_count_window / 2`), and the
    /// apex is the scan in that region with the largest observed intensity of the top-K
    /// predicted fragments (`apex_top_fragments`, 3 by default), times the RT prior when
    /// it is on. The count still decides WHERE the peptide elutes, so a bright
    /// interferent outside the sustained-evidence region cannot take the apex; inside it,
    /// intensity decides WHICH scan. Without it the count also picks the scan, and on a
    /// tailing peak the rolling count is largest after the intensity maximum: measured on
    /// Astral REP1 (`apex_count_window` 5), the summed fragment intensity peaked one scan
    /// BEFORE the chosen apex for 41% of the accepted precursors and one scan after for
    /// 6%; recomputed with this rule, 85% at the apex, 6% and 5% either side. Default
    /// false; benchmark-gated.
    pub apex_refine_intensity: bool,
    /// Emit the five gate-diagnostic scores (`gate_apex`, `gate_peak_spectral`,
    /// `gate_coelution`, `gate_spectral_entropy`, `gate_window_mean`) as extra
    /// `psms.parquet` columns, for the offline gate-metric comparison. Default `false` (diagnostic sidecar,
    /// like `emit_candidate_audit`): when off, neither the columns nor the extra
    /// per-candidate score computation happen, so the default chain is byte-identical.
    pub emit_gate_diagnostics: bool,
    /// Which spectral-agreement score the `gate_min_score` gate thresholds
    /// (sensitivity program). The legacy gate uses a single apex-scan intensity
    /// Pearson, which one chimeric scan can dominate. See [`GateMode`].
    pub gate_mode: GateMode,
    /// Second threshold for `GateMode::Combined`: the co-elution score must exceed
    /// this while the peak-integrated spectral score exceeds `gate_min_score`.
    /// Requiring BOTH is more specific (rejects interferents that pass one axis).
    pub gate_coelution_min: f64,
    /// Weight of the RT error in `GateMode::WindowMean`: the score is the mean of the
    /// summed-window entropy, coverage and cosine minus this times the apex RT error over
    /// the candidate's own window half-width on that side (clipped to 1). Must be >= 0.
    pub gate_rt_weight: f64,
    /// A second acceptance threshold under `GateMode::WindowMean`, the diaPASEF gate: a
    /// candidate must pass `gate_min_score` and this, without the MS1 rescue. On spectra that
    /// carry 1/K0 the score is the window-mean score plus `0.023 ln(1 + apex intensity)` and
    /// `0.009 ln(1 + MS1 monoisotopic intensity at the apex)`, minus `1.23` times the apex
    /// 1/K0 error against the calibrated prediction, `7.44` times the 1/K0 spread of the
    /// matched fragments at the apex (`apex_im_mad`) and `0.18` times the MS1-to-fragment 1/K0
    /// difference: weights fitted on the gate-time quantities of two HYE diaPASEF runs, on
    /// targets only. Without 1/K0 it is the window-mean score plus `0.05 ln(1 + apex
    /// intensity)` and `0.02 ln(1 + MS1 mono)`. The MS1 term counts only where the apex reads
    /// the mono, +1 and +2 isotopes, as the `log_mono_ms1` feature does. 0 is off.
    ///
    /// Unset (the default) is 0.845 on spectra that carry 1/K0 and off otherwise. It was off in
    /// 0.15.0 and was restored because, with `convert.tdf_min_points` 1 as well, 10 of 52
    /// timsTOF diaPASEF benchmark jobs that 0.14.0 ran failed on memory. With
    /// `convert.tdf_min_points` 1 (the default after 0.15.1) the gate kept the process-tree
    /// peak at 18-19 GB on the 250 pg and 1 ng sets, where turning it off took it to 70-87 GB,
    /// so the gate, not the reader, carries the memory. 0 is the low-input opt-in: on the
    /// 2026-11 low-input sets it was +26% precursors per run at 200 pg and +19%
    /// at 1 ng with the gate off, +6.1% on 50 ng 5-min Ultra 2 runs, other-species shares
    /// unchanged (one NN seed, docs/35_diapasef.md section 16). On the six
    /// ProteoBench HYE diaPASEF runs, 0.845 keeps 41% of the candidates the window-mean gate
    /// at 0.6 passes, for -1.6% peptides at 1% and -36% wall time (26.8 against 41.6 min);
    /// on six 5-min HYE diaPASEF runs -1.75% peptides at -48% wall time; on the E. coli
    /// diaPASEF entrapment run -1.6% peptides at an entrapment FDP of 0.32-0.35% against
    /// 0.30-0.38% (three NN seeds). A window-mean threshold of 0.75 keeps 45% and loses more
    /// identifications. Without 1/K0 the gate is not fitted for a default; 1.215 kept 42% on
    /// the same runs (docs/35_diapasef.md section 16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_support_min: Option<f64>,
    /// How many peaks of a candidate the support gate (`gate_support_min`) may judge. 1 (the
    /// default) judges the selected apex alone. K > 1: a candidate that fails at its selected
    /// apex is judged again at the apexes of the K best peaks of its distinct-fragment count
    /// profile (the peaks `retain_top_peaks` enumerates), each of which must also pass
    /// `gate_min_score`; it is kept when one passes, with its apex moved to the passing peak of
    /// highest support. A candidate that passes at its selected apex is unchanged, so the gate
    /// only adds rows. Inert while the support gate is off. Benchmark-gated (docs/09_extract.md
    /// section 5); omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_gate_support_peaks")]
    pub gate_support_peaks: usize,
    /// The 1/K0 gate of a run whose spectra carry ion mobility (a diaPASEF `.d` read by the
    /// native reader): a fragment peak whose 1/K0 lies outside the candidate's calibrated
    /// 1/K0 window (`run_windows.im_lo`/`im_hi`, from `rt-im-train`) is not matched to that
    /// candidate, as a peak outside its RT window is not. See [`ImGate`]. Default `off`.
    /// Benchmark-gated (docs/35_diapasef.md). Omitted from the canonical configuration at its
    /// default.
    #[serde(skip_serializing_if = "ImGate::is_off")]
    pub im_gate: ImGate,
}

/// `extract.im_gate`: whether fragment peaks are matched only inside a candidate's 1/K0
/// window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImGate {
    /// No 1/K0 gate: every fragment peak inside the RT window is matched, as on 3D data.
    #[default]
    Off,
    /// A fragment peak outside the candidate's 1/K0 window is not matched. The MS1 lookups
    /// are not gated. A run without per-peak 1/K0, or whose `run_windows` has no 1/K0
    /// window, is extracted without the gate and says so in the log.
    Fragments,
    /// `fragments` when the run's spectra carry 1/K0 (`mumdia::instrument`) and its
    /// `run_windows` carries 1/K0 windows, `off` otherwise.
    Auto,
}

impl ImGate {
    /// Whether this is the default, which the canonical configuration omits.
    pub fn is_off(&self) -> bool {
        matches!(self, ImGate::Off)
    }

    /// The gate a run applies: `auto` becomes `fragments` when the spectra carry 1/K0
    /// (`has_im`) and the windows do (`windows_have_im`); an explicit `fragments` stays
    /// on, and extract then warns when either is missing.
    pub fn resolve(self, has_im: bool, windows_have_im: bool) -> bool {
        match self {
            ImGate::Off => false,
            ImGate::Fragments => true,
            ImGate::Auto => has_im && windows_have_im,
        }
    }
}

/// `features.im_features`: the ion-mobility feature family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImFeatures {
    /// No ion-mobility features. The feature schema is the 3D one.
    #[default]
    Off,
    /// The ion-mobility family is part of the `extended` set. On a run without 1/K0 its
    /// columns are 0.
    On,
    /// `on` when the spectra carry 1/K0 (`mumdia::instrument`), `off` otherwise.
    Auto,
}

impl ImFeatures {
    /// Whether this is the default, which the canonical configuration omits.
    pub fn is_off(&self) -> bool {
        matches!(self, ImFeatures::Off)
    }

    /// Whether the family is on for a run or experiment whose spectra do (`has_im`) or do
    /// not carry 1/K0. The orchestrators resolve it once and hand the stages `on` or `off`
    /// ([`Config::resolve_im_features`]), so the schema id they record and the features
    /// stage agree.
    pub fn on(self, has_im: bool) -> bool {
        match self {
            ImFeatures::Off => false,
            ImFeatures::On => true,
            ImFeatures::Auto => has_im,
        }
    }
}

/// `extract.ms1_calibrate`: `false` or `true`. See
/// [`ExtractConfig::ms1_calibrate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Ms1Calibrate {
    /// No offset: MS1 is read at the library m/z (`false`).
    Off,
    /// One offset, the anchors' median ppm error (`true`, the default).
    #[default]
    Offset,
}

impl Ms1Calibrate {
    /// Whether any calibration runs.
    pub fn is_on(self) -> bool {
        self != Self::Off
    }
}

impl Serialize for Ms1Calibrate {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => s.serialize_bool(false),
            Self::Offset => s.serialize_bool(true),
        }
    }
}

impl<'de> Deserialize<'de> for Ms1Calibrate {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = Ms1Calibrate;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("true or false")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(if v {
                    Ms1Calibrate::Offset
                } else {
                    Ms1Calibrate::Off
                })
            }
        }
        d.deserialize_any(V)
    }
}

/// The calibrated Q1 window and the per-fragment decision tolerances of a scanning-
/// quadrupole run (`extract.q1_fragments`, [`ExtractConfig::q1_model`]), as
/// `rt_im_train.q1_calibrate` wrote them to `cal.json` (`q1_calibration`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Q1FragModel {
    /// m/z between consecutive Q1 steps.
    pub step_mz: f64,
    /// The fitted half-width and edge width (m/z) of the trapezoid transmission.
    pub half_width_mz: f64,
    pub edge_width_mz: f64,
    /// The window-centre offset (m/z, the window centred that far above its target): the
    /// sum of these terms, each interpolated over its grid and held at its ends.
    pub offset_terms: Vec<Q1OffsetTerm>,
    /// The decision tolerances learned from the seed.
    pub tolerances: Q1FragTolerances,
}

/// One term of [`Q1FragModel::offset_terms`]: its variable (`precursor_mz`, `fragment_mz`
/// or `rt`), grid and offset (m/z) at each grid point.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Q1OffsetTerm {
    pub var: String,
    pub grid: Vec<f64>,
    pub offset_mz: Vec<f64>,
}

/// The per-fragment decision tolerances (`stages::q1frag`), in Q1 steps: a fragment belongs
/// when its own centre lies within `offset_steps` of the shared centre (clamped to within
/// `centre_steps` of the expected one) and its 2D correlation is at least `corr2d_min`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Q1FragTolerances {
    pub offset_steps: f64,
    pub centre_steps: f64,
    pub corr2d_min: f64,
}

impl ExtractConfig {
    /// The factor an MS1 read multiplies the library m/z by: `1 + ms1_ppm_offset * 1e-6`.
    #[inline]
    pub fn ms1_shift(&self) -> f64 {
        1.0 + self.ms1_ppm_offset * 1e-6
    }

    /// Copy the `features` and `retrace` keys extract reads into their mirror fields
    /// (`q1_precursor`, `q1_multiscale`, `q1_dec_features`,
    /// and `q1_repick` / `q1_repick_peaks` under `q1_fragments`). The orchestrated chain and
    /// the standalone `mumdia extract` both reach it through `q1frag::configure_extract`, so
    /// the two write the same evidence.
    /// `q1_model` and `q1_dec_tol_steps` come from the run's `cal.json` and stay with the
    /// callers.
    pub fn set_search_keys(&mut self, cfg: &Config) {
        self.q1_precursor = cfg.features.q1_precursor.on();
        self.q1_multiscale = cfg.features.q1_multiscale.on();
        self.q1_dec_features = cfg.features.q1_deconvolved.on();
        if self.q1_fragments.on() {
            self.q1_repick = cfg.retrace.q1_repick.on();
            self.q1_repick_peaks = cfg.retrace.q1_repick_peaks;
        }
    }
}

/// `values` linearly interpolated at `x` over the ascending `grid`, held at the first and
/// last value beyond its ends; 0 on an empty grid. The rule of the Q1 calibration's offset
/// grids.
pub fn interp_held(grid: &[f64], values: &[f64], x: f64) -> f64 {
    match grid.len().min(values.len()) {
        0 => 0.0,
        1 => values[0],
        n => {
            if x.is_nan() || x <= grid[0] {
                return values[0];
            }
            if x >= grid[n - 1] {
                return values[n - 1];
            }
            let j = grid[..n].partition_point(|&a| a < x);
            let (x0, x1, y0, y1) = (grid[j - 1], grid[j], values[j - 1], values[j]);
            if x1 > x0 {
                y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            } else {
                y0
            }
        }
    }
}

impl Default for ExtractConfig {
    fn default() -> Self {
        Self {
            windows_in_flight: None,
            max_footprint_gib: None,
            hit_budget_gib: None,
            memory_budget_gib: MemoryBudget::Auto,
            q1_fragments: ZtSwitch::Auto,
            q1_traces: ZtSwitch::Auto,
            q1_model: None,
            q1_repick: false,
            q1_repick_peaks: Q1_REPICK_PEAKS,
            q1_dec_tol_steps: None,
            q1_precursor: false,
            q1_multiscale: false,
            q1_dec_features: false,
            fixed_scan_window: 2,
            frag_tol_ppm: 20.0,
            prec_tol_ppm: None,
            presence_min_matched: 3,
            presence_min_fragments: 3,
            presence_min_coelution: 2,
            gate_min_score: 0.6, // with GateMode::WindowMean (default since 2026-10-08)
            min_matched_fraction: 0.0,
            apex_top_fragments: 0, // 0 = 3; the signature-intensity apex reads it
            apex_rt_prior_s: 0.0,  // RT prior off by default
            apex_count_tol: 1,     // fragment-count apex with 1-fragment slack
            apex_gaussian_sigma_scans: 0.0, // Gaussian apex smoother off by default (opt-in)
            // "auto": 1 on an Orbitrap Astral, 5 elsewhere (window 5 cuts AIF apex
            // misassignment, median |dRT| 131s->9s). Resolved per run in extract.
            apex_count_window: 0, // APEX_COUNT_WINDOW_AUTO; a literal for the config reference
            emit_window_grid: true, // zero-filled window-grid chromatograms
            chromatogram_schema: 2, // axis once per candidate and row group, trimmed traces
            bucket_size: 8192,
            peak_claim: PeakClaim::None,
            claim_cues: ClaimCues::default(),
            emit_demix_features: false,
            demix_lambda: 1.0,
            demix_max_candidates: 64,
            demix_scan_stride: 1,
            emit_contested_features: false,
            peak_claim_margin: 2.0,
            matcher: MatcherKind::Fragindex,
            min_coelution_run: 0, // disabled; scan_window floor still applies
            ms1_rescue: false,    // opt-in; relaxes acceptance, validate FDR first
            ms1_scan_halfwidth: 1,
            emit_rt_window: true,
            ms1_calibrate: Ms1Calibrate::Offset,
            ms1_ppm_offset: 0.0,
            retain_top_peaks: 1,            // legacy single-apex behaviour (K=1)
            promote_top_peaks: 1,           // top-K promotion off (only the selected apex is a row)
            alt_peak_min_area_frac: 0.10,   // alternate peak >= 10% of rank-0 area
            alt_peak_min_separation_s: 5.0, // alternate apex >= 5 s from rank-0 apex
            emit_candidate_audit: false,    // diagnostic; off in production
            // On. The legacy signature-intensity apex scores a scan group by the summed
            // OBSERVED intensity of only the top-K PREDICTED fragments, so when none of
            // those K is observed at any qualifying scan the score is 0.0 everywhere, the
            // strict `>` never replaces the first candidate, and the apex silently becomes
            // the LOWEST-RT qualifying scan -- up to a full RT window away, or anywhere in
            // the gradient for a candidate with no window row. The RT prior cannot rescue
            // it, because the combination is multiplicative and a zero annihilates the
            // prior in exactly the case the prior exists for. Evidence rank scores
            // `(n_distinct_fragments + tie) * prior`, which is always positive, so the
            // fallback is unreachable. The wrong apex propagates into `prelim_score`
            // (which decides the pre-FDR competition winner), `rt_error_abs`,
            // `log_apex_intensity`, and quant's integration centre.
            apex_evidence_rank: true,
            apex_refine_intensity: false,    // benchmark-gated
            emit_gate_diagnostics: false,    // diagnostic gate-score columns; off in production
            gate_mode: GateMode::WindowMean, // window-summed agreement minus RT term (since 2026-10-08)
            gate_coelution_min: 0.5,         // used only by GateMode::Combined
            gate_rt_weight: 0.2,             // used only by GateMode::WindowMean
            gate_support_min: None,          // 0.845 on 1/K0 spectra, off otherwise
            gate_support_peaks: 1,           // the selected apex alone; benchmark-gated
            im_gate: ImGate::Off,
        }
    }
}

/// Spectral-agreement score the extraction acceptance gate (`gate_min_score`)
/// thresholds. All are computed at the gate from data already in hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GateMode {
    /// Legacy: Pearson of observed-vs-predicted fragment intensities at the single
    /// apex scan. One chimeric scan can dominate it.
    ApexPearson,
    /// Pearson of the PEAK-INTEGRATED observed spectrum (each fragment summed over
    /// the elution-peak scans) vs predicted intensities. Averages out a single
    /// interfered scan; the standard library-dot-product measure.
    PeakSpectral,
    /// Li spectral-entropy similarity of the sqrt-transformed apex-scan observed vs
    /// predicted intensities (`spectral_entropy_similarity_sqrt`). The full-feature
    /// gate search (all ~379 features, target-vs-decoy) found this the single best
    /// gate discriminator: AUC 0.826 / matched-pool recall 69.8%, versus apex
    /// Pearson's 0.781 / 64.5%. Same inputs as `ApexPearson`, better separation.
    SpectralEntropy,
    /// Predicted-intensity-weighted mean CO-ELUTION correlation of each matched
    /// fragment's XIC to the signature reference over the elution peak (temporal
    /// agreement, orthogonal to intensity agreement).
    Coelution,
    /// Require BOTH: peak-integrated spectral Pearson >= `gate_min_score` AND the
    /// co-elution score >= `gate_coelution_min`. More specific (an interferent
    /// passing one axis is still rejected), for a cleaner FDR pool.
    Combined,
    /// Spectral-entropy similarity (sqrt) of the spectrum summed over the apex +-2 scans of
    /// the isolation window's acquisition grid, against the library. At near-single-ion
    /// intensities a fragment is present in one scan and absent in the next, so any
    /// single-scan score is noise; summed over five scans it is not. On the Astral HYE and
    /// Q Exactive AIF HYE runs a threshold of 0.6 kept 42% / 35% of the candidates with
    /// 99.99% / 99.90% of the gate-0 identifications, where the apex Pearson at 0.2 kept 32%
    /// and lost about 10%.
    WindowEntropy,
    /// Mean of three agreement scores of the spectrum summed over the apex +-2 scans of
    /// the acquisition grid (sqrt entropy similarity, the share of predicted intensity
    /// observed, sqrt cosine), minus `gate_rt_weight` times the apex RT error over the
    /// window half-width on its side. On the Astral and Q Exactive HYE runs the top 10% of
    /// candidates by this score held 99.4% / 99.6% of the gate-0 identifications, and the
    /// top 15% held 99.9%. The default since 2026-10-08, with `gate_min_score` 0.6.
    #[default]
    WindowMean,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FeaturesConfig {
    pub set: FeatureSet,
    /// Write the Percolator-style `.pin` text file requested by `--out-pin`. No MuMDIA
    /// stage consumes it (`rescore` builds its own PIN for the sidecars); it exists for
    /// external tooling. At 1.5M rows x 387 features it is a ~5.4 GB text write.
    /// Default false: nothing in MuMDIA reads it, which makes the write pure cost unless
    /// an external tool wants the file. Set true to get the artifact back.
    pub emit_pin: bool,
    pub coelution_corr_threshold: f64,
    /// Restrict trace-based features (co-elution, profile, xcorr, interference,
    /// base width) to the elution peak around the apex rather than the whole
    /// extracted RT window, so they are not diluted over large RT stretches.
    pub bound_features: bool,
    /// Peak-boundary threshold as a fraction of apex height (DIA-NN-style: descend
    /// to peak*fraction, or stop earlier at a valley below it). 1/3 matched DIA-NN's
    /// RT bounds best in the diagnostic-plot benchmark.
    pub bound_peak_fraction: f64,
    /// Grace when walking the elution-peak boundary: number of consecutive
    /// sub-threshold scans to BRIDGE before stopping. 0 (default) stops at the first
    /// scan below `bound_peak_fraction` (brittle on jagged/gappy profiles); 1 bridges
    /// a single-scan dip (DIA sampling gap / noise), giving steadier boundaries.
    pub bound_peak_grace: usize,
    /// Emit the MS1 apex-isotope precursor feature `ms1_isotope_height_corr`
    /// (Pearson of the observed apex isotope heights `[i0,i1,i2]` against the
    /// Poisson-averagine model). Default false (the feature is present in the
    /// battery but returns 0.0, so the vector length is unchanged in effect). It
    /// overlaps the existing `ms1_isotope_cosine_apex`, so it is opt-in and
    /// benchmark-gated rather than default-on (AlphaDIA-plan item 12).
    pub ms1_precursor_features: bool,
    /// Chromatogram decode threads in the main feature pass. The pass decodes the
    /// chromatogram table one chunk at a time while the features of the chunk before are
    /// computed; with one loader the whole decode ran on a single core, which bound the
    /// stage whenever decoding a chunk took longer than computing one (measured on an
    /// 8-12-mer immunopeptidomics run before the decode overlapped the computation: 3.7 of
    /// a 4-minute stage were the load). Each loader reads its own chunk from that chunk's
    /// row span, and the computation takes the chunks in table order, so the chunks, every
    /// feature value and the features table bytes are the same at every setting; only the
    /// time and the memory move. The pass holds up to `chrom_loaders + 1` decoded chunks
    /// (0.92 GiB of traces each at the HYE benchmark shape, docs/27 section 3.4), where one
    /// loader held two. The value is an upper bound: a pass never runs more loaders than
    /// `--threads` (the engine's thread pool) or than it has chunks, so `--threads 1` decodes
    /// on one loader as before. Loaders beyond each pass's first come from a process-wide
    /// pool of four, so concurrent bands or runs (`groups.parallel`,
    /// `experiment.parallel_runs`) share that pool instead of multiplying it. Under
    /// `experiment.parallel_runs = "auto"` the pool grows to `chrom_loaders - 1` per
    /// concurrent run while the per-run chains execute, because the number of chains was
    /// sized on the measured peak of a run that had all of its loaders; with the pool of four,
    /// three of five concurrent passes on the six HYE diaPASEF runs decoded on one loader and
    /// took 280-295 s against 95-104 s. Default 3; `1`
    /// restores the single loader and `0` is read as `1`. A memory knob and a speed knob,
    /// not a sensitivity knob.
    pub chrom_loaders: usize,
    /// The ion-mobility family (`im.rs`, docs/10_features.md): the apex 1/K0 against the
    /// calibrated prediction, the fragment 1/K0 dispersion at the apex, the MS1 precursor
    /// 1/K0, and the 1/K0 of the fragment traces over the elution peak. Part of the
    /// `extended` set only, appended after the other families. See [`ImFeatures`]. On a run
    /// whose spectra carry 1/K0 it also makes extract write the per-point 1/K0 list of
    /// each chromatogram row (chromatograms v3/v4). Default `off`. Benchmark-gated
    /// (docs/35_diapasef.md). Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "ImFeatures::is_off")]
    pub im_features: ImFeatures,
    /// The per-fragment Q1 decision family of scanning-quadrupole spectra: `q1f_n_belong`,
    /// `q1f_belong_share` (predicted-intensity share of the fragments that belong),
    /// `q1f_interfered_share` (observed-intensity share of the interfered ones),
    /// `q1f_offset_median` and `q1f_offset_mad` (the fragments' Q1 centres against the
    /// expected one, in steps), `q1f_corr2d` (2D correlation of the fragments that belong),
    /// `q1f_fit_resid` (residual of the shared-centre fit) and `q1f_centre` (the shared
    /// centre, steps), from psms_extracted v6 (`extract.q1_fragments`, which it needs),
    /// appended after every other column of the `extended` set (docs/10_features.md).
    /// `"auto"` (the default since 0.12.0): on for a ZT Scan search under the `extended`
    /// set with `extract.q1_fragments` on, off for every other search ([`ZtSwitch`],
    /// docs/37_ztscan.md, "Automatic for ZT Scan files"). Omitted from the canonical
    /// configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_fragment_features: ZtSwitch,
    /// The unfragmented-precursor family of scanning-quadrupole spectra (`q1p_*`): extract reads
    /// the precursor's own m/z (M0, M+1, M+2, at the calibrated fragment m/z) in every cell of the
    /// per-fragment decision's RT x step patch, where each isotope is transmitted at its own Q1
    /// position, and writes per row (psms_extracted v8) how many isotopes are present by the
    /// decision's coherent-cell rule (`q1p_n_iso`), the precursor's share of the precursor plus
    /// fragment intensity at the 2D apex (`q1p_share`), the shift of its isotopes' Q1 profiles from
    /// where the calibrated window puts them (`q1p_offset`, steps, one shift shared by the
    /// isotopes, fitted as the fragments' shared centre is) and their residual under it
    /// (`q1p_resid`), the mean and largest correlation of the fragments' Q1 profiles with the
    /// precursor's (`q1p_frag_corr_mean`, `q1p_frag_corr_max`), the fragments whose own Q1 centre
    /// lies within the decision's offset tolerance of the precursor's (and whose 2D correlation
    /// reaches its floor, `q1p_n_belong`) and the distance between the precursor's shift and the
    /// fragments' shared centre (`q1p_centre_agree`, steps), appended after every other column of
    /// the `extended` set. Needs `extract.q1_fragments`. `"auto"` (the default since 0.12.0): on
    /// for a ZT Scan search under the `extended` set with `extract.q1_fragments` on, off for every
    /// other search ([`ZtSwitch`], docs/37_ztscan.md, "Automatic for ZT Scan files"). Omitted from
    /// the canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_precursor: ZtSwitch,
    /// The multi-scale Q1 family of scanning-quadrupole spectra (`q1m*`): over the 3, 7 and 11
    /// steps centred on the step nearest the fragments' fitted Q1 centre, with the fragments' Q1
    /// profiles summed over the cycles around the 2D apex (the per-fragment decision's), the mean
    /// correlation of each present fragment's profile with the most intense one's
    /// (`q1m3_corr_best`, `q1m7_corr_best`, `q1m11_corr_best`), the residual of the fragments'
    /// consensus profile under the calibrated transmission at the fitted centre (`q1mK_shape`, `1 -
    /// R^2`) and the most intense fragment's Q1 centroid against its expected centre
    /// (`q1mK_centroid`, steps), and with `q1_precursor` on the mean correlation of the fragments'
    /// profiles with the unfragmented precursor's (`q1mK_corr_prec`), written to psms_extracted v8
    /// and appended after every other column of the `extended` set. Needs `extract.q1_fragments`.
    /// `"auto"` (the default since 0.12.0): on for a ZT Scan search under the `extended` set with
    /// `extract.q1_fragments` on, off for every other search ([`ZtSwitch`], docs/37_ztscan.md,
    /// "Automatic for ZT Scan files"). Omitted from the canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_multiscale: ZtSwitch,
    /// The Q1-deconvolved evidence family of scanning-quadrupole spectra (`q1d_*`): every MS2 peak
    /// is given the Q1 centroid of its trace along the sweep (`stages::q1dec`), and at each row's apex, over the scans of the apex cycle and the
    /// two either side whose window covers the precursor, extract reads for every library fragment
    /// the nearest peak and whether its centroid lies within the tolerance the Q1 calibration
    /// learns of the fragment's expected Q1 centre: the fragments with such a consistent match
    /// (`q1d_n_frag`), those matched only inconsistently (`q1d_n_incons`), the consistent share of
    /// the matched intensity (`q1d_share`, and in the apex cycle alone `q1d_apex_share`) and the
    /// predicted-intensity share of the fragments with a consistent match (`q1d_pred_share`),
    /// written to psms_extracted v8 and appended after every other column of the `extended` set.
    /// The extraction itself is unchanged. Needs `extract.q1_fragments`. `"auto"` (the default since 0.12.0): on for
    /// a ZT Scan search under the `extended` set with `extract.q1_fragments` on, off for every
    /// other search ([`ZtSwitch`], docs/37_ztscan.md, "Automatic for ZT Scan files"). Omitted from
    /// the canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_deconvolved: ZtSwitch,
    /// The Q1-consistency family of scanning-quadrupole spectra (`q1c_*`, `stages::q1consist`): the
    /// per-fragment Q1 decisions of `extract.q1_fragments` (which it needs) read against each
    /// fragment's EXPECTED Q1 centre rather than the centre the candidate's fragments share, so a
    /// precursor whose shared fit an interferer pulled away keeps the evidence of its own
    /// fragments: how many are consistent (within the learned offset tolerance), their share of the
    /// predicted and of the observed intensity, the agreement of their observed pattern with the
    /// prediction, and graded and soft versions of the cut: sixteen `q1c_*` columns appended after
    /// every other column of the `extended` set. With them in the competed table, four join the
    /// rescore prefilter's default columns. The tolerances come from the run's Q1 calibration
    /// (`cal.json`; `mumdia features --q1-cal`). In `configs/examples/ztscan.json`
    /// (docs/10_features.md). `"auto"` (the default since 0.12.0): on for a ZT Scan search under
    /// the `extended` set with `extract.q1_fragments` on, off for every other search ([`ZtSwitch`],
    /// docs/37_ztscan.md, "Automatic for ZT Scan files"). Omitted from the canonical configuration
    /// unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_consistency: ZtSwitch,
}
impl Default for FeaturesConfig {
    fn default() -> Self {
        Self {
            set: t(),
            // Off. No MuMDIA stage reads this file: `rescore` builds its own PIN
            // (features.rs, "the PIN is not consumed by any stage"). It is a ~5.4 GB text
            // write per run on a real library, so a 40-run experiment wrote hundreds of GB
            // that nothing read back, by default. Set true when a PIN is wanted for an
            // external tool.
            emit_pin: false,
            coelution_corr_threshold: 0.9,
            bound_features: true,
            bound_peak_fraction: 1.0 / 3.0,
            bound_peak_grace: 0, // stop at first sub-threshold scan (legacy)
            ms1_precursor_features: false, // opt-in; overlaps ms1_isotope_cosine_apex
            chrom_loaders: 3,
            im_features: ImFeatures::Off,
            q1_fragment_features: ZtSwitch::Auto,
            q1_precursor: ZtSwitch::Auto,
            q1_multiscale: ZtSwitch::Auto,
            q1_deconvolved: ZtSwitch::Auto,
            q1_consistency: ZtSwitch::Auto,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompeteConfig {
    /// Competition grouping, always within one target/decoy label, so a target never
    /// competes against its own decoy. `peptidoform_charge` (the default) makes each
    /// peptidoform + charge its own group, so sibling charge states and modforms of one
    /// peptide are separate precursors; `base_peptide` collapses every charge and
    /// modification sibling of one stripped peptide to a single winner; `apex` groups each
    /// base peptide by rounded apex RT.
    pub group_by: CompeteGroupBy,
    pub apex_rt_tolerance_s: f64,
    /// How within-group competition resolves (sensitivity program, spec 04 §6 /
    /// P2.4). `winner_take_all` = legacy (keep only the top `prelim_score` per
    /// group). The other modes preserve more candidate evidence for the rescorer/
    /// FDR to arbitrate. Default `winner_take_all` (unchanged behaviour).
    pub mode: CompetitionMode,
    /// Score margin (in `prelim_score` units) required to remove a loser under
    /// `margin_gated`. A loser closer than this to the winner is kept.
    pub margin: f64,
    /// Minimum unique-fragment evidence a loser must have to survive under
    /// `unique_evidence`: its `n_matched_fragments` x (1 - `peak_contested_frac`), which is
    /// the matched-fragment count itself unless `extract.emit_contested_features` is on.
    pub unique_evidence_min_fragments: usize,
    /// Diagnostic: when true, write `<out>.compete_audit.parquet` recording every
    /// removed candidate with its group, winner, scores, and removal reason.
    pub emit_competition_audit: bool,
}
impl Default for CompeteConfig {
    fn default() -> Self {
        Self {
            group_by: CompeteGroupBy::PeptidoformCharge,
            apex_rt_tolerance_s: 5.0,
            mode: CompetitionMode::WinnerTakeAll,
            margin: 0.0,
            unique_evidence_min_fragments: 2,
            emit_competition_audit: false,
        }
    }
}

/// Within-group competition resolution (spec 04 §6). Only `WinnerTakeAll` removes
/// candidates unconditionally; the others preserve candidates the rescorer can
/// still discriminate, which is the sensitivity program's central principle
/// ("preserve candidate evidence until the workflow can make a calibrated
/// decision"). Target/decoy labels remain part of the competition key in every
/// mode, so a target never competes against its own decoy (the null is preserved).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CompetitionMode {
    /// Legacy: keep only the highest `prelim_score` candidate per group.
    #[default]
    WinnerTakeAll,
    /// Keep every candidate (no within-group removal); FDR handles ambiguity. The retired
    /// `features_only`, which kept the same set, is read as this mode.
    #[serde(alias = "features_only")]
    None,
    /// Keep a loser when its unique-fragment evidence reaches
    /// `unique_evidence_min_fragments`; otherwise remove it (winner-take-all fallback).
    UniqueEvidence,
    /// Remove a loser only when `winner_score - loser_score >= margin`; otherwise
    /// keep it. Conservative removal for the low-FDR region.
    MarginGated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompeteGroupBy {
    /// One winner per stripped base peptide, per label: every charge state AND every
    /// modification variant of one peptide collapses to a single winner before FDR
    /// (`compete.rs` keys the group on `base_peptide_id`, which comes from the
    /// stripped sequence). The default until 2026-09-06 and renamed from `precursor`,
    /// which it is not; the old name is not accepted, so an old config fails loudly
    /// rather than silently changing the competition unit. Opt in to it for a
    /// peptide-level population; never use it for a PTM search, where it deletes the
    /// modified form whenever an unmodified sibling scores higher.
    BasePeptide,
    Apex,
    /// Precursor-level, the default: every distinct peptidoform + charge is its own
    /// group, so sibling charge states and modforms of one peptide are kept and
    /// compete only against their own alternative peaks; the label stays in the key so
    /// a target never competes against its own decoy. This is the unit DIA-NN and
    /// Spectronaut report at, and the key every benchmark of docs/28 ran under:
    /// entrapment (spike-in FDP 0.48-0.64%, flat), HYE and AIF. Measured against
    /// `base_peptide` on a modification-rich library it removed 0 instead of 46.6% of
    /// the extracted candidates at an unchanged peptide count, with 1.174 precursors
    /// per peptide (DIA-NN about 1.126).
    PeptidoformCharge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RollupMethod {
    /// Sum of the top-N most abundant peptides (single-run default).
    #[default]
    TopNSum,
    /// Sum of all group peptides.
    Sum,
}

/// How the elution-peak integration window is chosen per candidate in quant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PeakWindowMode {
    /// Each candidate's window comes from its own summed-XIC descent walk. Exact
    /// per peak but sensitive to interference (stretched) and sparse peaks
    /// (collapsed).
    #[default]
    PerCandidate,
}

/// Cross-run normalization applied to the feature-by-run matrix in the LFQ combine
/// step (`quant-lfq`) before protein rollup. A single global size factor per run
/// corrects the global signal-level difference between runs (e.g. total ion
/// current), so unchanged peptides center on a log-ratio of 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeMethod {
    /// No normalization: raw per-run areas.
    None,
    /// Median-of-ratios (DESeq-style): per-run size factor = median over
    /// complete-case features (present in every run) of the ratio to a
    /// geometric-mean pseudo-reference. Robust to a minority of changing
    /// features, so it does not flatten a spike-in design's real fold changes.
    #[default]
    MedianRatio,
    /// Global median: per-run size factor aligns each run's median intensity to
    /// the common (median-of-per-run-medians) target. Simpler, less robust to
    /// composition shifts than median-of-ratios.
    Median,
}

impl NormalizeMethod {
    /// Parse a CLI/token spelling (`none`, `median_ratio`/`median-ratio`, `median`).
    pub fn from_token(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "none" => Some(Self::None),
            "median_ratio" => Some(Self::MedianRatio),
            "median" => Some(Self::Median),
            _ => None,
        }
    }
}

/// Which q-value column quant filters candidates on. Peptide- or precursor-level
/// q is appropriate for a single-run rescore. Under experiment-wide rescoring,
/// those grouped q-values are pooled and carried only on the best PSM across all
/// runs, so filtering per-run slices on them creates disjoint quant sets.
/// `RunPsmQ` is the run-local FDR gate for that cross-run workflow; `PsmQ` keeps
/// the pooled per-PSM gate available when that is explicitly intended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QuantQColumn {
    /// Filter on `peptide_q_value` (per-run peptide FDR). Default.
    #[default]
    PeptideQ,
    /// Filter on `precursor_q`. This is valid only for a single-run rescore:
    /// experiment-wide rescoring currently computes precursor q-values over the
    /// pooled experiment and assigns each precursor's grouped q-value to its
    /// best PSM, so it is not a per-run cross-run-quant gate.
    PrecursorQ,
    /// Filter on the per-PSM `q_value`. In an experiment-wide rescore this is a
    /// pooled-experiment PSM q-value, not a run-local FDR estimate.
    PsmQ,
    /// Filter on `run_psm_q` (per-run PSM FDR). The correct choice for cross-run
    /// quant off an experiment-wide rescore: each run's PSMs are FDR-controlled
    /// within their own run (`run-experiment` splits the scored table by `source` before
    /// quant), so quant keeps the right per-run precursors.
    RunPsmQ,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QuantConfig {
    /// Peptide-level q-value cutoff for inclusion.
    pub q_threshold: f64,
    /// Number of top fragments summed per peptidoform.
    pub top_n_fragments: usize,
    /// Number of top peptides summed per protein group (TopNSum).
    pub top_n_peptides: usize,
    pub rollup: RollupMethod,
    /// Integrate each fragment only over the detected elution-peak window rather
    /// than the whole chromatogram. The window is found from the summed XIC apex.
    pub bound_peak: bool,
    /// Descent threshold for the peak-window walk: stop where the summed XIC drops
    /// below `peak_fraction` * apex height (1/6 expanded from the 1/3 feature bound).
    pub peak_fraction: f64,
    /// Zig-zag grace: bridge up to this many consecutive sub-threshold scans during
    /// the peak-window walk; the boundary triggers on `peak_grace + 1` consecutive
    /// sub-threshold scans (1 = stop on 2 consecutive misses).
    pub peak_grace: usize,
    /// The walked window of each candidate (`per_candidate`, the only value since
    /// `consensus` was removed in 0.15.0). Kept so that the configuration hash does not move.
    pub peak_window_mode: PeakWindowMode,
    /// Read by nothing since `peak_window_mode = consensus` was removed in 0.15.0. Kept so
    /// that the configuration hash does not move.
    pub reliable_q: f64,
    /// Which q-value column to filter candidates on (`peptide_q` default;
    /// `precursor_q` is single-run only; use `run_psm_q` for per-run slices of an
    /// experiment-wide rescore). See [`QuantQColumn`].
    pub q_filter: QuantQColumn,
    /// Apply an apex-outward interference-correction envelope to each fragment
    /// trace before integrating its area, stripping co-eluting interference in the
    /// peak wings. Off by default (identity on a clean peak). Opt-in and
    /// benchmark-gated: it changes reported quantities.
    pub interference_envelope: bool,
    /// Which fragments enter the top-N sum. `observed_area` (the default before 2026-11-07)
    /// ranks by the integrated area itself, which preferentially selects interfered
    /// fragments (their areas are inflated) and so varies run to run.
    /// `predicted` ranks by the library (predicted or empirical) fragment intensity,
    /// a per-precursor constant, so every run sums the same fragments. Astral HYE
    /// 2026-08-26 (pipeline of that date): CV 0.163 -> 0.112 on 6/6 ions at top-3. That
    /// CV gain does not reproduce with 0.8.0: on fixed ProteoBench Astral identifications,
    /// 6/6 ions, the median CV is 0.136 for `observed_area` and 0.151 for `predicted`.
    /// `cross_run` weights each fragment by its consistency across the runs of an
    /// experiment ([`FragmentSelection::CrossRun`]). Both are opt-in.
    /// Under interference `observed_area` compresses the ratios of the minor species: with
    /// 0.8.0 on fixed identifications (ProteoBench default view, ions in at least 3 of 6
    /// runs) the E. coli median log2 A/B (expected -2) is -1.43 / -1.68 / -1.71 for
    /// `observed_area` / `predicted` / `cross_run` on Astral and -1.50 / -1.75 / -1.79 on
    /// Q Exactive AIF, while the global |eps| and the CV get worse on Astral (docs/12,
    /// "Fragment selection under interference").
    /// `pattern_fit` and `pattern_profile` fit the window samples to the library pattern with
    /// one dispersion fitted over the runs of an experiment ([`FragmentSelection::PatternFit`],
    /// [`FragmentSelection::PatternProfile`]).
    ///
    /// Default `pattern_fit` since 2026-11-07, with `window_centre = profile` and
    /// `normalisation = stable_set` (the quantification recipe of docs/12, "Default
    /// quantification recipe"). Where the cross-run step does not run (a single `run`, `quant`
    /// without `--cross-run-from`, fewer than 3 runs sharing a candidate) it is `predicted`
    /// with `top_n_fragments`. `observed_area` restores the previous default. A configuration
    /// that does not set this key and asks for something the pattern fit cannot combine with
    /// (a window that is not the scan form, `interference_envelope`, the per-run
    /// `baseline_subtract = true`, `groups.window_groups > 1` or
    /// `experiment.rt_library_scope = per_run`) gets `observed_area`, with a warning; set
    /// explicitly, those combinations are refused.
    pub fragment_selection: FragmentSelection,
    /// When > 0, integrate each fragment over the `2k+1` scans centred on the
    /// identification apex instead of the descent-walk window (`bound_peak`
    /// window ignored; falls back to it when the apex is unknown). A fixed narrow
    /// window is far less sensitive to interference in the peak wings than the
    /// walked bounds. Default 3 (seven samples) since 2026-10-04; 0 restores the walked
    /// window. Measured 2026-10-04, with the pipeline of that date (before the second
    /// pass became the default in 0.7.0), on the six-file Astral HYE experiment (one
    /// seed, 63,141 precursors quantified in at least 2 runs per condition): median
    /// |log2 ratio error| 0.266 -> 0.163, species-weighted 0.322 -> 0.201, median CV
    /// 0.19 -> 0.10, the identifications unchanged. Those values do not describe 0.8.0.
    /// Under the same ion filter (ProteoBench-scored precursors quantified in at least 2
    /// runs per condition) the 0.8.0 ProteoBench Astral run measures 0.218 and 0.294
    /// (113,876 precursors, one seed). The fixed window still beats the walked one with
    /// 0.8.0 on fixed identifications, ProteoBench default view (ions in at least 3 of 6
    /// runs): Astral species-weighted |eps| 0.355 against 0.475, global 0.238 against
    /// 0.326, CV 0.151 against 0.237; Q Exactive AIF 0.329 against 0.542 (docs/12). Those
    /// 0.8.0 numbers are on 3D second-pass traces that were not yet padded, so the window
    /// was clipped near the edge of the narrow second-pass RT window (docs/12). The width is in samples of the
    /// precursor's window, so it scales with the cycle time; check it on an acquisition
    /// with much wider or narrower peaks.
    pub fixed_scan_halfwidth: usize,
    /// Subtract a per-fragment local background before integrating (fixed-scan
    /// window only). The background is the `baseline_quantile` quantile of the
    /// intensities in the two flanks (`baseline_flank_scans` samples on each side
    /// of the integration window); window intensities are clipped at zero after
    /// subtraction. Targets the additive floor that compresses ratios in the
    /// low-abundance condition.
    ///
    /// `true`, `false` or `"auto"`. `"auto"` (the default since 2026-11-07) subtracts the
    /// experiment background (`baseline_source = experiment`) under the pattern rules, before
    /// the profile centre, the pattern fit and its dispersion, when the experiment's traces
    /// carry an additive floor: when the median over the runs of the share of exactly-zero
    /// flank samples is below `baseline_auto_zero_share`. Centroided Orbitrap traces leave the
    /// flanks empty (85-93% zeros) and keep it off; diaPASEF traces carry a floor (46%) and
    /// turn it on. One decision per experiment, recorded per run in the quant report
    /// (`baseline_auto`) and in the experiment manifest. It needs the cross-run step, so it is
    /// off in a single `run`, in `quant` without `--cross-run-from` and under a rule other
    /// than `pattern_fit` / `pattern_profile`. `false` restores the previous default.
    pub baseline_subtract: BaselineSubtract,
    /// `baseline_subtract = "auto"`: the experiment background is subtracted when the median
    /// over the runs of the share of exactly-zero flank samples is below this. 0.7 separates
    /// the measured Orbitrap runs (0.86-0.93) from diaPASEF (0.46). In `[0, 1]`. Omitted from
    /// the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_zero_share")]
    pub baseline_auto_zero_share: f64,
    /// Flank length (samples per side) used to estimate the background.
    pub baseline_flank_scans: usize,
    /// Quantile of the flank intensities taken as the background level.
    pub baseline_quantile: f64,
    /// When > 0, integrate each fragment over the samples within `fixed_window_s`
    /// seconds of the identification apex (instrument-independent alternative to
    /// `fixed_scan_halfwidth`, which it overrides). 0 (default) = off.
    pub fixed_window_s: f64,
    /// Where the flank background of `baseline_subtract` comes from. `run` (default): the
    /// `baseline_quantile` quantile of this run's flanks. `experiment`: one level per
    /// (candidate, fragment), the mean over every run of the raw flank mean, which the
    /// cross-run step of `run-experiment` fits and subtracts in place of the per-run
    /// quantile (docs/12, "Cross-run fragment selection and background"). Needs
    /// `baseline_subtract = true`. Without the cross-run step (`run`, or `quant` without
    /// `--cross-run-from`) the per-run quantile applies. Benchmark-gated. Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "BaselineSource::is_run")]
    pub baseline_source: BaselineSource,
    /// When > 0, the cross-run step integrates each candidate over its own scan halfwidth
    /// `h = clamp(round(fixed_scan_halfwidth_scale x HWHM), 3, 7)` in every run, in place
    /// of `fixed_scan_halfwidth`. HWHM is the half width at half maximum, in scans, of the
    /// candidate's summed fragment trace in its brightest run, measured in the first pass;
    /// the experiment background is then taken beyond that window. Needs the scan form of
    /// the fixed window (`fixed_scan_halfwidth > 0`, `fixed_window_s = 0`) and
    /// `baseline_source = experiment`. 0 (default) = off. Benchmark-gated. Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub fixed_scan_halfwidth_scale: f64,
    /// Cross-run normalisation of the per-run precursor quantities, by `run-experiment`
    /// after per-run quant and by `mumdia quant-normalise`. `off`: none.
    /// `stable_set`: one log2 shift per run and retention-time bin, the median deviation of a
    /// stable set of ions, those whose profile across the runs belongs to the largest
    /// population of a principal-component subspace of the run space (docs/12, "Cross-run
    /// normalisation"). The result is a separate table per run,
    /// `peptide_quant_normalised.parquet` (`quantity_normalised`), next to an unchanged
    /// `peptide_quant.parquet`, plus the fitted shifts in `quant_normalisation.parquet`.
    /// Default `stable_set` since 2026-11-07 (docs/12, "Default quantification recipe"); `off`
    /// restores the previous default. A configuration that does not set this key and sets
    /// `normalisation_scope = condition` gets `off`, with a warning and a record in the quant
    /// report and the experiment manifest; the rest of the recipe (window centre, fragment
    /// rule, background) is kept. Written to the canonical
    /// configuration except at `off`, so that a configuration setting `off` keeps the hash it
    /// had when `off` was the default.
    #[serde(skip_serializing_if = "CrossRunNormalisation::is_off")]
    pub normalisation: CrossRunNormalisation,
    /// The cross-run MaxLFQ of `run-experiment` reads `quantity_normalised` without its own
    /// median-ratio size factors, in place of `quantity` with them. Off by default, because
    /// the normalisation was measured on precursor quantities only and its effect on protein
    /// quantities is unmeasured. Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub normalisation_lfq: bool,
    /// Which runs the cross-run MaxLFQ of `run-experiment` estimates its median-ratio size
    /// factors over: `all` (default) over every run of the experiment, one factor per run;
    /// `condition` separately within each condition's runs, so replicates of one condition
    /// are made comparable to each other and the differences between conditions stay as
    /// measured; `none` applies no size factor (the raw per-run quantities). It governs
    /// `lfq_maxlfq.parquet` and its `.precursor` / `.peptide` siblings, so `lfq_<run>` of
    /// `proteins.tsv` and `normalised_<run>` of `precursors.tsv`; the per-run `quantity_<run>`
    /// columns stay raw under every scope. `condition` needs every run's condition
    /// (`--condition`, `--sample-sheet` or `experiment.conditions`). It is refused with an
    /// explicit `normalisation = stable_set`; with `normalisation` unset it turns the
    /// stable-set step off and keeps the rest of the quantification recipe. The factors are
    /// written to `lfq_size_factors.tsv` at the experiment root under every scope (docs/12,
    /// "Normalisation scope"). Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "NormalisationScope::is_all")]
    pub normalisation_scope: NormalisationScope,
    /// `stable_set` only: the dimension of the subspace of the run space that holds the
    /// composition effects, fixed. Unset (the default), each iteration counts the
    /// eigenvalues of the most abundant complete ions' deviations above 3 times their
    /// median (at least 1, at most `n_runs - 2`), the rule the method was confirmed with.
    /// That count is fragile: on Q Exactive AIF it chose 2 where the design has two
    /// conditions (docs/12, "Cross-run normalisation"), so a design with `G` sample groups
    /// can fix it at `G - 1`. Must be >= 1 and at most `n_runs - 2`; `run-experiment` refuses
    /// a larger value before it searches. Omitted from the canonical configuration when
    /// unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalisation_rank: Option<usize>,
    /// Where the fixed scan window is centred. `apex`: on the sample nearest the
    /// identification apex. `profile`: on the centre of the 3-sample block, within 2 samples
    /// of that sample, with the largest summed raw intensity of the 6 fragments with the
    /// highest library intensity (ties to the smaller shift), one centre for all of the
    /// candidate's fragments (docs/12, "Profile-centred window and pattern fit"). The
    /// identification apex and `integration_apex_rt` do not move; `integration_lo_rt` and
    /// `integration_hi_rt` report the shifted window. Needs the scan form of the fixed window
    /// (`fixed_scan_halfwidth > 0`, `fixed_window_s = 0`, `fixed_scan_halfwidth_scale = 0`).
    /// Default `profile` since 2026-11-07 (docs/12, "Default quantification recipe"); `apex`
    /// restores the previous default. A configuration that does not set this key gets `apex`
    /// when it sets a fragment rule other than `pattern_fit` / `pattern_profile` (the window
    /// that rule was chosen with), and, with a warning, when it sets a window that is not the
    /// scan form. Written to the canonical
    /// configuration except at `apex`, so that a configuration setting `apex` keeps the hash
    /// it had when `apex` was the default.
    #[serde(skip_serializing_if = "WindowCentre::is_apex")]
    pub window_centre: WindowCentre,
    /// Write which fragments made each precursor quantity: the final quant of `run` and
    /// of `run-experiment` (after the cross-run step and the second pass, when they run)
    /// also writes `quant_fragments.parquet` beside each run's `peptide_quant.parquet`
    /// (`quant_fragments` v1, docs/15): one row per fragment of every quantified candidate,
    /// with its integrated area (after any baseline and envelope, zero areas kept), whether
    /// the rule selected it, its weight and rank in that rule, and the background subtracted
    /// from it. Under the top-N rules and `cross_run` the selected areas times their weights
    /// add up to `quantity`; the pattern rules write NaN weights, because their quantity is
    /// a fit rather than a sum. A viewer reads it to show the fragments behind a quantity.
    /// Off by default: no other artifact, report or manifest entry changes with it, and the
    /// table costs one row per fragment of the quantified candidates. Omitted from the
    /// canonical configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub fragment_detail: bool,
    /// Scanning-quadrupole spectra (SCIEX ZT Scan DIA): quantify from the per-fragment Q1
    /// decisions of `extract.q1_fragments` (which it needs; psms_extracted v6). Every
    /// fragment trace of an accepted candidate is first collapsed to one value per cycle:
    /// the steps of a cycle (the interleaved samples of the windows that cover the
    /// precursor) are combined as the least-squares amplitude `sum(w x) / sum(w^2)` under
    /// the weights `w` (the calibrated isotope-envelope transmission at the precursor's
    /// calibrated expected Q1 centre), at the mean retention time of the cycle. On those cycle traces the fragments that do not belong (interfered or absent)
    /// are left out of the quantity when at least `q1_min_belonging` fragments belong: out of
    /// the profile that centres the window, out of the top-N ranking and out of the pattern
    /// fit in that run (the pattern set and its scale stay those of the experiment). With
    /// fewer, the candidate keeps every fragment (`q1_quant = fallback` in peptide_quant v4).
    /// The fixed window then counts cycles, not steps. Reads the run's `psms_extracted` (its
    /// report records the Q1 model) and its spectra_ms2 v3 (step and cycle of each sample):
    /// `run` and `run-experiment` pass them, `mumdia quant` takes `--psms-extracted` and
    /// `--spectra-ms2`. Refused with `fragment_selection = cross_run` (its weights would read
    /// a left-out fragment as zero). Default false. Benchmark-gated: no known-ratio ZT Scan
    /// data has been measured (docs/12, "Quantification from the fragments that belong").
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_false")]
    pub q1_fragments: bool,
    /// `q1_fragments`: the fewest fragments that belong for the quantity to be restricted to
    /// them; a candidate with fewer keeps every fragment, on the same cycle traces. At least 1.
    /// Default 3 (75.6% of the accepted targets on the ZT Scan K562 run, 0.8% of the decoys).
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_default_q1_min_belonging")]
    pub q1_min_belonging: usize,
    /// Scanning-quadrupole spectra (SCIEX ZT Scan DIA, spectra_ms2 v3 written under
    /// `convert.isolation_half_width`): the fixed scan window's half-width in Q1 cycles rather
    /// than in samples. A ZT Scan trace interleaves the steps of every window that covers the
    /// precursor, about five a cycle for a 3.8 m/z window swept in 0.76 m/z steps, so
    /// `fixed_scan_halfwidth` 3 spans about 1.4 cycles of a peak 3-6 cycles wide. With this set,
    /// each candidate's half-width in samples is this many cycles times its samples per cycle
    /// (the median count of its trace's samples in one cycle, each located in the sweep by
    /// retention time), and under `q1_fragments`, whose traces hold one value per cycle, this
    /// many values. Everything that reads the scan window (the profile centre, the pattern fit,
    /// the background flanks beyond it) reads that half-width. Applies only to a run whose
    /// spectra record the sweep; on any other run `fixed_scan_halfwidth` applies, which the
    /// quant report records. Needs the scan form of the fixed window (`fixed_scan_halfwidth >
    /// 0`, `fixed_window_s = 0`); refused with `fixed_scan_halfwidth_scale`, which chooses each
    /// candidate's half-width too. `run` and `run-experiment` pass the spectra; `mumdia quant`
    /// takes `--spectra-ms2`. 0 is off. Measured on the ZT Scan K562 three-run experiment
    /// (docs/37_ztscan.md): median precursor CV 0.273 at the default window, 0.107 at 3
    /// cycles and 0.102 at 4, the identifications unchanged; no known-ratio ZT Scan data has
    /// been measured, so whether the wider span adds interference bias is open. Unset
    /// (`null` or `"auto"`, the default since 0.12.0) it is automatic: 4
    /// ([`ZTSCAN_Q1_CYCLE_HALFWIDTH`]) for a ZT Scan search whose fixed window has the scan
    /// form, 0 for every other search (docs/37_ztscan.md, "Automatic for ZT Scan files").
    /// Omitted from the canonical configuration while unset or 0.
    #[serde(
        deserialize_with = "de_q1_cycle_halfwidth",
        skip_serializing_if = "is_unset_or_zero"
    )]
    pub q1_cycle_halfwidth: Option<usize>,
    /// Which keys of the quantification recipe the configuration file set. Not part of the
    /// configuration: [`Config::from_json`] fills it, and [`Config::resolve_quant_recipe`]
    /// reads it to tell a default that does not fit the rest of the configuration (replaced,
    /// with a warning) from an explicit request (refused by validation).
    #[serde(skip)]
    pub explicit: QuantExplicit,
    /// The recipe defaults [`Config::resolve_quant_recipe`] replaced, in order, each with the
    /// value it chose and why. Not part of the configuration (so not of its hash): the quant
    /// report (`params.recipe_resolved`) and the experiment manifest
    /// (`experiment.quant_recipe_resolved`) record it when it is not empty, so a run whose
    /// log nobody read still says what it quantified with.
    #[serde(skip)]
    pub resolved: Vec<QuantResolved>,
}

/// The keys of the quantification recipe a configuration file set explicitly. See
/// [`QuantConfig::explicit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuantExplicit {
    pub fragment_selection: bool,
    pub window_centre: bool,
    pub normalisation: bool,
}

/// One default of the quantification recipe that [`Config::resolve_quant_recipe`] replaced.
/// See [`QuantConfig::resolved`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QuantResolved {
    /// The key under `quant`, e.g. `normalisation`.
    pub key: String,
    /// The value it was given, as the configuration writes it, e.g. `off`.
    pub value: String,
    /// The value it would have had, e.g. `stable_set`.
    pub default: String,
    /// Why the default did not apply.
    pub reason: String,
}

impl QuantResolved {
    /// The log line of this replacement.
    pub fn note(&self) -> String {
        format!(
            "quant.{} = {} in place of the default {}: {}",
            self.key, self.value, self.default, self.reason
        )
    }
}

/// `extract.memory_budget_gib` and `rescore.max_feature_matrix_gib`: `0` or `null` (off), a
/// number of GiB, or `"auto"` (what both keys are when unset). See
/// [`ExtractConfig::memory_budget_gib`] and [`RescoreConfig::max_feature_matrix_gib`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MemoryBudget {
    /// No budget (`0` or `null`).
    #[default]
    Off,
    /// This process's share of the memory it can count on (`"auto"`).
    Auto,
    /// A budget of this many GiB.
    Gib(f64),
}

/// `rescore.max_feature_matrix_gib` in the canonical configuration: a number, with `"auto"`
/// and off both `0.0`, which is what every configuration wrote before `"auto"` existed.
fn ceiling_as_number<S: serde::Serializer>(v: &MemoryBudget, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_f64(match v {
        MemoryBudget::Gib(g) => *g,
        MemoryBudget::Off | MemoryBudget::Auto => 0.0,
    })
}

impl Serialize for MemoryBudget {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => s.serialize_f64(0.0),
            Self::Auto => s.serialize_str("auto"),
            Self::Gib(v) => s.serialize_f64(*v),
        }
    }
}

impl<'de> Deserialize<'de> for MemoryBudget {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = MemoryBudget;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a number of GiB >= 0 or \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if !v.is_finite() || v < 0.0 {
                    return Err(E::invalid_value(serde::de::Unexpected::Float(v), &self));
                }
                Ok(if v == 0.0 {
                    MemoryBudget::Off
                } else {
                    MemoryBudget::Gib(v)
                })
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                self.visit_f64(v as f64)
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                self.visit_f64(v as f64)
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(MemoryBudget::Off)
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "auto" => Ok(MemoryBudget::Auto),
                    _ => Err(E::invalid_value(serde::de::Unexpected::Str(v), &self)),
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// `quant.baseline_subtract`: `false`, `true` or `"auto"`. See
/// [`QuantConfig::baseline_subtract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BaselineSubtract {
    /// No background is subtracted (`false`).
    Off,
    /// The background of `baseline_source` is subtracted (`true`).
    On,
    /// The experiment background is subtracted under the pattern rules when the flanks carry
    /// a floor (`"auto"`, the default).
    #[default]
    Auto,
}

impl BaselineSubtract {
    /// `true`: subtracted whatever the data.
    pub fn is_on(self) -> bool {
        self == Self::On
    }

    /// `"auto"`: decided from the share of exactly-zero flank samples.
    pub fn is_auto(self) -> bool {
        self == Self::Auto
    }
}

impl Serialize for BaselineSubtract {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => s.serialize_bool(false),
            Self::On => s.serialize_bool(true),
            Self::Auto => s.serialize_str("auto"),
        }
    }
}

impl<'de> Deserialize<'de> for BaselineSubtract {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = BaselineSubtract;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("true, false or \"auto\"")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(if v {
                    BaselineSubtract::On
                } else {
                    BaselineSubtract::Off
                })
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "auto" => Ok(BaselineSubtract::Auto),
                    _ => Err(E::invalid_value(serde::de::Unexpected::Str(v), &self)),
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// The default of [`QuantConfig::baseline_auto_zero_share`].
pub const BASELINE_AUTO_ZERO_SHARE: f64 = 0.7;

fn is_default_zero_share(v: &f64) -> bool {
    *v == BASELINE_AUTO_ZERO_SHARE
}

/// Centre of the fixed scan window. See [`QuantConfig::window_centre`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WindowCentre {
    /// The sample nearest the identification apex (the default before 2026-11-07).
    Apex,
    /// The largest 3-sample block of the summed top-6 library fragments within 2 samples
    /// (default).
    #[default]
    Profile,
}

impl WindowCentre {
    /// The previous default, which the canonical configuration omits so that a configuration
    /// setting it keeps the hash it had then.
    pub fn is_apex(&self) -> bool {
        *self == WindowCentre::Apex
    }
}

/// Cross-run normalisation of precursor quantities. See [`QuantConfig::normalisation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CrossRunNormalisation {
    /// No normalisation table is written (the default before 2026-11-07).
    Off,
    /// Per-run, retention-time-binned median of the log2 deviations of a stable set of
    /// ions, selected by their profile across the runs (`stages::quant_stable`). Default.
    #[default]
    StableSet,
}

impl CrossRunNormalisation {
    /// The previous default, which the canonical configuration omits so that a configuration
    /// setting it keeps the hash it had then.
    pub fn is_off(&self) -> bool {
        *self == CrossRunNormalisation::Off
    }
}

/// Which runs the cross-run size factors are estimated over. See
/// [`QuantConfig::normalisation_scope`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NormalisationScope {
    /// One median-ratio factor per run over every run of the experiment (default).
    #[default]
    All,
    /// Median-ratio factors estimated within each condition's runs.
    Condition,
    /// No size factor: the raw per-run quantities.
    None,
}

impl NormalisationScope {
    /// The default, which the canonical configuration omits.
    pub fn is_all(&self) -> bool {
        *self == NormalisationScope::All
    }

    /// The configuration spelling (`all`, `condition`, `none`).
    pub fn as_str(&self) -> &'static str {
        match self {
            NormalisationScope::All => "all",
            NormalisationScope::Condition => "condition",
            NormalisationScope::None => "none",
        }
    }
}

/// Why a condition label is unusable, if it is: empty after trimming, or holding a tab,
/// a line break or another control character (the label is a column value of
/// `lfq_size_factors.tsv` and of a sample sheet).
pub fn condition_label_problem(label: &str) -> Option<&'static str> {
    if label.trim().is_empty() {
        return Some("it is empty");
    }
    if label.chars().any(|c| c.is_control()) {
        return Some("it holds a tab, a line break or another control character");
    }
    None
}

impl QuantConfig {
    /// The quantification defaults before 2026-11-07: the window centred on the
    /// identification apex, the top-N fragments ranked by observed area, no background and no
    /// cross-run normalisation. A configuration that sets
    /// `{"window_centre": "apex", "fragment_selection": "observed_area",
    /// "baseline_subtract": false, "normalisation": "off"}` quantifies with exactly these
    /// values, and its canonical configuration is the one the previous default had.
    pub fn previous_defaults() -> QuantConfig {
        QuantConfig {
            fragment_selection: FragmentSelection::ObservedArea,
            window_centre: WindowCentre::Apex,
            normalisation: CrossRunNormalisation::Off,
            baseline_subtract: BaselineSubtract::Off,
            ..QuantConfig::default()
        }
    }

    /// Whether quantification needs the cross-run step of `run-experiment`: a first quant
    /// pass over every run, a fit over their fragment tables, and a second pass with it.
    /// The one trigger of that step.
    pub fn needs_cross_run_fit(&self) -> bool {
        self.fragment_selection.uses_cross_run_weights()
            || self.fragment_selection.uses_pattern_fit()
            || self.baseline_source == BaselineSource::Experiment
            || self.fixed_scan_halfwidth_scale > 0.0
    }

    /// Whether quantification reads the run's Q1 sweep (spectra_ms2 v3): under
    /// [`QuantConfig::q1_fragments`] or [`QuantConfig::q1_cycle_halfwidth`]. `run` and
    /// `run-experiment` hand quant the spectra exactly then.
    pub fn reads_q1_sweep(&self) -> bool {
        self.q1_fragments || self.q1_cycles() > 0
    }

    /// [`QuantConfig::q1_cycle_halfwidth`] in cycles: 0 while it is off or unresolved.
    pub fn q1_cycles(&self) -> usize {
        self.q1_cycle_halfwidth.unwrap_or(0)
    }

    /// Whether the cross-run MaxLFQ of `run-experiment` reads the normalised quantity
    /// ([`QuantConfig::normalisation_lfq`]), given that the normalisation ran.
    pub fn lfq_reads_normalised(&self) -> bool {
        !self.normalisation.is_off() && self.normalisation_lfq
    }
}

/// Fragment ranking for the quant top-N sum. See [`QuantConfig::fragment_selection`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FragmentSelection {
    /// Rank fragments by their own integrated area (the default before 2026-11-07).
    ObservedArea,
    /// Rank fragments by library intensity (`predicted_intensity` in the chromatogram table).
    Predicted,
    /// Weight every fragment by its consistency across the runs of an experiment, fitted
    /// by the cross-run step of `run-experiment`: the quantity is `sum(weight x area)` with
    /// the same weights in every run (docs/12, "Cross-run fragment selection and
    /// background"). Where no weight was fitted (single run, `quant` without
    /// `--cross-run-from`, a candidate with no positive weighted area), `predicted`
    /// applies, with `top_n_fragments`.
    CrossRun,
    /// Fit the window samples of the candidate's 10 fragments with the largest library
    /// intensity (observed in at least one run of the experiment) to the library pattern
    /// `predicted_intensity^1.5`, in two robust levels: a rank-1 fragment x time model whose
    /// cells are winsorised at the model plus one standard deviation, then a fit of the
    /// winsorised areas to the pattern, both with Huber weights on the excess over the model
    /// and a noise variance `phi mu + (0.5 mu)^2 + phi^2`. `phi` is one dispersion per
    /// experiment, the variance over mean of the run-normalised fragment areas of every
    /// candidate in at least 3 runs, so the rule needs the cross-run step of
    /// `run-experiment` and at least 3 runs (docs/12, "Profile-centred window and pattern
    /// fit"). Without the step, or where `phi` cannot be estimated, `predicted` applies,
    /// with `top_n_fragments`. Needs the scan form of the fixed window and refuses the
    /// per-run baseline and the envelope; the experiment background
    /// (`baseline_source = experiment`, or `baseline_subtract = "auto"` where it applies) is
    /// subtracted from the samples before the profile centre, the fit and its dispersion.
    /// Default since 2026-11-07.
    #[default]
    PatternFit,
    /// As `pattern_fit`, but the quantity is the integral of the rank-1 model's elution
    /// profile over the window (the first level alone), times the pattern scale. Same
    /// needs and fallbacks. Benchmark-gated.
    PatternProfile,
}

impl FragmentSelection {
    /// Whether the cross-run step fits one weight per (candidate, fragment) for this rule.
    pub fn uses_cross_run_weights(self) -> bool {
        self == Self::CrossRun
    }

    /// Whether the cross-run step fits the pattern model's dispersion and fragment sets for
    /// this rule.
    pub fn uses_pattern_fit(self) -> bool {
        matches!(self, Self::PatternFit | Self::PatternProfile)
    }

    /// Whether this rule ranks by `predicted_intensity`, itself or in its fallback.
    pub fn ranks_by_predicted(self) -> bool {
        !matches!(self, Self::ObservedArea)
    }
}

/// Source of the flank background level. See [`QuantConfig::baseline_source`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BaselineSource {
    /// The `baseline_quantile` quantile of this run's flanks.
    #[default]
    Run,
    /// The mean flank level over every run of the experiment (cross-run step).
    Experiment,
}

impl BaselineSource {
    /// The default, which the canonical configuration omits.
    pub fn is_run(&self) -> bool {
        *self == BaselineSource::Run
    }
}

/// The default of [`QuantConfig::q1_min_belonging`].
pub const Q1_MIN_BELONGING: usize = 3;

fn is_default_q1_min_belonging(v: &usize) -> bool {
    *v == Q1_MIN_BELONGING
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            q_threshold: 0.01,
            top_n_fragments: 3,
            top_n_peptides: 3,
            rollup: RollupMethod::TopNSum,
            bound_peak: true,
            peak_fraction: 1.0 / 6.0,
            peak_grace: 1,
            peak_window_mode: PeakWindowMode::PerCandidate,
            reliable_q: 0.001,
            q_filter: QuantQColumn::PeptideQ,
            interference_envelope: false, // apex-outward interference envelope off by default
            // The quantification recipe (2026-11-07): profile-centred window, pattern fit,
            // stable-set normalisation and the background chosen from the data.
            fragment_selection: FragmentSelection::PatternFit,
            fixed_scan_halfwidth: 3, // fixed +/-3-sample window (2026-10-04)
            baseline_subtract: BaselineSubtract::Auto,
            baseline_auto_zero_share: 0.7, // BASELINE_AUTO_ZERO_SHARE
            baseline_flank_scans: 12,
            baseline_quantile: 0.25,
            fixed_window_s: 0.0,
            baseline_source: BaselineSource::Run,
            fixed_scan_halfwidth_scale: 0.0,
            normalisation: CrossRunNormalisation::StableSet,
            normalisation_lfq: false,
            normalisation_scope: NormalisationScope::All,
            normalisation_rank: None,
            window_centre: WindowCentre::Profile,
            fragment_detail: false,
            q1_fragments: false,
            q1_min_belonging: 3, // Q1_MIN_BELONGING
            q1_cycle_halfwidth: None,
            explicit: QuantExplicit::default(),
            resolved: Vec::new(),
        }
    }
}

/// Match-between-runs strategy (docs/12_quant_lfq_align_mbr_report_audit.md, "Second
/// pass"). Read by `run-experiment` only; a single-run `run` has no other run to match.
///
/// `SecondPass` (the default since 2026-10-13) searches every run a second time on an
/// empirical library: the precursors the pooled first pass accepted experiment-wide
/// (`precursor_q <= mbr.q_anchor`), each with its paired library decoy, both given the
/// precursor's cross-run consensus retention time (`stages::second_pass`). The second pass is
/// an ordinary search of that library, with its own seed, retention-time calibration,
/// extraction and one pooled target-decoy rescore, and it is what the experiment reports.
/// Measured against the first pass on four pools (docs/12):
///
/// | pool | per-run IDs at 1% | null |
/// |---|---|---|
/// | ProteoBench Astral entrapment, 3 runs x 3 NN seeds | +8.0% | entrapment FDP 0.95% -> 0.70% |
/// | 22 HeLa runs, human + yeast + E. coli library | +16.9% | species FDP 1.42% -> 0.80% |
/// | 216 single cells + 24 blank wells | +54% to +57% | decoys 0.97% -> 0.98%, 0 IDs in blanks |
/// | 22-run HYE mixture | proteins 4,366 -> 5,298 | E. coli log2 A/B -1.71 -> -1.48 |
///
/// The last row is the known gap: quantities of the precursors the second pass adds in runs
/// where they are weak compress the ratios (CV 0.255 -> 0.245, median |error| 0.238 ->
/// 0.252). That is a quantification limitation, not a false identification.
///
/// `RtTransfer` was the earlier rescuable-tier transfer, removed in 0.15.0. It accepted an
/// already extracted, sub-threshold candidate on retention-time agreement alone. On the same
/// pools its transfers measured 2.3-2.7% entrapment FDP (ProteoBench) and about 4x the
/// false-ID rate of the direct identifications (single cells). The variant still parses and
/// serialises, so the canonical configuration does not move, but `RETIRED` and
/// `validate()` refuse it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MbrStrategy {
    /// No match-between-runs: the first pass is the result.
    None,
    /// Search every run again on the empirical library of the first pass (default).
    #[default]
    SecondPass,
    /// Removed in 0.15.0 and refused; kept so the type serialises as before.
    /// `empirical_library` and `full`, which behaved the same, are read as this strategy.
    #[serde(alias = "empirical_library", alias = "full")]
    RtTransfer,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MbrConfig {
    pub strategy: MbrStrategy,
    /// The first-pass cut (validated at 0.01). Under `second_pass`, the experiment-wide
    /// `precursor_q` at which a target enters the empirical library, and the `run_psm_q` at
    /// which one run's apex counts toward its consensus retention time.
    pub q_anchor: f64,
    /// Read by nothing since the transfer was removed in 0.15.0; kept so the canonical
    /// configuration does not move. `validate()` warns when it is set.
    pub min_anchor_runs: usize,
    /// Read by nothing since 0.15.0, like `min_anchor_runs`.
    pub q_transfer: f64,
    /// Read by nothing since 0.15.0, like `min_anchor_runs`.
    pub consensus_corr_min: f64,
    /// Read by nothing since 0.15.0, like `min_anchor_runs`. Interpreter resolution still
    /// clears an `"auto"` to null.
    pub python: Option<String>,
    /// Under `strategy = second_pass`: the `rescore.prefilter_keep_decoys` of the
    /// second-pass rescore only (0 = no prefilter there). Unset, the second pass uses
    /// `rescore.prefilter_keep_decoys` like the first. The first pass pools every candidate
    /// of every run (59M and 106M PSMs on 18- and 27-run Astral experiments) and needs the
    /// cut for memory; the second-pass pool holds the empirical library's candidates (6.6M
    /// and 4.1M PSMs on the same two), where the cut cost 4.2-4.8% of the precursors on a plate of
    /// single cells. Must be in [0, 1). Left out of the canonical configuration when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub second_pass_prefilter_keep_decoys: Option<f64>,
    /// Under `strategy = second_pass`: the `extract.gate_support_min` of the second-pass
    /// extraction only (0 = no support gate there). Unset (the default), it is 0 when a run of
    /// the experiment carries per-peak 1/K0 (part of the diaPASEF default), and otherwise the
    /// second pass uses `extract.gate_support_min` like the first. The gate's default (0.845
    /// on spectra that carry 1/K0) bounds the first pass's memory on a full library; the
    /// second pass searches the small empirical library, where it rejected precursors at
    /// their first-pass apex. Off in the second pass, through `run-experiment`, three NN
    /// seeds, precursors per run at `run_psm_q` 1%: 200 pg diaPASEF 5,418 -> 7,262, 250 pg
    /// 8,828 -> 10,111, ProteoBench HYE 91,826 -> 96,356, decoy fraction unchanged
    /// (docs/12, "Second pass"). Must be finite and >= 0. Left out of the canonical
    /// configuration when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub second_pass_gate_support_min: Option<f64>,
    /// Under `strategy = second_pass`, `run-experiment` only: write a Boolean
    /// `first_pass_id` into every run's `peptide_quant` (v3), true where the row's precursor
    /// had a first-pass identification in that run (`run_psm_q <= q_anchor`, target), and a
    /// `first_pass_<run>` column per run into the experiment-wide `peptides.tsv`. It is
    /// evidence for a reporting filter (`bench/quant_condition_gate.py`), not a filter: no
    /// identification, quantity or q-value changes. Quantities of conditions where no run
    /// has a first-pass identification are the most compressed ones (docs/12, "Second
    /// pass"). Off by default; then nothing is written and both tables keep their bytes.
    /// Left out of the canonical configuration when off.
    #[serde(skip_serializing_if = "is_false")]
    pub first_pass_flag: bool,
}
impl Default for MbrConfig {
    fn default() -> Self {
        Self {
            strategy: MbrStrategy::SecondPass,
            q_anchor: 0.01,
            min_anchor_runs: 2,
            q_transfer: 0.01,
            consensus_corr_min: 0.0,
            python: None,
            second_pass_prefilter_keep_decoys: None,
            second_pass_gate_support_min: None,
            first_pass_flag: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RescoreConfig {
    pub classifier: RescorerKind,
    pub folds: usize,
    pub train_fdr: f64,
    /// number of semi-supervised iterations for the native rescorer.
    pub num_iter: usize,
    /// Refuse a rescore whose in-memory feature matrix would exceed this many GiB.
    /// Unset is `"auto"` (the default since 0.16.0): the ceiling is the memory the process
    /// can count on (what it holds plus what the system or its cgroup still has), so only a
    /// matrix that cannot fit by itself is refused, and nothing is without a memory reading.
    /// `0` or `null`: no ceiling, the behaviour before 0.16.0.
    ///
    /// The matrix is a flat f32 `FeatureMatrix`: four bytes per value. Without a ceiling an
    /// experiment-wide rescore over enough runs was simply killed by the
    /// OS after however long it took to get there. `native_tda` fits its folds one at a
    /// time and holds one standardised training copy, `(folds - 1) / folds` of the matrix,
    /// so its peak is `1 + (folds - 1) / folds` times this figure: 1.67x at the default 3
    /// folds, 1.80x at 5, approaching 2x and never above it. It does not grow with `folds`.
    ///
    /// Setting a ceiling converts that into an error at startup, naming the estimate and
    /// the two ways out. It is not a batching implementation: sub-batching changes which
    /// PSMs share a pooled `q_value`, so it is the operator's decision, not a silent one.
    ///
    /// It decides whether the stage runs, not what it computes: the canonical configuration
    /// writes `"auto"` as the `0.0` it wrote before the key had it, so no hash moves.
    #[serde(serialize_with = "ceiling_as_number")]
    pub max_feature_matrix_gib: MemoryBudget,
    /// Send only the strongest competed PSMs to the classifier: those a quick
    /// cross-validated linear model scores above the decoy that completes this fraction of
    /// the decoys (default 0.35); 0 keeps every PSM. The model is fitted per experiment on
    /// `prefilter_features` (a default list when unset): for each fold a logistic regression
    /// of the targets at `train_fdr` against the decoys of a 400,000-row sample of the other
    /// folds (when that sample holds too few confident targets, the fold starts from
    /// `prelim_score` or the seed score `log_seed_hyperscore`, whichever passes more targets at
    /// q 0.1 over all the other folds, and those targets join the sample), refitted three times, and
    /// every PSM is scored by the model of the fold it is held out of, on the rescore's own
    /// fold keys. Targets and decoys above the cut are all
    /// kept, so the share of rows kept follows the pool: 36% on a six-run diaPASEF pool, 49%
    /// on a six-run Astral pool at 0.35. The classifier, its q values and the scored table
    /// see only the kept rows; a dropped PSM is not identified. When the model cannot be
    /// fitted (too few confident targets, a missing or non-finite column) or the cut would
    /// keep fewer decoys than `min_train_decoys` (100 at least) every PSM goes to the classifier
    /// with a warning, and a pool smaller than `prefilter_min_psms` is not cut. Must be in
    /// [0, 1). The default since 2026-10-17: at
    /// 0.35 within 0.11% of the peptides on diaPASEF, Astral and Orbitrap pools, an
    /// unchanged species-entrapment FDP and carbamidomethyl null, for 41-45% of the rescore
    /// wall time and 54-60% of its peak memory (docs/35_diapasef.md section 16).
    pub prefilter_keep_decoys: f64,
    /// The fewest competed PSMs a pool needs before `prefilter_keep_decoys` cuts it (default
    /// 1,000,000); a smaller pool goes to the classifier whole. The prefilter is a speed and
    /// memory lever for large pools: on the 27,376-PSM Orbitrap AIF entrapment run it saved 2 s
    /// of a 10 s rescore and cost 1.3% of the real precursors at an unchanged FDP, while every
    /// pool measured from 1.8 million PSMs up lost nothing (docs/35_diapasef.md section 16).
    /// 0 cuts every pool.
    pub prefilter_min_psms: usize,
    /// The feature columns the prefilter model reads; unset is a default list of agreement,
    /// co-elution, intensity, matched-count, retention-time, MS1 and peak-shape features.
    /// Names the competed table does not carry are skipped with a warning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefilter_features: Option<Vec<String>>,
    pub python: Option<String>,
    /// Protein-accession substring marking spike-in (entrapment) negatives, e.g.
    /// "_HUMAN". Required when `classifier = entrapment`; PSMs whose protein
    /// contains it are the empirical false population.
    pub entrapment_marker: Option<String>,
    /// If a protein also contains this substring it is NOT counted as
    /// entrapment (the sample's own species, e.g. "_ECOLI"): shared peptides
    /// then count as real targets. `None` = the marker alone decides.
    pub entrapment_exclude: Option<String>,
    /// Protein substrings marking genuine contaminants inside the spike-in
    /// proteome (e.g. "KRT", "ALBU", keratin/albumin entry-name tokens). A PSM
    /// matching `entrapment_marker` but also one of these is treated as a REAL
    /// target, not an entrapment negative: such peptides are truly present
    /// (handling contaminants) so using them as negatives mislabels real signal
    /// and inflates the estimated FDR. Empty = every spike-in hit is a negative.
    pub entrapment_contaminant_markers: Vec<String>,
    /// N_real_lib / N_entrap_lib. Scales the entrapment FDR estimate so it is
    /// unbiased when the spike-in library differs in size from the real one.
    pub entrapment_ratio: f64,
    /// When true, any sidecar/classifier failure or misconfiguration (Mokapot or
    /// entrapment sidecar error, entrapment mode with no
    /// entrapment PSMs) is a hard error instead of a silent fall back to the
    /// native rescorer. Default true so a named scientific workflow cannot
    /// silently execute a different model; set false only for explicit legacy
    /// compatibility.
    pub strict: bool,
    /// How the feature matrix reaches a sidecar rescorer. See [`Handoff`]. Defaults to
    /// `raw`, which applies to nn_torch only: mokapot always receives the tab-separated PIN
    /// (with a warning when another handoff is set), and the entrapment sidecar its own
    /// parquet table.
    #[serde(default)]
    pub handoff: Handoff,
    /// Restrict the classifier's input to these feature columns, by name. Absent (the
    /// default) falls through to `feature_preset`.
    ///
    /// The restriction is a projection, not a reordering: the columns keep the order of
    /// the feature schema, only those named are read out of the competed table, and the
    /// matrix, the sidecar handoff and the training all shrink with the list. Feature
    /// selection is a memory and I/O lever, not a speed one (docs/28 section 7), and any
    /// list must clear the sensitivity gate before it becomes a default.
    ///
    /// Mutually exclusive with [`RescoreConfig::features_file`]. Every name must exist in
    /// the competed table's schema; a missing one is an error, never a silent drop.
    pub features: Option<Vec<String>>,
    /// The same restriction, read from a file with one feature name per line (blank lines
    /// and `#` comments ignored), which is how a 100+ name list stays readable.
    pub features_file: Option<String>,
    /// Named feature list used when neither `features` nor `features_file` is set. `all`
    /// is every feature the competed table carries. `compact` is the 114-name list of
    /// docs/28 section 12 (`bench/feature_selection/fs_union75_dedup.txt`, embedded in the
    /// binary), which with the hard-negative training recipe reproduced the full Extended
    /// set within seed noise on three pools (HYE A01 +1.2%, AIF -0.2%, entrapment +4.9%,
    /// spike-in FDP unchanged) at 3.4x less rescore memory. Preset names the table lacks
    /// are skipped with a log line rather than an error, so a preset tolerates a smaller
    /// `features.set`; the intersection must not be empty. Explicit lists stay strict.
    /// Default `all`: the projection is a memory lever (3.4x smaller rescore matrix), not a
    /// sensitivity one, and it cost 1.2% on the held-out HYE B01 pool under the default
    /// training (+0.2% / -0.1% / +1.5% on A01 / AIF / entrapment), so it is the option for
    /// pooled rescoring on small machines (docs/28 section 21), not the default.
    pub feature_preset: FeaturePreset,
    /// Cap the decoys the sidecar TRAINS on at this multiple of the targets it selected
    /// that iteration; 0 trains on every decoy, which is about 19:1 on a DIA pool and is
    /// where the rescore spends its time.
    ///
    /// This thins gradient steps only. Selection, scoring, target-decoy competition and
    /// q-values still run over the full pool, so the cap cannot loosen the q threshold;
    /// what it can move is the learned boundary. Default 2 since 2026-09-16, measured
    /// against the previous 3 with three seeds on two pools and on the entrapment pool:
    /// Astral six-run pool 116,711 against 116,309 peptides (+0.35%), HYE B01 63,096
    /// against 63,004 (+0.15%), AIF spike-in library +0.56% real peptides at an empirical
    /// FDP of 1.025% against 1.044%, at 16% less rescore wall. `1` with `margin` selection
    /// is still the recipe that loses 10% on the entrapment pool (docs/28).
    pub train_neg_ratio: f64,
    /// Which decoys survive [`RescoreConfig::train_neg_ratio`]. See [`NegSelect`].
    pub train_neg_select: NegSelect,
    /// Stratified thinning of whatever survived the cap: a fraction in (0, 1], or a row
    /// cap when > 1. Positives and negatives are thinned by the same factor, so the class
    /// balance is unchanged. 0 (the default) keeps every row.
    pub train_subsample: f64,
    /// Reuse the previous iteration's weights and optimiser state, running this many
    /// epochs from the second self-training iteration on instead of a full fresh fit.
    /// 0 (the default) refits from scratch every iteration, which is 25 epochs x 10
    /// iterations x 3 folds of the whole training set.
    pub train_warm_epochs: usize,
    /// Under `train_neg_select = hybrid`, the share of the negative budget taken from the
    /// margin (highest-scoring decoys); the rest is sampled at random. Default 0.5.
    pub train_margin_frac: f64,
    /// Independent self-training passes whose out-of-fold scores are rank-averaged. 1 (the
    /// default) is a single pass. 3 was the one knob positive on every pool of the seeded
    /// sweep (docs/28 section 17), at three times the training cost.
    pub seeds: usize,
    /// Shadow demotion: demote (below every other score) a candidate of either label when at
    /// least this many of its library fragments lie within `shadow_ppm` of a fragment of a
    /// higher-scoring, first-pass-accepted target in the same run and isolation window with
    /// its apex within `shadow_rt_s`; the candidate's own base peptide never lends. Default 3
    /// since 2026-10-08; 0 is off. Without the inputs below it is skipped with a warning. Needs the library fragments and the runs' isolation windows, which
    /// `run` and `run-experiment` pass and `rescore` takes as `--lib-fragments` and
    /// `--isolation-windows`.
    pub shadow_min_shared: usize,
    /// Fragment m/z tolerance (ppm) of the shadow test.
    pub shadow_ppm: f64,
    /// Apex RT distance (seconds) within which a lender counts.
    pub shadow_rt_s: f64,
    /// Candidates examined per run: the top `shadow_region x accepted` rows by first-pass
    /// score.
    pub shadow_region: usize,
    /// The 1/K0 term of the shadow test on a run whose spectra carry ion mobility: a lender
    /// counts only when its apex 1/K0 is within this distance (V s cm^-2) of the
    /// candidate's own. Two precursors co-isolated in one diaPASEF slot but separated in
    /// mobility do not share fragment peaks, so a shared fragment m/z is not borrowed
    /// evidence there. The apex 1/K0 is joined from each run's `psms_extracted` on
    /// `(candidate_id, selected_peak_rank)`; a row without one (3D data, or a lender or
    /// candidate whose apex 1/K0 is null) keeps the m/z-and-RT test alone. Default 0: off,
    /// bit-identical to before the key existed. Benchmark-gated (docs/35_diapasef.md).
    /// Omitted from the canonical configuration at its default.
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub shadow_im_tolerance: f64,
    /// The Q1 term of the shadow test on scanning-quadrupole spectra (`extract.q1_fragments`,
    /// which it needs, with `shadow_min_shared > 0`). A lender is co-isolated when the two
    /// precursors share a Q1 step (their m/z closer than twice the calibrated window's reach)
    /// instead of when both fall in one isolation window, and each shared fragment counts by
    /// where its signal sits in Q1: nothing when the candidate's patch has no signal for it,
    /// nothing when its Q1 centre is the candidate's, all of it when it is the lender's, a
    /// share in between (a two-component split of its centre), and all of it when the two
    /// precursors are closer than the decision's offset tolerance, where Q1 cannot tell
    /// them apart (docs/11_compete_rescore_fdr.md). `"auto"` (the default since 0.12.0):
    /// on for a ZT Scan search with `extract.q1_fragments` on and `shadow_min_shared > 0`,
    /// off for every other search ([`ZtSwitch`], docs/37_ztscan.md). Omitted from the
    /// canonical configuration unless on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub shadow_q1: ZtSwitch,
    /// Fewest decoys the classifier is trained with. Below this the learned classifier
    /// is not trained (a handful of decoys lets it overfit, one decoy then outranks every
    /// target and nothing passes 1%): the candidates are ranked by their untrained
    /// `prelim_score` and q-values come from plain target-decoy competition, with a
    /// warning and `classifier = "prelim_score_few_decoys"` in the scored table's report.
    /// A strict gate on a very small or very clean run can leave this few. 0 disables it.
    pub min_train_decoys: usize,
}

/// Named feature list for `RescoreConfig::feature_preset`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaturePreset {
    /// Every feature column of the competed table.
    #[default]
    All,
    /// The 114-feature list of docs/28 section 12, embedded in the engine.
    Compact,
}

/// Which decoys survive the training-set negative cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NegSelect {
    /// A uniform random sample of the fold's decoys. The population the model sees keeps
    /// the shape of the real decoy distribution, only thinner.
    #[default]
    Random,
    /// The highest-scoring decoys under the current model: the part of the decoy
    /// distribution that still competes with accepted targets, and the only part the
    /// decision boundary depends on. Trains on hard negatives only, so the model never
    /// sees the easy bulk it must also keep rejecting.
    Margin,
    /// Half the budget from the margin, half sampled at random from the rest, so the
    /// boundary is informed by the hard cases without losing the shape of the bulk.
    Hybrid,
}
impl Default for RescoreConfig {
    fn default() -> Self {
        Self {
            min_train_decoys: 100,
            shadow_min_shared: 3,
            shadow_ppm: 10.0,
            shadow_rt_s: 3.0,
            shadow_region: 8,
            shadow_im_tolerance: 0.0,
            shadow_q1: ZtSwitch::Auto,
            classifier: t(),
            folds: 3,
            train_fdr: 0.01,
            num_iter: 10,
            max_feature_matrix_gib: MemoryBudget::Auto,
            prefilter_keep_decoys: 0.35, // docs/35_diapasef.md section 16
            prefilter_min_psms: 1_000_000,
            prefilter_features: None,
            python: None,
            entrapment_marker: None,
            entrapment_exclude: None,
            entrapment_contaminant_markers: Vec::new(),
            entrapment_ratio: 1.0,
            strict: true,
            handoff: Handoff::Raw,
            features: None,
            features_file: None,
            // The training recipe of docs/28 section 15, default since 2026-09-05: measured
            // with seeds on four pools against the previous defaults (every decoy, cold
            // refits): HYE A01 +1.0%, HYE B01 +2.2%, AIF -0.1%, entrapment +3.3% with the
            // spike-in FDP unchanged, at 9-19x less training time. `train_neg_ratio = 0`,
            // `train_neg_select = random`, `train_warm_epochs = 0` restore the previous
            // behaviour exactly. The compact feature preset stays opt-in (see its field).
            feature_preset: FeaturePreset::All,
            // 3 -> 2 on 2026-09-16: +0.35% / +0.15% / +0.56% on Astral, HYE B01 and the
            // entrapment pool (FDP 1.025% against 1.044%), -16% wall; see the field.
            train_neg_ratio: 2.0,
            train_neg_select: NegSelect::Hybrid,
            train_subsample: 0.0,
            train_warm_epochs: 5,
            train_margin_frac: 0.5,
            seeds: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level config
// ---------------------------------------------------------------------------

/// How many DeepLC fine-tunes an experiment pays for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RtLibraryScope {
    /// Adapt the library's retention times once, on the FIRST run's confident seeds, and
    /// reuse that library for every run. Each run still fits its OWN retention-time
    /// calibration (LOESS by default) on top of it.
    ///
    /// "Adapt" is whichever of the two mechanisms is active: the DeepLC fine-tune, or
    /// multi-head calibration. They occupy the same slot, cost the same kind of time --
    /// one full re-prediction of the library per run -- and are amortised the same way.
    ///
    /// MEASURED COST (6-run ProteoBench HYE AIF set, 2026-07-28). Reuse is NOT free: the
    /// run that owned the fine-tune reached a median |RT residual| of 15.2 s, while the
    /// five reusing runs reached 20.3, 20.5, 20.9, 24.9 and 25.4 s -- +7.2 s, +47% on
    /// average -- and their calibrated RT windows widened from 145 s to 179-227 s. The
    /// degradation is MONOTONIC in acquisition order, i.e. real chromatographic drift that
    /// a single fine-tune cannot track; per-run LOESS corrects the slope (0.96-0.99) but
    /// not the scatter. Wider windows also cost compute downstream: extract roughly
    /// doubled (126 s -> 203-242 s) and features up to tripled (116 s -> 215-388 s),
    /// which claws back part of the saving.
    ///
    /// It is still the default because the fine-tune dominates a large experiment: one
    /// 36.5 min fine-tune instead of N. On an 80-run batch that is ~48 h saved against
    /// ~6.5 h of extra extract/features. But on a long batch the drift keeps growing, so
    /// prefer `PerRun` when the extra hours are affordable, and treat periodic
    /// re-fine-tuning (not yet implemented) as the better answer for very large batches.
    #[default]
    FirstRunOnly,
    /// Fine-tune separately for every run. Adapts the model weights to each run's own
    /// chromatography instead of only calibrating a shared model, which measurably
    /// tightens retention time: see the numbers on `FirstRunOnly`. Costs one full DeepLC
    /// fine-tune per run (36.5 min on the HYE library: 5.7 min training plus 30.8 min
    /// predicting 4.9M peptidoforms).
    PerRun,
}

/// How the feature matrix crosses the Rust -> Python boundary for a sidecar rescorer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Handoff {
    /// Tab-separated PIN. Percolator's format, and what `mokapot.read_pin` requires, so it
    /// is what a mokapot sidecar receives whatever this is set to.
    Tsv,
    /// Parquet feature table with f32 features: the default from 2026-09-05 until `Raw`
    /// replaced it on 2026-09-28, with identical scores.
    ///
    /// The TSV path makes the worker parse every column into a float64 pandas frame before
    /// it builds its float32 matrix, so the text file, the frame and the matrix are alive
    /// together. Measured on the HYE competed table (2,603,894 PSMs x 387 features, one
    /// self-training iteration, 32 threads), parquet against tsv: rescore peak 29.96 ->
    /// 8.95 GB, wall 8:35 -> 6:33, sidecar file 9.53 -> 3.28 GB, the worker's read and
    /// standardise phase 111.7 -> 16.9 s, and 47,752 against 47,762 peptides at 1% with the
    /// decoy fraction 1.00% either way (docs/28 section 11). An earlier 8,858,206-PSM
    /// experiment-wide rescore went from 671.6 min to 12 min, because there the 30.18 GB
    /// TSV crossed the worker's streaming threshold and every iteration re-read a 12.77 GB
    /// memmap.
    ///
    /// Features are f32 because the TSV was already lossy (`{:.6}`) and the worker casts to
    /// f32 regardless; the two paths therefore feed marginally different values into a
    /// chaotic self-training loop, which is where that 10-peptide difference comes from.
    ///
    /// nn_torch only: `mokapot_worker.py` calls `mokapot.read_pin()` and cannot read
    /// Parquet, so a mokapot run falls back to `Tsv` with a warning instead of failing.
    ///
    /// Choose it over `Raw` where the sidecar directory is short of room: a parquet file
    /// has no size floor, so the space check only warns for it, while a raw matrix is
    /// exactly 4 bytes a value and is refused below that.
    Parquet,
    /// The default since 2026-09-28: the features as one row-major little-endian f32
    /// `.npy` matrix, beside a small parquet of the metadata columns and a
    /// `<name>.raw.json` description (feature names, per-feature min/max, the parquet
    /// handoff's row-group size) that the worker is given.
    ///
    /// The engine streams each decoded batch straight into the file with no transpose and
    /// no parquet encode, and the worker copies the matrix into its own with no decode and
    /// no column-to-row transpose: on the 258.75M-row immunopeptidomics pool the parquet
    /// path spent an estimated 26 min of serial engine CPU encoding and the worker a
    /// strided fill of every column. The file is the raw size, 4 bytes a value, about 11%
    /// more than the snappy parquet there, so it pays where the codec, not the disk, is the
    /// limit (a RAM-backed `MUMDIA_SIDECAR_DIR`, an SSD). Features that compress well make
    /// the file gap much larger, and docs/13 records a small table where the raw write was
    /// the slower one; on the benchmark pools of the 2026-09-27 campaign the two walls were
    /// within a minute of each other, with byte-identical scored tables.
    ///
    /// Scores are byte-identical to `Parquet`: the worker fills the same matrix and sums
    /// the float64 moments over the same partition (the description carries the row-group
    /// size), and drops the same constant columns. Validate a new host by rescoring one
    /// pool with each handoff, same seed and threads, and comparing `psms_scored.parquet`
    /// byte for byte (`tests/python/test_nn_rescore_worker.py` does it on a fixture).
    /// nn_torch only; a mokapot run falls back to `Tsv` with a warning.
    ///
    /// The sidecar space check refuses the run when the work directory cannot hold the
    /// matrix (exactly 4 bytes a value, docs/13); set `Parquet` where the room is short, or
    /// point `MUMDIA_SIDECAR_DIR` elsewhere.
    #[default]
    Raw,
}

/// `extract.apex_count_window = "auto"`, as stored: chosen per run from the instrument.
pub const APEX_COUNT_WINDOW_AUTO: usize = 0;
/// The window `"auto"` chooses on an Orbitrap Astral.
pub const APEX_COUNT_WINDOW_ASTRAL: usize = 1;
/// The window `"auto"` chooses on any other instrument, and when none is recorded.
pub const APEX_COUNT_WINDOW_OTHER: usize = 5;

impl ExtractConfig {
    /// The rolling apex window this run uses: the configured number, or under `"auto"` the
    /// one for its instrument (`astral`: the run was acquired on an Orbitrap Astral).
    pub fn apex_count_window_for(&self, astral: bool) -> usize {
        match self.apex_count_window {
            APEX_COUNT_WINDOW_AUTO if astral => APEX_COUNT_WINDOW_ASTRAL,
            APEX_COUNT_WINDOW_AUTO => APEX_COUNT_WINDOW_OTHER,
            n => n,
        }
    }

    /// The MS1 precursor tolerance (ppm) on this run: the configured one, or unset
    /// [`PREC_TOL_PPM_IM`] on spectra that carry per-peak 1/K0 (`has_im`) and [`PREC_TOL_PPM`]
    /// otherwise.
    pub fn prec_tol_ppm_for(&self, has_im: bool) -> f64 {
        self.prec_tol_ppm.unwrap_or(if has_im {
            PREC_TOL_PPM_IM
        } else {
            PREC_TOL_PPM
        })
    }
}

/// Least `extract.frag_tol_ppm` and `search_seed.fragment_tol_ppm`. The fragment index has
/// one bin per tolerance width (`matchers::binning`), so its size grows as the reciprocal.
pub const MIN_FRAG_TOL_PPM: f64 = 0.01;
/// Most `extract.apex_gaussian_sigma_scans`, a smoothing width in scans.
pub const MAX_APEX_GAUSSIAN_SIGMA_SCANS: f64 = 1000.0;
/// Most `extract.retain_top_peaks`: the peak rank is a `u8` column.
pub const MAX_RETAIN_TOP_PEAKS: usize = 255;

/// `extract.prec_tol_ppm` unset, on spectra without 1/K0, and as the canonical configuration
/// writes it unset.
pub const PREC_TOL_PPM: f64 = 3.0;
/// `extract.prec_tol_ppm` unset, on spectra that carry per-peak 1/K0 (the diaPASEF default).
pub const PREC_TOL_PPM_IM: f64 = 10.0;

/// `extract.prec_tol_ppm`: a tolerance in ppm, or `"auto"` or `null`, both stored as `None`.
fn de_prec_tol_ppm<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Tol {
        Ppm(f64),
        Word(String),
    }
    match Option::<Tol>::deserialize(d)? {
        None => Ok(None),
        Some(Tol::Ppm(v)) => Ok(Some(v)),
        Some(Tol::Word(w)) if w.trim().eq_ignore_ascii_case("auto") => Ok(None),
        Some(Tol::Word(w)) => Err(serde::de::Error::custom(format!(
            "extract.prec_tol_ppm must be a tolerance in ppm or \"auto\" (got \"{w}\")"
        ))),
    }
}

/// `extract.prec_tol_ppm` unset is written as [`PREC_TOL_PPM`], the value it has without
/// 1/K0, so the canonical configuration (and the config hash) of a 3D search is unchanged.
/// shortcut: a standalone stage on 1/K0 spectra with the key unset hashes as an explicit 3
/// would; the extract report records the 10 it used. `run` and `run-experiment` resolve it
/// before hashing ([`Config::resolve_prec_tol_ppm`]), which is the case that matters.
fn ser_prec_tol_ppm<S: serde::Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_f64(v.unwrap_or(PREC_TOL_PPM))
}

/// `extract.apex_count_window`: a window in scans, or `"auto"`, which is stored as `0`
/// (as `experiment.parallel_runs` is, so the canonical configuration stays numeric).
fn de_apex_count_window<'de, D>(d: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Window {
        Scans(usize),
        Word(String),
    }
    match Window::deserialize(d)? {
        Window::Scans(n) => Ok(n),
        Window::Word(w) if w.trim().eq_ignore_ascii_case("auto") => Ok(APEX_COUNT_WINDOW_AUTO),
        Window::Word(w) => Err(serde::de::Error::custom(format!(
            "extract.apex_count_window must be a number of scans or \"auto\" (got \"{w}\")"
        ))),
    }
}

/// `experiment.parallel_runs`: a count, or `"auto"`, which is stored as `0`.
///
/// Stored as a plain `usize` so the canonical configuration (and with it the config hash)
/// of every existing setting is unchanged, and so the settings form keeps it a number.
fn de_parallel_runs<'de, D>(d: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Runs {
        Count(usize),
        Word(String),
    }
    match Runs::deserialize(d)? {
        Runs::Count(n) => Ok(n),
        Runs::Word(w) if w.trim().eq_ignore_ascii_case("auto") => Ok(0),
        Runs::Word(w) => Err(serde::de::Error::custom(format!(
            "experiment.parallel_runs must be a number of runs or \"auto\" (got \"{w}\")"
        ))),
    }
}

/// Options for the experiment-wide orchestrator (`mumdia run-experiment`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExperimentConfig {
    /// How many per-run search chains to execute concurrently, or `"auto"`.
    ///
    /// `"auto"` (also written `0`) is the default since 2026-09-27; `1`, the previous
    /// default, is strictly sequential. Runs are independent, so concurrency scales nearly
    /// linearly in wall time, but EACH concurrent run holds its own extraction working set
    /// (tens of GB on a large library), so the practical ceiling is memory, not cores, and
    /// `"auto"` measures it. Results are unaffected: chunks are processed in index order and
    /// completion order never reaches the output. An explicit number runs the chains in
    /// chunks of that size on the engine's one thread pool, as it always has.
    ///
    /// `"auto"` sizes the concurrency from the thread budget: at most
    /// one run per 16 threads of `--threads`, and never more than the runs left. Each
    /// concurrent chain then runs in a thread pool of its own, `threads / runs` wide, so
    /// extract's fan-out and the feature loaders are sized to that run's share instead of
    /// each to the whole pool, and a run starts as soon as a slot is free rather than at a
    /// chunk boundary. On Linux the conversions, the seeds and the chains are each bounded
    /// by memory: the first of them runs alone, from a reset high-water mark
    /// (`/proc/self/clear_refs`), and the rest run at most
    /// `0.7 x (available + resident) / peak` at once, where the peak is the process's
    /// `VmHWM` after that step and `available` is `MemAvailable`, lowered to the headroom
    /// of the process's memory cgroup (a container's or a batch job's limit) when that is
    /// smaller. When the first run adapts the library with a search of itself
    /// (`rt_im_train.multihead_anchors`, the bootstrap pass), only that adaptation runs
    /// alone: its peak sizes the chains, and the first run's own chain then runs among
    /// them. That search does not retrace, so under `retrace.enabled`, when the plan
    /// sized on it would not fit chains of twice its peak, one whole chain also runs alone
    /// and the smaller of the two plans is kept. The peak counts this process only, not its child processes, so chains that
    /// each run their own DeepLC adaptation (`rt_library_scope = per_run`) run one at a
    /// time under `"auto"`; give a number to run such chains concurrently. Windows has a
    /// memory reading too (since 0.16.0; its peak cannot be reset, so the plan errs towards
    /// fewer chains). Elsewhere (macOS) there is none, so `"auto"` runs the chains one at a
    /// time and the log says why; give a number to run them concurrently there. Because of
    /// the reset, a lifetime peak read from the process's resource usage (`/usr/bin/time
    /// -v`) covers only the time since the last measured step; measure an `"auto"`
    /// experiment's memory with a sampling profiler (`bench/mem_profile.py`). The rows are
    /// the same as at `1`; a stage inside a narrower pool can lay out its intermediate files
    /// differently, as a different `--threads` does.
    ///
    /// Measured before the default changed, together with `extract.chromatogram_schema = 2`
    /// and `overlap_front_threads = "auto"`: on a six-run Astral experiment and a five-run
    /// Orbitrap AIF experiment (EPYC 9354, 128 threads) every final output was
    /// byte-identical to the sequential run's (24 and 21 tables), and the experiments went
    /// from 32:49 to 26:00 and from 44:37 to 29:47.
    #[serde(deserialize_with = "de_parallel_runs")]
    pub parallel_runs: usize,
    /// How often the library's retention times are adapted to a run: once on the first
    /// run and reused (`first_run_only`, the default) or separately for every run
    /// (`per_run`).
    ///
    /// Governs whichever adaptation is active -- `rt_im_train.finetune_deeplc` or
    /// `rt_im_train.multihead_calibration` -- because they are the same shape of work:
    /// one full re-prediction of the library against that run's confident seed PSMs,
    /// which on a 9.4M-row library is the most expensive step in the experiment. Each
    /// run then fits its own LOESS on top of whichever library it was given, and that
    /// per-run fit is what absorbs chromatographic drift.
    ///
    /// Accepts the old name `finetune_scope`, which is what it was called when only the
    /// fine-tune could be shared.
    ///
    /// `first_run_only` assumes the runs share an elution ORDER, which replicate
    /// injections on one LC method do. A per-run LOESS can stretch and bend the axis but
    /// cannot reorder two peptides, so a batch that genuinely reorders -- different
    /// gradients, different columns, a method change part-way -- wants `per_run`, and so
    /// does a long batch where drift accumulates (see the measured cost above).
    #[serde(alias = "finetune_scope")]
    pub rt_library_scope: RtLibraryScope,
    /// Threads given to converting and seeding runs 2..N while run 1 adapts the library's
    /// retention times, under `rt_library_scope = first_run_only`, or `"auto"` (also
    /// written `null`), the default since 2026-09-27. `0`, the previous default, runs them
    /// after run 1.
    ///
    /// `"auto"` gives the fronts the threads of the budget beyond the physical cores the
    /// process may run on, which is what the DeepLC thread cap leaves idle: run 1's DeepLC
    /// then gets exactly the physical cores, the thread count it would have had without the
    /// overlap, so the adapted library is bit-identical. Where the physical cores cannot be
    /// read (any platform but Linux), where the budget does not exceed them, or where
    /// `MUMDIA_DEEPLC_THREAD_CAP` sets the cap by hand, `"auto"` is `0`.
    ///
    /// Runs 2..N convert their spectra and seed on the base library (the seed is
    /// iRT-independent), so nothing of theirs waits for run 1's adapted library until
    /// rt-im-train. Set to `N`, those fronts run on a pool of `N` threads while run 1's
    /// DeepLC sidecar gets the remaining `threads - N` (disjoint budgets), and every run's
    /// rest follows once run 1 has finished. On the six-file HYE Astral experiment a
    /// front is convert 1.9-2.5 min plus seed 0.4 min per file, against a first-run
    /// multi-head step of 11.7 min, so up to about 12 minutes of fronts fit behind it.
    ///
    /// Ungrouped runs only: a grouped run seeds per band inside its band loop, and its
    /// adaptation sits between those band seeds and its extract. The fronts' outputs are
    /// byte-identical; run 1's DeepLC predicts on `threads - N` torch threads instead of
    /// `threads`, which moves the adapted library in the last bits unless the DeepLC thread
    /// cap binds both counts to the same number (on an SMT host with `N` below the
    /// logical-minus-physical core count it does, and `"auto"` chooses exactly that). An
    /// explicit count beyond it is float-equivalent, not bit-identical. The fronts keep the
    /// ungrouped experiment's phase order: every conversion first, then one seed library and
    /// fragment index for all of their seeds (run 1 seeds on its own load before the overlap
    /// starts). That library is held beside the DeepLC worker while the fronts seed, which is
    /// where the experiment's peak can sit. Measured with `parallel_runs`: see there.
    #[serde(deserialize_with = "de_overlap_front_threads")]
    pub overlap_front_threads: Option<usize>,
    /// What each run's output subdirectory and report columns are called when
    /// `--run-names` is not given: `"input"` (default since 0.10) names them after the
    /// input file, `"index"` restores `r0`, `r1`, ... in input order.
    ///
    /// `"input"` takes the ORIGINAL input (the vendor file, not the mzML converted from
    /// it), strips up to three known extensions (`.mzML.gz`, `.d`, `.raw`, `.wiff`, ...),
    /// keeps ASCII letters, digits, `-`, `_` and `.` and replaces every other run of
    /// characters (whitespace, brackets and non-ASCII letters such as `é` or `µ` included)
    /// with one `_`. A name longer than 64 characters
    /// is cut to 55 and given `_` and its 32-bit FNV-1a hash in 8 hex characters; a name
    /// the experiment root uses itself (`first_pass`, `second_pass`, `sidecar_work`, `library`,
    /// `rt_bootstrap`, `g<N>`) gets a `_run` suffix; a Windows device name a `_`; and two
    /// inputs that give the same name (compared without regard to case) are told apart by
    /// `_2`, `_3`, ... in input order. The manifest records each derived name with its
    /// input under `experiment.run_inputs`. Explicit `--run-names` always win.
    ///
    /// Not part of the canonical configuration: it decides paths and column labels, never
    /// a value, and the manifest records the names that were used.
    #[serde(skip_serializing)]
    pub run_naming: RunNaming,
    /// The condition of each run, by run name: `{"A01": "A", "B01": "B"}`. Read by
    /// `run-experiment` for `quant.normalisation_scope = condition`; a run's condition from
    /// `--condition` or from `--sample-sheet` takes precedence over this map. Recorded in the
    /// manifest as `experiment.conditions`. Part of the canonical configuration only under
    /// `quant.normalisation_scope = condition`, where `run-experiment` writes every run's
    /// resolved condition into it before hashing, so the hash of every other configuration
    /// does not depend on it.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub conditions: BTreeMap<String, String>,
}

/// How `run-experiment` names its runs when `--run-names` is absent
/// (`experiment.run_naming`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunNaming {
    /// After the input file's name, sanitised to a portable directory name.
    #[default]
    Input,
    /// `r0`, `r1`, ... in input order, the layout before 0.10.
    Index,
}

/// `experiment.overlap_front_threads`: a thread count, or `"auto"` / `null`, which is
/// stored as `None`.
fn de_overlap_front_threads<'de, D>(d: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Fronts {
        Count(usize),
        Word(String),
    }
    match Option::<Fronts>::deserialize(d)? {
        None => Ok(None),
        Some(Fronts::Count(n)) => Ok(Some(n)),
        Some(Fronts::Word(w)) if w.trim().eq_ignore_ascii_case("auto") => Ok(None),
        Some(Fronts::Word(w)) => Err(serde::de::Error::custom(format!(
            "experiment.overlap_front_threads must be a number of threads or \"auto\" \
             (got \"{w}\")"
        ))),
    }
}

impl Default for ExperimentConfig {
    fn default() -> Self {
        Self {
            parallel_runs: 0,
            rt_library_scope: RtLibraryScope::FirstRunOnly,
            overlap_front_threads: None,
            run_naming: RunNaming::Input,
            conditions: BTreeMap::new(),
        }
    }
}

/// Which anchors the retention-time calibration of a window group is fitted on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GroupCalibration {
    /// The confident seed PSMs of every group, pooled (q re-estimated on the union), so
    /// each group's LOESS and multi-head fit see the whole run's anchors. The default: a
    /// group holds a fraction of the anchors, and the fit quality is what sets the RT
    /// window that the extract of every group then pays for.
    /// The only value since 0.15.0, which removed `per_group` (each group on its own seeds).
    #[default]
    Global,
}

/// What a grouped run's band plan balances.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GroupBalance {
    /// The estimated library precursors each band selects. The behaviour before this setting
    /// existed.
    #[default]
    Precursors,
    /// The estimated search cost: per window, the precursors it selects times the MS2 peaks
    /// its scans carry.
    Cost,
}

/// How often a grouped run adapts the library's retention times (the multi-head calibration
/// or the base-model re-prediction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GroupRtAdaptation {
    /// One sidecar per run over the union of the bands: the calibration is fitted once, each
    /// unique sequence is predicted once, and every band's table is written under the name
    /// a per-band run gives it. A library the caller already re-predicted with the base
    /// model (`run-experiment` with the multi-head calibration off) is not re-predicted per
    /// band again. The default since 2026-09-27, and the only value since 0.15.0, which
    /// removed `per_band` (one sidecar per band).
    #[default]
    OncePerRun,
}

/// Searching a run one isolation-window group at a time.
///
/// A group of isolation windows can only select precursors whose m/z lies in the group's
/// band, so its seed, calibration, extract, features and compete need only that band of the
/// library (`Library::load_for_stage`): the library, the hit accumulator and the
/// accepted rows are all one band's worth instead of the whole run's, which is what bounds
/// the memory of a search against a library of 10^8 precursors. Only rescore, quant and
/// report see everything, after the group artifacts are pooled with library-wide ids. The
/// groups run one after another in this process; `docs/33_window_groups.md` has the layout
/// and the measurements.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroupsConfig {
    /// Number of window groups. `1` (the default) is the ordinary single-library search.
    /// Groups are contiguous bands of isolation windows balanced by the number of library
    /// precursors they select, read from the precursor table's row-group statistics.
    pub window_groups: usize,
    /// Anchors for the RT calibration of each group; see [`GroupCalibration`].
    pub calibration: GroupCalibration,
    /// Bands searched at the same time inside one run. `1` (the default) is one band at a
    /// time, which is what bounds the memory: each band in flight holds its own extraction
    /// working set, so the peak is this many bands' worth. Raise it to fill a large
    /// machine, after checking one band's peak RSS: on a 203M-precursor library at 63
    /// bands the largest band took 39 GB and the median far less. Results do not depend on
    /// it; bands are independent and their artifacts are pooled in band order either way.
    ///
    /// The bands go through a bounded queue: this many workers each take the next band as
    /// soon as their current one is done, most expensive first (estimated precursors times
    /// MS2 peaks of the band's windows for the seed and extract, accepted rows for features
    /// and compete), rather than in fixed chunks that waited for their slowest band.
    ///
    /// It must stay below the thread count: a band in flight parks one worker on its
    /// accumulation channel, so as many bands as there are threads leaves nothing to do the
    /// probing and the run deadlocks. A larger value is clamped to `threads - 1` with a
    /// warning rather than hanging.
    pub parallel: usize,
    /// How often the library's retention times are adapted: `once_per_run` (the default
    /// since 2026-09-27, and since 0.15.0 the only value) runs one DeepLC sidecar per run
    /// over the union of the bands. `per_band`, one sidecar per band, was removed in 0.15.0.
    ///
    /// Each per-band sidecar started an interpreter, imported torch and DeepLC, read the
    /// pooled seed, refitted the same heads on the same anchors (head 2503 in every band of
    /// the HYE sweep) and predicted every sequence of its band, so a sequence whose charge
    /// states fell in two bands was predicted twice (10.9M HYE rows are 4.91M unique
    /// sequences). On HYE Astral the multi-head step took about 13 min unbanded and 19-24
    /// min at 2-16 bands. `once_per_run` fits once, predicts the union once and writes each
    /// band's table under the name a per-band run gives it
    /// (`groups/gNN/lib_precursors_multihead.parquet` or `lib_precursors_deeplc.parquet`),
    /// so the shared-band reuse of later runs and the seed refresh are unchanged. Under
    /// `run-experiment` with the multi-head calibration off, the library is re-predicted
    /// once for the experiment, and the bands then keep those values instead of each band
    /// of each run re-predicting them.
    ///
    /// Float-equivalent, not bit-identical: a sequence is predicted in different company,
    /// and torch's CPU kernels round by batch. On a synthetic library, one call over
    /// contiguous bands writes exactly the whole-library column band by band
    /// (`tests/python/test_deeplc_predict.py`). Measured before the default changed (EPYC
    /// 9354, 128 threads): a six-run Astral experiment at 16 bands 36:06 -> 25:39 and an
    /// eight-band entrapment run 5:44 -> 3:45; 0.8% of the band rows moved, by at most 0.07
    /// s (0.6%, at most 2.9 s, on the entrapment library), with the same heads; and the
    /// peptides at 1% +0.35% (3 seeds) and +0.24% (10 seeds, the entrapment FDP +0.022 pp
    /// against two standard errors of 0.027).
    pub rt_adaptation: GroupRtAdaptation,
    /// What the band plan balances: `precursors` (the default), the estimated library
    /// precursors per band, or `cost`, per window the precursors it selects times the MS2
    /// peaks of its scans.
    ///
    /// Band cost follows spectral density more than precursor count: on the
    /// immunopeptidomics search two bands of 2.98M and 3.03M precursors took 42 s and 460 s,
    /// and at 81-94 bands the slowest windows (418-460 s) set the floor of the run. The
    /// queue already starts the most expensive bands first whatever this says; `cost` also
    /// moves the cuts, so that no band is several times the work of the others.
    ///
    /// Output-changing, hence opt-in: the cuts decide which candidates sit at a band edge,
    /// which the overlap deduplication and the edge candidates' neighbours depend on, and the
    /// pooled row order the classifier sees. Validate like a band-count change (docs/33
    /// section 8): peptides at 1% inside the seed spread against `precursors`, and the per-band
    /// wall times, on two acquisitions. Note that the MS2 is decoded before the plan under
    /// either setting.
    pub balance: GroupBalance,
    /// Delete each band's `psms_extracted.parquet` and `features.parquet` (with their
    /// reports and schema companions, and `run.pin` where one was written) once the pool is
    /// written. Default `true` since 2026-09-27 (previously `false`). Disk only: no stage
    /// reads them after pooling. The features are carried by the competed table and the
    /// extracted table's one reader, the candidate audit, reads the pooled copy. On the
    /// immunopeptidomics runs the band features alone were 55 GB per run, in an experiment
    /// that wrote about 2.7 TB of artifacts. The manifest keeps their records, and the band
    /// directories can no longer be re-featured (set `false` to keep them for that); the
    /// chromatograms and competed tables that quant, rescore and `mumdia pool --groups-dir`
    /// read are kept. Measured before the default changed, on an eight-band entrapment run:
    /// `psms_scored.parquet`, the three quant tables and both TSVs byte-identical.
    pub delete_band_intermediates: bool,
    /// Write the run's pooled `psms_competed.parquet`. Default `false` since 2026-09-26
    /// (previously `true`). With `false`, rescore reads the bands' own competed tables in
    /// band order, each with the run's `source`, and the pooled copy is not written: one
    /// full write and read of the run's widest artifact less (17.5 GB on one
    /// immunopeptidomics run of 63 bands, about 83 GB per run before the feature columns
    /// were narrowed to f32). This happens only where it cannot change a result: the bands'
    /// library row spans must be disjoint, so no candidate was searched in two bands and
    /// there is no overlap duplicate to drop, and neither the candidate audit
    /// (`extract.emit_candidate_audit`) nor match-between-runs (`mbr.strategy`), which read
    /// the pooled table, may be on. Otherwise the table is pooled as with `true`, and the
    /// log says why.
    ///
    /// `psms_scored.parquet` is byte-identical either way; what changes is the artifact
    /// set. The run's manifest then has no pooled `psms_competed` record, the scored
    /// table's report lists the band tables under `competed_inputs` with their
    /// `competed_sources`, and a later standalone `mumdia rescore` or audit needs the table
    /// rebuilt first with `mumdia pool --groups-dir`, which the band tables allow. `true`
    /// writes the pooled table as before.
    ///
    /// The default changed on the byte-identity, measured with `pool_chromatograms` off
    /// alongside (`docs/33_window_groups.md` section 5): on one immunopeptidomics run of 63
    /// bands, `psms_scored.parquet`, the three quant tables and both TSVs were identical to
    /// the pooled run's, the run directory went from 152 to 80 GB, and the pool stage from
    /// 66 s (30 min on a disk that sustained 22 MB/s) to nothing; on a six-run HYE
    /// experiment of 16 bands a run, all 36 outputs the two arms share were identical.
    pub pool_competed: bool,
    /// Write the run's pooled `chromatograms.parquet`. Default `false` since 2026-09-26
    /// (previously `true`; see `pool_competed` for the measurement). With `false`, quant
    /// reads the bands' own chromatogram tables in band order, dropping from each the
    /// candidates the pool's overlap dedup gave to another band, and the pooled copy is not
    /// written: one full splice write, hash and read of the run's largest artifact less
    /// (59.5 GB on the immunopeptidomics run above). The pool writes those
    /// loser sets to `groups/overlap_losers.parquet` (`band`, `candidate_id`, with the band
    /// tables it belongs to named in its footer), so a later `mumdia quant --chromatograms
    /// <band tables> --overlap-losers <that file>` reads the same rows, and refuses band
    /// tables that are not the named ones in their order. Unlike `pool_competed` this holds
    /// for overlapping bands as well, including an overlap candidate compete deleted in one
    /// band (the losers are found in the chromatogram tables themselves), and nothing but
    /// quant reads the pooled table (the candidate audit and match-between-runs do not).
    ///
    /// The quant tables are byte-identical either way; what changes is the artifact set.
    /// There is no pooled `chromatograms.parquet` (one an earlier run left in the
    /// directory is removed) and no manifest record for it, `overlap_losers.parquet` is
    /// written and recorded instead, and the quant report's `chromatograms` lists the band
    /// tables with `chromatogram_dropped_candidates`. The band chromatogram tables are then
    /// the run's only chromatograms, so the band directories are no longer disposable once
    /// the run is accepted: deleting them loses re-quantification. `mumdia pool
    /// --groups-dir` rebuilds the pooled table from them. `true` writes the pooled table as
    /// before.
    pub pool_chromatograms: bool,
    /// Let the bands extract with unbounded retention-time windows. Default `false`: when the
    /// fit the bands extract with has fewer than two target anchors (on the pooled seed),
    /// the run stops with an
    /// error before a band extracts with it. The seeds are counted right after `seed-pool`,
    /// before any DeepLC sidecar or extraction, and the fit itself is checked again before
    /// its windows are written. `true` keeps the previous behaviour and logs a warning that
    /// names this key.
    ///
    /// The default refuses because the memory of such a run has no bound. With fewer than two
    /// anchors `rt-im-train` falls back to unbounded windows, and a seed without anchors
    /// usually has no fragment calibrants either, so extract also searches at the configured
    /// `search_seed.fragment_tol_ppm` instead of a learned tolerance. Every band then
    /// extracts every candidate over the whole gradient. Measured 2026-10-23 on one Astral
    /// immunopeptidomics run (63 bands, `parallel` 8, a 203M-precursor 8-12-mer library) whose
    /// seed gave no anchors: a 150 GB watchdog stopped the extraction at 153 GB on v0.8.0 and
    /// at 156 GB on the earlier engine 6333855, and a sweep job reached 507.6 GB before the
    /// host's out-of-memory guard stopped it. On a file whose seed gave anchors the same
    /// configuration peaked at 34-35 GB on v0.8.0 and 49 GB on 6333855. Single unbounded bands
    /// had already reached 560 GB, and 664 GB when one aborted at the host's commit limit
    /// (`docs/33_window_groups.md` section 8).
    ///
    /// Check the seed first: the library and its decoys, the seed's fragment tolerance and
    /// the input file. A run without a confident seed can be searched ungrouped
    /// (`window_groups = 1`), which keeps the unbounded fallback: on an ordinary library it
    /// fits in memory, and single-cell blank wells are searched that way. Omitted
    /// from the canonical configuration at its default, so the config hash of every
    /// configuration that does not set it is unchanged (`docs/33_window_groups.md` section
    /// 4c).
    #[serde(skip_serializing_if = "is_false")]
    pub allow_unbounded_rt: bool,
}
impl Default for GroupsConfig {
    fn default() -> Self {
        Self {
            window_groups: 1,
            calibration: GroupCalibration::Global,
            parallel: 1,
            rt_adaptation: GroupRtAdaptation::OncePerRun,
            balance: GroupBalance::Precursors,
            delete_band_intermediates: true,
            pool_competed: false,
            pool_chromatograms: false,
            allow_unbounded_rt: false,
        }
    }
}

/// Chromatogram traces rebuilt from the raw timsTOF events (the `retrace` stage, between
/// extract and features; docs/35_diapasef.md section 6, docs/09 section 9). Each fragment
/// trace point becomes the sum of every raw event in the grid point's frame and in the quad
/// slots whose isolation window holds the precursor, within the learned fragment tolerance
/// and inside `apex_im +/- im_half_width`, instead of the intensity of one centroid. The MS1
/// isotope traces are rebuilt the same way from the MS1 frames extract samples. diaPASEF
/// only: a run whose spectra were not read natively from a `.d` is refused. Every key is
/// omitted from the canonical configuration at its default, and the whole section with
/// them, so a configuration that does not set it keeps its config hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetraceConfig {
    /// Run the stage inside `run` and `run-experiment` (and the second pass), after extract.
    /// Extract then writes its centroid traces to `chromatograms.centroid.parquet`, which is
    /// deleted once retrace has written `chromatograms.parquet`. Not in the RT bootstrap
    /// pass, which only collects anchors. Default false. Benchmark-gated
    /// (docs/35_diapasef.md).
    #[serde(skip_serializing_if = "is_false")]
    pub enabled: bool,
    /// Re-choose each candidate's apex retention time and 1/K0 centre on the raw events
    /// before the traces are rebuilt, among extract's apex and the peaks of the
    /// `extract.retain_top_peaks` sidecar. Needs `retain_top_peaks >= 2` and
    /// `promote_top_peaks = 1`, and is refused with `extract.apex_refine_intensity`. It
    /// overrides the apex that `apex_evidence_rank` chose, by design. Default false.
    /// Benchmark-gated.
    #[serde(skip_serializing_if = "is_false")]
    pub repick: bool,
    /// Half-width in 1/K0 of the band around the candidate's `apex_im` (`im_pred_cal` when
    /// that is null) inside which raw events are summed, for the fragment and the MS1
    /// traces alike. Measured flat from 0.012 to 0.020 on one diaPASEF run. Default 0.015.
    #[serde(skip_serializing_if = "is_default_retrace_im_half_width")]
    pub im_half_width: f64,
    /// Also rebuild the MS1 isotope traces (`ms1_mono`, `ms1_iso1`, `ms1_iso2`) and their
    /// apex scalars. False copies the centroid MS1 rows and keeps extract's MS1 scalars.
    /// Default true; kept as a switch until an engine ablation of the raw MS1 band confirms
    /// the prototype's +1.6%.
    #[serde(skip_serializing_if = "is_true")]
    pub ms1: bool,
    /// The scanning-quadrupole analogue of `repick` (ZT Scan has no raw events beyond its
    /// centroids, so it needs neither `enabled` nor a `.d`): extract re-chooses each
    /// candidate's apex in RT x Q1 among its own apex and the next peaks of its count
    /// profile, by the agreement of the fragments that belong (`extract.q1_fragments`, which
    /// it needs) with the library, and moves it to that peak's 2D apex: the cycle where the
    /// fragments that belong peak, at the step nearest their fitted Q1 centre. The apex
    /// scalars are read again there. Refused with `extract.promote_top_peaks > 1`,
    /// `extract.apex_refine_intensity` and `repick` (docs/09_extract.md, "Per-fragment Q1
    /// decisions"). `"auto"` (the default since 0.12.0): on for a ZT Scan search with
    /// `extract.q1_fragments` on and none of those three, off for every other search
    /// ([`ZtSwitch`], docs/37_ztscan.md). Omitted from the canonical configuration unless
    /// on.
    #[serde(skip_serializing_if = "ZtSwitch::omitted")]
    pub q1_repick: ZtSwitch,
    /// `q1_repick`: how many peaks of the candidate's count profile it enumerates to compare
    /// with the apex, strongest first by area (the apex's own peak among them is skipped).
    /// Each alternative costs a full per-fragment decision, which is what makes the re-pick
    /// expensive. 0 compares none: the apex then only moves to its own peak's 2D apex, the
    /// cycle where its fragments that belong peak. Default 5 ([`Q1_REPICK_PEAKS`], the setting
    /// `repick` was measured with). Needs `q1_repick`. Omitted from the canonical configuration
    /// at its default (docs/37_ztscan.md, section 8).
    #[serde(skip_serializing_if = "is_default_q1_repick_peaks")]
    pub q1_repick_peaks: usize,
}
impl Default for RetraceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            repick: false,
            q1_repick: ZtSwitch::Auto,
            q1_repick_peaks: 5, // Q1_REPICK_PEAKS
            im_half_width: 0.015,
            ms1: true,
        }
    }
}

fn is_default_retrace_im_half_width(v: &f64) -> bool {
    *v == RetraceConfig::default().im_half_width
}

/// The count-profile peaks `retrace.q1_repick` enumerates by default
/// ([`RetraceConfig::q1_repick_peaks`]).
pub const Q1_REPICK_PEAKS: usize = 5;

fn is_default_q1_repick_peaks(v: &usize) -> bool {
    *v == Q1_REPICK_PEAKS
}

impl RetraceConfig {
    /// Whether every key is at its default, so the canonical configuration omits the
    /// section.
    pub fn is_default(&self) -> bool {
        // `q1_repick` off, resolved or not, is the default as the canonical configuration
        // sees it, so a search that resolved it off keeps the hash it had before the key
        // was automatic.
        let mut s = self.clone();
        if !s.q1_repick.on() {
            s.q1_repick = ZtSwitch::Auto;
        }
        s == RetraceConfig::default()
    }
}

/// Site localisation of modifications on the identified peptidoforms (the `localise` stage,
/// docs/36_ptm_localisation.md). Positional isomers (the same residues, charge and
/// modification composition, differing only in where a modification sits) are separate
/// candidates in the search and can all be accepted on one chromatographic peak. The stage
/// groups them, enumerates every placement of each localised modification on its candidate
/// residues, reads the site-determining fragment ions back from the MS2 spectra at the
/// identification apex, and turns their presence into a posterior over the placements and a
/// probability per site. It is reporting only: identifications, q-values and every other
/// artifact are unchanged, and it adds `localisation.parquet` (per run),
/// `localisation_experiment.parquet` (the runs of an experiment combined), columns of
/// `peptides.tsv` and `sites.tsv`. Experimental and opt-in; every key is omitted from the
/// canonical configuration at its default, and the whole section with them, so a
/// configuration that does not set it keeps its config hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LocaliseConfig {
    /// Run the stage inside `run` and `run-experiment` (per run, after the final rescore).
    /// Default false. `mumdia localise` runs it on its own whatever this says.
    #[serde(skip_serializing_if = "is_false")]
    pub enabled: bool,
    /// The modifications to localise, by catalogue name. A peptidoform carrying none of them
    /// is not in the table; one carrying several is localised for the first of this list it
    /// carries, the others held where the identification put them. The candidate residues
    /// of a modification are those of its residue rules in `peptidoforms.variable_mods`, and
    /// a terminal rule (residue `*`) makes the N-terminus a placement of its own (for
    /// `protein_n_term`, on the peptides that start a protein); when the configuration has no
    /// rule for it (an imported library), the residues and the N-terminus it is found on in
    /// the scored table. Default `["Phospho"]`.
    #[serde(skip_serializing_if = "is_default_localise_mods")]
    pub mods: Vec<String>,
    /// Site probability at or above which a site counts as localised: every site of the best
    /// placement must reach it. Default 0.9: with the fitted temperature and elution-bounds
    /// peaks, 0.75 left 7.2% to 11.6% of the calls on the synthetic phosphopeptides wrong and a
    /// decoy-residue rate of 9.8% on the Arabidopsis experiment, 0.9 3.6% to 7.4% and 3.3%
    /// (docs/36_ptm_localisation.md section 7).
    #[serde(skip_serializing_if = "is_default_localise_threshold")]
    pub threshold: f64,
    /// The decoy residue: placements on it are scored alongside the real ones but never
    /// searched, and how often it wins estimates the false localisation rate empirically.
    /// One residue letter that is not a candidate residue of a localised modification, or
    /// `""` to score no decoy placements. Default `"A"`.
    #[serde(skip_serializing_if = "is_default_localise_decoy_residue")]
    pub decoy_residue: String,
    /// Rows are localised when their `run_psm_q` is at or below this. The others are in the
    /// table, for the isomer-group q, with status `not_attempted_q`. Default 0.01.
    #[serde(skip_serializing_if = "is_default_localise_q_max")]
    pub q_max: f64,
    /// Peptides with more placements than this on their candidate residues and N-terminus
    /// are not localised (status `too_many_hypotheses`). Placements on the decoy residue are
    /// not counted; they are scored with the others while the total stays within four times
    /// this, and left out of a peptide beyond that. Default 200.
    #[serde(skip_serializing_if = "is_default_localise_max_hypotheses")]
    pub max_hypotheses: usize,
    /// How the accepted isomers of an isomer group and charge are cut into chromatographic
    /// peaks, the isomers of one peak sharing one localisation. `elution_bounds`: two isomers
    /// next to each other in apex order are on one peak when the apex of either lies inside
    /// the other's elution bounds (`elution_lo` to `elution_hi` of the scored row) and the
    /// summed profile of the fragments the two placements share has no valley between the two
    /// apexes deeper than `peak_valley_ratio` of the lower apex. `apex_tolerance`: an isomer
    /// joins a peak when its apex lies within `peak_rt_tol_s` of the peak's first apex (the
    /// rule of the first version). A scored table without elution bounds is cut by
    /// `apex_tolerance`. Default `elution_bounds`: on the synthetic phosphopeptides it cut 63%
    /// fewer single-isomer sequences into two peaks than the 5 s rule while keeping 84 of its 86
    /// pairs of peaks localised to different sites (docs/36_ptm_localisation.md section 7).
    #[serde(skip_serializing_if = "is_default_localise_peak_rule")]
    pub peak_rule: LocalisePeakRule,
    /// `peak_rule = "apex_tolerance"`: isomers whose apexes lie within this many seconds of a
    /// peak's first apex share that peak. Default 5.0.
    #[serde(skip_serializing_if = "is_default_localise_peak_rt_tol")]
    pub peak_rt_tol_s: f64,
    /// `peak_rule = "elution_bounds"`: two isomers whose bounds overlap are separate peaks
    /// when their shared-fragment profile falls between the two apexes below this fraction of
    /// the lower apex (smoothed over three scans). 0 ignores the profile and cuts on the
    /// bounds alone. Default 0.5.
    #[serde(skip_serializing_if = "is_default_localise_peak_valley_ratio")]
    pub peak_valley_ratio: f64,
    /// MS2 scans either side of the apex scan the fragment evidence is read from. Default 2.
    #[serde(skip_serializing_if = "is_default_localise_apex_scans")]
    pub apex_scans: usize,
    /// Half-width in 1/K0 of the band around the apex 1/K0 a fragment peak must fall in, on
    /// spectra that carry ion mobility. Ignored on 3D spectra. Default 0.05.
    #[serde(skip_serializing_if = "is_default_localise_im_half_width")]
    pub im_half_width: f64,
    /// Pseudo-count weight of the run-wide detection and false-presence rates against a
    /// peak's own. Default 64: against 8 it localised more peaks at a lower false localisation rate on
    /// both validation sets (docs/36_ptm_localisation.md section 7).
    #[serde(skip_serializing_if = "is_default_localise_prior_strength")]
    pub prior_strength: f64,
    /// Divisor of the log-likelihoods before the softmax: a number, or `"auto"` (also written
    /// `0`), which fits it to the data. 1 is the likelihood as fitted; above 1 flattens the
    /// posterior. `"auto"` chooses the temperature at which the model's expected wrong calls
    /// match the decoy residue's estimate of them at 0.75, over the quarter of the run's (in
    /// `run-experiment`, the pooled runs') peaks with a choice of site that see the largest
    /// share of their site-determining ions, pulled towards 1 by a prior so that few
    /// decoy-residue wins leave it near 1 (docs/36_ptm_localisation.md section 3); the fitted
    /// value is in the report. Default `"auto"`.
    #[serde(deserialize_with = "de_localise_temperature")]
    #[serde(skip_serializing_if = "is_default_localise_temperature")]
    pub temperature: f64,
    /// `run-experiment`: combine the runs into one site probability per consensus peak,
    /// summing the log-likelihoods of the runs whose peak of the same precursor matches it in
    /// aligned retention time, and write `localisation_experiment.parquet` and the
    /// experiment-level columns of `peptides.tsv` and `sites.tsv`. The per-run tables are
    /// the same either way. Default true.
    #[serde(skip_serializing_if = "is_default_localise_combine_runs")]
    pub combine_runs: bool,
    /// The temperature of the combined posterior: a number, or `"auto"` (also written `0`).
    /// Under `"auto"` each consensus peak is read at the experiment temperature times the
    /// square root of the number of runs summed into it, which discounts the evidence of
    /// runs that repeat each other's interferences; the experiment temperature is fitted on
    /// the consensus peaks as `temperature` is on the run peaks, with its prior centred on
    /// the run temperature. A number is the temperature of every consensus peak as given,
    /// whatever its number of runs. Default `"auto"`.
    #[serde(deserialize_with = "de_localise_temperature")]
    #[serde(skip_serializing_if = "is_default_localise_experiment_temperature")]
    pub experiment_temperature: f64,
}
impl Default for LocaliseConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mods: vec!["Phospho".to_string()],
            threshold: 0.9,
            decoy_residue: "A".to_string(),
            q_max: 0.01,
            max_hypotheses: 200,
            peak_rule: LocalisePeakRule::ElutionBounds,
            peak_rt_tol_s: 5.0,
            peak_valley_ratio: 0.5,
            apex_scans: 2,
            im_half_width: 0.05,
            prior_strength: 64.0,
            temperature: 0.0, // LOCALISE_TEMPERATURE_AUTO
            combine_runs: true,
            experiment_temperature: 0.0, // LOCALISE_TEMPERATURE_AUTO
        }
    }
}

/// How the `localise` stage cuts accepted isomers into peaks ([`LocaliseConfig::peak_rule`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalisePeakRule {
    /// Within `peak_rt_tol_s` of the peak's first apex.
    ApexTolerance,
    /// Inside each other's elution bounds, without a valley in the shared-fragment profile.
    #[default]
    ElutionBounds,
}

/// `localise.temperature = "auto"`, as stored.
pub const LOCALISE_TEMPERATURE_AUTO: f64 = 0.0;

/// `localise.temperature` and `localise.experiment_temperature`: a number, or `"auto"`,
/// stored as `0` so the canonical configuration stays numeric.
fn de_localise_temperature<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Temperature {
        Value(f64),
        Word(String),
    }
    match Temperature::deserialize(d)? {
        Temperature::Value(v) => Ok(v),
        Temperature::Word(w) if w.trim().eq_ignore_ascii_case("auto") => {
            Ok(LOCALISE_TEMPERATURE_AUTO)
        }
        Temperature::Word(w) => Err(serde::de::Error::custom(format!(
            "localise temperature must be a number or \"auto\" (got \"{w}\")"
        ))),
    }
}

fn is_default_localise_mods(v: &Vec<String>) -> bool {
    *v == LocaliseConfig::default().mods
}
fn is_default_localise_threshold(v: &f64) -> bool {
    *v == LocaliseConfig::default().threshold
}
fn is_default_localise_decoy_residue(v: &String) -> bool {
    *v == LocaliseConfig::default().decoy_residue
}
fn is_default_localise_q_max(v: &f64) -> bool {
    *v == LocaliseConfig::default().q_max
}
fn is_default_localise_max_hypotheses(v: &usize) -> bool {
    *v == LocaliseConfig::default().max_hypotheses
}
fn is_default_localise_peak_rt_tol(v: &f64) -> bool {
    *v == LocaliseConfig::default().peak_rt_tol_s
}
fn is_default_localise_apex_scans(v: &usize) -> bool {
    *v == LocaliseConfig::default().apex_scans
}
fn is_default_localise_im_half_width(v: &f64) -> bool {
    *v == LocaliseConfig::default().im_half_width
}
fn is_default_localise_prior_strength(v: &f64) -> bool {
    *v == LocaliseConfig::default().prior_strength
}
fn is_default_localise_temperature(v: &f64) -> bool {
    *v == LocaliseConfig::default().temperature
}
fn is_default_localise_peak_rule(v: &LocalisePeakRule) -> bool {
    *v == LocaliseConfig::default().peak_rule
}
fn is_default_localise_peak_valley_ratio(v: &f64) -> bool {
    *v == LocaliseConfig::default().peak_valley_ratio
}
fn is_default_localise_combine_runs(v: &bool) -> bool {
    *v == LocaliseConfig::default().combine_runs
}
fn is_default_localise_experiment_temperature(v: &f64) -> bool {
    *v == LocaliseConfig::default().experiment_temperature
}

impl LocaliseConfig {
    /// Whether every key is at its default, so the canonical configuration omits the
    /// section.
    pub fn is_default(&self) -> bool {
        *self == LocaliseConfig::default()
    }

    /// The run temperature when it is a number; `None` under `"auto"`.
    pub fn fixed_temperature(&self) -> Option<f64> {
        (self.temperature != LOCALISE_TEMPERATURE_AUTO).then_some(self.temperature)
    }

    /// The combined temperature when it is a number; `None` under `"auto"`.
    pub fn fixed_experiment_temperature(&self) -> Option<f64> {
        (self.experiment_temperature != LOCALISE_TEMPERATURE_AUTO)
            .then_some(self.experiment_temperature)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub convert: ConvertConfig,
    pub prescan: PrescanConfig,
    pub prescreen: PrescreenConfig,
    pub rng_seed: u64,
    pub digest: DigestConfig,
    pub peptidoforms: PeptidoformsConfig,
    pub predict_frag: PredictFragConfig,
    pub search_seed: SearchSeedConfig,
    pub rt_im_train: RtImTrainConfig,
    pub extract: ExtractConfig,
    pub features: FeaturesConfig,
    pub compete: CompeteConfig,
    pub rescore: RescoreConfig,
    pub quant: QuantConfig,
    pub mbr: MbrConfig,
    pub experiment: ExperimentConfig,
    pub groups: GroupsConfig,
    /// Raw-event trace rebuild for diaPASEF runs ([`RetraceConfig`]). Omitted from the
    /// canonical configuration while every key is at its default.
    #[serde(default, skip_serializing_if = "RetraceConfig::is_default")]
    pub retrace: RetraceConfig,
    /// Modification site localisation ([`LocaliseConfig`]). Omitted from the canonical
    /// configuration while every key is at its default.
    #[serde(default, skip_serializing_if = "LocaliseConfig::is_default")]
    pub localise: LocaliseConfig,
    /// What a finished `run` or `run-experiment` keeps in its output directory
    /// ([`OutputConfig`]). Never part of the canonical configuration: it decides which files
    /// stay, never what any of them contains, so the configuration hash and every kept
    /// artifact are the same under every tier.
    #[serde(default, skip_serializing)]
    pub output: OutputConfig,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            rng_seed: 0,
            convert: t(),
            prescan: t(),
            prescreen: t(),
            digest: t(),
            peptidoforms: t(),
            predict_frag: t(),
            search_seed: t(),
            rt_im_train: t(),
            extract: t(),
            features: t(),
            compete: t(),
            rescore: t(),
            quant: t(),
            mbr: t(),
            experiment: t(),
            groups: t(),
            retrace: t(),
            localise: t(),
            output: t(),
        }
    }
}

/// The retention tier of a finished output directory (docs/01_overview_and_dataflow.md,
/// "Output retention").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Retain {
    /// Everything the run wrote (default).
    #[default]
    All,
    /// `results`, the evidence tables (the second pass's when one applied, else the
    /// first pass's) and the converted spectra: what a viewer, `quant`, `localise
    /// --experiment-dir` and `mobilogram` read.
    Viewer,
    /// The manifest, the scored tables, the quantities, the LFQ matrices, the TSV reports,
    /// the empirical library of a second pass and every `.json` sidecar.
    Results,
}

impl Retain {
    /// The name `--retain` and the configuration take.
    pub fn as_str(self) -> &'static str {
        match self {
            Retain::All => "all",
            Retain::Viewer => "viewer",
            Retain::Results => "results",
        }
    }
}

/// The output directory after a successful run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Which files a finished `run` or `run-experiment` keeps: `all` (default), `viewer` or
    /// `results`. After the manifest is written the engine removes what the tier does not
    /// keep, by the rules of `scripts/prune_outputs.py` (`mumdia::retain`), and records each
    /// removed path, its size and its content hash under `retention` in the manifest.
    /// Under a second pass the first pass's per-run tables, `first_pass/`, the library copies
    /// and `rt_bootstrap/` are not read again and go below `all`; without one the first-pass
    /// tables are the evidence and stay under `viewer`. Every `.json` sidecar stays in every
    /// tier. `--retain` on `run` and `run-experiment` overrides it. Not part of the canonical
    /// configuration, so the configuration hash and the bytes of every kept artifact are the
    /// same under every tier.
    pub retain: Retain,
}
impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            retain: Retain::All,
        }
    }
}

impl Config {
    /// Resolve `features.im_features = auto` for a run or an experiment whose spectra do
    /// (`has_im`) or do not carry 1/K0, to `on` or `off`. The orchestrators call it once,
    /// before any stage runs, and hand every stage the resolved configuration, so the
    /// feature schema id the manifest records, the chromatograms extract writes and the
    /// features stage all see one answer. An explicit `on` or `off` is kept. Like the
    /// sidecar interpreters, it is resolved before the configuration is hashed, so the
    /// manifest records what ran; a configuration that leaves the key at its default
    /// hashes as it always did.
    pub fn resolve_im_features(&mut self, has_im: bool) {
        if self.features.im_features == ImFeatures::Auto {
            self.features.im_features = if has_im {
                ImFeatures::On
            } else {
                ImFeatures::Off
            };
        }
    }

    /// `extract.prec_tol_ppm` unset becomes [`PREC_TOL_PPM_IM`] when every input carries
    /// per-peak 1/K0 (`all_im`), so the canonical configuration and the manifest record the
    /// tolerance the search uses. Otherwise it stays unset: 3 without 1/K0 (written as 3, so
    /// the hash is unchanged), and per run in an experiment that mixes the two.
    pub fn resolve_prec_tol_ppm(&mut self, all_im: bool) {
        if all_im && self.extract.prec_tol_ppm.is_none() {
            self.extract.prec_tol_ppm = Some(PREC_TOL_PPM_IM);
        }
    }

    /// `search_seed.rt_prior = auto` becomes `soft` when every input carries per-peak 1/K0
    /// (`all_im`) and the run is not grouped (the prior is refused there), `off` otherwise.
    /// `off` is left out of the canonical configuration, so a search without 1/K0 hashes as
    /// before; an explicit value is kept. An active prior is also handed the DeepLC
    /// interpreter, which it needs on a library whose iRT is a placeholder; call this after
    /// the interpreters are resolved.
    pub fn resolve_seed_rt_prior(&mut self, all_im: bool) {
        let s = &mut self.search_seed;
        if s.rt_prior == SeedRtPrior::Auto {
            s.rt_prior_from_default = all_im && self.groups.window_groups <= 1;
            s.rt_prior = if s.rt_prior_from_default {
                SeedRtPrior::Soft
            } else {
                SeedRtPrior::Off
            };
        }
        if !s.rt_prior.is_off() {
            let pf = &self.predict_frag;
            s.rt_prior_deeplc = pf
                .deeplc_python
                .clone()
                .map(|py| (py, pf.sidecar_script_dir.clone()));
        }
    }

    /// The keys that ask for the ZT Scan analysis explicitly: an automatic key set to `true`
    /// (a number above 0 for `quant.q1_cycle_halfwidth`, a count other than the default for
    /// `retrace.q1_repick_peaks`), and the opt-in key that reads the Q1 sweep as well
    /// (`quant.q1_fragments`). Called
    /// before [`Config::resolve_ztscan`], so on means asked for.
    pub fn ztscan_keys_on(&self) -> Vec<&'static str> {
        let (ex, f) = (&self.extract, &self.features);
        [
            (
                self.rt_im_train.q1_calibrate.on(),
                "rt_im_train.q1_calibrate",
            ),
            (ex.q1_fragments.on(), "extract.q1_fragments"),
            (ex.q1_traces.on(), "extract.q1_traces"),
            (f.q1_fragment_features.on(), "features.q1_fragment_features"),
            (f.q1_precursor.on(), "features.q1_precursor"),
            (f.q1_multiscale.on(), "features.q1_multiscale"),
            (f.q1_deconvolved.on(), "features.q1_deconvolved"),
            (f.q1_consistency.on(), "features.q1_consistency"),
            (self.retrace.q1_repick.on(), "retrace.q1_repick"),
            (
                self.retrace.q1_repick_peaks != Q1_REPICK_PEAKS,
                "retrace.q1_repick_peaks",
            ),
            (self.rescore.shadow_q1.on(), "rescore.shadow_q1"),
            (self.quant.q1_cycles() > 0, "quant.q1_cycle_halfwidth"),
            (self.quant.q1_fragments, "quant.q1_fragments"),
        ]
        .into_iter()
        .filter_map(|(on, key)| on.then_some(key))
        .collect()
    }

    /// Resolve every automatic key of the ZT Scan analysis to off, as a standalone stage reads
    /// it (`mumdia extract`, `features`, `quant`, ...): only `run` and `run-experiment` detect
    /// a ZT Scan run and calibrate its Q1 sweep. `convert.isolation_half_width` is left to the
    /// caller (`mumdia convert` detects a ZT Scan file itself). An explicit value is kept.
    pub fn resolve_ztscan_off(&mut self) {
        self.rt_im_train.q1_calibrate.resolve(false);
        self.extract.q1_fragments.resolve(false);
        self.extract.q1_traces.resolve(false);
        let f = &mut self.features;
        for k in [
            &mut f.q1_fragment_features,
            &mut f.q1_precursor,
            &mut f.q1_multiscale,
            &mut f.q1_deconvolved,
            &mut f.q1_consistency,
        ] {
            k.resolve(false);
        }
        self.retrace.q1_repick.resolve(false);
        self.rescore.shadow_q1.resolve(false);
        if self.quant.q1_cycle_halfwidth.is_none() {
            self.quant.q1_cycle_halfwidth = Some(0);
        }
    }

    /// [`Config::resolve_ztscan_off`], then what each key that is on reads
    /// ([`Config::validate_ztscan`]): the configuration of a standalone stage.
    pub fn resolve_ztscan_standalone(&mut self) -> Result<(), crate::error::ConfigError> {
        self.resolve_ztscan_off();
        self.validate_ztscan()
    }

    /// Resolve the automatic keys of the ZT Scan analysis (docs/37_ztscan.md, "Automatic for
    /// ZT Scan files") for a search whose inputs are `inputs`, and validate the result. `run`
    /// and `run-experiment` call it once, before the configuration is hashed, with what
    /// `mumdia::ztscan` read from the inputs; every stage then sees concrete values, and the
    /// manifest records what ran. Returns one line per warning.
    ///
    /// - No input a ZT Scan run: every automatic key off. A key that asks for the analysis
    ///   ([`Config::ztscan_keys_on`]) is refused, because it reads the Q1 sweep.
    /// - Every input a ZT Scan run: `convert.isolation_half_width` the census's suggestion
    ///   unless set, and every automatic key on unless the configuration rules it out
    ///   (window groups, a feature set other than `extended`, the
    ///   re-pick's or the shadow test's exclusions, a fixed window other than the scan form,
    ///   an explicit `false` of a key it needs), with a warning naming what stayed off and
    ///   why.
    /// - Some inputs ZT Scan runs and some not: the pooled rescore needs one feature set, so
    ///   every automatic key is off, with a warning that recommends searching the ZT Scan
    ///   files separately; `convert.isolation_half_width` is still the suggestion unless set,
    ///   so the ZT Scan files can be read. A key that asks for the analysis is refused.
    ///
    /// An explicit `false` (or 0) is kept everywhere; an explicit `true` on ZT Scan input is
    /// kept and validated as before.
    pub fn resolve_ztscan(
        &mut self,
        inputs: ZtScanInputs,
    ) -> Result<Vec<String>, crate::error::ConfigError> {
        use crate::error::ConfigError::Invalid;
        let mut notes: Vec<String> = Vec::new();
        let asked = self.ztscan_keys_on();
        let named = |keys: &[&str]| -> String {
            let (verb, it) = if keys.len() == 1 {
                ("asks", "it")
            } else {
                ("ask", "they")
            };
            format!(
                "{} {verb} for the ZT Scan analysis, which reads the Q1 sweep of a SCIEX ZT Scan \
                 DIA run (a scanning quadrupole), and {it} cannot be used",
                keys.join(", ")
            )
        };
        match inputs {
            ZtScanInputs::None => {
                if !asked.is_empty() {
                    return Err(Invalid(format!(
                        "{} here: no input of this search is a ZT Scan run (its MS2 spectra \
                         would each name a quadrupole position and no window, repeating every \
                         cycle in steps far finer than any isolation window; `mumdia \
                         peak-census` says what a file is). Leave these keys at \"auto\" (the \
                         default), which turns the analysis on for ZT Scan files and off for \
                         every other file (docs/37_ztscan.md, \"Automatic for ZT Scan files\").",
                        named(&asked)
                    )));
                }
                self.resolve_ztscan_off();
            }
            ZtScanInputs::Mixed {
                half_width,
                zt,
                total,
            } => {
                if !asked.is_empty() {
                    return Err(Invalid(format!(
                        "{} in an experiment that mixes ZT Scan runs ({zt} of its {total} inputs) \
                         with other runs: the pooled rescore needs one feature set for every \
                         run. Search the ZT Scan files separately (a run or an experiment of \
                         their own), or leave these keys at \"auto\" (docs/37_ztscan.md, \
                         \"Automatic for ZT Scan files\").",
                        named(&asked)
                    )));
                }
                let hw = *self.convert.isolation_half_width.get_or_insert(half_width);
                self.resolve_ztscan_off();
                notes.push(format!(
                    "this experiment mixes SCIEX ZT Scan DIA runs ({zt} of its {total} inputs) \
                     with other runs: the ZT Scan files are read with the Q1 half-width {hw} \
                     m/z, and the ZT Scan analysis is off for every run of the experiment, \
                     because the pooled rescore needs one feature set. Search the ZT Scan files \
                     separately to use it (docs/37_ztscan.md, \"Automatic for ZT Scan files\")."
                ));
            }
            ZtScanInputs::All { half_width } => {
                self.convert.isolation_half_width.get_or_insert(half_width);
                notes.extend(self.resolve_ztscan_on());
            }
        }
        self.validate_ztscan()?;
        Ok(notes)
    }

    /// [`Config::resolve_ztscan`] for a search whose every input is a ZT Scan run: each
    /// automatic key on unless the configuration rules it out. Returns the warning naming
    /// what stayed off, if anything did.
    fn resolve_ztscan_on(&mut self) -> Option<String> {
        let mut held: Vec<String> = Vec::new();
        let mut hold = |key: ZtSwitch, name: &str, why: &str| {
            if key.is_auto() {
                held.push(format!("{name} ({why})"));
            }
        };
        let grouped = self.groups.window_groups > 1;
        // The Q1 calibration runs when something reads it: the per-fragment decisions.
        let decisions = !self.extract.q1_fragments.is_off();
        let cal_why = if grouped {
            Some("groups.window_groups > 1: it calibrates the Q1 sweep of an ungrouped run")
        } else if !decisions {
            Some("nothing reads it: extract.q1_fragments is off")
        } else {
            None
        };
        if let Some(why) = cal_why {
            hold(
                self.rt_im_train.q1_calibrate,
                "rt_im_train.q1_calibrate",
                why,
            );
        }
        self.rt_im_train.q1_calibrate.resolve(cal_why.is_none());
        let frag_why = if !self.rt_im_train.q1_calibrate.on() {
            Some("it needs rt_im_train.q1_calibrate")
        } else {
            None
        };
        if let Some(why) = frag_why {
            hold(self.extract.q1_fragments, "extract.q1_fragments", why);
        }
        self.extract.q1_fragments.resolve(frag_why.is_none());
        let frag = self.extract.q1_fragments.on();
        if !frag {
            hold(
                self.extract.q1_traces,
                "extract.q1_traces",
                "it needs extract.q1_fragments",
            );
        }
        // Opt-in: no stage reads the cycle traces, so the automatic analysis leaves them out.
        self.extract.q1_traces.resolve(false);
        let family_why = if !frag {
            Some("it needs extract.q1_fragments")
        } else if self.features.set != FeatureSet::Extended {
            Some("the Q1 feature families exist under features.set = extended")
        } else {
            None
        };
        let f = &mut self.features;
        for (k, name) in [
            (&mut f.q1_fragment_features, "features.q1_fragment_features"),
            (&mut f.q1_precursor, "features.q1_precursor"),
            (&mut f.q1_multiscale, "features.q1_multiscale"),
            (&mut f.q1_deconvolved, "features.q1_deconvolved"),
            (&mut f.q1_consistency, "features.q1_consistency"),
        ] {
            if let Some(why) = family_why {
                hold(*k, name, why);
            }
            k.resolve(family_why.is_none());
        }
        let ex = &self.extract;
        let repick_why = if !frag {
            Some("it needs extract.q1_fragments")
        } else if ex.promote_top_peaks > 1 || ex.apex_refine_intensity || self.retrace.repick {
            Some(
                "extract.promote_top_peaks > 1, extract.apex_refine_intensity or retrace.repick \
                 chooses the apex",
            )
        } else {
            None
        };
        if let Some(why) = repick_why {
            hold(self.retrace.q1_repick, "retrace.q1_repick", why);
        }
        self.retrace.q1_repick.resolve(repick_why.is_none());
        let shadow_why = if !frag {
            Some("it needs extract.q1_fragments")
        } else if self.rescore.shadow_min_shared == 0 {
            Some("rescore.shadow_min_shared = 0 turns the shadow test off")
        } else {
            None
        };
        if let Some(why) = shadow_why {
            hold(self.rescore.shadow_q1, "rescore.shadow_q1", why);
        }
        self.rescore.shadow_q1.resolve(shadow_why.is_none());
        if self.quant.q1_cycle_halfwidth.is_none() {
            let q = &self.quant;
            let why = if grouped {
                Some("groups.window_groups > 1")
            } else if q.fixed_scan_halfwidth == 0
                || q.fixed_window_s > 0.0
                || q.fixed_scan_halfwidth_scale > 0.0
            {
                Some(
                    "it needs the scan form of the fixed window: quant.fixed_scan_halfwidth > 0, \
                     fixed_window_s = 0 and fixed_scan_halfwidth_scale = 0",
                )
            } else {
                None
            };
            if let Some(why) = why {
                held.push(format!("quant.q1_cycle_halfwidth ({why})"));
            }
            self.quant.q1_cycle_halfwidth = Some(if why.is_none() {
                ZTSCAN_Q1_CYCLE_HALFWIDTH
            } else {
                0
            });
        }
        (!held.is_empty()).then(|| {
            format!(
                "ZT Scan input: these keys of the ZT Scan analysis stay off: {} \
                 (docs/37_ztscan.md, \"Automatic for ZT Scan files\")",
                held.join("; ")
            )
        })
    }

    /// Whether this run's library retention times come from DeepLC.
    ///
    /// Imported library: whatever `library_irt` resolves to. FASTA: whether the library
    /// was predicted with DeepLC in the first place. This is the scope of the automatic
    /// multi-head default, which improves a DeepLC retention time and has no business
    /// replacing a native one.
    pub fn deeplc_rt_source(&self, library_input: bool, has_deeplc: bool) -> bool {
        if library_input {
            match self.rt_im_train.library_irt {
                LibraryIrt::Library => false,
                LibraryIrt::Deeplc => true,
                LibraryIrt::Auto => has_deeplc,
            }
        } else {
            self.predict_frag.rt_predictor == RtPredictorKind::Deeplc
        }
    }

    /// Whether a FASTA library build writes the native model's iRT as a placeholder
    /// instead of running DeepLC (`predict_frag.defer_deeplc_to_multihead`): set, with
    /// `rt_predictor = deeplc`, and the multi-head calibration going to re-predict every row.
    pub fn defers_library_deeplc(&self, library_input: bool, has_deeplc: bool) -> bool {
        !library_input
            && self.predict_frag.defer_deeplc_to_multihead
            && self.predict_frag.rt_predictor == RtPredictorKind::Deeplc
            && self
                .rt_im_train
                .multihead_heads(has_deeplc, self.deeplc_rt_source(false, has_deeplc))
                > 0
    }

    /// Parse from a JSON string, rejecting unknown keys, record which keys of the
    /// quantification recipe it sets ([`QuantConfig::explicit`]), resolve the recipe's
    /// defaults against the rest of it ([`Config::resolve_quant_recipe`]), then validate.
    pub fn from_json(s: &str) -> Result<Self, crate::error::ConfigError> {
        let mut v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| crate::error::ConfigError::Parse(e.to_string()))?;
        strip_retired(&mut v, RETIRED)?;
        let mut c: Config = serde_json::from_value(v)
            .map_err(|e| crate::error::ConfigError::Parse(e.to_string()))?;
        c.quant.explicit = quant_explicit_keys(s);
        c.resolve_quant_recipe();
        c.validate()?;
        Ok(c)
    }

    /// Replace a default of the quantification recipe (`quant.window_centre = profile`,
    /// `quant.fragment_selection = pattern_fit`, `quant.normalisation = stable_set`) that the
    /// rest of the configuration rules out by the previous default, with a warning, record
    /// each replacement in [`QuantConfig::resolved`], and return one line per warning. A key
    /// the configuration set itself ([`QuantConfig::explicit`]) is left alone, so that
    /// validation refuses the combination instead of quietly running something else.
    ///
    /// Each key gives way on its own: `normalisation_scope = condition` turns the stable-set
    /// step off and keeps the profile window, the pattern fit and the background of
    /// `baseline_subtract = "auto"`, which do not depend on it.
    pub fn resolve_quant_recipe(&mut self) -> Vec<String> {
        let grouped = self.groups.window_groups > 1;
        let per_run = self.experiment.rt_library_scope == RtLibraryScope::PerRun;
        let q = &mut self.quant;
        let scan_window = q.fixed_scan_halfwidth > 0
            && q.fixed_window_s == 0.0
            && q.fixed_scan_halfwidth_scale == 0.0;
        let mut notes: Vec<String> = Vec::new();
        let mut record = |q: &mut QuantConfig,
                          key: &str,
                          value: &str,
                          default: &str,
                          reason: &str,
                          warn: bool| {
            let r = QuantResolved {
                key: key.to_string(),
                value: value.to_string(),
                default: default.to_string(),
                reason: reason.to_string(),
            };
            if warn {
                notes.push(r.note());
            }
            q.resolved.push(r);
        };
        // A configuration that chose its own fragment rule other than a pattern rule keeps the
        // window that rule was chosen with, the apex window, unless it sets `window_centre`
        // as well: the profile centre was validated with the pattern fit. Recorded, not
        // warned: the configuration then quantifies as it did before the recipe.
        if !q.explicit.window_centre
            && q.explicit.fragment_selection
            && !q.fragment_selection.uses_pattern_fit()
            && q.window_centre != WindowCentre::Apex
        {
            q.window_centre = WindowCentre::Apex;
            record(
                q,
                "window_centre",
                "apex",
                "profile",
                "quant.fragment_selection chose a rule other than pattern_fit or \
                 pattern_profile, which keeps the window it was chosen with",
                false,
            );
        }
        if !q.explicit.window_centre && q.window_centre == WindowCentre::Profile && !scan_window {
            q.window_centre = WindowCentre::Apex;
            record(
                q,
                "window_centre",
                "apex",
                "profile",
                "the profile centre moves the scan window by whole samples, and \
                 quant.fixed_scan_halfwidth, fixed_window_s or fixed_scan_halfwidth_scale \
                 chose another window",
                true,
            );
        }
        if !q.explicit.fragment_selection && q.fragment_selection.uses_pattern_fit() {
            let why = if !scan_window {
                Some(
                    "it fits the samples of the scan form of the fixed window, which \
                      quant.fixed_scan_halfwidth, fixed_window_s or fixed_scan_halfwidth_scale \
                      replaced",
                )
            } else if q.interference_envelope {
                Some(
                    "it models the raw window samples, which quant.interference_envelope \
                      reshapes",
                )
            } else if q.baseline_subtract.is_on() && q.baseline_source == BaselineSource::Run {
                Some(
                    "it does not combine with the per-run quant.baseline_subtract \
                      (baseline_source = run)",
                )
            } else if grouped {
                Some("its cross-run step is not supported with groups.window_groups > 1")
            } else if per_run {
                Some(
                    "its cross-run step is not supported with \
                      experiment.rt_library_scope = per_run",
                )
            } else {
                None
            };
            if let Some(why) = why {
                let default = match q.fragment_selection {
                    FragmentSelection::PatternProfile => "pattern_profile",
                    _ => "pattern_fit",
                };
                q.fragment_selection = FragmentSelection::ObservedArea;
                record(q, "fragment_selection", "observed_area", default, why, true);
            }
        }
        if !q.explicit.normalisation
            && !q.normalisation.is_off()
            && q.normalisation_scope == NormalisationScope::Condition
        {
            q.normalisation = CrossRunNormalisation::Off;
            record(
                q,
                "normalisation",
                "off",
                "stable_set",
                "quant.normalisation_scope = condition does not combine with it, because its \
                 fit is estimated over every run. The rest of the recipe is kept (the window \
                 centre, the fragment rule and the background), the per-run quantities are \
                 not normalised, and the cross-run MaxLFQ estimates its size factors within \
                 each condition",
                true,
            );
        }
        for n in &notes {
            tracing::warn!("{n}; set the key to keep this choice without the warning");
        }
        notes
    }

    /// Reject config combinations that would silently produce wrong or invalid
    /// results, so a misconfiguration fails loudly at load instead of yielding a
    /// bogus run. Defaults always pass.
    pub fn validate(&self) -> Result<(), crate::error::ConfigError> {
        use crate::error::ConfigError::Invalid;
        if self.digest.decoy.strategy == DecoyStrategy::DiannShift {
            return Err(Invalid(
                "digest.decoy.strategy=diann_shift is not implemented in the engine \
                 digest (it produces zero decoys and an invalid target-decoy FDR). Use \
                 \"reverse\" or \"scramble\", or supply a prebuilt library whose decoys \
                 are already generated."
                    .into(),
            ));
        }
        if self.rt_im_train.calibration_method == CalibrationMethod::None {
            return Err(Invalid(
                "rt_im_train.calibration_method=none is not valid (it silently falls \
                 through to the linear fit). Use \"linear\" or \"loess\"."
                    .into(),
            ));
        }
        if self.extract.retain_top_peaks == 0 {
            return Err(Invalid(
                "extract.retain_top_peaks must be >= 1 (1 = legacy single-apex \
                 behaviour; K>1 retains up to K peak groups per candidate)."
                    .into(),
            ));
        }
        // `peak_rank` is a u8 column: rank 256 would be written as rank 0, the selected apex.
        if self.extract.retain_top_peaks > MAX_RETAIN_TOP_PEAKS {
            return Err(Invalid(format!(
                "extract.retain_top_peaks must be <= {MAX_RETAIN_TOP_PEAKS} (got {}); the peak \
                 rank is stored in one byte",
                self.extract.retain_top_peaks
            )));
        }
        if !(1..=2).contains(&self.extract.chromatogram_schema) {
            return Err(Invalid(format!(
                "extract.chromatogram_schema must be 1 (full traces) or 2 (the axis once per \
                 candidate and trimmed traces), not {}",
                self.extract.chromatogram_schema
            )));
        }
        if self
            .extract
            .gate_support_min
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(Invalid(
                "extract.gate_support_min must be finite and >= 0 (0 disables the support \
                 gate)."
                    .into(),
            ));
        }
        if !(1..=64).contains(&self.extract.gate_support_peaks) {
            return Err(Invalid(format!(
                "extract.gate_support_peaks must be between 1 (the selected apex alone) and 64, \
                 not {}",
                self.extract.gate_support_peaks
            )));
        }
        if !self.extract.gate_min_score.is_finite()
            || !(0.0..=1.0).contains(&self.extract.gate_min_score)
        {
            return Err(Invalid(
                "extract.gate_min_score must be finite and in [0, 1] (0 disables \
                the gate)."
                    .into(),
            ));
        }
        if !self.quant.fixed_window_s.is_finite() || self.quant.fixed_window_s < 0.0 {
            return Err(Invalid(
                "quant.fixed_window_s must be finite and >= 0 (0 disables the fixed \
                 integration window)."
                    .into(),
            ));
        }
        if !self.quant.baseline_quantile.is_finite()
            || !(0.0..=1.0).contains(&self.quant.baseline_quantile)
        {
            return Err(Invalid(
                "quant.baseline_quantile must be finite and in [0, 1].".into(),
            ));
        }
        if self.quant.baseline_source == BaselineSource::Experiment
            && !self.quant.baseline_subtract.is_on()
        {
            return Err(Invalid(
                "quant.baseline_source = experiment replaces the level baseline_subtract \
                 subtracts, so it needs quant.baseline_subtract = true."
                    .into(),
            ));
        }
        let zs = self.quant.baseline_auto_zero_share;
        if !zs.is_finite() || !(0.0..=1.0).contains(&zs) {
            return Err(Invalid(format!(
                "quant.baseline_auto_zero_share must be finite and in [0, 1] (got {zs})."
            )));
        }
        let scale = self.quant.fixed_scan_halfwidth_scale;
        if !scale.is_finite() || scale < 0.0 {
            return Err(Invalid(format!(
                "quant.fixed_scan_halfwidth_scale must be finite and >= 0 (got {scale}); 0 is off."
            )));
        }
        if scale > 0.0 && (self.quant.fixed_scan_halfwidth == 0 || self.quant.fixed_window_s > 0.0)
        {
            return Err(Invalid(
                "quant.fixed_scan_halfwidth_scale needs the scan form of the fixed window \
                 (quant.fixed_scan_halfwidth > 0 and quant.fixed_window_s = 0): the halfwidth \
                 it chooses is a number of scans."
                    .into(),
            ));
        }
        if self.quant.normalisation_rank == Some(0) {
            return Err(Invalid(
                "quant.normalisation_rank must be >= 1 (unset chooses it per iteration).".into(),
            ));
        }
        if self.quant.normalisation_scope == NormalisationScope::Condition
            && !self.quant.normalisation.is_off()
        {
            return Err(Invalid(
                "quant.normalisation_scope = condition is not supported together with \
                 quant.normalisation = stable_set: the stable-set fit is estimated over every \
                 run. Leave quant.normalisation unset (or set it to off) to keep the rest of \
                 the quantification recipe without it, or use stable_set with the default \
                 scope."
                    .into(),
            ));
        }
        if let Some((run, label, why)) = self
            .experiment
            .conditions
            .iter()
            .find_map(|(r, l)| condition_label_problem(l).map(|why| (r, l, why)))
        {
            return Err(Invalid(format!(
                "experiment.conditions: the condition {label:?} of run {run:?} is not usable: \
                 {why}"
            )));
        }
        let scan_window =
            self.quant.fixed_scan_halfwidth > 0 && self.quant.fixed_window_s == 0.0 && scale == 0.0;
        if self.quant.window_centre == WindowCentre::Profile && !scan_window {
            return Err(Invalid(
                "quant.window_centre = profile moves the fixed scan window by whole samples, \
                 so it needs quant.fixed_scan_halfwidth > 0, quant.fixed_window_s = 0 and \
                 quant.fixed_scan_halfwidth_scale = 0."
                    .into(),
            ));
        }
        if self.quant.fragment_selection.uses_pattern_fit() {
            if !scan_window {
                return Err(Invalid(format!(
                    "quant.fragment_selection = {:?} fits the samples of the fixed scan \
                     window, so it needs quant.fixed_scan_halfwidth > 0, \
                     quant.fixed_window_s = 0 and quant.fixed_scan_halfwidth_scale = 0.",
                    self.quant.fragment_selection
                )));
            }
            let run_baseline = self.quant.baseline_subtract.is_on()
                && self.quant.baseline_source == BaselineSource::Run;
            if run_baseline || self.quant.interference_envelope {
                return Err(Invalid(format!(
                    "quant.fragment_selection = {:?} models the window samples less one \
                     background per fragment and run, so it does not combine with the per-run \
                     quant.baseline_subtract (baseline_source = run) or \
                     quant.interference_envelope. The experiment background \
                     (baseline_source = experiment) does.",
                    self.quant.fragment_selection
                )));
            }
        }
        let q = &self.quant;
        if q.q1_fragments {
            if q.fragment_selection == FragmentSelection::CrossRun {
                return Err(Invalid(
                    "quant.q1_fragments leaves out the fragments that do not belong, and the \
                     cross_run weights would read a left-out fragment as an area of zero; use \
                     pattern_fit (the default), pattern_profile, predicted or observed_area"
                        .into(),
                ));
            }
            if q.q1_min_belonging == 0 {
                return Err(Invalid(
                    "quant.q1_min_belonging must be >= 1: a candidate is restricted to the \
                     fragments that belong only when that many do"
                        .into(),
                ));
            }
        } else if q.q1_min_belonging != Q1_MIN_BELONGING {
            return Err(Invalid(
                "quant.q1_min_belonging acts only under quant.q1_fragments; set it as well".into(),
            ));
        }
        if q.q1_cycles() > 0 {
            if q.fixed_scan_halfwidth_scale > 0.0 {
                return Err(Invalid(
                    "quant.q1_cycle_halfwidth and quant.fixed_scan_halfwidth_scale each choose \
                     the fixed window's half-width per candidate; set one of them"
                        .into(),
                ));
            }
            if q.fixed_scan_halfwidth == 0 || q.fixed_window_s > 0.0 {
                return Err(Invalid(
                    "quant.q1_cycle_halfwidth sets the half-width of the fixed scan window in \
                     Q1 cycles, so it needs that window: quant.fixed_scan_halfwidth > 0 (the \
                     half-width on runs without a Q1 sweep) and quant.fixed_window_s = 0"
                        .into(),
                ));
            }
        }
        if scale > 0.0 && self.quant.baseline_source != BaselineSource::Experiment {
            return Err(Invalid(
                "quant.fixed_scan_halfwidth_scale needs quant.baseline_source = experiment: \
                 the width was measured only with the experiment background taken beyond the \
                 chosen window."
                    .into(),
            ));
        }
        // ── divisors and window widths ──────────────────────────────────────────
        //
        // Every field below is either divided by or used as a bin width, so a zero or a
        // negative value does not degrade the result, it destroys it: a zero divisor
        // gives an infinite or NaN bucket index that then goes through `as i64`, which in
        // Rust is a saturating cast, so every row lands in one bucket silently. There is
        // no error and no warning, just a stage that quietly stops distinguishing
        // anything.
        //
        // `Config::validate` grew field by field around whatever had most recently gone
        // wrong (`min_frag_corr`, `fixed_window_s`, `baseline_quantile`, `train_fdr`,
        // `entrapment_ratio`), so the rest of the numeric surface was never covered. This
        // is the divisor set, audited together.
        for (name, value) in [
            // `prescan.rs`: `(rt - lo) / bin` selects the retention-time cell.
            ("prescan.rt_bin_s", self.prescan.rt_bin_s),
            // `compete.rs`: `(apex_rt / tolerance).round()` is the apex bucket under
            // `group_by = apex`.
            (
                "compete.apex_rt_tolerance_s",
                self.compete.apex_rt_tolerance_s,
            ),
            // `prescan.rs`: fragment match half-width in Da.
            ("prescan.tol_da", self.prescan.tol_da),
            // Fragment/precursor tolerances. Zero admits nothing and overflows the
            // log-bin count in `binning.rs`; negative completes the run and reports zero
            // identifications with no error.
            (
                "search_seed.fragment_tol_ppm",
                self.search_seed.fragment_tol_ppm,
            ),
            ("extract.frag_tol_ppm", self.extract.frag_tol_ppm),
            (
                "extract.prec_tol_ppm",
                self.extract.prec_tol_ppm.unwrap_or(PREC_TOL_PPM),
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and > 0 (got {value}); it is used as a divisor \
                     or a bin width, and a zero or negative value collapses every row \
                     into one bucket instead of failing"
                )));
            }
        }
        // The fragment index has one log-space bin per tolerance width, so the bin count
        // grows as 1/tolerance: 2e-5 ppm asked for hundreds of GB. No instrument resolves
        // 0.01 ppm, and at that width a full fragment range is still under a GiB of bins.
        for (name, value) in [
            (
                "search_seed.fragment_tol_ppm",
                self.search_seed.fragment_tol_ppm,
            ),
            ("extract.frag_tol_ppm", self.extract.frag_tol_ppm),
        ] {
            if value < MIN_FRAG_TOL_PPM {
                return Err(Invalid(format!(
                    "{name} must be >= {MIN_FRAG_TOL_PPM} ppm (got {value}); the fragment index \
                     allocates one bin per tolerance width, so a smaller value asks for more \
                     memory than any machine has"
                )));
            }
        }
        // The floor of the learned fragment tolerance, which extract then searches with:
        // without a positive floor the learned tolerance could reach 0 past the check on
        // `extract.frag_tol_ppm` above.
        let floor = self.search_seed.frag_tol_floor_ppm;
        if !floor.is_finite() || floor <= 0.0 {
            return Err(Invalid(format!(
                "search_seed.frag_tol_floor_ppm must be finite and > 0 (got {floor}); it is \
                 the least fragment tolerance the seed's calibration may set"
            )));
        }
        // A negative weight rewards a large RT error, and a NaN makes every score NaN.
        let w = self.extract.gate_rt_weight;
        if !w.is_finite() || w < 0.0 {
            return Err(Invalid(format!(
                "extract.gate_rt_weight must be finite and >= 0 (got {w}); it is subtracted, \
                 times the apex RT error, from the window-mean gate score"
            )));
        }
        // Every MS1 read multiplies the library m/z by `1 + offset * 1e-6`, which is zero or
        // negative at -1e6 ppm and below.
        let off = self.extract.ms1_ppm_offset;
        if !off.is_finite() || off <= -1e6 {
            return Err(Invalid(format!(
                "extract.ms1_ppm_offset must be finite and > -1e6 ppm (got {off}); at -1e6 \
                 and below the shifted m/z is zero or negative"
            )));
        }
        // The Gaussian apex filter reaches three sigma either side; beyond the longest
        // elution profile a wider one changes nothing.
        let sigma = self.extract.apex_gaussian_sigma_scans;
        if sigma > MAX_APEX_GAUSSIAN_SIGMA_SCANS {
            return Err(Invalid(format!(
                "extract.apex_gaussian_sigma_scans must be <= {MAX_APEX_GAUSSIAN_SIGMA_SCANS} \
                 (got {sigma}); it is a smoothing width in scans"
            )));
        }
        // An `anywhere` rule is matched against the residue letters of the sequence, which
        // are upper case: a rule on `c`, or on a letter that is no amino acid, parsed and
        // then modified no peptide at all.
        for (kind, list) in [
            ("fixed", &self.peptidoforms.fixed_mods),
            ("variable", &self.peptidoforms.variable_mods),
        ] {
            for m in list.iter().filter(|m| m.position.is_anywhere()) {
                let standard = m.residue.is_ascii_uppercase()
                    && crate::constants::is_standard_residue(m.residue as u8);
                if !standard {
                    return Err(Invalid(format!(
                        "peptidoforms.{kind}_mods: '{}' names residue '{}', which is not one of \
                         the 20 standard amino acids in upper case, so the rule would modify \
                         no peptide. A terminal rule takes residue '*' with a `position`",
                        m.name, m.residue
                    )));
                }
            }
        }

        // The entrapment estimate is
        // `(ratio * n_entrap + 1) / max(1, n_real)`, so `ratio` scales the entire
        // numerator. At 0 it collapses to `1/n_real`: with more than 100 real targets
        // every row passes at 1% FDR with no null contributing at all. Negative values
        // make q negative, and both `count_targets_at_q` and `passes_quant_filter` accept
        // a negative q as passing. This is the failure mode of computing the ratio the
        // wrong way round (N_entrap/N_real, a small number), which silently reports a
        // near-zero FDR on the tool whose whole job is to validate the FDR.
        if !self.rescore.entrapment_ratio.is_finite() || self.rescore.entrapment_ratio <= 0.0 {
            return Err(Invalid(
                "rescore.entrapment_ratio must be finite and > 0. It is \
                 N_real_library / N_entrapment_library, so it is >= 1 for the usual \
                 spike-in proportions; 0 or a negative value makes every PSM pass at any \
                 q threshold. Check you have not inverted the ratio."
                    .into(),
            ));
        }
        if self.rescore.folds < 2 {
            return Err(Invalid(
                "rescore.folds must be >= 2 so every PSM can receive an \
                 out-of-fold score."
                    .into(),
            ));
        }
        if !self.rescore.prefilter_keep_decoys.is_finite()
            || !(0.0..1.0).contains(&self.rescore.prefilter_keep_decoys)
        {
            return Err(Invalid(
                "rescore.prefilter_keep_decoys must be finite and in [0, 1) (0 is off).".into(),
            ));
        }
        if let Some(v) = self.mbr.second_pass_prefilter_keep_decoys {
            if !v.is_finite() || !(0.0..1.0).contains(&v) {
                return Err(Invalid(
                    "mbr.second_pass_prefilter_keep_decoys must be finite and in [0, 1) (0 is \
                     off)."
                        .into(),
                ));
            }
        }
        if self
            .mbr
            .second_pass_gate_support_min
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(Invalid(
                "mbr.second_pass_gate_support_min must be finite and >= 0 (0 disables the \
                 support gate in the second pass)."
                    .into(),
            ));
        }
        if self.rescore.num_iter == 0 {
            return Err(Invalid(
                "rescore.num_iter must be >= 1 for iterative model training.".into(),
            ));
        }
        if !self.rescore.train_fdr.is_finite()
            || self.rescore.train_fdr <= 0.0
            || self.rescore.train_fdr > 1.0
        {
            return Err(Invalid(
                "rescore.train_fdr must be finite and in (0, 1].".into(),
            ));
        }
        // A `features_file` that turns out empty is still the rescore stage's to refuse: it is
        // read there, not here.
        if self.rescore.features.is_some() && self.rescore.features_file.is_some() {
            return Err(Invalid(
                "rescore.features and rescore.features_file are mutually exclusive; set one".into(),
            ));
        }
        if self.rescore.features.as_ref().is_some_and(Vec::is_empty) {
            return Err(Invalid(
                "rescore.features is an empty list; name at least one feature, or leave it \
                 unset to use rescore.feature_preset"
                    .into(),
            ));
        }
        if matches!(
            self.rescore.classifier,
            RescorerKind::Mokapot | RescorerKind::NnTorch
        ) && self.rescore.python.is_none()
        {
            return Err(Invalid(format!(
                "rescore.classifier={:?} requires rescore.python",
                self.rescore.classifier
            )));
        }
        if self.rescore.classifier == RescorerKind::Entrapment
            && self.rescore.entrapment_marker.is_none()
        {
            return Err(Invalid(
                "rescore.classifier=entrapment requires \
                 rescore.entrapment_marker."
                    .into(),
            ));
        }
        if self.mbr.strategy == MbrStrategy::RtTransfer {
            return Err(Invalid(format!(
                "mbr.strategy = rt_transfer was removed in {RETIRED_IN}: {MBR_TRANSFER_GONE}"
            )));
        }
        let d = MbrConfig::default();
        if self.mbr.min_anchor_runs != d.min_anchor_runs
            || self.mbr.q_transfer != d.q_transfer
            || self.mbr.consensus_corr_min != d.consensus_corr_min
            || self
                .mbr
                .python
                .as_deref()
                .is_some_and(|v| !v.eq_ignore_ascii_case("auto"))
        {
            tracing::warn!(
                "mbr.min_anchor_runs, mbr.q_transfer, mbr.consensus_corr_min and mbr.python \
                 configured the rescuable-tier transfer, removed in 0.15.0: they do nothing"
            );
        }
        if self.mbr.strategy != MbrStrategy::SecondPass
            && self.mbr.second_pass_prefilter_keep_decoys.is_some()
        {
            tracing::warn!(
                strategy = ?self.mbr.strategy,
                "mbr.second_pass_prefilter_keep_decoys is set but mbr.strategy is not \
                 second_pass: there is no second-pass rescore, and the setting has no effect"
            );
        }
        if self.mbr.strategy != MbrStrategy::SecondPass
            && self.mbr.second_pass_gate_support_min.is_some()
        {
            tracing::warn!(
                strategy = ?self.mbr.strategy,
                "mbr.second_pass_gate_support_min is set but mbr.strategy is not second_pass: \
                 there is no second-pass extraction, and the setting has no effect"
            );
        }
        if self.mbr.strategy != MbrStrategy::SecondPass && self.mbr.first_pass_flag {
            tracing::warn!(
                strategy = ?self.mbr.strategy,
                "mbr.first_pass_flag is set but mbr.strategy is not second_pass: every reported \
                 value is a first-pass value, and no flag is written"
            );
        }
        // The second pass's library is cut at `q_anchor`, and that cut is also the report's:
        // with entrapment, 113-114 of 125 reportable false library entries came back in the
        // second pass (docs/12, "Second pass").
        if self.mbr.strategy == MbrStrategy::SecondPass && self.mbr.q_anchor > 0.01 {
            tracing::warn!(
                q_anchor = self.mbr.q_anchor,
                "mbr.q_anchor above 0.01 under mbr.strategy = second_pass: the empirical library \
                 is cut at q_anchor, and nearly every false entry it admits is reported again by \
                 the second pass, so this cut sets the reported FDR rather than the 1% cut of \
                 the final rescore (docs/12, \"Second pass\")"
            );
        }
        if self.quant.fixed_window_s > 0.0 && self.quant.fixed_scan_halfwidth > 0 {
            tracing::warn!(
                fixed_window_s = self.quant.fixed_window_s,
                fixed_scan_halfwidth = self.quant.fixed_scan_halfwidth,
                "quant: both fixed-window forms are set; the seconds form wins and \
                 fixed_scan_halfwidth is ignored"
            );
        }
        if self.quant.baseline_subtract.is_on()
            && self.quant.fixed_scan_halfwidth == 0
            && self.quant.fixed_window_s == 0.0
        {
            tracing::warn!(
                "quant.baseline_subtract applies only to the fixed-window integration, \
                 which is off (fixed_scan_halfwidth = 0 and fixed_window_s = 0), so no \
                 baseline is subtracted"
            );
        }
        if self.quant.fragment_selection == FragmentSelection::CrossRun
            && self.quant.fixed_scan_halfwidth == 0
            && self.quant.fixed_window_s == 0.0
        {
            tracing::warn!(
                "quant.fragment_selection = cross_run correlates each fragment over the fixed \
                 window, which is off (fixed_scan_halfwidth = 0 and fixed_window_s = 0), so \
                 every candidate takes equal weights"
            );
        }
        // ── numeric domains (docs/29 #18) ───────────────────────────────────────
        //
        // A value outside its domain used to be accepted and then either excluded every
        // discovery (`quant.q_threshold = -0.1`), was clamped into a different analysis
        // (`rt_im_train.rt_window_multiplier = -1.0` became a one-second window), or fed a
        // training recipe a fraction above one. Each field's domain is stated here once;
        // 0 keeps its documented "off" or "no cap" meaning where a field has one.
        for (name, value) in [
            ("quant.q_threshold", self.quant.q_threshold),
            ("rescore.train_margin_frac", self.rescore.train_margin_frac),
            ("mbr.q_transfer", self.mbr.q_transfer),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(Invalid(format!(
                    "{name} must be finite and in [0, 1] (got {value})"
                )));
            }
        }
        for (name, value) in [
            ("search_seed.fdr_seed", self.search_seed.fdr_seed),
            ("rt_im_train.q_train", self.rt_im_train.q_train),
            ("rt_im_train.p_rt", self.rt_im_train.p_rt),
            ("rt_im_train.p_im", self.rt_im_train.p_im),
            ("rt_im_train.loess_span", self.rt_im_train.loess_span),
        ] {
            if !value.is_finite() || value <= 0.0 || value > 1.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and in (0, 1] (got {value})"
                )));
            }
        }
        if !self.rt_im_train.im_window_multiplier.is_finite()
            || self.rt_im_train.im_window_multiplier <= 0.0
        {
            return Err(Invalid(format!(
                "rt_im_train.im_window_multiplier must be finite and > 0 (got {})",
                self.rt_im_train.im_window_multiplier
            )));
        }
        if !self.rt_im_train.im_window_min.is_finite() || self.rt_im_train.im_window_min < 0.0 {
            return Err(Invalid(format!(
                "rt_im_train.im_window_min must be finite and >= 0 (got {})",
                self.rt_im_train.im_window_min
            )));
        }
        let f = self.rt_im_train.fallback_rt_gradient_fraction;
        if !(f.is_finite() && f > 0.0 && f <= 1.0) {
            return Err(Invalid(format!(
                "rt_im_train.fallback_rt_gradient_fraction must be finite and in (0, 1] (got \
                 {f}): it is the half-width of the fallback RT window as a fraction of the run's \
                 gradient"
            )));
        }
        let w = self.rt_im_train.fallback_im_window;
        if !(w.is_finite() && w > 0.0) {
            return Err(Invalid(format!(
                "rt_im_train.fallback_im_window must be finite and > 0 (got {w}): it is the \
                 half-width of the fallback 1/K0 window, in V s cm^-2"
            )));
        }
        if !(self.rt_im_train.im_window_sizing_q > 0.0
            && self.rt_im_train.im_window_sizing_q <= 0.5)
        {
            return Err(Invalid(format!(
                "rt_im_train.im_window_sizing_q must be in (0, 0.5] (got {}): it is the seed q \
                 up to which PSMs size the decoy-corrected 1/K0 window",
                self.rt_im_train.im_window_sizing_q
            )));
        }
        if self.search_seed.count_fragments_once
            && !matches!(self.search_seed.matcher, MatcherKind::Fragindex)
        {
            return Err(Invalid(
                "search_seed.count_fragments_once needs search_seed.matcher = fragindex: the \
                 bucketed matcher has no fragment ordinals to count a fragment once by"
                    .into(),
            ));
        }
        if !(self.search_seed.frag_tol_mad_k.is_finite() && self.search_seed.frag_tol_mad_k >= 0.0)
        {
            return Err(Invalid(format!(
                "search_seed.frag_tol_mad_k must be finite and >= 0 (got {}); 0 keeps the \
                 1.5 x p95 tolerance",
                self.search_seed.frag_tol_mad_k
            )));
        }
        if !(self.search_seed.widen_tol_factor.is_finite()
            && self.search_seed.widen_tol_factor > 1.0)
        {
            return Err(Invalid(format!(
                "search_seed.widen_tol_factor must be finite and > 1 (got {}); turn the retry \
                 off with search_seed.widen_tol_below = 0 instead",
                self.search_seed.widen_tol_factor
            )));
        }
        let s = &self.search_seed;
        if !(s.rt_prior_k.is_finite() && s.rt_prior_k > 0.0) {
            return Err(Invalid(format!(
                "search_seed.rt_prior_k must be finite and > 0 (got {})",
                s.rt_prior_k
            )));
        }
        for (key, v) in [
            ("rt_prior_lambda", s.rt_prior_lambda),
            ("rt_prior_c", s.rt_prior_c),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(Invalid(format!(
                    "search_seed.{key} must be finite and >= 0 (got {v})"
                )));
            }
        }
        if s.rt_prior_n_start < 10 {
            return Err(Invalid(format!(
                "search_seed.rt_prior_n_start must be at least 10 (got {})",
                s.rt_prior_n_start
            )));
        }
        if !(s.rt_prior_q_fit > 0.0 && s.rt_prior_q_fit <= 1.0) {
            return Err(Invalid(format!(
                "search_seed.rt_prior_q_fit must be in (0, 1] (got {})",
                s.rt_prior_q_fit
            )));
        }
        // seed-pool re-estimates every band's q over the union, so a band-local prior would
        // be thrown away there.
        if !s.rt_prior.is_off() && self.groups.window_groups > 1 {
            return Err(Invalid(
                "search_seed.rt_prior is not supported with groups.window_groups > 1: \
                 seed-pool re-estimates the bands' q over their union. Use window_groups = 1 \
                 or rt_prior = off."
                    .into(),
            ));
        }
        if !(self.rescore.shadow_im_tolerance.is_finite()
            && self.rescore.shadow_im_tolerance >= 0.0)
        {
            return Err(Invalid(format!(
                "rescore.shadow_im_tolerance must be finite and >= 0 (got {}); 0 leaves the \
                 shadow test without a 1/K0 term",
                self.rescore.shadow_im_tolerance
            )));
        }
        // A zero or negative tolerance, or an empty region, demotes nothing while the run
        // still reports the test as on.
        let r = &self.rescore;
        if r.shadow_min_shared > 0
            && !(r.shadow_ppm.is_finite()
                && r.shadow_ppm > 0.0
                && r.shadow_rt_s.is_finite()
                && r.shadow_rt_s > 0.0
                && r.shadow_region >= 1)
        {
            return Err(Invalid(format!(
                "rescore.shadow_ppm and rescore.shadow_rt_s must be finite and > 0 and \
                 rescore.shadow_region at least 1 (got {}, {} and {}); \
                 rescore.shadow_min_shared = 0 turns the shadow test off",
                r.shadow_ppm, r.shadow_rt_s, r.shadow_region
            )));
        }
        if !self.rt_im_train.window_holdout_frac.is_finite()
            || !(0.0..=0.9).contains(&self.rt_im_train.window_holdout_frac)
        {
            return Err(Invalid(format!(
                "rt_im_train.window_holdout_frac must be finite and in [0, 0.9] (got {}); 0 \
                 sizes the window in-sample",
                self.rt_im_train.window_holdout_frac
            )));
        }
        if self.rt_im_train.window_holdout_frac > 0.0 && self.rt_im_train.adaptive_rt_window {
            return Err(Invalid(
                "rt_im_train.window_holdout_frac and rt_im_train.adaptive_rt_window are \
                 mutually exclusive: the adaptive per-bin percentiles are in-sample and would \
                 silently undo the held-out sizing; disable one of them"
                    .into(),
            ));
        }
        if !(self.rt_im_train.local_window_multiplier.is_finite()
            && self.rt_im_train.local_window_multiplier > 0.0)
        {
            return Err(Invalid(format!(
                "rt_im_train.local_window_multiplier must be a positive number, got {}",
                self.rt_im_train.local_window_multiplier
            )));
        }
        for (name, value) in [
            (
                "rt_im_train.rt_window_multiplier",
                self.rt_im_train.rt_window_multiplier,
            ),
            (
                "rt_im_train.fallback_rt_window_s",
                self.rt_im_train.fallback_rt_window_s,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and > 0 (got {value}); a non-positive value was \
                     previously clamped into a one-second window instead of being rejected"
                )));
            }
        }
        for (name, value) in [
            ("extract.apex_rt_prior_s", self.extract.apex_rt_prior_s),
            (
                "rt_im_train.rt_window_min_s",
                self.rt_im_train.rt_window_min_s,
            ),
            (
                "extract.apex_gaussian_sigma_scans",
                self.extract.apex_gaussian_sigma_scans,
            ),
            (
                "extract.max_footprint_gib",
                self.extract.max_footprint_gib.unwrap_or(0.0),
            ),
            (
                "extract.hit_budget_gib",
                self.extract.hit_budget_gib.unwrap_or(0.0),
            ),
            ("rescore.train_neg_ratio", self.rescore.train_neg_ratio),
            ("rescore.train_subsample", self.rescore.train_subsample),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and >= 0 (got {value}); 0 keeps its documented \
                     meaning (off, or no cap)"
                )));
            }
        }
        if self.digest.cleavage_rule.is_some() && self.digest.enzyme != Enzyme::Custom {
            return Err(Invalid(format!(
                "digest.cleavage_rule is set but digest.enzyme = \"{}\"; set digest.enzyme = \
                 \"custom\" to use the rule, or remove it",
                self.digest.enzyme.name()
            )));
        }
        if self.digest.rule().map_err(Invalid)?.is_non_specific() && self.digest.semi_specific {
            return Err(Invalid(
                "digest.semi_specific is set with a rule that cuts every bond, which is already \
                 non-specific; remove one of the two"
                    .to_string(),
            ));
        }
        if self.digest.min_len == 0 || self.digest.min_len > self.digest.max_len {
            return Err(Invalid(format!(
                "digest.min_len must be >= 1 and <= digest.max_len (got {} and {})",
                self.digest.min_len, self.digest.max_len
            )));
        }
        // A collision energy outside this range is a unit mistake -- an absolute energy
        // in eV, or a fraction -- rather than an unusual setting, and the model would
        // silently predict from it.
        if !(self.predict_frag.peptdeep_nce.is_finite()
            && self.predict_frag.peptdeep_nce > 0.0
            && self.predict_frag.peptdeep_nce <= 100.0)
        {
            return Err(Invalid(format!(
                "predict_frag.peptdeep_nce must be a normalised collision energy in \
                 (0, 100]; got {}. A value outside that range is usually an absolute \
                 energy in eV rather than an NCE.",
                self.predict_frag.peptdeep_nce
            )));
        }
        if self.predict_frag.peptdeep_model.trim().is_empty()
            || self.predict_frag.peptdeep_instrument.trim().is_empty()
        {
            return Err(Invalid(
                "predict_frag.peptdeep_model and predict_frag.peptdeep_instrument must \
                 not be empty; the worker checks both against the installed \
                 AlphaPeptDeep's own vocabulary"
                    .into(),
            ));
        }
        if let Some(problem) = self.peptidoforms.terminal_rule_problem() {
            return Err(Invalid(problem));
        }
        if self.peptidoforms.charge_min < 1
            || self.peptidoforms.charge_min > self.peptidoforms.charge_max
        {
            return Err(Invalid(format!(
                "peptidoforms.charge_min must be >= 1 and <= peptidoforms.charge_max (got {} \
                 and {})",
                self.peptidoforms.charge_min, self.peptidoforms.charge_max
            )));
        }
        for (what, lo, hi) in [
            (
                "peptidoforms.precursor_mz",
                self.peptidoforms.precursor_mz_min,
                self.peptidoforms.precursor_mz_max,
            ),
            (
                "predict_frag.fragment_mz",
                self.predict_frag.fragment_mz_min,
                self.predict_frag.fragment_mz_max,
            ),
        ] {
            check_mz_limits(what, lo, hi).map_err(Invalid)?;
        }
        for (name, value) in [
            (
                "predict_frag.top_n_fragments",
                self.predict_frag.top_n_fragments,
            ),
            (
                "search_seed.min_matched_peaks",
                self.search_seed.min_matched_peaks,
            ),
            ("search_seed.report_psms", self.search_seed.report_psms),
            (
                "extract.presence_min_fragments",
                self.extract.presence_min_fragments,
            ),
            (
                "convert.parallel_conversions",
                self.convert.parallel_conversions,
            ),
            ("rescore.seeds", self.rescore.seeds),
            ("groups.window_groups", self.groups.window_groups),
            ("groups.parallel", self.groups.parallel),
        ] {
            if value == 0 {
                return Err(Invalid(format!("{name} must be >= 1")));
            }
        }
        if self.predict_frag.charge2_from_precursor_charge < 1 {
            return Err(Invalid(
                "predict_frag.charge2_from_precursor_charge must be >= 1".into(),
            ));
        }
        let cv = &self.convert;
        let frac = |v: f64| (0.0..1.0).contains(&v);
        let width = |v: f64| v.is_finite() && v >= 0.0;
        if !(cv.tdf_mz_ppm.is_finite() && cv.tdf_mz_ppm > 0.0) {
            return Err(Invalid("convert.tdf_mz_ppm must be finite and > 0".into()));
        }
        // What each key of the ZT Scan analysis reads (`validate_ztscan`), checked again
        // once `"auto"` is resolved.
        self.validate_ztscan()?;
        if self.rescore.shadow_q1.on() && self.rescore.shadow_min_shared == 0 {
            return Err(Invalid(
                "rescore.shadow_q1 is a term of the shadow test, which \
                 rescore.shadow_min_shared = 0 turns off"
                    .into(),
            ));
        }
        if let Some(h) = cv.isolation_half_width {
            if !(h.is_finite() && h > 0.0) {
                return Err(Invalid(format!(
                    "convert.isolation_half_width must be finite and > 0 (got {h}): it is \
                     half the quadrupole isolation window in m/z, for example 1.9 for the \
                     3.8 m/z Q1 window of a ZT Scan DIA method"
                )));
            }
        }
        if !(frac(cv.tdf_mz_valley)
            && frac(cv.tdf_im_valley)
            && width(cv.tdf_mz_smooth_ppm)
            && width(cv.tdf_im_smooth_scans))
        {
            return Err(Invalid(
                "convert.tdf_mz_valley and convert.tdf_im_valley must be in [0, 1) (0 disables \
                 the valley split), and convert.tdf_mz_smooth_ppm and \
                 convert.tdf_im_smooth_scans finite and >= 0."
                    .into(),
            ));
        }
        if self
            .rt_im_train
            .anchor_q_ladder
            .iter()
            .any(|q| !(q.is_finite() && *q > 0.0 && *q <= 1.0))
        {
            return Err(Invalid(
                "rt_im_train.anchor_q_ladder entries must lie in (0, 1]".into(),
            ));
        }
        if self.rt_im_train.min_seed_for_calibration < 2 {
            return Err(Invalid(
                "rt_im_train.min_seed_for_calibration must be >= 2; a calibration needs at \
                 least two anchors"
                    .into(),
            ));
        }
        if self
            .rt_im_train
            .multihead_calibration
            .is_some_and(|n| n > 0)
            && self.rt_im_train.finetune_deeplc
        {
            return Err(Invalid(
                "rt_im_train.multihead_calibration and rt_im_train.finetune_deeplc are \
                 alternatives: both adapt the retention-time model to the same run against \
                 the same confident seed PSMs, at the same point in the chain. Choose one. \
                 (Leaving multihead_calibration unset keeps the fine-tune; only asking for \
                 both explicitly is a conflict.)"
                    .into(),
            ));
        }
        // `multihead_anchors = search` refits the multi-head calibration, so it needs one
        // that can run. The automatic case without an interpreter is a warning at run time,
        // like the multi-head default itself; these three are contradictions in the file.
        // `auto` is `seed` wherever these apply, so it is never refused.
        if self.rt_im_train.multihead_anchors == MultiheadAnchors::Search {
            if self.rt_im_train.finetune_deeplc {
                return Err(Invalid(
                    "rt_im_train.multihead_anchors = search refits the multi-head calibration \
                     on a bootstrap search, and rt_im_train.finetune_deeplc replaces that \
                     calibration with a fine-tune. Choose one."
                        .into(),
                ));
            }
            if self.rt_im_train.multihead_calibration == Some(0) {
                return Err(Invalid(
                    "rt_im_train.multihead_anchors = search refits the multi-head calibration, \
                     and rt_im_train.multihead_calibration = 0 turns it off. Leave \
                     multihead_calibration unset (automatic) or give a head count."
                        .into(),
                ));
            }
            if self.groups.window_groups > 1 {
                return Err(Invalid(
                    "rt_im_train.multihead_anchors = search is not supported with \
                     groups.window_groups > 1: a grouped run calibrates per band and has no \
                     single-run search to take anchors from. Use multihead_anchors = seed \
                     or window_groups = 1."
                        .into(),
                ));
            }
        }
        // The Q1 calibration runs in the chain of an ungrouped run (`stages::chain`), which a
        // grouped run does not use.
        if self.rt_im_train.q1_calibrate.on() && self.groups.window_groups > 1 {
            return Err(Invalid(
                "rt_im_train.q1_calibrate is not supported with groups.window_groups > 1: it \
                 calibrates the Q1 sweep of an ungrouped run. Use window_groups = 1."
                    .into(),
            ));
        }
        // The multi-head ridge and the base-model re-prediction are deterministic in the
        // anchors, so every band gets the same model; a fine-tune trained per band would give
        // each band a different one, at the training cost once per band. Refused at load, not
        // after the library build and the conversion.
        if self.rt_im_train.finetune_deeplc && self.groups.window_groups > 1 {
            return Err(Invalid(
                "rt_im_train.finetune_deeplc is not supported with groups.window_groups > 1: the \
                 fine-tune would be trained separately in every group (non-deterministic, and \
                 the training cost once per group). Fine-tune the library once beforehand and \
                 search the fine-tuned table, or leave the default multi-head calibration on."
                    .into(),
            ));
        }

        // `finetune_batch = 0` is the documented automatic batch size (see the field), so
        // only the epoch count has a lower bound. Rejecting the zero batch made simply
        // enabling the fine-tune invalid with its own defaults (docs/30 R1).
        if self.rt_im_train.finetune_deeplc && self.rt_im_train.finetune_epochs == 0 {
            return Err(Invalid(
                "rt_im_train.finetune_epochs must be >= 1 when finetune_deeplc is on".into(),
            ));
        }

        // The remaining active numeric fields, by their documented domains (docs/30 R5):
        // fractions and q-values inside their unit interval, correlations and percentiles
        // inside theirs, tolerances and widths positive, counts at least one where zero
        // has no documented meaning. Every default sits inside its domain, which the
        // `Config::default().validate()` assertion in the tests keeps true.
        for (name, value) in [
            (
                "extract.min_matched_fraction",
                self.extract.min_matched_fraction,
            ),
            (
                "extract.alt_peak_min_area_frac",
                self.extract.alt_peak_min_area_frac,
            ),
            (
                "extract.gate_coelution_min",
                self.extract.gate_coelution_min,
            ),
            ("mbr.consensus_corr_min", self.mbr.consensus_corr_min),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(Invalid(format!(
                    "{name} must be finite and in [0, 1] (got {value})"
                )));
            }
        }
        for (name, value) in [
            ("mbr.q_anchor", self.mbr.q_anchor),
            ("quant.reliable_q", self.quant.reliable_q),
            ("quant.peak_fraction", self.quant.peak_fraction),
            (
                "features.bound_peak_fraction",
                self.features.bound_peak_fraction,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 || value > 1.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and in (0, 1] (got {value})"
                )));
            }
        }
        if !self.features.coelution_corr_threshold.is_finite()
            || !(-1.0..=1.0).contains(&self.features.coelution_corr_threshold)
        {
            return Err(Invalid(format!(
                "features.coelution_corr_threshold is a correlation and must be in [-1, 1] \
                 (got {})",
                self.features.coelution_corr_threshold
            )));
        }
        for (name, value) in [
            (
                "extract.claim_cues.mz_close_sigma_ppm",
                self.extract.claim_cues.mz_close_sigma_ppm,
            ),
            (
                "extract.claim_cues.rt_prior_tau_s",
                self.extract.claim_cues.rt_prior_tau_s,
            ),
            ("extract.peak_claim_margin", self.extract.peak_claim_margin),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and > 0 (got {value})"
                )));
            }
        }
        {
            let p = &self.prescreen;
            let target = p.effective_target();
            if !target.is_finite() || target <= 0.0 || target >= 1.0 {
                return Err(Invalid(format!(
                    "prescreen.target must be in (0, 1) (got {target}); it is the share of the \
                     calibration scores rejected"
                )));
            }
            for (name, value) in [
                ("prescreen.frag_tol_da", p.frag_tol_da),
                ("prescreen.low_mz_weight", p.low_mz_weight),
            ] {
                if !value.is_finite() || value <= 0.0 {
                    return Err(Invalid(format!(
                        "{name} must be finite and > 0 (got {value})"
                    )));
                }
            }
            for (name, value) in [
                ("prescreen.low_mz_threshold", p.low_mz_threshold),
                ("prescreen.rt_slack_s", p.rt_slack_s),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(Invalid(format!(
                        "{name} must be finite and >= 0 (got {value})"
                    )));
                }
            }
            if p.enabled && self.groups.window_groups > 1 {
                return Err(Invalid(
                    "prescreen.enabled is not supported with groups.window_groups > 1 yet; run \
                     `mumdia prescreen` per band or disable one of the two"
                        .into(),
                ));
            }
            for (name, value) in [
                ("prescreen.crowding_exponent", p.crowding_exponent),
                ("prescreen.repeat_bonus", p.repeat_bonus),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(Invalid(format!(
                        "{name} must be finite and >= 0 (got {value})"
                    )));
                }
            }
            let tol = p.tags.edge_tol_da;
            if !tol.is_finite() || tol <= 0.0 {
                return Err(Invalid(format!(
                    "prescreen.tags.edge_tol_da must be finite and > 0 (got {tol})"
                )));
            }
            if !(1..=2).contains(&p.tags.max_charge) {
                return Err(Invalid(format!(
                    "prescreen.tags.max_charge must be 1 or 2 (got {}); a tag key holds \
                     fragment charges 1-2",
                    p.tags.max_charge
                )));
            }
            if p.max_frag_charge < 1 {
                return Err(Invalid(format!(
                    "prescreen.max_frag_charge must be >= 1 (got {})",
                    p.max_frag_charge
                )));
            }
            if p.scope == PrescreenScope::Modified && p.scope_mods.is_empty() {
                return Err(Invalid(
                    "prescreen.scope = \"modified\" needs prescreen.scope_mods (e.g. \
                     [\"M:Oxidation\"])"
                        .into(),
                ));
            }
            for m in &p.scope_mods {
                let ok = m
                    .split_once(':')
                    .map(|(r, n)| {
                        !n.is_empty()
                            && (r == "n"
                                || r == "c"
                                || (r.len() == 1 && r.as_bytes()[0].is_ascii_uppercase()))
                    })
                    .unwrap_or(false);
                if !ok {
                    return Err(Invalid(format!(
                        "prescreen.scope_mods entry {m:?} must be RESIDUE:UniModName, e.g. \
                         M:Oxidation (n/c for the termini)"
                    )));
                }
            }
            for m in &p.tags.extra_mods {
                let ok = m.split_once(':').is_some_and(|(r, n)| {
                    !n.is_empty() && r.len() == 1 && r.as_bytes()[0].is_ascii_uppercase()
                });
                if !ok {
                    return Err(Invalid(format!(
                        "prescreen.tags.extra_mods entry {m:?} must be RESIDUE:UniModName, e.g. \
                         M:Oxidation"
                    )));
                }
            }
        }
        for (name, value) in [
            ("prescan.rt_slack_s", self.prescan.rt_slack_s),
            ("extract.demix_lambda", self.extract.demix_lambda),
            (
                "extract.alt_peak_min_separation_s",
                self.extract.alt_peak_min_separation_s,
            ),
            ("compete.margin", self.compete.margin),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(Invalid(format!(
                    "{name} must be finite and >= 0 (got {value}); 0 keeps its documented \
                     meaning"
                )));
            }
        }
        for (name, value) in [
            ("mbr.min_anchor_runs", self.mbr.min_anchor_runs),
            ("quant.top_n_fragments", self.quant.top_n_fragments),
            ("quant.top_n_peptides", self.quant.top_n_peptides),
            (
                "quant.baseline_flank_scans",
                self.quant.baseline_flank_scans,
            ),
            (
                "extract.demix_max_candidates",
                self.extract.demix_max_candidates,
            ),
            ("extract.demix_scan_stride", self.extract.demix_scan_stride),
            ("extract.promote_top_peaks", self.extract.promote_top_peaks),
            (
                "rt_im_train.adaptive_rt_bins",
                self.rt_im_train.adaptive_rt_bins,
            ),
        ] {
            if value == 0 {
                return Err(Invalid(format!("{name} must be >= 1")));
            }
        }
        if self.extract.promote_top_peaks > self.extract.retain_top_peaks {
            return Err(Invalid(format!(
                "extract.promote_top_peaks ({}) must be <= extract.retain_top_peaks ({})",
                self.extract.promote_top_peaks, self.extract.retain_top_peaks
            )));
        }
        // The contested features take the two-pass path, which applies only the co-elution
        // claims: it would return every claimant's full peak without a word.
        if self.extract.emit_contested_features
            && matches!(
                self.extract.peak_claim,
                PeakClaim::WinnerPredictedIntensity | PeakClaim::Proportional
            )
        {
            return Err(Invalid(
                "extract.emit_contested_features applies only none or a coelution_* \
                 extract.peak_claim; with winner_predicted_intensity or proportional every \
                 claimant would keep the full peak"
                    .into(),
            ));
        }
        if !self.extract.bucket_size.is_power_of_two() {
            return Err(Invalid(format!(
                "extract.bucket_size must be a power of two (got {})",
                self.extract.bucket_size
            )));
        }
        self.validate_retrace()?;
        self.validate_localise()?;
        Ok(())
    }

    /// The refusals of the `localise` section (docs/36_ptm_localisation.md).
    fn validate_localise(&self) -> Result<(), crate::error::ConfigError> {
        use crate::error::ConfigError::Invalid;
        let l = &self.localise;
        if l.mods.is_empty() {
            return Err(Invalid(
                "localise.mods must name at least one modification".into(),
            ));
        }
        for m in &l.mods {
            if crate::mass::unimod_mass(m).is_none() {
                return Err(Invalid(format!(
                    "localise.mods: unknown modification '{m}' (use a catalogue name, such \
                     as \"Phospho\")"
                )));
            }
        }
        if !(l.threshold > 0.0 && l.threshold <= 1.0) {
            return Err(Invalid(format!(
                "localise.threshold must be in (0, 1] (got {})",
                l.threshold
            )));
        }
        if !(l.q_max > 0.0 && l.q_max <= 1.0) {
            return Err(Invalid(format!(
                "localise.q_max must be in (0, 1] (got {})",
                l.q_max
            )));
        }
        if l.max_hypotheses < 2 {
            return Err(Invalid(format!(
                "localise.max_hypotheses must be >= 2 (got {})",
                l.max_hypotheses
            )));
        }
        for (v, key) in [
            (l.peak_rt_tol_s, "localise.peak_rt_tol_s"),
            (l.im_half_width, "localise.im_half_width"),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(Invalid(format!("{key} must be finite and > 0 (got {v})")));
            }
        }
        for (v, key) in [
            (l.temperature, "localise.temperature"),
            (l.experiment_temperature, "localise.experiment_temperature"),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(Invalid(format!(
                    "{key} must be \"auto\" (0) or finite and > 0 (got {v})"
                )));
            }
        }
        if !(l.peak_valley_ratio.is_finite() && (0.0..1.0).contains(&l.peak_valley_ratio)) {
            return Err(Invalid(format!(
                "localise.peak_valley_ratio must be in [0, 1) (got {})",
                l.peak_valley_ratio
            )));
        }
        if !(l.prior_strength.is_finite() && l.prior_strength > 0.0) {
            return Err(Invalid(format!(
                "localise.prior_strength must be finite and > 0 (got {})",
                l.prior_strength
            )));
        }
        let d = l.decoy_residue.as_bytes();
        if !(d.is_empty()
            || (d.len() == 1
                && d[0].is_ascii_uppercase()
                && crate::constants::is_standard_residue(d[0])))
        {
            return Err(Invalid(format!(
                "localise.decoy_residue must be one standard residue letter or \"\" (got \
                 '{}')",
                l.decoy_residue
            )));
        }
        for v in &self.peptidoforms.variable_mods {
            if l.mods.contains(&v.name) && l.decoy_residue.starts_with(v.residue) {
                return Err(Invalid(format!(
                    "localise.decoy_residue '{}' is searched with {} \
                     (peptidoforms.variable_mods), so it cannot be the decoy residue",
                    l.decoy_residue, v.name
                )));
            }
        }
        Ok(())
    }

    /// What each key of the ZT Scan analysis reads, as [`Config::validate`] checks it: a key
    /// that is on needs the keys it reads, and `retrace.q1_repick_peaks` the re-pick. An
    /// unresolved `"auto"` passes (it may resolve on), so these are checked again once
    /// [`Config::resolve_ztscan`] or [`Config::resolve_ztscan_off`] has resolved it, without
    /// the rest of the validation, which a standalone stage's configuration (its interpreters
    /// resolved best effort) need not pass.
    pub fn validate_ztscan(&self) -> Result<(), crate::error::ConfigError> {
        use crate::error::ConfigError::Invalid;
        let (ex, f) = (&self.extract, &self.features);
        let calibrated = !self.rt_im_train.q1_calibrate.is_off();
        if ex.q1_fragments.on() && !calibrated {
            return Err(Invalid(
                "extract.q1_fragments decides with the calibrated Q1 window and the \
                 tolerances rt_im_train.q1_calibrate learns from the seed; set it as well"
                    .into(),
            ));
        }
        let decided = !ex.q1_fragments.is_off();
        if f.q1_fragment_features.on() && !decided {
            return Err(Invalid(
                "features.q1_fragment_features reads the per-fragment Q1 decision columns \
                 that extract.q1_fragments writes; set it as well"
                    .into(),
            ));
        }
        for (on, key) in [
            (f.q1_precursor, "features.q1_precursor"),
            (f.q1_multiscale, "features.q1_multiscale"),
            (f.q1_deconvolved, "features.q1_deconvolved"),
        ] {
            if on.on() && !decided {
                return Err(Invalid(format!(
                    "{key} is computed on the RT x step patch and the decision of \
                     extract.q1_fragments; set it as well"
                )));
            }
        }
        if ex.q1_traces.on() && !decided {
            return Err(Invalid(
                "extract.q1_traces collapses each cycle's steps with the calibrated Q1 model of \
                 extract.q1_fragments; set it as well"
                    .into(),
            ));
        }
        if f.q1_consistency.on() && !decided {
            return Err(Invalid(
                "features.q1_consistency reads the per-fragment Q1 decision columns that \
                 extract.q1_fragments writes; set it as well"
                    .into(),
            ));
        }
        if self.rescore.shadow_q1.on() && !decided {
            return Err(Invalid(
                "rescore.shadow_q1 reads the per-fragment Q1 decisions that \
                 extract.q1_fragments writes; set it as well"
                    .into(),
            ));
        }
        if self.retrace.q1_repick.on() && !decided {
            return Err(Invalid(
                "retrace.q1_repick re-chooses the apex on the per-fragment Q1 decisions \
                 that extract.q1_fragments makes; set it as well"
                    .into(),
            ));
        }
        if self.retrace.q1_repick.is_off() && self.retrace.q1_repick_peaks != Q1_REPICK_PEAKS {
            return Err(Invalid(
                "retrace.q1_repick_peaks sets how many peaks retrace.q1_repick compares; set \
                 retrace.q1_repick as well"
                    .into(),
            ));
        }
        if self.quant.q1_fragments && !decided {
            return Err(Invalid(
                "quant.q1_fragments quantifies from the per-fragment Q1 decisions that \
                 extract.q1_fragments writes; set it as well"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The refusals of the `retrace` section (docs/35_diapasef.md section 6). Whether the
    /// input is a diaPASEF `.d` is a property of the run, not of the configuration, so that
    /// one is checked where the run's spectra are known (`retrace::raw_input`).
    fn validate_retrace(&self) -> Result<(), crate::error::ConfigError> {
        use crate::error::ConfigError::Invalid;
        let r = &self.retrace;
        if !(r.im_half_width.is_finite() && r.im_half_width > 0.0) {
            return Err(Invalid(format!(
                "retrace.im_half_width must be finite and > 0 (got {})",
                r.im_half_width
            )));
        }
        if r.q1_repick.on() {
            if self.extract.promote_top_peaks > 1 {
                return Err(Invalid(format!(
                    "retrace.q1_repick moves the selected apex (peak_rank 0), so it cannot be \
                     combined with extract.promote_top_peaks = {}; set promote_top_peaks = 1",
                    self.extract.promote_top_peaks
                )));
            }
            if self.extract.apex_refine_intensity || r.repick {
                return Err(Invalid(
                    "retrace.q1_repick, retrace.repick and extract.apex_refine_intensity each \
                     re-choose the apex; enable one of them"
                        .into(),
                ));
            }
        }
        if !r.enabled {
            if r.repick {
                return Err(Invalid(
                    "retrace.repick needs retrace.enabled: it works on the raw events the \
                     retrace stage reads"
                        .into(),
                ));
            }
            return Ok(());
        }
        if self.groups.window_groups > 1 {
            return Err(Invalid(
                "retrace.enabled is not supported with groups.window_groups > 1: the bands' \
                 chromatograms are not retraced"
                    .into(),
            ));
        }
        if self.extract.promote_top_peaks > 1 {
            return Err(Invalid(format!(
                "retrace.enabled refreshes the apex scalars of each candidate's selected apex \
                 (peak_rank 0), so it cannot be combined with extract.promote_top_peaks = {} \
                 (scored alternative peaks); set promote_top_peaks = 1",
                self.extract.promote_top_peaks
            )));
        }
        if r.repick {
            if self.extract.retain_top_peaks < 2 {
                return Err(Invalid(format!(
                    "retrace.repick chooses among extract's apex and the peaks of the \
                     extract.retain_top_peaks sidecar, so it needs retain_top_peaks >= 2 (got \
                     {}); 5 is the measured setting",
                    self.extract.retain_top_peaks
                )));
            }
            if self.extract.apex_refine_intensity {
                return Err(Invalid(
                    "retrace.repick and extract.apex_refine_intensity both re-choose the apex; \
                     enable one of them"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Apply a named tuning profile on top of the current config. `dia` is the
    /// validated DIA preset (Extended features + rolling-window apex + RT prior);
    /// the other extraction defaults (emit_window_grid, reverse decoys,
    /// gate_min_score) remain conservative baselines. Lets one command reach a
    /// respectable result without hand-authoring the full config JSON.
    pub fn apply_profile(&mut self, name: &str) -> Result<(), crate::error::ConfigError> {
        match name {
            "dia" => {
                self.features.set = FeatureSet::Extended;
                // Chosen per run from the instrument: 5, as this profile always set,
                // except on an Orbitrap Astral.
                self.extract.apex_count_window = 0; // APEX_COUNT_WINDOW_AUTO
                self.extract.apex_rt_prior_s = 120.0;
            }
            other => {
                return Err(crate::error::ConfigError::Invalid(format!(
                    "unknown --profile '{other}' (known profiles: dia)"
                )));
            }
        }
        Ok(())
    }

    /// The rescore configuration of the second pass: `rescore`, with
    /// `mbr.second_pass_prefilter_keep_decoys` as its prefilter when that is set.
    pub fn second_pass_rescore(&self) -> std::borrow::Cow<'_, RescoreConfig> {
        match self.mbr.second_pass_prefilter_keep_decoys {
            Some(keep) if keep != self.rescore.prefilter_keep_decoys => {
                let mut r = self.rescore.clone();
                r.prefilter_keep_decoys = keep;
                std::borrow::Cow::Owned(r)
            }
            _ => std::borrow::Cow::Borrowed(&self.rescore),
        }
    }

    /// The extraction configuration of the second pass: `extract`, with
    /// `mbr.second_pass_gate_support_min` as its support gate when that is set, and unset
    /// no support gate when a run of the experiment carries 1/K0 (`has_im`; the diaPASEF
    /// default). Without 1/K0 and unset, the second pass keeps `extract.gate_support_min`.
    pub fn apply_second_pass_extract(&mut self, has_im: bool) {
        match self.mbr.second_pass_gate_support_min {
            Some(v) => self.extract.gate_support_min = Some(v),
            None if has_im => self.extract.gate_support_min = Some(0.0),
            None => {}
        }
    }

    /// Canonical JSON of the fully-resolved config, for hashing into the
    /// manifest (docs/02_config_and_data_model.md).
    pub fn canonical_json(&self) -> String {
        // The run conditions change a value only under `normalisation_scope = condition`;
        // under any other scope they are left out, so the hash does not depend on them.
        if !self.experiment.conditions.is_empty()
            && self.quant.normalisation_scope != NormalisationScope::Condition
        {
            let mut c = self.clone();
            c.experiment.conditions.clear();
            return serde_json::to_string(&c).expect("config serializes");
        }
        serde_json::to_string(self).expect("config serializes")
    }
}

/// The release that removed the entries of [`RETIRED`].
const RETIRED_IN: &str = "0.15.0";

/// Why the experimental prescreen components went (group F).
const PRESCREEN_PART_GONE: &str = "an experimental prescreen component that measured no gain over the plain fragment-rarity score (docs/34 section 5)";

/// Why `mbr.strategy = rt_transfer` (and its aliases `empirical_library` and `full`) went.
const MBR_TRANSFER_GONE: &str = "mbr.strategy = second_pass, the default, replaces it; the transfers measured 2.3-2.7% entrapment FDP at a 1% cut (docs/12, \"Second pass\")";

/// What [`RETIRED`] removed at a path.
enum Gone {
    /// The key, whose default was this JSON. That value is dropped; any other is refused.
    Key(&'static str),
    /// This JSON value of a key that stays: refused.
    Value(&'static str),
    /// A section whose every key is a `Key` entry listed before it: dropped once empty.
    Section,
}

/// A removed configuration key, value or section, and why it went.
struct Retired {
    /// Dotted path of the key.
    path: &'static str,
    gone: Gone,
    /// Why it went, for the refusal.
    why: &'static str,
}

/// Keys and values removed because they measured neutral or worse, or did nothing. An old
/// configuration, saved desktop setup or manifest (every manifest records every key) that sets
/// a removed key at its old default still loads: [`strip_retired`] drops the key, which then
/// changes nothing. Any other value, and every removed value of a kept key, is refused with
/// the release and the reason.
const RETIRED: &[Retired] = &[
    // Entries are grouped by the change that removed them, one blank line between groups.
    Retired {
        path: "features.prec_tol_ppm",
        gone: Gone::Key("20.0"),
        why: "it was never read; extract.prec_tol_ppm sets the precursor tolerance",
    },
    // A: Q1 and MS1 families, hard Q1 counts, Q1 sweep, extract arms
    Retired {
        path: "extract.q1_cycles",
        gone: Gone::Key("false"),
        why: "summing the Q1 bins of a cycle lost 11-14% of precursors (docs/09_extract.md section 10)",
    },
    Retired {
        path: "extract.q1_profile",
        gone: Gone::Key("false"),
        why: "the Q1-profile evidence measured inside seed noise (docs/09_extract.md section 10)",
    },
    Retired {
        path: "extract.q1_gate_max_offset",
        gone: Gone::Key("null"),
        why: "the Q1-profile gate was not useful at any threshold measured (docs/09_extract.md section 10)",
    },
    Retired {
        path: "features.q1_features",
        gone: Gone::Key("false"),
        why: "the Q1-profile family measured inside seed noise (docs/09_extract.md section 10)",
    },
    Retired {
        path: "features.ms1_envelope",
        gone: Gone::Key("false"),
        why: "the MS1 isotope-envelope family measured inside seed noise (docs/10_features.md, ms1_envelope)",
    },
    Retired {
        path: "features.q1_separable",
        gone: Gone::Key("false"),
        why: "the separable Q1 model measured inside the seed spread (docs/37_ztscan.md section 15)",
    },
    Retired {
        path: "extract.q1_deconvolved",
        gone: Gone::Key("false"),
        why: "counting only Q1-consistent peaks lost 25.6% of precursors (docs/37_ztscan.md section 10.3)",
    },
    Retired {
        path: "search_seed.q1_deconvolved",
        gone: Gone::Key("false"),
        why: "counting only Q1-consistent peaks in the seed lost 2.5% of precursors (docs/37_ztscan.md section 10.3)",
    },
    Retired {
        path: "extract.apex_evidence_rank",
        gone: Gone::Value("false"),
        why: "the legacy signature-intensity apex fell back to the lowest-RT scan and measured 1.0% fewer peptides on HYE for 27.6% more candidates (bench/README.md)",
    },

    // B: quantification options
    Retired {
        path: "quant.peak_window_mode",
        gone: Gone::Value("\"consensus\""),
        why: "under the default fixed window it changed no quantity, and it refined only the \
              walked window, which measured worse than the fixed window (docs/12, quantification \
              phase 2)",
    },
    Retired {
        path: "quant.q1_step_weights",
        gone: Gone::Key("\"transmission\""),
        why: "uniform step weights measured the same replicate CV as the transmission, 0.120 \
              (docs/12, \"Quantification from the fragments that belong\")",
    },
    Retired {
        path: "quant.q1_integration",
        gone: Gone::Key("\"trapezoid\""),
        why: "the elution fit measured a worse replicate CV than the trapezoid, 0.133 against \
              0.120 (docs/12, \"Quantification from the fragments that belong\")",
    },

    // C: bound_from_confident, per-group calibration
    Retired {
        path: "features.bound_from_confident",
        gone: Gone::Key("false"),
        why: "one elution half-width learned from the confident anchors measured 2.20% fewer peptides than per-candidate bounds and cut 20-26% of peaks short (docs/10, elution-peak bounds)",
    },
    Retired {
        path: "features.bound_confident_pct",
        gone: Gone::Key("50.0"),
        why: "it only set the percentile of features.bound_from_confident, which was removed",
    },
    Retired {
        path: "groups.calibration",
        gone: Gone::Value("\"per_group\""),
        why: "calibrating each band on its own seed was kept only for comparison, and bands without anchors stopped the run (docs/33_window_groups.md section 4)",
    },
    Retired {
        path: "groups.rt_adaptation",
        gone: Gone::Value("\"per_band\""),
        why: "one sidecar per band measured slower than once_per_run with the same peptides (docs/33_window_groups.md section 4b)",
    },

    // D: MS1 surface, never-read keys and refused choices
    Retired {
        path: "extract.ms1_calibrate",
        gone: Gone::Value("\"surface\""),
        why: "the MS1 error surface measured inside seed noise on one acquisition \
              (docs/09_extract.md, \"MS1 mass calibration\")",
    },
    Retired {
        path: "extract.prec_tol_auto",
        gone: Gone::Key("false"),
        why: "the MS1 tolerance from the anchors' residuals measured inside seed noise on one \
              acquisition (docs/09_extract.md, \"MS1 mass calibration\")",
    },
    Retired {
        path: "mbr.rt_window_s",
        gone: Gone::Key("20.0"),
        why: "no stage read it",
    },
    Retired {
        path: "mbr.decoy_transfer",
        gone: Gone::Key("\"permuted_rt\""),
        why: "no stage read it",
    },
    Retired {
        path: "mbr.requant_all",
        gone: Gone::Key("false"),
        why: "no stage read it",
    },
    Retired {
        path: "rescore.percolator_bin",
        gone: Gone::Key("null"),
        why: "no stage launched it; rescore.classifier = mokapot or nn_torch is the external \
              classifier",
    },
    Retired {
        path: "retrace.apex_features",
        gone: Gone::Key("false"),
        why: "the apex 1/K0 agreement added peptides at about 2.7% FDP (docs/35_diapasef.md \
              section 6)",
    },
    Retired {
        path: "localise.neutral_loss",
        gone: Gone::Key("false"),
        why: "neutral-loss ions localised no more peaks at a given false localisation rate \
              (docs/36_ptm_localisation.md section 7)",
    },

    // E: rt_transfer MBR tier
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"rt_transfer\""),
        why: MBR_TRANSFER_GONE,
    },
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"empirical_library\""),
        why: MBR_TRANSFER_GONE,
    },
    Retired {
        path: "mbr.strategy",
        gone: Gone::Value("\"full\""),
        why: MBR_TRANSFER_GONE,
    },

    // F: prescreen components
    Retired {
        path: "prescreen.top_peaks",
        gone: Gone::Key("0"),
        why: "a comparison setting; the 300-peak cap kept fewer references than the uncapped default (docs/34 section 5)",
    },
    Retired {
        path: "prescreen.retrieval",
        gone: Gone::Key("\"all\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.rescue",
        gone: Gone::Key("true"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.delayed_modforms",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.gap_edges",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.rms_sigma_da",
        gone: Gone::Key("0.003"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.positioned",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tags.positioned_residues",
        gone: Gone::Key("3"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.complement_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.tag_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.fasta_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.flank_bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.enabled",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.sample_spectra",
        gone: Gone::Key("512"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1_rt_s",
        gone: Gone::Key("2.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.ms1_ppm",
        gone: Gone::Key("10.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.require_ms1",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses.bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.mass_hypotheses",
        gone: Gone::Section,
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.enabled",
        gone: Gone::Key("false"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.scans",
        gone: Gone::Key("7"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.cluster_da",
        gone: Gone::Key("0.01"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.min_detections",
        gone: Gone::Key("2"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.pooling",
        gone: Gone::Key("\"merged\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.score",
        gone: Gone::Key("\"tag_coherence\""),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.min_quality",
        gone: Gone::Key("0.6"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace.bonus",
        gone: Gone::Key("0.0"),
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.trace",
        gone: Gone::Section,
        why: PRESCREEN_PART_GONE,
    },
    Retired {
        path: "prescreen.localization",
        gone: Gone::Key("\"own\""),
        why: PRESCREEN_PART_GONE,
    },
];

fn json_equal(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value as V;
    match (a, b) {
        (V::Number(x), V::Number(y)) => x.as_f64() == y.as_f64(),
        (V::Array(x), V::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_equal(p, q))
        }
        (V::Object(x), V::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, p)| y.get(k).is_some_and(|q| json_equal(p, q)))
        }
        _ => a == b,
    }
}

/// Apply [`RETIRED`] (`table`) to a parsed configuration before it is deserialised.
fn strip_retired(
    v: &mut serde_json::Value,
    table: &[Retired],
) -> Result<(), crate::error::ConfigError> {
    for r in table {
        let (parent, key) = r.path.rsplit_once('.').unwrap_or(("", r.path));
        let mut obj = Some(&mut *v);
        for part in parent.split('.').filter(|p| !p.is_empty()) {
            obj = obj.and_then(|o| o.get_mut(part));
        }
        let Some(serde_json::Value::Object(map)) = obj else {
            continue;
        };
        let Some(got) = map.get(key) else { continue };
        let refused = || {
            crate::error::ConfigError::Invalid(format!(
                "{} = {got} was removed in {RETIRED_IN}: {}; delete it from the configuration",
                r.path, r.why
            ))
        };
        let parse =
            |j: &str| serde_json::from_str::<serde_json::Value>(j).expect("RETIRED holds JSON");
        match r.gone {
            Gone::Key(d) if json_equal(got, &parse(d)) => {
                map.remove(key);
            }
            Gone::Key(_) => return Err(refused()),
            Gone::Value(bad) if json_equal(got, &parse(bad)) => return Err(refused()),
            Gone::Value(_) => {}
            Gone::Section => {
                if got.as_object().is_some_and(|m| m.is_empty()) {
                    map.remove(key);
                }
            }
        }
    }
    Ok(())
}

/// Which keys of the quantification recipe the JSON configuration `s` sets
/// ([`QuantConfig::explicit`]). Called on text that already parsed as a [`Config`].
fn quant_explicit_keys(s: &str) -> QuantExplicit {
    let v: serde_json::Value = serde_json::from_str(s).unwrap_or(serde_json::Value::Null);
    let q = v.get("quant");
    let has = |k: &str| q.and_then(|q| q.get(k)).is_some();
    QuantExplicit {
        fragment_selection: has("fragment_selection"),
        window_centre: has("window_centre"),
        normalisation: has("normalisation"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A retired key loads at its old default and is refused at any other value; a retired
    /// value is refused; an emptied section is dropped.
    #[test]
    fn retired_keys_load_at_their_old_default_and_are_refused_otherwise() {
        let table = [
            Retired {
                path: "a.x",
                gone: Gone::Key("1.0"),
                why: "w",
            },
            Retired {
                path: "a",
                gone: Gone::Section,
                why: "w",
            },
            Retired {
                path: "b.m",
                gone: Gone::Value("\"old\""),
                why: "w",
            },
        ];
        let run = |j: &str| {
            let mut v: serde_json::Value = serde_json::from_str(j).unwrap();
            strip_retired(&mut v, &table).map(|()| v.to_string())
        };
        assert_eq!(
            run(r#"{"a":{"x":1},"b":{"m":"new"}}"#).unwrap(),
            r#"{"b":{"m":"new"}}"#
        );
        assert_eq!(run(r#"{"a":{"x":1.0,"y":2}}"#).unwrap(), r#"{"a":{"y":2}}"#);
        let e = run(r#"{"a":{"x":2}}"#).unwrap_err().to_string();
        assert!(e.contains("a.x = 2 was removed in 0.15.0: w"), "{e}");
        assert!(run(r#"{"b":{"m":"old"}}"#).is_err());
        // The shipped table: every old default loads, every other value is refused.
        for r in RETIRED {
            let nest = |leaf: &str| {
                r.path
                    .rsplit('.')
                    .fold(leaf.to_string(), |acc, k| format!("{{\"{k}\":{acc}}}"))
            };
            match r.gone {
                Gone::Key(d) => {
                    Config::from_json(&nest(d)).unwrap_or_else(|e| panic!("{}: {e}", r.path));
                    assert!(
                        Config::from_json(&nest("\"__other__\"")).is_err(),
                        "{}",
                        r.path
                    );
                }
                Gone::Value(bad) => {
                    let e = Config::from_json(&nest(bad)).unwrap_err().to_string();
                    assert!(e.contains(RETIRED_IN), "{}: {e}", r.path);
                }
                Gone::Section => {}
            }
        }
    }

    /// `output.retain` parses, defaults to `all`, and is never part of the canonical
    /// configuration, so a pruned run keeps the configuration hash of an unpruned one.
    #[test]
    fn output_retain_never_reaches_the_canonical_json() {
        let c = Config::default();
        assert_eq!(c.output.retain, Retain::All);
        for (json, tier) in [
            (r#"{"output": {"retain": "results"}}"#, Retain::Results),
            (r#"{"output": {"retain": "viewer"}}"#, Retain::Viewer),
            (r#"{"output": {"retain": "all"}}"#, Retain::All),
        ] {
            let parsed: Config = serde_json::from_str(json).unwrap();
            assert_eq!(parsed.output.retain, tier);
            assert_eq!(parsed.canonical_json(), c.canonical_json());
        }
        assert!(!c.canonical_json().contains("\"output\""));
        assert!(serde_json::from_str::<Config>(r#"{"output": {"retain": "some"}}"#).is_err());
        assert!(serde_json::from_str::<Config>(r#"{"output": {"keep": 1}}"#).is_err());
    }

    /// The library m/z limits are unset by default and stay out of the canonical
    /// configuration, so the hash and the library cache key of a search without them do not
    /// change; set, each one is part of it. Each must be finite and positive, and the lower
    /// below the upper.
    #[test]
    fn library_mz_limits_stay_out_of_the_canonical_json_until_set() {
        let c = Config::default();
        assert_eq!(c.peptidoforms.precursor_mz_min, None);
        assert_eq!(c.predict_frag.fragment_mz_max, None);
        let json = c.canonical_json();
        for key in [
            "precursor_mz_min",
            "precursor_mz_max",
            "fragment_mz_min",
            "fragment_mz_max",
        ] {
            assert!(!json.contains(key), "{key} in {json}");
        }
        let set: Config = serde_json::from_str(
            r#"{"peptidoforms": {"precursor_mz_min": 380, "precursor_mz_max": 980.5},
                "predict_frag": {"fragment_mz_min": 150, "fragment_mz_max": 2000}}"#,
        )
        .unwrap();
        assert!(set.validate().is_ok());
        let json = set.canonical_json();
        assert!(json.contains(r#""precursor_mz_min":380.0"#), "{json}");
        assert!(json.contains(r#""precursor_mz_max":980.5"#), "{json}");
        assert!(json.contains(r#""fragment_mz_min":150.0"#), "{json}");
        assert!(json.contains(r#""fragment_mz_max":2000.0"#), "{json}");
        // One end alone is a valid half-open limit.
        let one: Config =
            serde_json::from_str(r#"{"peptidoforms": {"precursor_mz_max": 1200}}"#).unwrap();
        assert!(one.validate().is_ok());
        for bad in [
            r#"{"peptidoforms": {"precursor_mz_min": 900, "precursor_mz_max": 400}}"#,
            r#"{"peptidoforms": {"precursor_mz_min": 500, "precursor_mz_max": 500}}"#,
            r#"{"peptidoforms": {"precursor_mz_min": -1}}"#,
            r#"{"peptidoforms": {"precursor_mz_max": 0}}"#,
            r#"{"predict_frag": {"fragment_mz_min": 2000, "fragment_mz_max": 150}}"#,
            r#"{"predict_frag": {"fragment_mz_max": -5}}"#,
        ] {
            let c: Config = serde_json::from_str(bad).unwrap();
            assert!(c.validate().is_err(), "{bad} validated");
        }
    }

    /// A tag key holds fragment charges 1-2, and a `prescreen.tags.extra_mods` entry is one
    /// residue letter and a modification name (an empty residue used to panic, `n` to mean N).
    #[test]
    fn prescreen_tag_charge_and_extra_mods_are_validated() {
        let ok: Config = serde_json::from_str(
            r#"{"prescreen": {"tags": {"max_charge": 1, "extra_mods": ["M:Oxidation"]}}}"#,
        )
        .unwrap();
        assert!(ok.validate().is_ok());
        for bad in [
            r#"{"prescreen": {"tags": {"max_charge": 3}}}"#,
            r#"{"prescreen": {"tags": {"max_charge": 0}}}"#,
            r#"{"prescreen": {"tags": {"extra_mods": [":Oxidation"]}}}"#,
            r#"{"prescreen": {"tags": {"extra_mods": ["n:Acetyl"]}}}"#,
            r#"{"prescreen": {"tags": {"extra_mods": ["Met:Oxidation"]}}}"#,
            r#"{"prescreen": {"tags": {"extra_mods": ["M:"]}}}"#,
        ] {
            let c: Config = serde_json::from_str(bad).unwrap();
            assert!(c.validate().is_err(), "{bad} validated");
        }
    }

    /// `experiment.run_naming` parses, defaults to `input`, and is never part of the
    /// canonical configuration, so the configuration hash is the same under either naming.
    #[test]
    fn experiment_run_naming_never_reaches_the_canonical_json() {
        let c = Config::default();
        assert_eq!(c.experiment.run_naming, RunNaming::Input);
        for (json, naming) in [
            (
                r#"{"experiment": {"run_naming": "index"}}"#,
                RunNaming::Index,
            ),
            (
                r#"{"experiment": {"run_naming": "input"}}"#,
                RunNaming::Input,
            ),
        ] {
            let parsed: Config = serde_json::from_str(json).unwrap();
            assert_eq!(parsed.experiment.run_naming, naming);
            assert_eq!(parsed.canonical_json(), c.canonical_json());
        }
        assert!(!c.canonical_json().contains("run_naming"));
        assert!(
            serde_json::from_str::<Config>(r#"{"experiment": {"run_naming": "stem"}}"#).is_err()
        );
    }

    /// The decoy-corrected 1/K0 window sizing at 1.3x is the default: the seed records
    /// observed 1/K0 up to `im_window_sizing_q`, and the canonical configuration carries
    /// neither key. The previous behaviour, `anchors` at 1.0x, is explicit and therefore
    /// part of the canonical configuration.
    #[test]
    fn im_window_sizing_defaults_to_seed_decoy_corrected_and_stays_out_of_the_canonical_json() {
        let rt = RtImTrainConfig::default();
        assert_eq!(rt.im_window_sizing, ImWindowSizing::SeedDecoyCorrected);
        assert_eq!(rt.im_window_multiplier, 1.3);
        assert_eq!(rt.seed_observed_im_q(), Some(0.1));
        let json = serde_json::to_string(&rt).unwrap();
        assert!(!json.contains("im_window_sizing"), "{json}");
        assert!(!json.contains("im_window_multiplier"), "{json}");
        let old: RtImTrainConfig =
            serde_json::from_str(r#"{"im_window_sizing": "anchors", "im_window_multiplier": 1.0}"#)
                .unwrap();
        assert_eq!(old.seed_observed_im_q(), None);
        let json = serde_json::to_string(&old).unwrap();
        assert!(json.contains(r#""im_window_sizing":"anchors""#), "{json}");
        assert!(json.contains(r#""im_window_multiplier":1.0"#), "{json}");
    }

    /// `quant.normalisation_scope` defaults to `all` and stays out of the canonical
    /// configuration; `experiment.conditions` reaches it only under `condition`, so a
    /// condition map changes the hash there and nowhere else. `condition` with
    /// `stable_set`, and an empty or multi-line label, are refused.
    #[test]
    fn normalisation_scope_and_conditions_reach_the_canonical_json_only_under_condition() {
        let c = Config::default();
        assert_eq!(c.quant.normalisation_scope, NormalisationScope::All);
        let base = c.canonical_json();
        assert!(!base.contains("normalisation_scope"), "{base}");
        assert!(!base.contains("conditions"), "{base}");
        let all: Config = serde_json::from_str(
            r#"{"quant": {"normalisation_scope": "all"},
                "experiment": {"conditions": {"a": "A", "b": "B"}}}"#,
        )
        .unwrap();
        assert!(all.validate().is_ok());
        assert_eq!(
            all.canonical_json(),
            base,
            "conditions under `all` change nothing"
        );
        let none: Config =
            serde_json::from_str(r#"{"quant": {"normalisation_scope": "none"}}"#).unwrap();
        assert!(none
            .canonical_json()
            .contains(r#""normalisation_scope":"none""#));
        // The default stable-set normalisation gives way to the condition scope it does not
        // combine with ([`Config::resolve_quant_recipe`]).
        let mut cond =
            Config::from_json(r#"{"quant": {"normalisation_scope": "condition"}}"#).unwrap();
        assert!(cond.quant.normalisation.is_off());
        assert!(cond.validate().is_ok());
        let bare = cond.canonical_json();
        assert!(
            bare.contains(r#""normalisation_scope":"condition""#),
            "{bare}"
        );
        assert!(!bare.contains("conditions"), "{bare}");
        cond.experiment
            .conditions
            .insert("a".to_string(), "A".to_string());
        let one = cond.canonical_json();
        assert!(one.contains(r#""conditions":{"a":"A"}"#), "{one}");
        cond.experiment
            .conditions
            .insert("a".to_string(), "B".to_string());
        assert_ne!(
            cond.canonical_json(),
            one,
            "a changed label changes the hash"
        );
        for bad in [
            r#"{"quant": {"normalisation_scope": "condition", "normalisation": "stable_set"}}"#,
            r#"{"experiment": {"conditions": {"a": "  "}}}"#,
            r#"{"experiment": {"conditions": {"a": "x\ty"}}}"#,
        ] {
            let c: Config = serde_json::from_str(bad).unwrap();
            assert!(c.validate().is_err(), "{bad} validated");
        }
        assert!(serde_json::from_str::<Config>(
            r#"{"quant": {"normalisation_scope": "per_condition"}}"#
        )
        .is_err());
    }

    /// The cross-run normalisation is off by default and none of its keys is part of the
    /// canonical configuration at its default; set, each one is, and an unknown method is
    /// refused.
    #[test]
    fn cross_run_normalisation_defaults_stay_out_of_the_canonical_json() {
        // `stable_set` is the default since 2026-11-07 and part of the canonical
        // configuration; `off`, the previous default, is left out of it.
        let c = Config::default();
        assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
        assert!(c.validate().is_ok());
        assert!(c
            .canonical_json()
            .contains(r#""normalisation":"stable_set""#));
        let off = Config::from_json(r#"{"quant": {"normalisation": "off"}}"#).unwrap();
        assert!(!off.canonical_json().contains(r#""normalisation""#));
        assert!(!off.canonical_json().contains("normalisation_"));
        let on: QuantConfig =
            serde_json::from_str(r#"{"normalisation": "stable_set", "normalisation_lfq": true}"#)
                .unwrap();
        assert_eq!(on.normalisation, CrossRunNormalisation::StableSet);
        let json = serde_json::to_string(&on).unwrap();
        assert!(json.contains(r#""normalisation":"stable_set""#), "{json}");
        assert!(json.contains(r#""normalisation_lfq":true"#), "{json}");
        for gone in [
            r#"{"normalisation": "rt_mode"}"#,
            r#"{"normalisation": "median"}"#,
        ] {
            assert!(serde_json::from_str::<QuantConfig>(gone).is_err(), "{gone}");
        }
    }

    /// `mbr.second_pass_prefilter_keep_decoys` unset leaves the canonical configuration as it
    /// was and gives the second pass `rescore` itself; set, it replaces only the prefilter of
    /// the second-pass rescore, and it is validated like `rescore.prefilter_keep_decoys`.
    #[test]
    fn second_pass_prefilter_overrides_only_the_second_pass_and_is_absent_when_unset() {
        let c = Config::default();
        assert_eq!(c.mbr.second_pass_prefilter_keep_decoys, None);
        assert!(!c.canonical_json().contains("second_pass_prefilter"));
        assert!(matches!(
            c.second_pass_rescore(),
            std::borrow::Cow::Borrowed(_)
        ));

        let mut off = Config::default();
        off.mbr.second_pass_prefilter_keep_decoys = Some(0.0);
        assert!(off.validate().is_ok());
        assert!(off
            .canonical_json()
            .contains(r#""second_pass_prefilter_keep_decoys":0.0"#));
        let p2 = off.second_pass_rescore();
        assert_eq!(p2.prefilter_keep_decoys, 0.0);
        assert_eq!(off.rescore.prefilter_keep_decoys, 0.35);
        assert_eq!(p2.folds, off.rescore.folds);

        let mut same = Config::default();
        same.mbr.second_pass_prefilter_keep_decoys = Some(same.rescore.prefilter_keep_decoys);
        assert!(matches!(
            same.second_pass_rescore(),
            std::borrow::Cow::Borrowed(_)
        ));

        for bad in [1.0, -0.1, f64::NAN] {
            let mut c = Config::default();
            c.mbr.second_pass_prefilter_keep_decoys = Some(bad);
            assert!(c.validate().is_err(), "{bad} accepted");
        }
        let parsed: MbrConfig =
            serde_json::from_str(r#"{"second_pass_prefilter_keep_decoys": 0.5}"#).unwrap();
        assert_eq!(parsed.second_pass_prefilter_keep_decoys, Some(0.5));
    }

    /// `mbr.second_pass_gate_support_min` unset leaves the canonical configuration and the
    /// second pass's `extract` as they were; set, it replaces only the support gate of the
    /// second pass, and it is validated like `extract.gate_support_min`.
    #[test]
    fn second_pass_gate_support_overrides_only_the_second_pass_and_is_absent_when_unset() {
        let c = Config::default();
        assert_eq!(c.mbr.second_pass_gate_support_min, None);
        assert!(!c.canonical_json().contains("second_pass_gate_support"));
        // Without 1/K0, unset leaves the second pass's extract as it was (3D byte identity).
        let mut c2 = c.clone();
        c2.apply_second_pass_extract(false);
        assert_eq!(c2.extract.gate_support_min, None);
        assert_eq!(c2.canonical_json(), c.canonical_json());
        let mut explicit = Config::default();
        explicit.extract.gate_support_min = Some(0.9);
        explicit.apply_second_pass_extract(false);
        assert_eq!(explicit.extract.gate_support_min, Some(0.9));
        // With 1/K0, unset is the diaPASEF default: no support gate in the second pass.
        let mut d2 = c.clone();
        d2.apply_second_pass_extract(true);
        assert_eq!(d2.extract.gate_support_min, Some(0.0));

        // Set, it wins on either kind of spectra.
        let mut on = Config::default();
        on.mbr.second_pass_gate_support_min = Some(0.845);
        for has_im in [false, true] {
            let mut p2 = on.clone();
            p2.apply_second_pass_extract(has_im);
            assert_eq!(p2.extract.gate_support_min, Some(0.845));
        }
        let mut off = Config::default();
        off.mbr.second_pass_gate_support_min = Some(0.0);
        assert!(off.validate().is_ok());
        assert!(off
            .canonical_json()
            .contains(r#""second_pass_gate_support_min":0.0"#));
        let mut p2 = off.clone();
        p2.apply_second_pass_extract(false);
        assert_eq!(p2.extract.gate_support_min, Some(0.0));
        assert_eq!(off.extract.gate_support_min, None);

        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            let mut c = Config::default();
            c.mbr.second_pass_gate_support_min = Some(bad);
            assert!(c.validate().is_err(), "{bad} accepted");
        }
        let parsed: MbrConfig =
            serde_json::from_str(r#"{"second_pass_gate_support_min": 0}"#).unwrap();
        assert_eq!(parsed.second_pass_gate_support_min, Some(0.0));
    }

    /// `mbr.first_pass_flag` is off by default and absent from the canonical configuration
    /// then, so no configuration hash moves; on, it is recorded and parses back.
    #[test]
    fn first_pass_flag_is_absent_from_the_canonical_configuration_when_off() {
        let c = Config::default();
        assert!(!c.mbr.first_pass_flag);
        assert!(!c.canonical_json().contains("first_pass_flag"));
        let mut on = Config::default();
        on.mbr.first_pass_flag = true;
        assert!(on.validate().is_ok());
        assert!(on.canonical_json().contains(r#""first_pass_flag":true"#));
        let parsed: MbrConfig = serde_json::from_str(r#"{"first_pass_flag": true}"#).unwrap();
        assert!(parsed.first_pass_flag);
    }

    /// The seed's tolerance retry is on at its defaults (50 confident targets, 2x), which the
    /// canonical configuration omits so that no config hash changes; a factor of 1 or below
    /// is refused, and `widen_tol_below = 0` turns the retry off and is part of the canonical
    /// configuration.
    #[test]
    fn the_seed_tolerance_retry_defaults_stay_out_of_the_canonical_json() {
        let c = Config::default();
        assert_eq!(
            (
                c.search_seed.widen_tol_below,
                c.search_seed.widen_tol_factor
            ),
            (50, 2.0)
        );
        assert!(!c.canonical_json().contains("widen_tol"));
        for bad in [1.0, 0.5, f64::NAN, f64::INFINITY] {
            let mut c = Config::default();
            c.search_seed.widen_tol_factor = bad;
            assert!(c.validate().is_err(), "{bad} accepted");
        }
        let mut off = Config::default();
        off.search_seed.widen_tol_below = 0;
        assert!(off.validate().is_ok());
        assert!(off.canonical_json().contains(r#""widen_tol_below":0"#));
    }

    /// `search_seed.rt_prior` and its keys stay out of the canonical configuration at their
    /// defaults, enter it when set, are range-checked, and are refused on a grouped run.
    #[test]
    fn the_seed_rt_prior_is_auto_and_out_of_the_canonical_json_by_default() {
        let c = Config::default();
        assert_eq!(c.search_seed.rt_prior, SeedRtPrior::Auto);
        // `extract` has rt_prior keys of its own; this is the seed's section.
        let seed_keys = |c: &Config| -> Vec<String> {
            let v: serde_json::Value = serde_json::from_str(&c.canonical_json()).unwrap();
            v["search_seed"]
                .as_object()
                .unwrap()
                .keys()
                .filter(|k| k.starts_with("rt_prior"))
                .cloned()
                .collect()
        };
        assert!(seed_keys(&c).is_empty());
        let mut on = Config::default();
        on.search_seed.rt_prior = SeedRtPrior::Soft;
        assert!(on.validate().is_ok());
        assert_eq!(seed_keys(&on), ["rt_prior"]);
        assert!(on.canonical_json().contains(r#""rt_prior":"soft""#));
        let parsed: Config =
            serde_json::from_str(r#"{"search_seed": {"rt_prior": "filter", "rt_prior_k": 5}}"#)
                .unwrap();
        assert_eq!(
            (parsed.search_seed.rt_prior, parsed.search_seed.rt_prior_k),
            (SeedRtPrior::Filter, 5.0)
        );
        let bad: [fn(&mut SearchSeedConfig); 5] = [
            |s| s.rt_prior_k = 0.0,
            |s| s.rt_prior_lambda = -1.0,
            |s| s.rt_prior_c = f64::NAN,
            |s| s.rt_prior_n_start = 5,
            |s| s.rt_prior_q_fit = 0.0,
        ];
        for f in bad {
            let mut c = Config::default();
            f(&mut c.search_seed);
            assert!(c.validate().is_err());
        }
        on.groups.window_groups = 4;
        assert!(on.validate().is_err());
        // `auto` and `off` validate on a grouped run.
        let mut grouped = Config::default();
        grouped.groups.window_groups = 4;
        assert!(grouped.validate().is_ok());
        grouped.search_seed.rt_prior = SeedRtPrior::Off;
        assert!(grouped.validate().is_ok());
    }

    /// `run` / `run-experiment`: `auto` resolves to `soft` before hashing when every input
    /// carries 1/K0 and to `off` (absent, the hash unchanged) otherwise; an explicit value is
    /// kept, and a grouped run resolves to `off` rather than to a refusal.
    #[test]
    fn the_seed_rt_prior_resolves_to_soft_on_diapasef_only() {
        let c = Config::default();
        let mut three_d = Config::default();
        three_d.resolve_seed_rt_prior(false);
        assert_eq!(three_d.search_seed.rt_prior, SeedRtPrior::Off);
        assert_eq!(three_d.canonical_json(), c.canonical_json());
        let mut im = Config::default();
        im.predict_frag.deeplc_python = Some("py".into());
        im.resolve_seed_rt_prior(true);
        assert_eq!(im.search_seed.rt_prior, SeedRtPrior::Soft);
        assert!(im.search_seed.rt_prior_from_default);
        assert_eq!(
            im.search_seed.rt_prior_deeplc,
            Some(("py".to_string(), "scripts".to_string()))
        );
        // The interpreter is never part of the seed's canonical section.
        assert!(!im.canonical_json().contains("rt_prior_deeplc"));
        assert!(im.canonical_json().contains(r#""rt_prior":"soft""#));
        assert!(im.validate().is_ok());
        for explicit in [SeedRtPrior::Off, SeedRtPrior::Filter] {
            let mut e = Config::default();
            e.search_seed.rt_prior = explicit;
            e.resolve_seed_rt_prior(true);
            assert_eq!(e.search_seed.rt_prior, explicit);
            assert!(!e.search_seed.rt_prior_from_default);
        }
        let parsed: Config =
            serde_json::from_str(r#"{"search_seed": {"rt_prior": "off"}}"#).unwrap();
        let mut parsed_im = parsed.clone();
        parsed_im.resolve_seed_rt_prior(true);
        assert_eq!(parsed_im.search_seed.rt_prior, SeedRtPrior::Off);
        assert_eq!(parsed.canonical_json(), c.canonical_json());
        let mut grouped = Config::default();
        grouped.groups.window_groups = 4;
        grouped.resolve_seed_rt_prior(true);
        assert_eq!(grouped.search_seed.rt_prior, SeedRtPrior::Off);
        assert!(grouped.validate().is_ok());
    }

    /// `digest.cleavage_rule` belongs to `enzyme = "custom"` only, a custom rule must
    /// parse, every preset resolves to its rule, and an unset rule leaves the canonical
    /// configuration (and so every config hash and library cache key) as it was.
    #[test]
    fn cleavage_rules_validate_and_stay_out_of_the_canonical_json_when_unset() {
        let with = |enzyme: Enzyme, rule: Option<&str>| {
            let mut c = Config::default();
            c.digest.enzyme = enzyme;
            c.digest.cleavage_rule = rule.map(str::to_string);
            c.validate()
        };
        assert!(with(Enzyme::Custom, None).is_err());
        assert!(with(Enzyme::Custom, Some("K*,R*,D*,!*P")).is_ok());
        assert!(with(Enzyme::Custom, Some("KRP")).is_err());
        assert!(with(Enzyme::Trypsin, Some("K*")).is_err());
        for e in [
            Enzyme::TrypsinP,
            Enzyme::Trypsin,
            Enzyme::LysC,
            Enzyme::LysN,
            Enzyme::ArgC,
            Enzyme::AspN,
            Enzyme::GluC,
            Enzyme::Chymotrypsin,
            Enzyme::NonSpecific,
        ] {
            assert!(with(e, None).is_ok(), "{e:?}");
            let named: Enzyme = serde_json::from_value(serde_json::json!(e.name())).unwrap();
            assert_eq!(named, e);
        }
        let json = serde_json::to_string(&DigestConfig::default()).unwrap();
        assert!(!json.contains("cleavage_rule"), "{json}");
        // `semi_specific` likewise, and it is refused where every bond is already cut.
        assert!(!json.contains("semi_specific"), "{json}");
        let semi = |enzyme: Enzyme| {
            let mut c = Config::default();
            c.digest.enzyme = enzyme;
            c.digest.semi_specific = true;
            c.validate()
        };
        assert!(semi(Enzyme::TrypsinP).is_ok());
        assert!(semi(Enzyme::NonSpecific).is_err());
        let parsed: DigestConfig =
            serde_json::from_str(r#"{"enzyme": "custom", "cleavage_rule": "E*,D*"}"#).unwrap();
        assert_eq!(
            parsed.rule().unwrap(),
            crate::cleavage::CleavageRule::parse("E*,D*").unwrap()
        );
    }

    #[test]
    fn the_default_extraction_gate_is_window_mean_at_0_6() {
        // Both the field default and the enum default: ExtractConfig::default() used to
        // set the mode explicitly, so changing only the enum's #[default] left the engine
        // on apex_pearson.
        let e = ExtractConfig::default();
        assert_eq!(e.gate_mode, GateMode::WindowMean);
        assert_eq!(e.gate_min_score, 0.6);
        assert_eq!(e.gate_rt_weight, 0.2);
        assert_eq!(GateMode::default(), GateMode::WindowMean);
        let parsed: ExtractConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed.gate_mode, GateMode::WindowMean);
    }

    #[test]
    fn the_apex_window_is_chosen_by_instrument_unless_given() {
        let c = Config::default();
        assert_eq!(c.extract.apex_count_window, APEX_COUNT_WINDOW_AUTO);
        assert_eq!(c.extract.apex_count_window_for(true), 1);
        assert_eq!(c.extract.apex_count_window_for(false), 5);
        assert!(c.search_seed.two_pass_mass_cal);
        let auto: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": "auto"}"#).unwrap();
        assert_eq!(auto.apex_count_window, APEX_COUNT_WINDOW_AUTO);
        let zero: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": 0}"#).unwrap();
        assert_eq!(zero.apex_count_window_for(true), 1);
        // A number is used as given, on any instrument.
        let three: ExtractConfig = serde_json::from_str(r#"{"apex_count_window": 3}"#).unwrap();
        assert_eq!(three.apex_count_window_for(true), 3);
        assert_eq!(three.apex_count_window_for(false), 3);
        let bad = serde_json::from_str::<ExtractConfig>(r#"{"apex_count_window": "wide"}"#);
        assert!(bad.unwrap_err().to_string().contains("apex_count_window"));
        // The canonical form stays numeric, so existing config hashes are unchanged.
        let json = serde_json::to_value(&auto).unwrap();
        assert_eq!(json["apex_count_window"], 0);
        Config::default().validate().unwrap();
    }

    #[test]
    fn the_sensitivity_options_are_on_by_default() {
        // Promoted together on 2026-10-08 (PR #166): HYE Astral + QE, the QE and Astral
        // HeLa entrapment pools, the single cells and the immuno run.
        let c = Config::default();
        assert_eq!(c.extract.ms1_calibrate, Ms1Calibrate::Offset);
        assert_eq!(c.extract.prec_tol_ppm_for(false), 3.0);
        assert!(c.extract.emit_rt_window);
        assert_eq!(c.extract.fixed_scan_window, 2);
        assert_eq!(c.extract.ms1_scan_halfwidth, 1);
        assert_eq!(c.rt_im_train.local_window_anchors, 100);
        assert!(c.rt_im_train.composition_correction);
        assert_eq!(c.rescore.shadow_min_shared, 3);
        let parsed: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed.extract.prec_tol_ppm_for(false), 3.0);
        assert_eq!(parsed.rescore.shadow_min_shared, 3);
    }

    /// The diaPASEF default of `extract.prec_tol_ppm`: unset is 10 ppm on 1/K0 spectra and 3
    /// without, an explicit value always wins, and unset is written as 3 so the canonical
    /// configuration (and the config hash) of a 3D search is unchanged.
    #[test]
    fn prec_tol_ppm_resolves_on_1k0_and_keeps_the_3d_canonical_form() {
        let c = Config::default();
        assert_eq!(c.extract.prec_tol_ppm, None);
        assert_eq!(c.extract.prec_tol_ppm_for(false), PREC_TOL_PPM);
        assert_eq!(c.extract.prec_tol_ppm_for(true), PREC_TOL_PPM_IM);
        assert!(c.canonical_json().contains(r#""prec_tol_ppm":3.0"#));
        // "auto" and null are unset; a number is explicit and wins on either kind of spectra.
        for j in [
            r#"{}"#,
            r#"{"prec_tol_ppm": "auto"}"#,
            r#"{"prec_tol_ppm": null}"#,
        ] {
            let e: ExtractConfig = serde_json::from_str(j).unwrap();
            assert_eq!(e.prec_tol_ppm, None, "{j}");
        }
        for v in [3.0, 5.0, 20.0] {
            let e: ExtractConfig =
                serde_json::from_str(&format!(r#"{{"prec_tol_ppm": {v}}}"#)).unwrap();
            assert_eq!(e.prec_tol_ppm_for(false), v);
            assert_eq!(e.prec_tol_ppm_for(true), v);
        }
        assert!(serde_json::from_str::<ExtractConfig>(r#"{"prec_tol_ppm": "wide"}"#).is_err());
        // An explicit 3 and unset have one canonical form without 1/K0.
        let mut three = Config::default();
        three.extract.prec_tol_ppm = Some(3.0);
        assert_eq!(three.canonical_json(), c.canonical_json());
        // `run` / `run-experiment`: resolved to 10 before hashing only when every input
        // carries 1/K0; an explicit value is kept.
        let mut d = Config::default();
        d.resolve_prec_tol_ppm(false);
        assert_eq!(d.canonical_json(), c.canonical_json());
        d.resolve_prec_tol_ppm(true);
        assert_eq!(d.extract.prec_tol_ppm, Some(PREC_TOL_PPM_IM));
        assert!(d.canonical_json().contains(r#""prec_tol_ppm":10.0"#));
        let mut five = Config::default();
        five.extract.prec_tol_ppm = Some(5.0);
        five.resolve_prec_tol_ppm(true);
        assert_eq!(five.extract.prec_tol_ppm, Some(5.0));
        // Validated as before: unset passes, a non-positive value does not.
        assert!(c.validate().is_ok());
        let mut bad = Config::default();
        bad.extract.prec_tol_ppm = Some(0.0);
        assert!(bad.validate().is_err());
    }

    /// `convert.tdf_ms1_denoise` is off by default (part of the diaPASEF default) and left out
    /// of the canonical configuration when off, so the config hash of a configuration that
    /// does not set it is unchanged; on, it is recorded.
    #[test]
    fn tdf_ms1_denoise_is_off_by_default_and_absent_when_off() {
        let c = Config::default();
        assert!(!c.convert.tdf_ms1_denoise);
        assert!(!c.canonical_json().contains("tdf_ms1_denoise"));
        let on: Config = serde_json::from_str(r#"{"convert":{"tdf_ms1_denoise":true}}"#).unwrap();
        assert!(on.convert.tdf_ms1_denoise);
        assert!(on.canonical_json().contains(r#""tdf_ms1_denoise":true"#));
    }

    #[test]
    fn quant_fixed_window_fields_round_trip_and_are_validated() {
        let c = Config::from_json(
            r#"{"quant":{"fragment_selection":"predicted","top_n_fragments":12,
                 "fixed_window_s":5.0,"fixed_scan_halfwidth":3,"baseline_subtract":true,
                 "baseline_flank_scans":8,"baseline_quantile":0.5}}"#,
        )
        .unwrap();
        assert_eq!(c.quant.fragment_selection, FragmentSelection::Predicted);
        assert_eq!(c.quant.top_n_fragments, 12);
        assert_eq!(c.quant.fixed_window_s, 5.0);
        assert_eq!(c.quant.fixed_scan_halfwidth, 3);
        assert_eq!(c.quant.baseline_subtract, BaselineSubtract::On);
        assert_eq!(c.quant.baseline_flank_scans, 8);
        assert_eq!(c.quant.baseline_quantile, 0.5);

        // Defaults: the fixed +/-3-sample window since 2026-10-04 (seconds form off), the
        // pattern fit and the background chosen from the data since 2026-11-07.
        // `fixed_scan_halfwidth: 0` restores the walked window a config written before
        // 2026-10-04 quantified with.
        let d = QuantConfig::default();
        assert_eq!(d.fragment_selection, FragmentSelection::PatternFit);
        assert_eq!(d.fixed_scan_halfwidth, 3);
        assert_eq!(d.fixed_window_s, 0.0);
        assert_eq!(d.baseline_subtract, BaselineSubtract::Auto);
        assert_eq!(
            Config::default().quant.fragment_selection,
            d.fragment_selection
        );

        assert!(Config::from_json(r#"{"quant":{"fixed_window_s":-1.0}}"#).is_err());
        assert!(Config::from_json(r#"{"quant":{"baseline_quantile":1.5}}"#).is_err());
        assert!(Config::from_json(r#"{"quant":{"baseline_quantile":-0.5}}"#).is_err());
        // Unknown enum variants must fail rather than fall back to the default ranking.
        assert!(Config::from_json(r#"{"quant":{"fragment_selection":"library"}}"#).is_err());
    }

    #[test]
    fn shipped_configs_parse() {
        // `Config` is `deny_unknown_fields`, so a documentation key such as `_comment` in a
        // shipped config is a hard PARSE error -- the whole config is rejected before any
        // value is read. That shipped once and was only caught by running `doctor` on the
        // deployment target. The workspace suite passing while a shipped config was unusable
        // is the gap this closes: a config is an artifact the engine must accept, not merely
        // a file that happens to be valid JSON.
        //
        // Only TRACKED configs are listed. Machine- or collaborator-specific configs stay
        // untracked (see .gitignore), so they are checked by `mumdia doctor`, not here.
        // CARGO_MANIFEST_DIR is rust/mumdia/crates/mumdia-core, four levels below the
        // repository root. The root was once three levels up, which resolved to `rust/`,
        // found no config at all and passed vacuously through the `continue` below.
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../..");
        let examples_present = std::path::Path::new(&format!("{root}/configs/examples")).is_dir();
        let mut checked = 0usize;
        for name in [
            "configs/examples/native.json",
            "configs/examples/fasta-sidecars.json",
            "configs/examples/diann-library.json",
            "configs/examples/fasta-peptdeep.json",
            "configs/examples/diapasef.json",
            "configs/examples/ztscan.json",
            "configs/examples/prescreen-balanced.json",
            "configs/examples/prescreen-oxidation.json",
            "docker/config.dia.json",
            "docker/config.diann-lib.json",
        ] {
            let path = format!("{root}/{name}");
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue; // absent in some checkout layouts
            };
            let c = Config::from_json(&text)
                .unwrap_or_else(|e| panic!("shipped config {name} does not parse: {e}"));
            c.validate()
                .unwrap_or_else(|e| panic!("shipped config {name} does not validate: {e}"));
            checked += 1;
        }
        // In a full checkout every listed config must have been read.
        if examples_present {
            assert_eq!(checked, 10, "a listed shipped config was not found");
        }
    }

    #[test]
    fn rescore_defaults_are_the_training_recipe_and_json_omission_keeps_them() {
        let d = RescoreConfig::default();
        assert_eq!(d.feature_preset, FeaturePreset::All);
        assert_eq!(d.train_neg_ratio, 2.0);
        assert_eq!(d.train_neg_select, NegSelect::Hybrid);
        assert_eq!(d.train_warm_epochs, 5);
        // A config that does not mention them gets the same values (no field-level
        // serde default shadowing the struct default), and each can be switched off.
        let c = Config::from_json(r#"{"rescore":{"classifier":"native_tda"}}"#).expect("parses");
        assert_eq!(c.rescore.feature_preset, FeaturePreset::All);
        assert_eq!(c.rescore.train_neg_ratio, 2.0);
        assert_eq!(c.rescore.train_neg_select, NegSelect::Hybrid);
        assert_eq!(c.rescore.train_warm_epochs, 5);
        let c = Config::from_json(
            r#"{"rescore":{"feature_preset":"compact","train_neg_ratio":0.0,"train_neg_select":"random","train_warm_epochs":0}}"#,
        )
        .expect("parses");
        assert_eq!(c.rescore.feature_preset, FeaturePreset::Compact);
        assert_eq!(c.rescore.train_neg_ratio, 0.0);
        assert_eq!(c.rescore.train_neg_select, NegSelect::Random);
        assert_eq!(c.rescore.train_warm_epochs, 0);
    }

    #[test]
    fn a_collision_energy_outside_the_nce_range_is_refused() {
        // The commonest way to get this wrong is to copy the absolute energy out of the
        // method file, which the model would accept and predict nonsense from.
        for bad in ["0.0", "-5.0", "120.0"] {
            let e = Config::from_json(&format!(r#"{{"predict_frag":{{"peptdeep_nce":{bad}}}}}"#))
                .unwrap_err()
                .to_string();
            assert!(e.contains("peptdeep_nce"), "{bad}: {e}");
        }
        for ok in ["1.0", "27.5", "100.0"] {
            let c = format!(r#"{{"predict_frag":{{"peptdeep_nce":{ok}}}}}"#);
            assert!(Config::from_json(&c).is_ok(), "{ok} must be accepted");
        }
        let e = Config::from_json(r#"{"predict_frag":{"peptdeep_instrument":"  "}}"#)
            .unwrap_err()
            .to_string();
        assert!(e.contains("peptdeep_instrument"), "{e}");
        assert_eq!(Config::default().predict_frag.peptdeep_nce, 30.0);
        assert_eq!(Config::default().predict_frag.peptdeep_model, "generic");
    }

    #[test]
    fn library_irt_resolves_per_mode_and_interpreter() {
        let mut rt = RtImTrainConfig::default();
        assert_eq!(rt.library_irt, LibraryIrt::Auto);
        // Under the shipped defaults the separate base-model pass does NOT run, because
        // multi-head calibration re-predicts the library itself against this run's
        // anchors. Turning multi-head off restores it; that is the case below.
        assert!(!rt.repredicts_library_irt(true, true));
        rt.multihead_calibration = Some(0);
        assert!(rt.repredicts_library_irt(true, true));
        assert!(
            !rt.repredicts_library_irt(true, false),
            "auto without an interpreter keeps the library iRT"
        );
        assert!(
            !rt.repredicts_library_irt(false, true),
            "FASTA mode never re-predicts"
        );
        rt.finetune_deeplc = true;
        assert!(
            !rt.repredicts_library_irt(true, true),
            "the fine-tune re-predicts by itself"
        );
        rt.finetune_deeplc = false;
        rt.multihead_calibration = Some(0);
        rt.library_irt = LibraryIrt::Library;
        assert!(!rt.repredicts_library_irt(true, true));
        rt.library_irt = LibraryIrt::Deeplc;
        assert!(
            rt.repredicts_library_irt(true, false),
            "explicit deeplc is a preflight matter, not a fallback"
        );
        let c = Config::from_json(r#"{"rt_im_train":{"library_irt":"deeplc"}}"#).expect("parses");
        assert_eq!(c.rt_im_train.library_irt, LibraryIrt::Deeplc);
        let c = Config::from_json("{}").expect("parses");
        assert_eq!(c.rt_im_train.library_irt, LibraryIrt::Auto);
    }

    #[test]
    fn the_rt_library_scope_governs_multi_head_as_well_as_the_fine_tune() {
        // Both adaptations are the same shape of work -- one full re-prediction of the
        // library per run -- so one knob amortises both. Multi-head was per-run
        // unconditionally until 2026-09-14, which on a six-file Astral experiment meant
        // six 362 MB re-predictions of the same 9.4M-row library.
        let d = Config::default();
        assert_eq!(
            d.experiment.rt_library_scope,
            RtLibraryScope::FirstRunOnly,
            "sharing is the default, as it already was for the fine-tune"
        );
        // The old spelling keeps working; it is what the field was called when only the
        // fine-tune could be shared.
        let old = Config::from_json(r#"{"experiment":{"finetune_scope":"per_run"}}"#).unwrap();
        assert_eq!(old.experiment.rt_library_scope, RtLibraryScope::PerRun);
        let new = Config::from_json(r#"{"experiment":{"rt_library_scope":"per_run"}}"#).unwrap();
        assert_eq!(new.experiment.rt_library_scope, RtLibraryScope::PerRun);
        // And the two spellings mean the same thing.
        assert_eq!(
            old.experiment.rt_library_scope,
            new.experiment.rt_library_scope
        );
    }
    #[test]
    fn experiment_rt_library_scope_defaults_to_first_run_only() {
        // The expensive default must be the cheap one: paying a DeepLC fine-tune per run
        // is hours-to-days on a large experiment, and each run calibrates itself anyway.
        assert_eq!(
            Config::default().experiment.rt_library_scope,
            RtLibraryScope::FirstRunOnly
        );
        let c = Config::from_json("{}").expect("empty config parses");
        assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::FirstRunOnly);
        let c = Config::from_json(r#"{"experiment":{"finetune_scope":"per_run"}}"#)
            .expect("per_run parses");
        assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::PerRun);
        // Old configs that predate the section keep working.
        let c = Config::from_json(r#"{"experiment":{"parallel_runs":3}}"#).expect("parses");
        assert_eq!(c.experiment.parallel_runs, 3);
        assert_eq!(c.experiment.rt_library_scope, RtLibraryScope::FirstRunOnly);
    }

    #[test]
    fn experiment_parallel_runs_defaults_to_auto() {
        // "auto" (0) since 2026-09-27: memory-bounded on Linux and Windows, one chain at a time where
        // there is no memory reading (`sched::resolve_for_host`), byte-identical outputs
        // either way. An explicit count is kept exactly, and 1 is still the historical
        // sequential orchestrator.
        assert_eq!(Config::default().experiment.parallel_runs, 0);
        // Old configs written before the section existed must still parse.
        let c = Config::from_json("{}").expect("empty config parses");
        assert_eq!(c.experiment.parallel_runs, 0);
        let c = Config::from_json(r#"{"experiment":{"parallel_runs":4}}"#).expect("parses");
        assert_eq!(c.experiment.parallel_runs, 4);
        let c = Config::from_json(r#"{"experiment":{"parallel_runs":1}}"#).expect("parses");
        assert_eq!(c.experiment.parallel_runs, 1);
    }

    #[test]
    fn overlap_front_threads_defaults_to_auto_and_parses_counts_and_the_word() {
        assert_eq!(Config::default().experiment.overlap_front_threads, None);
        for (text, want) in [
            (r#"{"experiment":{"overlap_front_threads":"auto"}}"#, None),
            (r#"{"experiment":{"overlap_front_threads":"Auto"}}"#, None),
            (r#"{"experiment":{"overlap_front_threads":null}}"#, None),
            (r#"{"experiment":{"overlap_front_threads":0}}"#, Some(0)),
            (r#"{"experiment":{"overlap_front_threads":32}}"#, Some(32)),
        ] {
            let c = Config::from_json(text).expect("parses");
            assert_eq!(c.experiment.overlap_front_threads, want, "{text}");
        }
        let err = Config::from_json(r#"{"experiment":{"overlap_front_threads":"lots"}}"#)
            .expect_err("an unknown word is refused");
        assert!(err.to_string().contains("overlap_front_threads"), "{err}");
        // An explicit count round-trips as the number it was.
        let c = Config::from_json(r#"{"experiment":{"overlap_front_threads":32}}"#).unwrap();
        assert!(c.canonical_json().contains(r#""overlap_front_threads":32"#));
    }

    #[test]
    fn experiment_parallel_runs_accepts_auto_as_zero() {
        // "auto" is stored as 0, so the canonical JSON of every numeric setting, and so
        // its config hash, is what it was before the word existed.
        for text in [
            r#"{"experiment":{"parallel_runs":"auto"}}"#,
            r#"{"experiment":{"parallel_runs":"AUTO"}}"#,
            r#"{"experiment":{"parallel_runs":0}}"#,
        ] {
            let c = Config::from_json(text).expect("auto parses");
            assert_eq!(c.experiment.parallel_runs, 0, "{text}");
        }
        let err = Config::from_json(r#"{"experiment":{"parallel_runs":"many"}}"#)
            .expect_err("an unknown word is refused");
        assert!(err.to_string().contains("parallel_runs"), "{err}");
        let three = Config::from_json(r#"{"experiment":{"parallel_runs":3}}"#).unwrap();
        assert!(three.canonical_json().contains(r#""parallel_runs":3"#));
    }

    #[test]
    fn default_roundtrips() {
        let c = Config::default();
        let j = serde_json::to_string(&c).unwrap();
        let back: Config = serde_json::from_str(&j).unwrap();
        assert_eq!(back.digest.min_len, 5);
        assert_eq!(back.features.set, FeatureSet::Minimal);
        assert_eq!(back.search_seed.top_n_peaks, 300);
        assert!(back.rescore.strict);
    }

    #[test]
    fn default_canonical_json_is_pinned() {
        // The manifest's `config_hash` hashes this text, and a run with no 1/K0 must keep it
        // byte-identical. A new field serialized at its default, or a default changed by
        // mistake, moves the hash of every run and fails here. Update the snapshot only with
        // a default that is meant to change, and say so in the CHANGELOG.
        assert_eq!(
            Config::default().canonical_json(),
            include_str!("default_canonical.json").trim()
        );
    }

    #[test]
    fn unknown_key_rejected() {
        let j = r#"{"digest":{"min_len":7,"bogus":1}}"#;
        assert!(Config::from_json(j).is_err());
    }

    #[test]
    fn partial_override_keeps_defaults() {
        let j = r#"{"digest":{"min_len":7}}"#;
        let c = Config::from_json(j).unwrap();
        assert_eq!(c.digest.min_len, 7);
        assert_eq!(c.digest.max_len, 50);
        assert_eq!(c.peptidoforms.charge_max, 3);
        assert_eq!(c.search_seed.top_n_peaks, 300);
    }

    #[test]
    fn precursor_q_quant_filter_parses_and_serializes() {
        let c = Config::from_json(r#"{"quant":{"q_filter":"precursor_q"}}"#).unwrap();
        assert_eq!(c.quant.q_filter, QuantQColumn::PrecursorQ);
        assert_eq!(
            serde_json::to_string(&c.quant.q_filter).unwrap(),
            r#""precursor_q""#
        );
    }

    #[test]
    fn invalid_rescore_contracts_are_rejected() {
        assert!(Config::from_json(r#"{"rescore":{"folds":1}}"#).is_err());
        assert!(Config::from_json(r#"{"rescore":{"num_iter":0}}"#).is_err());
        assert!(Config::from_json(r#"{"rescore":{"classifier":"nn_torch"}}"#).is_err());
        assert!(Config::from_json(r#"{"rescore":{"classifier":"percolator"}}"#).is_err());
        assert!(Config::from_json(r#"{"rescore":{"classifier":"entrapment"}}"#).is_err());
    }

    #[test]
    fn the_bounds_added_for_tolerances_weights_and_mod_residues() {
        for bad in [
            // One fragment-index bin per tolerance width: 2e-5 ppm asked for hundreds of GB.
            r#"{"extract":{"frag_tol_ppm":2e-5}}"#,
            r#"{"extract":{"frag_tol_ppm":0.009}}"#,
            r#"{"search_seed":{"fragment_tol_ppm":0.001}}"#,
            r#"{"search_seed":{"frag_tol_floor_ppm":0.0}}"#,
            r#"{"search_seed":{"frag_tol_floor_ppm":-5.0}}"#,
            r#"{"extract":{"gate_rt_weight":-0.2}}"#,
            r#"{"extract":{"ms1_ppm_offset":-1e6}}"#,
            r#"{"extract":{"ms1_ppm_offset":-2e6}}"#,
            r#"{"extract":{"apex_gaussian_sigma_scans":1000.5}}"#,
            r#"{"extract":{"apex_gaussian_sigma_scans":1e18}}"#,
            r#"{"extract":{"retain_top_peaks":256}}"#,
            // An `anywhere` rule on a letter no sequence carries modifies nothing.
            r#"{"peptidoforms":{"variable_mods":[{"residue":"c","name":"Carbamidomethyl"}]}}"#,
            r#"{"peptidoforms":{"fixed_mods":[{"residue":"X","name":"Oxidation"}]}}"#,
            r#"{"peptidoforms":{"variable_mods":[{"residue":"*","name":"Acetyl"}]}}"#,
            r#"{"peptidoforms":{"variable_mods":[{"residue":"1","name":"Oxidation"}]}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be rejected");
        }
        for ok in [
            r#"{"extract":{"frag_tol_ppm":0.01}}"#,
            r#"{"search_seed":{"fragment_tol_ppm":0.01}}"#,
            r#"{"search_seed":{"frag_tol_floor_ppm":0.001}}"#,
            r#"{"extract":{"gate_rt_weight":0.0}}"#,
            r#"{"extract":{"ms1_ppm_offset":-999999.0}}"#,
            r#"{"extract":{"ms1_ppm_offset":12.5}}"#,
            r#"{"extract":{"apex_gaussian_sigma_scans":1000.0}}"#,
            r#"{"extract":{"retain_top_peaks":255}}"#,
            r#"{"peptidoforms":{"variable_mods":[{"residue":"M","name":"Oxidation"}]}}"#,
            r#"{"peptidoforms":{"variable_mods":[
                {"residue":"*","name":"Acetyl","position":"protein_n_term"}]}}"#,
        ] {
            assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
        }
        // JSON has no NaN, but a configuration built in code can hold one.
        let nan = |set: fn(&mut Config)| {
            let mut c = Config::default();
            set(&mut c);
            c.validate().is_err()
        };
        assert!(nan(|c| c.search_seed.frag_tol_floor_ppm = f64::NAN));
        assert!(nan(|c| c.extract.gate_rt_weight = f64::NAN));
        assert!(nan(|c| c.extract.ms1_ppm_offset = f64::NAN));
        assert!(nan(|c| c.extract.ms1_ppm_offset = f64::NEG_INFINITY));
    }

    #[test]
    fn numeric_domains_are_validated_at_load() {
        // The three values docs/29 #18 reproduced as accepted: a negative q threshold
        // excluded every discovery, a negative multiplier was clamped into a one-second
        // window, and a fraction above one fed the training recipe out of its domain.
        for bad in [
            r#"{"quant":{"q_threshold":-0.1}}"#,
            r#"{"rt_im_train":{"rt_window_multiplier":-1.0}}"#,
            r#"{"rescore":{"train_margin_frac":2.0}}"#,
            r#"{"digest":{"min_len":10,"max_len":5}}"#,
            r#"{"digest":{"min_len":0}}"#,
            r#"{"peptidoforms":{"charge_min":3,"charge_max":2}}"#,
            r#"{"rt_im_train":{"window_holdout_frac":1.0}}"#,
            // The bound the stage applies, now checked at load.
            r#"{"rt_im_train":{"window_holdout_frac":0.95}}"#,
            r#"{"rt_im_train":{"window_holdout_frac":0.3,"adaptive_rt_window":true}}"#,
            r#"{"rt_im_train":{"local_window_multiplier":0.0}}"#,
            r#"{"rescore":{"features":[]}}"#,
            r#"{"rescore":{"features":["a"],"features_file":"f.txt"}}"#,
            r#"{"rt_im_train":{"p_rt":0.0}}"#,
            r#"{"search_seed":{"min_matched_peaks":0}}"#,
            r#"{"convert":{"parallel_conversions":0}}"#,
            r#"{"rescore":{"train_neg_ratio":-1.0}}"#,
            r#"{"predict_frag":{"top_n_fragments":0}}"#,
            // docs/30 R5: the five values the follow-up review found still accepted.
            r#"{"mbr":{"q_anchor":-0.1}}"#,
            r#"{"mbr":{"q_anchor":2.0,"min_anchor_runs":0}}"#,
            r#"{"mbr":{"min_anchor_runs":0}}"#,
            r#"{"extract":{"min_matched_fraction":2.0}}"#,
            r#"{"features":{"bound_peak_fraction":-1.0}}"#,
            r#"{"quant":{"reliable_q":2.0}}"#,
            r#"{"features":{"coelution_corr_threshold":1.5}}"#,
            r#"{"extract":{"frag_tol_ppm":0.0}}"#,
            r#"{"extract":{"bucket_size":1000}}"#,
            r#"{"extract":{"retain_top_peaks":1,"promote_top_peaks":3}}"#,
            r#"{"rescore":{"folds":1}}"#,
            r#"{"quant":{"top_n_peptides":0}}"#,
            r#"{"rescore":{"train_fdr":0.0}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be rejected");
        }
        // Documented zero semantics survive: no negative cap, in-sample window sizing,
        // an uncapped subsample, a row-cap subsample above one. And the boundaries of
        // every new domain are accepted, not only their violations rejected.
        for ok in [
            r#"{"rescore":{"train_neg_ratio":0}}"#,
            r#"{"rt_im_train":{"window_holdout_frac":0.0}}"#,
            r#"{"rt_im_train":{"window_holdout_frac":0.9}}"#,
            r#"{"rescore":{"train_subsample":0.0}}"#,
            r#"{"rescore":{"train_subsample":2000}}"#,
            r#"{"rescore":{"max_feature_matrix_gib":0}}"#,
            r#"{"extract":{"apex_rt_prior_s":0.0}}"#,
            r#"{"mbr":{"q_anchor":1.0}}"#,
            r#"{"mbr":{"q_anchor":0.001,"min_anchor_runs":1}}"#,
            r#"{"extract":{"min_matched_fraction":0.0}}"#,
            r#"{"extract":{"min_matched_fraction":1.0}}"#,
            r#"{"features":{"bound_peak_fraction":1.0}}"#,
            r#"{"quant":{"reliable_q":0.001}}"#,
            r#"{"features":{"coelution_corr_threshold":-1.0}}"#,
            r#"{"mbr":{"consensus_corr_min":0.0}}"#,
            r#"{"compete":{"margin":0.0}}"#,
            r#"{"quant":{"fixed_window_s":0.0}}"#,
            r#"{"extract":{"bucket_size":4096}}"#,
            r#"{"extract":{"retain_top_peaks":3,"promote_top_peaks":3}}"#,
            r#"{"rescore":{"folds":2}}"#,
        ] {
            assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
        }
        assert!(Config::default().validate().is_ok());
    }

    #[test]
    fn chromatogram_schema_accepts_one_and_two_and_names_the_rejected_value_on_one_line() {
        for ok in [1u32, 2] {
            let json = format!(r#"{{"extract":{{"chromatogram_schema":{ok}}}}}"#);
            assert!(Config::from_json(&json).is_ok(), "{json} must be accepted");
        }
        for bad in [0u32, 3] {
            let mut cfg = Config::default();
            cfg.extract.chromatogram_schema = bad;
            let msg = cfg.validate().expect_err("must be rejected").to_string();
            assert!(
                msg.contains("extract.chromatogram_schema") && msg.contains(&format!("not {bad}")),
                "{msg}"
            );
            // A string continuation must drop the line break and the indentation: no
            // control characters and no run of spaces inside the sentence.
            assert!(
                !msg.contains('\r') && !msg.contains('\n') && !msg.contains("  "),
                "{msg:?}"
            );
        }
    }

    #[test]
    fn mbr_defaults_to_the_second_pass_and_the_transfer_is_refused() {
        let d = Config::default();
        assert_eq!(d.mbr.strategy, MbrStrategy::SecondPass);
        for old in ["empirical_library", "full", "rt_transfer"] {
            let json = format!(r#"{{"mbr":{{"strategy":"{old}"}}}}"#);
            // Still parsed and serialised as before, so the canonical configuration holds.
            let c: Config = serde_json::from_str(&json).unwrap();
            assert_eq!(c.mbr.strategy, MbrStrategy::RtTransfer, "{old}");
            assert!(c.canonical_json().contains(r#""strategy":"rt_transfer""#));
            // Refused at load and by validate().
            let e = Config::from_json(&json).unwrap_err().to_string();
            assert!(e.contains("second_pass, the default, replaces it"), "{e}");
            assert!(c.validate().is_err(), "{old}");
        }
        let none: Config = serde_json::from_str(r#"{"mbr":{"strategy":"none"}}"#).unwrap();
        assert_eq!(none.mbr.strategy, MbrStrategy::None);
        let sp: Config = serde_json::from_str(r#"{"mbr":{"strategy":"second_pass"}}"#).unwrap();
        assert_eq!(sp.mbr.strategy, MbrStrategy::SecondPass);
        assert!(d.validate().is_ok());
    }

    /// The native diaPASEF reader keys are omitted from the canonical configuration at their
    /// defaults, so every configuration that does not set them keeps the config hash it had
    /// before they existed. A non-default value is part of the configuration's identity.
    #[test]
    fn tdf_reader_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        let canon = d.canonical_json();
        assert!(!canon.contains("tdf_"), "{canon}");
        let explicit = Config::from_json(
            r#"{"convert":{"tdf_mz_ppm":10.0,"tdf_im_gap_scans":30,"tdf_min_points":1,
                "tdf_mz_valley":0.0,"tdf_mz_smooth_ppm":8.0,"tdf_im_valley":0.0,
                "tdf_im_smooth_scans":8.0}}"#,
        )
        .unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        for (json, key) in [
            (r#"{"convert":{"tdf_mz_ppm":12.0}}"#, r#""tdf_mz_ppm":12.0"#),
            (
                r#"{"convert":{"tdf_im_gap_scans":20}}"#,
                r#""tdf_im_gap_scans":20"#,
            ),
            (
                r#"{"convert":{"tdf_min_points":2}}"#,
                r#""tdf_min_points":2"#,
            ),
            (
                r#"{"convert":{"tdf_mz_valley":0.7}}"#,
                r#""tdf_mz_valley":0.7"#,
            ),
            (
                r#"{"convert":{"tdf_mz_smooth_ppm":4.0}}"#,
                r#""tdf_mz_smooth_ppm":4.0"#,
            ),
            (
                r#"{"convert":{"tdf_im_valley":0.5}}"#,
                r#""tdf_im_valley":0.5"#,
            ),
            (
                r#"{"convert":{"tdf_im_smooth_scans":4.0}}"#,
                r#""tdf_im_smooth_scans":4.0"#,
            ),
        ] {
            let c = Config::from_json(json).unwrap();
            assert!(c.canonical_json().contains(key), "{json}");
        }
        for bad in [
            r#"{"convert":{"tdf_mz_valley":1.0}}"#,
            r#"{"convert":{"tdf_im_valley":-0.1}}"#,
            r#"{"convert":{"tdf_mz_smooth_ppm":-1.0}}"#,
            r#"{"convert":{"tdf_mz_ppm":0.0}}"#,
            r#"{"convert":{"tdf_min_points":"two"}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
        assert!(Config::from_json(r#"{"convert":{"bruker_reader":"native"}}"#).is_err());
    }

    /// `convert.tdf_min_points = "auto"` is the default, stored as 0 (also accepted as
    /// written) and left out of the canonical configuration, as 1 is; resolved to 1 it hashes as
    /// the default, resolved to 2 as an explicit 2.
    #[test]
    fn tdf_min_points_auto_is_stored_as_zero_and_resolves_to_a_plain_value() {
        assert_eq!(
            Config::default().convert.tdf_min_points,
            TDF_MIN_POINTS_AUTO
        );
        for json in [
            r#"{"convert":{"tdf_min_points":"auto"}}"#,
            r#"{"convert":{"tdf_min_points":" AUTO "}}"#,
            r#"{"convert":{"tdf_min_points":0}}"#,
        ] {
            let c = Config::from_json(json).unwrap();
            assert_eq!(c.convert.tdf_min_points, TDF_MIN_POINTS_AUTO, "{json}");
            assert_eq!(
                c.canonical_json(),
                Config::default().canonical_json(),
                "{json}"
            );
        }
        let mut c = Config::from_json(r#"{"convert":{"tdf_min_points":"auto"}}"#).unwrap();
        c.convert.tdf_min_points = 1;
        assert_eq!(c.canonical_json(), Config::default().canonical_json());
        c.convert.tdf_min_points = 2;
        let two = Config::from_json(r#"{"convert":{"tdf_min_points":2}}"#).unwrap();
        assert_eq!(c.canonical_json(), two.canonical_json());
    }

    /// `extract.ms1_calibrate` keeps `true` and `false` as they were spelled and hashed;
    /// `rt_im_train.q1_calibrate` is omitted from the canonical configuration at its default.
    /// The MS1 shift is exactly the one-offset expression.
    #[test]
    fn the_calibration_keys_keep_the_config_hash() {
        let canon = Config::default().canonical_json();
        assert!(canon.contains(r#""ms1_calibrate":true"#), "{canon}");
        assert!(!canon.contains("q1_calibrate"), "{canon}");
        let off = Config::from_json(r#"{"extract":{"ms1_calibrate":false}}"#).unwrap();
        assert_eq!(off.extract.ms1_calibrate, Ms1Calibrate::Off);
        assert!(off.canonical_json().contains(r#""ms1_calibrate":false"#));
        let on = Config::from_json(r#"{"rt_im_train":{"q1_calibrate":true}}"#).unwrap();
        assert!(on.canonical_json().contains(r#""q1_calibrate":true"#));
        for bad in [
            r#"{"extract":{"ms1_calibrate":"grid"}}"#,
            r#"{"extract":{"ms1_calibrate":"surface"}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"groups":{"window_groups":4}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
        let e = ExtractConfig {
            ms1_ppm_offset: 2.7,
            ..Default::default()
        };
        assert_eq!(e.ms1_shift().to_bits(), (1.0 + 2.7 * 1e-6f64).to_bits());
    }

    /// Refused at the parse, or, for a key whose prerequisite is left automatic, once a
    /// standalone stage resolves the automatic keys of the ZT Scan analysis (off).
    fn refused_standalone(json: &str) -> bool {
        match Config::from_json(json) {
            Err(_) => true,
            Ok(mut c) => {
                c.resolve_ztscan_off();
                c.validate().is_err()
            }
        }
    }

    /// The default configuration names no scanning-quadrupole key, and the removed Q1 sweep
    /// keys are refused with the section that recorded why.
    #[test]
    fn the_q1_keys_leave_the_default_config_hash_alone() {
        let canon = Config::default().canonical_json();
        assert!(!canon.contains("q1_"), "{canon}");
        for bad in [
            r#"{"extract":{"q1_cycles":true}}"#,
            r#"{"extract":{"q1_profile":true}}"#,
            r#"{"extract":{"q1_gate_max_offset":0.5}}"#,
            r#"{"features":{"q1_features":true}}"#,
        ] {
            let e = Config::from_json(bad).unwrap_err().to_string();
            assert!(e.contains("docs/09_extract.md section 10"), "{e}");
        }
    }

    /// The per-fragment Q1 decision keys (phase 2 of the ZT Scan plan) are omitted at their
    /// defaults, part of the identity when set, and refused without what they read; the
    /// runtime model and the re-pick switch extract is handed never reach the configuration.
    #[test]
    fn the_q1_fragment_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        let canon = d.canonical_json();
        for key in [
            "q1_fragments",
            "q1_fragment_features",
            "q1_repick",
            "shadow_q1",
            "q1_model",
        ] {
            assert!(!canon.contains(key), "{key}: {canon}");
        }
        let on = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_fragment_features":true},"retrace":{"q1_repick":true},
                "rescore":{"shadow_q1":true}}"#,
        )
        .unwrap();
        let c = on.canonical_json();
        for key in [
            r#""q1_fragments":true"#,
            r#""q1_fragment_features":true"#,
            r#""q1_repick":true"#,
            r#""shadow_q1":true"#,
        ] {
            assert!(c.contains(key), "{key}: {c}");
        }
        let mut with_model = on.clone();
        with_model.extract.q1_model = Some(Q1FragModel {
            step_mz: 0.76,
            ..Default::default()
        });
        with_model.extract.q1_repick = true;
        assert_eq!(with_model.canonical_json(), c);
        for bad in [
            r#"{"extract":{"q1_fragments":true}}"#,
            r#"{"features":{"q1_fragment_features":true}}"#,
            r#"{"rescore":{"shadow_q1":true}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "rescore":{"shadow_q1":true,"shadow_min_shared":0}}"#,
            r#"{"retrace":{"q1_repick":true}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true,
                "promote_top_peaks":2,"retain_top_peaks":2},"retrace":{"q1_repick":true}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true,
                "apex_refine_intensity":true},"retrace":{"q1_repick":true}}"#,
        ] {
            assert!(refused_standalone(bad), "{bad} must be refused");
        }
    }

    /// The phase-5 keys of the ZT Scan plan (`features.q1_precursor`, `features.q1_multiscale`)
    /// are omitted at their defaults,
    /// part of the identity when set, and refused without what they read or with what they
    /// cannot combine with; extract's hidden switches and the learned tolerance never reach
    /// the configuration.
    #[test]
    fn the_q1_score_and_deconvolution_keys_leave_the_default_config_hash_alone() {
        let canon = Config::default().canonical_json();
        for key in [
            "q1_precursor",
            "q1_multiscale",
            "q1_deconvolved",
            "q1_dec_tol_steps",
        ] {
            assert!(!canon.contains(key), "{key}: {canon}");
        }
        let on = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},
                "extract":{"q1_fragments":true},
                "features":{"q1_precursor":true,"q1_multiscale":true}}"#,
        )
        .unwrap();
        let c = on.canonical_json();
        for key in [r#""q1_precursor":true"#, r#""q1_multiscale":true"#] {
            assert!(c.contains(key), "{key}: {c}");
        }
        let mut hidden = on.clone();
        hidden.extract.q1_precursor = true;
        hidden.extract.q1_multiscale = true;
        hidden.extract.q1_dec_tol_steps = Some(1.25);
        assert_eq!(hidden.canonical_json(), c);
        let fd = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_deconvolved":true}}"#,
        )
        .unwrap();
        assert!(fd.canonical_json().contains(r#""q1_deconvolved":true"#));
        for bad in [
            r#"{"features":{"q1_precursor":true}}"#,
            r#"{"features":{"q1_multiscale":true}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"features":{"q1_deconvolved":true}}"#,
            r#"{"rt_im_train":{"q1_calibrate":true},"features":{"q1_precursor":true}}"#,
        ] {
            assert!(refused_standalone(bad), "{bad} must be refused");
        }
    }

    /// `features.q1_consistency` is omitted at its default, part of the identity when set,
    /// and refused without the per-fragment Q1 decisions it reads.
    #[test]
    fn the_q1_consistency_key_leaves_the_default_config_hash_alone() {
        let canon = Config::default().canonical_json();
        assert!(!canon.contains("q1_consistency"), "{canon}");
        let on = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "features":{"q1_consistency":true}}"#,
        )
        .unwrap();
        assert!(on.features.q1_consistency.on());
        let c = on.canonical_json();
        assert!(c.contains(r#""q1_consistency":true"#), "{c}");
        let off = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}}"#,
        )
        .unwrap();
        assert_ne!(off.canonical_json(), c);
        assert!(
            refused_standalone(r#"{"features":{"q1_consistency":true}}"#),
            "q1_consistency without extract.q1_fragments must be refused"
        );
    }

    /// The phase-3 keys of the ZT Scan plan (`quant.q1_*`) are omitted at their defaults,
    /// part of the identity when set, and refused without what they read or with what they
    /// cannot combine with.
    #[test]
    fn the_q1_quant_keys_leave_the_default_config_hash_alone() {
        assert_eq!(QuantConfig::default().q1_min_belonging, Q1_MIN_BELONGING);
        let canon = Config::default().canonical_json();
        assert!(!canon.contains("q1_min_belonging"), "{canon}");
        let base = r#""rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}"#;
        let on = Config::from_json(&format!(
            r#"{{{base},"quant":{{"q1_fragments":true,"q1_min_belonging":4}}}}"#
        ))
        .unwrap();
        assert_eq!(on.quant.q1_min_belonging, 4);
        let c = on.canonical_json();
        assert!(c.contains(r#""q1_min_belonging":4"#), "{c}");
        // The quant key alone keeps the default of its companion out.
        let q =
            Config::from_json(&format!(r#"{{{base},"quant":{{"q1_fragments":true}}}}"#)).unwrap();
        let qc = q.canonical_json();
        assert!(!qc.contains("q1_min_belonging"));
        for bad in [
            r#"{"quant":{"q1_fragments":true}}"#.to_string(),
            format!(
                r#"{{{base},"quant":{{"q1_fragments":true,"fragment_selection":"cross_run"}}}}"#
            ),
            format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_min_belonging":0}}}}"#),
            r#"{"quant":{"q1_min_belonging":4}}"#.to_string(),
            format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_step_weights":"uniform"}}}}"#),
            format!(r#"{{{base},"quant":{{"q1_fragments":true,"q1_integration":"elution_fit"}}}}"#),
        ] {
            assert!(refused_standalone(&bad), "{bad} must be refused");
        }
    }

    /// `convert.isolation_half_width` changes the spectra, so a set value is part of the
    /// configuration's identity; unset it is omitted, so every existing configuration keeps
    /// its hash. `extract.max_footprint_gib` only decides whether extract runs, so it is
    /// never part of it.
    #[test]
    fn the_ztscan_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        let canon = d.canonical_json();
        assert!(!canon.contains("isolation_half_width"), "{canon}");
        assert!(!canon.contains("max_footprint_gib"), "{canon}");
        let hw = Config::from_json(r#"{"convert":{"isolation_half_width":1.9}}"#).unwrap();
        assert_eq!(hw.convert.isolation_half_width, Some(1.9));
        assert!(hw
            .canonical_json()
            .contains(r#""isolation_half_width":1.9"#));
        let fp = Config::from_json(r#"{"extract":{"max_footprint_gib":64}}"#).unwrap();
        assert_eq!(fp.extract.max_footprint_gib, Some(64.0));
        assert_eq!(fp.canonical_json(), canon);
        assert!(Config::from_json(r#"{"extract":{"max_footprint_gib":0}}"#).is_ok());
        // `extract.hit_budget_gib` changes the memory and the wall clock, never a table.
        // `extract.memory_budget_gib` likewise: "auto" when unset, off when null or 0.
        assert_eq!(d.extract.memory_budget_gib, MemoryBudget::Auto);
        assert_eq!(
            Config::from_json("{}").unwrap().extract.memory_budget_gib,
            MemoryBudget::Auto
        );
        for (json, want) in [
            (
                r#"{"extract":{"memory_budget_gib":"auto"}}"#,
                MemoryBudget::Auto,
            ),
            (
                r#"{"extract":{"memory_budget_gib":48}}"#,
                MemoryBudget::Gib(48.0),
            ),
            (
                r#"{"extract":{"memory_budget_gib":1.5}}"#,
                MemoryBudget::Gib(1.5),
            ),
            (r#"{"extract":{"memory_budget_gib":0}}"#, MemoryBudget::Off),
            (
                r#"{"extract":{"memory_budget_gib":null}}"#,
                MemoryBudget::Off,
            ),
        ] {
            let c = Config::from_json(json).unwrap();
            assert_eq!(c.extract.memory_budget_gib, want, "{json}");
            assert_eq!(c.canonical_json(), canon, "{json}");
        }
        for bad in [
            r#"{"extract":{"memory_budget_gib":-1}}"#,
            r#"{"extract":{"memory_budget_gib":"half"}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad}");
        }
        let hb = Config::from_json(r#"{"extract":{"hit_budget_gib":8}}"#).unwrap();
        assert_eq!(hb.extract.hit_budget_gib, Some(8.0));
        assert_eq!(hb.canonical_json(), canon);
        assert!(Config::from_json(r#"{"extract":{"hit_budget_gib":0}}"#).is_ok());
        for bad in [
            r#"{"extract":{"hit_budget_gib":-1}}"#,
            r#"{"convert":{"isolation_half_width":0}}"#,
            r#"{"convert":{"isolation_half_width":-1.9}}"#,
            r#"{"extract":{"max_footprint_gib":-1}}"#,
        ] {
            assert!(refused_standalone(bad), "{bad} must be refused");
        }
    }

    /// `retrace.q1_repick_peaks` is omitted at its default (5), part of the identity when set,
    /// handed to extract only with the re-pick, and refused without it.
    #[test]
    fn the_q1_repick_peaks_key_leaves_the_default_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.retrace.q1_repick_peaks, Q1_REPICK_PEAKS);
        assert_eq!(d.extract.q1_repick_peaks, Q1_REPICK_PEAKS);
        let canon = d.canonical_json();
        assert!(!canon.contains("q1_repick_peaks"), "{canon}");
        let base = r#""rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true}"#;
        let five = Config::from_json(&format!(
            r#"{{{base},"retrace":{{"q1_repick":true,"q1_repick_peaks":5}}}}"#
        ))
        .unwrap();
        assert!(!five.canonical_json().contains("q1_repick_peaks"));
        let none = Config::from_json(&format!(
            r#"{{{base},"retrace":{{"q1_repick":true,"q1_repick_peaks":0}}}}"#
        ))
        .unwrap();
        assert_eq!(none.retrace.q1_repick_peaks, 0);
        assert!(none.canonical_json().contains(r#""q1_repick_peaks":0"#));
        assert!(refused_standalone(r#"{"retrace":{"q1_repick_peaks":0}}"#));
    }

    /// `quant.q1_cycle_halfwidth` (phase 4 of the ZT Scan plan) is omitted at its default,
    /// part of the identity when set, reads the sweep (`reads_q1_sweep`) without any other
    /// key, and is refused without the scan form of the fixed window or with the scale that
    /// also chooses a per-candidate half-width.
    #[test]
    fn the_q1_cycle_halfwidth_key_leaves_the_default_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.quant.q1_cycle_halfwidth, None);
        assert!(!d.quant.reads_q1_sweep());
        let canon = d.canonical_json();
        assert!(!canon.contains("q1_cycle_halfwidth"), "{canon}");
        let zero = Config::from_json(r#"{"quant":{"q1_cycle_halfwidth":0}}"#).unwrap();
        assert_eq!(zero.canonical_json(), canon);
        let on = Config::from_json(r#"{"quant":{"q1_cycle_halfwidth":3}}"#).unwrap();
        assert_eq!(on.quant.q1_cycle_halfwidth, Some(3));
        assert!(on.quant.reads_q1_sweep());
        assert!(on.canonical_json().contains(r#""q1_cycle_halfwidth":3"#));
        // With the per-fragment quantification it counts that key's cycle values.
        assert!(Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":true},"extract":{"q1_fragments":true},
                "quant":{"q1_fragments":true,"q1_cycle_halfwidth":4}}"#
        )
        .is_ok());
        for bad in [
            r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_scan_halfwidth":0,
                "fragment_selection":"predicted","window_centre":"apex"}}"#,
            r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_window_s":5.0,
                "fragment_selection":"predicted","window_centre":"apex"}}"#,
            r#"{"quant":{"q1_cycle_halfwidth":3,"fixed_scan_halfwidth_scale":2.5,
                "baseline_subtract":true,"baseline_source":"experiment"}}"#,
        ] {
            assert!(refused_standalone(bad), "{bad} must be refused");
        }
    }

    /// The automatic ZT Scan keys and their spellings: `"auto"`, `true` or `false` (a number
    /// or `"auto"` for the half-width and the cycle window); `"auto"` and off never reach the
    /// canonical configuration, on does, as `true`.
    #[test]
    fn the_ztscan_switches_parse_auto_true_and_false() {
        let d = Config::default();
        assert!(d.rt_im_train.q1_calibrate.is_auto());
        assert!(d.extract.q1_fragments.is_auto());
        assert!(d.features.q1_consistency.is_auto());
        assert!(d.retrace.q1_repick.is_auto());
        assert!(d.rescore.shadow_q1.is_auto());
        assert_eq!(d.quant.q1_cycle_halfwidth, None);
        assert_eq!(d.convert.isolation_half_width, None);
        assert!(d.retrace.is_default());
        let canon = d.canonical_json();
        for spelled in [
            r#"{"rt_im_train":{"q1_calibrate":"auto"},"extract":{"q1_fragments":"auto"},
                "features":{"q1_precursor":"auto","q1_consistency":"auto"},
                "retrace":{"q1_repick":"auto"},"rescore":{"shadow_q1":"auto"},
                "quant":{"q1_cycle_halfwidth":"auto"},"convert":{"isolation_half_width":"auto"}}"#,
            r#"{"quant":{"q1_cycle_halfwidth":null},"convert":{"isolation_half_width":null}}"#,
            r#"{"rt_im_train":{"q1_calibrate":false},"extract":{"q1_fragments":false},
                "features":{"q1_fragment_features":false,"q1_precursor":false,
                    "q1_multiscale":false,"q1_deconvolved":false,"q1_consistency":false},
                "retrace":{"q1_repick":false},"rescore":{"shadow_q1":false},
                "quant":{"q1_cycle_halfwidth":0}}"#,
        ] {
            let c = Config::from_json(spelled).unwrap();
            assert_eq!(c.canonical_json(), canon, "{spelled}");
        }
        let off = Config::from_json(r#"{"retrace":{"q1_repick":false}}"#).unwrap();
        assert!(off.retrace.q1_repick.is_off() && off.retrace.is_default());
        for bad in [
            r#"{"rt_im_train":{"q1_calibrate":"yes"}}"#,
            r#"{"rt_im_train":{"q1_calibrate":1}}"#,
            r#"{"quant":{"q1_cycle_halfwidth":"four"}}"#,
            r#"{"convert":{"isolation_half_width":"wide"}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
        let s = serde_json::to_string(&ZtSwitch::Auto).unwrap();
        assert_eq!(s, r#""auto""#);
        assert_eq!(
            serde_json::from_str::<ZtSwitch>(&s).unwrap(),
            ZtSwitch::Auto
        );
        assert_eq!(
            serde_json::from_str::<ZtSwitch>("true").unwrap(),
            ZtSwitch::On
        );
        assert_eq!(
            serde_json::from_str::<ZtSwitch>("false").unwrap(),
            ZtSwitch::Off
        );
    }

    /// `extract.q1_traces` is opt-in (`"auto"` resolves off on every input, `true` is kept):
    /// omitted from the canonical configuration unless on, and refused without the
    /// per-fragment decision it reads.
    #[test]
    fn the_cycle_trace_key_is_automatic() {
        let d = Config::default();
        assert!(d.extract.q1_traces.is_auto());
        let canon = d.canonical_json();
        assert!(!canon.contains("q1_traces"));
        let on = Config::from_json(r#"{"extract":{"q1_traces":true}}"#).unwrap();
        let oc = on.canonical_json();
        assert!(oc.contains(r#""q1_traces":true"#));
        let mut auto = Config::default();
        auto.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
            .unwrap();
        assert!(auto.extract.q1_traces.is_off() && auto.extract.q1_fragments.on());
        assert!(!auto.canonical_json().contains("q1_traces"));
        let mut none = Config::default();
        none.resolve_ztscan(ZtScanInputs::None).unwrap();
        assert!(none.extract.q1_traces.is_off());
        assert_eq!(none.canonical_json(), canon);
        let mut off = Config::from_json(r#"{"extract":{"q1_traces":false}}"#).unwrap();
        off.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
            .unwrap();
        assert!(off.extract.q1_traces.is_off() && off.extract.q1_fragments.on());
        assert!(
            Config::from_json(r#"{"extract":{"q1_fragments":false,"q1_traces":true}}"#).is_err()
        );
        let mut zt = Config::from_json(r#"{"extract":{"q1_traces":true}}"#).unwrap();
        zt.resolve_ztscan(ZtScanInputs::All { half_width: 1.9 })
            .unwrap();
        assert!(zt.extract.q1_traces.on() && zt.extract.q1_fragments.on());
    }

    /// A search without a ZT Scan input resolves every automatic key off and keeps the
    /// configuration hash it had before the keys were automatic; a key that asks for the
    /// analysis is refused, naming itself; an explicit off is accepted.
    #[test]
    fn a_search_without_ztscan_input_resolves_the_keys_off_and_keeps_its_hash() {
        let plain = r#"{"features":{"set":"extended"},"rescore":{"folds":5}}"#;
        let before = Config::from_json(plain).unwrap().canonical_json();
        let mut c = Config::from_json(plain).unwrap();
        assert!(c.resolve_ztscan(ZtScanInputs::None).unwrap().is_empty());
        assert!(c.rt_im_train.q1_calibrate.is_off());
        assert!(c.extract.q1_fragments.is_off());
        assert!(c.features.q1_consistency.is_off());
        assert!(c.retrace.q1_repick.is_off());
        assert_eq!(c.quant.q1_cycle_halfwidth, Some(0));
        assert_eq!(c.convert.isolation_half_width, None);
        assert_eq!(c.canonical_json(), before);
        for (json, key) in [
            (
                r#"{"rt_im_train":{"q1_calibrate":true}}"#,
                "rt_im_train.q1_calibrate",
            ),
            (
                r#"{"features":{"q1_consistency":true}}"#,
                "features.q1_consistency",
            ),
            (
                r#"{"quant":{"q1_cycle_halfwidth":4}}"#,
                "quant.q1_cycle_halfwidth",
            ),
            (
                r#"{"retrace":{"q1_repick_peaks":2}}"#,
                "retrace.q1_repick_peaks",
            ),
            (r#"{"extract":{"q1_traces":true}}"#, "extract.q1_traces"),
        ] {
            let mut c = Config::from_json(json).unwrap();
            let e = c
                .resolve_ztscan(ZtScanInputs::None)
                .unwrap_err()
                .to_string();
            assert!(e.contains(key) && e.contains("no input"), "{json}: {e}");
        }
        // The half-width alone is a reading key, harmless on a file that states its windows.
        let mut hw = Config::from_json(r#"{"convert":{"isolation_half_width":2.0}}"#).unwrap();
        assert!(hw.resolve_ztscan(ZtScanInputs::None).is_ok());
        let mut off = Config::from_json(
            r#"{"rt_im_train":{"q1_calibrate":false},"quant":{"q1_cycle_halfwidth":0}}"#,
        )
        .unwrap();
        assert!(off.resolve_ztscan(ZtScanInputs::None).is_ok());
    }

    /// Every input a ZT Scan run: the half-width is the census's suggestion and every
    /// automatic key is on, so the imported-library recipe resolves to exactly the canonical
    /// configuration of the shipped ZT Scan recipe (which sets the keys explicitly). An
    /// explicit off is kept and takes what needs it along, with a warning.
    #[test]
    fn a_ztscan_search_resolves_the_imported_library_recipe_to_the_ztscan_recipe() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../..");
        let read = |name: &str| std::fs::read_to_string(format!("{root}/configs/examples/{name}"));
        let (Ok(lib), Ok(zt)) = (read("diann-library.json"), read("ztscan.json")) else {
            return; // absent in some checkout layouts; `shipped_configs_parse` insists
        };
        let all = ZtScanInputs::All { half_width: 1.9 };
        let mut plain = Config::from_json(&lib).unwrap();
        assert!(plain.resolve_ztscan(all).unwrap().is_empty());
        let mut recipe = Config::from_json(&zt).unwrap();
        assert!(recipe.resolve_ztscan(all).unwrap().is_empty());
        assert_eq!(plain.canonical_json(), recipe.canonical_json());
        assert_eq!(plain.convert.isolation_half_width, Some(1.9));
        assert_eq!(
            plain.quant.q1_cycle_halfwidth,
            Some(ZTSCAN_Q1_CYCLE_HALFWIDTH)
        );
        // The recipe asks for exactly the automatic keys (and the half-width).
        let asked = Config::from_json(&zt).unwrap().ztscan_keys_on();
        assert_eq!(
            asked,
            [
                "rt_im_train.q1_calibrate",
                "extract.q1_fragments",
                "features.q1_fragment_features",
                "features.q1_precursor",
                "features.q1_multiscale",
                "features.q1_deconvolved",
                "features.q1_consistency",
                "retrace.q1_repick",
                "rescore.shadow_q1",
                "quant.q1_cycle_halfwidth",
            ]
        );
        // A half-width given explicitly is kept.
        let mut own = Config::from_json(r#"{"convert":{"isolation_half_width":2.3}}"#).unwrap();
        own.resolve_ztscan(all).unwrap();
        assert_eq!(own.convert.isolation_half_width, Some(2.3));
        // Everything off by request: the reading of section 2 of docs/37, the half-width
        // alone, which hashes as the half-width alone always did.
        let off = r#"{"rt_im_train":{"q1_calibrate":false},"extract":{"q1_fragments":false,
            "q1_traces":false},
            "features":{"set":"extended","q1_fragment_features":false,"q1_precursor":false,
                "q1_multiscale":false,"q1_deconvolved":false,"q1_consistency":false},
            "retrace":{"q1_repick":false},"rescore":{"shadow_q1":false},
            "quant":{"q1_cycle_halfwidth":0}}"#;
        let mut c = Config::from_json(off).unwrap();
        assert!(c.resolve_ztscan(all).unwrap().is_empty());
        let base = Config::from_json(
            r#"{"features":{"set":"extended"},"convert":{"isolation_half_width":1.9}}"#,
        )
        .unwrap();
        assert_eq!(c.canonical_json(), base.canonical_json());
        // One key off by request takes what reads it along, with a warning naming them.
        let mut c = Config::from_json(
            r#"{"features":{"set":"extended"},
            "extract":{"q1_fragments":false}}"#,
        )
        .unwrap();
        let notes = c.resolve_ztscan(all).unwrap();
        assert!(c.rt_im_train.q1_calibrate.is_off() && c.features.q1_consistency.is_off());
        assert!(c.retrace.q1_repick.is_off() && c.rescore.shadow_q1.is_off());
        assert_eq!(c.quant.q1_cycle_halfwidth, Some(ZTSCAN_Q1_CYCLE_HALFWIDTH));
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("features.q1_consistency (it needs extract.q1_fragments)"));
        // An explicit key with an automatic prerequisite works on ZT Scan input.
        let mut c =
            Config::from_json(r#"{"features":{"set":"extended","q1_consistency":true}}"#).unwrap();
        c.resolve_ztscan(all).unwrap();
        assert!(c.extract.q1_fragments.on() && c.rt_im_train.q1_calibrate.on());
    }

    /// On ZT Scan input a setting that rules a key out keeps that key off, with a warning,
    /// and an explicit request that conflicts is refused as before.
    #[test]
    fn a_ztscan_search_keeps_off_what_the_configuration_rules_out() {
        let all = ZtScanInputs::All { half_width: 1.9 };
        // Window groups: the calibration needs the whole sweep, so the analysis is off.
        let mut g = Config::from_json(r#"{"groups":{"window_groups":4}}"#).unwrap();
        let notes = g.resolve_ztscan(all).unwrap();
        assert!(g.rt_im_train.q1_calibrate.is_off() && g.extract.q1_fragments.is_off());
        assert_eq!(g.quant.q1_cycle_halfwidth, Some(0));
        assert_eq!(g.convert.isolation_half_width, Some(1.9));
        assert!(notes[0].contains("groups.window_groups > 1"), "{notes:?}");
        // Not the extended set: the feature families stay off, the rest is on.
        let mut m = Config::default();
        let notes = m.resolve_ztscan(all).unwrap();
        assert!(m.extract.q1_fragments.on() && m.retrace.q1_repick.on());
        assert!(m.features.q1_fragment_features.is_off());
        assert!(notes[0].contains("features.set = extended"), "{notes:?}");
        // The re-pick's and the shadow test's exclusions.
        let mut r = Config::from_json(
            r#"{"features":{"set":"extended"},"extract":{"apex_refine_intensity":true},
                "rescore":{"shadow_min_shared":0}}"#,
        )
        .unwrap();
        r.resolve_ztscan(all).unwrap();
        assert!(r.retrace.q1_repick.is_off() && r.rescore.shadow_q1.is_off());
        assert!(r.features.q1_consistency.on());
        // A fixed window other than the scan form keeps the cycle window off.
        let mut q = Config::from_json(
            r#"{"quant":{"fixed_window_s":5.0,"fragment_selection":"predicted",
                "window_centre":"apex"}}"#,
        )
        .unwrap();
        q.resolve_ztscan(all).unwrap();
        assert_eq!(q.quant.q1_cycle_halfwidth, Some(0));
        // Explicit requests that conflict are refused.
        let mut x = Config::from_json(
            r#"{"retrace":{"q1_repick":true},"extract":{"apex_refine_intensity":true}}"#,
        );
        assert!(x.is_err() || x.as_mut().unwrap().resolve_ztscan(all).is_err());
    }

    /// Some inputs ZT Scan runs and some not: every automatic key off with a warning that
    /// recommends separate searches, the half-width still set so the ZT Scan files can be
    /// read, and an explicit request refused.
    #[test]
    fn a_mixed_experiment_resolves_the_analysis_off_and_reads_the_ztscan_files() {
        let mixed = ZtScanInputs::Mixed {
            half_width: 1.9,
            zt: 1,
            total: 2,
        };
        let mut c = Config::from_json(r#"{"features":{"set":"extended"}}"#).unwrap();
        let notes = c.resolve_ztscan(mixed).unwrap();
        assert!(c.rt_im_train.q1_calibrate.is_off() && c.features.q1_consistency.is_off());
        assert_eq!(c.quant.q1_cycle_halfwidth, Some(0));
        assert_eq!(c.convert.isolation_half_width, Some(1.9));
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("1 of its 2 inputs") && notes[0].contains("separately"));
        let mut on = Config::from_json(r#"{"extract":{"q1_fragments":true}}"#).unwrap();
        let e = on.resolve_ztscan(mixed).unwrap_err().to_string();
        assert!(
            e.contains("extract.q1_fragments") && e.contains("1 of its 2"),
            "{e}"
        );
        let mut off = Config::from_json(r#"{"extract":{"q1_fragments":false}}"#).unwrap();
        assert!(off.resolve_ztscan(mixed).is_ok());
    }

    /// The cross-run quant keys are omitted from the canonical configuration at their
    /// defaults, so the default config hash is the one it was before they existed; a
    /// non-default value is part of the configuration's identity.
    #[test]
    fn cross_run_quant_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        let canon = d.canonical_json();
        for key in ["baseline_source", "fixed_scan_halfwidth_scale"] {
            assert!(!canon.contains(key), "{key} in {canon}");
        }
        assert!(!QuantConfig::previous_defaults().needs_cross_run_fit());
        let explicit = Config::from_json(
            r#"{"quant":{"baseline_source":"run","fixed_scan_halfwidth_scale":0.0}}"#,
        )
        .unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        let set = Config::from_json(
            r#"{"quant":{"fragment_selection":"cross_run","baseline_subtract":true,
                "baseline_source":"experiment","fixed_scan_halfwidth_scale":2.5}}"#,
        )
        .unwrap();
        let c = set.canonical_json();
        assert!(c.contains(r#""fragment_selection":"cross_run""#), "{c}");
        assert!(c.contains(r#""baseline_source":"experiment""#), "{c}");
        assert!(c.contains(r#""fixed_scan_halfwidth_scale":2.5"#), "{c}");
    }

    /// `quant.fragment_detail` is off by default and absent from the canonical configuration
    /// there, so a configuration that does not set it keeps its hash; set, it is part of it.
    #[test]
    fn fragment_detail_is_off_by_default_and_out_of_the_canonical_json() {
        let d = Config::default();
        assert!(!d.quant.fragment_detail);
        let canon = d.canonical_json();
        assert!(!canon.contains("fragment_detail"), "{canon}");
        let explicit = Config::from_json(r#"{"quant":{"fragment_detail":false}}"#).unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        let on = Config::from_json(r#"{"quant":{"fragment_detail":true}}"#).unwrap();
        assert!(on.quant.fragment_detail);
        assert!(on.validate().is_ok());
        let c = on.canonical_json();
        assert!(c.contains(r#""fragment_detail":true"#), "{c}");
        assert_ne!(c, canon);
    }

    /// The profile-centred window, the pattern rules and the stable-set normalisation parse,
    /// stay out of the canonical configuration at their defaults, and are refused where their
    /// window or their inputs do not exist.
    #[test]
    fn pattern_rules_window_centre_and_stable_set_parse_and_validate() {
        let d = Config {
            quant: QuantConfig::previous_defaults(),
            ..Config::default()
        };
        let canon = d.canonical_json();
        for key in [
            "window_centre",
            "normalisation_rank",
            "normalisation_lfq",
            "pattern",
        ] {
            assert!(!canon.contains(key), "{key} in {canon}");
        }
        assert!(!d.quant.lfq_reads_normalised() || d.quant.normalisation.is_off());
        let c = Config::from_json(
            r#"{"quant":{"fragment_selection":"pattern_fit","window_centre":"profile",
                "normalisation":"stable_set","normalisation_rank":1}}"#,
        )
        .unwrap();
        assert_eq!(c.quant.fragment_selection, FragmentSelection::PatternFit);
        assert_eq!(c.quant.window_centre, WindowCentre::Profile);
        assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
        assert!(c.quant.needs_cross_run_fit());
        assert!(c.quant.fragment_selection.ranks_by_predicted());
        assert!(!c.quant.fragment_selection.uses_cross_run_weights());
        // MaxLFQ reads the stable-set quantities only when asked to.
        assert!(!c.quant.lfq_reads_normalised());
        let cj = c.canonical_json();
        for key in [
            r#""fragment_selection":"pattern_fit""#,
            r#""window_centre":"profile""#,
            r#""normalisation":"stable_set""#,
            r#""normalisation_rank":1"#,
        ] {
            assert!(cj.contains(key), "{key} missing from {cj}");
        }
        let p = Config::from_json(r#"{"quant":{"fragment_selection":"pattern_profile"}}"#).unwrap();
        assert!(p.quant.fragment_selection.uses_pattern_fit());
        assert!(p.quant.needs_cross_run_fit());
        let off: QuantConfig =
            serde_json::from_str(r#"{"normalisation":"off","normalisation_lfq":true}"#).unwrap();
        assert!(!off.lfq_reads_normalised());
        let on: QuantConfig =
            serde_json::from_str(r#"{"normalisation":"stable_set","normalisation_lfq":true}"#)
                .unwrap();
        assert!(on.lfq_reads_normalised());
        for bad in [
            r#"{"quant":{"normalisation_rank":0}}"#,
            r#"{"quant":{"window_centre":"profile","fixed_scan_halfwidth":0}}"#,
            r#"{"quant":{"window_centre":"profile","fixed_window_s":5.0}}"#,
            r#"{"quant":{"fragment_selection":"pattern_fit","fixed_scan_halfwidth":0}}"#,
            r#"{"quant":{"fragment_selection":"pattern_fit","baseline_subtract":true}}"#,
            r#"{"quant":{"fragment_selection":"pattern_profile","interference_envelope":true}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} accepted");
        }
        assert!(Config::from_json(r#"{"quant":{"window_centre":"apex_rt"}}"#).is_err());
    }

    /// Each of the three keys alone is the trigger of the cross-run step, and nothing else is.
    #[test]
    fn needs_cross_run_fit_is_any_of_the_three_keys() {
        let mut q = QuantConfig::default();
        // The default pattern fit is one of them.
        assert!(q.needs_cross_run_fit());
        q.fragment_selection = FragmentSelection::ObservedArea;
        assert!(!q.needs_cross_run_fit());
        q.fragment_selection = FragmentSelection::Predicted;
        q.baseline_subtract = BaselineSubtract::On;
        q.baseline_quantile = 0.6;
        assert!(!q.needs_cross_run_fit());
        q.fragment_selection = FragmentSelection::CrossRun;
        assert!(q.needs_cross_run_fit());
        let mut q = QuantConfig {
            baseline_source: BaselineSource::Experiment,
            fragment_selection: FragmentSelection::ObservedArea,
            ..QuantConfig::default()
        };
        assert!(q.needs_cross_run_fit());
        q.baseline_source = BaselineSource::Run;
        q.fixed_scan_halfwidth_scale = 2.5;
        assert!(q.needs_cross_run_fit());
    }

    /// The canonical quant section of the defaults before 2026-11-07, as a manifest of that
    /// time records it (main 69468bb, with `q_filter` at its default).
    const PREVIOUS_DEFAULT_QUANT: &str = r#""quant":{"q_threshold":0.01,"top_n_fragments":3,"top_n_peptides":3,"rollup":"top_n_sum","bound_peak":true,"peak_fraction":0.16666666666666666,"peak_grace":1,"peak_window_mode":"per_candidate","reliable_q":0.001,"q_filter":"peptide_q","interference_envelope":false,"fragment_selection":"observed_area","fixed_scan_halfwidth":3,"baseline_subtract":false,"baseline_flank_scans":12,"baseline_quantile":0.25,"fixed_window_s":0.0}"#;

    /// A configuration that sets the four previous defaults explicitly quantifies with the
    /// previous values and keeps the previous canonical configuration, hence the previous
    /// config hash, byte for byte.
    #[test]
    fn the_previous_quant_defaults_are_reproduced_by_setting_them() {
        let legacy = Config::from_json(
            r#"{"quant":{"window_centre":"apex","fragment_selection":"observed_area",
                "baseline_subtract":false,"normalisation":"off"}}"#,
        )
        .unwrap();
        let prev = QuantConfig::previous_defaults();
        assert_eq!(
            serde_json::to_value(&legacy.quant).unwrap(),
            serde_json::to_value(&prev).unwrap()
        );
        assert_eq!(legacy.quant.window_centre, WindowCentre::Apex);
        assert_eq!(legacy.quant.baseline_subtract, BaselineSubtract::Off);
        assert!(legacy.quant.normalisation.is_off());
        assert!(!legacy.quant.needs_cross_run_fit());
        let canon = legacy.canonical_json();
        assert!(canon.contains(PREVIOUS_DEFAULT_QUANT), "{canon}");
        let built = Config {
            quant: prev,
            ..Config::default()
        };
        assert_eq!(built.canonical_json(), canon);
        // The new defaults are part of the canonical configuration.
        let d = Config::default().canonical_json();
        for key in [
            r#""fragment_selection":"pattern_fit""#,
            r#""baseline_subtract":"auto""#,
            r#""normalisation":"stable_set""#,
            r#""window_centre":"profile""#,
        ] {
            assert!(d.contains(key), "{key} missing from {d}");
        }
        assert!(!d.contains("baseline_auto_zero_share"), "{d}");
        assert!(!d.contains("explicit"), "{d}");
        let t = Config::from_json(r#"{"quant":{"baseline_auto_zero_share":0.5}}"#).unwrap();
        assert!(t
            .canonical_json()
            .contains(r#""baseline_auto_zero_share":0.5"#));
    }

    /// `baseline_subtract` reads `true`, `false` and `"auto"`, writes them back, and refuses
    /// anything else; the threshold of `"auto"` is a share.
    #[test]
    fn baseline_subtract_reads_a_bool_or_auto() {
        for (text, want) in [
            ("true", BaselineSubtract::On),
            ("false", BaselineSubtract::Off),
            (r#""auto""#, BaselineSubtract::Auto),
        ] {
            let q: QuantConfig =
                serde_json::from_str(&format!(r#"{{"baseline_subtract":{text}}}"#)).unwrap();
            assert_eq!(q.baseline_subtract, want, "{text}");
            assert_eq!(serde_json::to_string(&want).unwrap(), text);
        }
        for bad in [r#""on""#, "1", "null"] {
            assert!(
                serde_json::from_str::<QuantConfig>(&format!(r#"{{"baseline_subtract":{bad}}}"#))
                    .is_err(),
                "{bad}"
            );
        }
        for bad in ["-0.1", "1.5"] {
            let j = format!(r#"{{"quant":{{"baseline_auto_zero_share":{bad}}}}}"#);
            assert!(Config::from_json(&j).is_err(), "{j}");
        }
        // The experiment background still needs an explicit true.
        assert!(Config::from_json(r#"{"quant":{"baseline_source":"experiment"}}"#).is_err());
        assert!(Config::from_json(
            r#"{"quant":{"baseline_subtract":"auto","baseline_source":"experiment"}}"#
        )
        .is_err());
    }

    /// A default of the recipe that the rest of the configuration rules out gives way to the
    /// previous default; the same key set explicitly is refused instead.
    #[test]
    fn the_recipe_defaults_give_way_where_the_configuration_rules_them_out() {
        let r = |j: &str| Config::from_json(j).unwrap().quant;
        let q = r(r#"{"quant":{"fixed_window_s":5.0}}"#);
        assert_eq!(q.window_centre, WindowCentre::Apex);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        let q = r(r#"{"quant":{"fixed_scan_halfwidth":0}}"#);
        assert_eq!(q.window_centre, WindowCentre::Apex);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        let q = r(r#"{"quant":{"interference_envelope":true}}"#);
        assert_eq!(q.window_centre, WindowCentre::Profile);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        let q = r(r#"{"quant":{"baseline_subtract":true}}"#);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        // The experiment background combines with the pattern fit.
        let q = r(r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment"}}"#);
        assert_eq!(q.fragment_selection, FragmentSelection::PatternFit);
        let q = r(r#"{"groups":{"window_groups":2}}"#);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        assert!(!q.needs_cross_run_fit());
        let q = r(r#"{"experiment":{"rt_library_scope":"per_run"}}"#);
        assert_eq!(q.fragment_selection, FragmentSelection::ObservedArea);
        let q = r(r#"{"quant":{"normalisation_scope":"condition"}}"#);
        assert!(q.normalisation.is_off());
        // An explicit rule other than a pattern rule keeps the apex window, silently: a
        // configuration that chose `observed_area` or the diaPASEF recipe's `cross_run`
        // quantifies as it did.
        for rule in ["observed_area", "predicted", "cross_run"] {
            let q = r(&format!(r#"{{"quant":{{"fragment_selection":"{rule}"}}}}"#));
            assert_eq!(q.window_centre, WindowCentre::Apex, "{rule}");
        }
        let q = r(r#"{"quant":{"fragment_selection":"predicted","window_centre":"profile"}}"#);
        assert_eq!(q.window_centre, WindowCentre::Profile);
        let q = r(r#"{"quant":{"fragment_selection":"pattern_profile"}}"#);
        assert_eq!(q.window_centre, WindowCentre::Profile);
        // Nothing to resolve in the defaults.
        let mut d = Config::default();
        assert!(d.resolve_quant_recipe().is_empty());
        // Explicit keys are left alone, and validation refuses what does not combine.
        for bad in [
            r#"{"quant":{"fragment_selection":"pattern_fit","fixed_window_s":5.0}}"#,
            r#"{"quant":{"window_centre":"profile","fixed_scan_halfwidth":0}}"#,
            r#"{"quant":{"fragment_selection":"pattern_fit","interference_envelope":true}}"#,
            r#"{"quant":{"fragment_selection":"pattern_fit","baseline_subtract":true}}"#,
            r#"{"quant":{"normalisation":"stable_set","normalisation_scope":"condition"}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} accepted");
        }
        let g = Config::from_json(
            r#"{"quant":{"fragment_selection":"pattern_fit"},"groups":{"window_groups":2}}"#,
        )
        .unwrap();
        assert_eq!(g.quant.fragment_selection, FragmentSelection::PatternFit);
        assert!(g.quant.explicit.fragment_selection);
    }

    /// The recipe under each normalisation scope. `all` and `none` resolve nothing and keep
    /// their canonical configuration; `condition` with the recipe keys unset turns only the
    /// stable-set step off, keeps the profile window, the pattern fit and the `"auto"`
    /// background, and records why; explicit keys are kept as given, and an explicit
    /// `stable_set` with `condition` is refused.
    #[test]
    fn the_recipe_under_each_normalisation_scope() {
        let recipe = |q: &QuantConfig| {
            (
                q.window_centre,
                q.fragment_selection,
                q.baseline_subtract,
                q.normalisation,
            )
        };
        let default = recipe(&Config::default().quant);
        assert_eq!(
            default,
            (
                WindowCentre::Profile,
                FragmentSelection::PatternFit,
                BaselineSubtract::Auto,
                CrossRunNormalisation::StableSet
            )
        );
        for scope in ["all", "none"] {
            let j = format!(r#"{{"quant":{{"normalisation_scope":"{scope}"}}}}"#);
            let c = Config::from_json(&j).unwrap();
            assert_eq!(recipe(&c.quant), default, "{scope}");
            assert!(c.quant.resolved.is_empty(), "{scope}");
            // Resolution changes nothing the hash reads: the parsed configuration hashes as
            // the unresolved one does.
            let raw: Config = serde_json::from_str(&j).unwrap();
            assert_eq!(c.canonical_json(), raw.canonical_json(), "{scope}");
        }
        assert_eq!(
            Config::from_json(r#"{"quant":{"normalisation_scope":"all"}}"#)
                .unwrap()
                .canonical_json(),
            Config::default().canonical_json()
        );
        // `condition`, recipe keys unset: only the stable-set step gives way.
        let c = Config::from_json(r#"{"quant":{"normalisation_scope":"condition"}}"#).unwrap();
        assert_eq!(
            recipe(&c.quant),
            (
                WindowCentre::Profile,
                FragmentSelection::PatternFit,
                BaselineSubtract::Auto,
                CrossRunNormalisation::Off
            )
        );
        assert!(c.quant.needs_cross_run_fit());
        assert_eq!(c.quant.resolved.len(), 1, "{:?}", c.quant.resolved);
        let r = &c.quant.resolved[0];
        assert_eq!(
            (r.key.as_str(), r.value.as_str(), r.default.as_str()),
            ("normalisation", "off", "stable_set")
        );
        assert!(
            r.reason.contains("normalisation_scope = condition"),
            "{r:?}"
        );
        assert!(r.reason.contains("within each condition"), "{r:?}");
        let rec = serde_json::to_value(&c.quant.resolved).unwrap();
        assert_eq!(rec[0]["key"], "normalisation");
        assert_eq!(rec[0]["value"], "off");
        // The record is not configuration.
        assert!(!c.canonical_json().contains("resolved"));
        // A second resolution finds nothing more and keeps the record.
        let mut again = c.clone();
        assert!(again.resolve_quant_recipe().is_empty());
        assert_eq!(again.quant.resolved, c.quant.resolved);
        // `condition` with explicit recipe keys: kept as given, nothing recorded but the
        // normalisation where it is unset.
        let c = Config::from_json(
            r#"{"quant":{"normalisation_scope":"condition","normalisation":"off",
                "window_centre":"profile","fragment_selection":"pattern_fit",
                "baseline_subtract":"auto"}}"#,
        )
        .unwrap();
        assert_eq!(
            recipe(&c.quant),
            (
                WindowCentre::Profile,
                FragmentSelection::PatternFit,
                BaselineSubtract::Auto,
                CrossRunNormalisation::Off
            )
        );
        assert!(c.quant.resolved.is_empty());
        let c = Config::from_json(
            r#"{"quant":{"normalisation_scope":"condition","window_centre":"apex",
                "fragment_selection":"observed_area","baseline_subtract":false}}"#,
        )
        .unwrap();
        assert_eq!(
            recipe(&c.quant),
            (
                WindowCentre::Apex,
                FragmentSelection::ObservedArea,
                BaselineSubtract::Off,
                CrossRunNormalisation::Off
            )
        );
        assert_eq!(c.quant.resolved.len(), 1);
        assert_eq!(c.quant.resolved[0].key, "normalisation");
        // Under `all` and `none` explicit keys are kept and nothing is recorded.
        for scope in ["all", "none"] {
            let c = Config::from_json(&format!(
                r#"{{"quant":{{"normalisation_scope":"{scope}","normalisation":"stable_set",
                    "window_centre":"apex","fragment_selection":"observed_area"}}}}"#
            ))
            .unwrap();
            assert_eq!(c.quant.normalisation, CrossRunNormalisation::StableSet);
            assert_eq!(c.quant.window_centre, WindowCentre::Apex);
            assert!(c.quant.resolved.is_empty(), "{scope}");
        }
        // An explicit stable-set step under `condition` is refused, and the error says how to
        // keep the rest of the recipe.
        let e = Config::from_json(
            r#"{"quant":{"normalisation_scope":"condition","normalisation":"stable_set"}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("Leave quant.normalisation unset"), "{e}");
        assert!(!e.contains("  "), "{e}");
        // The other replacements are recorded as well; the one a non-pattern rule makes of the
        // window is recorded without a warning.
        let mut c: Config = serde_json::from_str(r#"{"quant":{"fixed_window_s":5.0}}"#).unwrap();
        let notes = c.resolve_quant_recipe();
        assert_eq!(notes.len(), 2, "{notes:?}");
        let keys: Vec<&str> = c.quant.resolved.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["window_centre", "fragment_selection"]);
        assert!(
            notes[1].starts_with(
                "quant.fragment_selection = observed_area in place of the default pattern_fit: "
            ),
            "{}",
            notes[1]
        );
        let mut c: Config =
            serde_json::from_str(r#"{"quant":{"fragment_selection":"predicted"}}"#).unwrap();
        c.quant.explicit = quant_explicit_keys(r#"{"quant":{"fragment_selection":"predicted"}}"#);
        assert!(c.resolve_quant_recipe().is_empty());
        assert_eq!(c.quant.resolved.len(), 1);
        assert_eq!(c.quant.resolved[0].key, "window_centre");
    }

    /// The dependencies between the cross-run keys are refused at load, each naming the key
    /// it needs.
    #[test]
    fn cross_run_quant_key_dependencies_are_validated() {
        for (bad, needle) in [
            (
                r#"{"quant":{"baseline_source":"experiment"}}"#,
                "baseline_subtract",
            ),
            (
                r#"{"quant":{"baseline_subtract":true,"fixed_scan_halfwidth_scale":2.5}}"#,
                "baseline_source = experiment",
            ),
            (
                r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                    "fixed_scan_halfwidth_scale":2.5,"fixed_scan_halfwidth":0}}"#,
                "scan form",
            ),
            (
                r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                    "fixed_scan_halfwidth_scale":2.5,"fixed_window_s":4.0}}"#,
                "scan form",
            ),
            (
                r#"{"quant":{"fixed_scan_halfwidth_scale":-1.0}}"#,
                "finite and >= 0",
            ),
        ] {
            let err = Config::from_json(bad).unwrap_err().to_string();
            assert!(err.contains(needle), "{bad}: {err}");
        }
        for good in [
            r#"{"quant":{"fragment_selection":"cross_run"}}"#,
            r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment"}}"#,
            r#"{"quant":{"baseline_subtract":true,"baseline_source":"experiment",
                "fixed_scan_halfwidth":4,"fixed_scan_halfwidth_scale":2.5}}"#,
        ] {
            assert!(Config::from_json(good).is_ok(), "{good}");
        }
    }

    /// The seed and calibration keys of the diaPASEF work are omitted from the canonical
    /// configuration at their defaults, so a configuration that does not set them keeps the
    /// config hash it had before they existed, and an explicit default changes nothing.
    #[test]
    fn seed_and_im_calibration_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        let canon = d.canonical_json();
        for key in [
            "count_fragments_once",
            "im_min_anchors_per_charge",
            "p_im",
            "im_window_multiplier",
            "im_window_min",
        ] {
            assert!(!canon.contains(key), "{key} in {canon}");
        }
        let explicit = Config::from_json(
            r#"{"search_seed":{"count_fragments_once":false},
                "rt_im_train":{"im_min_anchors_per_charge":50,"p_im":0.95,
                "im_window_multiplier":1.3,"im_window_min":0.005}}"#,
        )
        .unwrap();
        // The config hash is the hash of exactly this string.
        assert_eq!(explicit.canonical_json(), canon);
        for (json, key) in [
            (
                r#"{"search_seed":{"count_fragments_once":true}}"#,
                r#""count_fragments_once":true"#,
            ),
            (
                r#"{"rt_im_train":{"im_min_anchors_per_charge":20}}"#,
                r#""im_min_anchors_per_charge":20"#,
            ),
            (r#"{"rt_im_train":{"p_im":0.9}}"#, r#""p_im":0.9"#),
            (
                r#"{"rt_im_train":{"im_window_multiplier":1.5}}"#,
                r#""im_window_multiplier":1.5"#,
            ),
            (
                r#"{"rt_im_train":{"im_window_min":0.01}}"#,
                r#""im_window_min":0.01"#,
            ),
        ] {
            let c = Config::from_json(json).unwrap();
            assert!(c.canonical_json().contains(key), "{json}");
        }
        for bad in [
            r#"{"search_seed":{"count_fragments_once":true,"matcher":"bucketed"}}"#,
            r#"{"rt_im_train":{"p_im":0.0}}"#,
            r#"{"rt_im_train":{"p_im":1.5}}"#,
            r#"{"rt_im_train":{"im_window_multiplier":0.0}}"#,
            r#"{"rt_im_train":{"im_window_min":-0.1}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
    }

    /// `rt_im_train.anchor_x_filter` is omitted from the canonical configuration at its
    /// default, so the config hash of every configuration that does not set it is unchanged.
    #[test]
    fn the_anchor_x_filter_leaves_the_default_config_hash_alone() {
        let d = Config::default();
        assert!(!d.rt_im_train.anchor_x_filter);
        let canon = d.canonical_json();
        assert!(!canon.contains("anchor_x_filter"), "{canon}");
        let explicit = Config::from_json(r#"{"rt_im_train":{"anchor_x_filter":false}}"#).unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        let on = Config::from_json(r#"{"rt_im_train":{"anchor_x_filter":true}}"#).unwrap();
        assert!(on.canonical_json().contains(r#""anchor_x_filter":true"#));
    }

    /// The `localise` section is omitted from the canonical configuration while every key is
    /// at its default; the temperatures take a number or `"auto"` (stored as 0); the new keys
    /// parse and their out-of-range values are refused.
    #[test]
    fn localise_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        assert!(d.localise.is_default());
        let canon = d.canonical_json();
        assert!(!canon.contains("localise"), "{canon}");
        for explicit in [r#"{"localise":{}}"#, r#"{"localise":{"enabled":false}}"#] {
            assert_eq!(
                Config::from_json(explicit).unwrap().canonical_json(),
                canon,
                "{explicit}"
            );
        }
        let auto = Config::from_json(
            r#"{"localise":{"temperature":"auto","experiment_temperature":" AUTO "}}"#,
        )
        .unwrap();
        assert_eq!(auto.localise.fixed_temperature(), None);
        assert_eq!(auto.localise.fixed_experiment_temperature(), None);
        let fixed =
            Config::from_json(r#"{"localise":{"temperature":1.5,"experiment_temperature":2}}"#)
                .unwrap();
        assert_eq!(fixed.localise.fixed_temperature(), Some(1.5));
        assert_eq!(fixed.localise.fixed_experiment_temperature(), Some(2.0));
        let rules = Config::from_json(
            r#"{"localise":{"peak_rule":"apex_tolerance","combine_runs":false,
                "peak_valley_ratio":0}}"#,
        )
        .unwrap();
        assert_eq!(rules.localise.peak_rule, LocalisePeakRule::ApexTolerance);
        assert!(!rules.localise.combine_runs);
        let eb = Config::from_json(r#"{"localise":{"peak_rule":"elution_bounds"}}"#).unwrap();
        assert_eq!(eb.localise.peak_rule, LocalisePeakRule::ElutionBounds);
        for bad in [
            r#"{"localise":{"temperature":"warm"}}"#,
            r#"{"localise":{"temperature":-1}}"#,
            r#"{"localise":{"experiment_temperature":-0.5}}"#,
            r#"{"localise":{"peak_valley_ratio":1.0}}"#,
            r#"{"localise":{"peak_rule":"apex"}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
    }

    /// The `retrace` section is omitted from the canonical configuration while every key is
    /// at its default, so a configuration that does not set it keeps its config hash, and
    /// an explicit default section changes nothing.
    #[test]
    fn retrace_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        assert!(d.retrace.is_default());
        assert!(!d.retrace.enabled && !d.retrace.repick);
        assert!(d.retrace.ms1);
        assert_eq!(d.retrace.im_half_width, 0.015);
        let canon = d.canonical_json();
        assert!(!canon.contains("retrace"), "{canon}");
        for explicit in [
            r#"{"retrace":{}}"#,
            r#"{"retrace":{"enabled":false,"repick":false,"im_half_width":0.015,
                "ms1":true,"apex_features":false}}"#,
        ] {
            assert_eq!(
                Config::from_json(explicit).unwrap().canonical_json(),
                canon,
                "{explicit}"
            );
        }
        // A set key is written, alone: the other keys stay at their defaults and omitted.
        let on = Config::from_json(r#"{"retrace":{"enabled":true}}"#).unwrap();
        assert!(on
            .canonical_json()
            .contains(r#""retrace":{"enabled":true}"#));
        let narrow =
            Config::from_json(r#"{"retrace":{"enabled":true,"im_half_width":0.012}}"#).unwrap();
        assert!(narrow
            .canonical_json()
            .contains(r#""retrace":{"enabled":true,"im_half_width":0.012}"#));
        let no_ms1 = Config::from_json(r#"{"retrace":{"enabled":true,"ms1":false}}"#).unwrap();
        assert!(no_ms1.canonical_json().contains(r#""ms1":false"#));
        // The keys the IM branch had and this section does not.
        for gone in [
            r#"{"retrace":{"min_events":1}}"#,
            r#"{"retrace":{"ms1_im_half_width":0.015}}"#,
            r#"{"features":{"retrace_apex":true}}"#,
        ] {
            assert!(Config::from_json(gone).is_err(), "{gone} must be refused");
        }
    }

    /// The combinations `retrace` cannot run with are refused at load, with the key named.
    #[test]
    fn retrace_exclusions_are_refused_at_load() {
        let err = |json: &str| -> String {
            match Config::from_json(json) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("{json} must be refused"),
            }
        };
        // Keys that only act inside the stage need the stage.
        assert!(err(r#"{"retrace":{"repick":true}}"#).contains("retrace.enabled"));
        assert!(err(r#"{"retrace":{"im_half_width":0.0}}"#).contains("im_half_width"));
        assert!(err(r#"{"retrace":{"im_half_width":-0.01}}"#).contains("im_half_width"));
        // Grouped runs and scored alternative peaks.
        assert!(
            err(r#"{"retrace":{"enabled":true},"groups":{"window_groups":2}}"#)
                .contains("window_groups")
        );
        assert!(err(r#"{"retrace":{"enabled":true},
                "extract":{"retain_top_peaks":3,"promote_top_peaks":2}}"#)
        .contains("promote_top_peaks"));
        // The re-pick needs the top-K sidecar and is exclusive with the intensity refine.
        assert!(err(r#"{"retrace":{"enabled":true,"repick":true}}"#).contains("retain_top_peaks"));
        assert!(err(r#"{"retrace":{"enabled":true,"repick":true},
                "extract":{"retain_top_peaks":5,"apex_refine_intensity":true}}"#)
        .contains("apex_refine_intensity"));
        // The measured recipe passes.
        let ok = Config::from_json(
            r#"{"retrace":{"enabled":true,"repick":true},
                "extract":{"retain_top_peaks":5},"features":{"im_features":"auto"}}"#,
        )
        .unwrap();
        assert!(ok.retrace.enabled && ok.retrace.repick);
    }

    /// The extraction and feature keys of the diaPASEF work are omitted from the canonical
    /// configuration at their defaults, so a configuration that does not set them keeps the
    /// config hash it had before they existed, and an explicit default changes nothing.
    #[test]
    fn extraction_and_feature_im_keys_leave_the_default_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.extract.im_gate, ImGate::Off);
        assert_eq!(d.features.im_features, ImFeatures::Off);
        assert_eq!(d.search_seed.frag_tol_mad_k, 0.0);
        assert_eq!(d.rescore.shadow_im_tolerance, 0.0);
        let canon = d.canonical_json();
        for key in [
            "im_gate",
            "im_features",
            "frag_tol_mad_k",
            "shadow_im_tolerance",
        ] {
            assert!(!canon.contains(key), "{key} in {canon}");
        }
        let explicit = Config::from_json(
            r#"{"extract":{"im_gate":"off"},"features":{"im_features":"off"},
                "search_seed":{"frag_tol_mad_k":0.0},"rescore":{"shadow_im_tolerance":0.0}}"#,
        )
        .unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        for (json, key) in [
            (
                r#"{"extract":{"im_gate":"fragments"}}"#,
                r#""im_gate":"fragments""#,
            ),
            (r#"{"extract":{"im_gate":"auto"}}"#, r#""im_gate":"auto""#),
            (
                r#"{"features":{"im_features":"on"}}"#,
                r#""im_features":"on""#,
            ),
            (
                r#"{"features":{"im_features":"auto"}}"#,
                r#""im_features":"auto""#,
            ),
            (
                r#"{"search_seed":{"frag_tol_mad_k":4.0}}"#,
                r#""frag_tol_mad_k":4.0"#,
            ),
            (
                r#"{"rescore":{"shadow_im_tolerance":0.02}}"#,
                r#""shadow_im_tolerance":0.02"#,
            ),
        ] {
            let c = Config::from_json(json).unwrap();
            assert!(c.canonical_json().contains(key), "{json}");
        }
        for bad in [
            r#"{"extract":{"im_gate":"fragments_ms1"}}"#,
            r#"{"features":{"im_features":true}}"#,
            r#"{"search_seed":{"frag_tol_mad_k":-1.0}}"#,
            r#"{"rescore":{"shadow_im_tolerance":-0.01}}"#,
            r#"{"features":{"im_shape_features":true}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad} must be refused");
        }
    }

    /// A shadow tolerance or region that would demote nothing is refused while the test is
    /// on, and accepted once `shadow_min_shared = 0` turns it off.
    #[test]
    fn a_shadow_test_that_cannot_demote_is_refused() {
        for bad in [
            r#""shadow_ppm":0.0"#,
            r#""shadow_ppm":-5.0"#,
            r#""shadow_rt_s":-1.0"#,
            r#""shadow_region":0"#,
        ] {
            let on = format!(r#"{{"rescore":{{{bad}}}}}"#);
            assert!(Config::from_json(&on).is_err(), "{on} must be refused");
            let off = format!(r#"{{"rescore":{{"shadow_min_shared":0,{bad}}}}}"#);
            assert!(Config::from_json(&off).is_ok(), "{off} must be accepted");
        }
    }

    /// `auto` resolves on the one TIMS predicate; explicit values are kept.
    #[test]
    fn the_im_gate_and_family_resolve_on_the_run() {
        assert!(!ImGate::Off.resolve(true, true));
        assert!(ImGate::Fragments.resolve(false, false));
        assert!(ImGate::Auto.resolve(true, true));
        assert!(!ImGate::Auto.resolve(true, false));
        assert!(!ImGate::Auto.resolve(false, true));
        for has_im in [false, true] {
            assert!(!ImFeatures::Off.on(has_im));
            assert!(ImFeatures::On.on(has_im));
            assert_eq!(ImFeatures::Auto.on(has_im), has_im);
            let mut c = Config::default();
            c.features.im_features = ImFeatures::Auto;
            c.resolve_im_features(has_im);
            let want = if has_im {
                ImFeatures::On
            } else {
                ImFeatures::Off
            };
            assert_eq!(c.features.im_features, want);
            // A resolved value is not resolved again.
            c.resolve_im_features(!has_im);
            assert_eq!(c.features.im_features, want);
        }
        let mut c = Config::default();
        c.resolve_im_features(true);
        assert_eq!(c.features.im_features, ImFeatures::Off);
    }

    #[test]
    fn the_im_predictor_defaults_to_none_and_leaves_the_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.predict_frag.im_predictor, ImPredictorKind::None);
        assert_eq!(d.predict_frag.im2deep_python, None);
        // Omitted at the default, so a configuration that sets neither field keeps the
        // canonical form, and with it the config hash, it had before they existed.
        let canon = d.canonical_json();
        assert!(
            !canon.contains("im_predictor") && !canon.contains("im2deep_python"),
            "the defaults must not change the canonical configuration"
        );
        let explicit = Config::from_json(r#"{"predict_frag":{"im_predictor":"none"}}"#).unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        // A set value is part of the configuration's identity and round-trips.
        for (json, kind) in [
            ("im2deep", ImPredictorKind::Im2deep),
            ("auto", ImPredictorKind::Auto),
        ] {
            let c = Config::from_json(&format!(
                r#"{{"predict_frag":{{"im_predictor":"{json}","im2deep_python":"/py"}}}}"#
            ))
            .unwrap();
            assert_eq!(c.predict_frag.im_predictor, kind);
            let canon = c.canonical_json();
            assert!(
                canon.contains(&format!(r#""im_predictor":"{json}""#)),
                "{canon}"
            );
            assert!(canon.contains(r#""im2deep_python":"/py""#), "{canon}");
            let again = Config::from_json(&canon).unwrap();
            assert_eq!(again.predict_frag.im_predictor, kind);
        }
        assert!(Config::from_json(r#"{"predict_frag":{"im_predictor":"ccs"}}"#).is_err());
    }

    #[test]
    fn auto_im_prediction_resolves_on_the_run_and_the_interpreter() {
        let mut pf = PredictFragConfig::default();
        for has_im in [false, true] {
            assert_eq!(pf.im_predictor_for(has_im), ImPredictorKind::None);
        }
        pf.im_predictor = ImPredictorKind::Auto;
        assert_eq!(pf.im_predictor_for(true), ImPredictorKind::None);
        pf.im2deep_python = Some("/py".into());
        assert_eq!(pf.im_predictor_for(true), ImPredictorKind::Im2deep);
        // A run without 1/K0 predicts none under `auto`, interpreter or not.
        assert_eq!(pf.im_predictor_for(false), ImPredictorKind::None);
        // An explicit choice is never second-guessed.
        pf.im_predictor = ImPredictorKind::None;
        assert_eq!(pf.im_predictor_for(true), ImPredictorKind::None);
        pf.im_predictor = ImPredictorKind::Im2deep;
        pf.im2deep_python = None;
        for has_im in [false, true] {
            assert_eq!(pf.im_predictor_for(has_im), ImPredictorKind::Im2deep);
        }
    }

    #[test]
    fn multihead_anchors_default_to_auto_and_leave_the_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.rt_im_train.multihead_anchors, MultiheadAnchors::Auto);
        assert_eq!(MultiheadAnchors::default(), MultiheadAnchors::Auto);
        assert_eq!(d.rt_im_train.multihead_search_below, 2500);
        // The defaults are omitted from the canonical form, so a configuration that sets
        // neither field keeps the config hash it had before they existed.
        let canon = d.canonical_json();
        assert!(
            !canon.contains("multihead_anchors") && !canon.contains("multihead_search_below"),
            "the defaults must not change the canonical configuration"
        );
        let explicit_auto = Config::from_json(
            r#"{"rt_im_train":{"multihead_anchors":"auto","multihead_search_below":2500}}"#,
        )
        .unwrap();
        assert_eq!(explicit_auto.canonical_json(), canon);
        // `seed` is no longer the default, so it is part of the configuration's identity.
        let seed = Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"seed"}}"#).unwrap();
        assert_eq!(seed.rt_im_train.multihead_anchors, MultiheadAnchors::Seed);
        assert!(seed
            .canonical_json()
            .contains(r#""multihead_anchors":"seed""#));
        let below = Config::from_json(r#"{"rt_im_train":{"multihead_search_below":800}}"#).unwrap();
        assert_eq!(below.rt_im_train.multihead_search_below, 800);
        assert!(below
            .canonical_json()
            .contains(r#""multihead_search_below":800"#));
        assert_eq!(
            Config::from_json(&below.canonical_json())
                .unwrap()
                .rt_im_train
                .multihead_search_below,
            800
        );

        let search =
            Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"search"}}"#).unwrap();
        assert_eq!(
            search.rt_im_train.multihead_anchors,
            MultiheadAnchors::Search
        );
        assert!(search
            .canonical_json()
            .contains(r#""multihead_anchors":"search""#));
        // And it round-trips through its own canonical form.
        let again = Config::from_json(&search.canonical_json()).unwrap();
        assert_eq!(
            again.rt_im_train.multihead_anchors,
            MultiheadAnchors::Search
        );
        // An explicit head count is compatible.
        let n = Config::from_json(
            r#"{"rt_im_train":{"multihead_anchors":"search","multihead_calibration":40}}"#,
        )
        .unwrap();
        assert_eq!(n.rt_im_train.multihead_heads(true, true), 40);

        let unknown = Config::from_json(r#"{"rt_im_train":{"multihead_anchors":"psms"}}"#);
        assert!(unknown.is_err(), "an unknown anchor source is refused");
    }

    #[test]
    fn search_anchors_are_refused_where_no_single_multihead_fit_can_take_them() {
        for (json, needle) in [
            (
                r#"{"rt_im_train":{"multihead_anchors":"search","finetune_deeplc":true}}"#,
                "finetune_deeplc",
            ),
            (
                r#"{"rt_im_train":{"multihead_anchors":"search","multihead_calibration":0}}"#,
                "multihead_calibration = 0",
            ),
            (
                r#"{"rt_im_train":{"multihead_anchors":"search"},"groups":{"window_groups":2}}"#,
                "groups.window_groups",
            ),
        ] {
            let msg = Config::from_json(json)
                .expect_err("must be refused")
                .to_string();
            assert!(msg.contains("multihead_anchors"), "{json}: {msg}");
            assert!(msg.contains(needle), "{json}: {msg}");
            assert!(!msg.contains("  ") && !msg.contains('\n'), "{msg:?}");
        }
        // The auto default and an explicit seed or auto stay compatible with all three:
        // `auto` is `seed` there.
        for json in [
            r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
            r#"{"rt_im_train":{"multihead_calibration":0}}"#,
            r#"{"groups":{"window_groups":2}}"#,
            r#"{"rt_im_train":{"multihead_anchors":"seed","finetune_deeplc":true}}"#,
            r#"{"rt_im_train":{"multihead_anchors":"auto","multihead_calibration":0}}"#,
            r#"{"rt_im_train":{"multihead_anchors":"auto"},"groups":{"window_groups":2}}"#,
        ] {
            assert!(Config::from_json(json).is_ok(), "{json}");
        }
    }

    /// A grouped run cannot fine-tune, and is told so when the configuration loads, not after
    /// the library build and the conversion.
    #[test]
    fn a_grouped_fine_tune_is_refused_at_load() {
        let msg = Config::from_json(
            r#"{"rt_im_train":{"finetune_deeplc":true},"groups":{"window_groups":2}}"#,
        )
        .expect_err("must be refused")
        .to_string();
        assert!(
            msg.contains("finetune_deeplc") && msg.contains("groups.window_groups"),
            "{msg}"
        );
        assert!(!msg.contains("  ") && !msg.contains('\n'), "{msg:?}");
    }

    #[test]
    fn multihead_is_on_by_default_but_never_at_the_cost_of_a_runnable_configuration() {
        let d = Config::default();
        assert_eq!(
            d.rt_im_train.multihead_calibration, None,
            "unset means automatic"
        );
        assert_eq!(
            d.rt_im_train.multihead_heads(true, true),
            DEFAULT_MULTIHEAD_HEADS,
            "with an interpreter the default calibrates"
        );
        // The whole reason the field is an Option: a native, Python-free run is a
        // supported configuration, and a default it cannot satisfy would turn that into a
        // startup error.
        assert_eq!(
            d.rt_im_train.multihead_heads(false, true),
            0,
            "without an interpreter the default does nothing rather than failing"
        );

        // An explicit 0 is off even where it could run.
        let off = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":0}}"#).unwrap();
        assert_eq!(off.rt_im_train.multihead_heads(true, true), 0);

        // An explicit count is honoured.
        let n = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":40}}"#).unwrap();
        assert_eq!(n.rt_im_train.multihead_heads(true, true), 40);

        // A configuration that asked for the fine-tune keeps it, rather than being
        // refused for a conflict with a default it never wrote.
        let ft = Config::from_json(r#"{"rt_im_train":{"finetune_deeplc":true}}"#).unwrap();
        assert_eq!(
            ft.rt_im_train.multihead_heads(true, true),
            0,
            "the fine-tune wins its slot"
        );
        assert!(
            !ft.rt_im_train.repredicts_library_irt(true, true),
            "and still re-predicts by itself"
        );

        // With multi-head running, the separate base-model re-prediction is skipped: it
        // would be 27 minutes of work whose only output multi-head overwrites.
        assert!(!d.rt_im_train.repredicts_library_irt(true, true));
        assert!(
            !d.rt_im_train.repredicts_library_irt(true, false),
            "no interpreter, nothing to re-predict with"
        );
        assert!(
            off.rt_im_train.repredicts_library_irt(true, true),
            "off restores it"
        );

        // Scope: the automatic default only improves a retention time DeepLC already
        // produced. A configuration that asked for the native model keeps it, rather than
        // having its RT source changed because an unrelated interpreter is present.
        assert_eq!(
            d.rt_im_train.multihead_heads(true, false),
            0,
            "a native retention-time source is left alone by the default"
        );
        assert_eq!(
            n.rt_im_train.multihead_heads(true, false),
            40,
            "an explicit count is honoured whatever the retention-time source is"
        );
        assert!(
            !d.deeplc_rt_source(false, true),
            "FASTA with the native predictor"
        );
        let dl = Config::from_json(r#"{"predict_frag":{"rt_predictor":"deeplc"}}"#).unwrap();
        assert!(
            dl.deeplc_rt_source(false, true),
            "FASTA with the DeepLC predictor"
        );
        assert!(
            d.deeplc_rt_source(true, true),
            "imported library, library_irt auto"
        );
        assert!(
            !d.deeplc_rt_source(true, false),
            "imported library, no interpreter"
        );
    }

    #[test]
    fn deeplc_predict_shards_defaults_to_automatic_and_parses() {
        assert_eq!(Config::default().rt_im_train.deeplc_predict_shards, 0);
        let one = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":1}}"#).unwrap();
        assert_eq!(one.rt_im_train.deeplc_predict_shards, 1);
        let c = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":8}}"#).unwrap();
        assert_eq!(c.rt_im_train.deeplc_predict_shards, 8);
        let auto = Config::from_json(r#"{"rt_im_train":{"deeplc_predict_shards":0}}"#).unwrap();
        assert_eq!(auto.rt_im_train.deeplc_predict_shards, 0);
    }

    #[test]
    fn the_library_deeplc_pass_is_deferred_only_where_the_multihead_replaces_it() {
        let on = |json: &str| Config::from_json(json).unwrap();
        let deferred =
            on(r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":true}}"#);
        assert!(deferred.defers_library_deeplc(false, true));
        // On by default since 2026-09-27, off when asked; never for an imported library; not
        // without an interpreter (no multi-head runs); not with the multi-head calibration
        // off; not for native RT.
        let default = on(r#"{"predict_frag":{"rt_predictor":"deeplc"}}"#);
        assert!(default.defers_library_deeplc(false, true));
        let off =
            on(r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":false}}"#);
        assert!(!off.defers_library_deeplc(false, true));
        assert!(!deferred.defers_library_deeplc(true, true));
        assert!(!deferred.defers_library_deeplc(false, false));
        let no_mh = on(
            r#"{"predict_frag":{"rt_predictor":"deeplc","defer_deeplc_to_multihead":true},
                          "rt_im_train":{"multihead_calibration":0}}"#,
        );
        assert!(!no_mh.defers_library_deeplc(false, true));
        let native = on(r#"{"predict_frag":{"defer_deeplc_to_multihead":true}}"#);
        assert!(!native.defers_library_deeplc(false, true));
    }

    #[test]
    fn the_banded_rt_adaptation_defaults_to_once_per_run_and_parses() {
        assert_eq!(
            Config::default().groups.rt_adaptation,
            GroupRtAdaptation::OncePerRun
        );
        assert!(Config::from_json(r#"{"groups":{"rt_adaptation":"sometimes"}}"#).is_err());
        assert_eq!(Config::default().groups.balance, GroupBalance::Precursors);
        let c = Config::from_json(r#"{"groups":{"balance":"cost"}}"#).unwrap();
        assert_eq!(c.groups.balance, GroupBalance::Cost);
    }

    /// `groups.allow_unbounded_rt` is off by default and omitted from the canonical
    /// configuration while off, so the config hash of every configuration that does not set
    /// it is unchanged and an explicit `false` changes nothing. `true` parses and is part of
    /// the configuration's identity.
    #[test]
    fn allow_unbounded_rt_defaults_off_and_leaves_the_default_config_hash_alone() {
        let d = Config::default();
        assert!(!d.groups.allow_unbounded_rt);
        let canon = d.canonical_json();
        assert!(!canon.contains("allow_unbounded_rt"), "{canon}");
        let explicit = Config::from_json(r#"{"groups":{"allow_unbounded_rt":false}}"#).unwrap();
        assert!(!explicit.groups.allow_unbounded_rt);
        assert_eq!(explicit.canonical_json(), canon);
        let on = Config::from_json(r#"{"groups":{"window_groups":4,"allow_unbounded_rt":true}}"#)
            .unwrap();
        assert!(on.groups.allow_unbounded_rt);
        let c = on.canonical_json();
        assert!(c.contains(r#""allow_unbounded_rt":true"#), "{c}");
        // The serialized form reads back to the same setting.
        let back = Config::from_json(&c).unwrap();
        assert!(back.groups.allow_unbounded_rt);
        assert_eq!(back.canonical_json(), c);
        assert!(Config::from_json(r#"{"groups":{"allow_unbounded_rt":"yes"}}"#).is_err());
    }

    /// `rt_im_train.fallback_windows` and its two widths are omitted from the canonical
    /// configuration at their defaults, so the config hash of every configuration that does not
    /// set them is unchanged; a set value is part of the identity, and bad widths are refused.
    /// The default `auto` is `library` on spectra with 1/K0 and `unbounded` without, so a 3D
    /// run keeps the behaviour (and the canonical configuration) it had before the key.
    #[test]
    fn fallback_windows_default_auto_and_leave_the_default_config_hash_alone() {
        let d = Config::default();
        assert_eq!(d.rt_im_train.fallback_windows, FallbackWindows::Auto);
        assert_eq!(
            d.rt_im_train.fallback_windows.resolve(true),
            FallbackWindows::Library
        );
        assert_eq!(
            d.rt_im_train.fallback_windows.resolve(false),
            FallbackWindows::Unbounded
        );
        for v in [
            FallbackWindows::Unbounded,
            FallbackWindows::Library,
            FallbackWindows::Refuse,
        ] {
            assert_eq!(v.resolve(true), v);
            assert_eq!(v.resolve(false), v);
        }
        let canon = d.canonical_json();
        assert!(!canon.contains("fallback_windows"), "{canon}");
        assert!(!canon.contains("fallback_rt_gradient_fraction"), "{canon}");
        assert!(!canon.contains("fallback_im_window"), "{canon}");
        let explicit = Config::from_json(
            r#"{"rt_im_train":{"fallback_windows":"auto",
                "fallback_rt_gradient_fraction":0.25,"fallback_im_window":0.07}}"#,
        )
        .unwrap();
        assert_eq!(explicit.canonical_json(), canon);
        let unbounded =
            Config::from_json(r#"{"rt_im_train":{"fallback_windows":"unbounded"}}"#).unwrap();
        let c = unbounded.canonical_json();
        assert!(c.contains(r#""fallback_windows":"unbounded""#), "{c}");
        assert_eq!(Config::from_json(&c).unwrap().canonical_json(), c);
        let on = Config::from_json(
            r#"{"rt_im_train":{"fallback_windows":"library","fallback_im_window":0.1}}"#,
        )
        .unwrap();
        assert_eq!(on.rt_im_train.fallback_windows, FallbackWindows::Library);
        let c = on.canonical_json();
        assert!(c.contains(r#""fallback_windows":"library""#), "{c}");
        assert!(c.contains(r#""fallback_im_window":0.1"#), "{c}");
        assert_eq!(Config::from_json(&c).unwrap().canonical_json(), c);
        let refuse = Config::from_json(r#"{"rt_im_train":{"fallback_windows":"refuse"}}"#).unwrap();
        assert_eq!(refuse.rt_im_train.fallback_windows, FallbackWindows::Refuse);
        for bad in [
            r#"{"rt_im_train":{"fallback_windows":"wide"}}"#,
            r#"{"rt_im_train":{"fallback_rt_gradient_fraction":0}}"#,
            r#"{"rt_im_train":{"fallback_rt_gradient_fraction":1.5}}"#,
            r#"{"rt_im_train":{"fallback_im_window":0}}"#,
            r#"{"rt_im_train":{"fallback_im_window":-0.1}}"#,
        ] {
            assert!(Config::from_json(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn multihead_calibration_and_the_fine_tune_are_alternatives() {
        // Both adapt the same step against the same anchors, so asking for both is a
        // configuration error rather than a silent precedence rule.
        let e = Config::from_json(
            r#"{"rt_im_train":{"finetune_deeplc":true,"multihead_calibration":80}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("alternatives"), "{e}");
        // Either alone is fine, 0 is off, and -- the case the default created -- asking
        // for the fine-tune WITHOUT naming a head count is not a conflict.
        for ok in [
            r#"{"rt_im_train":{"multihead_calibration":80}}"#,
            r#"{"rt_im_train":{"multihead_calibration":1}}"#,
            r#"{"rt_im_train":{"multihead_calibration":0,"finetune_deeplc":true}}"#,
            r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
        ] {
            assert!(Config::from_json(ok).is_ok(), "{ok} must be accepted");
        }
    }

    #[test]
    fn multihead_calibration_suppresses_the_base_model_re_prediction() {
        // It re-predicts the library itself, from the same base model, against this run's
        // anchors. Re-predicting first would be 27 minutes producing a column it
        // overwrites, exactly as under the fine-tune.
        let c = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":80}}"#).unwrap();
        assert!(!c.rt_im_train.repredicts_library_irt(true, true));
        // Since multi-head became the default, so does the shipped configuration: the
        // base-model pass survives only where multi-head is off or cannot run.
        let d = Config::default();
        assert!(!d.rt_im_train.repredicts_library_irt(true, true));
        let off = Config::from_json(r#"{"rt_im_train":{"multihead_calibration":0}}"#).unwrap();
        assert!(off.rt_im_train.repredicts_library_irt(true, true));
        assert!(
            !d.rt_im_train.repredicts_library_irt(true, false),
            "no interpreter: neither multi-head nor the re-prediction can run"
        );
    }

    #[test]
    fn enabling_the_fine_tune_keeps_the_automatic_batch() {
        // docs/30 R1: turning the fine-tune on with its own defaults was rejected because
        // the documented automatic batch size is 0. Omitted, explicit zero and a positive
        // override are all valid; a zero epoch count is not.
        for ok in [
            r#"{"rt_im_train":{"finetune_deeplc":true}}"#,
            r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_batch":0}}"#,
            r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_batch":256}}"#,
        ] {
            let c = Config::from_json(ok).unwrap_or_else(|e| panic!("{ok} must be accepted: {e}"));
            assert!(c.rt_im_train.finetune_deeplc);
        }
        let e =
            Config::from_json(r#"{"rt_im_train":{"finetune_deeplc":true,"finetune_epochs":0}}"#)
                .unwrap_err()
                .to_string();
        assert!(e.contains("finetune_epochs"), "{e}");
    }

    #[test]
    fn explicit_uncapped_seed_and_invalid_gate_are_distinguished() {
        let c = Config::from_json(r#"{"search_seed":{"top_n_peaks":0}}"#).unwrap();
        assert_eq!(c.search_seed.top_n_peaks, 0);

        assert!(Config::from_json(r#"{"extract":{"gate_min_score":-0.1}}"#).is_err());
        assert!(Config::from_json(r#"{"extract":{"gate_support_min":-0.1}}"#).is_err());
        assert!(Config::from_json(r#"{"extract":{"gate_support_min":1.4}}"#).is_ok());
        assert!(Config::from_json(r#"{"extract":{"gate_support_peaks":0}}"#).is_err());
        assert!(Config::from_json(r#"{"extract":{"gate_support_peaks":65}}"#).is_err());
        let k = Config::from_json(r#"{"extract":{"gate_support_peaks":5}}"#).unwrap();
        assert_eq!(k.extract.gate_support_peaks, 5);
        assert!(k.canonical_json().contains(r#""gate_support_peaks":5"#));
        assert!(!Config::default()
            .canonical_json()
            .contains("gate_support_peaks"));
        assert!(Config::from_json(r#"{"extract":{"gate_min_score":1.1}}"#).is_err());
    }

    #[test]
    fn entrapment_ratio_must_be_positive() {
        // `(ratio * n_entrap + 1) / max(1, n_real)`: at ratio 0 this collapses to
        // 1/n_real, so above ~100 real targets every row passes at 1% with no null
        // contributing. A negative ratio makes q negative, which both
        // `count_targets_at_q` and `passes_quant_filter` accept as passing. That is the
        // failure mode of inverting the ratio, on the tool whose job is validating FDR.
        let mut cfg = Config::default();
        assert!(cfg.validate().is_ok(), "default must be valid");

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            cfg.rescore.entrapment_ratio = bad;
            let err = cfg
                .validate()
                .expect_err(&format!("{bad} must be rejected"));
            assert!(
                format!("{err}").contains("entrapment_ratio"),
                "error should name the field: {err}"
            );
        }
        cfg.rescore.entrapment_ratio = 3.5;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn divisors_must_be_finite_and_positive() {
        // Each of these is divided by or used as a bin width. A zero divisor produces an
        // infinite or NaN bucket index, and `as i64` in Rust saturates rather than
        // trapping, so every row silently lands in one bucket: the stage stops
        // distinguishing anything and reports no error at all.
        let mut cfg = Config::default();
        assert!(cfg.validate().is_ok(), "default must be valid");

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut c = Config::default();
            c.prescan.rt_bin_s = bad;
            let e = c
                .validate()
                .expect_err("prescan.rt_bin_s must reject {bad}");
            assert!(format!("{e}").contains("prescan.rt_bin_s"), "{e}");

            let mut c = Config::default();
            c.compete.apex_rt_tolerance_s = bad;
            let e = c
                .validate()
                .expect_err("compete.apex_rt_tolerance_s must reject");
            assert!(format!("{e}").contains("apex_rt_tolerance_s"), "{e}");

            let mut c = Config::default();
            c.search_seed.fragment_tol_ppm = bad;
            let e = c.validate().expect_err("fragment_tol_ppm must reject");
            assert!(format!("{e}").contains("fragment_tol_ppm"), "{e}");
        }

        // A legitimate change still passes.
        cfg.prescan.rt_bin_s = 10.0;
        cfg.compete.apex_rt_tolerance_s = 2.5;
        assert!(cfg.validate().is_ok());
    }
}
