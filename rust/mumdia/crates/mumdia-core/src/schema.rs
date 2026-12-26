//! Frozen artifact schema identifiers (docs/03_io_layer.md). Each artifact
//! carries a logical schema name and version, recorded in the artifact's
//! `report.json` and in the run manifest.
//!
//! What this is NOT, despite the previous wording here: input validation. No code
//! anywhere reads a `schema_version` back and compares it -- all uses are writes. The
//! version is provenance, so a reader of a finished artifact can tell which shape it
//! is; a stage handed an incompatible artifact still fails on the missing or retyped
//! column, not on the version. Claiming otherwise mattered because `CONTRIBUTING.md`
//! stated a compatibility policy that nothing enforced. Making the check real is
//! worthwhile and is a separate change; until then the honest statement is this one
//! and a model is never applied under a mismatched schema.

/// (logical name, schema version) for every MVP artifact.
pub mod artifact {
    pub const SPECTRA_MS1: (&str, u32) = ("spectra_ms1", 1);
    pub const SPECTRA_MS2: (&str, u32) = ("spectra_ms2", 1);
    /// v2, written only for a source that carries ion mobility (the native diaPASEF
    /// reader): a per-peak 1/K0 list `im` parallel to `mz`. A 3D source writes v1.
    pub const SPECTRA_MS1_V2: (&str, u32) = ("spectra_ms1", 2);
    /// v2, as [`SPECTRA_MS1_V2`], plus the window's 1/K0 bounds `window_im_lower` and
    /// `window_im_upper`. A 3D source writes v1. Readers select columns by name, so both
    /// versions load everywhere.
    pub const SPECTRA_MS2_V2: (&str, u32) = ("spectra_ms2", 2);
    /// v3, written only when `convert.isolation_half_width` widened the target-only spectra
    /// of a scanning-quadrupole acquisition (SCIEX ZT Scan DIA): v1 plus `q1_cycle` and
    /// `q1_step` (UInt32), appended last: the sweep a spectrum belongs to and its position
    /// in that sweep, in acquisition order. The window columns stay as read. Every other
    /// source writes v1 or v2, byte for byte. Readers select columns by name, so every
    /// version loads everywhere.
    pub const SPECTRA_MS2_V3: (&str, u32) = ("spectra_ms2", 3);
    pub const ISOLATION_WINDOWS: (&str, u32) = ("isolation_windows", 1);
    /// v2, written only for a source with ion mobility: each window's 1/K0 bounds
    /// `im_lower` and `im_upper`, so slots sharing an m/z range are separate rows. A 3D
    /// source writes v1.
    pub const ISOLATION_WINDOWS_V2: (&str, u32) = ("isolation_windows", 2);
    pub const MS2_TO_MS1: (&str, u32) = ("ms2_to_ms1", 1);
    pub const PEPTIDES: (&str, u32) = ("peptides", 1);
    /// v2: v1 plus a Boolean `protein_n_term`, appended last: whether the peptide starts a
    /// protein (at position 0 in any protein it occurs in, or at position 1 after the
    /// initiator methionine under `digest.n_term_met_excision`); a decoy carries its
    /// target's value. Written only when a modification rule is placed at the protein
    /// N-terminus (`peptidoforms.*_mods[].position = "protein_n_term"`); every other digest
    /// writes v1, byte for byte. Readers select columns by name.
    pub const PEPTIDES_V2: (&str, u32) = ("peptides", 2);
    pub const PEPTIDOFORMS: (&str, u32) = ("peptidoforms", 1);
    pub const FRAGMENT_LIBRARY_PRECURSORS: (&str, u32) = ("fragment_library_precursors", 1);
    /// v2: v1 plus a nullable Float64 `predicted_im` (1/K0, V s cm^-2). Written only when the
    /// library has an ion-mobility source: `predict_frag.im_predictor` predicted it, or an
    /// imported library carried at least one finite, positive value. The column's presence
    /// therefore means "this library has 1/K0"; every other library is v1, byte for byte.
    /// Readers select columns by name, so both versions load everywhere.
    pub const FRAGMENT_LIBRARY_PRECURSORS_V2: (&str, u32) = ("fragment_library_precursors", 2);
    pub const FRAGMENT_LIBRARY_FRAGMENTS: (&str, u32) = ("fragment_library_fragments", 1);
    pub const PRESCAN_SURVIVORS: (&str, u32) = ("prescan_survivors", 1);
    pub const PRESCREEN_SCORES: (&str, u32) = ("prescreen_scores", 1);
    pub const SEED_PSMS: (&str, u32) = ("seed_psms", 1);
    /// v2: v1 plus a nullable Float64 `observed_im`, the intensity-weighted median 1/K0 of a
    /// confident target's matched fragment peaks, and under `rt_im_train.im_window_sizing =
    /// seed_decoy_corrected` (the default) of every other PSM up to `im_window_sizing_q`.
    /// Written only when the searched spectra carry per-peak 1/K0; every other seed is v1,
    /// byte for byte.
    pub const SEED_PSMS_V2: (&str, u32) = ("seed_psms", 2);
    /// The confident targets of a bootstrap search, in the seed's column shape, that the
    /// multi-head calibration is refitted on under `rt_im_train.multihead_anchors = search`
    /// (`<run>/rt_bootstrap/search_anchors.parquet`, `stages::rt_bootstrap`).
    pub const RT_BOOTSTRAP_ANCHORS: (&str, u32) = ("rt_bootstrap_anchors", 1);
    pub const RUN_WINDOWS: (&str, u32) = ("run_windows", 1);
    /// v2: the six window columns stored as Float32 (`rt_im_train.run_windows_f32`), the
    /// columns and their meaning those of v1. Readers widen either.
    pub const RUN_WINDOWS_F32: (&str, u32) = ("run_windows", 2);
    pub const PSMS_EXTRACTED: (&str, u32) = ("psms_extracted", 2);
    /// v4, written only when the extracted spectra carry per-peak 1/K0: `apex_im` filled
    /// (the intensity-weighted median 1/K0 of the candidate's matched fragment peaks in its
    /// apex scan), and nullable `apex_im_mad`, `ms1_apex_im` and `im_pred_cal`. The number
    /// and meaning are the IM branch's v4; v3 (`apex_im` filled alone) is never written. A
    /// 3D extract writes v2, byte for byte. Readers select columns by name.
    pub const PSMS_EXTRACTED_V4: (&str, u32) = ("psms_extracted", 4);
    /// v5, written only under `extract.q1_profile` until 0.15.0 removed it (scanning-quadrupole
    /// spectra, which carry no 1/K0): v2 plus the Q1-profile evidence `q1_corr`, `q1_offset`, `q1_frag_sd` and
    /// `q1_bin_frac` (Float64), appended last. Readers select columns by name.
    pub const PSMS_EXTRACTED_V5: (&str, u32) = ("psms_extracted", 5);
    /// v6, written only under `extract.q1_fragments` (scanning-quadrupole spectra, which
    /// carry no 1/K0): v2 (before 0.15.0 with v5's Q1-profile columns when
    /// `extract.q1_profile` was on as well) plus the per-fragment Q1 decision: the row's summary `q1f_*` (Float64) and one
    /// Float32 list per decision, `q1f_frag_class` (0 absent, 1 belongs, 2 interfered),
    /// `q1f_frag_offset` (steps), `q1f_frag_resid` and `q1f_frag_corr2d`, each with one entry
    /// per library fragment in the library's order, appended last. Readers select columns
    /// by name.
    pub const PSMS_EXTRACTED_V6: (&str, u32) = ("psms_extracted", 6);
    /// v7, written only under `features.ms1_envelope` until 0.15.0 removed it (spectra
    /// without 1/K0): the table of v2, v5 or v6 plus the MS1 isotope-envelope evidence, appended last: per row the
    /// summed intensity and the intensity-weighted ppm error of the isotopes M-1 to M+4 over
    /// the MS1 scans around the apex (`ms1e_i_m1`, `ms1e_i_0` .. `ms1e_i_4`, `ms1e_ppm_m1`,
    /// `ms1e_ppm_0` .. `ms1e_ppm_4`; NaN error where an isotope is not found), the summed
    /// intensity at the half-spacing positions above M0 and M+1 (`ms1e_i_half`), and the
    /// MS1 scans read (`ms1e_scans`), all Float64. Readers select columns by name.
    pub const PSMS_EXTRACTED_V7: (&str, u32) = ("psms_extracted", 7);
    /// v8, written only under `features.q1_precursor` or `features.q1_multiscale`
    /// (scanning-quadrupole spectra under `extract.q1_fragments`, which carry no 1/K0): the
    /// table of v6 or v7 plus, appended last, the unfragmented-precursor evidence `q1p_*`
    /// and the multi-scale Q1 scores `q1m3_*`, `q1m7_*` and `q1m11_*` (Float64), each
    /// family only under its key. Readers select columns by name.
    pub const PSMS_EXTRACTED_V8: (&str, u32) = ("psms_extracted", 8);
    /// v9, written only under `features.q1_separable` until 0.15.0 removed it
    /// (scanning-quadrupole spectra under `extract.q1_fragments`, which carry no 1/K0): the
    /// table of v6, v7 or v8 plus, appended last, the separable model of each row's Q1 patch
    /// (`stages::q1trace` before 0.15.0): the `q1s_*` feature
    /// values (Float64) and five Float32 lists, `q1s_elution` and `q1s_cycle_rt` (the elution
    /// profile, maximum 1, and the retention time of each patch cycle), and `q1s_frag_amp`,
    /// `q1s_frag_r2` and `q1s_frag_interf` with one entry per library fragment in the library's
    /// order. Readers select columns by name.
    pub const PSMS_EXTRACTED_V9: (&str, u32) = ("psms_extracted", 9);
    /// v1: every row stores its whole `rt` axis and its whole `intensity` trace.
    pub const CHROMATOGRAMS: (&str, u32) = ("chromatograms", 1);
    /// v2, the default (`extract.chromatogram_schema = 2`): the axis once per candidate
    /// per row group (`rt_axis`), each trace trimmed to its nonzero run (`intensity_trimmed`),
    /// and `trace_offset` / `trace_len` to rebuild it (`mumdia::chromatograms`). Every reader
    /// in the engine accepts both; the renamed lists make a v1-only reader fail on v2.
    pub const CHROMATOGRAMS_V2: (&str, u32) = ("chromatograms", 2);
    /// v3: v1 with a per-point 1/K0 list `im` parallel to `intensity` (`+0.0` where the
    /// trace has no peak). Written only when the spectra carry 1/K0 and a consumer of the
    /// list is on; otherwise the table is v1.
    pub const CHROMATOGRAMS_V3: (&str, u32) = ("chromatograms", 3);
    /// v4: v2 with `im_trimmed`, each row's per-point 1/K0 cut to the run
    /// `intensity_trimmed` keeps (the same `trace_offset`, the same length). Written under
    /// the same condition as v3; otherwise the table is v2.
    pub const CHROMATOGRAMS_V4: (&str, u32) = ("chromatograms", 4);
    /// v5: v1 whose traces hold one point per Q1 cycle (`extract.q1_traces`, scanning-
    /// quadrupole spectra, which carry no 1/K0): each fragment's steps of one cycle collapsed to
    /// the least-squares amplitude under its calibrated Q1 profile, at the retention time of the
    /// cycle's step nearest the precursor's expected Q1 centre; plus `q1_class` (Float32): the
    /// row's fragment's Q1 decision at the candidate's apex (0 absent, 1 belongs, 2 interfered;
    /// NaN on the MS1 rows). The columns of v1 otherwise, so every reader reads it.
    pub const CHROMATOGRAMS_V5: (&str, u32) = ("chromatograms", 5);
    /// v6: v2 with the cycle traces and `q1_class` of v5.
    pub const CHROMATOGRAMS_V6: (&str, u32) = ("chromatograms", 6);
    /// v2: the feature columns are Float32 except the few `F64_FEATURE_COLUMNS` of
    /// `stages/features.rs`; v1 stored every feature as Float64. Every reader accepts both.
    pub const FEATURES: (&str, u32) = ("features", 2);
    /// v4: the feature columns are stored as in `features` v2; v3 stored every feature as
    /// Float64. Every reader accepts both, and compete given a v1 features table writes v4.
    pub const PSMS_COMPETED: (&str, u32) = ("psms_competed", 4);
    pub const PSMS_SCORED: (&str, u32) = ("psms_scored", 4);
    pub const PEPTIDE_QUANT: (&str, u32) = ("peptide_quant", 2);
    /// v3: v2 plus a Boolean `first_pass_id`, appended last: whether the row's precursor had
    /// a first-pass identification in its run (`run_psm_q <= mbr.q_anchor`). Written only by
    /// `run-experiment` under `mbr.first_pass_flag` when the second pass ran; every other
    /// quant writes v2, byte for byte. Readers select columns by name.
    pub const PEPTIDE_QUANT_V3: (&str, u32) = ("peptide_quant", 3);
    /// v4: v2 (or v3 with `first_pass_id`) plus `q1_quant` (Utf8), appended last: how
    /// `quant.q1_fragments` quantified the row (`belonging`, from the fragments that belong
    /// on the cycle traces; `fallback`, every fragment on the cycle traces because fewer than
    /// `quant.q1_min_belonging` belong; `uncollapsed`, the traces as extracted because the
    /// candidate has no Q1 decision or a sample outside the sweep; `no_traces`). Written
    /// only under `quant.q1_fragments`; every other quant writes v2 or v3, byte for byte.
    /// Readers select columns by name.
    pub const PEPTIDE_QUANT_V4: (&str, u32) = ("peptide_quant", 4);
    /// v5: v2 (or v3/v4 with `first_pass_id` and/or `q1_quant`) plus `quant_confidence`
    /// (nullable Float64 in `(0, 1]`), appended last: per-cell quantification confidence
    /// (`quant.quant_confidence`, null when the row was not quantified). Written when
    /// `quant.quant_confidence` is enabled and a pattern rule quantified the run; with the
    /// key off, every table keeps v2/v3/v4 bytes. Readers select columns by name.
    pub const PEPTIDE_QUANT_V5: (&str, u32) = ("peptide_quant", 5);
    pub const PROTEIN_GROUP_QUANT: (&str, u32) = ("protein_group_quant", 2);
    pub const FRAGMENT_QUANT: (&str, u32) = ("fragment_quant", 1);
    /// v5, the cross-run export (`quant --export-cross-run`, or the first pass of the
    /// cross-run step of `run-experiment`): v1 plus the zero-area fragment rows and the
    /// Float64 columns `apex_corr`, `flank_mean`, `flank_mean_h3` to `flank_mean_h7` and
    /// `peak_hwhm`. Every other quant writes v1, byte for byte. The number is above the IM
    /// branch's v2 to v4, whose meanings were never documented, so a table written there is
    /// never read as this one.
    pub const FRAGMENT_QUANT_V5: (&str, u32) = ("fragment_quant", 5);
    /// v6, the cross-run export under a pattern rule (`quant.fragment_selection =
    /// pattern_fit` or `pattern_profile`): v5 plus `pattern_area` (Float64, the fragment's
    /// area over the pattern window), `observed` (Boolean, the fragment has a trace) and
    /// `window_rt` (`List<Float32>`, the retention times within twice the halfwidth of the
    /// window centre, on each candidate's first row and empty on the others). Every other
    /// export writes v5, byte for byte.
    pub const FRAGMENT_QUANT_V6: (&str, u32) = ("fragment_quant", 6);
    /// The fragments behind each precursor quantity (`quant.fragment_detail`, or
    /// `quant --out-quant-fragments`): one row per fragment of every candidate the final
    /// quant reached, sorted by `candidate_id` and then in chromatogram order, with
    /// `candidate_id` (UInt32), `fragment_name` (Utf8), `area` (Float64, the integrated area
    /// after any baseline and envelope, zero kept), `selected` (Boolean), `weight` (Float64),
    /// `rank` (Int32, 1-based within the rule, 0 for a fragment the rule did not rank),
    /// `background` (Float64, the level subtracted before integrating, NaN where none was),
    /// `rule` (Utf8, the rule that made the candidate's quantity), and in v2
    /// `apex_intensity` (Float64, nullable, the raw trace value of the fragment at the
    /// sample nearest the candidate's reported integration apex, null for an empty trace
    /// or a non-finite apex). Written only when asked for; no other artifact changes
    /// with it.
    pub const QUANT_FRAGMENTS: (&str, u32) = ("quant_fragments", 2);
    /// Cross-run MaxLFQ table, written only by `run-experiment` and `quant-lfq`.
    pub const LFQ_MAXLFQ: (&str, u32) = ("lfq_maxlfq", 1);
    /// A run's precursor quantities after the cross-run normalisation
    /// (`quant.normalisation`), row-aligned with its `peptide_quant`: the raw `quantity`,
    /// `quantity_normalised` and the log2 shift between them. Written only by
    /// `run-experiment` with the normalisation on and by `quant-normalise`.
    pub const PEPTIDE_QUANT_NORMALISED: (&str, u32) = ("peptide_quant_normalised", 1);
    /// v2: v1 plus, appended last, the keys and metadata of the `peptide_quant` it
    /// normalises that v1 left out, each when that table has it: `candidate_id` and
    /// `base_peptide_id` (UInt32), `first_pass_id` (Boolean, `peptide_quant` v3), `q1_quant`
    /// (Utf8, v4), and `quant_confidence` (nullable Float64, v5). They join a normalised row
    /// back to the scored table and the protein rollup without relying on the row order. Every
    /// `peptide_quant` since its v2 has the two ids, so every normalised table of a current
    /// quant is v2; one from a table without any of the extra columns is v1, byte for byte.
    /// Readers select columns by name.
    pub const PEPTIDE_QUANT_NORMALISED_V2: (&str, u32) = ("peptide_quant_normalised", 2);
    /// The per-run, per-retention-time-bin shifts of the cross-run normalisation. Written
    /// next to the [`PEPTIDE_QUANT_NORMALISED`] tables.
    pub const QUANT_NORMALISATION: (&str, u32) = ("quant_normalisation", 1);
    /// The candidates a grouped run's pool dropped from each band (`band`,
    /// `candidate_id`), written by a grouped run under `groups.pool_chromatograms = false`,
    /// the default.
    pub const OVERLAP_LOSERS: (&str, u32) = ("overlap_losers", 1);
    /// The `localise` stage's per-run table (`localisation.parquet`): one row per scored row
    /// that carries a localised modification, with its isomer group and peak, the posterior
    /// over the placements, the site probabilities, the false localisation rates and the
    /// picked target-decoy `isomer_group_q` (docs/36_ptm_localisation.md). Written only when
    /// the stage runs. Version 2 adds the common-ion counts, the peak's elution bounds and,
    /// on peak representatives, the hypotheses and their log-likelihoods.
    pub const LOCALISATION: (&str, u32) = ("localisation", 2);
    /// The `localise` stage's experiment-level table (`localisation_experiment.parquet`):
    /// one row per consensus peak of `run-experiment`, its site probabilities from the summed
    /// log-likelihoods of the runs that observed it (docs/36_ptm_localisation.md). Written
    /// only when the stage runs on more than one run with `localise.combine_runs`.
    pub const LOCALISATION_EXPERIMENT: (&str, u32) = ("localisation_experiment", 1);
    /// The protein annotation side table (`protein_annotations.parquet`) beside a library's
    /// precursor table and in an output directory: one row per `protein` key (a library
    /// `protein` string, or one FASTA protein) with its `protein_ids`, `protein_names`,
    /// `genes` and `description`, all utf8, rows ascending by `protein`. Written by the
    /// library importer and by `digest`; `report` joins it to add the three name columns
    /// to the TSVs. Nothing else reads it, so every identification and quantity is the same
    /// with or without it (docs/15).
    pub const PROTEIN_ANNOTATIONS: (&str, u32) = ("protein_annotations", 1);

    /// The `peptides` schema a digest writes: [`PEPTIDES_V2`] when it records the
    /// protein N-terminus flag, else [`PEPTIDES`].
    pub fn peptides(protein_n_term: bool) -> (&'static str, u32) {
        if protein_n_term {
            PEPTIDES_V2
        } else {
            PEPTIDES
        }
    }

    /// The `spectra_ms1` schema a conversion writes: [`SPECTRA_MS1_V2`] when the source
    /// carries ion mobility, else [`SPECTRA_MS1`].
    pub fn spectra_ms1(has_im: bool) -> (&'static str, u32) {
        if has_im {
            SPECTRA_MS1_V2
        } else {
            SPECTRA_MS1
        }
    }

    /// The `spectra_ms2` schema a conversion writes: [`SPECTRA_MS2_V2`] when the source
    /// carries ion mobility, else [`SPECTRA_MS2`].
    pub fn spectra_ms2(has_im: bool) -> (&'static str, u32) {
        if has_im {
            SPECTRA_MS2_V2
        } else {
            SPECTRA_MS2
        }
    }

    /// [`spectra_ms2`], or [`SPECTRA_MS2_V3`] when the conversion recorded the Q1 sweep
    /// (`q1`), which only a source without ion mobility does.
    pub fn spectra_ms2_q1(has_im: bool, q1: bool) -> (&'static str, u32) {
        if q1 && !has_im {
            SPECTRA_MS2_V3
        } else {
            spectra_ms2(has_im)
        }
    }

    /// The `isolation_windows` schema a conversion writes: [`ISOLATION_WINDOWS_V2`] when
    /// the source carries ion mobility, else [`ISOLATION_WINDOWS`].
    pub fn isolation_windows(has_im: bool) -> (&'static str, u32) {
        if has_im {
            ISOLATION_WINDOWS_V2
        } else {
            ISOLATION_WINDOWS
        }
    }

    /// The chromatogram schema a table records: its layout (`extract.chromatogram_schema`,
    /// 1 or 2, which config validation enforces) and whether it carries the per-point 1/K0
    /// list: [`CHROMATOGRAMS`], [`CHROMATOGRAMS_V2`], [`CHROMATOGRAMS_V3`] or
    /// [`CHROMATOGRAMS_V4`].
    pub fn chromatograms(schema: u32, has_im: bool) -> (&'static str, u32) {
        match (schema == CHROMATOGRAMS_V2.1, has_im) {
            (false, false) => CHROMATOGRAMS,
            (true, false) => CHROMATOGRAMS_V2,
            (false, true) => CHROMATOGRAMS_V3,
            (true, true) => CHROMATOGRAMS_V4,
        }
    }

    /// [`chromatograms`], or [`CHROMATOGRAMS_V5`] / [`CHROMATOGRAMS_V6`] when the traces hold
    /// one point per Q1 cycle (`extract.q1_traces`), which extract refuses on spectra with 1/K0.
    pub fn chromatograms_q1t(schema: u32, has_im: bool, q1t: bool) -> (&'static str, u32) {
        match (q1t && !has_im, schema == CHROMATOGRAMS_V2.1) {
            (true, false) => CHROMATOGRAMS_V5,
            (true, true) => CHROMATOGRAMS_V6,
            (false, _) => chromatograms(schema, has_im),
        }
    }

    /// The `fragment_quant` schema a quant writes: [`FRAGMENT_QUANT_V6`] under the cross-run
    /// export of a pattern rule, [`FRAGMENT_QUANT_V5`] under any other cross-run export,
    /// else [`FRAGMENT_QUANT`].
    pub fn fragment_quant(cross_run_export: bool, pattern_export: bool) -> (&'static str, u32) {
        match (cross_run_export, pattern_export) {
            (true, true) => FRAGMENT_QUANT_V6,
            (true, false) => FRAGMENT_QUANT_V5,
            (false, _) => FRAGMENT_QUANT,
        }
    }

    /// The `peptide_quant_normalised` schema a normalisation writes:
    /// [`PEPTIDE_QUANT_NORMALISED_V2`] when it carries a key column of its source, else
    /// [`PEPTIDE_QUANT_NORMALISED`].
    pub fn peptide_quant_normalised(source_keys: bool) -> (&'static str, u32) {
        if source_keys {
            PEPTIDE_QUANT_NORMALISED_V2
        } else {
            PEPTIDE_QUANT_NORMALISED
        }
    }

    /// The `peptide_quant` schema a quant writes: [`PEPTIDE_QUANT_V3`] when it carries the
    /// first-pass flag, else [`PEPTIDE_QUANT`].
    pub fn peptide_quant(first_pass_flag: bool) -> (&'static str, u32) {
        if first_pass_flag {
            PEPTIDE_QUANT_V3
        } else {
            PEPTIDE_QUANT
        }
    }

    /// [`peptide_quant`], or [`PEPTIDE_QUANT_V4`] when the table carries `q1_quant`
    /// (`quant.q1_fragments`).
    pub fn peptide_quant_q1(first_pass_flag: bool, q1: bool) -> (&'static str, u32) {
        if q1 {
            PEPTIDE_QUANT_V4
        } else {
            peptide_quant(first_pass_flag)
        }
    }

    /// [`peptide_quant_q1`], or [`PEPTIDE_QUANT_V5`] when the table carries
    /// `quant_confidence` (`quant.quant_confidence`).
    pub fn peptide_quant_v(
        first_pass_flag: bool,
        q1: bool,
        confidence: bool,
    ) -> (&'static str, u32) {
        if confidence {
            PEPTIDE_QUANT_V5
        } else {
            peptide_quant_q1(first_pass_flag, q1)
        }
    }

    /// The `psms_extracted` schema an extract writes: [`PSMS_EXTRACTED_V4`] when the
    /// extracted spectra carry per-peak 1/K0, else [`PSMS_EXTRACTED`].
    pub fn psms_extracted(has_im: bool) -> (&'static str, u32) {
        if has_im {
            PSMS_EXTRACTED_V4
        } else {
            PSMS_EXTRACTED
        }
    }

    /// [`psms_extracted`], or [`PSMS_EXTRACTED_V5`] when the table carries the Q1-profile
    /// evidence (`q1`), which extract refuses on spectra with 1/K0.
    pub fn psms_extracted_q1(has_im: bool, q1: bool) -> (&'static str, u32) {
        if q1 && !has_im {
            PSMS_EXTRACTED_V5
        } else {
            psms_extracted(has_im)
        }
    }

    /// [`psms_extracted_q1`], or [`PSMS_EXTRACTED_V6`] when the table carries the
    /// per-fragment Q1 decision (`q1f`), which extract refuses on spectra with 1/K0.
    pub fn psms_extracted_q1f(has_im: bool, q1: bool, q1f: bool) -> (&'static str, u32) {
        if q1f && !has_im {
            PSMS_EXTRACTED_V6
        } else {
            psms_extracted_q1(has_im, q1)
        }
    }

    /// [`psms_extracted_q1f`], or [`PSMS_EXTRACTED_V7`] when the table carries the MS1
    /// isotope-envelope evidence (`ms1e`, `features.ms1_envelope`), which extract refuses on
    /// spectra with 1/K0.
    pub fn psms_extracted_ms1e(
        has_im: bool,
        q1: bool,
        q1f: bool,
        ms1e: bool,
    ) -> (&'static str, u32) {
        if ms1e && !has_im {
            PSMS_EXTRACTED_V7
        } else {
            psms_extracted_q1f(has_im, q1, q1f)
        }
    }

    /// [`psms_extracted_ms1e`], or [`PSMS_EXTRACTED_V8`] when the table carries the
    /// unfragmented-precursor or multi-scale Q1 columns (`q1s`, `features.q1_precursor` /
    /// `features.q1_multiscale`), which extract refuses on spectra with 1/K0.
    pub fn psms_extracted_q1s(
        has_im: bool,
        q1: bool,
        q1f: bool,
        ms1e: bool,
        q1s: bool,
    ) -> (&'static str, u32) {
        if q1s && !has_im {
            PSMS_EXTRACTED_V8
        } else {
            psms_extracted_ms1e(has_im, q1, q1f, ms1e)
        }
    }

    /// [`psms_extracted_q1s`], or [`PSMS_EXTRACTED_V9`] when the table carries the separable
    /// model's columns (`features.q1_separable`), which extract refuses on spectra with 1/K0.
    pub fn psms_extracted_sep(
        has_im: bool,
        q1: bool,
        q1f: bool,
        ms1e: bool,
        q1s: bool,
        sep: bool,
    ) -> (&'static str, u32) {
        if sep && !has_im {
            PSMS_EXTRACTED_V9
        } else {
            psms_extracted_q1s(has_im, q1, q1f, ms1e, q1s)
        }
    }

    /// The seed schema a search writes: [`SEED_PSMS_V2`] when the searched spectra carry
    /// per-peak 1/K0, else [`SEED_PSMS`].
    /// `run_windows` v1 (Float64), or v2 under `rt_im_train.run_windows_f32`.
    pub fn run_windows(f32: bool) -> (&'static str, u32) {
        if f32 {
            RUN_WINDOWS_F32
        } else {
            RUN_WINDOWS
        }
    }

    pub fn seed_psms(has_im: bool) -> (&'static str, u32) {
        if has_im {
            SEED_PSMS_V2
        } else {
            SEED_PSMS
        }
    }

    /// The precursor-library schema a table records: [`FRAGMENT_LIBRARY_PRECURSORS_V2`] when
    /// it carries `predicted_im`, else [`FRAGMENT_LIBRARY_PRECURSORS`].
    pub fn fragment_library_precursors(has_im: bool) -> (&'static str, u32) {
        if has_im {
            FRAGMENT_LIBRARY_PRECURSORS_V2
        } else {
            FRAGMENT_LIBRARY_PRECURSORS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::artifact::*;

    /// A 3D conversion records the versions it always has; only a source with ion
    /// mobility moves the three selectors, and the name never changes.
    #[test]
    fn spectra_selectors_keep_3d_at_v1() {
        assert_eq!(spectra_ms1(false), ("spectra_ms1", 1));
        assert_eq!(spectra_ms2(false), ("spectra_ms2", 1));
        assert_eq!(isolation_windows(false), ("isolation_windows", 1));
        assert_eq!(spectra_ms1(true), ("spectra_ms1", 2));
        assert_eq!(spectra_ms2(true), ("spectra_ms2", 2));
        assert_eq!(isolation_windows(true), ("isolation_windows", 2));
        assert_eq!(spectra_ms1(false), SPECTRA_MS1);
        assert_eq!(spectra_ms2(false), SPECTRA_MS2);
        assert_eq!(isolation_windows(false), ISOLATION_WINDOWS);
        assert_eq!(seed_psms(false), SEED_PSMS);
        assert_eq!(seed_psms(false), ("seed_psms", 1));
        assert_eq!(seed_psms(true), ("seed_psms", 2));
        assert_eq!(spectra_ms2_q1(false, false), ("spectra_ms2", 1));
        assert_eq!(spectra_ms2_q1(false, true), ("spectra_ms2", 3));
        assert_eq!(spectra_ms2_q1(true, false), ("spectra_ms2", 2));
        assert_eq!(spectra_ms2_q1(true, true), ("spectra_ms2", 2));
    }

    /// Extraction keeps main's 3D versions; 1/K0 moves psms_extracted to v4 and each
    /// chromatogram layout to its IM number.
    #[test]
    fn extraction_selectors_keep_3d_at_main_versions() {
        assert_eq!(psms_extracted(false), PSMS_EXTRACTED);
        assert_eq!(psms_extracted(false), ("psms_extracted", 2));
        assert_eq!(psms_extracted(true), ("psms_extracted", 4));
        assert_eq!(psms_extracted_q1(false, false), ("psms_extracted", 2));
        assert_eq!(psms_extracted_q1(false, true), ("psms_extracted", 5));
        assert_eq!(psms_extracted_q1(true, false), ("psms_extracted", 4));
        assert_eq!(
            psms_extracted_q1f(false, false, false),
            ("psms_extracted", 2)
        );
        assert_eq!(
            psms_extracted_q1f(false, true, false),
            ("psms_extracted", 5)
        );
        assert_eq!(
            psms_extracted_q1f(false, false, true),
            ("psms_extracted", 6)
        );
        assert_eq!(psms_extracted_q1f(false, true, true), ("psms_extracted", 6));
        assert_eq!(
            psms_extracted_q1f(true, false, false),
            ("psms_extracted", 4)
        );
        for (q1, q1f) in [(false, false), (true, false), (false, true), (true, true)] {
            assert_eq!(
                psms_extracted_ms1e(false, q1, q1f, false),
                psms_extracted_q1f(false, q1, q1f)
            );
            assert_eq!(
                psms_extracted_ms1e(false, q1, q1f, true),
                ("psms_extracted", 7)
            );
        }
        assert_eq!(
            psms_extracted_ms1e(true, false, false, true),
            ("psms_extracted", 4)
        );
        // v8 only with the unfragmented-precursor or multi-scale Q1 columns; without them
        // every earlier version is what it was.
        for (q1f, ms1e) in [(false, false), (true, false), (true, true)] {
            assert_eq!(
                psms_extracted_q1s(false, false, q1f, ms1e, false),
                psms_extracted_ms1e(false, false, q1f, ms1e)
            );
            assert_eq!(
                psms_extracted_q1s(false, false, q1f, ms1e, true),
                ("psms_extracted", 8)
            );
        }
        assert_eq!(
            psms_extracted_q1s(true, false, false, false, true),
            ("psms_extracted", 4)
        );
        assert_eq!(chromatograms(1, false), CHROMATOGRAMS);
        assert_eq!(chromatograms(2, false), CHROMATOGRAMS_V2);
        assert_eq!(chromatograms(1, true), ("chromatograms", 3));
        assert_eq!(chromatograms(2, true), ("chromatograms", 4));
    }

    /// Only the cross-run export moves `fragment_quant`, to v5, and to v6 under a pattern
    /// rule.
    #[test]
    fn fragment_quant_selector_keeps_v1_without_the_export() {
        assert_eq!(fragment_quant(false, false), FRAGMENT_QUANT);
        assert_eq!(fragment_quant(false, false), ("fragment_quant", 1));
        assert_eq!(fragment_quant(false, true), ("fragment_quant", 1));
        assert_eq!(fragment_quant(true, false), ("fragment_quant", 5));
        assert_eq!(fragment_quant(true, true), ("fragment_quant", 6));
    }

    /// Only a protein N-terminal rule moves `peptides`, to v2.
    #[test]
    fn peptides_selector_keeps_v1_without_a_protein_n_term_rule() {
        assert_eq!(peptides(false), PEPTIDES);
        assert_eq!(peptides(false), ("peptides", 1));
        assert_eq!(peptides(true), ("peptides", 2));
    }

    /// Only the first-pass flag moves `peptide_quant`, to v3.
    #[test]
    fn peptide_quant_selector_keeps_v2_without_the_flag() {
        assert_eq!(
            peptide_quant_normalised(false),
            ("peptide_quant_normalised", 1)
        );
        assert_eq!(
            peptide_quant_normalised(true),
            ("peptide_quant_normalised", 2)
        );
        assert_eq!(peptide_quant(false), PEPTIDE_QUANT);
        assert_eq!(peptide_quant(false), ("peptide_quant", 2));
        assert_eq!(peptide_quant(true), ("peptide_quant", 3));
        assert_eq!(peptide_quant_q1(false, false), ("peptide_quant", 2));
        assert_eq!(peptide_quant_q1(true, false), ("peptide_quant", 3));
        assert_eq!(peptide_quant_q1(false, true), ("peptide_quant", 4));
        assert_eq!(peptide_quant_q1(true, true), ("peptide_quant", 4));
        assert_eq!(peptide_quant_v(false, false, false), ("peptide_quant", 2));
        assert_eq!(peptide_quant_v(true, false, false), ("peptide_quant", 3));
        assert_eq!(peptide_quant_v(false, true, false), ("peptide_quant", 4));
        assert_eq!(peptide_quant_v(false, false, true), ("peptide_quant", 5));
        assert_eq!(peptide_quant_v(true, true, true), ("peptide_quant", 5));
    }
}
