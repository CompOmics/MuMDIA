//! Experiment-wide orchestrator `mumdia run-experiment`: every run's search chain, one
//! experiment-wide rescore, by default a second pass that searches every run again on the
//! empirical library of that pooled first pass (`mbr.strategy = second_pass`), then a by-run
//! split, per-run quantification and cross-run LFQ.
//!
//! The library is built or imported once and shared. Each run gets its own retention-time
//! calibration, its own extraction (chromatograms kept for quantification), and its own
//! competed table. The competed tables of all runs feed one rescore so the classifier and
//! FDR are experiment-wide.
//!
//! The library's retention-time adaptation (the multi-head calibration, or the fine-tune)
//! runs ONCE by default, on the first run whose seed has the anchors for it, and every other
//! run reuses that library and fits its own calibration on it (`experiment.rt_library_scope`).
//! It is the most expensive step of a large experiment, and adapting per run buys little once
//! each run is calibrated separately.

use std::time::Instant;

use anyhow::{Context, Result};
use arrow::array::{Array, BooleanArray, UInt32Array};
use arrow::compute::filter_record_batch;
use mumdia_core::config::{
    Config, MultiheadAnchors, NormalisationScope, QuantQColumn, RtLibraryScope, RunNaming,
};
use mumdia_core::manifest::Manifest;
use mumdia_core::schema::artifact;
use mumdia_io::table::Written;
use serde_json::json;
use tracing::{info, warn};

use crate::quant_lfq;
use crate::stages::quant::ChromTable;
use crate::stages::*;

pub struct RunExperimentParams<'a> {
    pub config: &'a Config,
    /// Path the config was loaded from; see `RunParams::config_path`.
    pub config_path: Option<&'a str>,
    pub fasta: Option<&'a str>,
    pub mzmls: &'a [String],
    /// Optional per-run labels; also the per-run subdir names. Absent, they are derived
    /// from `inputs` under `experiment.run_naming` (`default_run_names`).
    pub run_names: Option<&'a [String]>,
    /// Optional condition of each run, one per entry of `mzmls` (`--condition`, or the
    /// `condition` column of `--sample-sheet`); an empty entry has none. A run without one
    /// takes its condition from `experiment.conditions` by run name. Required for every run
    /// under `quant.normalisation_scope = condition`.
    pub conditions: Option<&'a [String]>,
    /// The inputs as the user gave them, one per entry of `mzmls`: a vendor file before
    /// `raw::ensure_mzml` converted it, otherwise the same path. Run names are taken from
    /// these, so a converted run is named after its vendor file, not its converted mzML.
    pub inputs: &'a [String],
    pub out_dir: &'a str,
    pub lib_precursors: Option<&'a str>,
    pub lib_fragments: Option<&'a str>,
    /// As `RunParams::lib_annotations`.
    pub lib_annotations: Option<&'a str>,
    pub max_spectra: usize,
    pub top_peaks_ms2: usize,
    /// The entries of `mzmls` that `raw::ensure_mzml` converted from vendor inputs; deleted
    /// once their spectra are written when `convert.keep_converted_mzml` is false.
    pub converted_mzml: &'a [String],
}

fn preflight(p: &RunExperimentParams) -> Result<()> {
    if p.mzmls.len() < 2 {
        anyhow::bail!(
            "run-experiment needs >= 2 --mzml files (got {})",
            p.mzmls.len()
        );
    }
    for m in p.mzmls {
        if !std::path::Path::new(m).exists() {
            anyhow::bail!("--mzml not found: {m}");
        }
    }
    crate::stages::run::refuse_unsupported_on_4d(p.config, p.mzmls)?;
    match (p.lib_precursors, p.lib_fragments) {
        (Some(lp), Some(lf)) => {
            for path in [lp, lf] {
                if !std::path::Path::new(path).exists() {
                    anyhow::bail!("library not found: {path}");
                }
            }
        }
        (None, None) => match p.fasta {
            Some(f) if std::path::Path::new(f).exists() => {
                crate::stages::run::refuse_decoy_free_digest(p.config)?
            }
            Some(f) => anyhow::bail!("--fasta not found: {f}"),
            None => {
                anyhow::bail!("provide either --fasta or both --lib-precursors and --lib-fragments")
            }
        },
        _ => anyhow::bail!("library-input mode requires both --lib-precursors and --lib-fragments"),
    }
    let cfg = p.config;
    if let Some(w) =
        crate::stages::peptidoforms::mz_limits_ignored_warning(cfg, p.lib_precursors.is_some())
    {
        warn!("{w}");
    }
    // `python::resolve` ran first and refused every role this configuration requires
    // without a usable interpreter (`Role::required_by`).
    crate::stages::run::warn_without_deeplc(cfg);
    crate::stages::run::warn_if_hybrid_library(p.lib_precursors, cfg);
    // Check the interpreters EXIST, not merely that the fields are set. The rescore runs
    // after every per-run chain, so on an 83-file batch a mistyped `rescore.python` used to
    // discard days of compute at the final stage. A wrong path is also the most likely error
    // when moving a config between machines.
    for (field, path) in [
        (
            "predict_frag.deeplc_python",
            cfg.predict_frag.deeplc_python.as_deref(),
        ),
        ("rescore.python", cfg.rescore.python.as_deref()),
    ] {
        if let Some(exe) = path {
            if crate::python::interpreter_missing(exe) {
                anyhow::bail!(
                    concat!(
                        "{} points at an interpreter that does not exist: {}. A config ",
                        "written for another machine is the usual cause; run ",
                        "`mumdia doctor --config <cfg>` to probe every configured sidecar ",
                        "environment before starting a long batch."
                    ),
                    field,
                    exe
                );
            }
        }
    }
    refuse_unchecked_cross_run_step(cfg)?;
    // The cross-run normalisation runs after every run's search, rescore and quant; a rank
    // the run count cannot carry used to fail there and leave no report.
    if !cfg.quant.normalisation.is_off() {
        crate::stages::quant_norm::check_rank(cfg.quant.normalisation_rank, p.mzmls.len())?;
    }
    Ok(())
}

/// Refuse the cross-run quant step ([`QuantConfig::needs_cross_run_fit`]) where its fit is
/// not yet known to be sound. The fit keys every reduction on `candidate_id` across runs, so
/// a candidate id must name the same precursor in every run. That holds for one shared
/// library and for the second pass's empirical library. It has not been checked for a
/// grouped run, whose bands write their own tables, nor for per-run library adaptation.
///
/// [`QuantConfig::needs_cross_run_fit`]: mumdia_core::config::QuantConfig::needs_cross_run_fit
fn refuse_unchecked_cross_run_step(cfg: &Config) -> Result<()> {
    if !cfg.quant.needs_cross_run_fit() {
        return Ok(());
    }
    if cfg.groups.window_groups > 1 {
        anyhow::bail!(
            "the cross-run quant step (quant.fragment_selection = cross_run, \
             pattern_fit or pattern_profile, quant.baseline_source = experiment or \
             quant.fixed_scan_halfwidth_scale > 0) is not supported with \
             groups.window_groups > 1: candidate_id stability across a \
             grouped run's bands has not been checked"
        );
    }
    if cfg.experiment.rt_library_scope == RtLibraryScope::PerRun {
        anyhow::bail!(
            "the cross-run quant step (quant.fragment_selection = cross_run, \
             pattern_fit or pattern_profile, quant.baseline_source = experiment or \
             quant.fixed_scan_halfwidth_scale > 0) is not supported with \
             experiment.rt_library_scope = per_run: candidate_id \
             stability across per-run libraries has not been checked. Use first_run_only."
        );
    }
    Ok(())
}

/// Output of one per-run search chain (ungrouped or grouped).
struct RunChainOut {
    competed: Vec<String>,
    competed_drops: Vec<Vec<u32>>,
    chroms: Vec<ChromTable>,
    groups_dir: Option<String>,
}

/// Clear large second-pass lookup structures once `q1_extracted` and `first_pass_ids` are
/// built, leaving manifest metadata (`library.precursors`, `fragments`, summaries) intact.
fn release_second_pass_lookup_state(second: &mut Option<SecondPassOut>) {
    if let Some(sp) = second.as_mut() {
        sp.competed = Vec::new();
        sp.chroms = Vec::new();
        sp.psms_extracted = Vec::new();
        sp.library.entry_ids = Vec::new();
        sp.library.entry_of = Vec::new();
        sp.library.first_pass_accepted.clear();
    }
}

/// Single-pass inverted-index construction of each run's first-pass candidate ids from
/// `second_pass::AcceptedBySource`, avoiding `O(R * 2E * log(R*E))` repeated lookups.
fn build_first_pass_ids(
    n_runs: usize,
    entry_of: &[u32],
    accepted: &crate::stages::second_pass::AcceptedBySource,
) -> Vec<std::collections::BTreeSet<u32>> {
    let mut runs_by_entry: std::collections::HashMap<u32, Vec<u32>> =
        std::collections::HashMap::new();
    for src in 0..n_runs {
        let src_u32 = src as u32;
        for &entry in accepted.of_source(src_u32) {
            runs_by_entry.entry(entry).or_default().push(src_u32);
        }
    }
    // `entry_of` is traversed in strictly ascending `c = 0..entry_of.len()`, and each source
    // slice holds unique entries, so every `sorted[src]` is strictly ascending and unique.
    let mut sorted: Vec<Vec<u32>> = vec![Vec::new(); n_runs];
    for (c, &entry) in entry_of.iter().enumerate() {
        if let Some(srcs) = runs_by_entry.get(&entry) {
            let cid = c as u32;
            for &src in srcs {
                sorted[src as usize].push(cid);
            }
        }
    }
    drop(runs_by_entry);
    sorted
        .into_iter()
        .map(|v| v.into_iter().collect())
        .collect()
}

/// What the second pass of match-between-runs produced: each run's competed table and
/// chromatograms on the empirical library, in run order, and the library.
struct SecondPassOut {
    competed: Vec<String>,
    chroms: Vec<ChromTable>,
    library: second_pass::EmpiricalLibrary,
    /// Every run's `psms_extracted` of the second pass, by run, for the shadow 1/K0 term.
    psms_extracted: Vec<String>,
    /// Some run's spectra carry 1/K0, so the diagnostics are written to
    /// `empirical_library.json` (a 3D experiment's summary is what it always was).
    has_im: bool,
}

/// The experiment's scored table and its hash: under a second pass that applied, the rescore
/// of its competed tables, with the second pass's chromatograms that its candidate ids (the
/// empirical library's) index; otherwise the first pass, copied up from `first_pass/` under
/// a second pass that did not apply, whose chromatograms stay the first pass's (`None`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn second_pass_result(
    cfg: &Config,
    ch: &str,
    out_dir: &str,
    second: &mut Option<SecondPassOut>,
    second_pass_on: bool,
    first_scored: &str,
    first_written: Written,
    shadow_windows: &[String],
    n_runs: usize,
) -> Result<(String, Written, Option<Vec<Vec<ChromTable>>>)> {
    let d = |name: &str| format!("{out_dir}/{name}");
    match second {
        Some(sp) => {
            let scored = d("scored_combined.parquet");
            // Second-pass rescore overrides (`mbr.second_pass_prefilter_*`, `train_fdr`, `seeds`).
            let second_rescore = cfg.second_pass_rescore();
            if cfg.mbr.second_pass_prefilter_keep_decoys.is_some()
                || cfg.mbr.second_pass_prefilter_min_psms.is_some()
            {
                info!(
                    keep_decoys = second_rescore.prefilter_keep_decoys,
                    min_psms = second_rescore.prefilter_min_psms,
                    first_pass_keep_decoys = cfg.rescore.prefilter_keep_decoys,
                    first_pass_min_psms = cfg.rescore.prefilter_min_psms,
                    "run-experiment: second-pass rescore prefilter settings"
                );
            }
            let written = rescore::run_hashed(rescore::RescoreParams {
                competed: &sp.competed,
                sources: None,
                out: &scored,
                work_dir: &rescore::sidecar_work_dir(&d("sidecar_work")),
                script_dir: &cfg.predict_frag.sidecar_script_dir,
                cfg: &second_rescore,
                config_hash: ch,
                // The second pass's own extracted rows: its candidate ids are the empirical
                // library's, not the first pass's.
                shadow: Some(
                    crate::stages::shadow::ShadowInputs::new(&sp.library.fragments, shadow_windows)
                        .with_psms_extracted(&sp.psms_extracted),
                ),
            })?;
            // The second pass against the first: logged always, and written to
            // `empirical_library.json` on an experiment with ion mobility.
            let diag = second_pass::diagnose(&sp.library, &scored, n_runs)?;
            if sp.has_im {
                second_pass::record_diagnostics(&mut sp.library, diag)?;
            }
            if !cfg.mbr.first_pass_flag && !cfg.quant.quant_confidence {
                sp.library.first_pass_accepted.clear();
            }
            let chroms = sp.chroms.iter().map(|c| vec![c.clone()]).collect();
            Ok((scored, written, Some(chroms)))
        }
        // The experiment's `scored_combined.parquet` is the result either way: the first pass,
        // copied up from `first_pass/` with its report when the second pass did not apply.
        None if second_pass_on => {
            let scored = d("scored_combined.parquet");
            for (src, dst) in [
                (first_scored.to_string(), scored.clone()),
                (
                    format!("{first_scored}.report.json"),
                    format!("{scored}.report.json"),
                ),
            ] {
                std::fs::copy(&src, &dst)
                    .with_context(|| format!("copying the first pass {src} to {dst}"))?;
            }
            Ok((scored, first_written, None))
        }
        None => Ok((first_scored.to_string(), first_written, None)),
    }
}

/// The first pass's `w_im` of a run, from its `cal.json`: `None` for a run without one (every
/// 3D run) or with a non-finite or non-positive one.
fn first_pass_w_im(cal: &str) -> Option<f64> {
    let v: serde_json::Value = mumdia_io::json::read_json(cal).ok()?;
    v.get("w_im")?
        .as_f64()
        .filter(|w| w.is_finite() && *w > 0.0)
}

/// The quantification trace pad of one second-pass run (`extract::TracePad::for_quant`),
/// whether or not its spectra carry 1/K0. The second-pass RT window is narrow around the
/// consensus retention time on 3D data too (ProteoBench Astral: `w_rt` 4.5-12.7 s per run,
/// against the 9.8 s a +-3-scan integration window needs), and without the pad quant
/// integrates the fixed window of an apex near the window's edge over fewer samples than it
/// asks for. `None` for the walked integration window (no fixed half-width), and `None` with a
/// warning without `extract.emit_rt_window`, which the features stage needs to cut the padded
/// traces back to the window.
fn second_pass_trace_pad(cfg: &Config, run: &str) -> Option<extract::TracePad> {
    let pad = extract::TracePad::for_quant(&cfg.quant)?;
    if cfg.extract.emit_rt_window {
        return Some(pad);
    }
    warn!(
        run = %run,
        "run-experiment: second pass without extract.emit_rt_window, so the chromatograms are \
         not padded for quantification and a fixed integration window near the RT window's \
         edge is clipped"
    );
    None
}

/// The second pass (`mbr.strategy = second_pass`): the empirical library of the first pass's
/// pooled scored table (`second_pass::build_library`) into `<out>/library`, then every run
/// searched again on it from the spectra its first pass converted (`run_dirs[i]/spectra`),
/// into `<out>/<name>`: a seed against the empirical library, which every run shares, its own
/// retention-time calibration on that seed, extract, features and compete. `None` when the
/// first pass accepted nothing, so there is nothing to search again.
///
/// The fragment-rarity prescreen is off here: the empirical library is already the screened
/// set, and the second pass must search all of it. Under `parallel_runs = auto` the runs are
/// pulled from the plan's queue, otherwise they run in chunks of `par` as the first pass did:
/// the plan made for the first pass is reused as it is.
///
/// The chain gets up to two settings of its own (`chain::PassExtras`):
///
/// - on a run whose spectra carry 1/K0 only, a 1/K0 window floor: a consensus 1/K0
///   calibrates to a narrower window than the fragments' own mobility scatter supports, so
///   the fitted width is widened by the fragment half-width in quadrature and capped at the
///   run's first-pass `w_im` (`rt_im_train::fragment_width_w_im`; recorded in `cal.json` as
///   `im_window_floor`). Not yet measured on a multi-run diaPASEF entrapment;
/// - on every run, 3D or 4D, a quantification trace pad ([`second_pass_trace_pad`]): the
///   narrow second-pass RT window would clip the fixed integration window and its baseline
///   flanks of an apex near its edge.
///
/// Retrace runs here as in the first pass (`finish_run` with `retrace` on).
///
/// `plan` is the first pass's run plan. The second pass starts no DeepLC workers, so under
/// `parallel_runs = auto` it resolves a fresh thread-sized plan, pre-loads the empirical
/// library when concurrent, runs its first run alone, bounds the rest by its peak
/// (`sched::run_first_alone_with_shared`), and leaves that plan in `plan` for quant.
/// First-pass fragment mass calibration path for a run when `mbr.second_pass_reuse_mass_cal`
/// is on and the file exists; `None` otherwise.
fn first_pass_mass_cal(cfg: &Config, run_dir: &str, has_im: bool) -> Option<String> {
    if !cfg.mbr.second_pass_reuse_mass_cal {
        return None;
    }
    let first_seed = format!("{run_dir}/seed_psms.parquet");
    let mc = crate::stages::rt_bootstrap::recalibration(
        cfg,
        run_dir,
        &first_seed,
        has_im,
        crate::stages::rt_bootstrap::recal::bootstrapped_here(run_dir),
    )
    .and_then(|r| r.mass_cal)
    .unwrap_or_else(|| crate::masscal::json_path(&first_seed));
    std::path::Path::new(&mc).exists().then_some(mc)
}

/// Holds a shared resource across `remaining` calls and clears the slot immediately when
/// the last caller finishes (dropping its local `Arc` before decrementing the counter).
struct CountdownSlot<T> {
    slot: std::sync::Mutex<Option<std::sync::Arc<T>>>,
    remaining: std::sync::atomic::AtomicUsize,
}

impl<T> CountdownSlot<T> {
    fn new(value: T, count: usize) -> Self {
        Self {
            slot: std::sync::Mutex::new(Some(std::sync::Arc::new(value))),
            remaining: std::sync::atomic::AtomicUsize::new(count),
        }
    }

    fn take_ref(&self) -> Option<std::sync::Arc<T>> {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(std::sync::Arc::clone)
    }

    /// Drop `held` and decrement the countdown; returns `true` when this call cleared the slot.
    fn release(&self, held: Option<std::sync::Arc<T>>) -> bool {
        drop(held);
        if self
            .remaining
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            let dropped = self.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            drop(dropped);
            return true;
        }
        false
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
    }
}

/// Load `extract::SharedLibrary` and measure its conservative pinned byte footprint (max of
/// logical resident bytes and observed RSS delta across loading it).
fn load_shared_measured(
    label: &str,
    lib_p: &str,
    lib_f: &str,
    cfg: &mumdia_core::config::ExtractConfig,
) -> Result<(extract::SharedLibrary, u64)> {
    let rss0 = crate::sched::memory_reading().map(|m| m.resident);
    let lib = extract::SharedLibrary::load(lib_p, lib_f, cfg)?;
    let rss1 = crate::sched::memory_reading().map(|m| m.resident);
    let logical = lib.resident_bytes() as u64;
    let pinned = measure_pinned_bytes(rss0, rss1, logical);
    crate::memlog::report(
        label,
        &[("logical", logical as usize), ("pinned", pinned as usize)],
    );
    Ok((lib, pinned))
}

const PASS2_FLOOR_MIN_RUNS: usize = 32;
const PASS2_FLOOR_MIN_ROWS: u64 = 25_000_000;
const PASS2_FLOOR_GATE_MIN_SCORE: f64 = 0.25;
const PASS2_FLOOR_GATE_SUPPORT_MIN: f64 = 0.50;

/// Apply the second-pass cohort memory guard for large cohorts (`>= 32` runs and
/// estimated `n_emp * n_runs > 25M` rows). Leaves smaller cohorts and explicit
/// `mbr.second_pass_gate_min_score` / `mbr.second_pass_gate_support_min` overrides intact.
/// Returns `(applied_score_floor, applied_support_floor, advisory_unbounded)`.
pub(crate) fn apply_pass2_cohort_floor(
    cfg: &Config,
    cfg2: &mut Config,
    n_runs: usize,
    n_emp: u64,
    has_im: bool,
) -> (bool, bool, bool) {
    let est_pass2_rows = n_emp.saturating_mul(n_runs as u64);
    if est_pass2_rows <= PASS2_FLOOR_MIN_ROWS {
        return (false, false, false);
    }
    let mut applied_score = false;
    let mut applied_support = false;
    if n_runs >= PASS2_FLOOR_MIN_RUNS {
        if !cfg.mbr.explicit_gate_min_score && cfg2.extract.gate_min_score == 0.0 {
            cfg2.extract.gate_min_score = PASS2_FLOOR_GATE_MIN_SCORE;
            applied_score = true;
        }
        if has_im && cfg.mbr.second_pass_gate_support_min.is_none() {
            cfg2.extract.gate_support_min = Some(PASS2_FLOOR_GATE_SUPPORT_MIN);
            applied_support = true;
        }
    }
    let advisory_unbounded = cfg2.extract.gate_min_score == 0.0;
    (applied_score, applied_support, advisory_unbounded)
}

#[allow(clippy::too_many_arguments)]
fn search_second_pass(
    cfg: &Config,
    ch: &str,
    first_scored: &str,
    lib_p: &str,
    lib_f: &str,
    names: &[String],
    run_dirs: &[String],
    out: &str,
    exp_root: &str,
    library_input: bool,
    inputs: &std::collections::BTreeSet<String>,
    plan: &mut crate::sched::RunConcurrency,
    par: usize,
    pool_bank: &crate::sched::PoolBank,
) -> Result<Option<SecondPassOut>> {
    // The first pass's extracted rows and chromatograms, by source, for the consensus 1/K0
    // and optional empirical Pass 2 spectra.
    let first_psms: Vec<String> = run_dirs
        .iter()
        .map(|d| format!("{d}/psms_extracted.parquet"))
        .collect();
    let first_chroms: Vec<String> = run_dirs
        .iter()
        .map(|d| format!("{d}/chromatograms.parquet"))
        .collect();
    let library = second_pass::build_library(&second_pass::BuildParams {
        scored: first_scored,
        lib_precursors: lib_p,
        lib_fragments: lib_f,
        psms_extracted: &first_psms,
        chromatograms: &first_chroms,
        out_dir: &format!("{out}/library"),
        q: cfg.mbr.q_anchor,
        empirical_spectra: cfg.mbr.second_pass_empirical_spectra,
        empirical_spectra_prior: cfg.mbr.second_pass_empirical_spectra_prior,
        predicted_fragments: !cfg.quant.pattern_source.is_extracted(),
        empirical_rt: second_pass::EmpiricalRtOptions {
            enabled: cfg.mbr.second_pass_empirical_rt,
            rt_window_min_s: cfg.mbr.second_pass_rt_window_min_s,
            apex_rt_prior_sigma: cfg.mbr.second_pass_apex_rt_prior_sigma,
            apex_count_tol: cfg.mbr.second_pass_apex_count_tol,
        },
    })?;
    if library.targets == 0 {
        return Ok(None);
    }
    cleanup_pass1_unconditional_intermediates(cfg.output.retain, exp_root, run_dirs, inputs);
    let has_im = run_dirs.iter().any(|d| {
        convert::ConvertOutputs::existing(&format!("{d}/spectra"))
            .is_ok_and(|co| crate::instrument::spectra_has_im(&co.ms2))
    });
    let mut cfg2 = cfg.clone();
    cfg2.prescreen.enabled = false;
    // `mbr.second_pass_gate_support_min` is this extraction's support gate: when set, its
    // value, and unset 0 on 1/K0 spectra (the diaPASEF default).
    cfg2.apply_second_pass_extract(has_im);
    let n_emp = mumdia_io::table::nrows(&library.precursors).unwrap_or(library.targets * 2);
    let est_pass2_rows = n_emp.saturating_mul(names.len() as u64);
    let (applied_score, applied_support, advisory_unbounded) =
        apply_pass2_cohort_floor(cfg, &mut cfg2, names.len(), n_emp, has_im);
    if applied_score {
        warn!(
            runs = names.len(),
            empirical_precursors = n_emp,
            est_pass2_rows,
            gate_min_score = PASS2_FLOOR_GATE_MIN_SCORE,
            "run-experiment: second pass cohort floor set extract.gate_min_score = {} \
             (set mbr.second_pass_gate_min_score explicitly to override)",
            PASS2_FLOOR_GATE_MIN_SCORE
        );
    }
    if applied_support {
        warn!(
            runs = names.len(),
            empirical_precursors = n_emp,
            est_pass2_rows,
            gate_support_min = PASS2_FLOOR_GATE_SUPPORT_MIN,
            "run-experiment: second pass cohort floor set extract.gate_support_min = {} on IM data \
             (set mbr.second_pass_gate_support_min explicitly to override)",
            PASS2_FLOOR_GATE_SUPPORT_MIN
        );
    }
    if advisory_unbounded {
        warn!(
            runs = names.len(),
            empirical_precursors = n_emp,
            est_pass2_rows,
            "run-experiment: second pass has ~{est_pass2_rows} estimated candidate rows with \
             extract.gate_min_score = 0.0; consider setting mbr.second_pass_gate_min_score \
             (e.g. 0.25) to bound memory"
        );
    }
    let cfg2 = &cfg2;
    let t_lib = Instant::now();
    let rss0 = crate::sched::memory_reading().map(|m| m.resident);
    let windows: Vec<String> = run_dirs
        .iter()
        .map(|d| format!("{d}/spectra/isolation_windows.parquet"))
        .collect();
    let seed_lib = search_seed::SeedLibrary::load(
        &library.precursors,
        &library.fragments,
        None,
        None,
        &cfg.search_seed,
        cfg.extract.bucket_size,
        &windows,
    )?;
    let rss1 = crate::sched::memory_reading().map(|m| m.resident);
    let seed_lib_logical = seed_lib.resident_bytes() as u64;
    let seed_lib_bytes = measure_pinned_bytes(rss0, rss1, seed_lib_logical);
    crate::memlog::report(
        "run_experiment:pass2_seed_lib_load",
        &[
            ("logical", seed_lib_logical as usize),
            ("pinned", seed_lib_bytes as usize),
        ],
    );
    info!(
        candidates = seed_lib.n_candidates(),
        pinned_bytes = seed_lib_bytes,
        elapsed_ms = t_lib.elapsed().as_millis() as u64,
        "run-experiment: second pass, one seed library for every run"
    );
    let n = names.len();
    let seed_slot = CountdownSlot::new(seed_lib, n);
    let threads_budget = rayon::current_num_threads();
    let pass2_base = if plan.is_auto() {
        crate::sched::resolve_for_host(0, n, threads_budget)
    } else {
        *plan
    };
    let effective_par = if plan.is_auto() {
        pass2_base.par
    } else {
        par.max(1)
    };
    let (mut shared_ext_lib, ext_lib_bytes) = if n > 1 && effective_par > 1 {
        let (l, b) = load_shared_measured(
            "run_experiment:pass2_shared_lib",
            &library.precursors,
            &library.fragments,
            &cfg2.extract,
        )?;
        (Some(std::sync::Arc::new(l)), b)
    } else {
        (None, 0)
    };
    let pinned_p2 = seed_lib_bytes.saturating_add(ext_lib_bytes);
    let decoy_confirmed = std::sync::atomic::AtomicBool::new(false);
    let pass1_cleaned = std::sync::atomic::AtomicBool::new(false);
    let one = |&i: &usize, ext_lib: Option<&extract::SharedLibrary>| -> Result<(String, String)> {
        info!(run = %names[i], i = i + 1, n, "run-experiment: second pass");
        let run_out = format!("{out}/{}", names[i]);
        std::fs::create_dir_all(&run_out).with_context(|| format!("creating {run_out}"))?;
        let co = convert::ConvertOutputs::existing(&format!("{}/spectra", run_dirs[i]))?;
        // Nothing between this seed and the run's extract starts a sidecar or needs the
        // memory (the second pass adapts no library), so extract searches the flat MS2 run
        // the seed decoded when `chain::should_lend_ms2` allows it.
        let held_seed = seed_slot.take_ref();
        let seed_res = seed_run_lending(
            cfg2,
            &library.precursors,
            &library.fragments,
            &co,
            &run_out,
            held_seed.as_deref(),
        );
        if seed_slot.release(held_seed) {
            crate::memlog::report(
                "run_experiment:pass2_seed_lib_drop",
                &[("logical", seed_lib_logical as usize), ("pinned", 0)],
            );
        }
        let (seed, lent_ms2) = seed_res?;
        // The run's own settings: the 1/K0 window rule on 4D data only (a 3D run has no
        // first-pass `w_im`), the quantification trace pad on every run. rt-im-train applies
        // the rule to the width it fits (`rt_im_train::fragment_width_w_im`), so
        // `im_window_min` stays the configured one.
        let mut extras = crate::stages::chain::PassExtras::default();
        let first_cal = format!("{}/cal.json", run_dirs[i]);
        if let Some(w) = first_pass_w_im(&first_cal) {
            extras.im_window_floor = Some(crate::stages::rt_im_train::ImWindowFloor {
                configured: cfg2.rt_im_train.im_window_min,
                first_pass_w_im: w,
                source: &first_cal,
                fragment_width: true,
            });
            info!(
                run = %names[i],
                first_pass_w_im = w,
                "run-experiment: second pass, 1/K0 window from the fitted width and the \
                 fragment half-width, capped at the first pass's"
            );
        }
        extras.trace_pad = second_pass_trace_pad(cfg, &names[i]);
        extras.empirical_rt = library.run_rt.get(&(i as u32));
        extras.empirical_im = library.run_im.get(&(i as u32));
        if let Some(emp) = extras.empirical_rt {
            let s = emp.summary;
            info!(
                run = %names[i],
                n_anchors = s.n_anchors,
                cross_run = s.cross_run_anchors,
                sigma_mad_s = format_args!("{:.2}", s.sigma_mad_s),
                p95_s = format_args!("{:.2}", s.p95_s),
                p99_s = format_args!("{:.2}", s.p99_s),
                p995_s = format_args!("{:.2}", s.p995_s),
                w_rt_s = format_args!("{:.2}", s.w_rt_s),
                apex_rt_prior_s = format_args!("{:.2}", s.apex_rt_prior_s),
                apex_count_tol = ?s.apex_count_tol,
                "run-experiment: second pass, empirical Pass-1 RT calibration"
            );
        }
        let first_mass_cal = cfg
            .mbr
            .second_pass_reuse_mass_cal
            .then(|| {
                let has_im_i = crate::instrument::spectra_has_im(&co.ms2);
                first_pass_mass_cal(cfg, &run_dirs[i], has_im_i)
            })
            .flatten();
        extras.mass_cal = first_mass_cal.as_deref();
        let (comp, chrom) = finish_run(
            cfg2,
            ch,
            &library.precursors,
            &library.fragments,
            &co,
            &seed,
            &run_out,
            true,
            extras,
            lent_ms2,
            ext_lib,
        )?;
        // Under tiers that drop converted peak tables (`evidence`, `results`), nothing reads
        // this run's `spectra_ms1.parquet` after its second-pass extract finishes, whether or
        // not the second pass applies.
        if !crate::retain::keeps(cfg.output.retain, crate::retain::Class::Spectra) {
            crate::retain::remove_early(
                &co.ms1,
                crate::retain::Class::Spectra,
                "MS1 peak table after the second pass's extract",
            );
        }
        // The first Pass-2 run that yields any decoy proves Pass 2 cannot fall back to Pass 1
        // (`has_any_decoy`), so superseded Pass-1 evidence and FASTA-built root library go
        // immediately instead of coexisting with every remaining Pass-2 run.
        if !decoy_confirmed.load(std::sync::atomic::Ordering::Acquire) && has_any_decoy(&comp)? {
            decoy_confirmed.store(true, std::sync::atomic::Ordering::Release);
            if !pass1_cleaned.swap(true, std::sync::atomic::Ordering::AcqRel) {
                cleanup_pass1_superseded_evidence(
                    cfg.output.retain,
                    exp_root,
                    run_dirs,
                    library_input,
                    inputs,
                );
            }
        }
        Ok((comp, chrom))
    };
    let all: Vec<usize> = (0..n).collect();
    let done: Vec<(String, String)> = if plan.is_auto() {
        let first_ext = shared_ext_lib.clone();
        crate::sched::run_first_alone_with_shared(
            pass2_base,
            threads_budget,
            "run-experiment",
            "the first run's second pass",
            pinned_p2,
            1,
            &all,
            move |&i| {
                let ext = first_ext;
                one(&i, ext.as_deref())
            },
            move |p, rest| {
                *plan = p;
                let ext = if p.par <= 1 || rest.len() <= 1 {
                    drop(shared_ext_lib.take());
                    None
                } else {
                    shared_ext_lib.as_deref()
                };
                let _io = acquire_chain_io_guards(cfg, p.par);
                pool_bank.map_pooled(p, rest, |&i| one(&i, ext))
            },
        )?
    } else {
        let p2_plan = crate::sched::RunConcurrency::explicit_pooled(par, n, threads_budget);
        let _io = acquire_chain_io_guards(cfg, p2_plan.par);
        let ext = shared_ext_lib.as_deref();
        let done = pool_bank.map_pooled(p2_plan, &all, |&i| one(&i, ext))?;
        drop(_io);
        drop(shared_ext_lib);
        done
    };
    drop(seed_slot);
    let (competed, chroms): (Vec<String>, Vec<ChromTable>) = done
        .into_iter()
        .map(|(c, h)| (c, ChromTable::whole(&h)))
        .unzip();
    // The pooled rescore needs decoys to estimate an FDR. Real data always leaves some; a
    // synthetic or near-empty experiment can extract none in the second pass's narrow windows,
    // and then the first pass stands.
    if !decoy_confirmed.load(std::sync::atomic::Ordering::Acquire) {
        warn!(
            "run-experiment: the second pass extracted no decoy PSM, so it cannot estimate an \
             FDR of its own"
        );
        return Ok(None);
    }
    let psms_extracted = names
        .iter()
        .map(|nm| format!("{out}/{nm}/psms_extracted.parquet"))
        .collect();
    Ok(Some(SecondPassOut {
        competed,
        chroms,
        library,
        psms_extracted,
        has_im,
    }))
}

/// Whether `table` holds at least one `"decoy"` row in its `label` column,
/// short-circuiting on the first batch that contains one.
fn has_any_decoy(table: &str) -> Result<bool> {
    let f = mumdia_io::table::TableFile::open(table)?;
    for b in f.batches(Some(&["label"]), 1 << 16)? {
        let b = b?;
        let label = arrow::compute::cast(b.column(0), &arrow::datatypes::DataType::Utf8)?;
        let label = label
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .expect("cast to utf8");
        if (0..label.len()).any(|i| label.is_valid(i) && label.value(i) == "decoy") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Remove Pass-1 files that are unconditionally `Class::Intermediate` (dropped by every
/// retention tier below `all` whether or not the second pass applies) once
/// `second_pass::build_library` has succeeded and no longer reads the base library.
fn cleanup_pass1_unconditional_intermediates(
    retain: mumdia_core::config::Retain,
    exp_root: &str,
    run_dirs: &[String],
    inputs: &std::collections::BTreeSet<String>,
) {
    if retain == mumdia_core::config::Retain::All {
        return;
    }
    for t in crate::retain::ROOT_INTERMEDIATE {
        if !inputs.contains(*t) {
            crate::retain::remove_early(
                &format!("{exp_root}/{t}"),
                crate::retain::Class::Intermediate,
                "first-pass root intermediate after empirical library build",
            );
        }
    }
    for dir in run_dirs {
        for t in ["run.pin", "candidate_audit.parquet"] {
            crate::retain::remove_early(
                &format!("{dir}/{t}"),
                crate::retain::Class::Intermediate,
                "first-pass run intermediate after empirical library build",
            );
        }
    }
}

/// Remove superseded Pass-1 evidence (`RUN_EVIDENCE`) and FASTA-built root library
/// (`ROOT_LIBRARY`, never user-supplied inputs) once at least one Pass-2 run has
/// confirmed a decoy PSM (making fallback to Pass 1 impossible).
fn cleanup_pass1_superseded_evidence(
    retain: mumdia_core::config::Retain,
    exp_root: &str,
    run_dirs: &[String],
    library_input: bool,
    inputs: &std::collections::BTreeSet<String>,
) {
    if retain == mumdia_core::config::Retain::All {
        return;
    }
    for dir in run_dirs {
        for t in crate::retain::RUN_EVIDENCE {
            crate::retain::remove_early(
                &format!("{dir}/{t}"),
                crate::retain::Class::Intermediate,
                "first-pass evidence after second-pass decoys confirmed",
            );
        }
    }
    if !library_input {
        for t in crate::retain::ROOT_LIBRARY {
            if !inputs.contains(*t) {
                crate::retain::remove_early(
                    &format!("{exp_root}/{t}"),
                    crate::retain::Class::Intermediate,
                    "FASTA-built root library after second-pass decoys confirmed",
                );
            }
        }
    }
}

/// One grouped run's whole chain (`groups.window_groups > 1`): convert, then seed,
/// calibration, extract, features and compete one isolation-window group at a time, with the
/// pooled competed table and chromatograms under the names the pooled stages below read,
/// exactly as in the single-run orchestrator. An ungrouped run is converted and seeded with
/// the others and continues in [`chain_after_seed`].
///
/// `shared_rt_lib` is an earlier grouped run's `groups/` directory whose adapted bands this
/// run reuses (`experiment.rt_library_scope = first_run_only`). Returns `(competed,
/// chromatograms, this run's groups/ directory)`, where `competed` is the run's competed
/// tables in row order: one, or the band tables when its pooled table was not written
/// (`groups.pool_competed = false`).
#[allow(clippy::too_many_arguments)]
fn process_grouped_run(
    cfg: &Config,
    ch: &str,
    lib_p_base: &str,
    lib_f: &str,
    // Whether the experiment was given a library rather than a FASTA. Only the caller
    // knows, and the multi-head default is scoped on it.
    library_input: bool,
    // `RtImTrainConfig::multihead_heads`, resolved once by the caller.
    mh_heads: usize,
    mzml: &str,
    out: &str,
    top_peaks_ms2: usize,
    max_spectra: usize,
    shared_rt_lib: Option<&str>,
    // `lib_p_base` is the experiment-level base-model re-prediction of the imported iRT.
    library_irt_repredicted: bool,
    // An earlier grouped run's `groups/` directory whose band slices this run may reuse.
    slices_from: Option<&str>,
    // `lib_p_base` carries placeholder iRT the multi-head calibration must replace in full
    // (`predict_frag.defer_deeplc_to_multihead`).
    irt_placeholder: bool,
    // How many conversions share the caller's rayon pool simultaneously (`ZTS-22`).
    convert_par: usize,
) -> Result<RunChainOut> {
    debug_assert!(cfg.groups.window_groups > 1);
    let co = convert_run(
        cfg,
        mzml,
        out,
        top_peaks_ms2,
        max_spectra,
        library_input,
        convert_par,
    )?;
    let pooled = crate::stages::run_groups::run(crate::stages::run_groups::GroupRun {
        cfg,
        config_hash: ch,
        converted: &co,
        lib_precursors: lib_p_base,
        lib_fragments: lib_f,
        out_dir: out,
        man: None,
        shared_bands: shared_rt_lib,
        mh_heads,
        library_input,
        library_irt_repredicted,
        slices_from,
        irt_placeholder,
        pool_shared: false,
        may_delete_slices: false,
    })?;
    Ok(RunChainOut {
        competed: pooled.competed,
        competed_drops: pooled.competed_drops,
        chroms: pooled.chromatograms,
        groups_dir: Some(format!("{out}/groups")),
    })
}

/// The run that adapts the library's retention times for the others under
/// `rt_library_scope = first_run_only`, from the runs' seeds in run order: the first one on
/// which the multi-head calibration would not be skipped for want of anchors
/// (`rt_im_train::plan_anchors`), so that a short first run (a blank, a failed injection)
/// does not leave every run to adapt its own. `None` when no seed has the anchors.
fn adapting_run<'s>(
    cfg: &Config,
    mh_heads: usize,
    seeds: impl IntoIterator<Item = &'s str>,
) -> Result<Option<usize>> {
    for (i, seed) in seeds.into_iter().enumerate() {
        if mh_heads == 0 || rt_im_train::plan_anchors(seed, &cfg.rt_im_train)?.sufficient {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// Convert one run's mzML (or vendor file) into `<out>/spectra`.
fn convert_run(
    cfg: &Config,
    mzml: &str,
    out: &str,
    top_peaks_ms2: usize,
    max_spectra: usize,
    // A library-input experiment searches its library as it is, so the configured
    // precursor m/z range is not checked against the run's windows.
    library_input: bool,
    // How many conversions share the caller's rayon pool simultaneously (`ZTS-22`).
    convert_par: usize,
) -> Result<convert::ConvertOutputs> {
    let d = |name: &str| format!("{out}/{name}");
    std::fs::create_dir_all(out).ok();
    let convert_hash =
        convert::provenance_hash(&cfg.canonical_json(), max_spectra, top_peaks_ms2, 0);
    let co = convert::run_with_concurrency(
        convert::ConvertParams {
            mzml,
            out_dir: &d("spectra"),
            max_spectra,
            top_peaks_ms2,
            top_peaks_ms1: 0,
            config_hash: &convert_hash,
            tdf: convert::TdfParams::from_config(&cfg.convert),
            isolation_half_width: cfg.convert.isolation_half_width,
        },
        convert_par,
    )?;
    crate::raw::discard_converted(mzml);
    if !library_input {
        crate::stages::peptidoforms::warn_if_windows_outside_range(
            &cfg.peptidoforms,
            &co.isolation_windows,
        );
    }
    Ok(co)
}

/// Seed one ungrouped run against the base library (the seed is iRT-independent) into
/// `<out>/seed_psms.parquet`, with the experiment's shared seed library when one is lent.
/// Returns the seed path.
fn seed_run(
    cfg: &Config,
    lib_p_base: &str,
    lib_f: &str,
    co: &convert::ConvertOutputs,
    out: &str,
    library: Option<&search_seed::SeedLibrary>,
) -> Result<String> {
    let seed = format!("{out}/seed_psms.parquet");
    search_seed::run_hashed(search_seed::SearchSeedParams {
        observed_im_q: cfg.rt_im_train.seed_observed_im_q(),
        anchor_ladder: cfg.rt_im_train.seed_anchor_ladder(),
        precursor_span: None,
        fragment_offset: None,
        // One reader at a time, as in the ungrouped `run`.
        ms2_scans: None,
        emit_calibrants: false,
        library,
        ms2: &co.ms2,
        library_precursors: lib_p_base,
        library_fragments: lib_f,
        out: &seed,
        cfg: &cfg.search_seed,
        bucket_size: cfg.extract.bucket_size,
    })?;
    Ok(seed)
}

/// [`seed_run`], handing back the flat [`crate::spectra::Ms2Run`] the seed decoded when
/// [`chain::should_lend_ms2`] allows lending it to extract.
fn seed_run_lending(
    cfg: &Config,
    lib_p_base: &str,
    lib_f: &str,
    co: &convert::ConvertOutputs,
    out: &str,
    library: Option<&search_seed::SeedLibrary>,
) -> Result<(String, Option<crate::spectra::Ms2Run>)> {
    let seed = format!("{out}/seed_psms.parquet");
    let params = search_seed::SearchSeedParams {
        observed_im_q: cfg.rt_im_train.seed_observed_im_q(),
        anchor_ladder: cfg.rt_im_train.seed_anchor_ladder(),
        precursor_span: None,
        fragment_offset: None,
        // One reader at a time, as in the ungrouped `run`.
        ms2_scans: None,
        emit_calibrants: false,
        library,
        ms2: &co.ms2,
        library_precursors: lib_p_base,
        library_fragments: lib_f,
        out: &seed,
        cfg: &cfg.search_seed,
        bucket_size: cfg.extract.bucket_size,
    };
    let ms2_run = if chain::should_lend_ms2(cfg, &co.ms2, false) {
        search_seed::run_returning_run(params)?.1
    } else {
        search_seed::run_hashed(params)?;
        None
    };
    Ok((seed, ms2_run))
}

/// Sets a cancellation flag when dropped during a panic, and only then.
struct CancelOnUnwind<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for CancelOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// Whether a multi-head calibration wrote a library for any of the ungrouped runs in
/// `run_dirs`: the library itself, or the `<library>.summary.json` the worker leaves beside
/// every library it writes, which outlives the library under `output.retain` (that removes
/// the library once the chains are done).
fn multihead_library_written<'a>(run_dirs: impl IntoIterator<Item = &'a str>) -> bool {
    run_dirs.into_iter().any(|dir| {
        let lib = format!("{dir}/{}", rt_bootstrap::MULTIHEAD_LIBRARY);
        std::path::Path::new(&lib).exists()
            || std::path::Path::new(&format!("{lib}.summary.json")).exists()
    })
}

/// Everything of an ungrouped run's chain after its seed: the optional RT-library
/// adaptation, rt-im-train, extract, features and compete. Returns
/// `(competed, chromatograms, adapted_library_if_produced)`.
#[allow(clippy::too_many_arguments)]
fn chain_after_seed(
    cfg: &Config,
    ch: &str,
    lib_p_base: &str,
    lib_f: &str,
    // `RtImTrainConfig::multihead_heads`, resolved once by the caller.
    mh_heads: usize,
    co: &convert::ConvertOutputs,
    out: &str,
    seed: &str,
    shared_rt_lib: Option<&str>,
    irt_placeholder: bool,
    base_irt: Option<&chain::BaseIrt>,
    library: Option<&extract::SharedLibrary>,
) -> Result<RunChainOut> {
    let adapted = chain::adapt_rt_library(chain::AdaptParams {
        cfg,
        config_hash: ch,
        lib_p_base,
        lib_f,
        converted: co,
        seed,
        out_dir: out,
        mh_heads,
        shared_rt_lib,
        irt_placeholder,
        threads: rayon::current_num_threads(),
        base_irt,
    })?;
    let (competed, chrom) = finish_run(
        cfg,
        ch,
        &adapted.lib,
        lib_f,
        co,
        seed,
        out,
        true,
        Default::default(),
        None,
        library,
    )?;
    Ok(RunChainOut {
        competed: vec![competed],
        competed_drops: vec![Vec::new()],
        chroms: vec![ChromTable::whole(&chrom)],
        groups_dir: adapted.produced,
    })
}

/// Retention-time windows, extract, the optional retrace, features and compete of one
/// ungrouped run on `lib_p`. `retrace` says whether this pass may retrace
/// (`chain::ChainParams::retrace`): off for the RT bootstrap pass only. Returns
/// `(competed, chromatograms)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_run(
    cfg: &Config,
    ch: &str,
    lib_p: &str,
    lib_f: &str,
    co: &convert::ConvertOutputs,
    seed: &str,
    out: &str,
    retrace: bool,
    extras: crate::stages::chain::PassExtras,
    // The seed's flat MS2 run of this run, for extract to search instead of decoding again.
    lent_ms2: Option<crate::spectra::Ms2Run>,
    // The library, loaded once for the runs searched at once (`extract::SharedLibrary`).
    library: Option<&extract::SharedLibrary>,
) -> Result<(String, String)> {
    let o = crate::stages::chain::extract_to_compete(crate::stages::chain::ChainParams {
        cfg,
        config_hash: ch,
        lib_p,
        lib_f,
        converted: co,
        seed,
        out_dir: out,
        lent_ms2,
        library,
        manifest: None,
        retrace,
        extras,
    })?;
    Ok((o.competed, o.chromatograms))
}

/// Split an experiment-wide scored table into per-run tables by the `source`
/// column (0..n-1), preserving the schema and the rows exactly. Quant then runs per run
/// with `q_filter = psm_q`, keeping each run's own confident PSMs. Returns each run's table
/// with its content hash, computed while it was written.
///
/// The rows of one run are contiguous: rescore appends each competed table's rows in input
/// order and stamps `source` with the input's index, the top-K collapse keeps that order,
/// and MBR's round trip preserves it. So every row group except at most `n_runs - 1`
/// boundary groups holds one source, and its statistics say so (`min == max`). Those
/// groups are spliced into their run's table as bytes (`SpliceWriter`), and only the
/// boundary groups are decoded, filtered and re-encoded. Decoding and re-encoding all of
/// it, which this did before, is one thread's work over every row of every column: an
/// estimated 3.5-7 min on the 258.75M-row immunopeptidomics pool, against a copy at disk
/// speed.
///
/// The per-run tables hold the same rows, in the same order, with the same values either
/// way, so quant and the report read the same data. Their bytes differ from a re-encoded
/// split: a spliced group keeps the scored table's own layout (1,048,576-row groups), so
/// the content hashes the experiment manifest records for them change. The re-encoding
/// path remains for a table the splice cannot take: one whose `source` is nullable or has
/// no statistics (the MBR worker's pyarrow output), or whose re-encoded boundary rows the
/// splice refuses.
fn split_by_source(scored: &str, out_paths: &[String]) -> Result<Vec<Written>> {
    let t = mumdia_io::table::TableFile::open(scored)?;
    let src_idx = t
        .schema
        .index_of("source")
        .map_err(|_| anyhow::anyhow!("scored table has no `source` column for split"))?;
    if t.schema.field(src_idx).data_type() != &arrow::datatypes::DataType::UInt32 {
        anyhow::bail!("`source` column is not u32");
    }
    let spliced = if t.schema.field(src_idx).is_nullable() {
        None
    } else {
        match split_spliced(&t, scored, out_paths) {
            Ok(done) => done,
            Err(e) => {
                warn!(
                    error = %format!("{e:#}"),
                    "run-experiment: splicing the scored table by source failed; re-encoding \
                     every row instead"
                );
                None
            }
        }
    };
    let (written_tables, written, _peak_open) = match spliced {
        Some(done) => done,
        None => split_rewritten(&t, src_idx, out_paths)?,
    };
    // The split is a partition, so it must account for every input row. Nothing
    // enforced that: a `source` value outside `0..out_paths.len()` -- which a
    // hand-assembled or externally rescored table can carry, and which the MBR
    // worker could reintroduce -- dropped those PSMs into no output at all. Every
    // downstream number is then computed from a silently smaller population, with
    // no error and no warning. A count is the whole check.
    let total: usize = t.nrows;
    if written != total {
        anyhow::bail!(
            "splitting {scored} by `source` placed {written} of {total} rows into \
             {} per-run tables; the rest carry a source index outside 0..{}, so they \
             would be dropped from every per-run quantity",
            out_paths.len(),
            out_paths.len()
        );
    }
    Ok(written_tables)
}

/// Rows per row group of a re-encoded per-run table, and of the re-encoded boundary rows
/// the splice takes. The scored table is 22 columns wide (two more after MBR), about 170
/// bytes a row decoded, so a group is about 22 MB.
const SPLIT_ROW_GROUP_ROWS: usize = 1 << 17;

/// The splice form of [`split_by_source`]: `None` when the statistics cannot drive it.
/// Returns the tables, the rows placed and the most tables open at once.
fn split_spliced(
    t: &mumdia_io::table::TableFile,
    scored: &str,
    out_paths: &[String],
) -> Result<Option<(Vec<Written>, usize, usize)>> {
    use mumdia_io::table::SpliceWriter;
    let stats = t.row_group_stats("source")?;
    let spans = SpliceWriter::row_group_spans(scored)?;
    if stats.len() != spans.len() {
        return Ok(None);
    }
    let n = out_paths.len();
    // Per row group, the run whose rows it holds, when its statistics say it holds one
    // run's rows only. A group whose one source is outside 0..n is left to the boundary
    // rewrite, which places none of its rows, so the partition check reports them.
    let single: Vec<Option<usize>> = stats
        .iter()
        .map(|s| match (s.min, s.max) {
            (Some(lo), Some(hi)) if lo == hi && lo >= 0.0 && lo < n as f64 => Some(lo as usize),
            _ => None,
        })
        .collect();
    // A run's table is open from its first row group to its last, not for the whole split:
    // the runs' rows are contiguous, so a handful of tables are open at once where there
    // were `n` (a file descriptor each, past the usual limit of 1024 on a large plate).
    // `last[r]` is the last group that may hold rows of run `r`, from the statistics.
    let mut last: Vec<Option<usize>> = vec![None; n];
    for (g, s) in stats.iter().enumerate() {
        let (lo, hi) = match (s.min, s.max) {
            (Some(lo), Some(hi)) if lo <= hi => (lo.max(0.0) as usize, hi.max(0.0) as usize),
            // No statistics: any run may have rows here.
            _ => (0, n),
        };
        for slot in last.iter_mut().take(hi.saturating_add(1)).skip(lo) {
            *slot = Some(g);
        }
    }
    let mut open = OpenTables::new(n, |i| SpliceWriter::create_hashed(&out_paths[i], scored));
    let mut closing: Vec<Vec<usize>> = vec![Vec::new(); spans.len()];
    for (r, l) in last.iter().enumerate() {
        match l {
            Some(g) => closing[*g].push(r),
            // A run with no rows: an empty table.
            None => open.close(r, SpliceWriter::close_hashed)?,
        }
    }
    let mut written = 0usize;
    let mut g = 0usize;
    while g < spans.len() {
        let start = g;
        match single[g] {
            Some(run) => {
                // Consecutive groups of this one source, spliced in one call.
                while g < spans.len() && single[g] == Some(run) {
                    g += 1;
                }
                let end = g;
                written += open
                    .get(run)?
                    .append_row_groups(scored, |k| k >= start && k < end)?
                    as usize;
            }
            None => {
                written += rewrite_boundary_group(t, spans[g], out_paths, &mut open)?;
                g += 1;
            }
        }
        for done in &closing[start..g] {
            for &r in done {
                open.close(r, SpliceWriter::close_hashed)?;
            }
        }
    }
    let peak_open = open.peak;
    Ok(Some((open.finish()?, written, peak_open)))
}

/// The per-run output tables of a split, each opened at its first use and closed as soon as
/// the caller knows it is complete, so the tables open at once are the runs in progress.
struct OpenTables<W, F> {
    create: F,
    writers: Vec<Option<W>>,
    done: Vec<Option<Written>>,
    n_open: usize,
    /// The most tables open at once.
    peak: usize,
}

impl<W, F: FnMut(usize) -> Result<W>> OpenTables<W, F> {
    fn new(n: usize, create: F) -> Self {
        Self {
            create,
            writers: (0..n).map(|_| None).collect(),
            done: (0..n).map(|_| None).collect(),
            n_open: 0,
            peak: 0,
        }
    }

    /// Run `i`'s table, created now if this is its first use.
    fn get(&mut self, i: usize) -> Result<&mut W> {
        if self.writers[i].is_none() {
            anyhow::ensure!(
                self.done[i].is_none(),
                "internal: split table {i} was closed before its last row"
            );
            self.writers[i] = Some((self.create)(i)?);
            self.n_open += 1;
            self.peak = self.peak.max(self.n_open);
        }
        Ok(self.writers[i].as_mut().expect("created above"))
    }

    /// Finish run `i`'s table; one that was never used is written empty.
    fn close(&mut self, i: usize, close: impl FnOnce(W) -> Result<Written>) -> Result<()> {
        self.get(i)?;
        let w = self.writers[i].take().expect("opened above");
        self.n_open -= 1;
        self.done[i] = Some(close(w)?);
        Ok(())
    }

    /// Every table's record, in run order, once all are closed.
    fn finish(self) -> Result<Vec<Written>> {
        self.done
            .into_iter()
            .enumerate()
            .map(|(i, w)| w.ok_or_else(|| anyhow::anyhow!("internal: split table {i} left open")))
            .collect()
    }
}

/// The distinct `source` values below `n` in a batch, ascending: the runs to filter it for.
fn sources_present(src: &UInt32Array, n: usize) -> Vec<usize> {
    let mut seen: Vec<usize> = Vec::new();
    let mut prev = None;
    for k in 0..src.len() {
        let v = src.value(k);
        if prev != Some(v) {
            prev = Some(v);
            if (v as usize) < n {
                seen.push(v as usize);
            }
        }
    }
    seen.sort_unstable();
    seen.dedup();
    seen
}

/// Decode one row group that holds more than one source, and splice each run's rows of it
/// into that run's table through a temporary file. Returns the rows placed.
fn rewrite_boundary_group(
    t: &mumdia_io::table::TableFile,
    span: (usize, usize),
    out_paths: &[String],
    writers: &mut OpenTables<
        mumdia_io::table::SpliceWriter,
        impl FnMut(usize) -> Result<mumdia_io::table::SpliceWriter>,
    >,
) -> Result<usize> {
    let (first_row, n_rows) = span;
    let part = t.span(first_row, n_rows)?;
    let src_idx = part
        .schema
        .index_of("source")
        .map_err(|_| anyhow::anyhow!("scored table has no `source` column for split"))?;
    // One temporary table per run with rows in this group, created with its first row.
    let mut temps: Vec<Option<(String, mumdia_io::table::BatchWriter)>> =
        (0..out_paths.len()).map(|_| None).collect();
    let mut placed = 0usize;
    part.for_each_batch(None, 1 << 14, |b| {
        let src = b
            .column(src_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("`source` column is not u32"))?;
        for i in sources_present(src, out_paths.len()) {
            let slot = &mut temps[i];
            let mask: BooleanArray = (0..src.len()).map(|k| src.value(k) == i as u32).collect();
            let filtered = filter_record_batch(b, &mask)?;
            if slot.is_none() {
                let tmp = format!("{}.split-rg{first_row}.parquet", out_paths[i]);
                let w = mumdia_io::table::BatchWriter::with_row_group_rows(
                    &tmp,
                    part.schema.clone(),
                    SPLIT_ROW_GROUP_ROWS,
                )?;
                *slot = Some((tmp, w));
            }
            let (_, w) = slot.as_mut().expect("created above");
            w.write(&filtered)?;
            placed += filtered.num_rows();
        }
        Ok(())
    })?;
    let mut spliced = 0usize;
    for (i, slot) in temps.into_iter().enumerate() {
        let Some((tmp, w)) = slot else {
            continue;
        };
        w.close()?;
        let appended = writers
            .get(i)
            .and_then(|w| w.append_row_groups(&tmp, |_| true));
        std::fs::remove_file(&tmp).ok();
        spliced += appended? as usize;
    }
    if spliced != placed {
        anyhow::bail!("split: re-encoded {placed} boundary rows but spliced {spliced}");
    }
    Ok(placed)
}

/// The re-encoding form of [`split_by_source`]: each input batch filtered for the runs it
/// holds and appended to their tables, so the resident set is one batch rather than the whole
/// experiment-wide scored table. A first pass over `source` alone finds each run's last row,
/// so a run's table is open from its first row to its last only (`OpenTables`). Returns the
/// tables, the rows placed and the most tables open at once.
fn split_rewritten(
    t: &mumdia_io::table::TableFile,
    src_idx: usize,
    out_paths: &[String],
) -> Result<(Vec<Written>, usize, usize)> {
    let n = out_paths.len();
    let source_of = |b: &arrow::record_batch::RecordBatch, col: usize| {
        b.column(col)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("`source` column is not u32"))
    };
    // One past the last row of each run; 0 for a run with no rows.
    let mut end_row = vec![0usize; n];
    let mut row = 0usize;
    t.for_each_batch(Some(&["source"]), 1 << 14, |b| {
        let src = source_of(b, 0)?;
        for k in 0..src.len() {
            if let Some(e) = end_row.get_mut(src.value(k) as usize) {
                *e = row + k + 1;
            }
        }
        row += src.len();
        Ok(())
    })?;
    // Row groups capped at 131,072 rows. Only the row-group boundaries change; the rows,
    // their order and their values do not.
    let mut open = OpenTables::new(n, |i| {
        mumdia_io::table::BatchWriter::with_options(
            &out_paths[i],
            t.schema.clone(),
            mumdia_io::table::WriteOptions::new()
                .row_group_rows(SPLIT_ROW_GROUP_ROWS)
                .content_hash(),
        )
    });
    let close = mumdia_io::table::BatchWriter::close_hashed;
    for (i, &e) in end_row.iter().enumerate() {
        if e == 0 {
            open.close(i, close)?;
        }
    }
    let mut written = 0usize;
    let mut row = 0usize;
    t.for_each_batch(None, 1 << 14, |b| {
        let src = source_of(b, src_idx)?;
        row += src.len();
        for i in sources_present(&src, n) {
            let mask: BooleanArray = (0..src.len()).map(|k| src.value(k) == i as u32).collect();
            let filtered = filter_record_batch(b, &mask)?;
            written += filtered.num_rows();
            open.get(i)?.write(&filtered)?;
            if end_row[i] <= row {
                open.close(i, close)?;
            }
        }
        Ok(())
    })?;
    let peak_open = open.peak;
    Ok((open.finish()?, written, peak_open))
}

/// Reject run names that would share a per-run output directory.
///
/// Compared without regard to case on every platform, not only where the filesystem
/// is known to fold case: `RunA` and `runa` are two directories on ext4 and one
/// directory on NTFS, APFS and most network shares, and an experiment's output may be
/// written to any of them. Sequential runs overwrite each other's artifacts there and
/// parallel ones interleave, with no error from either (docs/29 #5). Refusing the pair
/// everywhere costs nothing anyone would want.
fn check_run_names_distinct(ns: &[String]) -> Result<()> {
    let mut seen: std::collections::BTreeMap<String, &str> = std::collections::BTreeMap::new();
    for n in ns {
        if let Some(prev) = seen.insert(n.to_lowercase(), n.as_str()) {
            if prev == n {
                anyhow::bail!(
                    "--run-names must be unique: {n:?} is given twice; each name is a per-run \
                     output subdirectory, so a repeat makes two runs write the same artifacts \
                     into one directory and interleave their results with no error"
                );
            }
            anyhow::bail!(
                "--run-names {prev:?} and {n:?} differ only in case; on a case-insensitive \
                 filesystem (Windows, macOS, most network shares) they are one per-run output \
                 directory, so the names must be distinct without regard to case"
            );
        }
    }
    Ok(())
}

/// Names the experiment root uses itself, compared without regard to case. A run of
/// that name would share its directory with the passes, the sidecar work or the library
/// copies; `g<N>` is what a reader of the output takes for a window band.
const RESERVED_RUN_NAMES: [&str; 5] = [
    "first_pass",
    "second_pass",
    "sidecar_work",
    "library",
    "rt_bootstrap",
];

/// Whether `name` is one the experiment root reserves ([`RESERVED_RUN_NAMES`], `g<N>`).
fn is_reserved_run_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    if RESERVED_RUN_NAMES.contains(&l.as_str()) {
        return true;
    }
    l.strip_prefix('g')
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Why an explicit `--run-names` entry is refused, beyond a portable directory name.
fn run_name_problem(name: &str) -> Option<&'static str> {
    if let Some(why) = portable_dir_name_problem(name) {
        return Some(why);
    }
    if !name.is_ascii() {
        return Some("it contains a character outside ASCII; a run name is also a column name of the TSV reports, which spreadsheets and scripts decode differently, and a derived name never has one (use letters, digits, `-`, `_` and `.`)");
    }
    if name.contains('[') || name.contains(']') {
        return Some("it contains `[` or `]`, which delimit the run in the manifest's artifact keys (`scored[<name>]`)");
    }
    if is_reserved_run_name(name) {
        return Some("the experiment root uses that name itself (first_pass, second_pass, sidecar_work, library, rt_bootstrap, or g<N> for a window band)");
    }
    None
}

/// The longest derived run name, in characters.
const RUN_NAME_MAX_CHARS: usize = 64;

/// Extensions stripped from an input's file name, up to three of them, without regard to
/// case: `x.mzML.gz` is `x`, `run.d` is `run`.
const INPUT_EXTENSIONS: [&str; 8] = ["gz", "mzml", "mzxml", "raw", "d", "wiff", "wiff2", "mgf"];

/// The file name of `input` without up to three known extensions.
fn input_stem(input: &str) -> String {
    let trimmed = input.trim_end_matches(['/', '\\']);
    let mut stem = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_string();
    for _ in 0..3 {
        match stem.rsplit_once('.') {
            Some((head, ext))
                if !head.is_empty()
                    && INPUT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) =>
            {
                stem = head.to_string();
            }
            _ => break,
        }
    }
    stem
}

/// `stem` as a portable directory name: ASCII letters and digits, `-`, `_` and `.` are kept,
/// every run of any other character (a non-ASCII letter such as `é` or `µ` included) becomes
/// one `_`, leading and trailing `.` and `_` go, a
/// Windows device name gets a `_` after its first segment, and a name over
/// [`RUN_NAME_MAX_CHARS`] is cut and given the 32-bit FNV-1a hash of the whole sanitised
/// name in 8 hex characters (a hash simple enough for the desktop to mirror). Empty when
/// nothing is left.
fn sanitise_run_name(stem: &str) -> String {
    let mut out = String::with_capacity(stem.len());
    let mut replaced = false;
    for c in stem.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
            out.push(c);
            replaced = false;
        } else if !replaced {
            out.push('_');
            replaced = true;
        }
    }
    let mut out = out.trim_matches(['.', '_']).to_string();
    if out.is_empty() {
        return out;
    }
    if portable_dir_name_problem(&out).is_some() {
        // What is left after the filter above is a device name, with or without an
        // extension (`CON`, `aux.1`): break its first segment.
        let at = out.find('.').unwrap_or(out.len());
        out.insert(at, '_');
    }
    if out.chars().count() > RUN_NAME_MAX_CHARS {
        let hash = out.bytes().fold(0x811c_9dc5_u32, |h, b| {
            (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
        });
        let keep: String = out.chars().take(RUN_NAME_MAX_CHARS - 9).collect();
        out = format!("{}_{hash:08x}", keep.trim_end_matches(['.', '_']));
    }
    out
}

/// The run names `run-experiment` uses when `--run-names` is absent, one per input in
/// input order; deterministic in the input paths and their order.
///
/// `Index` gives `r0`, `r1`, .... `Input` names each run after its input file
/// ([`input_stem`], [`sanitise_run_name`]); an input with nothing usable left is `r<i>`,
/// a name the experiment root reserves gets `_run`, and a name an earlier input already
/// has (without regard to case) gets the first free `_2`, `_3`, ..., free against every
/// name of the experiment, so the result always passes [`check_run_names_distinct`] and
/// [`run_name_problem`].
fn default_run_names(inputs: &[String], naming: RunNaming) -> Vec<String> {
    if naming == RunNaming::Index {
        return (0..inputs.len()).map(|i| format!("r{i}")).collect();
    }
    let bases: Vec<String> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let mut n = sanitise_run_name(&input_stem(input));
            if n.is_empty() {
                n = format!("r{i}");
            }
            if is_reserved_run_name(&n) {
                n.push_str("_run");
            }
            n
        })
        .collect();
    let mut taken: std::collections::BTreeSet<String> =
        bases.iter().map(|n| n.to_lowercase()).collect();
    let mut used: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut names = Vec::with_capacity(bases.len());
    for base in bases {
        let name = if used.insert(base.to_lowercase()) {
            base
        } else {
            let mut k = 2usize;
            loop {
                let suffix = format!("_{k}");
                let room = RUN_NAME_MAX_CHARS.saturating_sub(suffix.len());
                let head: String = base.chars().take(room).collect();
                let cand = format!("{head}{suffix}");
                let key = cand.to_lowercase();
                if !taken.contains(&key) {
                    taken.insert(key.clone());
                    used.insert(key);
                    break cand;
                }
                k += 1;
            }
        };
        names.push(name);
    }
    names
}

/// Why `name` cannot be a per-run directory name on every platform, or `None`.
///
/// Syntactic, not probed: Windows's rules are applied everywhere, because an experiment's
/// output may be written to any filesystem and a name that is one directory on NTFS must
/// not be two on ext4. `a` and `a.` passed the old check (empty, separators, `.`, `..`) and
/// were one directory on Windows: the second run overwrote the first and the experiment
/// exited 0 with both split tables holding `source = 1` (docs/30 R2).
fn portable_dir_name_problem(name: &str) -> Option<&'static str> {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if name.is_empty() {
        return Some("it is empty");
    }
    if name == "." || name == ".." {
        return Some("`.` and `..` are not names");
    }
    if name.contains('/') || name.contains('\\') {
        return Some("it contains a path separator");
    }
    if name
        .chars()
        .any(|c| matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') || (c as u32) < 0x20)
    {
        return Some("it contains a character Windows forbids in a file name (<>:\"|?* or a control character)");
    }
    if name.ends_with('.') || name.ends_with(' ') {
        return Some("it ends with a dot or a space, which Windows strips, so it names the same directory as the trimmed form");
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    if RESERVED.contains(&stem.as_str()) {
        return Some("it is a Windows reserved device name (CON, PRN, AUX, NUL, COM1-9, LPT1-9), with or without an extension");
    }
    None
}

/// The condition of every run, in run order: the run's entry of `given` (`--condition` or
/// the sample sheet) when it is not empty, else its entry of `experiment.conditions`, else
/// none. Every label must be usable ([`mumdia_core::config::condition_label_problem`]).
/// Under `quant.normalisation_scope = condition` every run must have one; a condition with a
/// single run is warned about, because it has nothing to be normalised against.
fn resolve_conditions(
    names: &[String],
    given: Option<&[String]>,
    cfg: &Config,
) -> Result<Vec<Option<String>>> {
    use mumdia_core::config::condition_label_problem;
    if let Some(g) = given {
        if g.len() != names.len() {
            anyhow::bail!(
                "--condition has {} entries but there are {} runs; pass one condition per \
                 --mzml, in the same order",
                g.len(),
                names.len()
            );
        }
    }
    let map = &cfg.experiment.conditions;
    let mut out = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let from_input = given
            .and_then(|g| g.get(i))
            .map(|c| c.trim())
            .filter(|c| !c.is_empty());
        let label = from_input.or_else(|| map.get(name).map(|c| c.trim()));
        if let Some(l) = label {
            if let Some(why) = condition_label_problem(l) {
                anyhow::bail!("the condition {l:?} of run {name:?} is not usable: {why}");
            }
        }
        out.push(label.map(str::to_string));
    }
    let unknown: Vec<&String> = map.keys().filter(|k| !names.contains(k)).collect();
    if !unknown.is_empty() {
        warn!(
            runs = ?unknown,
            "run-experiment: experiment.conditions names runs this experiment does not have; \
             they are ignored (the runs are {names:?})"
        );
    }
    if cfg.quant.normalisation_scope == NormalisationScope::Condition {
        let missing: Vec<&String> = names
            .iter()
            .zip(&out)
            .filter(|(_, c)| c.is_none())
            .map(|(n, _)| n)
            .collect();
        if !missing.is_empty() {
            anyhow::bail!(
                "quant.normalisation_scope = condition needs the condition of every run; \
                 these runs have none: {missing:?}. Give one --condition per --mzml, a \
                 condition column in --sample-sheet, or experiment.conditions in the \
                 configuration (run name -> condition)"
            );
        }
        let mut sizes: std::collections::BTreeMap<&str, usize> = Default::default();
        for c in out.iter().flatten() {
            *sizes.entry(c.as_str()).or_default() += 1;
        }
        let lone: Vec<&str> = sizes
            .iter()
            .filter(|(_, &n)| n == 1)
            .map(|(c, _)| *c)
            .collect();
        if !lone.is_empty() {
            warn!(
                conditions = ?lone,
                "run-experiment: under normalisation_scope = condition a condition with one \
                 run has nothing to be normalised against, so its size factor is 1"
            );
        }
    }
    Ok(out)
}

/// Each run's condition as an index, in order of first appearance, for the grouped size
/// factors of `quant.normalisation_scope = condition`.
pub fn condition_groups(conditions: &[Option<String>]) -> Vec<usize> {
    let mut seen: Vec<&str> = Vec::new();
    conditions
        .iter()
        .map(|c| {
            let c = c.as_deref().unwrap_or("");
            match seen.iter().position(|s| *s == c) {
                Some(i) => i,
                None => {
                    seen.push(c);
                    seen.len() - 1
                }
            }
        })
        .collect()
}

/// Estimated RSS footprint of overlapping run 1's DeepLC RT adaptation beside the fronts of
/// runs 2..N (`experiment.overlap_front_threads = "auto"`).
fn estimate_overlap_bytes_for(
    n_prec: u64,
    n_frag: u64,
    fragindex: bool,
    count_once: bool,
    deeplc_shards: usize,
    threads_budget: usize,
) -> u64 {
    let lib_bytes = if fragindex {
        let frag_per = 12u64.saturating_add(if count_once { 2 } else { 0 });
        56u64
            .saturating_mul(n_prec)
            .saturating_add(frag_per.saturating_mul(n_frag))
    } else {
        56u64
            .saturating_mul(n_prec)
            .saturating_add(28u64.saturating_mul(n_frag))
    };
    let shards = if deeplc_shards > 0 {
        deeplc_shards as u64
    } else {
        (threads_budget / 8).max(1) as u64
    };
    let deeplc_est = shards.saturating_mul(2u64 << 30).saturating_add(1u64 << 30);
    lib_bytes.saturating_add(deeplc_est)
}

/// Footer-only wrapper around [`estimate_overlap_bytes_for`].
fn estimate_overlap_bytes(lib_p: &str, lib_f: &str, cfg: &Config, threads_budget: usize) -> u64 {
    let n_prec = mumdia_io::table::nrows(lib_p).unwrap_or(0);
    let n_frag = mumdia_io::table::nrows(lib_f).unwrap_or(0);
    let fragindex = matches!(
        cfg.search_seed.matcher,
        mumdia_core::config::MatcherKind::Fragindex
    );
    estimate_overlap_bytes_for(
        n_prec,
        n_frag,
        fragindex,
        cfg.search_seed.count_fragments_once,
        cfg.rt_im_train.deeplc_predict_shards,
        threads_budget,
    )
}

/// Conservative pinned-memory estimate for a shared library: the larger of its logical
/// resident payload bytes and the observed RSS delta across loading it.
fn measure_pinned_bytes(
    rss_before: Option<u64>,
    rss_after: Option<u64>,
    logical_bytes: u64,
) -> u64 {
    logical_bytes.max(
        rss_before
            .zip(rss_after)
            .map_or(0, |(b, a)| a.saturating_sub(b)),
    )
}

/// Effective per-run window-group parallelism (`1` when grouping is disabled).
fn effective_groups_par(cfg: &Config) -> usize {
    if cfg.groups.window_groups > 1 {
        cfg.groups.parallel.max(1)
    } else {
        1
    }
}

/// Whether the RT bootstrap search omitted work that a full run chain executes (retrace, or
/// Q1 calibration when neither Q1 extraction nor Q1 deconvolution is enabled).
fn incomplete_bootstrap_chain(cfg: &Config) -> bool {
    cfg.retrace.enabled
        || (cfg.rt_im_train.q1_calibrate.on()
            && !cfg.extract.q1_fragments.on()
            && !cfg.features.q1_deconvolved.on())
}

/// Gate growing retrace reader budgets on retrace being enabled, multiple chains running,
/// and at least 1 GiB per chain of available host memory.
fn should_grow_retrace_readers(enabled: bool, chains: usize, avail_bytes: Option<u64>) -> bool {
    enabled
        && chains > 1
        && avail_bytes.is_some_and(|a| a >= (chains as u64).saturating_mul(1 << 30))
}

/// Conditionally grow the retrace reader pool for `chains` concurrent runs.
fn grow_retrace_readers(enabled: bool, chains: usize) -> Option<crate::sched::BudgetGrowth> {
    if !enabled || chains <= 1 {
        return None;
    }
    let avail = crate::sched::memory_reading().map(|m| m.available);
    should_grow_retrace_readers(enabled, chains, avail)
        .then(|| crate::stages::retrace::grow_readers_for_chains(chains))
        .flatten()
}

struct ChainIoGuards {
    _loaders: Option<crate::sched::BudgetGrowth>,
    _readers: Option<crate::sched::BudgetGrowth>,
}

fn acquire_chain_io_guards(cfg: &Config, par: usize) -> ChainIoGuards {
    let _loaders = (par > 1)
        .then(|| crate::stages::features::grow_loaders_for_chains(cfg.features.chrom_loaders, par))
        .flatten();
    let _readers = grow_retrace_readers(cfg.retrace.enabled, par);
    ChainIoGuards { _loaders, _readers }
}

/// Bound an explicit `parallel_runs` quant plan by a measured `(peak, resident, available)`
/// reading, falling back conservatively to serial when unreadable or `<= 1`.
fn explicit_quant_plan(
    explicit_par: usize,
    n_runs: usize,
    threads_budget: usize,
    peak_reading: Option<(u64, u64, u64)>,
) -> crate::sched::RunConcurrency {
    let cap = explicit_par.max(1).min(n_runs.max(1));
    if cap <= 1 {
        return crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        };
    }
    let Some((peak, resident, available)) = peak_reading else {
        return crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        };
    };
    let fit = crate::sched::chains_that_fit(peak, resident, available);
    let quant_par = cap.min(fit).max(1);
    crate::sched::RunConcurrency::explicit_pooled(quant_par, n_runs, threads_budget)
}

#[allow(clippy::too_many_arguments)]
fn run_quant_pass_measured<R, F>(
    pool_bank: &crate::sched::PoolBank,
    base_auto: bool,
    explicit_par: usize,
    threads_budget: usize,
    quant_plan: &mut crate::sched::RunConcurrency,
    measured: &mut bool,
    run_idx: &[usize],
    f: F,
) -> Result<Vec<R>>
where
    R: Send,
    F: Fn(&usize) -> Result<R> + Sync,
{
    if base_auto || explicit_par <= 1 || run_idx.len() <= 1 || *measured {
        return pool_bank.map_pooled(*quant_plan, run_idx, f);
    }
    *measured = true;
    if crate::sched::host_memory_reading().is_none() {
        info!(
            parallel_runs = explicit_par,
            runs = run_idx.len(),
            "run-experiment: quant has no host memory reading; running quant serially"
        );
        *quant_plan = crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        };
        return pool_bank.map_pooled(*quant_plan, run_idx, f);
    }
    let window = crate::sched::PeakWindow::open();
    let first_res = f(&run_idx[0])?;
    let m = crate::sched::host_memory_reading();
    let _ = window;
    *quant_plan = explicit_quant_plan(
        explicit_par,
        run_idx.len(),
        threads_budget,
        m.map(|r| (r.peak, r.resident, r.available)),
    );
    info!(
        parallel_runs = quant_plan.par,
        pool_threads = quant_plan.pool_threads.unwrap_or(0),
        requested = explicit_par,
        runs = run_idx.len(),
        "run-experiment: quant bounded by measured peak"
    );
    let mut out = Vec::with_capacity(run_idx.len());
    out.push(first_res);
    let rest = pool_bank.map_pooled(*quant_plan, &run_idx[1..], f)?;
    out.extend(rest);
    Ok(out)
}

pub fn run(p: RunExperimentParams) -> Result<()> {
    let t0 = Instant::now();
    // Early removals a failed run into this directory left recorded are not this run's.
    crate::retain::begin(std::path::Path::new(p.out_dir));
    crate::retain::warn_opt_in_outputs(p.config);
    // The time from here to the first stage, by step (`prestage::PreStageTimer`).
    let mut pre = crate::prestage::PreStageTimer::start("run-experiment");
    // Same contract as the single-run orchestrator, and it matters more here: an
    // 83-file batch must not fail on a missing interpreter after the first run has
    // already been searched.
    let mut resolved = p.config.clone();
    resolved.predict_frag.sidecar_script_dir =
        crate::python::resolve_script_dir(&resolved.predict_frag.sidecar_script_dir, p.config_path);
    crate::python::resolve(&mut resolved)?;
    // `features.im_features = auto` resolves once for the experiment, on whether any run's
    // spectra will carry 1/K0 (`instrument::input_has_im`, as the library build decides),
    // so every run is scored with one feature schema and the pooled rescore accepts them.
    let any_im = p.mzmls.iter().any(|m| crate::instrument::input_has_im(m));
    let all_im = p.mzmls.iter().all(|m| crate::instrument::input_has_im(m));
    resolved.resolve_im_features(any_im);
    // `extract.prec_tol_ppm` unset is 10 ppm when every run is a diaPASEF `.d`, recorded as
    // such; in an experiment that mixes the two, each run's extract resolves its own.
    resolved.resolve_prec_tol_ppm(all_im);
    // `convert.tdf_min_points = "auto"` resolves once for the experiment, on the median MS2
    // load of its diaPASEF runs, so every run is converted with one centroid floor.
    let tdf_min_points_auto = crate::stages::convert::resolve_tdf_min_points(
        &mut resolved,
        p.mzmls,
        p.lib_precursors,
        p.fasta,
        "run-experiment",
    )?;
    // The ZT Scan analysis resolves once for the experiment as well, so every run is scored
    // with one feature set: on when every run is a SCIEX ZT Scan DIA run, off otherwise, with a
    // warning when only some are (`ztscan`, docs/37_ztscan.md, "Automatic for ZT Scan files").
    crate::ztscan::resolve(
        &mut resolved,
        p.mzmls,
        p.lib_precursors.is_some(),
        "run-experiment",
    )?;
    // `groups.window_groups = "auto"` resolves before `resolve_seed_rt_prior` so an
    // automatically grouped experiment turns off the default seed RT prior cleanly.
    crate::groups::resolve_window_groups(
        &mut resolved,
        p.mzmls,
        p.lib_precursors,
        p.fasta,
        "run-experiment",
    )?;
    // `search_seed.rt_prior = auto` is `soft` when every run is a diaPASEF `.d` and not
    // grouped, `off` otherwise, including an experiment that mixes the two.
    resolved.resolve_seed_rt_prior(all_im);
    crate::stages::retrace::refuse_inputs_without_raw_events(&resolved, p.mzmls)?;
    // `quant.trace_tol_scale = "auto"` resolves after the scanning-quadrupole analysis and
    // before the refusals and the hash: 1.4 for a 3D experiment under the signal-to-noise
    // rule, 1 otherwise.
    resolved.resolve_trace_tol_scale(
        true,
        p.mzmls.iter().any(|m| crate::instrument::input_has_im(m)),
    );
    crate::stages::quant::trace_tol::refuse_inputs(&resolved, p.mzmls)?;
    pre.step("resolve_interpreters");
    // The run names and conditions are resolved before the configuration is hashed: under
    // `quant.normalisation_scope = condition` every run's condition is part of the hash.
    let n_runs = p.mzmls.len();
    // Reject a bad --run-names rather than silently substituting the derived names.
    //
    // The old `_ =>` arm swallowed any count mismatch with no warning, and accepted
    // duplicates outright. Duplicates are the dangerous half: two runs then share
    // `d(&names[i])`, so above one parallel run two run chains concurrently
    // write the same spectra_ms2 / seed_psms / psms_extracted / chromatograms into one
    // directory, and the split and quant paths collide too. The output is an interleaving
    // of two runs with no error anywhere. Reachable by naming runs after their basenames
    // when an experiment spans two directories holding same-named files.
    let names: Vec<String> = match p.run_names {
        Some(ns) => {
            if ns.len() != n_runs {
                anyhow::bail!(
                    "--run-names has {} entries but there are {n_runs} runs; pass one name \
                     per --mzml, in the same order, or omit it to name the runs after their \
                     input files",
                    ns.len(),
                );
            }
            check_run_names_distinct(ns)?;
            if let Some((bad, why)) = ns
                .iter()
                .find_map(|n| run_name_problem(n).map(|why| (n, why)))
            {
                anyhow::bail!(
                    "--run-names entry {bad:?} is not usable as a directory name: {why}; each \
                     name becomes a subdirectory of --out-dir"
                );
            }
            ns.to_vec()
        }
        None => {
            if p.inputs.len() != n_runs {
                anyhow::bail!(
                    "run-experiment: {} inputs for {n_runs} runs",
                    p.inputs.len()
                );
            }
            default_run_names(p.inputs, resolved.experiment.run_naming)
        }
    };
    let conditions = resolve_conditions(&names, p.conditions, &resolved)?;
    if resolved.quant.normalisation_scope == NormalisationScope::Condition {
        resolved.experiment.conditions = names
            .iter()
            .zip(&conditions)
            .filter_map(|(n, c)| c.as_ref().map(|c| (n.clone(), c.clone())))
            .collect();
    }
    let p = RunExperimentParams {
        config: &resolved,
        ..p
    };
    let cfg = p.config;
    if cfg.prescreen.tag_prefilter || cfg.prescreen.score_before_prediction {
        anyhow::bail!(
            "{}",
            concat!(
                "prescreen.tag_prefilter and score_before_prediction are supported by a single-file ",
                "`run` only: an experiment ",
                "shares one library across its runs, so the survivors of every run would have to ",
                "be united first. Search the files one per `run`."
            )
        );
    }
    preflight(&p)?;
    // A FASTA library on the native fallback models is refused before anything runs,
    // unless `predict_frag.allow_native_predictors` says otherwise (`rt_health`).
    crate::stages::rt_health::refuse_native_predictors(
        cfg,
        p.lib_precursors.is_none(),
        "run-experiment",
    )?;
    // What the library is predicted with, for the native-model warning now and the causes
    // the end summary names (`rt_health`).
    let native = crate::stages::rt_health::NativePredictions::of_config(
        cfg,
        p.lib_precursors.is_none(),
        p.mzmls.iter().any(|m| crate::instrument::input_has_im(m)),
    );
    if let Some(w) = crate::stages::rt_health::native_predictor_warning(&native) {
        warn!("{w}");
    }
    pre.step("preflight");
    let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
    // The output directory must take a write and a rename before any compute: the
    // previous `create_dir_all(..).ok()` discarded the error, and an unwritable folder
    // surfaced minutes later as a stage failure naming one artifact (`storage`).
    crate::storage::prepare_output(p.out_dir, cfg)?;
    let d = |name: &str| format!("{}/{}", p.out_dir, name);
    // The library's protein annotations, which only the report reads, as in `run`; a library
    // with none is warned about here and at the report.
    let lib_annotations =
        crate::protein_annotations::resolve_input(p.lib_annotations, p.lib_precursors)?;

    // Provenance: the identity of the code, of the configuration and of the INPUTS,
    // hashed from the start, before any stage reads them (docs/29 #15). Hashing at the
    // end recorded whatever bytes were on disk after a multi-hour experiment, which is
    // not necessarily what the search read.
    //
    // The hashes are taken on a background thread (`prestage::InputHashes`) and joined
    // when the manifest is written. Taken serially here they were the first, cold read of
    // every mzML and of the library, minutes of I/O with nothing else running on a large
    // experiment. The order is the order the chain reads the files: the first run's mzML,
    // then the library its seed loads, then the other runs. The manifest keys inputs by
    // role, so the order changes nothing in it.
    let mut prov = Manifest::new(cfg.canonical_json(), ch.clone());
    let mut hash_order: Vec<(String, String)> = Vec::with_capacity(n_runs + 3);
    hash_order.push(("mzml[0]".to_string(), p.mzmls[0].clone()));
    for (role, path) in [
        ("fasta", p.fasta),
        ("lib_precursors", p.lib_precursors),
        ("lib_fragments", p.lib_fragments),
        (
            "lib_annotations",
            lib_annotations.as_ref().and_then(|s| s.hashed_input()),
        ),
    ] {
        if let Some(path) = path {
            hash_order.push((role.to_string(), path.to_string()));
        }
    }
    for (i, m) in p.mzmls.iter().enumerate().skip(1) {
        hash_order.push((format!("mzml[{i}]"), m.clone()));
    }
    let input_hashes = crate::prestage::InputHashes::spawn("run-experiment", hash_order);
    if !cfg.convert.keep_converted_mzml {
        crate::raw::discard_after_convert(p.converted_mzml, input_hashes.progress());
    }
    pre.step("provenance");
    // Which input each derived name came from, recorded in the manifest when the names
    // were derived from the inputs. With `--run-names` or `run_naming = index` the
    // manifest keeps its previous bytes; `inputs["mzml[i]"]` still maps index to input.
    let run_inputs: Option<Vec<serde_json::Value>> =
        (p.run_names.is_none() && cfg.experiment.run_naming == RunNaming::Input).then(|| {
            names
                .iter()
                .enumerate()
                .map(|(i, nm)| {
                    let input = &p.inputs[i];
                    let converted = (input != &p.mzmls[i]).then(|| p.mzmls[i].clone());
                    json!({"name": nm, "source": i, "input": input, "converted": converted})
                })
                .collect()
        });

    // A FASTA build may leave DeepLC to the multi-head calibration of each run, which
    // re-predicts every row before anything reads the iRT
    // (`predict_frag.defer_deeplc_to_multihead`), unless the library cache holds the library
    // with its predictions (`library_build::defers_deeplc`).
    let run_has_im = p.mzmls.iter().any(|m| crate::instrument::input_has_im(m));
    let irt_placeholder = library_build::defers_deeplc(
        cfg,
        p.lib_precursors.is_some(),
        p.fasta,
        run_has_im,
        (&prov.mumdia_version, &prov.git_sha),
        true,
        "run-experiment",
    );

    // --- shared library (imported or digested once) ---
    let (lib_p_base, lib_f) = match (p.lib_precursors, p.lib_fragments) {
        (Some(lp), Some(lf)) => {
            info!(lib_precursors = lp, "run-experiment: library-input mode");
            (lp.to_string(), lf.to_string())
        }
        _ => {
            let fasta = p.fasta.expect("preflight guarantees --fasta in build mode");
            // Built, or restored from `predict_frag.library_cache`, exactly as in `run`
            // (`library_build`). One library serves every run: it carries 1/K0 when any
            // run's spectra will (`instrument::input_has_im`, decided before conversion as
            // in `run`).
            let lib = library_build::build(
                &library_build::BuildParams {
                    cfg,
                    config_hash: &ch,
                    fasta,
                    out_dir: p.out_dir,
                    rt_placeholder: irt_placeholder,
                    run_has_im,
                    engine: (&prov.mumdia_version, &prov.git_sha),
                    use_cache: true,
                    caller: "run-experiment",
                },
                None,
                &mut pre,
                None,
            )?;
            (lib.precursors, lib.fragments)
        }
    };

    // Library-input mode without a fine-tune: the DeepLC base-model re-prediction of the
    // imported iRT does not depend on any run, so it is computed once here and every
    // per-run chain fits its own RT calibration against the same table.
    let library_irt_repredicted = cfg.rt_im_train.repredicts_library_irt(
        p.lib_precursors.is_some(),
        cfg.predict_frag.deeplc_python.is_some(),
    );
    // Library-input mode: the next stage is the base-model re-prediction or the first
    // run's conversion. A FASTA build logged at its digest already, and this is a no-op.
    pre.first_stage(if library_irt_repredicted {
        "deeplc-repredict"
    } else {
        "convert"
    });
    // The one base-model re-prediction of an imported library: made here when `library_irt`
    // asks for it, else by the first run whose multi-head calibration is skipped for want of
    // anchors (`chain::adapt_rt_library`), and shared by every run after it.
    let base_irt = p
        .lib_precursors
        .is_some()
        .then(|| chain::BaseIrt::new(d("fragment_library_precursors_deeplc.parquet")));
    let lib_p_base = if library_irt_repredicted {
        info!(
            library = %lib_p_base,
            "run-experiment: re-predicting the library iRT once with the DeepLC base model"
        );
        base_irt
            .as_ref()
            .expect("repredicts_library_irt implies an imported library")
            .get(cfg, &lib_p_base, rayon::current_num_threads())?
            .to_string()
    } else {
        // Same two reasons as in `run`: no interpreter (warn) or the multi-head calibration
        // taking over the re-prediction on the first run (a plan, logged as such).
        if p.lib_precursors.is_some()
            && !cfg.rt_im_train.finetune_deeplc
            && matches!(
                cfg.rt_im_train.library_irt,
                mumdia_core::config::LibraryIrt::Auto
            )
        {
            if cfg.predict_frag.deeplc_python.is_none() {
                warn!(
                    "run-experiment: keeping the imported library iRT because no \
                     predict_frag.deeplc_python is configured; configure one to re-predict with \
                     DeepLC, or set rt_im_train.library_irt = library to silence this"
                );
            } else {
                info!(
                    "run-experiment: the multi-head calibration re-predicts the library iRT on \
                     the first run; skipping the base-model re-prediction it would overwrite"
                );
            }
        }
        lib_p_base
    };

    // --- per-run search chains ---
    // Runs are independent: a run's chain derives every path from its own per-run output
    // directory, so nothing is shared between them. Concurrency is OPT-IN and bounded
    // because each run's extract can hold tens of GB -- running all 83 files of an
    // experiment at once would exhaust memory long before it saturated the CPU.
    // `parallel_runs = 1` (the default) is the previous sequential behaviour exactly.
    //
    // Ordering: `competed`/`chroms` must stay in run index order, since the downstream
    // combined rescore keys rows by `source` index. Chunks are processed in order and
    // rayon's indexed `collect` preserves within-chunk order, so the result is identical
    // to the sequential build regardless of completion order.
    //
    // `parallel_runs = "auto"` (stored as 0) is the other scheduler (`sched::RunConcurrency`):
    // the count comes from the thread budget, each chain runs in a rayon pool of its own
    // share, and a chain starts when a slot frees rather than at a chunk boundary. The
    // explicit count keeps the chunk loops below exactly as they were.
    let threads_budget = rayon::current_num_threads();
    // `resolve_for_host`: an automatic plan with no memory reading to bound it (any
    // platform but Linux) runs one chain at a time.
    let mut plan =
        crate::sched::resolve_for_host(cfg.experiment.parallel_runs, n_runs, threads_budget);
    let par = plan.par;
    let pool_bank = crate::sched::PoolBank::new();
    if plan.is_auto() {
        info!(
            parallel_runs = plan.par,
            pool_threads = plan.pool_threads.unwrap_or(0),
            threads = threads_budget,
            n = n_runs,
            "run-experiment: parallel_runs = auto, sized from the thread budget (one run per \
             16 threads at most, each in a pool of its own)"
        );
    }
    // Each run's competed tables and matching overlap-loser drop lists, in row order.
    let mut competed: Vec<Vec<String>> = Vec::with_capacity(n_runs);
    let mut competed_drops: Vec<Vec<Vec<u32>>> = Vec::with_capacity(n_runs);
    // Each run's chromatogram tables, in row order: one, or a grouped run's band tables
    // (`groups.pool_chromatograms = false`).
    let mut chroms: Vec<Vec<ChromTable>> = Vec::with_capacity(n_runs);

    // Under `RtLibraryScope::FirstRunOnly` (the default) the first run is processed alone
    // so the library it adapted can be handed to all the others. That adaptation -- the
    // DeepLC fine-tune, or multi-head calibration -- is the most expensive step in a large
    // experiment: one full re-prediction of the library per run, tens of minutes on a
    // 9.4M-row library, so paying it N times instead of once is the difference between
    // hours and days on a large batch. Every run still fits its OWN retention-time
    // calibration (LOESS by default) against that shared library, and that per-run fit is
    // what absorbs chromatographic drift.
    //
    // Multi-head was per-run unconditionally until 2026-09-14, on the reasoning that it is
    // fitted against THIS run's chromatography. That is true, and it is also true of the
    // fine-tune, which has been shareable all along: what a shared library fixes is elution
    // ORDER, which replicate injections on one method share. A batch that genuinely
    // reorders wants `per_run`.
    // Resolved once and handed to every run's chain, so the decision to process the first
    // run alone matches what that run will actually do.
    let library_input = p.lib_precursors.is_some();
    let has_deeplc = cfg.predict_frag.deeplc_python.is_some();
    let mh_heads = cfg
        .rt_im_train
        .multihead_heads(has_deeplc, cfg.deeplc_rt_source(library_input, has_deeplc));
    let adapts_rt_library = cfg.rt_im_train.finetune_deeplc || mh_heads > 0;
    if library_input && !library_irt_repredicted && !adapts_rt_library {
        crate::stages::rt_health::warn_collapsed_modform_irt(&lib_p_base);
    }
    // A grouped run adapts its bands rather than one library table, and shares them the
    // same way: the first run's `groups/` directory is what the rest reuse.
    let share_ft = adapts_rt_library
        && matches!(
            cfg.experiment.rt_library_scope,
            RtLibraryScope::FirstRunOnly
        )
        && n_runs > 1;
    // `experiment.overlap_front_threads`: under first_run_only, the converts and seeds of
    // runs 2..N run beside run 1's RT adaptation instead of before it (the branch below).
    let grouped_runs = cfg.groups.window_groups > 1;
    // `rt_im_train.multihead_anchors = search`, or `auto` on 1/K0 spectra (diaPASEF, where
    // `auto` always runs the bootstrap pass regardless of anchor count), makes run 1's
    // adaptation a whole search (extract to rescore) rather than one DeepLC worker, which
    // would compete with the fronts for the same threads and memory. The first run then
    // adapts alone, as without the overlap. On 3D spectra `auto` decides only after run 1's
    // seed and keeps the overlap check (only small runs short of seed anchors take the
    // bootstrap, handled after run 1's seed below).
    let search_anchors = rt_bootstrap::always_for(cfg, mh_heads, run_has_im);
    rt_bootstrap::warn_if_inert(cfg, mh_heads, "run-experiment");
    if n_runs > 1
        && matches!(cfg.experiment.rt_library_scope, RtLibraryScope::PerRun)
        && search_anchors
    {
        warn!(
            runs = n_runs,
            "run-experiment: experiment.rt_library_scope = per_run with bootstrap search anchors \
             runs a full bootstrap search on every run; consider \
             experiment.rt_library_scope = first_run_only or rt_im_train.multihead_anchors = seed \
             to reduce runtime"
        );
    }
    // `"auto"` (the default): the threads the DeepLC thread cap leaves idle, gated on free
    // memory headroom >= 2x the estimated overlap footprint so run 1's adaptation keeps its
    // thread count and does not OOM beside the fronts.
    let overlap = match cfg.experiment.overlap_front_threads {
        Some(n) => n,
        None if share_ft && !grouped_runs && !search_anchors => {
            let est_overlap = estimate_overlap_bytes(&lib_p_base, &lib_f, cfg, threads_budget);
            crate::sched::auto_overlap_threads_for(threads_budget, est_overlap)
        }
        None => 0,
    };
    if overlap > 0 && (grouped_runs || !share_ft) && cfg.experiment.overlap_front_threads.is_some()
    {
        info!(
            overlap_front_threads = overlap,
            "run-experiment: experiment.overlap_front_threads applies to ungrouped runs whose \
             first run adapts the library for the rest (rt_library_scope = first_run_only); \
             running the runs one after the other"
        );
    }
    if cfg.extract.emit_candidate_audit {
        warn!(
            "run-experiment: extract.emit_candidate_audit has no effect here: the candidate \
             audit runs in a single `mumdia run` only, so a grouped run does not pool its band \
             tables for it (`mumdia pool --groups-dir <run>/groups --psms` does, for a later \
             `mumdia audit`)"
        );
    }
    if share_ft && overlap > 0 && !grouped_runs && search_anchors {
        let why = if rt_bootstrap::always(cfg, mh_heads) {
            "rt_im_train.multihead_anchors = search"
        } else {
            "rt_im_train.multihead_anchors = auto on ion-mobility spectra"
        };
        info!(
            "run-experiment: {why}; the first run adapts the library alone \
             (no experiment.overlap_front_threads), because its bootstrap search \
             would share the threads of the overlapped fronts"
        );
    }
    let overlapped = share_ft && overlap > 0 && !grouped_runs && !search_anchors;
    if overlapped && cfg.experiment.overlap_front_threads.is_none() {
        info!(
            overlap_front_threads = overlap,
            threads = threads_budget,
            "run-experiment: overlap_front_threads = auto, the threads beyond the physical \
             cores, which run 1's DeepLC thread cap leaves idle"
        );
    }
    // Ungrouped runs seed against ONE library: every run's seed searches the base library
    // at the seed tolerance, so the library and its fragment index are the same arrays for
    // every run, and each seed used to load and build them again. So the chain runs in
    // three phases: every run is converted first (the conversion is the memory-heavy step
    // of its own and needs no library), then the seed library is loaded once and every run
    // seeded against it, then the library is dropped and each run's chain continues from
    // its seed. The outputs are the ones the per-run chain wrote: every stage is
    // deterministic and reads only its own run's inputs, so only the order in which the
    // stages of different runs execute changes. A grouped run seeds band by band against
    // band libraries and keeps its own chain. The overlapped experiment orders its own
    // phases (below), so it skips these.
    let prepared: Vec<Option<(convert::ConvertOutputs, String)>> = if grouped_runs || overlapped {
        (0..n_runs).map(|_| None).collect()
    } else {
        let all: Vec<usize> = (0..n_runs).collect();
        let convert_one = |i: usize, convert_par: usize| {
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: convert");
            convert_run(
                cfg,
                &p.mzmls[i],
                &d(&names[i]),
                p.top_peaks_ms2,
                p.max_spectra,
                library_input,
                convert_par,
            )
        };
        let conv: Vec<convert::ConvertOutputs> = if plan.is_auto() {
            // Not in per-run pools: each conversion receives the exact count sharing the
            // engine's pool (`declared_par` -> `convert::run_with_concurrency`), avoiding
            // both staggered `LIVE_CONVERTS` oversubscription and double-division inside
            // a per-run pool. With a memory reading the first conversion runs alone and its
            // peak bounds how many of the rest run at once, as the chains are bounded later:
            // the thread-sized count alone is no memory bound.
            crate::sched::run_first_alone(
                plan,
                threads_budget,
                "run-experiment",
                "the first conversion",
                &all,
                |&i| convert_one(i, 1),
                |p, rest| {
                    let declared_par = p.par.min(rest.len()).max(1);
                    crate::sched::map_bounded(rest, p.par, |&i| convert_one(i, declared_par))
                },
            )?
        } else {
            let declared_par = par.min(n_runs).max(1);
            let _chains =
                (declared_par > 1).then(|| crate::sched::ChainsInFlight::declare(declared_par));
            crate::sched::map_bounded(&all, declared_par, |&i| convert_one(i, declared_par))?
        };
        let t_lib = Instant::now();
        let rss0 = crate::sched::memory_reading().map(|m| m.resident);
        let windows: Vec<String> = conv.iter().map(|c| c.isolation_windows.clone()).collect();
        let seed_lib = search_seed::SeedLibrary::load(
            &lib_p_base,
            &lib_f,
            None,
            None,
            &cfg.search_seed,
            cfg.extract.bucket_size,
            &windows,
        )?;
        let rss1 = crate::sched::memory_reading().map(|m| m.resident);
        let seed_lib_logical = seed_lib.resident_bytes() as u64;
        let seed_lib_bytes = measure_pinned_bytes(rss0, rss1, seed_lib_logical);
        crate::memlog::report(
            "run_experiment:pass1_seed_lib_load",
            &[
                ("logical", seed_lib_logical as usize),
                ("pinned", seed_lib_bytes as usize),
            ],
        );
        info!(
            candidates = seed_lib.n_candidates(),
            runs = n_runs,
            pinned_bytes = seed_lib_bytes,
            elapsed_ms = t_lib.elapsed().as_millis() as u64,
            "run-experiment: one seed library for every run's seed"
        );
        let seed_one = |i: usize| {
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: seed");
            seed_run(
                cfg,
                &lib_p_base,
                &lib_f,
                &conv[i],
                &d(&names[i]),
                Some(&seed_lib),
            )
        };
        let seeds: Vec<String> = if plan.is_auto() {
            // Bounded the same way: the first seed alone, from a reset high-water mark, so
            // its peak is one seed over the resident seed library.
            crate::sched::run_first_alone_with_shared(
                plan,
                threads_budget,
                "run-experiment",
                "the first seed",
                seed_lib_bytes,
                1,
                &all,
                |&i| seed_one(i),
                |p, rest| pool_bank.map_pooled(p, rest, |&i| seed_one(i)),
            )?
        } else {
            let seed_plan =
                crate::sched::RunConcurrency::explicit_pooled(par, n_runs, threads_budget);
            pool_bank.map_pooled(seed_plan, &all, |&i| seed_one(i))?
        };
        drop(seed_lib);
        conv.into_iter().zip(seeds).map(Some).collect()
    };
    // One run's chain: from its seed when phases 1-2 ran, else (grouped) whole, with the
    // band slices of an earlier grouped run to reuse (`slices_from`).
    let run_one = |i: usize,
                   shared: Option<&str>,
                   slices_from: Option<&str>,
                   library: Option<&extract::SharedLibrary>,
                   convert_par: usize|
     -> Result<RunChainOut> {
        match &prepared[i] {
            Some((co, seed)) => chain_after_seed(
                cfg,
                &ch,
                &lib_p_base,
                &lib_f,
                mh_heads,
                co,
                &d(&names[i]),
                seed,
                shared,
                irt_placeholder,
                base_irt.as_ref(),
                library,
            ),
            None => process_grouped_run(
                cfg,
                &ch,
                &lib_p_base,
                &lib_f,
                library_input,
                mh_heads,
                &p.mzmls[i],
                &d(&names[i]),
                p.top_peaks_ms2,
                p.max_spectra,
                shared,
                library_irt_repredicted,
                slices_from,
                irt_placeholder,
                convert_par,
            ),
        }
    };

    let mut shared_ft: Option<String> = None;
    let mut preloaded_lib: Option<extract::SharedLibrary> = None;
    let mut preloaded_lib_bytes: u64 = 0;
    let mut first: usize = 0;
    // Opened just before the first run's chain when it runs alone under
    // `parallel_runs = auto`, so its peak sizes the chains after it.
    let mut first_window: Option<crate::sched::PeakWindow> = None;
    // What that window measured, for the log.
    let mut first_step = "the first run's chain";
    // Whether that step left out work that a full chain executes (`incomplete_bootstrap_chain`).
    let mut first_incomplete_chain = false;
    // Whether `share_ft` ran a bootstrap search (`adapted.searched == true`).
    let mut adapted_searched = false;
    // The run whose adaptation the others reuse under `first_run_only` (`adapting_run`).
    let mut adapting = 0;
    // The adapting run's chain when it ran alone above: (run, competed, drops, chromatograms).
    #[allow(clippy::type_complexity)]
    let mut alone: Option<(usize, Vec<String>, Vec<Vec<u32>>, Vec<ChromTable>)> = None;
    if overlapped {
        // Run 1's front, then its RT adaptation beside the fronts of runs 2..N on disjoint
        // thread budgets (unless 3D `multihead_anchors = auto` chooses a bootstrap search, in
        // which case adaptation runs alone on full threads first), then every run's rest on
        // the whole pool.
        let total = rayon::current_num_threads();
        let front_threads = overlap.min(total.saturating_sub(1)).max(1);
        let adapt_threads = total.saturating_sub(front_threads).max(1);
        let out0 = d(&names[0]);
        let co0 = convert_run(
            cfg,
            &p.mzmls[0],
            &out0,
            p.top_peaks_ms2,
            p.max_spectra,
            library_input,
            1,
        )?;
        let seed0 = seed_run(cfg, &lib_p_base, &lib_f, &co0, &out0, None)?;
        // A first run short of seed anchors does not adapt beside the fronts: they take every
        // thread, and the first of them whose seed has anchors adapts after them.
        // Under 3D `multihead_anchors = auto`, if run 1's seed triggers a bootstrap search,
        // run `adapt_rt_library` alone on full threads before converting/seeding runs 2..N.
        let plan0 = (mh_heads > 0)
            .then(|| rt_im_train::plan_anchors(&seed0, &cfg.rt_im_train))
            .transpose()?;
        let adapt0 = plan0.as_ref().is_none_or(|a| a.sufficient);
        let bootstrap0 = adapt0
            && plan0.as_ref().is_some_and(|a| {
                rt_bootstrap::active(
                    cfg,
                    mh_heads,
                    a,
                    crate::instrument::spectra_has_im(&co0.ms2),
                )
            });
        if bootstrap0 {
            info!(
                run = %names[0],
                "run-experiment: multihead_anchors = auto chose a bootstrap search on the first \
                 run; running its retention-time adaptation alone on full threads before converting \
                 and seeding the other runs"
            );
        } else if adapt0 {
            info!(
                run = %names[0],
                n = n_runs,
                front_threads,
                adapt_threads,
                "run-experiment: converting and seeding the other runs while the first adapts \
                 the library's retention times (experiment.overlap_front_threads)"
            );
        } else {
            warn!(
                run = %names[0],
                "run-experiment: the first run's seed has too few anchors to adapt the \
                 library's retention times; converting and seeding the other runs first, to \
                 adapt it on the first of them that has enough"
            );
        }
        // Set when run 1's RT adaptation fails: the fronts of runs 2..N then stop before
        // their next convert or seed instead of doing N-1 full passes for a run that is
        // going to report the adaptation's error anyway. The reverse direction (a front
        // failing while the DeepLC worker runs) cannot interrupt the worker; the front's
        // error is logged at once, and returned after the worker exits.
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let cancelled = || {
            anyhow::anyhow!(
                "run-experiment: not converting and seeding the remaining runs because the \
                 first run's retention-time adaptation failed"
            )
        };
        let run_fronts_body = || -> Result<Vec<(convert::ConvertOutputs, String)>> {
            use std::sync::atomic::Ordering;
            let mut conv: Vec<convert::ConvertOutputs> = Vec::with_capacity(n_runs - 1);
            for (i, (name, mzml)) in names.iter().zip(p.mzmls).enumerate().skip(1) {
                if cancel.load(Ordering::SeqCst) {
                    return Err(cancelled());
                }
                info!(run = %name, i = i + 1, n = n_runs, "run-experiment: convert, overlapped");
                conv.push(convert_run(
                    cfg,
                    mzml,
                    &d(name),
                    p.top_peaks_ms2,
                    p.max_spectra,
                    library_input,
                    1,
                )?);
            }
            if cancel.load(Ordering::SeqCst) {
                return Err(cancelled());
            }
            let windows: Vec<String> = conv.iter().map(|c| c.isolation_windows.clone()).collect();
            let seed_lib = search_seed::SeedLibrary::load(
                &lib_p_base,
                &lib_f,
                None,
                None,
                &cfg.search_seed,
                cfg.extract.bucket_size,
                &windows,
            )?;
            let mut seeds: Vec<String> = Vec::with_capacity(n_runs - 1);
            for (co, i) in conv.iter().zip(1..n_runs) {
                if cancel.load(Ordering::SeqCst) {
                    return Err(cancelled());
                }
                info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: seed, overlapped");
                seeds.push(seed_run(
                    cfg,
                    &lib_p_base,
                    &lib_f,
                    co,
                    &d(&names[i]),
                    Some(&seed_lib),
                )?);
            }
            drop(seed_lib);
            Ok(conv.into_iter().zip(seeds).collect())
        };
        let (adapted, fronts) = if bootstrap0 {
            let a = chain::adapt_rt_library(chain::AdaptParams {
                cfg,
                config_hash: &ch,
                lib_p_base: &lib_p_base,
                lib_f: &lib_f,
                converted: &co0,
                seed: &seed0,
                out_dir: &out0,
                mh_heads,
                shared_rt_lib: None,
                irt_placeholder,
                threads: total,
                base_irt: base_irt.as_ref(),
            })?;
            let fronts = run_fronts_body()?;
            (Some(a), fronts)
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(if adapt0 { front_threads } else { total })
                // Convert and seed run on these threads: the orchestrator steps every other
                // pool gives this stack to (`sched::WORKER_STACK_BYTES`).
                .stack_size(crate::sched::WORKER_STACK_BYTES)
                .build()
                .context("building the thread pool for the overlapped runs")?;
            let (adapted, fronts) = std::thread::scope(|scope| {
                let fronts = scope.spawn(|| {
                    // The fronts keep the phase order of the ungrouped experiment above: every
                    // conversion first, with no library resident, then one seed library for all
                    // of their seeds (run 1 has already seeded on its own load).
                    let r = pool.install(run_fronts_body);
                    if let Err(e) = &r {
                        if !cancel.load(std::sync::atomic::Ordering::SeqCst) {
                            tracing::error!(
                                error = %format!("{e:#}"),
                                "run-experiment: an overlapped run's convert or seed failed; the \
                                 first run's retention-time adaptation is still running and the \
                                 experiment stops when it returns"
                            );
                        }
                    }
                    r
                });
                // A panic in the adaptation unwinds through this scope, which first joins the
                // fronts: without the flag they would finish every remaining convert and seed
                // before the panic was reported.
                let _stop_fronts = CancelOnUnwind(&cancel);
                let adapted = adapt0.then(|| {
                    chain::adapt_rt_library(chain::AdaptParams {
                        cfg,
                        config_hash: &ch,
                        lib_p_base: &lib_p_base,
                        lib_f: &lib_f,
                        converted: &co0,
                        seed: &seed0,
                        out_dir: &out0,
                        mh_heads,
                        shared_rt_lib: None,
                        irt_placeholder,
                        threads: adapt_threads,
                        base_irt: base_irt.as_ref(),
                    })
                });
                if matches!(adapted, Some(Err(_))) {
                    cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                let fronts = fronts.join().unwrap_or_else(|_| {
                    Err(anyhow::anyhow!("the overlapped runs' thread panicked"))
                });
                (adapted, fronts)
            });
            (adapted.transpose()?, fronts?)
        };
        let adapted = match adapted {
            Some(a) => a,
            None => {
                // The first front whose seed has anchors, else run 1, whose calibration is
                // then skipped and every run adapts its own.
                let k = adapting_run(cfg, mh_heads, fronts.iter().map(|(_, s)| s.as_str()))?;
                let (co, seed) = match k {
                    Some(k) => (&fronts[k].0, fronts[k].1.as_str()),
                    None => (&co0, seed0.as_str()),
                };
                adapting = k.map_or(0, |k| k + 1);
                info!(run = %names[adapting], "run-experiment: adapting the library's retention times on this run for every run");
                chain::adapt_rt_library(chain::AdaptParams {
                    cfg,
                    config_hash: &ch,
                    lib_p_base: &lib_p_base,
                    lib_f: &lib_f,
                    converted: co,
                    seed,
                    out_dir: &d(&names[adapting]),
                    mh_heads,
                    shared_rt_lib: None,
                    irt_placeholder,
                    threads: total,
                    base_irt: base_irt.as_ref(),
                })?
            }
        };
        let chain::Adapted { lib, produced, .. } = adapted;
        let front0 = (co0, seed0);
        let runs: Vec<(usize, &(convert::ConvertOutputs, String))> = std::iter::once((0, &front0))
            .chain((1..n_runs).zip(fronts.iter()))
            .collect();
        let items_len = n_runs.saturating_sub(1);
        // Pre-load the shared library BEFORE opening the measurement window for run 0 so
        // `m.peak` measures one chain on top of the already-resident shared library.
        let (mut library, pinned_bytes) = match produced.as_deref() {
            Some(prod) if items_len > 1 && plan.par > 1 => {
                info!(
                    library = %prod,
                    chains = items_len,
                    "run-experiment: one library load for the concurrent chains' extracts"
                );
                let (l, b) = load_shared_measured(
                    "run_experiment:pass1_overlapped_shared_lib",
                    prod,
                    &lib_f,
                    &cfg.extract,
                )?;
                (Some(l), b)
            }
            _ => (None, 0),
        };
        // Under `parallel_runs = auto`, the adapting run's finish is what every other run
        // repeats after its reused adaptation, so its peak alone sizes them. Its tables take
        // their place in run order after the other chains (`alone`).
        let window = plan.is_auto().then(crate::sched::PeakWindow::open);
        let (co, seed) = runs[adapting].1;
        let _probe = plan
            .is_auto()
            .then(|| crate::sched::ChainsInFlight::declare(plan.par.min(n_runs)));
        let (comp, chrom) = finish_run(
            cfg,
            &ch,
            &lib,
            &lib_f,
            co,
            seed,
            &d(&names[adapting]),
            true,
            Default::default(),
            None,
            library.as_ref(),
        )?;
        drop(_probe);
        alone = Some((
            adapting,
            vec![comp],
            vec![Vec::new()],
            vec![ChromTable::whole(&chrom)],
        ));
        if produced.is_none() {
            warn!(
                "run-experiment: the first run produced no adapted library; the remaining \
                 runs will each adapt their own"
            );
        }
        let back = |i: usize,
                    (co, seed): &(convert::ConvertOutputs, String),
                    library: Option<&extract::SharedLibrary>| {
            let out = d(&names[i]);
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: per-run chain after the overlapped front");
            let lib_p = chain::adapt_rt_library(chain::AdaptParams {
                cfg,
                config_hash: &ch,
                lib_p_base: &lib_p_base,
                lib_f: &lib_f,
                converted: co,
                seed,
                out_dir: &out,
                mh_heads,
                shared_rt_lib: produced.as_deref(),
                irt_placeholder,
                threads: rayon::current_num_threads(),
                base_irt: base_irt.as_ref(),
            })?
            .lib;
            finish_run(
                cfg,
                &ch,
                &lib_p,
                &lib_f,
                co,
                seed,
                &out,
                true,
                Default::default(),
                None,
                library,
            )
        };
        let items: Vec<(usize, &(convert::ConvertOutputs, String))> =
            runs.into_iter().filter(|&(i, _)| i != adapting).collect();
        if plan.is_auto() {
            // The adapting run finished alone above, so its peak is the measurement the rest is sized
            // on (`sched::bound_by_measured_peak_with_shared`), unless each of them adapts the
            // library itself in a DeepLC worker the measurement cannot see.
            plan = match (produced.is_none(), window) {
                (true, _) => {
                    crate::sched::one_at_a_time_for_sidecars(plan, threads_budget, "run-experiment")
                }
                (false, Some(w)) => crate::sched::bound_by_measured_peak_with_shared(
                    plan,
                    threads_budget,
                    "run-experiment",
                    "the adapting run's chain",
                    w,
                    pinned_bytes,
                    1,
                ),
                (false, None) => plan,
            };
            if plan.par <= 1 {
                drop(library.take());
            }
            let _io = acquire_chain_io_guards(cfg, plan.par);
            let done =
                pool_bank.map_pooled(plan, &items, |&(i, f)| back(i, f, library.as_ref()))?;
            drop(_io);
            drop(library);
            for (comp, chrom) in done {
                competed.push(vec![comp]);
                competed_drops.push(vec![Vec::new()]);
                chroms.push(vec![ChromTable::whole(&chrom)]);
            }
        } else {
            let ov_plan =
                crate::sched::RunConcurrency::explicit_pooled(par, items.len(), threads_budget);
            let _io = acquire_chain_io_guards(cfg, ov_plan.par);
            let done =
                pool_bank.map_pooled(ov_plan, &items, |&(i, f)| back(i, f, library.as_ref()))?;
            drop(_io);
            drop(library);
            for (comp, chrom) in done {
                competed.push(vec![comp]);
                competed_drops.push(vec![Vec::new()]);
                chroms.push(vec![ChromTable::whole(&chrom)]);
            }
        }
        first = n_runs;
    } else if share_ft {
        // The first run adapts, unless its seed is short of anchors and a later run's is not
        // (`adapting_run`): that run then adapts for every run, the first included. A grouped
        // run seeds inside its own chain, so the first one adapts.
        adapting = adapting_run(
            cfg,
            mh_heads,
            prepared.iter().flatten().map(|(_, s)| s.as_str()),
        )?
        .unwrap_or(0);
        if adapting > 0 {
            warn!(
                run = %names[adapting],
                "run-experiment: the first run's seed has too few anchors to adapt the \
                 library's retention times; adapting it on this run for every run"
            );
        }
        info!(
            run = %names[adapting],
            n = n_runs,
            "run-experiment: adapting the library's retention times on one run only; the \
             other runs reuse that library and fit their own RT calibration on it \
             (experiment.rt_library_scope = per_run to adapt for every run instead)"
        );
        // Under `parallel_runs = auto` the first run's peak sizes the rest (below).
        let ft = match (&prepared[adapting], plan.is_auto() || adapting > 0) {
            // A converted and seeded run adapts first. When that adaptation searched the
            // run (`rt_bootstrap`: extract, features and compete on the seed-anchored
            // library, all of the finish but retrace), the window around it measured a
            // search of this run, which sizes the chains as the whole first chain did, and
            // the run's finish joins the other runs' chains below instead of running
            // alone. On the six HYE diaPASEF runs that alone time was about 5 of 48 min,
            // with one of the six per-run pools idle in the parallel phase after it.
            (Some((co, seed)), true) => {
                let out = d(&names[adapting]);
                let mut window = plan.is_auto().then(crate::sched::PeakWindow::open);
                let adapted = chain::adapt_rt_library(chain::AdaptParams {
                    cfg,
                    config_hash: &ch,
                    lib_p_base: &lib_p_base,
                    lib_f: &lib_f,
                    converted: co,
                    seed,
                    out_dir: &out,
                    mh_heads,
                    shared_rt_lib: None,
                    irt_placeholder,
                    threads: rayon::current_num_threads(),
                    base_irt: base_irt.as_ref(),
                })?;
                if adapted.searched {
                    adapted_searched = true;
                    first_step = "the adapting run's retention-time adaptation (a search of it)";
                    first_incomplete_chain = incomplete_bootstrap_chain(cfg);
                    first_window = window;
                } else {
                    // Pre-load the shared library BEFORE opening the measurement window for run 0
                    // so `m.peak` covers one chain on top of the already-resident shared library.
                    if let Some(prod) = adapted.produced.as_deref() {
                        if plan.par > 1 && n_runs > 2 && !grouped_runs {
                            info!(
                                library = %prod,
                                chains = n_runs - 1,
                                "run-experiment: one library load for the concurrent chains' extracts"
                            );
                            let (l, b) = load_shared_measured(
                                "run_experiment:pass1_shared_lib",
                                prod,
                                &lib_f,
                                &cfg.extract,
                            )?;
                            preloaded_lib = Some(l);
                            preloaded_lib_bytes = b;
                        }
                    }
                    window = plan.is_auto().then(crate::sched::PeakWindow::open);
                    first_window = window;
                    first_step = "the adapting run's chain";
                    let _probe = plan
                        .is_auto()
                        .then(|| crate::sched::ChainsInFlight::declare(plan.par.min(n_runs)));
                    let (comp, chrom) = finish_run(
                        cfg,
                        &ch,
                        &adapted.lib,
                        &lib_f,
                        co,
                        seed,
                        &out,
                        true,
                        Default::default(),
                        None,
                        preloaded_lib.as_ref(),
                    )?;
                    drop(_probe);
                    alone = Some((
                        adapting,
                        vec![comp],
                        vec![Vec::new()],
                        vec![ChromTable::whole(&chrom)],
                    ));
                }
                adapted.produced
            }
            _ => {
                first_window = plan.is_auto().then(crate::sched::PeakWindow::open);
                let r = run_one(0, None, None, None, 1)?;
                competed.push(r.competed);
                competed_drops.push(r.competed_drops);
                chroms.push(r.chroms);
                first = 1;
                r.groups_dir
            }
        };
        match ft {
            Some(path) => {
                info!(library = %path, "run-experiment: reusing this adapted library for the remaining runs");
                shared_ft = Some(path);
            }
            // No run's seed had the anchors, so the first run's multi-head calibration was
            // skipped (`chain::adapt_rt_library`): the rest adapt their own, slower but never
            // silently wrong.
            None => warn!(
                "run-experiment: the first run produced no adapted library; the remaining \
                 runs will each adapt their own"
            ),
        }
    }

    // A grouped run writes a band out only where a DeepLC sidecar rewrites it, and the runs
    // of one experiment plan the same bands over the same library, so a run after the
    // first takes the first grouped run's slices where the plans agree (`run_groups`).
    let grouped = cfg.groups.window_groups > 1;
    let groups_par = effective_groups_par(cfg);
    let shared_extract_lib: Option<&str> = shared_ft
        .as_deref()
        .or_else(|| (!adapts_rt_library).then_some(lib_p_base.as_str()));
    let mut slice_source: Option<String> = if grouped { shared_ft.clone() } else { None };
    let rest: Vec<usize> = (first..n_runs)
        .filter(|&i| alone.as_ref().is_none_or(|(a, ..)| *a != i))
        .collect();
    if plan.is_auto() && !rest.is_empty() {
        // Under `parallel_runs = auto` the chains are pulled from a queue, each in its own
        // pool. A chain that adapts the library itself (no adapted library to share) runs
        // a DeepLC worker no memory reading of this process includes, so those chains run
        // one at a time. Otherwise the first run, when it or its adaptation ran alone
        // above, sizes the rest; and when no chain has run alone yet and there is a memory
        // reading to take, the first one runs alone now so the rest are sized on its
        // measured peak. Without a reading that would only cost concurrency.
        let mut queue: &[usize] = &rest;
        let mut measure_first_chain = false;
        if adapts_rt_library && shared_ft.is_none() {
            plan = crate::sched::one_at_a_time_for_sidecars(plan, threads_budget, "run-experiment");
        } else if let Some(w) = first_window {
            plan = crate::sched::bound_by_measured_peak_with_shared(
                plan,
                threads_budget,
                "run-experiment",
                first_step,
                w,
                preloaded_lib_bytes,
                groups_par,
            );
            // The bootstrap search omitted work that a full chain runs (retrace or skipped
            // Q1 calibration). Always run one whole chain alone to measure the full peak.
            if first_incomplete_chain
                && plan.par > 1
                && rest.len() > 1
                && crate::sched::host_memory_reading().is_some()
            {
                info!(
                    parallel_runs = plan.par,
                    retrace = cfg.retrace.enabled,
                    q1_calibrate = cfg.rt_im_train.q1_calibrate.on(),
                    "run-experiment: the retention-time bootstrap search omitted work that a full \
                     chain runs (retrace or Q1 calibration); running one whole chain alone to size \
                     the rest"
                );
                measure_first_chain = true;
            } else if !first_incomplete_chain
                && adapted_searched
                && preloaded_lib.is_none()
                && plan.par > 1
                && rest.len() > 1
                && !grouped
            {
                // 3D complete bootstrap: pre-load the shared library now and re-bound with
                // pinned = 0 (safe because `m.available` already deducts the newly loaded copy).
                if let Some(lib_p) = shared_extract_lib {
                    info!(
                        library = %lib_p,
                        chains = rest.len(),
                        "run-experiment: one library load for the concurrent chains' extracts"
                    );
                    let (l, _) = load_shared_measured(
                        "run_experiment:pass1_post_bootstrap_shared_lib",
                        lib_p,
                        &lib_f,
                        &cfg.extract,
                    )?;
                    preloaded_lib = Some(l);
                    plan = crate::sched::bound_by_measured_peak_with_shared(
                        plan,
                        threads_budget,
                        "run-experiment",
                        first_step,
                        w,
                        0,
                        groups_par,
                    );
                }
            }
        } else {
            measure_first_chain = first == 0 && crate::sched::host_memory_reading().is_some();
        }
        if measure_first_chain && plan.par > 1 && rest.len() > 1 {
            if preloaded_lib.is_none() && rest.len() > 2 && !grouped {
                if let Some(lib_p) = shared_extract_lib {
                    info!(
                        library = %lib_p,
                        chains = rest.len(),
                        "run-experiment: one library load for the concurrent chains' extracts"
                    );
                    let (l, b) = load_shared_measured(
                        "run_experiment:pass1_shared_lib",
                        lib_p,
                        &lib_f,
                        &cfg.extract,
                    )?;
                    preloaded_lib = Some(l);
                    preloaded_lib_bytes = b;
                }
            }
            let i = rest[0];
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: per-run chain, alone to size the rest (parallel_runs = auto)");
            // On the engine's whole pool, exactly as the sequential loop runs it, from a
            // reset high-water mark so the conversions and seeds before it are not counted.
            let window = crate::sched::PeakWindow::open();
            let _probe = crate::sched::ChainsInFlight::declare(plan.par.min(rest.len()));
            let r = run_one(
                i,
                shared_ft.as_deref(),
                slice_source.as_deref(),
                preloaded_lib.as_ref(),
                1,
            )?;
            drop(_probe);
            competed.push(r.competed);
            competed_drops.push(r.competed_drops);
            chroms.push(r.chroms);
            if grouped && slice_source.is_none() {
                slice_source = r.groups_dir;
            }
            plan = crate::sched::bound_by_measured_peak_with_shared(
                plan,
                threads_budget,
                "run-experiment",
                "the first chain",
                window,
                preloaded_lib_bytes,
                groups_par,
            );
            queue = &rest[1..];
        }
        info!(
            parallel_runs = plan.par,
            pool_threads = plan.pool_threads.unwrap_or(0),
            n = n_runs,
            "run-experiment: per-run chains, each in a pool of its own (parallel_runs = auto)"
        );
        // The chains were sized on the peak of a chain, or of a search of the first run,
        // that ran alone and took all of its feature loaders (and, a whole chain, its
        // retrace readers, about 0.1 GB each). The process-wide pools of both hold enough
        // for a few concurrent calls only, so they grow by the chains in flight while the
        // chains run (`sched::BudgetGrowth`). Neither changes a row: the loaders and readers
        // only decode, and the tables keep their order.
        let _io = acquire_chain_io_guards(cfg, plan.par);
        // A grouped run's band slices are reused by the runs that START after it finished;
        // which run that is depends on timing, as it depended on the chunk size before,
        // and a reused slice is the same bytes a run would have written (`run_groups`).
        let slices = std::sync::Mutex::new(slice_source.clone());
        if plan.par <= 1 || queue.len() <= 1 {
            drop(preloaded_lib.take());
        } else if preloaded_lib.is_none() && !grouped {
            if let Some(lib_p) = shared_extract_lib {
                info!(
                    library = %lib_p,
                    chains = queue.len(),
                    "run-experiment: one library load for the concurrent chains' extracts"
                );
                let (l, _) = load_shared_measured(
                    "run_experiment:pass1_shared_lib",
                    lib_p,
                    &lib_f,
                    &cfg.extract,
                )?;
                preloaded_lib = Some(l);
            }
        }
        let done = pool_bank.map_pooled(plan, queue, |&i| {
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: per-run chain");
            let from = slices.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let r = run_one(
                i,
                shared_ft.as_deref(),
                from.as_deref(),
                preloaded_lib.as_ref(),
                1,
            )?;
            if grouped {
                let mut slot = slices.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    slot.clone_from(&r.groups_dir);
                }
            }
            Ok(r)
        })?;
        drop(_io);
        drop(preloaded_lib);
        for r in done {
            competed.push(r.competed);
            competed_drops.push(r.competed_drops);
            chroms.push(r.chroms);
        }
    } else if par == 1 {
        drop(preloaded_lib);
        for &i in &rest {
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: per-run chain");
            let r = run_one(i, shared_ft.as_deref(), slice_source.as_deref(), None, 1)?;
            competed.push(r.competed);
            competed_drops.push(r.competed_drops);
            chroms.push(r.chroms);
            if grouped && slice_source.is_none() {
                slice_source = r.groups_dir;
            }
        }
    } else {
        info!(
            parallel_runs = par,
            n = n_runs,
            "run-experiment: per-run chains in parallel (each run can hold tens of GB; \
             lower experiment.parallel_runs if memory is tight)"
        );
        if rest.len() <= 1 || grouped {
            drop(preloaded_lib.take());
        } else if preloaded_lib.is_none() {
            if let Some(lib_p) = shared_extract_lib {
                info!(
                    library = %lib_p,
                    chains = rest.len(),
                    "run-experiment: one library load for the concurrent chains' extracts"
                );
                let (l, _) = load_shared_measured(
                    "run_experiment:pass1_shared_lib",
                    lib_p,
                    &lib_f,
                    &cfg.extract,
                )?;
                preloaded_lib = Some(l);
            }
        }
        let chain_plan =
            crate::sched::RunConcurrency::explicit_pooled(par, rest.len(), threads_budget);
        let _io = acquire_chain_io_guards(cfg, chain_plan.par);
        let slices = std::sync::Mutex::new(slice_source.clone());
        let done = pool_bank.map_pooled(chain_plan, &rest, |&i| {
            info!(run = %names[i], i = i + 1, n = n_runs, "run-experiment: per-run chain");
            let from = slices.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let r = run_one(
                i,
                shared_ft.as_deref(),
                from.as_deref(),
                preloaded_lib.as_ref(),
                1,
            )?;
            if grouped {
                let mut slot = slices.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    slot.clone_from(&r.groups_dir);
                }
            }
            Ok(r)
        })?;
        drop(_io);
        drop(preloaded_lib);
        for r in done {
            competed.push(r.competed);
            competed_drops.push(r.competed_drops);
            chroms.push(r.chroms);
        }
    }

    if let Some((a, comp, drops, chrom)) = alone {
        competed.insert(a, comp);
        competed_drops.insert(a, drops);
        chroms.insert(a, chrom);
    }
    if grouped && cfg.groups.delete_band_intermediates {
        for nm in &names {
            let gdir = format!("{}/groups", d(nm));
            let Ok(rd) = std::fs::read_dir(&gdir) else {
                continue;
            };
            let mut subdirs: Vec<String> = rd
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    let rest = name.strip_prefix('g')?;
                    (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())).then_some(name)
                })
                .collect();
            subdirs.sort();
            for sub in subdirs {
                crate::stages::delete_intermediate(
                    &format!("{gdir}/{sub}/lib_precursors.parquet"),
                    "grouped band precursor slice",
                )?;
            }
        }
    }
    drop(prepared);

    // `output.retain` below `all`: every chain is done, so the runs' library copies with
    // recalibrated retention times (a later run reads the first run's under
    // `rt_library_scope = first_run_only`) are read by nothing more. No tier keeps them.
    let retain = cfg.output.retain;
    if retain != mumdia_core::config::Retain::All {
        for nm in &names {
            for lib in [
                rt_bootstrap::MULTIHEAD_LIBRARY,
                "fragment_library_precursors_ft.parquet",
            ] {
                crate::retain::remove_early(
                    &format!("{}/{lib}", d(nm)),
                    crate::retain::Class::Intermediate,
                    "library copy after the chains",
                );
            }
        }
    }

    // --- one experiment-wide rescore over all competed tables ---
    //
    // Every table of run i carries source i. When each run is one table (every run
    // ungrouped, or grouped with its competed table pooled) the source is the table's own
    // index, as it always was, and the rescore report is what it was.
    let rescore_inputs: Vec<String> = competed.iter().flatten().cloned().collect();
    let rescore_drops: Vec<Vec<u32>> = competed_drops.iter().flatten().cloned().collect();
    let rescore_sources: Vec<u32> = competed
        .iter()
        .enumerate()
        .flat_map(|(i, tables)| std::iter::repeat_n(i as u32, tables.len()))
        .collect();
    let one_table_per_run = competed.iter().all(|tables| tables.len() == 1);
    drop((competed, competed_drops));
    let shadow_windows: Vec<String> = names
        .iter()
        .map(|nm| format!("{}/spectra/isolation_windows.parquet", d(nm)))
        .collect();
    // Each run's extracted rows, for the shadow test's 1/K0 term
    // (`rescore.shadow_im_tolerance`).
    let shadow_psms: Vec<String> = names
        .iter()
        .map(|nm| format!("{}/psms_extracted.parquet", d(nm)))
        .collect();
    // Under `mbr.strategy = second_pass` (the default) this rescore is the first pass, kept
    // under `first_pass/`, and the experiment's `scored_combined.parquet` is the second pass's.
    let second_pass_on = cfg.mbr.strategy == mumdia_core::config::MbrStrategy::SecondPass;
    let (first_scored, first_work) = if second_pass_on {
        let dir = d("first_pass");
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {dir}"))?;
        (
            format!("{dir}/scored_combined.parquet"),
            format!("{dir}/sidecar_work"),
        )
    } else {
        (d("scored_combined.parquet"), d("sidecar_work"))
    };
    let drops_arg = rescore_drops
        .iter()
        .any(|d| !d.is_empty())
        .then_some(rescore_drops.as_slice());
    let first_written = rescore::run_hashed_with_drops(
        rescore::RescoreParams {
            competed: &rescore_inputs,
            sources: (!one_table_per_run).then_some(rescore_sources.as_slice()),
            out: &first_scored,
            work_dir: &rescore::sidecar_work_dir(&first_work),
            script_dir: &cfg.predict_frag.sidecar_script_dir,
            cfg: &cfg.rescore,
            config_hash: &ch,
            shadow: Some(
                crate::stages::shadow::ShadowInputs::new(&lib_f, &shadow_windows)
                    .with_psms_extracted(&shadow_psms),
            ),
        },
        drops_arg,
    )?;
    drop((rescore_inputs, rescore_drops, rescore_sources, shadow_psms));

    // `output.retain = results` under a second pass: the first pass's features, competed
    // rows, seeds and peak sidecars were inputs of the rescore that just ran. The second
    // pass reads only the first pass's extracted rows and `cal.json`, and should it not
    // apply, quant reads the chromatograms, so those two stay until the outcome is known.
    if second_pass_on && retain == mumdia_core::config::Retain::Results {
        for nm in &names {
            for t in [
                "features.parquet",
                "psms_competed.parquet",
                "seed_psms.parquet",
                "psms_extracted.parquet.peaks.parquet",
                "run_windows.parquet",
            ] {
                crate::retain::remove_early(
                    &format!("{}/{t}", d(nm)),
                    crate::retain::Class::Intermediate,
                    "first-pass table after the first rescore",
                );
            }
        }
    }

    // --- match-between-runs: the second pass ---
    let retain_inputs = crate::retain::inputs_in(
        p.out_dir,
        [
            p.fasta,
            p.lib_precursors,
            p.lib_fragments,
            p.lib_annotations,
        ]
        .into_iter()
        .flatten()
        .chain(p.mzmls.iter().map(String::as_str)),
    );
    let mut second = if second_pass_on {
        let run_dirs: Vec<String> = names.iter().map(|nm| d(nm)).collect();
        search_second_pass(
            cfg,
            &ch,
            &first_scored,
            &lib_p_base,
            &lib_f,
            &names,
            &run_dirs,
            &d("second_pass"),
            p.out_dir,
            library_input,
            &retain_inputs,
            &mut plan,
            par,
            &pool_bank,
        )?
    } else {
        None
    };
    // The second pass applied: the first pass's per-run evidence is superseded, and no tier
    // below `all` keeps it, so it goes before the second rescore and quant run.
    if second.is_some() && retain != mumdia_core::config::Retain::All {
        for nm in &names {
            for t in crate::retain::RUN_EVIDENCE {
                crate::retain::remove_early(
                    &format!("{}/{t}", d(nm)),
                    crate::retain::Class::Intermediate,
                    "first-pass evidence after the second pass",
                );
            }
        }
    }
    if second_pass_on && second.is_none() {
        warn!(
            "run-experiment: the second pass was not applied (see above); the first pass is the \
             result"
        );
    }
    // Recorded for `scored_first_pass` below, without hashing the table again.
    let first_pass_hash = first_written.content_hash.clone();
    let (scored_combined, scored_written, second_chroms) = second_pass_result(
        cfg,
        &ch,
        p.out_dir,
        &mut second,
        second_pass_on,
        &first_scored,
        first_written,
        &shadow_windows,
        n_runs,
    )?;
    drop(shadow_windows);
    if let Some(sp) = second.as_mut() {
        sp.competed = Vec::new();
        sp.chroms = Vec::new();
    }
    // Quant, localise and the report read the scored table's candidate ids against these.
    if let Some(c) = second_chroms {
        chroms = c;
    }
    // The classifier that actually ran, from the rescore artifact report: the source of
    // truth, since the configured enum can differ from it under a compatibility path.
    let rescore_report: mumdia_io::report::ArtifactReport =
        mumdia_io::json::read_json(&format!("{scored_combined}.report.json"))?;
    let actual_rescorer = rescore_report
        .params
        .get("classifier")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let actual_rescorer_model = rescore_report
        .model_identity
        .clone()
        .unwrap_or_else(|| actual_rescorer.clone());

    // The rescuable-tier transfer that could replace this table was removed in 0.15.0;
    // the manifest keeps `scored_for_quant`, which `mumdia report --experiment-dir` reads.
    let scored_for_quant = scored_combined.clone();

    // --- split by source, per-run quant (psm_q filter), cross-run LFQ ---
    let split_paths: Vec<String> = (0..n_runs)
        .map(|i| d(&format!("{}/scored.parquet", names[i])))
        .collect();
    let split_written = split_by_source(&scored_for_quant, &split_paths)?;

    // --- modification site localisation (`localise.enabled`, experimental) ---
    // Reporting only: each run's split scored table against its own spectra, after the final
    // rescore, at one temperature for every run, then (`localise.combine_runs`) the runs
    // combined per consensus peak. The apex 1/K0 comes from the extracted rows the scored
    // rows came from: the second pass's when it ran.
    let (localisation, localisation_experiment): (Vec<String>, Option<String>) =
        if cfg.localise.enabled {
            let tables: Vec<String> = (0..n_runs)
                .map(|i| format!("{}/localisation.parquet", d(&names[i])))
                .collect();
            let spectra: Vec<String> = (0..n_runs)
                .map(|i| format!("{}/spectra/spectra_ms2.parquet", d(&names[i])))
                .collect();
            // The mass calibration each run's first-pass extract matched with: the bootstrap
            // search's on a run recalibrated from it (`rt_im_train.bootstrap_im_mass_anchors`),
            // else the seed's. The second pass, when it ran, keeps the first-pass seed's, as
            // before.
            let mass_cals: Vec<String> = (0..n_runs)
                .map(|i| {
                    let run = d(&names[i]);
                    let seed = format!("{run}/seed_psms.parquet");
                    let has_im = crate::instrument::spectra_has_im(&format!(
                        "{run}/spectra/spectra_ms2.parquet"
                    ));
                    second
                        .is_none()
                        .then(|| {
                            crate::stages::rt_bootstrap::recalibration(
                                cfg,
                                &run,
                                &seed,
                                has_im,
                                crate::stages::rt_bootstrap::recal::bootstrapped_here(&run),
                            )
                        })
                        .flatten()
                        .and_then(|r| r.mass_cal)
                        .unwrap_or_else(|| crate::masscal::json_path(&seed))
                })
                .collect();
            let extracted: Vec<Option<String>> = (0..n_runs)
                .map(|i| match &second {
                    Some(sp) => sp.psms_extracted.get(i).cloned(),
                    None => Some(format!("{}/psms_extracted.parquet", d(&names[i]))),
                })
                .collect();
            let combined = (cfg.localise.combine_runs && n_runs > 1)
                .then(|| d("localisation_experiment.parquet"));
            info!(stage = %"localise", runs = n_runs, "run-experiment: stage start");
            crate::stages::localise::run_experiment(
                crate::stages::localise::ExperimentLocaliseParams {
                    runs: (0..n_runs)
                        .map(|i| crate::stages::localise::LocaliseParams {
                            scored: &split_paths[i],
                            spectra_ms2: &spectra[i],
                            mass_cal: Some(&mass_cals[i]),
                            psms_extracted: extracted[i].as_deref(),
                            source: Some(i as u32),
                            out: &tables[i],
                            cfg: &cfg.localise,
                            variable_mods: &cfg.peptidoforms.variable_mods,
                            fasta: p.fasta,
                            n_term_met_excision: cfg.digest.n_term_met_excision,
                            fallback_tol_ppm: cfg.extract.frag_tol_ppm,
                            config_hash: &ch,
                        })
                        .collect(),
                    out: combined.as_deref(),
                    config_hash: &ch,
                },
            )?;
            (tables, combined)
        } else {
            (Vec::new(), None)
        };

    let reads_q1 = cfg.quant.reads_q1_sweep() || cfg.quant.widens_trace_tol();
    // Defer MS2 thinning/removal until after `quant` when `reads_q1` is true, because
    // `quant.trace_tol_scale > 1` and Q1 sweeps re-read full unthinned `spectra_ms2.parquet`.
    if retain == mumdia_core::config::Retain::Evidence && !reads_q1 {
        crate::retain::thin_early(
            std::path::Path::new(p.out_dir),
            retain,
            &names,
            "scored.parquet",
            &retain_inputs,
        )?;
    } else if retain == mumdia_core::config::Retain::Results && !reads_q1 {
        for nm in &names {
            let rel = format!("{nm}/spectra/spectra_ms2.parquet");
            if !retain_inputs.contains(&rel) {
                crate::retain::remove_early(
                    &d(&rel),
                    crate::retain::Class::Spectra,
                    "MS2 peak table after second pass and localise",
                );
            }
        }
    }

    let mut qcfg = cfg.quant.clone();
    // Per-run quant gates on the pooled `q_value`, not on whatever `quant.q_filter` says. The
    // grouped q columns (peptide_q_value / precursor_q / pg_q_value) are assigned only to the
    // single experiment-wide winning row of each group (see `grouped_q` in rescore.rs), so a
    // per-run table can only gate on a per-PSM column. `run_psm_q` would be the natural choice,
    // but the pooled column is what the cross-run LFQ step downstream assumes.
    //
    // Warn rather than override in silence: a user who explicitly configured a different
    // `q_filter` otherwise gets quantities gated on a column they did not select, and there is
    // no record of the substitution in any artifact. Changing `q_filter` also does not select a
    // source, which is a separate documented trap.
    if !matches!(qcfg.q_filter, QuantQColumn::PsmQ) {
        warn!(
            configured = ?qcfg.q_filter,
            used = ?QuantQColumn::PsmQ,
            "run-experiment: per-run quant ignores the configured quant.q_filter and gates on the \
             pooled q_value; grouped q columns exist only on each group's experiment-wide winner"
        );
    }
    qcfg.q_filter = QuantQColumn::PsmQ;
    // `quant.pattern_source`: every quant pass reads the library intensities the second pass
    // wrote before its empirical update. Where it wrote none, they are the chromatograms' own.
    let pattern_fragments: Option<String> = second
        .as_ref()
        .and_then(|sp| sp.library.fragments_predicted.clone());
    if pattern_fragments.is_none() && !qcfg.pattern_source.is_extracted() {
        info!(
            configured = ?qcfg.pattern_source,
            "run-experiment: quant.pattern_source reads extracted: no second pass applied an \
             empirical update of the fragment intensities (mbr.strategy, \
             mbr.second_pass_empirical_spectra), so the chromatograms carry the library's own"
        );
        qcfg.pattern_source = mumdia_core::config::PatternSource::Extracted;
    }
    // Both quant loops run under the experiment's memory-bounded plan (the second pass's
    // own, when it sized itself after the chains ran one at a time for their DeepLC
    // workers), each run in its own pool share, with the results in run order. An explicit
    // `parallel_runs` keeps quant
    // serial, as it was. Each loop reads `chroms`, which after a second pass are the second
    // pass's chromatograms: the ones the reported quantities come from.
    let run_idx: Vec<usize> = (0..n_runs).collect();
    let mut quant_plan = if plan.is_auto() {
        plan
    } else {
        crate::sched::RunConcurrency {
            par: 1,
            pool_threads: None,
        }
    };
    let mut quant_measured = false;
    // --- the cross-run step (`quant.needs_cross_run_fit`) ---
    // Pass 1 quantifies every run with its per-run settings and writes its
    // `fragment_quant.parquet` as the cross-run export; the fit over those tables is applied
    // by pass 2, below, in every run. Pass 1's peptide and protein tables are temporary.
    //
    // Under a pattern rule with an experiment background (`baseline_subtract = "auto"` where
    // it applies, or `baseline_source = experiment`), a second export pass subtracts the fitted
    // background and writes `fragment_quant_background.parquet`, and the pattern dispersion is
    // fitted on those tables: the dispersion of the samples the rule then fits.
    // `quant.q1_fragments`: each run's extracted rows, whose chromatograms are the ones
    // quantified (the second pass's when it ran), and its spectra, for every quant pass.
    let q1_extracted: Vec<String> = (0..n_runs)
        .map(|i| match &second {
            Some(sp) => sp.psms_extracted[i].clone(),
            None => format!("{}/psms_extracted.parquet", d(&names[i])),
        })
        .collect();
    let q1_spectra: Vec<String> = (0..n_runs)
        .map(|i| format!("{}/spectra/spectra_ms2.parquet", d(&names[i])))
        .collect();
    let q1_of = |i: usize| {
        (qcfg.reads_q1_sweep() || qcfg.widens_trace_tol()).then(|| {
            crate::stages::q1quant::Q1QuantInputs {
                psms_extracted: Some(q1_extracted[i].as_str()),
                spectra_ms2: &q1_spectra[i],
            }
        })
    };
    let mut background_tables: Option<Vec<(String, mumdia_io::report::Written)>> = None;
    let mut cross_run = if qcfg.needs_cross_run_fit() {
        let frag_tables = run_quant_pass_measured(
            &pool_bank,
            plan.is_auto(),
            par,
            threads_budget,
            &mut quant_plan,
            &mut quant_measured,
            &run_idx,
            |&i| {
                let ft = d(&format!("{}/fragment_quant.parquet", names[i]));
                // The export alone: the pass's peptide and protein tables are never read.
                let written = quant::run_hashed(quant::QuantParams {
                    psms_scored: &split_paths[i],
                    chromatograms: &chroms[i],
                    out_peptide: None,
                    out_protein: None,
                    out_fragment: Some(&ft),
                    out_peak_bounds: None,
                    out_quant_fragments: None,
                    cfg: &qcfg,
                    config_hash: &ch,
                    cross_run: None,
                    export_cross_run: true,
                    first_pass_ids: None,
                    confidence_first_pass_ids: None,
                    pattern_fragments: pattern_fragments.as_deref(),
                    q1: q1_of(i),
                })?;
                Ok((ft, written.fragment.expect("out_fragment was set")))
            },
        )?;
        let paths: Vec<String> = frag_tables.iter().map(|(p, _)| p.clone()).collect();
        let mut fit = quant::fit_cross_run_opts(&paths, &qcfg, false)?;
        if fit.background.is_some() && qcfg.fragment_selection.uses_pattern_fit() {
            let bg_only = quant::CrossRunFit {
                background: fit.background.take(),
                halfwidth: fit.halfwidth.take(),
                ..Default::default()
            };
            let tables_b = run_quant_pass_measured(
                &pool_bank,
                plan.is_auto(),
                par,
                threads_budget,
                &mut quant_plan,
                &mut quant_measured,
                &run_idx,
                |&i| {
                    let ft = d(&format!("{}/fragment_quant_background.parquet", names[i]));
                    let written = quant::run_hashed(quant::QuantParams {
                        psms_scored: &split_paths[i],
                        chromatograms: &chroms[i],
                        out_peptide: None,
                        out_protein: None,
                        out_fragment: Some(&ft),
                        out_peak_bounds: None,
                        out_quant_fragments: None,
                        cfg: &qcfg,
                        config_hash: &ch,
                        cross_run: Some(&bg_only),
                        export_cross_run: true,
                        first_pass_ids: None,
                        confidence_first_pass_ids: None,
                        pattern_fragments: pattern_fragments.as_deref(),
                        q1: q1_of(i),
                    })?;
                    Ok((ft, written.fragment.expect("out_fragment was set")))
                },
            )?;
            let paths_b: Vec<String> = tables_b.iter().map(|(p, _)| p.clone()).collect();
            fit.pattern = crate::stages::quant_pattern::fit_pattern_with_options(
                &paths_b,
                qcfg.snr_rule(),
                qcfg.pattern_coelution_weight,
                qcfg.uses_elution_kernel() || qcfg.pattern_edge_baseline,
                qcfg.quant_confidence,
                qcfg.pattern_frag_cal,
            )?;
            info!(
                phi = fit.pattern.as_ref().map(|f| f.phi),
                "run-experiment: pattern dispersion refitted on the background-subtracted export"
            );
            fit.background = bg_only.background;
            fit.halfwidth = bg_only.halfwidth;
            background_tables = Some(tables_b);
        } else if qcfg.fragment_selection.uses_pattern_fit() {
            let pfit = crate::stages::quant_pattern::fit_pattern_with_options(
                &paths,
                qcfg.snr_rule(),
                qcfg.pattern_coelution_weight,
                qcfg.uses_elution_kernel() || qcfg.pattern_edge_baseline,
                qcfg.quant_confidence,
                qcfg.pattern_frag_cal,
            )?;
            match &pfit {
                Some(f) => info!(
                    phi = f.phi,
                    dt_s = f.dt,
                    cells = f.n_cells,
                    candidates = f.observed.len(),
                    "quant: pattern fit (label-free dispersion)"
                ),
                None => warn!(
                    runs = paths.len(),
                    "quant: the pattern dispersion could not be estimated (no candidate in at \
                     least 3 runs, or runs that do not vary); the pattern rule falls back to \
                     predicted"
                ),
            }
            fit.pattern = pfit;
        }
        info!(
            weights = fit.weights.as_ref().map(|w| w.len()),
            background = fit.background.as_ref().map(|b| b.len()),
            halfwidth = fit.halfwidth.as_ref().map(|h| h.len()),
            "run-experiment: cross-run quant fit (candidates)"
        );
        Some((fit, frag_tables))
    } else {
        None
    };
    // `mbr.first_pass_flag` and `quant.quant_confidence`: per run, the second-pass
    // candidates whose precursor the first pass identified in that run. Computed whenever a
    // second pass ran and either flag needs it; only `mbr.first_pass_flag` writes the
    // `first_pass_id` column (`peptide_quant` v3).
    let second_pass_fp_ids: Option<Vec<std::collections::BTreeSet<u32>>> = match &second {
        Some(sp) if cfg.mbr.first_pass_flag || qcfg.quant_confidence => Some(build_first_pass_ids(
            n_runs,
            &sp.library.entry_of,
            &sp.library.first_pass_accepted,
        )),
        _ => None,
    };
    let first_pass_ids = cfg
        .mbr
        .first_pass_flag
        .then_some(())
        .and(second_pass_fp_ids.as_ref());
    let confidence_fp_ids = qcfg
        .quant_confidence
        .then_some(())
        .and(second_pass_fp_ids.as_ref());
    release_second_pass_lookup_state(&mut second);
    if cfg.mbr.first_pass_flag && first_pass_ids.is_none() {
        warn!(
            "run-experiment: mbr.first_pass_flag is set but no second pass was applied, so \
             peptide_quant carries no first_pass_id column"
        );
    }
    // Each run's quant hashes its two tables for their reports; the manifest below reuses
    // those hashes instead of reading the tables again.
    let finals = run_quant_pass_measured(
        &pool_bank,
        plan.is_auto(),
        par,
        threads_budget,
        &mut quant_plan,
        &mut quant_measured,
        &run_idx,
        |&i| {
            let pq = d(&format!("{}/peptide_quant.parquet", names[i]));
            let gq = d(&format!("{}/protein_group_quant.parquet", names[i]));
            // `quant.fragment_detail`: the fragments behind each of this run's reported
            // quantities. This is the final quant, after the cross-run step and on the second
            // pass's chromatograms when those ran, so the table describes `peptide_quant`; the
            // cross-run step's pass-1 `fragment_quant` does not.
            let qf = qcfg
                .fragment_detail
                .then(|| d(&format!("{}/quant_fragments.parquet", names[i])));
            let written = quant::run_hashed(quant::QuantParams {
                psms_scored: &split_paths[i],
                chromatograms: &chroms[i],
                out_peptide: Some(&pq),
                out_protein: Some(&gq),
                out_fragment: None,
                out_peak_bounds: None,
                out_quant_fragments: qf.as_deref(),
                cfg: &qcfg,
                config_hash: &ch,
                cross_run: cross_run.as_ref().map(|(fit, _)| fit),
                export_cross_run: false,
                first_pass_ids: first_pass_ids.map(|v| &v[i]),
                confidence_first_pass_ids: confidence_fp_ids.map(|v| &v[i]),
                pattern_fragments: pattern_fragments.as_deref(),
                q1: q1_of(i),
            })?;
            Ok((pq, gq, qf, written))
        },
    )?;
    if retain == mumdia_core::config::Retain::Evidence && reads_q1 {
        crate::retain::thin_early(
            std::path::Path::new(p.out_dir),
            retain,
            &names,
            "scored.parquet",
            &retain_inputs,
        )?;
    } else if retain == mumdia_core::config::Retain::Results && reads_q1 {
        for nm in &names {
            let rel = format!("{nm}/spectra/spectra_ms2.parquet");
            if !retain_inputs.contains(&rel) {
                crate::retain::remove_early(
                    &d(&rel),
                    crate::retain::Class::Spectra,
                    "MS2 peak table after quant Q1 sweep",
                );
            }
        }
    }
    drop((chroms, q1_extracted, q1_spectra));
    let first_pass_counts: Option<Vec<usize>> =
        first_pass_ids.map(|v| v.iter().map(|s| s.len()).collect());
    drop(second_pass_fp_ids);
    let has_pattern_fit = cross_run
        .as_ref()
        .and_then(|(fit, _)| fit.pattern.as_ref())
        .is_some();
    if let Some((fit, _)) = cross_run.as_mut() {
        fit.weights = None;
        fit.background = None;
        fit.halfwidth = None;
        fit.pattern = None;
    }
    let mut peptide_quants: Vec<String> = Vec::with_capacity(n_runs);
    let mut protein_quants: Vec<String> = Vec::with_capacity(n_runs);
    let mut quant_fragment_tables: Vec<Option<String>> = Vec::with_capacity(n_runs);
    let mut quant_written: Vec<quant::QuantWritten> = Vec::with_capacity(n_runs);
    for (pq, gq, qf, written) in finals {
        peptide_quants.push(pq);
        protein_quants.push(gq);
        quant_fragment_tables.push(qf);
        quant_written.push(written);
    }
    // --- cross-run normalisation (`quant.normalisation`, opt-in) ---
    // A separate table per run next to an unchanged peptide_quant, and the fitted shifts at
    // the experiment root. Off, nothing is written and every other artifact keeps its bytes.
    let normalised = if cfg.quant.normalisation.is_off() {
        None
    } else {
        let tables: Vec<String> = names
            .iter()
            .map(|nm| d(&format!("{nm}/peptide_quant_normalised.parquet")))
            .collect();
        let shifts = d("quant_normalisation.parquet");
        let written = crate::stages::quant_norm::run(crate::stages::quant_norm::NormaliseParams {
            inputs: &peptide_quants,
            outputs: &tables,
            shifts_out: &shifts,
            cfg: &cfg.quant,
            config_hash: &ch,
        })?;
        Some((tables, shifts, written))
    };
    let lfq_reads_normalised = normalised.is_some() && cfg.quant.lfq_reads_normalised();
    let lfq = d("lfq_maxlfq.parquet");
    // `quant.normalisation_scope`: the median-ratio size factors over every run (`all`, the
    // default), within each condition's runs (`condition`), or none.
    let scope = cfg.quant.normalisation_scope;
    let groups = (scope == NormalisationScope::Condition).then(|| condition_groups(&conditions));
    let lfq_method = match (&normalised, lfq_reads_normalised, scope) {
        (Some(_), true, _) | (_, _, NormalisationScope::None) => {
            mumdia_core::config::NormalizeMethod::None
        }
        _ => mumdia_core::config::NormalizeMethod::MedianRatio,
    };
    let (n_lfq, size_factors) = match (&normalised, lfq_reads_normalised) {
        (Some((tables, _, _)), true) => quant_lfq::run_lfq_combine_grouped(
            tables,
            false,
            lfq_method,
            None,
            "quantity_normalised",
            &lfq,
        )?,
        _ => quant_lfq::run_lfq_combine_grouped(
            &peptide_quants,
            false,
            lfq_method,
            groups.as_deref(),
            "quantity",
            &lfq,
        )?,
    };
    // The factors, at the experiment root under every scope, so a viewer reads them rather
    // than deriving them back from the tables.
    let size_factors_tsv = d(quant_lfq::LFQ_SIZE_FACTORS_TSV);
    quant_lfq::write_size_factors_tsv(&size_factors_tsv, &names, &conditions, &size_factors)?;
    info!(
        scope = scope.as_str(),
        factors = ?size_factors.iter().map(|f| f.factor).collect::<Vec<_>>(),
        path = %size_factors_tsv,
        "run-experiment: cross-run LFQ size factors"
    );

    // --- experiment-wide report ---
    // peptides.tsv and proteins.tsv at the experiment root, selected on the
    // experiment-wide grouped q columns (the one unit that is valid across a pooled
    // rescore), with one quantity column per run: each run's own precursor quantity, and
    // the cross-run MaxLFQ protein quantity. There is deliberately no per-run TSV: the
    // grouped q columns are written to each group's experiment-wide winner only, so a
    // per-run report would be diluted by about 1/n_runs; the per-run unit is `run_psm_q`
    // in the split tables.
    let pep_tsv = d("peptides.tsv");
    let prot_tsv = d("proteins.tsv");
    let prec_tsv = d("precursors.tsv");
    let sites_tsv = d("sites.tsv");
    let loc = (!localisation.is_empty()).then(|| report::Localisation {
        tables: &localisation,
        experiment: localisation_experiment.as_deref(),
        fasta: p.fasta,
        out_sites: &sites_tsv,
    });
    // The cross-run precursor matrix `quant-lfq` writes next to the protein matrix.
    let prec_lfq = quant_lfq::precursor_lfq_sibling(&lfq);
    // The protein annotations, at the experiment root for `mumdia report --experiment-dir`,
    // with the producer the manifest records them under. Without any the TSVs' three
    // annotation columns are empty, which is said again here and recorded in the manifest
    // (`experiment.protein_annotations_missing`).
    let published = match crate::protein_annotations::search_source(
        lib_annotations.as_ref(),
        p.lib_precursors,
        p.out_dir,
    ) {
        Some(src) => Some(crate::protein_annotations::publish_recorded(
            &src, p.out_dir, &ch, None,
        )?),
        None => {
            warn!(
                "report: {}",
                crate::protein_annotations::missing_warning(p.lib_precursors.unwrap_or_default())
            );
            None
        }
    };
    let annotations = published.as_ref().map(|(path, _)| path.clone());
    let rep_counts = report::run_experiment(
        report::ExperimentReportParams {
            scored: &scored_for_quant,
            run_names: &names,
            peptide_quants: &peptide_quants,
            protein_lfq: Some(&lfq),
            precursor_lfq: prec_lfq.as_deref(),
            peptide_quants_normalised: normalised
                .as_ref()
                .map(|(tables, _, _)| tables.as_slice())
                .unwrap_or(&[]),
            out_peptides: &pep_tsv,
            out_proteins: &prot_tsv,
            out_precursors: Some(&prec_tsv),
            q_threshold: cfg.quant.q_threshold,
            protein_annotations: annotations.as_deref(),
        },
        loc.as_ref(),
    )?;
    if cfg.output.isobars {
        report::add_isobar_columns(
            &pep_tsv,
            Some(&prec_tsv),
            shared_extract_lib.unwrap_or(&lib_p_base),
        )?;
    }
    let (n_rep_pep, n_rep_prot) = (rep_counts.peptide_rows, rep_counts.protein_groups);

    // Runs without a retention-time calibration, per pass: each run's own seed (the first
    // pass) and, when it ran, the second pass on the consensus library.
    let mut rt_gaps = Vec::new();
    for nm in &names {
        if let Some(g) =
            crate::stages::rt_health::gap_of(&format!("{}/cal.json", d(nm)), nm, "first_pass")
        {
            rt_gaps.push(g);
        }
    }
    if second.is_some() {
        for nm in &names {
            let cal = format!("{}/cal.json", d(&format!("second_pass/{nm}")));
            if let Some(g) = crate::stages::rt_health::gap_of(&cal, nm, "second_pass") {
                rt_gaps.push(g);
            }
        }
    }
    crate::stages::rt_health::warn_summary(&rt_gaps, n_runs, &native);

    // --- experiment manifest ---
    let mut manifest = json!({
        "config_hash": ch,
        "n_runs": n_runs,
        "runs": names,
        "scored_combined": scored_combined,
        "scored_for_quant": scored_for_quant,
        "rescorer": actual_rescorer,
        "mbr": format!("{:?}", cfg.mbr.strategy),
        // The second pass of match-between-runs: the empirical library it searched and the
        // first pass it was built from. `null` when it did not run.
        "second_pass": second.as_ref().map(|sp| json!({
            "first_pass_scored": first_scored,
            "library": sp.library,
            "runs": names.iter().map(|nm| d(&format!("second_pass/{nm}"))).collect::<Vec<_>>(),
        })),
        // Per-run quant gates on the pooled q_value whatever the configuration says
        // (see the warning above). The configuration hash is of the configuration as
        // given, so the substitution has to be recorded here or it is recorded nowhere.
        "quant_q_filter": {
            "configured": format!("{:?}", cfg.quant.q_filter),
            "effective": format!("{:?}", qcfg.q_filter),
        },
        "lfq": lfq,
        // The size factors of the cross-run LFQ and the runs they were estimated over
        // (`quant.normalisation_scope`).
        "lfq_normalisation": {
            "scope": scope.as_str(),
            // `pre_normalised`: no size factor here because the quantities the LFQ read
            // were normalised already (`quant.normalisation_lfq`). It read `none`, which is
            // what a run without any normalisation records.
            "method": match lfq_method {
                _ if lfq_reads_normalised => "pre_normalised",
                mumdia_core::config::NormalizeMethod::None => "none",
                _ => "median_ratio",
            },
            "size_factors": size_factors_tsv,
        },
        "peptide_quants": peptide_quants,
        "report": {
            "peptides": pep_tsv,
            "proteins": prot_tsv,
            "n_precursors": n_rep_pep,
            "n_protein_groups": n_rep_prot,
            "q_threshold": cfg.quant.q_threshold,
            "unit": "experiment-wide peptide_q_value / pg_q_value; n_runs on run_psm_q",
        },
    });
    // precursors.tsv and its row count at the experiment-wide precursor_q. A key of its
    // own: `n_precursors` above counts the rows of peptides.tsv (selected on
    // peptide_q_value) and is read under that name downstream.
    if let (Some(n), Some(r)) = (
        rep_counts.precursor_rows,
        manifest.get_mut("report").and_then(|r| r.as_object_mut()),
    ) {
        r.insert("precursors".to_string(), json!(prec_tsv));
        r.insert("n_precursor_rows".to_string(), json!(n));
        r.insert(
            "precursor_unit".to_string(),
            json!("experiment-wide precursor_q; n_runs on run_psm_q"),
        );
    }
    // The protein annotation table the report joined, only when there was one, so every
    // other manifest keeps its bytes; `mumdia report --experiment-dir` reads it from here.
    if let (Some(a), Some(m)) = (&annotations, manifest.as_object_mut()) {
        m.insert("protein_annotations".to_string(), json!(a));
    }
    // Why the TSVs' annotation columns are empty, only for a library without annotations, so
    // every other manifest keeps its bytes.
    if let (None, Some(lib), Some(m)) = (&annotations, p.lib_precursors, manifest.as_object_mut()) {
        m.insert(
            "protein_annotations_missing".to_string(),
            json!(crate::protein_annotations::missing_gap(lib)),
        );
    }
    // The condition of each run (run name -> condition), only when any run has one, so every
    // other manifest keeps its keys.
    if let (true, Some(m)) = (
        conditions.iter().any(Option::is_some),
        manifest.as_object_mut(),
    ) {
        let map: serde_json::Map<String, serde_json::Value> = names
            .iter()
            .zip(&conditions)
            .filter_map(|(n, c)| c.as_ref().map(|c| (n.clone(), json!(c))))
            .collect();
        m.insert("conditions".to_string(), serde_json::Value::Object(map));
    }
    // `convert.tdf_min_points = "auto"`: the decision and every run's MS2 load, only then.
    if let (Some(a), Some(m)) = (&tdf_min_points_auto, manifest.as_object_mut()) {
        m.insert("tdf_min_points_auto".to_string(), a.clone());
    }
    // The input of each run, when the run names were derived from the inputs.
    if let (Some(ri), Some(m)) = (&run_inputs, manifest.as_object_mut()) {
        m.insert("run_inputs".to_string(), json!(ri));
    }
    // The runs without a retention-time calibration, only when there were any, so every
    // other manifest keeps its bytes (`rt_health`).
    if let (false, Some(m)) = (rt_gaps.is_empty(), manifest.as_object_mut()) {
        m.insert("rt_calibration_missing".to_string(), json!(rt_gaps));
    }
    // The first-pass flag, only when it was written, so every other manifest keeps its
    // bytes: the cut it was taken at and, per run, the flagged second-pass candidates.
    if let (Some(counts), Some(m)) = (&first_pass_counts, manifest.as_object_mut()) {
        m.insert(
            "first_pass_flag".to_string(),
            json!({
                "column": quant::FIRST_PASS_ID,
                "run_psm_q": cfg.mbr.q_anchor,
                "candidates": counts,
            }),
        );
    }
    // The per-run localisation tables, only when the stage ran, so every other manifest keeps
    // its bytes; `mumdia report --experiment-dir` reads them from here.
    if let (false, Some(m)) = (localisation.is_empty(), manifest.as_object_mut()) {
        m.insert("localisation".to_string(), json!(localisation));
        m.insert("sites".to_string(), json!(sites_tsv));
        if let Some(x) = &localisation_experiment {
            m.insert("localisation_experiment".to_string(), json!(x));
        }
    }
    // The recipe defaults the configuration ruled out (`Config::resolve_quant_recipe`), with
    // the value each key got and why, only when there were any, so every other manifest keeps
    // its bytes. Under `normalisation_scope = condition` this is where a run records that the
    // stable-set step was left out and the rest of the recipe kept.
    if let (false, Some(m)) = (cfg.quant.resolved.is_empty(), manifest.as_object_mut()) {
        m.insert(
            "quant_recipe_resolved".to_string(),
            json!(cfg.quant.resolved),
        );
    }
    // The cross-run normalisation, only when it ran, so every other manifest keeps its bytes.
    if let (Some((tables, shifts, _)), Some(m)) = (&normalised, manifest.as_object_mut()) {
        m.insert(
            "cross_run_normalisation".to_string(),
            json!({
                "method": format!("{:?}", cfg.quant.normalisation),
                "peptide_quants_normalised": tables,
                "shifts": shifts,
                "lfq_input": if lfq_reads_normalised { "quantity_normalised" } else { "quantity" },
            }),
        );
    }
    // The cross-run quant step and its first-pass fragment tables, only when it ran, so
    // every other manifest keeps its bytes.
    if let (Some((fit, tables)), Some(m)) = (&cross_run, manifest.as_object_mut()) {
        let mut x = json!({
            "fragment_quants": tables.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>(),
        });
        if let Some(o) = x.as_object_mut() {
            if let Some(b) = &background_tables {
                o.insert(
                    "fragment_quants_background".to_string(),
                    json!(b.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>()),
                );
            }
            // `quant.baseline_subtract = "auto"`: per run its share of exactly-zero flank
            // samples, in run order, and the experiment's decision.
            if let Some(a) = &fit.baseline_auto {
                let mut v = a.to_json();
                if let Some(vo) = v.as_object_mut() {
                    vo.insert("runs".to_string(), json!(names));
                }
                o.insert("baseline_auto".to_string(), v);
            }
        }
        m.insert("cross_run_quant".to_string(), x);
    }
    // Provenance parity with the single-run manifest: the identity of the code, of
    // the inputs (hashed at the start of the run, see above), and of every artifact
    // this stage produced.
    //
    // The per-artifact records were the gap. The experiment manifest listed output
    // PATHS in its `experiment` block and nothing else, so an experiment result had
    // no content hash, no row count and no schema version anywhere -- exactly the
    // three things the single-run manifest exists to provide, and the three things
    // needed to tell whether two experiment outputs are the same data. Files written
    // by the per-run chains are not covered here (those chains do not thread a shared
    // manifest); what is covered is everything `run-experiment` itself writes.
    //
    // Model identities reflect the path that produced the downstream artifacts, as
    // in the single-run manifest (docs/29 #15): which RT source the library carried,
    // which fragment predictor, and the classifier that actually ran.
    let deeplc_py = cfg.predict_frag.deeplc_python.as_deref();
    // The multi-head calibration that RAN, not the one the configuration planned, as in the
    // single-run manifest: when no run's seed had the anchors for it, no library was
    // calibrated and every run read the retention times the library came with, which the
    // branches after the multi-head ones name. A grouped run adapts per window group and
    // is not looked into here.
    let run_dirs: Vec<String> = names.iter().map(|nm| d(nm)).collect();
    let mh_heads = if cfg.groups.window_groups > 1
        || multihead_library_written(run_dirs.iter().map(String::as_str))
    {
        mh_heads
    } else {
        if mh_heads > 0 {
            warn!(
                heads = mh_heads,
                "run-experiment: the multi-head retention-time calibration was planned and \
                 ran for no run (no seed had the anchors); the manifest records the \
                 library's own retention-time source"
            );
        }
        0
    };
    // `auto` decides per adapting run. Under `first_run_only` that is one run (`adapting`),
    // whose library records the choice; under `per_run` the runs may differ, and each library
    // says which.
    let auto_search = mh_heads > 0
        && cfg.rt_im_train.multihead_anchors == MultiheadAnchors::Auto
        && cfg.groups.window_groups <= 1
        && match cfg.experiment.rt_library_scope {
            RtLibraryScope::FirstRunOnly => {
                rt_bootstrap::anchor_source(&format!(
                    "{}/{}",
                    d(&names[adapting]),
                    rt_bootstrap::MULTIHEAD_LIBRARY
                ))
                .as_deref()
                    == Some("search")
            }
            _ => false,
        };
    let rt_identity = if rt_bootstrap::always(cfg, mh_heads) || auto_search {
        // Requested (`search`) or chosen for run 1 (`auto`); whether a run refitted or fell
        // back is in its adapted library's `.summary.json` (`anchor_source`).
        crate::sidecar::deeplc_identity(deeplc_py, &format!("multihead-{mh_heads}-search-anchors"))
    } else if mh_heads > 0
        && cfg.rt_im_train.multihead_anchors == MultiheadAnchors::Auto
        && cfg.groups.window_groups <= 1
        && !matches!(
            cfg.experiment.rt_library_scope,
            RtLibraryScope::FirstRunOnly
        )
    {
        crate::sidecar::deeplc_identity(deeplc_py, &format!("multihead-{mh_heads}-auto-anchors"))
    } else if mh_heads > 0 {
        crate::sidecar::deeplc_identity(deeplc_py, &format!("multihead-{mh_heads}"))
    } else if cfg.rt_im_train.finetune_deeplc {
        if matches!(
            cfg.experiment.rt_library_scope,
            RtLibraryScope::FirstRunOnly
        ) {
            crate::sidecar::deeplc_identity(deeplc_py, "finetuned-first-run")
        } else {
            crate::sidecar::deeplc_identity(deeplc_py, "finetuned-per-run")
        }
    } else if cfg
        .rt_im_train
        .repredicts_library_irt(library_input, deeplc_py.is_some())
    {
        crate::sidecar::deeplc_identity(deeplc_py, "base")
    } else if library_input {
        "imported-library".to_string()
    } else {
        format!("{:?}", cfg.predict_frag.rt_predictor)
    };
    let fragment_identity = if library_input {
        "imported-library".to_string()
    } else {
        format!("{:?}", cfg.predict_frag.predictor)
    };
    prov.model_identities
        .insert("rt_predictor".into(), rt_identity);
    prov.model_identities
        .insert("fragment_predictor".into(), fragment_identity);
    prov.model_identities
        .insert("rescorer".into(), actual_rescorer_model);
    prov.model_identities.insert(
        "feature_schema_id".into(),
        features::feature_schema_id(&features::active_features_of(cfg, false)),
    );
    prov.model_identities.insert(
        "mbr".into(),
        if second_pass_on && second.is_none() {
            "SecondPass-not-applied".to_string()
        } else {
            format!("{:?}", cfg.mbr.strategy)
        },
    );
    // Recorded in a fixed order. `Manifest` stores them in a BTreeMap, so the serialised
    // order is by logical name and does not depend on this sequence. The last field is the
    // content hash when the producing stage already computed it (rescore and quant for their
    // reports, the by-source split while it wrote its tables); the MBR worker's table is
    // hashed here.
    // (logical name, schema, path, producing stage, content hash when already known)
    type Recorded<'s> = (String, (&'s str, u32), String, &'s str, Option<String>);
    let mut artifacts: Vec<Recorded> = vec![(
        "scored_combined".to_string(),
        artifact::PSMS_SCORED,
        scored_combined.clone(),
        "rescore",
        Some(scored_written.content_hash.clone()),
    )];
    if let Some(sp) = &second {
        artifacts.push((
            "scored_first_pass".to_string(),
            artifact::PSMS_SCORED,
            first_scored.clone(),
            "rescore",
            Some(first_pass_hash),
        ));
        artifacts.push((
            "empirical_library_precursors".to_string(),
            crate::stages::predict_frag::precursors_schema(&sp.library.precursors)?,
            sp.library.precursors.clone(),
            "second-pass",
            None,
        ));
        artifacts.push((
            "empirical_library_fragments".to_string(),
            artifact::FRAGMENT_LIBRARY_FRAGMENTS,
            sp.library.fragments.clone(),
            "second-pass",
            None,
        ));
        // `quant.pattern_source`: the same rows with the library's intensities.
        if let Some(f) = &sp.library.fragments_predicted {
            artifacts.push((
                "empirical_library_fragments_predicted".to_string(),
                artifact::FRAGMENT_LIBRARY_FRAGMENTS,
                f.clone(),
                "second-pass",
                None,
            ));
        }
    }
    if let Some((a, producer)) = &published {
        artifacts.push((
            artifact::PROTEIN_ANNOTATIONS.0.to_string(),
            artifact::PROTEIN_ANNOTATIONS,
            a.clone(),
            *producer,
            None,
        ));
    }
    for (i, name) in names.iter().enumerate() {
        artifacts.push((
            format!("scored[{name}]"),
            artifact::PSMS_SCORED,
            split_paths[i].clone(),
            "split-by-source",
            Some(split_written[i].content_hash.clone()),
        ));
        artifacts.push((
            format!("peptide_quant[{name}]"),
            // The schema quant wrote: v5 under `quant.quant_confidence` with a fitted pattern,
            // v4 under `quant.q1_fragments`, v3 under `mbr.first_pass_flag`, else v2.
            artifact::peptide_quant_v(
                first_pass_counts.is_some(),
                qcfg.q1_fragments,
                qcfg.quant_confidence && has_pattern_fit,
            ),
            peptide_quants[i].clone(),
            "quant",
            quant_written[i]
                .peptide
                .as_ref()
                .map(|w| w.content_hash.clone()),
        ));
        artifacts.push((
            format!("protein_group_quant[{name}]"),
            artifact::PROTEIN_GROUP_QUANT,
            protein_quants[i].clone(),
            "quant",
            quant_written[i]
                .protein
                .as_ref()
                .map(|w| w.content_hash.clone()),
        ));
        // `quant.fragment_detail` only, so every other manifest keeps its entries.
        if let (Some(path), Some(w)) =
            (&quant_fragment_tables[i], &quant_written[i].quant_fragments)
        {
            artifacts.push((
                format!("quant_fragments[{name}]"),
                artifact::QUANT_FRAGMENTS,
                path.clone(),
                "quant",
                Some(w.content_hash.clone()),
            ));
        }
        if let Some((tables, _, written)) = &normalised {
            artifacts.push((
                format!("peptide_quant_normalised[{name}]"),
                written.schemas[i],
                tables[i].clone(),
                "quant-normalise",
                Some(written.tables[i].content_hash.clone()),
            ));
        }
        // The cross-run export of pass 1, written only when the step ran.
        if let Some((_, tables)) = &cross_run {
            artifacts.push((
                format!("fragment_quant[{name}]"),
                artifact::fragment_quant(
                    true,
                    cfg.quant.fragment_selection.uses_pattern_fit()
                        && cfg.quant.fixed_scan_halfwidth > 0,
                ),
                tables[i].0.clone(),
                "quant",
                Some(tables[i].1.content_hash.clone()),
            ));
        }
        // The background-subtracted export the pattern dispersion was fitted on.
        if let Some(tables) = &background_tables {
            artifacts.push((
                format!("fragment_quant_background[{name}]"),
                artifact::fragment_quant(true, true),
                tables[i].0.clone(),
                "quant",
                Some(tables[i].1.content_hash.clone()),
            ));
        }
    }
    for (logical, schema, path, stage, known_hash) in artifacts {
        let rows = mumdia_io::table::nrows(&path)
            .with_context(|| format!("counting rows of {path} for the experiment manifest"))?;
        prov.record(match known_hash {
            Some(hash) => mumdia_io::record_artifact_with_hash(
                &logical, schema, &path, rows, stage, &ch, hash,
            ),
            None => mumdia_io::record_artifact(&logical, schema, &path, rows, stage, &ch)?,
        });
    }
    if let Some((_, shifts, written)) = &normalised {
        prov.record(mumdia_io::record_artifact_with_hash(
            artifact::QUANT_NORMALISATION.0,
            artifact::QUANT_NORMALISATION,
            shifts,
            written.n_shift_rows,
            "quant-normalise",
            &ch,
            written.shifts.content_hash.clone(),
        ));
    }
    prov.record(mumdia_io::record_artifact(
        artifact::LFQ_MAXLFQ.0,
        artifact::LFQ_MAXLFQ,
        &lfq,
        n_lfq,
        "quant-lfq",
        &ch,
    )?);

    // The input hashes started at the top of the experiment.
    input_hashes.record(&mut prov);

    // The resolved configuration itself, not only its hash: a hash identifies a
    // configuration but cannot replay one (docs/29 #15).
    // `output.retain`: what the tier removes, recorded in the manifest before anything goes.
    // `evidence` thins each run's MS2 peak table in place first, and the manifest records it.
    let layout = crate::retain::Layout {
        experiment: true,
        runs: names.iter().cloned().collect(),
        second_pass: second.is_some(),
        inputs: retain_inputs,
    };
    let mut retention = crate::retain::plan(
        std::path::Path::new(p.out_dir),
        cfg.output.retain,
        &layout,
        &crate::retain::hashes_by_rel(
            p.out_dir,
            prov.artifacts
                .values()
                .map(|a| (a.path.as_str(), a.content_hash.as_str())),
        ),
    )?;
    crate::retain::thin(std::path::Path::new(p.out_dir), &layout, &mut retention)?;
    let mut manifest = serde_json::json!({
        "mumdia_version": prov.mumdia_version,
        "git_sha": prov.git_sha,
        "commit_date": prov.commit_date,
        "cli_args": prov.cli_args,
        "config_hash": prov.config_hash,
        "config_json": prov.config_json,
        "model_identities": prov.model_identities,
        "inputs": prov.inputs,
        "inputs_hashed_at": "start",
        "artifacts": prov.artifacts,
        "experiment": manifest,
    });
    if let Some(r) = &retention {
        manifest["retention"] = serde_json::to_value(r)?;
    }
    mumdia_io::json::write_json(&d("experiment_manifest.json"), &manifest)?;
    if let Some(r) = &retention {
        crate::retain::remove(std::path::Path::new(p.out_dir), r)?;
    }
    info!(
        elapsed_ms = t0.elapsed().as_millis(),
        n_runs,
        report_precursors = n_rep_pep,
        report_protein_groups = n_rep_prot,
        "run-experiment: complete"
    );
    // The DeepLC projection cache may have grown during the experiment.
    crate::cache::enforce_for(cfg);
    Ok(())
}

#[cfg(test)]
mod tests;
