//! The chain every ungrouped search runs after its seed: the retention-time library
//! ([`adapt_rt_library`]), then rt-im-train, the optional prescreen, extract, the optional
//! retrace, features and compete.
//!
//! One implementation for every caller. Single-run `run` passes its manifest (so each
//! artifact is recorded) and the MS2 decode its seed lends on; `run-experiment`, the
//! bootstrap pass and the second pass (`run_experiment::finish_run`) pass neither. Before
//! this module the two orchestrators each carried their own copy of the chain, and a stage
//! added to one had to be added to the other by hand.

use anyhow::{bail, Context, Result};
use mumdia_core::config::{Config, MatcherKind, MemoryBudget};
use mumdia_core::manifest::Manifest;
use mumdia_core::schema::artifact;
use mumdia_io::record_artifact;
use tracing::info;

use crate::stages::{
    compete, convert, extract, features, prescreen, retrace, rt_bootstrap, rt_im_train,
};

/// Upper cap on a lent `Ms2Run` footprint (4 GiB) so a single run never holds an unbounded
/// spectrum buffer across `rt-im-train`, `q1cal`, and `extract`.
pub(crate) const LEND_MS2_MAX_BYTES: u64 = 4 << 30;
/// Fallback lending limit (1 GiB) when neither a numeric memory budget nor a host/cgroup
/// memory reading is available.
const LEND_MS2_FALLBACK_BYTES: u64 = 1 << 30;
/// Guard threshold (`CFG-02`) above which an ungrouped run with unbounded RT windows and no
/// library fallback refuses extraction unless explicitly opted in.
const UNBOUNDED_RT_GUARD_PRECURSORS: u64 = 30_000_000;

/// Estimate the resident payload of `Ms2Run` (`peaks * (8 or 10 B) + scans * (20 or 24 B)`)
/// from the Parquet footer alone, without decoding any data pages.
fn estimate_ms2_run_bytes(ms2_path: &str) -> Result<u64> {
    use parquet::file::metadata::{ParquetMetaDataReader, RowGroupMetaData};
    let file = std::fs::File::open(ms2_path).with_context(|| format!("opening {ms2_path}"))?;
    let meta = ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .with_context(|| format!("reading parquet footer {ms2_path}"))?;
    let descr = meta.file_metadata().schema_descr();
    let fields = descr.root_schema().get_fields();
    let mut mz_col = None;
    let mut in_col = None;
    let mut has_im = false;
    for c in 0..descr.num_columns() {
        let name = fields[descr.get_column_root_idx(c)].name();
        if name == "mz" {
            mz_col = Some(c);
        } else if name == "intensity" {
            in_col = Some(c);
        } else if name == "im" {
            has_im = true;
        }
    }
    let (Some(mz_col), Some(in_col)) = (mz_col, in_col) else {
        bail!("spectra_ms2 footer {ms2_path} is missing mz or intensity column");
    };
    let non_null_values = |rg: &RowGroupMetaData, col: usize| -> u64 {
        let cc = rg.column(col);
        let total = cc.num_values().max(0) as u64;
        let nulls = cc
            .statistics()
            .and_then(|s| s.null_count_opt())
            .unwrap_or(0)
            .min(total);
        total.saturating_sub(nulls)
    };
    let mut scans = 0u64;
    let mut peaks = 0u64;
    for g in 0..meta.num_row_groups() {
        let rg = meta.row_group(g);
        scans = scans.saturating_add(rg.num_rows().max(0) as u64);
        peaks = peaks.saturating_add(non_null_values(rg, mz_col).min(non_null_values(rg, in_col)));
    }
    let peak_bytes: u64 = if has_im { 10 } else { 8 };
    let scan_bytes: u64 = if peaks > u32::MAX as u64 { 24 } else { 20 };
    Ok(peaks
        .saturating_mul(peak_bytes)
        .saturating_add(scans.saturating_mul(scan_bytes)))
}

/// Pure lending decision given an optional footer byte estimate, available memory reading,
/// and concurrent chains in flight.
fn should_lend_ms2_with(
    cfg: &Config,
    rt_sidecar: bool,
    est_ms2_bytes: Option<u64>,
    available_bytes: Option<u64>,
    chains: usize,
) -> bool {
    if rt_sidecar || cfg.prescreen.enabled || !matches!(cfg.extract.matcher, MatcherKind::Fragindex)
    {
        return false;
    }
    let Some(est) = est_ms2_bytes else {
        return false;
    };
    let chains = chains.max(1) as u64;
    let per_chain_budget = match cfg.extract.memory_budget_gib {
        MemoryBudget::Gib(v) => {
            let total = if v.is_finite() && v > 0.0 {
                (v * (1u64 << 30) as f64) as u64
            } else {
                0
            };
            Some(total / chains)
        }
        MemoryBudget::Auto | MemoryBudget::Off => available_bytes
            .map(|avail| ((avail as f64) * crate::sched::AUTO_MEMORY_FRACTION) as u64 / chains),
    };
    let limit = per_chain_budget.map_or(LEND_MS2_FALLBACK_BYTES, |b| LEND_MS2_MAX_BYTES.min(b / 4));
    est <= limit
}

/// Whether `search-seed` should retain and lend its flat `Ms2Run` to `q1cal` and `extract`.
/// Short-circuits before opening the Parquet footer when static flags forbid lending.
pub(crate) fn should_lend_ms2(cfg: &Config, ms2_path: &str, rt_sidecar: bool) -> bool {
    if rt_sidecar || cfg.prescreen.enabled || !matches!(cfg.extract.matcher, MatcherKind::Fragindex)
    {
        return false;
    }
    let est = estimate_ms2_run_bytes(ms2_path).ok();
    let available = crate::sched::memory_reading()
        .map(|m| m.available)
        .or_else(crate::memlog::total_memory);
    should_lend_ms2_with(
        cfg,
        rt_sidecar,
        est,
        available,
        crate::sched::chains_in_flight(),
    )
}

/// The inputs of one run's extract-to-compete chain.
pub struct ChainParams<'a> {
    pub cfg: &'a Config,
    pub config_hash: &'a str,
    /// The precursor table the run searches: the base library or its RT-adapted copy.
    pub lib_p: &'a str,
    pub lib_f: &'a str,
    pub converted: &'a convert::ConvertOutputs,
    /// This run's seed (`seed_psms.parquet`); its `.masscal.json` sits beside it.
    pub seed: &'a str,
    pub out_dir: &'a str,
    /// The seed's flat MS2 decode, lent on to q1cal and extract so the run decodes its MS2
    /// once. Owned, so it is freed before prescreen (when enabled) or as soon as extract
    /// returns rather than held through features.
    pub lent_ms2: Option<crate::spectra::Ms2Run>,
    /// The library, when the orchestrator loaded it once for its concurrent runs
    /// (`extract::SharedLibrary`).
    pub library: Option<&'a extract::SharedLibrary>,
    /// Records every artifact of the chain when given.
    pub manifest: Option<&'a mut Manifest>,
    /// Whether this pass may retrace (`retrace.enabled` decides whether it does): on for
    /// `run`, `run-experiment` and the second pass, off for the RT bootstrap pass, which
    /// only collects anchors and would pay retrace's 100-150 s and 36-39 GB per HYE run for
    /// nothing it uses.
    pub retrace: bool,
    /// What only the second pass of match-between-runs sets; `Default` everywhere else.
    pub extras: PassExtras<'a>,
}

/// The settings the second pass of match-between-runs gives a run's chain
/// (`run_experiment::search_second_pass`). The default, which every other caller passes,
/// changes nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassExtras<'a> {
    /// The 1/K0 window floor the caller wrote into `cfg.rt_im_train.im_window_min`, recorded
    /// in `cal.json`. Set on a run with ion mobility only.
    pub im_window_floor: Option<rt_im_train::ImWindowFloor<'a>>,
    /// Traces recorded beyond the RT window for quantification. Set on every second-pass
    /// run, 3D or 4D, under a fixed quant integration window and `extract.emit_rt_window`.
    pub trace_pad: Option<extract::TracePad>,
    /// Pre-existing mass calibration JSON to reuse instead of `{seed}.masscal.json`.
    pub mass_cal: Option<&'a str>,
    /// Pre-fitted first-pass empirical RT curve and apex prior for the second pass.
    pub empirical_rt: Option<&'a crate::stages::second_pass::EmpiricalRunRt>,
    /// Pre-fitted first-pass empirical 1/K0 calibration for the second pass (4D runs).
    pub empirical_im: Option<&'a crate::stages::second_pass::EmpiricalRunIm>,
    /// Omit per-point 1/K0 trace arrays in `extract` and their decode in `features` while
    /// keeping apex 1/K0 in `psms_extracted` and the 6 scalar IM features intact. Defaults to
    /// `false` everywhere except the lightweight RT bootstrap pass.
    pub skip_chrom_im: bool,
    /// Skip writing `run_windows.parquet` when neither manifest nor prescreen nor retrace
    /// needs the file on disk. Defaults to `false`; set by `rt_bootstrap` when
    /// `output.retain != all && !prescreen.enabled`.
    pub elide_run_windows: bool,
    /// Skip BLAKE3 output content hashing on bootstrap scratch tables. Defaults to `false`
    /// everywhere except the RT bootstrap pass.
    pub skip_output_hash: bool,
}

/// The chain's outputs, by path.
pub struct ChainOutputs {
    pub psms_extracted: String,
    pub chromatograms: String,
    pub competed: String,
    /// The fragment mass calibration extract matched with: the seed's, or the bootstrap
    /// search's under `rt_im_train.bootstrap_im_mass_anchors`.
    pub mass_cal: String,
}

/// Record `r` in the manifest when the caller passed one.
fn keep(manifest: &mut Option<&mut Manifest>, r: mumdia_core::manifest::ArtifactRecord) {
    if let Some(m) = manifest.as_deref_mut() {
        m.record(r);
    }
}

/// The DeepLC step that rewrote a run's precursor table ([`adapt_rt_library`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtStep {
    Multihead,
    Finetune,
    /// The base-model re-prediction of an imported library ([`BaseIrt`]).
    Repredict,
}

impl RtStep {
    /// The stage name a manifest records the adapted table under.
    pub fn stage(self) -> &'static str {
        match self {
            RtStep::Multihead => "deeplc-multihead",
            RtStep::Finetune => "deeplc-finetune",
            RtStep::Repredict => "deeplc-repredict",
        }
    }
}

/// An imported library re-predicted with the DeepLC base model, written by the first caller
/// of [`BaseIrt::get`] and reused by every later one, parallel chains included: `run-experiment`
/// makes it once for all its runs.
pub struct BaseIrt {
    path: String,
    made: std::sync::Mutex<BaseIrtState>,
}

/// Where the one re-prediction of a [`BaseIrt`] stands.
enum BaseIrtState {
    NotTried,
    Made,
    /// It failed, with this message. Kept so that the callers queued behind the first one
    /// (every run of an experiment, one at a time under the lock) report it instead of each
    /// starting the same worker again: about 27 minutes apiece on a large library, to fail
    /// the same way.
    Failed(String),
}

impl BaseIrt {
    pub fn new(path: String) -> Self {
        Self {
            path,
            made: std::sync::Mutex::new(BaseIrtState::NotTried),
        }
    }

    /// The re-predicted table, written from `lib_in` on the first call (`threads` torch
    /// threads). Every caller passes the same `lib_in`. A failed first call is the answer
    /// of every later one.
    pub fn get(&self, cfg: &Config, lib_in: &str, threads: usize) -> Result<&str> {
        let mut made = self
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let BaseIrtState::Failed(why) = &*made {
            anyhow::bail!(
                "the DeepLC base-model re-prediction of {lib_in} failed earlier in this run \
                 and is not started again: {why}"
            );
        }
        if matches!(*made, BaseIrtState::NotTried) {
            let python = cfg
                .predict_frag
                .deeplc_python
                .as_deref()
                .expect("a base-model re-prediction implies deeplc_python");
            let script = crate::sidecar::resolve_script(
                &cfg.predict_frag.sidecar_script_dir,
                "deeplc_finetune.py",
            );
            info!(stage = %"deeplc-repredict", "run: stage start");
            if let Err(e) = crate::sidecar::run_deeplc_repredict(
                python,
                &script,
                lib_in,
                &self.path,
                threads,
                cfg.rt_im_train.deeplc_predict_shards,
                crate::cache::projection_dir(cfg).as_ref(),
            ) {
                *made = BaseIrtState::Failed(format!("{e:#}"));
                return Err(e);
            }
            *made = BaseIrtState::Made;
        }
        Ok(&self.path)
    }
}

/// The inputs of one run's retention-time library adaptation ([`adapt_rt_library`]).
pub struct AdaptParams<'a> {
    pub cfg: &'a Config,
    pub config_hash: &'a str,
    /// The precursor table the run was seeded on: the built or imported library, or the
    /// experiment's base-model re-prediction of it.
    pub lib_p_base: &'a str,
    pub lib_f: &'a str,
    pub converted: &'a convert::ConvertOutputs,
    pub seed: &'a str,
    pub out_dir: &'a str,
    /// Heads of the multi-head calibration (`RtImTrainConfig::multihead_heads`), 0 for none.
    pub mh_heads: usize,
    /// An earlier run's adapted library to reuse (`experiment.rt_library_scope`).
    pub shared_rt_lib: Option<&'a str>,
    /// `lib_p_base` carries placeholder iRT the multi-head calibration must replace in full
    /// (`predict_frag.defer_deeplc_to_multihead`).
    pub irt_placeholder: bool,
    /// Torch threads of the DeepLC workers.
    pub threads: usize,
    /// The base-model re-prediction of an imported library; `None` for a FASTA library.
    pub base_irt: Option<&'a BaseIrt>,
}

/// What [`adapt_rt_library`] chose for one run.
pub struct Adapted {
    /// The precursor table the rest of the run reads.
    pub lib: String,
    /// The table this run produced, which the runs after it may reuse.
    pub produced: Option<String>,
    /// Whether the adaptation searched the run in this process (the bootstrap pass of
    /// `rt_bootstrap`: extract, features and compete on the seed-anchored library), so a
    /// memory window around it measured a search of this run.
    pub searched: bool,
    /// The DeepLC step that wrote `lib`; `None` when the run reads `lib_p_base` as it is or
    /// a shared library.
    pub step: Option<RtStep>,
    /// The search anchors the multi-head calibration was refitted on: rows and path.
    pub refit_anchors: Option<(u64, String)>,
}

fn adapt_from_refit_outcome(o: rt_bootstrap::Outcome) -> Adapted {
    let refit_anchors = match (o.anchors, o.anchors_path) {
        (Some(t), Some(path)) => Some((t.rows as u64, path)),
        _ => None,
    };
    let lib = o.library;
    Adapted {
        produced: Some(lib.clone()),
        lib,
        searched: o.search_completed,
        step: Some(RtStep::Multihead),
        refit_anchors,
    }
}

/// Choose the precursor table the rest of an ungrouped run reads: an earlier run's adapted
/// library, this run's multi-head calibration or fine-tune of `lib_p_base`, the base-model
/// re-prediction of an imported library, or `lib_p_base` itself. Under
/// `rt_im_train.multihead_anchors = search`, or `auto` on 1/K0 spectra or a seed short of
/// anchors, the multi-head calibration is refitted on the confident targets of a bootstrap
/// search of this run (`rt_bootstrap::refit`). The one copy for `run` and `run-experiment`.
pub fn adapt_rt_library(p: AdaptParams) -> Result<Adapted> {
    let AdaptParams {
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
        threads,
        base_irt,
    } = p;
    let as_is = |lib: &str, step: Option<RtStep>| Adapted {
        lib: lib.to_string(),
        produced: None,
        searched: false,
        step,
        refit_anchors: None,
    };
    if let Some(shared) = shared_rt_lib {
        // An earlier run adapted the library and `experiment.rt_library_scope` says to reuse
        // it. The fine-tune and the multi-head calibration both hand back a table with
        // rewritten retention times, and this run fits its own LOESS on top either way.
        return Ok(as_is(shared, None));
    }
    // This run adapts the library itself: an earlier invocation's recalibration in its
    // bootstrap directory must not survive a path that takes no bootstrap pass
    // (`rt_bootstrap::recal`); a bootstrap pass writes its own.
    rt_bootstrap::recal::remove_stale(&rt_bootstrap::dir(out));
    let python = || {
        cfg.predict_frag
            .deeplc_python
            .as_deref()
            .expect("a DeepLC step implies deeplc_python")
    };
    let script = || {
        crate::sidecar::resolve_script(&cfg.predict_frag.sidecar_script_dir, "deeplc_finetune.py")
    };
    // The anchor cut of the multi-head calibration and the fine-tune: `q_train`, relaxed
    // through `anchor_q_ladder` on a seed short of anchors (`rt_im_train::plan_anchors`).
    // Still short at the last rung, the multi-head calibration is skipped rather than handed
    // an empty reference.
    let plan = if mh_heads > 0 || cfg.rt_im_train.finetune_deeplc {
        Some(rt_im_train::plan_anchors(seed, &cfg.rt_im_train)?)
    } else {
        None
    };
    let skipped = plan.is_some_and(|a| mh_heads > 0 && !a.sufficient);
    if let Some(a) = plan.filter(|_| skipped && irt_placeholder) {
        bail!(
            "the library carries placeholder retention times for the multi-head calibration \
             to replace, but the seed search of {out} found only {} target anchors (need {}) \
             even at q {}; re-run without predict_frag.defer_deeplc_to_multihead",
            a.n_anchors,
            cfg.rt_im_train.min_seed_for_calibration,
            a.q_train
        );
    }
    if let Some(plan) = plan.filter(|_| mh_heads > 0 && !skipped) {
        // Under `multihead_anchors = search`, or `auto` on a seed short of anchors, the
        // seed-anchored fit goes to `rt_bootstrap/` and the refitted library takes the usual
        // name; otherwise this is the usual name.
        let has_im = crate::instrument::spectra_has_im(&co.ms2);
        let search = rt_bootstrap::decide(cfg, mh_heads, &plan, has_im, out);
        let seed_lib = rt_bootstrap::seed_library_path(search, out);
        info!(stage = %"deeplc-multihead", "run: stage start");
        crate::sidecar::run_deeplc_multihead(
            python(),
            &script(),
            lib_p_base,
            seed,
            &seed_lib,
            mh_heads,
            // Ridge when a bootstrap search follows: on 65 to 83 seed anchors the search on
            // the latent calibration found no peptide at 1% and the refit never ran.
            search,
            plan.q_train,
            cfg.rt_im_train.window_holdout_frac,
            threads,
            cfg.rt_im_train.deeplc_predict_shards,
            crate::cache::projection_dir(cfg).as_ref(),
        )?;
        if irt_placeholder {
            crate::sidecar::require_every_row_repredicted(&seed_lib)?;
        }
        let adapted = if search {
            info!(stage = %"rt-bootstrap", "run: stage start");
            let o = rt_bootstrap::refit(&rt_bootstrap::Refit {
                cfg,
                config_hash: ch,
                converted: co,
                lib_p_base,
                lib_f,
                seed,
                out,
                seed_library: &seed_lib,
                mh_heads,
                threads,
                irt_placeholder,
                seed_anchors: plan.n_anchors,
            })?;
            adapt_from_refit_outcome(o)
        } else {
            Adapted {
                produced: Some(seed_lib.clone()),
                lib: seed_lib,
                searched: false,
                step: Some(RtStep::Multihead),
                refit_anchors: None,
            }
        };
        rt_bootstrap::record_auto(cfg, &plan, has_im, search, &adapted.lib);
        return Ok(adapted);
    }
    if let Some(plan) = plan.filter(|_| cfg.rt_im_train.finetune_deeplc) {
        let lib = format!("{out}/fragment_library_precursors_ft.parquet");
        info!(stage = %"deeplc-finetune", "run: stage start");
        crate::sidecar::run_deeplc_finetune(
            python(),
            &script(),
            lib_p_base,
            seed,
            &lib,
            cfg.rt_im_train.finetune_epochs,
            cfg.rt_im_train.finetune_patience,
            plan.q_train,
            cfg.rt_im_train.finetune_batch,
            // Held-out window sizing: the fine-tune must exclude the peptides rt-im-train
            // later scores as held-out, else adapter memorization leaks into the "held-out"
            // residuals and the window shrinks back toward in-sample optimism.
            cfg.rt_im_train.window_holdout_frac,
            cfg.rng_seed,
            threads,
            cfg.rt_im_train.deeplc_predict_shards,
        )?;
        return Ok(Adapted {
            produced: Some(lib.clone()),
            lib,
            searched: false,
            step: Some(RtStep::Finetune),
            refit_anchors: None,
        });
    }
    // An imported library takes the base-model retention times when `library_irt` asks for
    // them without a multi-head calibration, and when the calibration was skipped for want
    // of anchors, unless `library_irt = library` keeps the imported ones.
    let has_deeplc = cfg.predict_frag.deeplc_python.is_some();
    let base = (skipped && cfg.deeplc_rt_source(true, has_deeplc))
        || cfg.rt_im_train.repredicts_library_irt(true, has_deeplc);
    if let Some(b) = base_irt.filter(|_| base) {
        return Ok(as_is(
            b.get(cfg, lib_p_base, threads)?,
            Some(RtStep::Repredict),
        ));
    }
    // An imported library read with the retention times it came with: say so when they do
    // not tell its modforms apart.
    if base_irt.is_some() {
        crate::stages::rt_health::warn_collapsed_modform_irt(lib_p_base);
    }
    Ok(as_is(lib_p_base, None))
}

/// Run rt-im-train, the optional prescreen, extract, features and compete for one run.
pub fn extract_to_compete(p: ChainParams) -> Result<ChainOutputs> {
    let ChainParams {
        cfg,
        config_hash: ch,
        lib_p,
        lib_f,
        converted: co,
        seed,
        out_dir,
        mut lent_ms2,
        library,
        mut manifest,
        retrace: retrace_allowed,
        extras,
    } = p;
    let d = |name: &str| format!("{out_dir}/{name}");

    // The anchor cut every anchor consumer uses: `q_train`, relaxed through
    // `anchor_q_ladder` on a seed short of anchors (`rt_im_train::plan_anchors`).
    // Skip on 3D empirical Pass-2 runs, where RT calibration uses first-pass rescored anchors.
    let has_im = crate::instrument::spectra_has_im(&co.ms2);
    let plan = if extras.empirical_rt.is_some() && (!has_im || extras.empirical_im.is_some()) {
        None
    } else {
        Some(rt_im_train::plan_anchors(seed, &cfg.rt_im_train)?)
    };
    let mut rt_cfg = match &plan {
        Some(pl) => rt_im_train::with_anchor_cut(&cfg.rt_im_train, pl),
        None => cfg.rt_im_train.clone(),
    };
    // `bootstrap_im_mass_anchors`: on a run that took the bootstrap pass, its search's PSMs
    // replace the seed's for the 1/K0 calibration and the fragment mass calibration. `None`
    // without 1/K0, so a 3D run is unchanged.
    // Only this invocation's bootstrap pass counts (`recal::bootstrapped_here`): a record an
    // earlier invocation left in the directory is never this run's.
    let recal = rt_bootstrap::recalibration(
        cfg,
        out_dir,
        seed,
        has_im,
        rt_bootstrap::recal::bootstrapped_here(out_dir),
    );
    // Its 1/K0 window is floored at the bootstrap pass's calibrated one, as the second pass
    // floors at the first pass's: that window bounded the 1/K0 the search could observe.
    let mut im_window_floor = extras.im_window_floor;
    if let Some((w, source)) = recal
        .as_ref()
        .and_then(|r| r.w_im_floor.as_ref())
        .filter(|_| im_window_floor.is_none())
    {
        let configured = rt_cfg.im_window_min;
        rt_cfg.im_window_min = configured.max(*w);
        im_window_floor = Some(rt_im_train::ImWindowFloor {
            configured,
            first_pass_w_im: *w,
            source,
            fragment_width: false,
        });
    }
    // Under `retrace.enabled`, extract writes its centroid traces aside, with their
    // per-point 1/K0, and retrace writes `chromatograms.parquet` from the raw events, so
    // every later stage reads the usual path. Evaluated before `rt-im-train` so
    // `run_windows.parquet` can be elided safely when nothing on disk needs it.
    let raw = retrace::raw_if_enabled(cfg, retrace_allowed, &co.ms2)?;
    let write_windows_file = !((cfg.output.retain == mumdia_core::config::Retain::Results
        || extras.elide_run_windows)
        && manifest.is_none()
        && !cfg.prescreen.enabled
        && raw.is_none());
    let windows = d("run_windows.parquet");
    info!(stage = %"rt-im-train", "run: stage start");
    // In memory as well as on disk: extract reads the same library, so it takes the fitted
    // windows as they are instead of decoding the table written here
    // (`rt_im_train::RtWindows`). The file stays the artifact unless elided.
    let rt_params = rt_im_train::RtImTrainParams {
        precursor_span: None,
        anchor_irt_from_seed: false,
        seed_psms: seed,
        library_precursors: lib_p,
        out_windows: &windows,
        out_cal: &d("cal.json"),
        cfg: &rt_cfg,
        config_hash: ch,
        im_window_floor,
        // The bootstrap search's PSMs at `q_train`; else the seed's cut, or under
        // `relax_im_mass_anchors` the relaxed anchor cut (`rt_im_train::im_anchor_q`).
        im_anchor_q: match (&recal, &plan) {
            (Some(_), _) => Some(cfg.rt_im_train.q_train),
            (None, Some(pl)) => {
                rt_im_train::im_anchor_q(&cfg.rt_im_train, pl, cfg.search_seed.fdr_seed)
            }
            (None, None) => Some(cfg.search_seed.fdr_seed),
        },
        im_psms: recal.as_ref().map(|r| r.psms.as_str()),
    };
    let (w, fitted_windows) = if extras.empirical_rt.is_some() || extras.empirical_im.is_some() {
        rt_im_train::run_in_memory_with_empirical(
            rt_params,
            extras.empirical_rt,
            extras.empirical_im,
        )?
    } else {
        rt_im_train::run_in_memory_with(
            rt_params,
            rt_im_train::WindowWriteOpts {
                hash_output: !extras.skip_output_hash,
                write_file: write_windows_file,
            },
        )?
    };
    if w.rows > UNBOUNDED_RT_GUARD_PRECURSORS
        && !cfg.groups.allow_unbounded_rt
        && cfg.rt_im_train.fallback_windows != mumdia_core::config::FallbackWindows::Unbounded
        && fitted_windows
            .as_ref()
            .is_some_and(|fw| !fw.library_fallback && fw.all_rt_lo_neg_inf())
    {
        bail!(
            "refusing unbounded RT extraction on {} precursors in {out_dir} \
             (exceeds guard threshold {UNBOUNDED_RT_GUARD_PRECURSORS}): rt-im-train produced \
             unbounded RT windows (-inf..+inf) without a library fallback; either provide a \
             usable RT calibration or explicitly opt in with groups.allow_unbounded_rt = true \
             or rt_im_train.fallback_windows = \"unbounded\"",
            w.rows
        );
    }
    keep(
        &mut manifest,
        w.record(
            artifact::RUN_WINDOWS.0,
            artifact::run_windows(rt_cfg.run_windows_f32),
            &windows,
            "rt-im-train",
            ch,
        ),
    );
    // A run left without a calibration is extracted over the whole gradient; say so now,
    // with the causes the library points to, rather than only in the end summary.
    crate::stages::rt_health::warn_after_fit(&d("cal.json"), out_dir, lib_f);
    // The Q1 calibration of a scanning-quadrupole run (`rt_im_train.q1_calibrate`), added to
    // the `cal.json` just written. Like retrace, the RT bootstrap pass, which only collects
    // anchors, skips it, unless that pass's extract decides per fragment
    // (`extract.q1_fragments`), which reads the calibration and the tolerances it learns.
    if let Some(mc) = extras.mass_cal {
        info!(run_out = out_dir, mass_cal = %mc, "chain: reusing provided mass calibration");
    }
    let q1_dec = cfg.features.q1_deconvolved.on();
    if cfg.rt_im_train.q1_calibrate.on()
        && (retrace_allowed || cfg.extract.q1_fragments.on() || q1_dec)
    {
        info!(stage = %"q1-calibrate", "run: stage start");
        let mass_cal = extras
            .mass_cal
            .map(str::to_string)
            .unwrap_or_else(|| format!("{seed}.masscal.json"));
        crate::stages::q1cal::run_with_lent_ms2_run(
            crate::stages::q1cal::Q1CalParams {
                seed_psms: seed,
                ms2: &co.ms2,
                library_fragments: lib_f,
                mass_cal: Some(&mass_cal),
                q_max: rt_cfg.q_train,
                frag_tol_fallback_ppm: cfg.extract.frag_tol_ppm,
                out_cal: &d("cal.json"),
                fragment_decision: cfg.extract.q1_fragments.on(),
                deconvolution: q1_dec,
            },
            lent_ms2.as_ref().filter(|r| !r.is_empty()),
        )?;
    }

    if cfg.prescreen.enabled {
        lent_ms2 = None;
    }
    let survivors = prescreen::run_if_enabled(cfg, ch, &co.ms2, lib_p, &windows, out_dir)?;
    // Counted and hashed only when there is a manifest to record them in.
    if let (Some(s), Some(m)) = (&survivors, manifest.as_deref_mut()) {
        m.record(record_artifact(
            "prescreen_survivors",
            artifact::PRESCAN_SURVIVORS,
            s,
            mumdia_io::table::nrows(s)?,
            "prescreen",
            ch,
        )?);
    }

    let psms = d("psms_extracted.parquet");
    let chrom = d("chromatograms.parquet");
    // The caller's override when provided, else the bootstrap search's mass calibration, else
    // the seed's.
    let mass_cal = extras
        .mass_cal
        .map(str::to_string)
        .or_else(|| recal.as_ref().and_then(|r| r.mass_cal.clone()))
        .unwrap_or_else(|| format!("{seed}.masscal.json"));
    let chrom_extract = if raw.is_some() {
        d(retrace::CENTROID_NAME)
    } else {
        chrom.clone()
    };
    info!(stage = %"extract", "run: stage start");
    // Decode `spectra_ms1.parquet` at most once per chain regardless of whether `lent_ms2`
    // is present. Drop the retained `Ms1Run` on `Bucketed` without a `SharedLibrary` so it
    // does not overlap `Bucketed`'s library-load peak.
    let (mut ext_cfg, lent_ms1) = crate::stages::ms1cal::extract_cfg_with_run(
        &cfg.extract,
        seed,
        &co.ms1,
        cfg.rt_im_train.q_train,
    )?;
    let lent_ms1: Option<crate::spectra::Ms1Run> = lent_ms1
        .filter(|_| matches!(cfg.extract.matcher, MatcherKind::Fragindex) || library.is_some());
    // Second-pass empirical RT targeting: tight Gaussian apex prior (e.g. 2*sigma_mad) and
    // relaxed count tolerance inside the tail-preserving hard window.
    if let Some(emp) = extras.empirical_rt {
        if emp.summary.apex_rt_prior_s > 0.0 {
            ext_cfg.apex_rt_prior_s = emp.summary.apex_rt_prior_s;
            ext_cfg.empirical_rt_prior = true;
            if let Some(tol) = emp.summary.apex_count_tol {
                ext_cfg.apex_count_tol = tol;
            }
        }
    }
    // The ZT Scan keys: the per-fragment Q1 decision and the Q1-deconvolved evidence read the
    // calibration just written to cal.json.
    crate::stages::q1frag::configure_extract(cfg, Some(&d("cal.json")), &mut ext_cfg)?;
    // The RT bootstrap pass (`retrace = false`) never runs `retrace.repick` and deletes any
    // `.peaks.parquet` sidecar on drop (`rt_bootstrap::WideTables`). Keep `retain_top_peaks`
    // at `promote_top_peaks.max(1)` there so diaPASEF's `retain_top_peaks = 5` does not
    // enumerate unused peaks and write a multi-GB sidecar only to unlink it.
    if !retrace_allowed {
        ext_cfg.retain_top_peaks = ext_cfg.promote_top_peaks.max(1);
    }
    let (wpsm, wchr) = extract::run_with_runs_and_hash(
        extract::ExtractParams {
            precursor_span: None,
            fragment_offset: None,
            sibling_bands: 1,
            rt_windows: fitted_windows,
            scans: None,
            ms2: &co.ms2,
            library_precursors: lib_p,
            library_fragments: lib_f,
            run_windows: &windows,
            ms1: Some(&co.ms1),
            mass_cal: Some(&mass_cal),
            out_psms: &psms,
            out_chrom: &chrom_extract,
            restrict_candidates: survivors.as_deref(),
            cfg: &ext_cfg,
            config_hash: ch,
            // The per-point 1/K0 of the traces, for the ion-mobility feature family and for
            // retrace. The callers resolved `features.im_features` once for the run or the
            // experiment (`Config::resolve_im_features`); the spectra's own record answers an
            // unresolved `auto`.
            chrom_im: !extras.skip_chrom_im
                && (raw.is_some()
                    || cfg
                        .features
                        .im_features
                        .on(crate::instrument::spectra_has_im(&co.ms2))),
            trace_pad: extras.trace_pad,
            // Retrace reads only the axis and keys of the rows it rebuilds, so extract writes
            // those as zeros (`retrace::Skeleton`).
            retrace_skeleton: raw.as_ref().map(|_| retrace::Skeleton {
                ms1: cfg.retrace.ms1,
            }),
            library,
        },
        extract::SharedRuns {
            ms2: lent_ms2.as_ref().filter(|r| !r.is_empty()),
            ms1: lent_ms1.as_ref().filter(|r| !r.is_empty()),
        },
        !extras.skip_output_hash,
    )?;
    drop(lent_ms2);
    drop(lent_ms1);
    // The rebuilt chromatograms and the patched psms_extracted, when retrace runs; the
    // centroid table is deleted once it is read.
    let repick_rt_prior_sigma = if ext_cfg.empirical_rt_prior {
        ext_cfg.apex_rt_prior_s
    } else {
        0.0
    };
    let repick_im_prior_sigma = extras
        .empirical_im
        .map_or(0.0, |ei| (2.0 * ei.sigma_mad_im).clamp(0.005, 0.015));
    let retraced = retrace::run_if_enabled(
        raw.as_deref(),
        cfg,
        &ext_cfg,
        ch,
        retrace::ChainFiles {
            centroid: &chrom_extract,
            psms_extracted: &psms,
            run_windows: &windows,
            library_precursors: lib_p,
            mass_cal: &mass_cal,
            out: &chrom,
            repick_rt_prior_sigma,
            repick_im_prior_sigma,
        },
    )?;
    // `output.retain = results` keeps no run_windows in any outcome, and nothing after
    // retrace reads it (extract took the fitted windows in memory), so it goes now rather
    // than at the end of the run: on a large library it is the widest table of the run.
    if cfg.output.retain == mumdia_core::config::Retain::Results {
        crate::retain::remove_early(
            &windows,
            crate::retain::Class::Viewer,
            "run_windows after extract",
        );
    }
    // Each table is recorded once, as the later stages read it.
    let (wpsm, wchr, chrom_stage) = match retraced {
        Some(r) => (r.psms_extracted, r.chromatograms, "retrace"),
        None => (wpsm, wchr, "extract"),
    };
    keep(
        &mut manifest,
        wpsm.record(
            artifact::PSMS_EXTRACTED.0,
            // The version extract wrote (v4 on spectra with 1/K0), read from the table.
            extract::psms_schema(&psms)?,
            &psms,
            "extract",
            ch,
        ),
    );
    keep(
        &mut manifest,
        wchr.record(
            artifact::CHROMATOGRAMS.0,
            // The layout and the 1/K0 list the table holds, read from the table.
            crate::chromatograms::recorded_schema(&chrom)?,
            &chrom,
            chrom_stage,
            ch,
        ),
    );

    // `extract.q1_traces`: the cycle-trace table beside the chromatograms, when this extract
    // wrote one (a table an earlier run left in the directory is not this run's).
    if ext_cfg.q1_traces.on() {
        if let Some(r) = extract::q1_trace_record(&chrom, ch)? {
            keep(&mut manifest, r);
        }
    }

    let feats = d("features.parquet");
    info!(stage = %"features", "run: stage start");
    let wf = features::run_with_hash(
        features::FeaturesParams {
            psms: &psms,
            chromatograms: &chrom,
            seed: Some(seed),
            out: &feats,
            out_pin: &d("run.pin"),
            cfg: &cfg.features,
            // The tolerances extract decided with, for `features.q1_consistency`.
            q1_tolerances: ext_cfg.q1_model.as_ref().map(|m| m.tolerances),
        },
        !extras.skip_output_hash,
    )?;
    keep(
        &mut manifest,
        wf.record(
            artifact::FEATURES.0,
            artifact::FEATURES,
            &feats,
            "features",
            ch,
        ),
    );

    let competed = d("psms_competed.parquet");
    info!(stage = %"compete", "run: stage start");
    let w = compete::run_with_hash(
        compete::CompeteParams {
            features: &feats,
            out: &competed,
            cfg: &cfg.compete,
            features_hash: (!extras.skip_output_hash).then_some(wf.content_hash.as_str()),
        },
        !extras.skip_output_hash,
    )?;
    keep(
        &mut manifest,
        w.record(
            artifact::PSMS_COMPETED.0,
            artifact::PSMS_COMPETED,
            &competed,
            "compete",
            ch,
        ),
    );

    Ok(ChainOutputs {
        mass_cal,
        psms_extracted: psms,
        chromatograms: chrom,
        competed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_core::config::{Ms1Calibrate, ZtSwitch};
    use mumdia_io::table::{write_table, Col};

    struct ScratchDir(std::path::PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("mumdia_chain_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().to_string()
        }

        fn subdir(&self, name: &str) -> String {
            let p = self.0.join(name);
            std::fs::create_dir_all(&p).unwrap();
            p.to_string_lossy().to_string()
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn convert_outputs(scratch: &ScratchDir, ms1: String, ms2: String) -> convert::ConvertOutputs {
        convert::ConvertOutputs {
            ms1,
            ms2,
            isolation_windows: scratch.path("isolation_windows.parquet"),
            ms2_to_ms1: scratch.path("ms2_to_ms1.parquet"),
            hashes: convert::ConvertHashes {
                ms1: String::new(),
                ms2: String::new(),
                isolation_windows: String::new(),
                ms2_to_ms1: String::new(),
            },
            schemas: convert::ConvertSchemas::for_source(false),
        }
    }

    fn assert_chain_outputs_identical(a_dir: &str, b_dir: &str, tag: &str) {
        let names = [
            "cal.json",
            "run_windows.parquet",
            "psms_extracted.parquet",
            "chromatograms.parquet",
            "features.parquet",
            "psms_competed.parquet",
        ];
        for name in names {
            let a = std::fs::read(format!("{a_dir}/{name}"))
                .unwrap_or_else(|e| panic!("{tag}: read {a_dir}/{name}: {e}"));
            let b = std::fs::read(format!("{b_dir}/{name}"))
                .unwrap_or_else(|e| panic!("{tag}: read {b_dir}/{name}: {e}"));
            assert_eq!(a, b, "{tag}: {name} differs between None and lent Ms2Run");
        }
    }

    #[test]
    fn adapt_from_refit_outcome_propagates_search_completed() {
        let anchors = Some(rt_bootstrap::AnchorTable {
            rows: 42,
            base_peptides: 40,
        });
        let a = adapt_from_refit_outcome(rt_bootstrap::Outcome {
            library: "lib.parquet".to_string(),
            anchors,
            anchors_path: Some("anchors.parquet".to_string()),
            search_completed: false,
        });
        assert!(!a.searched);
        assert_eq!(a.produced.as_deref(), Some("lib.parquet"));
        assert_eq!(a.lib, "lib.parquet");
        assert_eq!(a.step, Some(RtStep::Multihead));
        assert_eq!(a.refit_anchors, Some((42, "anchors.parquet".to_string())));

        let b = adapt_from_refit_outcome(rt_bootstrap::Outcome {
            library: "lib.parquet".to_string(),
            anchors,
            anchors_path: None,
            search_completed: true,
        });
        assert!(b.searched);
        assert_eq!(b.refit_anchors, None);

        let c = adapt_from_refit_outcome(rt_bootstrap::Outcome {
            library: "lib.parquet".to_string(),
            anchors: None,
            anchors_path: Some("anchors.parquet".to_string()),
            search_completed: true,
        });
        assert!(c.searched);
        assert_eq!(c.refit_anchors, None);

        let d = adapt_from_refit_outcome(rt_bootstrap::Outcome {
            library: "lib.parquet".to_string(),
            anchors: None,
            anchors_path: None,
            search_completed: true,
        });
        assert!(d.searched);
        assert_eq!(d.refit_anchors, None);
    }

    #[test]
    fn should_lend_ms2_respects_sidecar_prescreen_matcher_budget_and_cap() {
        let scratch = ScratchDir::new("should_lend");
        let ms2_3d = scratch.path("ms2_3d.parquet");
        let ms2_4d = scratch.path("ms2_4d.parquet");
        let base_cols = |with_im: bool| {
            let mut cols = vec![
                Col::U32("scan_index".into(), vec![0, 1, 2]),
                Col::F64("rt_seconds".into(), vec![1.0, 2.0, 3.0]),
                Col::F64("window_lower".into(), vec![400.0; 3]),
                Col::F64("window_upper".into(), vec![600.0; 3]),
                Col::F64("window_target".into(), vec![500.0; 3]),
                Col::LargeListF32(
                    "mz".into(),
                    vec![
                        vec![100.0, 200.0],
                        vec![100.0, 200.0, 300.0],
                        vec![100.0, 200.0, 300.0, 400.0, 500.0],
                    ],
                ),
                Col::LargeListF32(
                    "intensity".into(),
                    vec![vec![1.0; 2], vec![1.0; 3], vec![1.0; 5]],
                ),
            ];
            if with_im {
                cols.push(Col::LargeListF32(
                    "im".into(),
                    vec![vec![0.8; 2], vec![0.8; 3], vec![0.8; 5]],
                ));
            }
            cols
        };
        write_table(&ms2_3d, base_cols(false)).unwrap();
        write_table(&ms2_4d, base_cols(true)).unwrap();
        assert_eq!(estimate_ms2_run_bytes(&ms2_3d).unwrap(), 10 * 8 + 3 * 20);
        assert_eq!(estimate_ms2_run_bytes(&ms2_4d).unwrap(), 10 * 10 + 3 * 20);

        let missing = scratch.path("does_not_exist.parquet");
        assert!(estimate_ms2_run_bytes(&missing).is_err());

        let mut cfg = Config::default();
        cfg.extract.matcher = MatcherKind::Fragindex;
        cfg.prescreen.enabled = false;
        assert!(!should_lend_ms2(&cfg, &missing, false));
        assert!(!should_lend_ms2(&cfg, &ms2_3d, true));

        cfg.prescreen.enabled = true;
        assert!(!should_lend_ms2(&cfg, &missing, false));
        assert!(!should_lend_ms2_with(
            &cfg,
            false,
            Some(1),
            Some(64 << 30),
            1
        ));
        cfg.prescreen.enabled = false;

        cfg.extract.matcher = MatcherKind::Bucketed;
        assert!(!should_lend_ms2(&cfg, &missing, false));
        assert!(!should_lend_ms2_with(
            &cfg,
            false,
            Some(1),
            Some(64 << 30),
            1
        ));
        cfg.extract.matcher = MatcherKind::Fragindex;

        assert!(!should_lend_ms2_with(&cfg, false, None, Some(64 << 30), 1));
        assert!(!should_lend_ms2_with(
            &cfg,
            true,
            Some(1),
            Some(64 << 30),
            1
        ));

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            cfg.extract.memory_budget_gib = MemoryBudget::Gib(bad);
            assert!(!should_lend_ms2_with(
                &cfg,
                false,
                Some(1),
                Some(64 << 30),
                1
            ));
        }

        cfg.extract.memory_budget_gib = MemoryBudget::Gib(8.0);
        assert!(should_lend_ms2_with(&cfg, false, Some(2 << 30), None, 1));
        assert!(!should_lend_ms2_with(
            &cfg,
            false,
            Some((2 << 30) + 1),
            None,
            1
        ));
        assert!(should_lend_ms2_with(&cfg, false, Some(2 << 30), None, 0));
        assert!(should_lend_ms2_with(&cfg, false, Some(1 << 30), None, 2));
        assert!(!should_lend_ms2_with(
            &cfg,
            false,
            Some((1 << 30) + 1),
            None,
            2
        ));

        cfg.extract.memory_budget_gib = MemoryBudget::Gib(64.0);
        assert!(should_lend_ms2_with(
            &cfg,
            false,
            Some(LEND_MS2_MAX_BYTES),
            None,
            1
        ));
        assert!(!should_lend_ms2_with(
            &cfg,
            false,
            Some(LEND_MS2_MAX_BYTES + 1),
            None,
            1
        ));

        let avail = 16u64 << 30;
        let auto_limit_1 = ((avail as f64) * crate::sched::AUTO_MEMORY_FRACTION) as u64 / 4;
        let auto_limit_2 = (((avail as f64) * crate::sched::AUTO_MEMORY_FRACTION) as u64 / 2) / 4;
        for budget in [MemoryBudget::Auto, MemoryBudget::Off] {
            cfg.extract.memory_budget_gib = budget;
            assert!(should_lend_ms2_with(
                &cfg,
                false,
                Some(auto_limit_1),
                Some(avail),
                1
            ));
            assert!(!should_lend_ms2_with(
                &cfg,
                false,
                Some(auto_limit_1 + 1),
                Some(avail),
                1
            ));
            assert!(should_lend_ms2_with(
                &cfg,
                false,
                Some(auto_limit_2),
                Some(avail),
                2
            ));
            assert!(!should_lend_ms2_with(
                &cfg,
                false,
                Some(auto_limit_2 + 1),
                Some(avail),
                2
            ));
            assert!(should_lend_ms2_with(
                &cfg,
                false,
                Some(LEND_MS2_FALLBACK_BYTES),
                None,
                1
            ));
            assert!(!should_lend_ms2_with(
                &cfg,
                false,
                Some(LEND_MS2_FALLBACK_BYTES + 1),
                None,
                1
            ));
        }
    }

    #[test]
    fn extract_to_compete_reuses_lent_ms2_and_single_ms1_bit_identically() {
        let scratch = ScratchDir::new("extract_reuse");
        let aa = b"ACDEFGHKMNPQRSTVWY";

        // 1. 3D DIA: Ms1Calibrate::Off vs Offset, each with lent_ms2 = None vs Some(Ms2Run).
        {
            const N_3D: usize = 40;
            const N_SCANS_3D: usize = 48;
            const MS1_SHIFT_PPM: f64 = 2.5;
            let ms1 = scratch.path("d3_ms1.parquet");
            let ms2 = scratch.path("d3_ms2.parquet");
            let seed = scratch.path("d3_seed.parquet");
            let prec = scratch.path("d3_prec.parquet");
            let frags = scratch.path("d3_frags.parquet");

            let prec_mz: Vec<f64> = (0..N_3D).map(|i| 450.0 + i as f64 * 1.2).collect();
            let target_rt = |i: usize| 4.0 + i as f64;
            let frag_mz = |i: usize, f: usize| 200.0 + i as f64 * 3.1 + f as f64 * 0.7;

            let mut ms2_mzs = Vec::with_capacity(N_SCANS_3D);
            let mut ms2_ints = Vec::with_capacity(N_SCANS_3D);
            let mut ms1_mzs = Vec::with_capacity(N_SCANS_3D);
            let mut ms1_ints = Vec::with_capacity(N_SCANS_3D);
            for s in 0..N_SCANS_3D {
                let rt = s as f64;
                let mut p2: Vec<(f32, f32)> = Vec::new();
                let mut p1: Vec<(f32, f32)> = Vec::new();
                for (i, &pm) in prec_mz.iter().enumerate() {
                    let el = 1000.0 * (-((rt - target_rt(i)) / 1.5).powi(2)).exp();
                    if el > 1.0 {
                        p1.push(((pm * (1.0 + MS1_SHIFT_PPM * 1e-6)) as f32, el as f32));
                        for f in 0..4 {
                            p2.push((frag_mz(i, f) as f32, (el * (1.0 - 0.1 * f as f64)) as f32));
                        }
                    }
                }
                p1.sort_by(|a, b| a.0.total_cmp(&b.0));
                p2.sort_by(|a, b| a.0.total_cmp(&b.0));
                ms1_mzs.push(p1.iter().map(|p| p.0).collect());
                ms1_ints.push(p1.iter().map(|p| p.1).collect());
                ms2_mzs.push(p2.iter().map(|p| p.0).collect());
                ms2_ints.push(p2.iter().map(|p| p.1).collect());
            }
            write_table(
                &ms1,
                vec![
                    Col::U32("scan_index".into(), (0..N_SCANS_3D as u32).collect()),
                    Col::F64(
                        "rt_seconds".into(),
                        (0..N_SCANS_3D).map(|s| s as f64).collect(),
                    ),
                    Col::LargeListF32("mz".into(), ms1_mzs),
                    Col::LargeListF32("intensity".into(), ms1_ints),
                ],
            )
            .unwrap();
            write_table(
                &ms2,
                vec![
                    Col::U32("scan_index".into(), (0..N_SCANS_3D as u32).collect()),
                    Col::F64(
                        "rt_seconds".into(),
                        (0..N_SCANS_3D).map(|s| s as f64).collect(),
                    ),
                    Col::F64("window_target".into(), vec![500.0; N_SCANS_3D]),
                    Col::F64("window_lower".into(), vec![400.0; N_SCANS_3D]),
                    Col::F64("window_upper".into(), vec![600.0; N_SCANS_3D]),
                    Col::LargeListF32("mz".into(), ms2_mzs),
                    Col::LargeListF32("intensity".into(), ms2_ints),
                ],
            )
            .unwrap();
            write_table(
                &seed,
                vec![
                    Col::U32("candidate_id".into(), (0..N_3D as u32).collect()),
                    Col::U32("base_peptide_id".into(), (0..N_3D as u32).collect()),
                    Col::Str("label".into(), vec!["target".to_string(); N_3D]),
                    Col::F64("spectrum_q".into(), vec![0.001; N_3D]),
                    Col::F64("precursor_mz".into(), prec_mz.clone()),
                    Col::I32("charge".into(), vec![2; N_3D]),
                    Col::F64("observed_rt".into(), (0..N_3D).map(target_rt).collect()),
                    Col::U32(
                        "scan_index".into(),
                        (0..N_3D).map(|i| target_rt(i) as u32).collect(),
                    ),
                    Col::F64("score".into(), vec![1.0; N_3D]),
                ],
            )
            .unwrap();

            let n = 2 * N_3D;
            let ids: Vec<u32> = (0..n as u32).collect();
            let pep: Vec<String> = (0..n)
                .map(|k| {
                    let i = k % N_3D;
                    let (a, b) = (
                        aa[i / aa.len() % aa.len()] as char,
                        aa[i % aa.len()] as char,
                    );
                    if k < N_3D {
                        format!("PEPT{a}{b}K")
                    } else {
                        format!("{b}{a}PEPTK")
                    }
                })
                .collect();
            let mut all_mz = prec_mz.clone();
            all_mz.extend((0..N_3D).map(|i| 510.0 + i as f64 * 1.2));
            let all_irt: Vec<f32> = (0..n).map(|k| target_rt(k % N_3D) as f32).collect();
            write_table(
                &prec,
                vec![
                    Col::U32("candidate_id".into(), ids.clone()),
                    Col::U32("peptidoform_id".into(), ids.clone()),
                    Col::U32(
                        "base_peptide_id".into(),
                        ids.iter().map(|&k| k % N_3D as u32).collect(),
                    ),
                    Col::Str("peptidoform".into(), pep),
                    Col::I32("charge".into(), vec![2; n]),
                    Col::F64("precursor_mz".into(), all_mz),
                    Col::F32("predicted_irt".into(), all_irt),
                    Col::Str(
                        "label".into(),
                        (0..n)
                            .map(|k| if k < N_3D { "target" } else { "decoy" }.to_string())
                            .collect(),
                    ),
                    Col::Str(
                        "protein".into(),
                        (0..n)
                            .map(|k| if k < N_3D { "P1" } else { "DECOY_P1" }.to_string())
                            .collect(),
                    ),
                    Col::I32("n_fragments".into(), vec![4; n]),
                ],
            )
            .unwrap();
            let (mut fc, mut fm, mut fi, mut fnm, mut fion, mut ford) =
                (vec![], vec![], vec![], vec![], vec![], vec![]);
            for k in 0..n {
                let i = k % N_3D;
                for f in 0..4 {
                    fc.push(k as u32);
                    fm.push(if k < N_3D {
                        frag_mz(i, f)
                    } else {
                        700.0 + i as f64 * 3.1 + f as f64 * 0.7
                    });
                    fi.push(1.0 - 0.1 * f as f32);
                    fnm.push(format!("y{}", 3 + f));
                    fion.push("y".to_string());
                    ford.push(3 + f as i32);
                }
            }
            let nf = fc.len();
            write_table(
                &frags,
                vec![
                    Col::U32("candidate_id".into(), fc),
                    Col::F64("mz".into(), fm),
                    Col::F32("predicted_intensity".into(), fi),
                    Col::Str("name".into(), fnm),
                    Col::Str("ion_type".into(), fion),
                    Col::I32("ordinal".into(), ford),
                    Col::I32("frag_charge".into(), vec![1; nf]),
                ],
            )
            .unwrap();

            let co = convert_outputs(&scratch, ms1, ms2);
            let ms2_run = crate::spectra::load_ms2_run(&co.ms2).unwrap();
            let mut base_cfg = Config::default();
            base_cfg.extract.matcher = MatcherKind::Fragindex;
            base_cfg.extract.q1_fragments = ZtSwitch::Off;
            base_cfg.extract.q1_traces = ZtSwitch::Off;
            base_cfg.rt_im_train.q1_calibrate = ZtSwitch::Off;
            base_cfg.features.q1_deconvolved = ZtSwitch::Off;
            base_cfg.retrace.enabled = false;
            base_cfg.rt_im_train.min_seed_for_calibration = 30;
            base_cfg.rt_im_train.rt_window_min_s = 6.0;

            let (cal_cfg, cal_ms1) = crate::stages::ms1cal::extract_cfg_with_run(
                &base_cfg.extract,
                &seed,
                &co.ms1,
                base_cfg.rt_im_train.q_train,
            )
            .unwrap();
            assert!(cal_ms1.is_some());
            assert!((cal_cfg.ms1_ppm_offset - MS1_SHIFT_PPM).abs() < 0.2);

            for (tag, ms1_cal) in [
                ("3d_off", Ms1Calibrate::Off),
                ("3d_offset", Ms1Calibrate::Offset),
            ] {
                let mut cfg = base_cfg.clone();
                cfg.extract.ms1_calibrate = ms1_cal;
                let dir_none = scratch.subdir(&format!("{tag}_none"));
                let dir_lent = scratch.subdir(&format!("{tag}_lent"));
                let out_none = extract_to_compete(ChainParams {
                    cfg: &cfg,
                    config_hash: "test",
                    lib_p: &prec,
                    lib_f: &frags,
                    converted: &co,
                    seed: &seed,
                    out_dir: &dir_none,
                    lent_ms2: None,
                    library: None,
                    manifest: None,
                    retrace: true,
                    extras: Default::default(),
                })
                .unwrap();
                let _out_lent = extract_to_compete(ChainParams {
                    cfg: &cfg,
                    config_hash: "test",
                    lib_p: &prec,
                    lib_f: &frags,
                    converted: &co,
                    seed: &seed,
                    out_dir: &dir_lent,
                    lent_ms2: Some(ms2_run.clone()),
                    library: None,
                    manifest: None,
                    retrace: true,
                    extras: Default::default(),
                })
                .unwrap();
                assert!(mumdia_io::table::nrows(&out_none.psms_extracted).unwrap() > 0);
                assert_chain_outputs_identical(&dir_none, &dir_lent, tag);
            }
        }

        // 2. ZT Scan: q1_calibrate + q1_fragments + q1_deconvolved + ms1_calibrate ON.
        {
            const STEP: f64 = 0.7614;
            const HW: f64 = 1.9;
            const SHIFT: f64 = 0.3;
            const N_STEPS: usize = 120;
            const N_CYCLES: usize = 12;
            const N_PREC: usize = 300;
            const N_DECOY_SEED: usize = 20;

            let ms1 = scratch.path("zt_ms1.parquet");
            let ms2 = scratch.path("zt_ms2.parquet");
            let seed = scratch.path("zt_seed.parquet");
            let prec = scratch.path("zt_prec.parquet");
            let frags = scratch.path("zt_frags.parquet");

            let target = |k: usize| 400.0 + STEP * k as f64;
            let step_of = |pm: f64| (((pm - 400.0) / STEP).round() as usize).min(N_STEPS - 1);
            let mut prec_mz: Vec<f64> = (0..N_PREC)
                .map(|i| 410.0 + (i as f64 * 0.2637) % 70.0)
                .collect();
            prec_mz.sort_by(f64::total_cmp);
            let frag_mz = |i: usize, f: usize| 200.0 + i as f64 * 1.7 + f as f64 * 0.31;

            let (mut si, mut rt, mut wt, mut wl, mut wu, mut mzs, mut ints, mut cyc, mut stp) = (
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
            );
            let mut row = 0u32;
            for c in 0..N_CYCLES {
                let elution = (-((c as f64 - 6.0) / 2.0).powi(2)).exp();
                for k in 0..N_STEPS {
                    let t = target(k);
                    let mut peaks: Vec<(f32, f32)> = Vec::new();
                    for (i, &pm) in prec_mz.iter().enumerate() {
                        for f in 0..3 {
                            let fmz = frag_mz(i, f);
                            let w = crate::stages::q1frag::isotope_weights_arr(pm, 2, fmz, 1);
                            let tr: f64 = w
                                .iter()
                                .enumerate()
                                .map(|(iso, &wi)| {
                                    wi * crate::stages::q1frag::transmission(
                                        pm + iso as f64 * mumdia_core::constants::ISOTOPE_SPACING
                                            / 2.0
                                            - (t + SHIFT),
                                        HW,
                                        STEP,
                                    )
                                })
                                .sum();
                            let v = 1000.0 * elution * tr;
                            if v > 1.0 {
                                peaks.push((fmz as f32, v as f32));
                            }
                        }
                    }
                    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                    si.push(row);
                    rt.push(c as f64 + 0.001 * k as f64);
                    wt.push(t);
                    wl.push(t - HW);
                    wu.push(t + HW);
                    mzs.push(peaks.iter().map(|p| p.0).collect());
                    ints.push(peaks.iter().map(|p| p.1).collect());
                    cyc.push(c as u32);
                    stp.push(k as u32);
                    row += 1;
                }
            }
            write_table(
                &ms2,
                vec![
                    Col::U32("scan_index".into(), si),
                    Col::F64("rt_seconds".into(), rt),
                    Col::F64("window_target".into(), wt),
                    Col::F64("window_lower".into(), wl),
                    Col::F64("window_upper".into(), wu),
                    Col::LargeListF32("mz".into(), mzs),
                    Col::LargeListF32("intensity".into(), ints),
                    Col::U32("q1_cycle".into(), cyc),
                    Col::U32("q1_step".into(), stp),
                ],
            )
            .unwrap();
            let mut ms1_peaks: Vec<(f32, f32)> = prec_mz
                .iter()
                .map(|&pm| ((pm * (1.0 + 2.0e-6)) as f32, 1000.0f32))
                .collect();
            ms1_peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
            let m1_mz: Vec<f32> = ms1_peaks.iter().map(|p| p.0).collect();
            let m1_in: Vec<f32> = ms1_peaks.iter().map(|p| p.1).collect();
            write_table(
                &ms1,
                vec![
                    Col::U32("scan_index".into(), (0..=N_CYCLES as u32).collect()),
                    Col::F64(
                        "rt_seconds".into(),
                        (0..=N_CYCLES).map(|c| c as f64).collect(),
                    ),
                    Col::LargeListF32("mz".into(), vec![m1_mz; N_CYCLES + 1]),
                    Col::LargeListF32("intensity".into(), vec![m1_in; N_CYCLES + 1]),
                ],
            )
            .unwrap();

            let mut scid: Vec<u32> = (0..N_PREC as u32).collect();
            let mut sbase: Vec<u32> = (0..N_PREC as u32).collect();
            let mut slabel = vec!["target".to_string(); N_PREC];
            let mut sq = vec![0.001; N_PREC];
            let mut spm = prec_mz.clone();
            let mut sz = vec![2; N_PREC];
            let mut srt: Vec<f64> = prec_mz
                .iter()
                .map(|&pm| 6.0 + 0.001 * step_of(pm) as f64)
                .collect();
            let mut sscan: Vec<u32> = prec_mz
                .iter()
                .map(|&pm| (6 * N_STEPS + step_of(pm)) as u32)
                .collect();
            let mut sscore = vec![1.0; N_PREC];
            for (i, &pm_t) in prec_mz.iter().enumerate().take(N_DECOY_SEED) {
                let pm_d = (pm_t + 1.4).clamp(405.0, 485.0);
                let k = step_of(pm_d);
                scid.push((N_PREC + i) as u32);
                sbase.push(i as u32);
                slabel.push("decoy".to_string());
                sq.push(0.2);
                spm.push(pm_d);
                sz.push(2);
                srt.push(6.0 + 0.001 * k as f64);
                sscan.push((6 * N_STEPS + k) as u32);
                sscore.push(0.5);
            }
            let n = 2 * N_PREC;
            let mut all_mz = prec_mz.clone();
            for (i, &pm_t) in prec_mz.iter().enumerate().take(N_PREC) {
                if i < N_DECOY_SEED {
                    all_mz.push((pm_t + 1.4).clamp(405.0, 485.0));
                } else {
                    all_mz.push(600.0 + 0.01 * i as f64);
                }
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| all_mz[a].total_cmp(&all_mz[b]).then(a.cmp(&b)));
            let mut old_to_new = vec![0u32; n];
            for (new_id, &old_id) in order.iter().enumerate() {
                old_to_new[old_id] = new_id as u32;
            }
            let scid_sorted: Vec<u32> = scid.iter().map(|&c| old_to_new[c as usize]).collect();
            write_table(
                &seed,
                vec![
                    Col::U32("candidate_id".into(), scid_sorted),
                    Col::U32("base_peptide_id".into(), sbase),
                    Col::Str("label".into(), slabel),
                    Col::F64("spectrum_q".into(), sq),
                    Col::F64("precursor_mz".into(), spm),
                    Col::I32("charge".into(), sz),
                    Col::F64("observed_rt".into(), srt),
                    Col::U32("scan_index".into(), sscan),
                    Col::F64("score".into(), sscore),
                ],
            )
            .unwrap();

            let ids: Vec<u32> = (0..n as u32).collect();
            let pep: Vec<String> = (0..n)
                .map(|k| {
                    let i = k % N_PREC;
                    let (a, b) = (
                        aa[i / aa.len() % aa.len()] as char,
                        aa[i % aa.len()] as char,
                    );
                    if k < N_PREC {
                        format!("PEP{a}{b}K")
                    } else {
                        format!("{b}{a}PEPK")
                    }
                })
                .collect();
            let all_irt: Vec<f32> = (0..n)
                .map(|k| (6.0 + 0.001 * step_of(prec_mz[k % N_PREC]) as f64) as f32)
                .collect();
            write_table(
                &prec,
                vec![
                    Col::U32("candidate_id".into(), ids.clone()),
                    Col::U32("peptidoform_id".into(), ids),
                    Col::U32(
                        "base_peptide_id".into(),
                        order.iter().map(|&old| (old % N_PREC) as u32).collect(),
                    ),
                    Col::Str(
                        "peptidoform".into(),
                        order.iter().map(|&old| pep[old].clone()).collect(),
                    ),
                    Col::I32("charge".into(), vec![2; n]),
                    Col::F64(
                        "precursor_mz".into(),
                        order.iter().map(|&old| all_mz[old]).collect(),
                    ),
                    Col::F32(
                        "predicted_irt".into(),
                        order.iter().map(|&old| all_irt[old]).collect(),
                    ),
                    Col::Str(
                        "label".into(),
                        order
                            .iter()
                            .map(|&old| if old < N_PREC { "target" } else { "decoy" }.to_string())
                            .collect(),
                    ),
                    Col::Str(
                        "protein".into(),
                        order
                            .iter()
                            .map(|&old| if old < N_PREC { "P1" } else { "DECOY_P1" }.to_string())
                            .collect(),
                    ),
                    Col::I32(
                        "n_fragments".into(),
                        order
                            .iter()
                            .map(|&old| if old < N_PREC { 4 } else { 3 })
                            .collect(),
                    ),
                ],
            )
            .unwrap();
            let (mut fc, mut fm, mut fi, mut fnm) = (vec![], vec![], vec![], vec![]);
            for (i, &new_cid) in old_to_new.iter().enumerate().take(N_PREC) {
                for f in 0..3 {
                    if f == 1 {
                        fc.push(new_cid);
                        fm.push(120.0 + 0.05 * i as f64);
                        fi.push(0.5f32);
                        fnm.push("b2".to_string());
                    }
                    fc.push(new_cid);
                    fm.push(frag_mz(i, f));
                    fi.push(1.0f32 - 0.1 * f as f32);
                    fnm.push(format!("y{}", 3 + f));
                }
            }
            for i in 0..N_PREC {
                for f in 0..3 {
                    fc.push(old_to_new[N_PREC + i]);
                    fm.push(if i < N_DECOY_SEED && f == 0 {
                        frag_mz(i, 0)
                    } else {
                        150.0 + 0.05 * i as f64 + 0.01 * f as f64
                    });
                    fi.push(1.0f32 - 0.1 * f as f32);
                    fnm.push(format!("y{}", 3 + f));
                }
            }
            let nf = fc.len();
            let mut forder: Vec<usize> = (0..nf).collect();
            forder.sort_by_key(|&k| (fc[k], k));
            let fion: Vec<String> = forder.iter().map(|&k| fnm[k][..1].to_string()).collect();
            let ford: Vec<i32> = forder
                .iter()
                .map(|&k| fnm[k][1..].parse().unwrap())
                .collect();
            write_table(
                &frags,
                vec![
                    Col::U32(
                        "candidate_id".into(),
                        forder.iter().map(|&k| fc[k]).collect(),
                    ),
                    Col::F64("mz".into(), forder.iter().map(|&k| fm[k]).collect()),
                    Col::F32(
                        "predicted_intensity".into(),
                        forder.iter().map(|&k| fi[k]).collect(),
                    ),
                    Col::Str(
                        "name".into(),
                        forder.iter().map(|&k| fnm[k].clone()).collect(),
                    ),
                    Col::Str("ion_type".into(), fion),
                    Col::I32("ordinal".into(), ford),
                    Col::I32("frag_charge".into(), vec![1; nf]),
                ],
            )
            .unwrap();

            let co = convert_outputs(&scratch, ms1, ms2);
            let ms2_run = crate::spectra::load_ms2_run(&co.ms2).unwrap();
            let mut cfg = Config::default();
            cfg.extract.matcher = MatcherKind::Fragindex;
            cfg.extract.ms1_calibrate = Ms1Calibrate::Offset;
            cfg.extract.q1_fragments = ZtSwitch::On;
            cfg.rt_im_train.q1_calibrate = ZtSwitch::On;
            cfg.features.q1_deconvolved = ZtSwitch::On;
            cfg.retrace.enabled = false;
            cfg.rt_im_train.rt_window_min_s = 6.0;
            cfg.rt_im_train.fallback_rt_window_s = 12.0;

            let dir_none = scratch.subdir("zt_none");
            let dir_lent = scratch.subdir("zt_lent");
            let out_none = extract_to_compete(ChainParams {
                cfg: &cfg,
                config_hash: "test",
                lib_p: &prec,
                lib_f: &frags,
                converted: &co,
                seed: &seed,
                out_dir: &dir_none,
                lent_ms2: None,
                library: None,
                manifest: None,
                retrace: true,
                extras: Default::default(),
            })
            .unwrap();
            let _out_lent = extract_to_compete(ChainParams {
                cfg: &cfg,
                config_hash: "test",
                lib_p: &prec,
                lib_f: &frags,
                converted: &co,
                seed: &seed,
                out_dir: &dir_lent,
                lent_ms2: Some(ms2_run),
                library: None,
                manifest: None,
                retrace: true,
                extras: Default::default(),
            })
            .unwrap();

            let cal: serde_json::Value =
                mumdia_io::json::read_json(&format!("{dir_none}/cal.json")).unwrap();
            let q = &cal["q1_calibration"];
            assert_eq!(q["status"], "fitted", "{q}");
            assert_eq!(q["deconvolution"]["rule"], "anchor_minus_decoy", "{q}");
            assert!(q["fragment_decision"]["tolerances"].is_object(), "{q}");
            assert!(mumdia_io::table::nrows(&out_none.psms_extracted).unwrap() > 0);
            assert_chain_outputs_identical(&dir_none, &dir_lent, "zt_scan");
        }
    }

    #[test]
    fn pass_extras_default_keeps_skip_chrom_im_false() {
        let extras = PassExtras::default();
        assert!(!extras.skip_chrom_im);
    }
}
