//! The grouped middle of a run (`groups.window_groups > 1`): from the converted spectra to
//! the pooled competed table, one isolation-window group at a time.
//!
//! `run` converts the file, then hands over here when groups are configured, and takes the
//! pooled artifacts back for rescore, quant and report, which see exactly what an ungrouped
//! run produces. Per group: the band of the library is written as a precursor table of its
//! own (local ids), seeded, given a retention-time model and windows, extracted, featured
//! and competed, in a directory `groups/gNN/` under the run. Between the seeds and the RT
//! model the seeds are pooled, so every group's calibration is fitted on the whole run's
//! anchors.
//! `groups.parallel` bands run at a time in this process, so the resident set is that many
//! bands' libraries, hits and accepted rows -- plus ONE copy of the run's spectra, which
//! this module decodes once per PHASE and lends to every band's seed and extract. Before
//! that each band decoded them itself, twice: 63 bands were 126 decodes of a ~1 GB MS2
//! artifact and as many resident copies as there were bands in flight. Once per phase and
//! not once per run, because nothing between the two phases reads the spectra and the
//! DeepLC sidecars sit there: see `scan_fingerprint` and the two decode sites.

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use mumdia_core::config::{Config, GroupBalance};
use mumdia_core::manifest::Manifest;
use mumdia_core::schema::artifact;
use mumdia_io::record_artifact;
use mumdia_io::report::ArtifactReport;
use mumdia_io::table::TableFile;
use serde_json::json;
use tracing::{info, warn};

use super::{compete, convert, extract, features, pool, rt_im_train, search_seed, seed_pool};
use crate::groups;
use crate::index::Library;
use crate::spectra::{load_ms1_run, load_ms2_run, Ms1Run, Ms2Run};

pub struct GroupRun<'a> {
    pub cfg: &'a Config,
    pub config_hash: &'a str,
    pub converted: &'a convert::ConvertOutputs,
    /// The library as given (or built): the whole precursor and fragment tables.
    pub lib_precursors: &'a str,
    pub lib_fragments: &'a str,
    pub out_dir: &'a str,
    /// Where to record the band and pooled artifacts. `None` under `run-experiment`,
    /// which keeps one experiment-level manifest instead of one per run.
    pub man: Option<&'a mut Manifest>,
    /// A previous run's `groups/` directory, whose per-band precursor tables already carry
    /// adapted retention times (`experiment.rt_library_scope = first_run_only`). Set, no
    /// band re-predicts: each takes that run's table for its band and fits its own per-run
    /// LOESS on top, which is what the ungrouped path does with a shared library.
    pub shared_bands: Option<&'a str>,
    /// Multi-head calibration heads resolved by the caller (0 = off).
    pub mh_heads: usize,
    pub library_input: bool,
    /// The caller has already re-predicted `lib_precursors` with the DeepLC base model
    /// (`run-experiment` does so once per experiment when the multi-head calibration is
    /// off). The bands then keep those values rather than re-predicting their slices of the
    /// same table. Only a caller that did the re-prediction may set it.
    pub library_irt_repredicted: bool,
    /// A previous run's `groups/` directory whose band slices (`gNN/lib_precursors.parquet`)
    /// this run may take instead of writing its own, when its plan is this run's plan: the
    /// runs of one experiment search one library, so equal plans give equal slices. Only a
    /// band a DeepLC sidecar rewrites is written out at all.
    pub slices_from: Option<&'a str>,
    /// `lib_precursors` carries the native model's iRT as a placeholder for a DeepLC pass
    /// the multi-head calibration replaces (`predict_frag.defer_deeplc_to_multihead`): every
    /// band's calibrated table must then have re-predicted every row.
    pub irt_placeholder: bool,
    /// `true` when the caller runs multiple chains concurrently on the **same** global
    /// Rayon pool (explicit `experiment.parallel_runs > 1`), so `groups.parallel` must
    /// divide `rayon::current_num_threads()` by `sched::chains_in_flight()`.
    /// `false` for single runs and private-pool modes, avoiding double-division (`LPL-29`).
    pub pool_shared: bool,
    /// `true` when this run may delete its own `gNN/lib_precursors.parquet` slices right
    /// after DeepLC adaptation (`true` for single `run`; `false` for `run-experiment`, which
    /// chooses `slice_source` dynamically as the first completed run and deletes after the
    /// grouped loop, `LPL-28`).
    pub may_delete_slices: bool,
}

/// Paths the pooled stages continue with.
/// What phase 1 of the band loop hands to phase 2.
struct BandExtract {
    index: usize,
    /// Rows this band's extract accepted: the cost the features phase is dispatched on.
    npsm: u64,
    psms: String,
    chrom: String,
    /// `(index, cal.json)`, as `summarise_cal` wants it.
    cal: (usize, String),
    /// The extract-stage artifact records, recorded once phase 2 has run so the manifest
    /// keeps the order a single-phase loop wrote.
    recs: Vec<mumdia_core::manifest::ArtifactRecord>,
}

pub struct Pooled {
    pub seed: String,
    pub psms: String,
    /// Per-band `psms_extracted.parquet` paths in band order (read by `audit::run_multi` and
    /// deleted afterward when `groups.delete_band_intermediates` is on, `LPL-27`).
    pub psms_bands: Vec<String>,
    /// The chromatogram tables quant reads for this run, in row order: the pooled
    /// `chromatograms.parquet`, or, when it was not written (`groups.pool_chromatograms =
    /// false`), the bands' own tables in band order, each with the overlap losers it does
    /// not contribute.
    pub chromatograms: Vec<super::quant::ChromTable>,
    /// The competed tables rescore reads for this run, in row order: the pooled
    /// `psms_competed.parquet`, or, when it was not written (`groups.pool_competed =
    /// false`), the bands' own tables in band order (with overlap losers in
    /// [`Pooled::competed_drops`]).
    pub competed: Vec<String>,
    /// Per-table overlap-loser `candidate_id` sets parallel to [`Pooled::competed`]. Empty
    /// vecs when `competed` is pooled or the bands are disjoint (`LPL-27`).
    pub competed_drops: Vec<Vec<u32>>,
    /// One RT-model identity string for the manifest, e.g. `multihead-80` per group.
    pub rt_model: String,
}

fn windows_of(path: &str) -> Result<Vec<(f64, f64)>> {
    let t = TableFile::open(path)?;
    let lo = t.f64("lower")?;
    let hi = t.f64("upper")?;
    Ok(lo.into_iter().zip(hi).collect())
}

/// The file name a band's adapted precursor table takes, so a later run can find it.
fn band_lib_name(rt_model: &str) -> &'static str {
    if rt_model.starts_with("multihead") {
        "lib_precursors_multihead.parquet"
    } else {
        "lib_precursors_deeplc.parquet"
    }
}

/// Whether two `groups/plan.json` files plan the same bands: same windows, same m/z bounds.
/// A slice is a function of the library and the band's m/z range, so equal plans over one
/// library give byte-identical slices. Unreadable or absent is "not the same".
fn same_plan(a: &str, b: &str) -> bool {
    let read = |p: &str| mumdia_io::json::read_json::<serde_json::Value>(p).ok();
    match (read(a), read(b)) {
        (Some(x), Some(y)) => x.get("bands").is_some() && x.get("bands") == y.get("bands"),
        _ => false,
    }
}

/// Record an artifact when this run keeps a manifest of its own.
fn record_opt(man: Option<&mut Manifest>, rec: mumdia_core::manifest::ArtifactRecord) {
    if let Some(m) = man {
        m.record(rec);
    }
}

/// Record a file that no stage report has hashed (a sidecar's output, the pooled seed),
/// hashing it only when there is a manifest to record it in. `run-experiment` passes no
/// manifest, and `record_opt(man, record_artifact(..)?)` read and hashed the whole file
/// first and then dropped the record.
fn record_hashing(
    man: Option<&mut Manifest>,
    logical_name: &str,
    schema: (&str, u32),
    path: &str,
    rows: u64,
    stage: &str,
    config_hash: &str,
) -> Result<()> {
    if let Some(m) = man {
        m.record(record_artifact(
            logical_name,
            schema,
            path,
            rows,
            stage,
            config_hash,
        )?);
    }
    Ok(())
}

/// A count of retention-time anchors, and where it was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchors {
    /// On the seed, before any retention-time step (`rt_im_train::seed_anchor_bound`): the
    /// confident target peptides, which is the most anchors the fit can keep. A seed with
    /// fewer than two is refused before the DeepLC sidecars, the band slices and the
    /// extraction.
    Seed(usize),
    /// On the fit itself (`RtFit::n_train`), with the seed's count when it was taken. A fit
    /// below a seed of two or more lost the other anchors to a non-finite iRT or to
    /// `rt_im_train.anchor_x_filter`.
    Fit { n_train: usize, seed: Option<usize> },
}

impl Anchors {
    /// The anchors the windows would be fitted on (`Fit`), or at most that many (`Seed`).
    fn n(self) -> usize {
        match self {
            Anchors::Seed(n) | Anchors::Fit { n_train: n, .. } => n,
        }
    }
}

/// The run a refusal is about, for its message.
#[derive(Clone, Copy, Debug)]
struct RtRun<'a> {
    /// The run's output directory, so that a multi-run experiment says which run stopped.
    out_dir: &'a str,
    /// Bands in the run's plan.
    bands: usize,
    /// `rt_im_train.q_train`, the cut the anchors are taken at.
    q_train: f64,
}

/// The fragment tolerance a band's extract would search with, for the refusal's message.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlannedFragTol {
    ppm: f64,
    /// Whether the seed learned it from its calibrants (`cal_passes > 0` in the masscal).
    /// `false` is the configured tolerance that a seed with too few calibrants keeps; `None`
    /// is unknown.
    learned: Option<bool>,
}

/// The fragment tolerance extract would search with under the masscal at `path`: what
/// `crate::masscal::read_mass_cal` gives with extract's `fallback_ppm`, which is the reader
/// extract uses. `None` when the file cannot be read; the message then leaves it out.
fn planned_frag_tol(path: &str, fallback_ppm: f64) -> Option<PlannedFragTol> {
    let (_, ppm) = crate::masscal::read_mass_cal(Some(path), fallback_ppm).ok()?;
    let learned = crate::masscal::existing(Some(path))
        .and_then(|p| mumdia_io::json::read_json::<serde_json::Value>(p).ok())
        .and_then(|v| v.get("cal_passes").and_then(|c| c.as_u64()))
        .map(|passes| passes > 0);
    Some(PlannedFragTol { ppm, learned })
}

/// What a grouped run does with a retention-time fit on `n_train` anchors before a band
/// extracts with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnboundedRt {
    /// The windows are bounded.
    Bounded,
    /// The windows are unbounded, and `groups.allow_unbounded_rt` asks for that.
    Allowed,
    /// The windows are unbounded, and the run stops.
    Refused,
}

/// The decision of [`refuse_unbounded_rt`]. Unbounded is `rt_im_train::windows_unbounded`,
/// the rule by which `rt-im-train` itself falls back to unbounded windows, so a fit is
/// refused exactly when it would give them.
fn unbounded_rt(n_train: usize, allow: bool) -> UnboundedRt {
    if !rt_im_train::windows_unbounded(n_train) {
        UnboundedRt::Bounded
    } else if allow {
        UnboundedRt::Allowed
    } else {
        UnboundedRt::Refused
    }
}

fn target_anchors(n: usize) -> String {
    if n == 1 {
        "1 target anchor".to_string()
    } else {
        format!("{n} target anchors")
    }
}

/// The fragment-tolerance clause of the message, when the fit's masscal could be read.
fn tolerance_clause(tol: Option<PlannedFragTol>) -> String {
    let Some(t) = tol else {
        return String::new();
    };
    let ppm = t.ppm;
    match t.learned {
        Some(true) => {
            format!(", and extract would search at the learned fragment tolerance of {ppm:.1} ppm")
        }
        Some(false) => format!(
            ", and with too few fragment calibrants to learn a tolerance extract would search              at the configured {ppm:.1} ppm"
        ),
        None => format!(", and extract would search at a fragment tolerance of {ppm:.1} ppm"),
    }
}

/// What a fit did with its seed's anchors, for an [`Anchors::Fit`] refusal.
fn fit_clause(n_train: usize, seed: Option<usize>) -> String {
    match seed {
        Some(s) if s > n_train => format!(
            "kept {n_train} of the seed's {s} confident target peptides, fewer than the two a \
             retention-time calibration needs: the others have no finite predicted iRT or fall \
             outside the fences of rt_im_train.anchor_x_filter"
        ),
        _ => format!(
            "had {}, fewer than the two a retention-time calibration needs",
            target_anchors(n_train)
        ),
    }
}

/// The refusal of the unbounded pooled fit `a`: what happened, what it would cost and what
/// to try. `tol` is its fragment tolerance.
fn unbounded_rt_message(run: RtRun, a: Anchors, tol: Option<PlannedFragTol>) -> String {
    let tol = tolerance_clause(tol);
    let what = match a {
        Anchors::Seed(n) => format!(
            "The pooled seed of the {} bands has {} (target peptides at spectrum_q below              rt_im_train.q_train = {}), fewer than the two a retention-time calibration              needs{tol}.",
            run.bands,
            target_anchors(n),
            run.q_train
        ),
        Anchors::Fit { n_train, seed } => format!(
            "The retention-time fit on the pooled seed of the {} bands {}{tol}.",
            run.bands,
            fit_clause(n_train, seed)
        ),
    };
    let mut m = format!(
        "groups: the retention-time windows would be unbounded in {}. {what} Every band would          then extract every candidate over the whole gradient, and the memory of the run has          no bound (docs/33_window_groups.md section 4c).",
        run.out_dir
    );
    if matches!(a, Anchors::Seed(_)) {
        m.push_str(
            " Check the seed: the library and its decoys, search_seed.fragment_tol_ppm and the \
             input file. A grouped run takes its anchors at rt_im_train.q_train and does not \
             relax that cut through rt_im_train.anchor_q_ladder, as an ungrouped run does. A \
             run without a confident seed can be searched ungrouped (groups.window_groups = 1).",
        );
    } else {
        m.push_str(
            " The rt-im-train warning above that it is using unbounded RT windows is about this \
             fit. Check the library's predicted_irt and the DeepLC step that rewrote it in this \
             run, or search the run ungrouped (groups.window_groups = 1).",
        );
    }
    m.push_str(" To extract with unbounded windows anyway, set groups.allow_unbounded_rt = true");
    m
}

/// Stop a grouped run when the pooled retention-time fit it would extract with leaves the
/// windows unbounded. A grouped run checks twice: on the pooled seed's anchor count right
/// after `seed-pool` ([`Anchors::Seed`], before any DeepLC sidecar, band slice or
/// extraction), and on the fit itself ([`Anchors::Fit`], before its windows are written).
/// With `allow` (`groups.allow_unbounded_rt`) the run goes on exactly as before, with a
/// warning. An ungrouped run is not checked: it keeps the unbounded fallback of
/// `rt-im-train`. `frag_tol` is read only for an unbounded fit.
fn refuse_unbounded_rt(
    run: RtRun,
    a: Anchors,
    allow: bool,
    frag_tol: impl Fn() -> Option<PlannedFragTol>,
) -> Result<()> {
    match unbounded_rt(a.n(), allow) {
        UnboundedRt::Bounded => Ok(()),
        UnboundedRt::Allowed => {
            warn!(
                n_train = a.n(),
                bands = run.bands,
                out_dir = %run.out_dir,
                frag_tol_ppm = frag_tol().map(|t| t.ppm),
                "groups: fewer than two retention-time anchors; extracting with unbounded RT                  windows because groups.allow_unbounded_rt = true. Every candidate is                  extracted over the whole gradient, and the memory is not bounded"
            );
            Ok(())
        }
        UnboundedRt::Refused => bail!("{}", unbounded_rt_message(run, a, frag_tol())),
    }
}

/// Whether a grouped run must write band precursor slices and invoke a DeepLC sidecar.
/// Pure function of config and run flags (zero dependency on seeding), so `run_groups` can
/// decide before seeding whether to retain the decoded `Ms2Run` across seed-pool and rt-fit
/// (`LPL-30`).
fn should_adapt_bands(
    shared_bands: Option<&str>,
    keep_caller_irt: bool,
    mh_heads: usize,
    repredict: bool,
) -> bool {
    shared_bands.is_none() && !keep_caller_irt && (mh_heads > 0 || repredict)
}

/// Bound `groups.parallel` by the thread pool (leaving one worker free), the number of
/// concurrent `run-experiment` chains (`sched::chains_in_flight()`), and free memory
/// headroom (`AUTO_MEMORY_FRACTION` of `avail_bytes` divided by `est_band_bytes *
/// SAFETY_FACTOR`). When `pool_shared` is `true`, divides `threads` by `chains_in_flight`
/// before reserving one worker; when `false`, each chain already owns a private pool.
/// Never returns below `1`.
fn bound_group_parallel(
    requested: usize,
    threads: usize,
    chains_in_flight: usize,
    pool_shared: bool,
    avail_bytes: Option<u64>,
    est_band_bytes: u64,
) -> usize {
    let want = requested.max(1);
    let chains = chains_in_flight.max(1);
    let eff_threads = if pool_shared {
        threads / chains
    } else {
        threads
    };
    let most_threads = eff_threads.saturating_sub(1).max(1);
    let mut bound = want.min(most_threads);
    if est_band_bytes > 0 {
        if let Some(avail) = avail_bytes {
            let budget = avail as f64 * crate::sched::AUTO_MEMORY_FRACTION;
            let per_band = est_band_bytes as f64 * crate::sched::SAFETY_FACTOR;
            if per_band.is_finite() && per_band > 0.0 {
                let total_fit = (budget / per_band).floor().max(1.0) as usize;
                let per_chain_fit = (total_fit / chains).max(1);
                bound = bound.min(per_chain_fit);
            }
        }
    }
    bound.max(1)
}

/// Rough per-band resident memory estimate from precursor and fragment parquet footers only.
fn est_band_bytes_from_footers(
    lib_p: &str,
    lib_f: &str,
    n_bands: usize,
    bytes_per_prec: u64,
    bytes_per_frag: u64,
) -> u64 {
    let n_bands = n_bands.max(1) as u64;
    let n_prec = mumdia_io::table::nrows(lib_p).unwrap_or(0);
    let n_frag = mumdia_io::table::nrows(lib_f).unwrap_or(0);
    let prec_band = n_prec.div_ceil(n_bands);
    let frag_band = n_frag.div_ceil(n_bands);
    bytes_per_prec
        .saturating_mul(prec_band)
        .saturating_add(bytes_per_frag.saturating_mul(frag_band))
}

/// Total MS2 peaks per isolation window on a flat [`Ms2Run`] (mirrors
/// `groups::peaks_per_window` bit-for-bit).
fn peaks_per_window_run(ms2: &Ms2Run) -> BTreeMap<(u64, u64), u64> {
    let mut peaks: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for si in 0..ms2.len() {
        let w = ms2.window(si);
        *peaks
            .entry((w.lower_mz.to_bits(), w.upper_mz.to_bits()))
            .or_default() += ms2.n_peaks(si) as u64;
    }
    peaks
}

/// Allocated buffer capacity (in bytes) of the lent flat spectrum runs.
fn runs_cap_bytes(ms2: &Ms2Run, ms1: Option<&Ms1Run>) -> (usize, usize) {
    (ms2.capacity_bytes(), ms1.map_or(0, Ms1Run::capacity_bytes))
}

/// Content fingerprint of the flat spectrum runs lent to the bands. FNV-1a over every field
/// the stages read (`scan_index`, `rt`, `window.{lower_mz,upper_mz}`, `n_peaks`, `mz`,
/// `intensity`, and `im` when present), so any change to any peak changes it.
///
/// Sharing one buffer across bands rests on "no band writes to it": the stages take `&Ms2Run`
/// and `Option<&Ms1Run>`, so writing would not compile. Checking in debug builds also guards
/// against the second decode of the same artifact differing from the first. In release builds
/// this returns a constant so the optimizer deletes it along with its call sites.
#[cfg(debug_assertions)]
fn scan_fingerprint(ms2: &Ms2Run, ms1: Option<&Ms1Run>) -> u64 {
    #[inline]
    fn mix(h: u64, x: u64) -> u64 {
        (h ^ x).wrapping_mul(0x0000_0100_0000_01b3)
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = mix(h, ms2.len() as u64);
    for si in 0..ms2.len() {
        h = mix(h, ms2.scan_index(si) as u64);
        h = mix(h, ms2.rt(si).to_bits());
        let w = ms2.window(si);
        h = mix(h, w.lower_mz.to_bits());
        h = mix(h, w.upper_mz.to_bits());
        h = mix(h, ms2.n_peaks(si) as u64);
        for (&m, &i) in ms2.mz(si).iter().zip(ms2.intensity(si)) {
            h = mix(h, m.to_bits() as u64);
            h = mix(h, i.to_bits() as u64);
        }
        if let Some(im) = ms2.im(si) {
            h = mix(h, 1);
            for k in im.iter() {
                h = mix(h, k.to_bits() as u64);
            }
        } else {
            h = mix(h, 0);
        }
    }
    if let Some(ms1) = ms1 {
        h = mix(h, ms1.len() as u64);
        for si in 0..ms1.len() {
            h = mix(h, ms1.scan_index(si) as u64);
            h = mix(h, ms1.rt(si).to_bits());
            h = mix(h, ms1.n_peaks(si) as u64);
            for (&m, &i) in ms1.mz(si).iter().zip(ms1.intensity(si)) {
                h = mix(h, m.to_bits() as u64);
                h = mix(h, i.to_bits() as u64);
            }
            if let Some(im) = ms1.im(si) {
                h = mix(h, 1);
                for k in im.iter() {
                    h = mix(h, k.to_bits() as u64);
                }
            } else {
                h = mix(h, 0);
            }
        }
    } else {
        h = mix(h, 0);
    }
    h
}

#[cfg(not(debug_assertions))]
fn scan_fingerprint(_ms2: &Ms2Run, _ms1: Option<&Ms1Run>) -> u64 {
    0
}

pub fn run(mut g: GroupRun) -> Result<Pooled> {
    let t0 = Instant::now();
    let cfg = g.cfg;
    let ch = g.config_hash;
    // `Config::validate` refuses `rt_im_train.finetune_deeplc` here, so the RT model below
    // is a multi-head calibration, a base-model re-prediction or the library's own.
    let d = |name: &str| format!("{}/{}", g.out_dir, name);
    let gd = |i: usize, name: &str| format!("{}/groups/g{i:02}/{name}", g.out_dir);
    let has_deeplc = cfg.predict_frag.deeplc_python.is_some();
    let repredict = cfg
        .rt_im_train
        .repredicts_library_irt(g.library_input, has_deeplc);
    let rt_model = if g.mh_heads > 0 {
        format!("multihead-{}", g.mh_heads)
    } else if repredict {
        "base".to_string()
    } else {
        "library".to_string()
    };
    let keep_caller_irt = repredict && g.library_irt_repredicted;
    let adapt_bands = should_adapt_bands(g.shared_bands, keep_caller_irt, g.mh_heads, repredict);

    // --- the run's MS2, decoded once for the whole seeding phase
    //
    // Each band searches the whole run and differs only in its slice of the library, so
    // the scans are the same bytes for all of them, and one decode serves the lot. When a
    // DeepLC sidecar runs between seeding and extraction (`adapt_bands`), the buffer is
    // dropped after seeding so it does not add to the sidecar's peak RSS, and extraction
    // decodes it a second time. When `!adapt_bands`, no DeepLC sidecar runs and the buffer
    // is retained across `seed-pool` and `rt-fit`, skipping the second decode (`LPL-30`).
    // It is decoded before the plan because the band costs, and under
    // `groups.balance = cost` the cuts, count its peaks per window.
    info!(stage = %"load-ms2", "run: stage start");
    let ms2_run: Ms2Run = load_ms2_run(&g.converted.ms2)?;
    let (ms2_seed_cap, _) = runs_cap_bytes(&ms2_run, None);
    crate::memlog::report("run_groups:seed_ms2_loaded", &[("ms2_cap", ms2_seed_cap)]);
    let peaks = peaks_per_window_run(&ms2_run);

    // --- plan
    let windows = windows_of(&g.converted.isolation_windows)?;
    let mut lib_pt = Some(TableFile::open(g.lib_precursors)?);
    let stats = lib_pt
        .as_ref()
        .expect("lib_pt opened")
        .row_group_stats("precursor_mz")?;
    let cost_weight = |lo: f64, hi: f64| -> f64 {
        groups::est_precursors(&stats, lo, hi)
            * peaks
                .get(&(lo.to_bits(), hi.to_bits()))
                .copied()
                .unwrap_or(0) as f64
    };
    let plan = match g.shared_bands {
        // A run that takes another run's adapted band libraries searches THAT run's bands:
        // the band files carry its row spans and candidate-id offsets. Re-planning here is not
        // guaranteed to reproduce them, since `groups.balance = cost` weights each run's own
        // MS2 peak density (see `groups::plan_from_json`).
        Some(shared) => {
            let path = format!("{shared}/plan.json");
            let value: serde_json::Value = mumdia_io::json::read_json(&path)
                .with_context(|| format!("reading the plan of the shared bands, {path}"))?;
            let plan = groups::plan_from_json(&value, &windows).with_context(|| {
                format!("the shared bands in {shared} do not fit this run's isolation windows")
            })?;
            info!(
                source = %path,
                "groups: planning skipped; this run searches the bands of the run whose adapted libraries it reuses"
            );
            plan
        }
        None => match cfg.groups.balance {
            GroupBalance::Precursors => groups::plan(&windows, &stats, cfg.groups.window_groups)?,
            GroupBalance::Cost => groups::plan_weighted(
                &windows,
                &stats,
                cfg.groups.window_groups,
                Some(&cost_weight),
            )?,
        },
    };
    info!(
        groups = plan.bands.len(),
        windows = plan.windows.len(),
        est_unselectable = plan.est_unselectable as u64,
        est_duplicated = plan.est_duplicated as u64,
        calibration = ?cfg.groups.calibration,
        balance = ?cfg.groups.balance,
        "groups: plan"
    );
    for b in &plan.bands {
        info!(
            group = b.index,
            mz_lo = b.mz_lo,
            mz_hi = b.mz_hi,
            windows = b.windows.len(),
            est_precursors = b.est_precursors as u64,
            "groups: band"
        );
    }
    std::fs::create_dir_all(d("groups"))?;
    let mut plan_json = serde_json::json!({
        "window_groups": cfg.groups.window_groups,
        "calibration": format!("{:?}", cfg.groups.calibration),
    });
    // The plan members go through `groups::plan_json`, the writer `plan_from_json` mirrors.
    if let (Some(obj), serde_json::Value::Object(members)) =
        (plan_json.as_object_mut(), groups::plan_json(&plan))
    {
        obj.extend(members);
    }
    // Recorded only when it is not the default, so a default plan.json is what it was.
    if cfg.groups.balance != GroupBalance::Precursors {
        plan_json["balance"] = serde_json::json!(format!("{:?}", cfg.groups.balance));
    }
    mumdia_io::json::write_json(&d("groups/plan.json"), &plan_json)?;

    // --- band seeds
    struct Band {
        index: usize,
        offset: u32,
        n: usize,
        /// The band's precursor table: the whole library read by row span while `span` is
        /// set, else a band file with local ids (its slice, or the adapted table a DeepLC
        /// sidecar wrote).
        prec: String,
        span: Option<(usize, usize)>,
        seed: String,
    }
    let mut bands: Vec<Band> = Vec::new();
    // Estimated cost per band index, filled once the run's MS2 is decoded below.
    let mut band_cost: BTreeMap<usize, f64> = BTreeMap::new();
    // Bands in flight are driven from the rayon pool. When each one's extraction parked its
    // thread on the accumulation channel, `groups.parallel >= threads` deadlocked (reproduced
    // on the fixture with `parallel = 2, --threads 2`). Extraction now executes pool work
    // while it waits (`extract::recv_participating`), so that deadlock is gone; the bound is
    // kept because lifting it changes how many bands are resident at once and no other
    // blocking wait of a band was re-checked. Leave at least one worker free.
    let threads = rayon::current_num_threads();
    let chains = crate::sched::chains_in_flight();
    let par = {
        let want = cfg.groups.parallel.max(1);
        let eff_threads = if g.pool_shared {
            threads / chains.max(1)
        } else {
            threads
        };
        let most = eff_threads.saturating_sub(1).max(1);
        if want > most {
            tracing::warn!(
                requested = want,
                used = most,
                threads,
                chains_in_flight = chains,
                pool_shared = g.pool_shared,
                "groups.parallel exceeds available thread share; leaving one worker free. Raise --threads to run more at once"
            );
            most
        } else {
            want
        }
    };
    // Band artifact records are kept only when this run has a manifest of its own. The
    // stages hash every output for their reports anyway, so a kept record reuses that hash
    // (`Written::record`); an unkept one is not built at all. Before, every band closure
    // called `record_artifact`, which read and hashed each band artifact a second time,
    // and under `run-experiment` (no manifest) the record was then dropped.
    let keep_records = g.man.is_some();
    let ms2_fingerprint = {
        let avail_seed = crate::sched::memory_reading().map(|m| m.available);
        let seed_frag_b = if matches!(
            cfg.search_seed.matcher,
            mumdia_core::config::MatcherKind::Fragindex
        ) {
            12u64
                + if cfg.search_seed.count_fragments_once {
                    2
                } else {
                    0
                }
        } else {
            28u64
        };
        let est_seed_band = est_band_bytes_from_footers(
            g.lib_precursors,
            g.lib_fragments,
            plan.bands.len(),
            56,
            seed_frag_b,
        );
        let par_seed = bound_group_parallel(
            par,
            threads,
            chains,
            g.pool_shared,
            avail_seed,
            est_seed_band,
        );
        if par_seed < par {
            warn!(
                requested = par,
                used = par_seed,
                chains_in_flight = chains,
                available_bytes = avail_seed.unwrap_or(0),
                est_band_bytes = est_seed_band,
                "groups: clamping seeding groups.parallel to fit free memory headroom"
            );
        }
        info!(
            scans = ms2_run.len(),
            bands = plan.bands.len(),
            parallel = par_seed,
            "groups: MS2 decoded once for the seeding phase and shared"
        );
        let fp = scan_fingerprint(&ms2_run, None);
        // Each band's estimated cost, its windows' precursors times their MS2 peaks, so the
        // band queues below start the longest bands first (`groups::window_costs`).
        let window_cost = groups::window_costs(&plan.windows, &stats, &peaks);
        for b in &plan.bands {
            band_cost.insert(b.index, b.windows.iter().map(|&w| window_cost[w]).sum());
        }
        // Compute all band row spans once from the single open precursor handle (`LPL-28`).
        let band_ranges: Vec<(f64, f64)> = plan.bands.iter().map(|b| (b.mz_lo, b.mz_hi)).collect();
        let band_spans = Library::precursor_row_spans_from(
            lib_pt.as_ref().expect("lib_pt opened"),
            &stats,
            &band_ranges,
        )?;
        drop(peaks);
        drop(stats);
        if !adapt_bands {
            lib_pt.take();
        }

        // Bands are independent, so `par_seed` of them are sliced and seeded at once,
        // through a bounded queue: at most that many in flight, which bounds how many
        // working sets are resident (the whole point of banding), and a free slot takes the
        // next band at once instead of waiting for a chunk's slowest band. Results do not
        // depend on the schedule, and the records below are merged in band order.
        let slice_one = |&(pos, b): &(usize, &groups::Band)| -> Result<
            Option<(Band, Vec<mumdia_core::manifest::ArtifactRecord>)>,
        > {
            let (first, n) = band_spans[pos];
            if n == 0 {
                info!(
                    group = b.index,
                    "groups: band selects no precursor; skipped"
                );
                return Ok(None);
            }
            std::fs::create_dir_all(gd(b.index, ""))?;
            // The seed reads the band straight from the library by row span: the same
            // library, value for value, as a band file of those rows
            // (`Library::load_for_stage`), without writing one. Until 2026-09-25 every
            // band was written out first, whether or not anything rewrote it, which on a
            // 203.5M-precursor library without an RT model was the whole precursor table
            // written again for every run. A band file is now written only where a DeepLC
            // sidecar rewrites the band (below).
            let seed = gd(b.index, "seed_psms.parquet");
            info!(stage = %"search-seed", group = b.index, "run: stage start");
            let written = search_seed::run_with_ms2_run(
                search_seed::SearchSeedParams {
                    observed_im_q: cfg.rt_im_train.seed_observed_im_q(),
                    // A band seeds for `seed-pool`, which pools its calibrants at the pooled q.
                    anchor_ladder: None,
                    precursor_span: Some((first, n)),
                    ms2: &g.converted.ms2,
                    library_precursors: g.lib_precursors,
                    library_fragments: g.lib_fragments,
                    out: &seed,
                    cfg: &cfg.search_seed,
                    bucket_size: cfg.extract.bucket_size,
                    fragment_offset: None,
                    ms2_scans: None,
                    // The band writes its calibrant deviations so `seed-pool` can fit the
                    // mass calibration once over the whole run rather than average the
                    // bands' fitted scalars (see `crate::masscal`).
                    emit_calibrants: true,
                    library: None,
                },
                &ms2_run,
            )?;
            let rec: Vec<mumdia_core::manifest::ArtifactRecord> = if keep_records {
                vec![written.record(
                    &format!("{}[g{:02}]", artifact::SEED_PSMS.0, b.index),
                    search_seed::seed_schema(&seed)?,
                    &seed,
                    "search-seed",
                    ch,
                )]
            } else {
                Vec::new()
            };
            Ok(Some((
                Band {
                    index: b.index,
                    offset: first as u32,
                    n,
                    prec: g.lib_precursors.to_string(),
                    span: Some((first, n)),
                    seed,
                },
                rec,
            )))
        };
        let seed_order = groups::longest_first(
            &plan
                .bands
                .iter()
                .map(|b| band_cost[&b.index])
                .collect::<Vec<f64>>(),
        );
        let indexed_bands: Vec<(usize, &groups::Band)> = plan.bands.iter().enumerate().collect();
        let done = groups::run_bounded(&indexed_bands, par_seed, &seed_order, slice_one)?;
        for (band, recs) in done.into_iter().flatten() {
            for r in recs {
                record_opt(g.man.as_deref_mut(), r);
            }
            bands.push(band);
        }
        debug_assert_eq!(
            fp,
            scan_fingerprint(&ms2_run, None),
            "a band's seed search modified the shared MS2 buffer"
        );
        fp
    };
    let kept_ms2 = if adapt_bands {
        drop(ms2_run);
        crate::memlog::report("run_groups:seed_ms2_dropped", &[("ms2_cap", 0)]);
        None
    } else {
        info!(
            scans = ms2_run.len(),
            "groups: no DeepLC sidecar runs; retaining MS2 buffer across seed-pool and rt-fit"
        );
        crate::memlog::report("run_groups:seed_ms2_retained", &[("ms2_cap", ms2_seed_cap)]);
        Some(ms2_run)
    };
    if bands.is_empty() {
        bail!("groups: no band selects any precursor of the library");
    }
    // Whether any library row is in two bands. A band is a row span of the m/z-sorted
    // precursor table, and a candidate id is the band-local id plus the band's first row,
    // so spans that do not overlap cannot share a candidate and the pool has no overlap
    // duplicate to find. Exact where the plan's m/z test is not: two bands that touch at one
    // m/z value both hold a precursor at exactly that value.
    let bands_disjoint = {
        let mut spans: Vec<(usize, usize)> =
            bands.iter().map(|b| (b.offset as usize, b.n)).collect();
        spans.sort_unstable();
        spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0)
    };

    // --- pooled seed: library-wide ids, one q scale, one mass calibration
    let pooled_seed = d("seed_psms.parquet");
    let seeds: Vec<seed_pool::BandSeed> = bands
        .iter()
        .map(|b| seed_pool::BandSeed {
            path: b.seed.clone(),
            offset: b.offset,
        })
        .collect();
    // The bands' calibrant deviations, so the fragment tolerance is fitted once over the
    // whole run rather than averaged from the bands' own p95s on their own q.
    let calibrants: Vec<String> = bands
        .iter()
        .map(|b| crate::masscal::calibrants_path(&b.seed))
        .collect();
    info!(stage = %"seed-pool", "run: stage start");
    let n = seed_pool::run(seed_pool::SeedPoolParams {
        seeds: &seeds,
        calibrants: &calibrants,
        cfg: &cfg.search_seed,
        out: &pooled_seed,
    })?;
    if cfg.groups.delete_band_intermediates {
        let (mut files, mut bytes) = (0u64, 0u64);
        for cal_path in &calibrants {
            let (f, b) = crate::stages::delete_intermediate(cal_path, "band seed calibrants")?;
            files += f;
            bytes += b;
        }
        info!(
            groups = calibrants.len(),
            files, bytes, "groups: deleted band seed calibrant files after seed-pool"
        );
    }
    record_hashing(
        g.man.as_deref_mut(),
        artifact::SEED_PSMS.0,
        search_seed::seed_schema(&pooled_seed)?,
        &pooled_seed,
        n,
        "seed-pool",
        ch,
    )?;
    // A seed with fewer than two confident target anchors cannot give a fit with bounded
    // windows (`rt_im_train::seed_anchor_bound` bounds the fit's `n_train` from above), and
    // unbounded windows make every band extract every candidate over the whole gradient.
    // Refused here, before the MS1 offset, the band slices, the DeepLC sidecar and the
    // extraction decode, so a run without anchors stops right after its seed rather than
    // after a DeepLC pass over the whole library or after most bands have extracted. The
    // exact check on the fit itself follows below, for the anchors a non-finite iRT or
    // `anchor_x_filter` removes. Nothing is counted when `groups.allow_unbounded_rt` lets the
    // run go on anyway.
    let rt_run = RtRun {
        out_dir: g.out_dir,
        bands: bands.len(),
        q_train: cfg.rt_im_train.q_train,
    };
    // `extract_cfg` below changes only the MS1 offset, so the configured fragment tolerance
    // is extract's fallback here as well.
    let frag_tol = || {
        planned_frag_tol(
            &crate::masscal::json_path(&pooled_seed),
            cfg.extract.frag_tol_ppm,
        )
    };
    let pooled_seed_anchors: Option<usize> = if cfg.groups.allow_unbounded_rt {
        None
    } else {
        let n = rt_im_train::seed_anchor_bound(&pooled_seed, rt_run.q_train)?;
        refuse_unbounded_rt(rt_run, Anchors::Seed(n), false, frag_tol)?;
        Some(n)
    };
    // --- RT model for every band, against the pooled anchors
    let python = cfg.predict_frag.deeplc_python.as_deref();
    let script =
        crate::sidecar::resolve_script(&cfg.predict_frag.sidecar_script_dir, "deeplc_finetune.py");
    let mut repredicted: Vec<(String, u32)> = Vec::new();
    // One DeepLC worker for all the bands (`groups.rt_adaptation = once_per_run`).
    // The caller re-predicted the library with the base model already, and the bands are
    // slices of that table: re-predicting them again only recomputes the same model's
    // values in different company.
    if let Some(shared) = g.shared_bands {
        // Take a previous run's adapted bands wholesale: same ids, same row order, which is
        // what `fragment_offset` and the per-band seed views key on. Only the retention
        // times inside differ from the raw library, and this run still fits its own LOESS.
        let name = band_lib_name(&rt_model);
        for b in &mut bands {
            let from = format!("{shared}/g{:02}/{name}", b.index);
            if !std::path::Path::new(&from).exists() {
                bail!(
                    "groups: {from} is missing, so the shared bands do not match this run: \
                     reusing them needs the same group plan and the same retention-time model"
                );
            }
            repredicted.push((from.clone(), b.offset));
            b.prec = from;
            b.span = None;
        }
        info!(
            groups = bands.len(),
            model = %rt_model,
            source = %shared,
            "groups: reusing a previous run's adapted bands"
        );
    }
    if g.shared_bands.is_none() && keep_caller_irt {
        info!(
            groups = bands.len(),
            "groups: the library's iRT was re-predicted with the DeepLC base model for the \
             whole experiment; the bands keep those values (groups.rt_adaptation = \
             once_per_run)"
        );
    }
    // A DeepLC sidecar rewrites a band's precursor FILE, so the bands it adapts are written
    // out here, and only then: without an adaptation every stage reads the band by row span.
    // A previous run of the same experiment that planned the same bands under the same
    // library wrote the same bytes (a slice is a deterministic function of the library and
    // the row span), so its slices are taken instead where `slices_from` offers them.
    if adapt_bands {
        let reuse_dir = g
            .slices_from
            .filter(|dir| same_plan(&format!("{dir}/plan.json"), &d("groups/plan.json")));
        let lib_pt_ref = lib_pt.as_ref().expect("lib_pt retained for adapt_bands");
        let write_one = |b: &Band| -> Result<(String, bool)> {
            let (first, n) = b.span.expect("bands are read by span until adapted");
            if let Some(dir) = reuse_dir {
                let from = format!("{dir}/g{:02}/lib_precursors.parquet", b.index);
                if std::path::Path::new(&from).exists()
                    && mumdia_io::table::nrows(&from).is_ok_and(|r| r == n as u64)
                {
                    info!(
                        stage = %"band-slice",
                        group = b.index,
                        rows = n,
                        reused = %from,
                        "run: stage skipped"
                    );
                    return Ok((from, false));
                }
            }
            let out = gd(b.index, "lib_precursors.parquet");
            info!(stage = %"band-slice", group = b.index, rows = n, "run: stage start");
            groups::write_band_slice_from(lib_pt_ref, first, n, &out)?;
            Ok((out, true))
        };
        let order: Vec<usize> = (0..bands.len()).collect();
        let files = groups::run_bounded(&bands, par, &order, write_one)?;
        lib_pt.take();
        let mut own_slices: Vec<Option<String>> = Vec::with_capacity(files.len());
        for (b, (file, is_own)) in bands.iter_mut().zip(files) {
            own_slices.push(is_own.then(|| file.clone()));
            b.prec = file;
            b.span = None;
        }
        let name = band_lib_name(&rt_model);
        let pairs: Vec<(String, String)> = bands
            .iter()
            .map(|b| (b.prec.clone(), gd(b.index, name)))
            .collect();
        let python = python.expect("mh_heads and repredict imply deeplc_python");
        let mode = if g.mh_heads > 0 {
            info!(stage = %"deeplc-multihead", groups = bands.len(), "run: stage start");
            crate::sidecar::BandAdaptation::Multihead {
                seed: &pooled_seed,
                n_heads: g.mh_heads,
                q_train: cfg.rt_im_train.q_train,
                window_holdout_frac: cfg.rt_im_train.window_holdout_frac,
            }
        } else {
            info!(stage = %"deeplc-repredict", groups = bands.len(), "run: stage start");
            crate::sidecar::BandAdaptation::Repredict
        };
        crate::sidecar::run_deeplc_bands(
            python,
            &script,
            &pairs,
            &d("groups/rt_bands.tsv"),
            mode,
            rayon::current_num_threads(),
            cfg.rt_im_train.deeplc_predict_shards,
            crate::cache::projection_dir(cfg).as_ref(),
        )?;
        for (b, (_, out)) in bands.iter_mut().zip(pairs) {
            if g.irt_placeholder && g.mh_heads > 0 {
                crate::sidecar::require_every_row_repredicted(&out)?;
            }
            if keep_records {
                let rows = mumdia_io::table::nrows(&out)?;
                record_hashing(
                    g.man.as_deref_mut(),
                    &format!(
                        "{}[g{:02}]",
                        artifact::FRAGMENT_LIBRARY_PRECURSORS.0,
                        b.index
                    ),
                    crate::stages::predict_frag::precursors_schema(&out)?,
                    &out,
                    rows,
                    &rt_model,
                    ch,
                )?;
            }
            repredicted.push((out.clone(), b.offset));
            b.prec = out;
            b.span = None;
        }
        if cfg.groups.delete_band_intermediates && g.may_delete_slices {
            let (mut files_del, mut bytes_del) = (0u64, 0u64);
            for path in own_slices.iter().flatten() {
                let (f, b) = crate::stages::delete_intermediate(path, "band precursor slice")?;
                files_del += f;
                bytes_del += b;
            }
            if files_del > 0 {
                info!(
                    files = files_del,
                    bytes = bytes_del,
                    "groups: deleted own band precursor slices after DeepLC adaptation"
                );
            }
        }
    }
    // The pooled anchors carry the library's iRT as it was when seeded; after a
    // re-prediction each anchor takes its band's new value, so rt-im-train can read the
    // anchors' iRT from the seed while holding one band's table.
    let anchors_for_windows = if !repredicted.is_empty() {
        let refreshed = d("seed_psms_calibrated.parquet");
        info!(stage = %"seed-refresh", "run: stage start");
        seed_pool::refresh_irt(&pooled_seed, &refreshed, &repredicted)?;
        Some(refreshed)
    } else {
        None
    };
    // Every band fits the same pooled anchors with their iRT read from the seed, so the
    // retention-time fit is a property of the run: fitted here once, and each band only
    // applies it to its own table (docs/33 section 4). Before, each band decoded the pooled
    // seed and refitted the same curve.
    let shared_rt_fit = {
        let anchors = anchors_for_windows.as_deref().unwrap_or(&pooled_seed);
        info!(stage = %"rt-fit", anchors = %anchors, "run: stage start");
        let fit = rt_im_train::fit_from_seed(anchors, &cfg.rt_im_train)?;
        info!(
            n_train = fit.n_train(),
            bands = bands.len(),
            "groups: retention-time calibration fitted once for every band"
        );
        // The exact check, on the fit every band applies: a seed with anchors can still give
        // a fit on fewer than two, when the re-predicted iRT is not finite or
        // `anchor_x_filter` removes them. Refused before the spectra are decoded for
        // extraction; allowed, this is where the warning is logged
        // (`groups.allow_unbounded_rt`).
        refuse_unbounded_rt(
            rt_run,
            Anchors::Fit {
                n_train: fit.n_train(),
                seed: pooled_seed_anchors,
            },
            cfg.groups.allow_unbounded_rt,
            frag_tol,
        )?;
        fit
    };

    // --- windows, extract, features, compete per band
    let mut arts: Vec<pool::BandArtifacts> = Vec::new();
    let mut cals: Vec<(usize, String)> = Vec::new();
    // --- the run's spectra for the whole extraction phase
    //
    // MS2 is reused from the seeding phase when no DeepLC sidecar ran (`!adapt_bands`) and
    // decoded a second time only when it was dropped for DeepLC (`LPL-30`). MS1 is decoded
    // here, after the retention-time phase, and both are dropped at the end of this block,
    // before pooling reads and rewrites the run's largest artifacts.
    {
        let ms2_run: Ms2Run = match kept_ms2 {
            Some(r) => {
                info!(
                    scans = r.len(),
                    "groups: reusing retained MS2 buffer for extraction (second decode skipped)"
                );
                r
            }
            None => {
                info!(stage = %"load-ms2", "run: stage start");
                load_ms2_run(&g.converted.ms2)?
            }
        };
        info!(stage = %"load-ms1", "run: stage start");
        let ms1_run: Ms1Run = load_ms1_run(&g.converted.ms1)?;
        let (ms2_cap, ms1_cap) = runs_cap_bytes(&ms2_run, Some(&ms1_run));
        crate::memlog::report(
            "run_groups:extract_spectra_loaded",
            &[("ms2_cap", ms2_cap), ("ms1_cap", ms1_cap)],
        );
        // The seeded and the extracted band tables are joined by candidate id and scored on
        // one q scale, so the two phases have to have searched the same spectra. They are the
        // same file read twice by a deterministic loader, which is why this is a
        // debug_assert and not a run-time check.
        debug_assert_eq!(
            ms2_fingerprint,
            scan_fingerprint(&ms2_run, None),
            "the extraction phase decoded a different MS2 than the seeding phase"
        );
        let extract_fingerprint = scan_fingerprint(&ms2_run, Some(&ms1_run));
        let avail_extract = crate::sched::memory_reading().map(|m| m.available);
        let est_extract_band =
            est_band_bytes_from_footers(g.lib_precursors, g.lib_fragments, bands.len(), 56, 28);
        let par_extract = bound_group_parallel(
            par,
            threads,
            chains,
            g.pool_shared,
            avail_extract,
            est_extract_band,
        );
        if par_extract < par {
            warn!(
                requested = par,
                used = par_extract,
                chains_in_flight = chains,
                available_bytes = avail_extract.unwrap_or(0),
                est_band_bytes = est_extract_band,
                "groups: clamping extraction groups.parallel to fit free memory headroom"
            );
        }
        info!(
            ms2 = ms2_run.len(),
            ms1 = ms1_run.len(),
            bands = bands.len(),
            parallel = par_extract,
            "groups: spectra decoded once for the extraction phase and shared"
        );
        // The MS1 offset is one per run, so it is learned once from the pooled seed rather
        // than per band (a band holds too few anchors for a stable median), on these scans.
        let ext_cfg = crate::stages::ms1cal::extract_cfg_run(
            &cfg.extract,
            &pooled_seed,
            &ms1_run,
            cfg.rt_im_train.q_train,
        )?;
        // `par_extract` bands at a time, through the same bounded queue as the seeding
        // phase, most expensive first. Each band in flight holds its own extraction working
        // set, so that bound is what the stage's memory scales with; the artifacts are pooled
        // in band order regardless of which band finishes first.
        // Phase 1 of two: retention-time windows and extraction for every band.
        // Hoist `spectra_has_im` once instead of parsing the report JSON per band (`LPL-31`).
        let chrom_im = cfg
            .features
            .im_features
            .on(crate::instrument::spectra_has_im(&g.converted.ms2));
        let win_opts = rt_im_train::WindowWriteOpts {
            hash_output: keep_records,
            write_file: keep_records,
        };
        let band_extract = |b: &Band| -> Result<BandExtract> {
            let mut recs: Vec<mumdia_core::manifest::ArtifactRecord> = Vec::new();
            let windows = gd(b.index, "run_windows.parquet");
            let cal = gd(b.index, "cal.json");
            let mass_cal = format!("{pooled_seed}.masscal.json");
            info!(stage = %"rt-im-train", group = b.index, "run: stage start");
            // Handed to this band's extract in memory; see `rt_im_train::RtWindows`.
            // The run's one fit, applied to this band's table.
            let (windows_written, fitted_windows) = rt_im_train::apply_in_memory_with(
                &shared_rt_fit,
                &rt_im_train::ApplyParams {
                    precursor_span: b.span,
                    library_precursors: &b.prec,
                    out_windows: &windows,
                    out_cal: &cal,
                    cfg: &cfg.rt_im_train,
                    config_hash: ch,
                    im_window_floor: None,
                    im_psms: None,
                },
                win_opts,
            )?;
            if keep_records {
                recs.push(windows_written.record(
                    &format!("{}[g{:02}]", artifact::RUN_WINDOWS.0, b.index),
                    artifact::run_windows(cfg.rt_im_train.run_windows_f32),
                    &windows,
                    "rt-im-train",
                    ch,
                ));
            }
            let psms = gd(b.index, "psms_extracted.parquet");
            let chrom = gd(b.index, "chromatograms.parquet");
            info!(stage = %"extract", group = b.index, candidates = b.n, "run: stage start");
            let (psms_written, chrom_written) = extract::run_hashed_with_runs(
                extract::ExtractParams {
                    precursor_span: b.span,
                    ms2: &g.converted.ms2,
                    library_precursors: &b.prec,
                    library_fragments: g.lib_fragments,
                    run_windows: &windows,
                    ms1: Some(&g.converted.ms1),
                    mass_cal: Some(&mass_cal),
                    out_psms: &psms,
                    out_chrom: &chrom,
                    restrict_candidates: None,
                    cfg: &ext_cfg,
                    config_hash: ch,
                    // A band file carries local ids with its fragments at the band's offset; a
                    // span implies it.
                    fragment_offset: b.span.is_none().then_some(b.offset),
                    sibling_bands: par_extract,
                    rt_windows: fitted_windows,
                    scans: None,
                    trace_pad: None,
                    retrace_skeleton: None,
                    library: None,
                    chrom_im,
                },
                extract::SharedRuns {
                    ms2: Some(&ms2_run),
                    ms1: Some(&ms1_run),
                },
            )?;
            if keep_records && cfg.groups.delete_band_intermediates {
                crate::stages::delete_intermediate(&windows, "band run_windows")?;
            }
            if keep_records {
                recs.push(psms_written.record(
                    &format!("{}[g{:02}]", artifact::PSMS_EXTRACTED.0, b.index),
                    extract::psms_schema(&psms)?,
                    &psms,
                    "extract",
                    ch,
                ));
                recs.push(chrom_written.record(
                    &format!("{}[g{:02}]", artifact::CHROMATOGRAMS.0, b.index),
                    crate::chromatograms::recorded_schema(&chrom)?,
                    &chrom,
                    "extract",
                    ch,
                ));
            }
            Ok(BandExtract {
                index: b.index,
                npsm: psms_written.rows,
                psms,
                chrom,
                cal: (b.index, gd(b.index, "cal.json")),
                recs,
            })
        };
        let extract_order = groups::longest_first(
            &bands
                .iter()
                .map(|b| band_cost.get(&b.index).copied().unwrap_or(0.0))
                .collect::<Vec<f64>>(),
        );
        let extracted: Vec<BandExtract> =
            groups::run_bounded(&bands, par_extract, &extract_order, band_extract)?;
        debug_assert_eq!(
            extract_fingerprint,
            scan_fingerprint(&ms2_run, Some(&ms1_run)),
            "a band's extract modified the shared scan buffers"
        );
        drop(shared_rt_fit);
        drop(ms2_run);
        drop(ms1_run);
        crate::memlog::report(
            "run_groups:extract_spectra_dropped",
            &[("ms2_cap", 0), ("ms1_cap", 0)],
        );

        // Phase 2 of two: features and competition.
        // Hoist audit/pool decisions so `band_features` knows whether `gNN/psms_extracted.parquet`
        // can be deleted immediately after `compete` (`LPL-27`, `LPL-28`).
        let audit = cfg.extract.emit_candidate_audit && keep_records;
        let pool_psms = false;
        let seed_corrob = features::SeedCorroboration::load(&pooled_seed)?;
        let band_features = |e: &BandExtract| -> Result<(
            pool::BandArtifacts,
            (usize, String),
            Vec<mumdia_core::manifest::ArtifactRecord>,
        )> {
            let mut recs = Vec::new();
            let feats = gd(e.index, "features.parquet");
            let pin = gd(e.index, "run.pin");
            info!(stage = %"features", group = e.index, "run: stage start");
            let features_written = features::run_hashed_with_seed(
                features::FeaturesParams {
                    psms: &e.psms,
                    chromatograms: &e.chrom,
                    // Corroboration keys on the seed by candidate id, and the band's tables
                    // carry library-wide ids, so the pooled seed is the one that matches.
                    // Its q is the pooled one either way.
                    seed: Some(&pooled_seed),
                    out: &feats,
                    out_pin: &pin,
                    cfg: &cfg.features,
                    q1_tolerances: None,
                },
                Some(&seed_corrob),
            )?;
            if keep_records {
                recs.push(features_written.record(
                    &format!("{}[g{:02}]", artifact::FEATURES.0, e.index),
                    artifact::FEATURES,
                    &feats,
                    "features",
                    ch,
                ));
            }
            let competed = gd(e.index, "psms_competed.parquet");
            info!(stage = %"compete", group = e.index, "run: stage start");
            let competed_written = compete::run_hashed(compete::CompeteParams {
                features: &feats,
                out: &competed,
                cfg: &cfg.compete,
                features_hash: Some(&features_written.content_hash),
            })?;
            if keep_records {
                recs.push(competed_written.record(
                    &format!("{}[g{:02}]", artifact::PSMS_COMPETED.0, e.index),
                    artifact::PSMS_COMPETED,
                    &competed,
                    "compete",
                    ch,
                ));
            }
            if cfg.groups.delete_band_intermediates {
                let mut del = vec![feats.as_str(), pin.as_str()];
                // Keep gNN/psms_extracted.parquet until audit::run_multi finishes in `run.rs`.
                if !pool_psms && !audit {
                    del.push(e.psms.as_str());
                }
                let (mut f_del, mut b_del) = (0u64, 0u64);
                for path in del {
                    let (f, b) = crate::stages::delete_intermediate(path, "band intermediate")?;
                    f_del += f;
                    b_del += b;
                }
                info!(
                    group = e.index,
                    files = f_del,
                    bytes = b_del,
                    "groups: deleted band intermediates immediately after compete"
                );
            }
            Ok((
                pool::BandArtifacts {
                    psms: e.psms.clone(),
                    chromatograms: e.chrom.clone(),
                    competed,
                },
                e.cal.clone(),
                recs,
            ))
        };
        // Features and compete follow the band's accepted rows, which extract has just
        // counted, so that is the cost this phase is dispatched on.
        let features_order = groups::longest_first(
            &extracted
                .iter()
                .map(|e| e.npsm as f64)
                .collect::<Vec<f64>>(),
        );
        // Decouple Phase 2 concurrency from `groups.parallel` (`LPL-29`): `features` already
        // saturates CPU/IO internally and sizes its chunk store by `chains_in_flight()`.
        let par_features = 1usize;
        info!(
            bands = extracted.len(),
            parallel = par_features,
            requested = par,
            "groups: running Phase 2 (features + compete) sequentially per run to bound ChromChunk RSS and thread contention"
        );
        let done = groups::run_bounded(&extracted, par_features, &features_order, band_features)?;
        drop(seed_corrob);
        for (art, cal, recs) in done {
            for r in recs {
                record_opt(g.man.as_deref_mut(), r);
            }
            cals.push(cal);
            arts.push(art);
        }
        for e in extracted {
            for r in e.recs {
                record_opt(g.man.as_deref_mut(), r);
            }
        }
    }
    // Both buffers are dropped here, at the end of the block above, so neither is
    // resident across `pool::run` below.

    // The run-level cal.json, as an ungrouped run writes it.
    groups::summarise_cal(&cals, &d("cal.json"))?;

    // --- pool into the single-run artifacts
    //
    // The competed rows stay per band whenever `groups.pool_competed = false`: rescore
    // streams the band tables directly and drops overlap losers from `competed_drops`, and
    // `audit::run_multi` scans the per-band extracted and competed tables (`LPL-27`).
    let audit = cfg.extract.emit_candidate_audit && keep_records;
    let pool_competed = cfg.groups.pool_competed;
    let pool_psms = false;
    let pooled_competed_path = d("psms_competed.parquet");
    let competed_losers_path = d("groups/overlap_losers_competed.parquet");
    let write_competed_losers = !pool_competed && !bands_disjoint;
    if !pool_competed {
        info!(
            groups = arts.len(),
            bands_disjoint,
            audit,
            "groups: the competed rows stay per band and rescore reads the band tables with \
             overlap losers (groups.pool_competed = false)"
        );
    }
    // The chromatograms have one reader, quant, which can read the band tables itself with
    // the overlap losers (`groups.pool_chromatograms`).
    let pooled_chrom_path = d("chromatograms.parquet");
    let losers_path = d("groups/overlap_losers.parquet");
    let pool_chromatograms = cfg.groups.pool_chromatograms;
    if !pool_chromatograms {
        info!(
            groups = arts.len(),
            bands_disjoint,
            "groups: the chromatograms stay per band and quant reads the band tables with the \
             overlap losers (groups.pool_chromatograms = false)"
        );
    }
    info!(
        groups = arts.len(),
        audit, "groups: psms_extracted stays per band (audit scans the band tables directly)"
    );
    let psms_path = d("psms_extracted.parquet");
    // A pooled table (or loser sets) an earlier run left here under other settings is not
    // this run's, and nothing would say so: take it away with its companions, so that neither
    // a later standalone stage nor a reader of the directory mistakes it for this run's.
    let stale = [
        (!pool_competed).then_some(&pooled_competed_path),
        (!write_competed_losers).then_some(&competed_losers_path),
        Some(if pool_chromatograms {
            &losers_path
        } else {
            &pooled_chrom_path
        }),
        (!pool_psms).then_some(&psms_path),
    ];
    for path in stale.into_iter().flatten() {
        crate::stages::delete_intermediate(path, "earlier run's pooled table")?;
    }
    let mut out = Pooled {
        seed: pooled_seed,
        psms: psms_path,
        psms_bands: arts.iter().map(|a| a.psms.clone()).collect(),
        // Filled in below, once the pool has found the overlap losers.
        chromatograms: Vec::new(),
        competed: if pool_competed {
            vec![pooled_competed_path.clone()]
        } else {
            arts.iter().map(|a| a.competed.clone()).collect()
        },
        competed_drops: Vec::new(),
        rt_model,
    };
    info!(stage = %"pool", groups = arts.len(), "run: stage start");
    let stats = pool::run_with_competed_losers(
        pool::PoolParams {
            bands: &arts,
            out_psms: pool_psms.then_some(out.psms.as_str()),
            out_chromatograms: pool_chromatograms.then_some(pooled_chrom_path.as_str()),
            out_losers: (!pool_chromatograms).then_some(losers_path.as_str()),
            out_competed: pool_competed.then_some(pooled_competed_path.as_str()),
            bands_disjoint,
        },
        write_competed_losers.then_some(competed_losers_path.as_str()),
    )
    .context("pooling the window groups")?;
    out.competed_drops = if pool_competed {
        vec![Vec::new()]
    } else {
        stats.competed_losers
    };
    out.chromatograms = if pool_chromatograms {
        vec![super::quant::ChromTable::whole(&pooled_chrom_path)]
    } else {
        arts.iter()
            .zip(&stats.losers)
            .map(|(a, drop)| super::quant::ChromTable {
                path: a.chromatograms.clone(),
                drop: drop.clone(),
            })
            .collect()
    };
    // The versions the pooled tables hold, read from them: they were spliced from the bands'
    // tables, so they are the bands' versions.
    let pooled_psms_schema = match (&stats.psms_hash, pool_psms) {
        (Some(_), true) => extract::psms_schema(&out.psms)?,
        _ => artifact::PSMS_EXTRACTED,
    };
    let pooled_chrom_schema = match &stats.chromatograms_hash {
        Some(_) => crate::chromatograms::recorded_schema(&pooled_chrom_path)?,
        None => artifact::CHROMATOGRAMS,
    };
    let pooled_artifacts = stats
        .psms_hash
        .clone()
        .filter(|_| pool_psms)
        .map(|h| {
            (
                artifact::PSMS_EXTRACTED.0,
                pooled_psms_schema,
                &out.psms,
                stats.psms,
                h,
            )
        })
        .into_iter()
        .chain(stats.chromatograms_hash.clone().map(|h| {
            (
                artifact::CHROMATOGRAMS.0,
                // Spliced from the bands' tables, which share one layout.
                pooled_chrom_schema,
                &pooled_chrom_path,
                stats.chromatograms,
                h,
            )
        }))
        .chain(stats.losers_written.clone().map(|w| {
            (
                artifact::OVERLAP_LOSERS.0,
                artifact::OVERLAP_LOSERS,
                &losers_path,
                w.rows,
                w.content_hash,
            )
        }))
        .chain(stats.competed_hash.clone().map(|h| {
            (
                artifact::PSMS_COMPETED.0,
                artifact::PSMS_COMPETED,
                &pooled_competed_path,
                stats.competed,
                h,
            )
        }));
    for (name, schema, path, rows, content_hash) in pooled_artifacts {
        // One hash for both the manifest record and the report beside the file, computed
        // by the pool while it spliced the table: these are the run's largest artifacts,
        // and a read-back would read all of it again.
        record_opt(
            g.man.as_deref_mut(),
            mumdia_io::record_artifact_with_hash(
                name,
                schema,
                path,
                rows,
                "pool",
                ch,
                content_hash.clone(),
            ),
        );
        ArtifactReport {
            logical_name: name.to_string(),
            schema_name: name.to_string(),
            schema_version: schema.1,
            stage: "pool".to_string(),
            rows,
            content_hash,
            params: json!({
                "window_groups": arts.len(),
                "calibration": "global",
            }),
            stats: BTreeMap::from([
                ("groups".to_string(), json!(arts.len())),
                (
                    "overlap_duplicates_removed".to_string(),
                    json!(stats.duplicates),
                ),
            ]),
            model_identity: None,
            elapsed_ms: t0.elapsed().as_millis(),
        }
        .write_for(path)?;
    }
    // The competed table's schema companion (`<table>.schema.json`) names the classifier's
    // columns; every band wrote the same one, so the first band's is the pool's.
    if pool_competed {
        let src = format!("{}.schema.json", arts[0].competed);
        if std::path::Path::new(&src).exists() {
            std::fs::copy(&src, format!("{pooled_competed_path}.schema.json"))
                .with_context(|| format!("copying {src} beside the pooled table"))?;
        }
    }
    // Band intermediates (`features.parquet`, `run.pin`, and `psms_extracted.parquet` when
    // `!audit`) are deleted immediately after `compete` inside `band_features` (`LPL-28`);
    // when `audit` is on, `run.rs` deletes `pooled.psms_bands` immediately after
    // `audit::run_multi` completes (`LPL-27`).
    info!(
        groups = arts.len(),
        duplicates = stats.duplicates,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "groups: done"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUN: RtRun<'static> = RtRun {
        out_dir: "out/run_b",
        bands: 63,
        q_train: 0.01,
    };

    fn configured(ppm: f64) -> impl Fn() -> Option<PlannedFragTol> {
        move || {
            Some(PlannedFragTol {
                ppm,
                learned: Some(false),
            })
        }
    }

    fn refusal(a: Anchors, frag_tol: impl Fn() -> Option<PlannedFragTol>) -> String {
        refuse_unbounded_rt(RUN, a, false, frag_tol)
            .unwrap_err()
            .to_string()
    }

    fn assert_contains(e: &str, needles: &[&str]) {
        for needle in needles {
            assert!(e.contains(needle), "{needle:?} not in: {e}");
        }
    }

    /// The decision is `rt_im_train::windows_unbounded`: zero or one anchor is unbounded, two
    /// are not, and only the unbounded case reads `groups.allow_unbounded_rt`.
    #[test]
    fn a_fit_on_fewer_than_two_anchors_is_refused_unless_allowed() {
        for n_train in [0usize, 1] {
            assert_eq!(unbounded_rt(n_train, false), UnboundedRt::Refused);
            assert_eq!(unbounded_rt(n_train, true), UnboundedRt::Allowed);
        }
        for n_train in [2usize, 3, 49, 50, 13_786] {
            assert_eq!(unbounded_rt(n_train, false), UnboundedRt::Bounded);
            assert_eq!(unbounded_rt(n_train, true), UnboundedRt::Bounded);
        }
        for n_train in 0..100 {
            assert_eq!(
                unbounded_rt(n_train, false) == UnboundedRt::Refused,
                rt_im_train::windows_unbounded(n_train),
                "n_train {n_train}"
            );
        }
    }

    /// A bounded fit passes without reading the masscal, an allowed unbounded one passes, and
    /// a refused one stops with a message that names the run and says what happened, what it
    /// costs and what to try: for the pooled seed, and for the pooled fit that lost the
    /// seed's anchors to the iRT.
    #[test]
    fn the_guard_stops_an_unbounded_fit_with_a_message_naming_the_key() {
        let unread = || -> Option<PlannedFragTol> { panic!("a bounded fit reads no masscal") };
        let ok = |a: Anchors, allow| refuse_unbounded_rt(RUN, a, allow, configured(20.0)).is_ok();
        assert!(refuse_unbounded_rt(RUN, Anchors::Seed(2), false, unread).is_ok());
        let bounded_fit = Anchors::Fit {
            n_train: 400,
            seed: Some(410),
        };
        assert!(refuse_unbounded_rt(RUN, bounded_fit, false, unread).is_ok());
        assert!(ok(Anchors::Seed(0), true));
        let lost = Anchors::Fit {
            n_train: 1,
            seed: Some(3),
        };
        assert!(ok(lost, true));

        // The pooled seed: the early check, before any retention-time step.
        let e = refusal(Anchors::Seed(0), configured(20.0));
        assert!(
            e.starts_with("groups: the retention-time windows would be unbounded in out/run_b.")
        );
        assert_contains(
            &e,
            &[
                "The pooled seed of the 63 bands has 0 target anchors",
                "rt_im_train.q_train = 0.01",
                "too few fragment calibrants",
                "the configured 20.0 ppm",
                "every candidate over the whole gradient",
                "no bound",
                "the library and its decoys",
                "search_seed.fragment_tol_ppm",
                "rt_im_train.anchor_q_ladder",
                "groups.window_groups = 1",
                "groups.allow_unbounded_rt = true",
            ],
        );

        // A fit that kept fewer anchors than its seed had: the exact check names the iRT, not
        // the seed.
        let e = refusal(lost, || {
            Some(PlannedFragTol {
                ppm: 9.5,
                learned: Some(true),
            })
        });
        assert!(
            e.starts_with("groups: the retention-time windows would be unbounded in out/run_b.")
        );
        assert_contains(
            &e,
            &[
                "The retention-time fit on the pooled seed of the 63 bands",
                "kept 1 of the seed's 3 confident target peptides",
                "no finite predicted iRT",
                "rt_im_train.anchor_x_filter",
                "the learned fragment tolerance of 9.5 ppm",
                "The rt-im-train warning above",
                "predicted_irt",
                "groups.allow_unbounded_rt = true",
            ],
        );
        assert!(!e.contains("library and its decoys"), "{e}");
        // A fit without the seed's count says how many anchors it had.
        let e = refusal(
            Anchors::Fit {
                n_train: 1,
                seed: None,
            },
            configured(20.0),
        );
        assert_contains(
            &e,
            &["The retention-time fit on the pooled seed of the 63 bands had 1 target anchor,"],
        );
        // Without a readable masscal the message leaves the tolerance out.
        let e = refusal(Anchors::Seed(1), || None);
        assert!(!e.contains("fragment tolerance of"), "{e}");
        assert!(!e.contains(" ppm"), "{e}");
        assert_contains(&e, &["has 1 target anchor (", "needs. Every band"]);
    }

    /// The tolerance in the message is the one extract would read from the masscal that
    /// `seed-pool` writes (`MassCal::to_json`), learned or the configured fallback, and
    /// extract's own fallback when there is no masscal.
    #[test]
    fn the_planned_fragment_tolerance_is_read_from_the_masscal() {
        let dir =
            std::env::temp_dir().join(format!("mumdia_groups_frag_tol_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
        let seed_cfg = mumdia_core::config::SearchSeedConfig::default();
        // Enough calibrants for a learned tolerance, and none at all.
        let devs: Vec<f64> = (0..500)
            .map(|i| 0.4 + ((i * 37 % 101) as f64 - 50.0) * 0.05)
            .collect();
        let dev_mz: Vec<f64> = (0..500).map(|i| 200.0 + i as f64).collect();
        let learned_cal = crate::masscal::MassCal::fit_from(&devs, &dev_mz, &seed_cfg);
        assert!(learned_cal.cal_passes > 0);
        let learned = path("learned.masscal.json");
        mumdia_io::json::write_json(&learned, &learned_cal.to_json()).unwrap();
        let uncal_cal = crate::masscal::MassCal::fit_from(&[], &[], &seed_cfg);
        assert_eq!(uncal_cal.cal_passes, 0);
        let uncal = path("uncal.masscal.json");
        mumdia_io::json::write_json(&uncal, &uncal_cal.to_json()).unwrap();
        assert_eq!(
            planned_frag_tol(&learned, 15.0),
            Some(PlannedFragTol {
                ppm: learned_cal.frag_tol_ppm,
                learned: Some(true)
            })
        );
        assert_eq!(
            planned_frag_tol(&uncal, 15.0),
            Some(PlannedFragTol {
                ppm: seed_cfg.fragment_tol_ppm,
                learned: Some(false)
            })
        );
        assert_eq!(
            planned_frag_tol(&path("absent.masscal.json"), 15.0),
            Some(PlannedFragTol {
                ppm: 15.0,
                learned: None
            })
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bound_group_parallel_respects_threads_chains_and_memory_headroom() {
        const GIB: u64 = 1 << 30;
        // Thread cap leaves one worker free.
        assert_eq!(bound_group_parallel(16, 8, 1, false, None, 0), 7);
        assert_eq!(bound_group_parallel(4, 1, 1, false, None, 0), 1);
        // Private pool (`pool_shared = false`): no double-division of threads across chains.
        assert_eq!(bound_group_parallel(8, 16, 4, false, None, 0), 8);
        // Shared global pool (`pool_shared = true`): divides threads by chains before leaving 1 free.
        assert_eq!(bound_group_parallel(8, 16, 4, true, None, 0), 3);
        assert_eq!(bound_group_parallel(8, 8, 4, true, None, 0), 1);
        // Memory headroom: floor(20 * 0.7 / (2 * 1.35)) = floor(14 / 2.7) = 5.
        assert_eq!(
            bound_group_parallel(8, 32, 1, false, Some(20 * GIB), 2 * GIB),
            5
        );
        // Chains in flight divide the fitted band count across concurrent runs in both modes.
        assert_eq!(
            bound_group_parallel(8, 32, 2, false, Some(20 * GIB), 2 * GIB),
            2
        );
        assert_eq!(
            bound_group_parallel(8, 32, 2, true, Some(20 * GIB), 2 * GIB),
            2
        );
        // Never drops below 1 even when memory is tight.
        assert_eq!(bound_group_parallel(8, 32, 4, true, Some(GIB), 10 * GIB), 1);
        // Unreadable memory or zero estimate keeps thread-capped request.
        assert_eq!(bound_group_parallel(8, 16, 2, false, None, 2 * GIB), 8);
        assert_eq!(bound_group_parallel(8, 16, 2, false, Some(20 * GIB), 0), 8);
    }

    #[test]
    fn should_adapt_bands_truth_table() {
        assert!(!should_adapt_bands(Some("prev/groups"), false, 8, true));
        assert!(!should_adapt_bands(None, true, 8, true));
        assert!(!should_adapt_bands(None, false, 0, false));
        assert!(should_adapt_bands(None, false, 8, false));
        assert!(should_adapt_bands(None, false, 0, true));
        assert!(should_adapt_bands(None, false, 8, true));
    }

    #[test]
    fn scans_cap_bytes_counts_allocated_capacity_over_len() {
        use crate::spectra::Ms1Scan;
        use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

        let mut peaks = Vec::with_capacity(16);
        peaks.push(Peak {
            mz: 400.0,
            intensity: 100.0,
        });
        assert!(crate::memlog::bytes_of_cap(&peaks) > crate::memlog::bytes_of(&peaks));

        let ms2 = Ms2Run::from_scans(&[Ms2Scan {
            scan_index: 0,
            rt_seconds: 10.0,
            window: IsolationWindow {
                lower_mz: 400.0,
                upper_mz: 425.0,
                target_mz: 412.5,
                im_lower: None,
                im_upper: None,
            },
            peaks,
            im: Some(vec![0.9]),
        }]);
        let ms1 = Ms1Run::from_scans(&[Ms1Scan {
            scan_index: 0,
            rt_seconds: 10.0,
            mz: vec![500.0, 501.0],
            intensity: vec![10.0, 20.0],
            im: Some(vec![0.8, 0.85]),
        }]);

        let (ms2_cap, ms1_cap) = runs_cap_bytes(&ms2, Some(&ms1));
        assert_eq!(ms2_cap, ms2.capacity_bytes());
        assert_eq!(ms1_cap, ms1.capacity_bytes());
        assert!(ms2_cap >= ms2.bytes_used());
        assert!(ms1_cap >= ms1.bytes_used());
        assert_eq!(runs_cap_bytes(&ms2, None), (ms2_cap, 0));

        // Debug fingerprint changes when im payload differs.
        #[cfg(debug_assertions)]
        {
            let ms2_im_changed = Ms2Run::from_scans(&[Ms2Scan {
                scan_index: 0,
                rt_seconds: 10.0,
                window: IsolationWindow {
                    lower_mz: 400.0,
                    upper_mz: 425.0,
                    target_mz: 412.5,
                    im_lower: None,
                    im_upper: None,
                },
                peaks: vec![Peak {
                    mz: 400.0,
                    intensity: 100.0,
                }],
                im: Some(vec![0.95]),
            }]);
            assert_ne!(
                scan_fingerprint(&ms2, Some(&ms1)),
                scan_fingerprint(&ms2_im_changed, Some(&ms1))
            );
        }
    }
}
