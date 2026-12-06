//! Stage S `mumdia search-seed`: a native broad DIA-aware seed search over the
//! inverted fragment index (docs/07_search_seed.md). Its purpose is calibration,
//! not final identification. It sits behind the file contract, so a Sage adapter
//! can replace it later; MVP uses a native Sage-lite hyperscore.
//!
//! Library-level decoys are the single source of truth (no separate engine
//! decoy generation), so target-decoy counting is never mixed-method.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{Context, Result};
use mumdia_core::config::{MatcherKind, SearchSeedConfig, SeedRtPrior};
use mumdia_core::schema::artifact;
use mumdia_io::report::{ArtifactReport, Written};
use mumdia_io::table::{write_table_hashed, Col};
use serde_json::json;
use tracing::{info, warn};

use crate::calibrate::Loess;
use crate::fdr::{
    count_targets_at_q, ln_factorial, target_decoy_q, target_decoy_q_by, target_decoy_q_split,
};
use crate::index::Library;
use crate::matchers::fragindex::{FragIndex, SeedScratch};
use crate::spectra::load_ms2;
use mumdia_core::types::{Ms2Scan, WindowKey};
use rayon::prelude::*;

pub struct SearchSeedParams<'a> {
    pub ms2: &'a str,
    pub library_precursors: &'a str,
    pub library_fragments: &'a str,
    pub out: &'a str,
    pub cfg: &'a SearchSeedConfig,
    pub bucket_size: usize,
    /// The precursor table is one isolation-window group's band, written with local ids
    /// `0..n` (`groups.window_groups`), and its fragments sit in the library-wide fragment
    /// table at ids `offset..offset + n`. The seed table is then in band-local ids. `None`
    /// is the ordinary whole-library search.
    pub fragment_offset: Option<u32>,
    /// `library_precursors` is the WHOLE library and this stage searches its rows
    /// `[first, first + n)`, loaded directly by row span (`Library::load_for_stage`):
    /// local ids `0..n`, fragments at library-wide ids `first..first + n`, outputs in local
    /// ids exactly as for a band file. A grouped run loads a band this way wherever nothing
    /// rewrites the band's precursor table, instead of writing the band out first.
    /// `fragment_offset` is then `None` (or `Some(first)`). `None` is the ordinary load.
    pub precursor_span: Option<(usize, usize)>,
    /// This run's MS2 scans, already decoded. A grouped search
    /// (`groups.window_groups > 1`) decodes the run once in `run_groups` and lends the
    /// same buffer to every band, because every band re-reads the whole run and only the
    /// library differs. `None` loads them from `ms2`, which is what a standalone
    /// `mumdia search-seed` and an ungrouped `run` do.
    ///
    /// Borrowed, never owned, and the stage only reads them: it takes a shared slice that
    /// it cannot write through, `load_ms2` has already sorted by retention time so it
    /// does not re-sort, `select_peaks` returns peak INDICES rather than truncating
    /// `scan.peaks`, and the mass recalibration this stage fits is written to
    /// `<out>.masscal.json` rather than applied to the peaks. So no band can leave a
    /// trace in the scans the next band sees.
    ///
    /// `select_peaks` is the one to watch. Truncating `scan.peaks` in place is the obvious
    /// way to stop rebuilding an index vector per scan per band, and it would hand the
    /// following band -- and extract, which shares the same buffer -- capped spectra. A
    /// 300-peak cap costs 60% of the peptides on a 50-window Orbitrap DIA run
    /// (docs/04_convert.md).
    ///
    /// An EMPTY slice does not mean "this run has no MS2". It means the caller has
    /// nothing to lend, and the stage decodes `ms2` itself.
    pub ms2_scans: Option<&'a [Ms2Scan]>,
    /// Also write `<out>.masscal.parquet`: the ppm deviation of every matched fragment of
    /// every calibrant PSM, keyed by LIBRARY-WIDE candidate id (see
    /// [`crate::masscal::Calibrants`]).
    ///
    /// Only a grouped run asks for it. A band's own fit is over its own ~2,000 deviations
    /// and its own `spectrum_q`, and combining the bands' fitted scalars is a wider
    /// tolerance than the estimator applied to the union (35% wider, measured; see
    /// [`crate::masscal`]), so `seed-pool` refits over the sidecars instead. Because the
    /// pooled q is not this band's q in either direction, the sidecar carries EVERY target
    /// PSM of the band, not only the ones this band's own q accepts, and `seed-pool`
    /// decides. The band's own `masscal.json` is unaffected: it is still fitted on its
    /// confident targets alone.
    ///
    /// An ungrouped run already fits on every deviation it has, writes no sidecar, and
    /// selects exactly the rows it always did.
    pub emit_calibrants: bool,
    /// Record `observed_im` for every PSM (targets and decoys) with `spectrum_q` at most this,
    /// not only for the confident targets, on spectra with 1/K0. Set by
    /// `rt_im_train.im_window_sizing = "seed_decoy_corrected"`
    /// (`RtImTrainConfig::seed_observed_im_q`), which sizes the 1/K0 window from them. `None`
    /// keeps the seed table exactly as before.
    pub observed_im_q: Option<f64>,
    /// `rt_im_train.relax_im_mass_anchors`
    /// (`RtImTrainConfig::seed_anchor_ladder`): on spectra with 1/K0, when this seed leaves
    /// rt-im-train too few retention-time anchors at `q_train` and the anchor cut relaxes
    /// through `anchor_q_ladder` (`rt_im_train::plan_from_best_q`, the rule `plan_anchors`
    /// applies to the written table), the mass calibrants and the observed 1/K0 of the
    /// anchors take every target below that relaxed cut as well as those at `fdr_seed`.
    /// `None`, a seed that reaches the cut, a run without 1/K0 and a band that writes
    /// calibrants for `seed-pool` keep the calibrants at `fdr_seed`, byte for byte.
    pub anchor_ladder: Option<&'a mumdia_core::config::RtImTrainConfig>,
    /// The library and index, already loaded ([`SeedLibrary::load`]) by a caller that
    /// seeds several runs against the same library (`run-experiment`), instead of each
    /// seed loading them again. It must be the one these params would load: same
    /// precursor and fragment tables, fragment offset, row span, matcher and fragment tolerance;
    /// anything else is refused rather than searched. `None` loads it here.
    pub library: Option<&'a SeedLibrary>,
}

/// A seed's library and fragment index, loaded once and lent to every seed that searches
/// the same library at the same configuration.
///
/// `run-experiment` seeds every run against one base library at one tolerance, and each
/// seed used to load the library and build the index again: identical arrays, rebuilt per
/// run. The lent copy is read-only; the seed never writes through it.
pub struct SeedLibrary {
    lib: Library,
    fidx: Option<FragIndex>,
    /// What it was built from, checked against every seed it is lent to.
    key: SeedLibraryKey,
}

#[derive(Clone, Debug, PartialEq)]
struct SeedLibraryKey {
    precursors: String,
    fragments: String,
    fragment_offset: Option<u32>,
    precursor_span: Option<(usize, usize)>,
    fragindex: bool,
    /// The index carries each posting's fragment ordinal, which
    /// `search_seed.count_fragments_once` reads ([`FragIndex::build_mz_only_with_ordinals`]).
    fragment_ordinals: bool,
    tol_bits: u64,
    bucket_size: usize,
}

impl SeedLibrary {
    /// Load the library a seed with these settings searches, and its index. On the
    /// fragindex matcher this is the m/z-only library and index: the seed reads neither
    /// predicted intensities nor fragment names (the hyperscore is a match count plus
    /// observed intensity, and the mass recalibration walks `frag_mz`), so neither the
    /// library nor the index holds the two payload columns, 12 bytes per fragment at the
    /// build peak ([`Library::load_mz_only_for_stage`], [`FragIndex::build_mz_only`]). They
    /// are still decoded and checked here exactly as the full load checks them, batch by
    /// batch, and discarded, so a library extract would refuse is refused by the seed, before
    /// any DeepLC step. The bucketed matcher keeps the full load, because `page_search` serves
    /// `idx_int` out of arrays built from the intensities.
    ///
    /// Under `search_seed.count_fragments_once` the fragindex index also carries each
    /// posting's fragment ordinal ([`FragIndex::build_mz_only_with_ordinals`], 2 bytes per
    /// posting), which the count-once accumulation keys on. With the key off it is the plain
    /// m/z-only index.
    ///
    /// `fragment_offset` and `precursor_span` select the rows exactly as for
    /// [`Library::load_for_stage`]: the whole table, a band file, or a row span of the
    /// whole table.
    pub fn load(
        precursors: &str,
        fragments: &str,
        fragment_offset: Option<u32>,
        precursor_span: Option<(usize, usize)>,
        cfg: &SearchSeedConfig,
        bucket_size: usize,
    ) -> Result<SeedLibrary> {
        let fragindex = matches!(cfg.matcher, MatcherKind::Fragindex);
        let fragment_ordinals = fragindex && cfg.count_fragments_once;
        let key = SeedLibraryKey {
            precursors: precursors.to_string(),
            fragments: fragments.to_string(),
            fragment_offset,
            precursor_span,
            fragindex,
            fragment_ordinals,
            tol_bits: cfg.fragment_tol_ppm.to_bits(),
            bucket_size,
        };
        if fragindex {
            let lib = Library::load_mz_only_for_stage(
                precursors,
                fragments,
                fragment_offset,
                precursor_span,
            )?;
            let fidx = if fragment_ordinals {
                FragIndex::build_mz_only_with_ordinals(&lib, cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm)
            };
            return Ok(SeedLibrary {
                lib,
                fidx: Some(fidx),
                key,
            });
        }
        let lib = Library::load_for_stage(
            precursors,
            fragments,
            fragment_offset,
            precursor_span,
            bucket_size,
            true,
        )?;
        Ok(SeedLibrary {
            lib,
            fidx: None,
            key,
        })
    }

    pub fn n_candidates(&self) -> usize {
        self.lib.n_candidates()
    }
}

#[derive(Clone)]
struct Best {
    score: f64,
    rt: f64,
    matched: u32,
    scan_index: u32,
}

pub fn run(p: SearchSeedParams) -> Result<u64> {
    run_hashed(p).map(|w| w.rows)
}

/// [`run`], returning the output's row count and the content hash its report records, so
/// an orchestrator can record the artifact without reading and hashing it again.
pub fn run_hashed(p: SearchSeedParams) -> Result<Written> {
    run_returning_scans(p).map(|(w, _)| w)
}

/// [`run_hashed`], handing back the MS2 scans when the stage decoded them itself (`None`
/// when the caller lent them). An orchestrator that runs extract on the same spectra with
/// nothing in between that needs the memory can lend them on instead of decoding the run
/// twice.
pub fn run_returning_scans(p: SearchSeedParams) -> Result<(Written, Option<Vec<Ms2Scan>>)> {
    let t0 = Instant::now();
    // `--out` must not be one of this stage's own inputs: every input is read
    // before the output is published, so writing over one replaces it and exits 0
    // (docs/31 F6). The shared guard existed and was wired into two stages.
    mumdia_io::refuse_output_over_input(
        p.out,
        &[
            ("--ms2", p.ms2),
            ("--lib-precursors", p.library_precursors),
            ("--lib-fragments", p.library_fragments),
        ],
    )?;
    let fragindex = matches!(p.cfg.matcher, MatcherKind::Fragindex);
    // Config validation refuses this; a configuration built in code is refused here too,
    // rather than silently counting every matching peak on the bucketed matcher.
    anyhow::ensure!(
        fragindex || !p.cfg.count_fragments_once,
        "search-seed: search_seed.count_fragments_once needs search_seed.matcher = fragindex"
    );
    // The calibrant ids are library-wide: local id plus where the band starts, which is the
    // fragment offset of a band file and the first row of a span.
    let gid_base = p
        .precursor_span
        .map(|(first, _)| first as u32)
        .or(p.fragment_offset)
        .unwrap_or(0);
    // The library and its fragment index, built once at the seed's fragment tolerance when
    // the fragindex backend is selected (see `SeedLibrary::load`), unless the caller lent
    // them.
    if let Some(shared) = p.library {
        let want = SeedLibraryKey {
            precursors: p.library_precursors.to_string(),
            fragments: p.library_fragments.to_string(),
            fragment_offset: p.fragment_offset,
            precursor_span: p.precursor_span,
            fragindex,
            fragment_ordinals: fragindex && p.cfg.count_fragments_once,
            tol_bits: p.cfg.fragment_tol_ppm.to_bits(),
            bucket_size: p.bucket_size,
        };
        if shared.key != want {
            anyhow::bail!(
                "search-seed: the lent seed library was built for {:?}, not for this seed \
                 ({want:?}); load the library for these settings instead",
                shared.key
            );
        }
    }
    let load_indexed = || -> Result<SeedLibrary> {
        SeedLibrary::load(
            p.library_precursors,
            p.library_fragments,
            p.fragment_offset,
            p.precursor_span,
            p.cfg,
            p.bucket_size,
        )
    };
    // Decoded here unless the caller lent its own copy (see `ms2_scans`). An empty lent
    // slice is not believed over the path: it means the caller had nothing to lend.
    let lent = p.ms2_scans.filter(|s| !s.is_empty());
    let decode = || -> Result<Option<Vec<Ms2Scan>>> {
        if lent.is_some() {
            return Ok(None);
        }
        let owned = load_ms2(p.ms2)?;
        if p.ms2_scans.is_some() && !owned.is_empty() {
            warn!(
                ms2 = p.ms2,
                scans = owned.len(),
                "search-seed: the caller lent an empty MS2 buffer for a run that has \
                 scans; decoding the artifact instead of searching nothing"
            );
        }
        Ok(Some(owned))
    };
    // On the fragindex path the spectra decode runs concurrently with the library load and
    // the index build: they are independent, and the scans are resident during the index
    // build either way, so the overlap does not raise the peak. The bucketed path keeps
    // them in sequence, because its library load builds a full sorted copy of every
    // fragment, and holding the scans through that transient would. The library's error,
    // if any, is still the one reported first.
    let (loaded, decoded) = if p.library.is_some() {
        (None, decode())
    } else if fragindex {
        let (l, d) = rayon::join(load_indexed, decode);
        (Some(l), d)
    } else {
        let loaded = load_indexed();
        let decoded = if loaded.is_ok() { decode() } else { Ok(None) };
        (Some(loaded), decoded)
    };
    let owned_library: Option<SeedLibrary> = loaded.transpose()?;
    let seed_library: &SeedLibrary = match (p.library, owned_library.as_ref()) {
        (Some(s), _) => s,
        (None, Some(s)) => s,
        (None, None) => unreachable!("the library loaded because nothing was lent"),
    };
    let lib: &Library = &seed_library.lib;
    let fidx: Option<&FragIndex> = seed_library.fidx.as_ref();
    let owned_scans: Option<Vec<Ms2Scan>> = decoded?;
    let scans: &[Ms2Scan] = match (lent, owned_scans.as_deref()) {
        (Some(s), _) => s,
        (None, Some(s)) => s,
        (None, None) => unreachable!("the decode ran because nothing was lent"),
    };
    info!(
        candidates = lib.n_candidates(),
        scans = scans.len(),
        "search-seed: loaded"
    );

    // Best-per-candidate PSM at the configured fragment tolerance, and once more at a wider
    // one when that finds too few confident targets (`search_seed.widen_tol_below`). The
    // bands of a grouped run keep the configured tolerance: `seed-pool` pools their
    // calibrants at one tolerance.
    // `search_seed.rt_prior`, when it can apply here; it then also decides the retry's count.
    let plan = rt_prior_plan(&p)?;
    let seed_irt = match &plan {
        PriorPlan::SeedRows(s) => Some(s),
        _ => None,
    };
    let mut prior = matches!(plan, PriorPlan::Library | PriorPlan::SeedRows(_));
    let mut prior_skip: Option<String> = match &plan {
        PriorPlan::Skip(why) => Some(why.to_string()),
        _ => None,
    };
    let (best, widened_cfg, widening) =
        search_with_widening(lib, fidx, scans, p.cfg, !p.emit_calibrants, prior, seed_irt);
    // The kept search's rows (already predicted when the retry's decision read them).
    if let Some(e) = seed_irt
        .filter(|s| !s.fill(&best, lib))
        .and_then(SeedRowIrt::failure)
    {
        // An explicit prior fails as any requested sidecar does; the diaPASEF default stands
        // down to the plain ranking, as it does without an interpreter.
        anyhow::ensure!(
            p.cfg.rt_prior_from_default,
            "search-seed: search_seed.rt_prior could not predict the seed rows' retention \
             times with DeepLC (the library's iRT is the native model's or a placeholder): {e}"
        );
        prior = false;
        prior_skip = Some(format!(
            "DeepLC could not predict the seed rows' retention times: {e}"
        ));
    }
    // The tolerance of the search that was kept, which the mass calibration, the observed
    // 1/K0 and the report below follow.
    let cfg: &SearchSeedConfig = widened_cfg.as_ref().unwrap_or(p.cfg);

    // Assemble PSM rows (best per candidate) and compute q-values.
    let (rows, q, prior_score, mut prior_report) = seed_q(&best, lib, p.cfg, prior, seed_irt);
    if let Some(why) = prior_skip {
        prior_report =
            Some(json!({ "mode": p.cfg.rt_prior, "skipped": why, "irt_source": "none" }));
    } else if let Some(r) = prior_report.as_mut() {
        // Where the fit's iRT came from: the library, or DeepLC on the seed's rows alone.
        r["irt_source"] = json!(if seed_irt.is_some() {
            "deeplc_seed_rows"
        } else {
            "library"
        });
        if let Some(s) = seed_irt {
            r["deeplc_peptidoforms"] = json!(s.irt.borrow().len());
            r["deeplc_s"] = json!(s.secs.get());
        }
    }
    if let Some(r) = &prior_report {
        if let Some(why) = r.get("skipped").and_then(|v| v.as_str()) {
            warn!(
                reason = why,
                "search-seed: search_seed.rt_prior is a no-op on this run"
            );
        } else {
            info!(
                targets_before = %r["targets_before"],
                targets_after = %r["targets_after"],
                window_s = %r["w_s"],
                mode = %r["mode"],
                off_curve_targets = %r["off_curve_targets"],
                off_curve_decoys = %r["off_curve_decoys"],
                demoted_baseline_targets = %r["demoted_baseline_targets"],
                plain_t1_t2_t5 = %r["plain_t1_t2_t5"],
                fits = r["iterations"].as_array().map_or(0, |a| a.len()),
                kept_fit = %r["kept_fit"],
                "search-seed: retention-time prior (search_seed.rt_prior)"
            );
        }
    }

    // One allocation per column instead of a growth sequence per column: the row count is
    // known, and these are the tables that make the seed's peak.
    let n_rows = rows.len();
    let mut cid_c = Vec::with_capacity(n_rows);
    let mut pform_c = Vec::with_capacity(n_rows);
    let mut charge_c = Vec::with_capacity(n_rows);
    let mut mz_c = Vec::with_capacity(n_rows);
    let mut base_c = Vec::with_capacity(n_rows);
    let mut prot_c = Vec::with_capacity(n_rows);
    // The label is the boolean, not a string that a later pass has to parse back into one.
    let mut is_dec: Vec<bool> = Vec::with_capacity(n_rows);
    let mut score_c = Vec::with_capacity(n_rows);
    let mut q_c = Vec::with_capacity(n_rows);
    let mut rt_c = Vec::with_capacity(n_rows);
    let mut matched_c = Vec::with_capacity(n_rows);
    let mut scan_c = Vec::with_capacity(n_rows);
    let mut irt_c = Vec::with_capacity(n_rows);
    for (i, (cid, b)) in rows.iter().enumerate() {
        let c = lib.cand(*cid);
        cid_c.push(*cid);
        pform_c.push(c.peptidoform.to_string());
        charge_c.push(c.charge);
        mz_c.push(c.precursor_mz);
        base_c.push(c.base_peptide_id);
        prot_c.push(c.protein.to_string());
        is_dec.push(c.is_decoy);
        // `soft`: the penalised score the q ranks by.
        score_c.push(prior_score.as_ref().map_or(b.score, |s| s[i]));
        q_c.push(q[i]);
        rt_c.push(b.rt);
        matched_c.push(b.matched as i32);
        scan_c.push(b.scan_index);
        irt_c.push(c.predicted_irt);
    }

    let n_at_1pct = count_targets_at_q(&q_c, &is_dec, p.cfg.fdr_seed);

    // Per-run fragment mass recalibration + learned tolerance
    // (docs/07_search_seed.md). Collect matched-fragment ppm deviations from
    // confident target PSMs; the median is the systematic offset, a high
    // percentile of the centered deviations sets the tolerance. Written to
    // <seed>.masscal.json and consumed by extract.
    let mut scan_by_index: HashMap<u32, &mumdia_core::types::Ms2Scan> = HashMap::new();
    for s in scans {
        scan_by_index.insert(s.scan_index, s);
    }
    let mut devs: Vec<f64> = Vec::new();
    // Fragment m/z paired to each ppm deviation, for the optional m/z-dependent
    // (LOESS) mass calibration. Used only when `mass_cal_loess` is set.
    let mut dev_mz: Vec<f64> = Vec::new();
    // The same deviations keyed by library-wide candidate id and scan, written beside the
    // masscal for a grouped run to pool. Stays empty otherwise.
    let mut calibrants = crate::masscal::Calibrants::default();
    // Spectra with per-peak 1/K0 (a diaPASEF run) give each confident target an observed
    // 1/K0, the anchor rt-im-train calibrates the library's `predicted_im` against: the
    // intensity-weighted median 1/K0 of its matched fragment peaks in its best scan.
    // Fragments inherit the precursor's mobility in diaPASEF, because the TIMS separation
    // precedes fragmentation. A matched peak is the calibrant's own nearest peak, counted
    // only within the search tolerance, not the wider calibrant collection window, so
    // random matches stay out. Without per-peak 1/K0 nothing is collected and the seed
    // table is v1, byte for byte (`artifact::seed_psms`).
    let has_im = scans.iter().any(|s| s.im.is_some());
    let mut obs_im_c: Vec<Option<f64>> = if has_im {
        vec![None; n_rows]
    } else {
        Vec::new()
    };
    let mut im_pts: Vec<(f64, f64)> = Vec::new();
    // The relaxed calibrant cut of `relax_im_mass_anchors`: the anchor count is the trigger,
    // not `masscal::MIN_CALIBRANTS`, so the mass calibration relaxes exactly when (and to
    // where) rt-im-train relaxes the RT and 1/K0 anchors, and a run's three calibrations
    // share one confident set. MIN_CALIBRANTS counts deviations (two or three PSMs) and stays
    // the estimator's own floor inside `MassCal::fit_from`.
    let relaxed_cut = p
        .anchor_ladder
        .filter(|_| has_im && !p.emit_calibrants)
        .and_then(|rt| {
            let mut best_q: HashMap<u32, f64> = HashMap::new();
            for i in 0..n_rows {
                // The rows `rt_im_train::best_target_q` reads back from the table.
                if is_dec[i] || !q[i].is_finite() || !score_c[i].is_finite() || !rt_c[i].is_finite()
                {
                    continue;
                }
                let e = best_q.entry(base_c[i]).or_insert(f64::INFINITY);
                if q[i] < *e {
                    *e = q[i];
                }
            }
            let plan = crate::stages::rt_im_train::plan_from_best_q(&best_q, rt);
            crate::stages::rt_im_train::relaxed_cut(rt, &plan)
        });
    if let Some(c) = relaxed_cut {
        info!(
            fdr_seed = p.cfg.fdr_seed,
            relaxed_q = c,
            "search-seed: too few retention-time anchors at q_train; the mass calibrants and the \
             anchors' observed 1/K0 follow the relaxed anchor cut \
             (rt_im_train.relax_im_mass_anchors)"
        );
    }
    for (i, (cid, b)) in rows.iter().enumerate() {
        if is_dec[i] {
            continue;
        }
        // This band's own calibrants, which are what its own `masscal.json` is fitted from.
        let confident = q[i] <= p.cfg.fdr_seed || relaxed_cut.is_some_and(|c| q[i] < c);
        // With the sidecar, EVERY target is offered to the pool on top of them (and never
        // to this band's own fit): the pooled q decides, and no band-local rule can know
        // in advance which of its targets the pooled q will accept (see
        // `crate::masscal`, "Every target is offered"). Without it, the loop selects
        // exactly what it always did: this band's confident targets.
        if !confident && !p.emit_calibrants {
            continue;
        }
        if let Some(scan) = scan_by_index.get(&b.scan_index) {
            let gid = cid.checked_add(gid_base).with_context(|| {
                format!("search-seed: candidate id {cid} overflows the band offset {gid_base}")
            })?;
            // m/z only: the predicted intensity and the fragment name are not part of the
            // mass calibration, and on the fragindex path they no longer exist.
            let mzs = lib.cand_frag_mz(*cid);
            // The calibrant collection window has to be at least as wide as the search
            // tolerance, or the deviation percentile that SETS the learned tolerance is
            // truncated by the collection window itself. A literal 50 ppm silently did
            // that on any wide-tolerance configuration: a TOF run searched at 100 ppm
            // could not observe a deviation beyond 50, so its p95 was bounded at 50 and
            // the learned tolerance came out too tight. The 50 ppm floor is kept for the
            // narrow-tolerance case, where a wider window would just admit noise.
            let collect_ppm = 50.0_f64.max(cfg.fragment_tol_ppm);
            for &fmz in mzs {
                // library m/z is stored f32; widen once, the value is unchanged
                let fmz = fmz as f64;
                // The nearest peak within the collection window, ties to the lower m/z
                // (`spectra::nearest_peak`, shared with `observed_im`).
                let nearest = crate::spectra::nearest_peak(&scan.peaks, fmz, collect_ppm);
                if let Some(j) = nearest {
                    let pp = mumdia_core::constants::ppm_diff(scan.peaks[j].mz as f64, fmz);
                    if confident {
                        devs.push(pp);
                        dev_mz.push(fmz);
                    }
                    if p.emit_calibrants {
                        calibrants.candidate_id.push(gid);
                        calibrants.scan_index.push(b.scan_index);
                        // f32 is the library's own storage width for a fragment m/z, and a
                        // ppm deviation is a few parts in 1e7 at f32 -- far below the
                        // resolution any percentile of these points has.
                        calibrants.frag_mz.push(fmz as f32);
                        calibrants.ppm.push(pp as f32);
                    }
                }
            }
            // The observed 1/K0 of the anchors.
            if confident && has_im {
                obs_im_c[i] = observed_im(scan, mzs, cfg.fragment_tol_ppm, &mut im_pts);
            }
        }
    }
    // `rt_im_train.im_window_sizing = "seed_decoy_corrected"`: the same observed 1/K0 for
    // every other PSM up to `observed_im_q`, targets and decoys, by the same rule (the
    // nearest peak to each library fragment, within the search tolerance). A separate pass,
    // so the loop above, and with it the mass calibration, is untouched; without 1/K0 in the
    // spectra nothing is added.
    if let Some(q_max) = p.observed_im_q.filter(|_| has_im) {
        for (i, (cid, b)) in rows.iter().enumerate() {
            if obs_im_c[i].is_some() || q[i].is_nan() || q[i] > q_max {
                continue;
            }
            let Some(scan) = scan_by_index.get(&b.scan_index) else {
                continue;
            };
            obs_im_c[i] = observed_im(
                scan,
                lib.cand_frag_mz(*cid),
                cfg.fragment_tol_ppm,
                &mut im_pts,
            );
        }
    }
    // Median offset + 95th-percentile-of-centered tolerance, with the optional robust
    // second pass and the optional m/z-dependent grid. The estimator lives in
    // `crate::masscal` because `seed-pool` fits the very same one over the pooled
    // deviations of a grouped run.
    let cal = crate::masscal::MassCal::fit_from(&devs, &dev_mz, cfg);
    let mut cal_json = cal.to_json();
    // Only when relaxed, so every other masscal.json is unchanged.
    if let Some(c) = relaxed_cut {
        cal_json["calibrant_q_relaxed"] = json!(c);
    }
    mumdia_io::json::write_json(&crate::masscal::json_path(p.out), &cal_json)?;
    // `(deviations, in-memory bytes, target rows)` of the sidecar, for the artifact report:
    // every target row of the band is offered, so this is what an at-scale run needs to
    // see to size the grouped seed phase (`crate::masscal` has the bound).
    let calibrant_stats = if p.emit_calibrants {
        let bytes = calibrants.bytes();
        let n_targets = is_dec.iter().filter(|d| !**d).count();
        let n_cal = crate::masscal::write_calibrants(p.out, calibrants)?;
        info!(
            calibrant_deviations = n_cal,
            calibrant_bytes = bytes,
            target_rows = n_targets,
            "search-seed: wrote the calibrant deviations for the pooled mass calibration"
        );
        Some((n_cal, bytes, n_targets))
    } else {
        None
    };
    info!(
        frag_ppm_offset = cal.frag_ppm_offset,
        frag_tol_learned = cal.frag_tol_ppm,
        cal_passes = cal.cal_passes,
        "search-seed: mass recalibration"
    );

    let n_obs_im = obs_im_c.iter().filter(|v| v.is_some()).count();
    let schema = artifact::seed_psms(has_im);
    let mut cols = vec![
        Col::U32("candidate_id".into(), cid_c),
        Col::Str("peptidoform".into(), pform_c),
        Col::I32("charge".into(), charge_c),
        Col::F64("precursor_mz".into(), mz_c),
        Col::U32("base_peptide_id".into(), base_c),
        Col::Str("protein".into(), prot_c),
        // Materialised here and nowhere else: the artifact's column is text, but the
        // engine never needed the strings for anything but the write itself. (A `Col`
        // variant over a two-valued dictionary would remove these too; that is a
        // mumdia-io change.)
        Col::Str("label".into(), label_column(&is_dec)),
        Col::F64("score".into(), score_c),
        Col::F64("spectrum_q".into(), q_c),
        Col::F64("observed_rt".into(), rt_c),
        Col::F32("predicted_irt".into(), irt_c),
        Col::I32("matched_peaks".into(), matched_c),
        Col::U32("scan_index".into(), scan_c),
    ];
    if has_im {
        cols.push(Col::OptF64("observed_im".into(), obs_im_c));
    }
    let seed_written = write_table_hashed(p.out, cols)?;
    let n = seed_written.rows;

    let elapsed = t0.elapsed().as_millis();
    let mut stats = std::collections::BTreeMap::new();
    stats.insert("psms".to_string(), json!(n));
    stats.insert(format!("targets_at_q{}", p.cfg.fdr_seed), json!(n_at_1pct));
    if has_im {
        stats.insert("with_observed_im".to_string(), json!(n_obs_im));
    }
    if let Some((n_cal, bytes, n_targets)) = calibrant_stats {
        stats.insert("calibrant_deviations".to_string(), json!(n_cal));
        stats.insert("calibrant_bytes".to_string(), json!(bytes));
        stats.insert("calibrant_target_rows".to_string(), json!(n_targets));
    }
    let report = ArtifactReport {
        logical_name: schema.0.to_string(),
        schema_name: schema.0.to_string(),
        schema_version: schema.1,
        stage: "search-seed".to_string(),
        rows: n,
        // Computed while the table was written.
        content_hash: seed_written.content_hash,
        params: {
            let mut v = json!({
                "fragment_tol_ppm": cfg.fragment_tol_ppm,
                "report_psms": p.cfg.report_psms,
                "min_matched_peaks": p.cfg.min_matched_peaks,
                "top_n_peaks": p.cfg.top_n_peaks,
                "fdr_seed": p.cfg.fdr_seed,
            });
            // Only when on, so a default report is unchanged.
            if p.cfg.count_fragments_once {
                v["count_fragments_once"] = json!(true);
            }
            // Only when asked for, so a default report is unchanged.
            if let Some(r) = &prior_report {
                v["rt_prior"] = r.clone();
            }
            // Only when the retry ran, so a seed that searched once reports as before.
            if let Some(w) = &widening {
                v["widen_tol"] = json!({
                    "base_fragment_tol_ppm": w.base_tol,
                    "base_confident": w.base_confident,
                    "wide_fragment_tol_ppm": w.wide_tol,
                    "wide_confident": w.wide_confident,
                    "adopted": w.adopted,
                });
            }
            v
        },
        stats,
        model_identity: Some("native-seed-hyperscore-v1".to_string()),
        elapsed_ms: elapsed,
    };
    report.write_for(p.out)?;

    info!(
        psms = n,
        confident = n_at_1pct,
        elapsed_ms = elapsed,
        "search-seed: done"
    );
    drop(owned_library);
    Ok((report.written(), owned_scans))
}

/// Best-per-candidate PSM at `cfg.fragment_tol_ppm`. The fragindex path (`idx`, built at
/// that tolerance) parallelizes across isolation-window groups (each scan belongs to exactly
/// one window, so groups are independent) and is bit-identical to the serial path via a
/// deterministic per-candidate merge; the bucketed path stays serial.
fn search_best(
    lib: &Library,
    idx: Option<&FragIndex>,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
) -> HashMap<u32, Best> {
    if let Some(idx) = idx {
        return seed_fragindex_windows(idx, scans, cfg);
    }
    let mut best: HashMap<u32, Best> = HashMap::new();
    for scan in scans {
        let (lo, hi) = lib.candidate_range(scan.window.lower_mz, scan.window.upper_mz);
        if hi <= lo {
            continue;
        }
        let peak_idx = select_peaks(scan, cfg.top_n_peaks);
        let mut acc: HashMap<u32, (u32, f64)> = HashMap::new();
        for &pidx in &peak_idx {
            let peak = &scan.peaks[pidx];
            let inten = peak.intensity as f64;
            // Observed m/z is stored f32; widen once, the value is unchanged.
            let obs_mz = peak.mz as f64;
            lib.page_search(obs_mz, cfg.fragment_tol_ppm, lo, hi, |cid, _mz, _pi| {
                let e = acc.entry(cid).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += inten;
            });
        }
        let mut scored: Vec<(u32, f64, u32)> = acc
            .into_iter()
            .filter(|(_, v)| v.0 as usize >= cfg.min_matched_peaks)
            .map(|(cid, v)| (cid, hyperscore(v.0, v.1), v.0))
            .collect();
        scored.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(a.1, b.1).then(a.0.cmp(&b.0)));
        scored.truncate(cfg.report_psms);
        for (cid, score, matched) in scored {
            let entry = best.entry(cid).or_insert(Best {
                score: f64::NEG_INFINITY,
                rt: 0.0,
                matched: 0,
                scan_index: 0,
            });
            if score > entry.score {
                *entry = Best {
                    score,
                    rt: scan.rt_seconds,
                    matched,
                    scan_index: scan.scan_index,
                };
            }
        }
    }
    best
}

/// The targets of `best` that pass `cfg.fdr_seed` by the seed's own q, computed as the stage
/// computes it for its table ([`seed_q`], with the retention-time prior when `prior`).
fn confident_targets(
    best: &HashMap<u32, Best>,
    lib: &Library,
    cfg: &SearchSeedConfig,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
) -> usize {
    let (rows, q, _, _) = seed_q(best, lib, cfg, prior, seed_irt);
    let is_dec: Vec<bool> = rows
        .iter()
        .map(|(c, _)| lib.is_decoy[*c as usize])
        .collect();
    count_targets_at_q(&q, &is_dec, cfg.fdr_seed)
}

/// The seed's rows (best PSM per candidate, in candidate order), their target-decoy q, the
/// score to write when the retention-time prior changed it (`soft`), and the prior's report
/// ([`rt_prior`]). Without the prior the q is exactly what the stage always wrote.
type SeedRows<'b> = (
    Vec<(u32, &'b Best)>,
    Vec<f64>,
    Option<Vec<f64>>,
    Option<serde_json::Value>,
);
fn seed_q<'b>(
    best: &'b HashMap<u32, Best>,
    lib: &Library,
    cfg: &SearchSeedConfig,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
) -> SeedRows<'b> {
    let mut rows: Vec<(u32, &Best)> = best.iter().map(|(k, v)| (*k, v)).collect();
    rows.sort_by_key(|(cid, _)| *cid);
    let sd: Vec<(f64, bool)> = rows
        .iter()
        .map(|(cid, b)| (b.score, lib.is_decoy[*cid as usize]))
        .collect();
    let q = target_decoy_q(&sd);
    // A failed DeepLC call leaves the plain ranking (the caller reports it).
    if !prior || seed_irt.is_some_and(|s| !s.fill(best, lib)) {
        return (rows, q, None, None);
    }
    let (score, is_dec): (Vec<f64>, Vec<bool>) = sd.into_iter().unzip();
    let rt: Vec<f64> = rows.iter().map(|(_, b)| b.rt).collect();
    let irt: Vec<f64> = rows
        .iter()
        .map(|(c, _)| match seed_irt {
            Some(s) => s.of(lib.peptidoform(*c)),
            None => lib.cand(*c).predicted_irt as f64,
        })
        .collect();
    let (q, score, report) = rt_prior(&score, &is_dec, &rt, &irt, q, cfg);
    (rows, q, score, Some(report))
}

/// What `search_seed.rt_prior` does on this seed.
enum PriorPlan<'a> {
    /// Off (or `auto` unresolved, in a standalone stage).
    Off,
    /// A no-op, for this reason.
    Skip(&'static str),
    /// The fit reads the library's iRT.
    Library,
    /// The fit reads DeepLC's iRT of the seed's rows ([`SeedRowIrt`]).
    SeedRows(SeedRowIrt<'a>),
}

/// The plan for `search_seed.rt_prior` on this seed. A library whose iRT is the native
/// model's or the placeholder of a deferred DeepLC pass (a FASTA build under
/// `predict_frag.defer_deeplc_to_multihead`) orders peptides too loosely for the prior, so
/// DeepLC predicts the seed's rows instead; without an interpreter an explicit prior is an
/// error and the diaPASEF default a no-op.
fn rt_prior_plan<'a>(p: &SearchSeedParams) -> Result<PriorPlan<'a>> {
    // `auto` reaches a standalone stage unresolved and reads as `off`.
    if p.cfg.rt_prior.is_off() {
        return Ok(PriorPlan::Off);
    }
    // Config validation refuses a grouped run; a band built in code is skipped here.
    if p.emit_calibrants {
        return Ok(PriorPlan::Skip(
            "a band of a grouped run: seed-pool re-estimates q over the bands",
        ));
    }
    if !library_irt_is_native(p.library_precursors) {
        return Ok(PriorPlan::Library);
    }
    match &p.cfg.rt_prior_deeplc {
        Some((python, script_dir)) => {
            let script = crate::sidecar::resolve_script(script_dir, "deeplc_worker.py");
            let workdir = std::path::Path::new(p.out)
                .parent()
                .map(|d| d.to_string_lossy().into_owned())
                .filter(|d| !d.is_empty())
                .unwrap_or_else(|| ".".to_string());
            let python = python.clone();
            Ok(PriorPlan::SeedRows(SeedRowIrt::new(Box::new(
                move |peps: &[String]| {
                    let ids: Vec<u32> = (0..peps.len() as u32).collect();
                    let out = crate::sidecar::run_deeplc(&python, &script, &workdir, &ids, peps)?;
                    Ok(ids
                        .iter()
                        .map(|i| out.get(i).copied().unwrap_or(f32::NAN))
                        .collect())
                },
            ))))
        }
        None => {
            anyhow::ensure!(
                p.cfg.rt_prior_from_default,
                "search-seed: search_seed.rt_prior = {:?} on a library whose iRT is the native \
                 model's or a deferred DeepLC placeholder needs a DeepLC interpreter \
                 (predict_frag.deeplc_python) to predict the seed rows' retention times; set \
                 one, or search_seed.rt_prior = off",
                p.cfg.rt_prior
            );
            Ok(PriorPlan::Skip(
                "the library's iRT is the native model's (or its placeholder for a deferred \
                 DeepLC prediction) and no DeepLC interpreter is configured to predict the seed \
                 rows' (predict_frag.deeplc_python)",
            ))
        }
    }
}

/// DeepLC's iRT for the seed's rows, standing in for a native or placeholder library iRT in
/// the prior's fit only: the library table and the seed table's `predicted_irt` are not
/// changed. One prediction per unique peptidoform of the rows searched, targets and decoys
/// alike, requested in sorted order and kept across the tolerance retry, which asks only for
/// the peptidoforms its wider search adds.
/// Predicts the given peptidoforms' iRT, one value per input (NaN: none).
type PredictIrt<'a> = Box<dyn Fn(&[String]) -> Result<Vec<f32>> + 'a>;

struct SeedRowIrt<'a> {
    /// Predicts the given peptidoforms, one value per input (NaN: none).
    predict: PredictIrt<'a>,
    irt: RefCell<HashMap<String, f32>>,
    failed: RefCell<Option<String>>,
    secs: Cell<f64>,
}

impl<'a> SeedRowIrt<'a> {
    fn new(predict: PredictIrt<'a>) -> Self {
        Self {
            predict,
            irt: RefCell::new(HashMap::new()),
            failed: RefCell::new(None),
            secs: Cell::new(0.0),
        }
    }

    /// Predict the peptidoforms of `best`'s rows not predicted yet. False once a call failed.
    fn fill(&self, best: &HashMap<u32, Best>, lib: &Library) -> bool {
        if self.failed.borrow().is_some() {
            return false;
        }
        let missing: Vec<String> = {
            let have = self.irt.borrow();
            let set: BTreeSet<&str> = best
                .keys()
                .map(|&c| lib.peptidoform(c))
                .filter(|p| !have.contains_key(*p))
                .collect();
            set.into_iter().map(str::to_string).collect()
        };
        if missing.is_empty() {
            return true;
        }
        let t = Instant::now();
        info!(
            peptidoforms = missing.len(),
            "search-seed: predicting the seed rows' retention times with DeepLC for the \
             retention-time prior (the library's iRT is the native model's or a placeholder)"
        );
        match (self.predict)(&missing) {
            Ok(v) if v.len() == missing.len() => {
                self.irt.borrow_mut().extend(missing.into_iter().zip(v));
                self.secs.set(self.secs.get() + t.elapsed().as_secs_f64());
                true
            }
            Ok(v) => {
                *self.failed.borrow_mut() = Some(format!(
                    "{} predictions for {} peptidoforms",
                    v.len(),
                    missing.len()
                ));
                false
            }
            Err(e) => {
                *self.failed.borrow_mut() = Some(format!("{e:#}"));
                false
            }
        }
    }

    /// The predicted iRT of `peptidoform`; NaN, which the prior leaves alone, without one.
    fn of(&self, peptidoform: &str) -> f64 {
        self.irt
            .borrow()
            .get(peptidoform)
            .map_or(f64::NAN, |&v| v as f64)
    }

    fn failure(&self) -> Option<String> {
        self.failed.borrow().clone()
    }
}

/// The library's `<precursors>.report.json` names the native retention-time model, which is
/// also the placeholder a FASTA build writes when the multi-head calibration will re-predict
/// every row (`predict_frag.defer_deeplc_to_multihead`). A library without a readable report
/// (an imported one) is taken as usable.
fn library_irt_is_native(precursors: &str) -> bool {
    mumdia_io::json::read_json::<serde_json::Value>(&format!("{precursors}.report.json"))
        .ok()
        .and_then(|r| r["model_identity"].as_str().map(str::to_string))
        .is_some_and(|m| m.starts_with(crate::predict::NATIVE_RT))
}

/// Span of the prior's LOESS: the retention-time calibration's default.
const RT_PRIOR_SPAN: f64 = 0.3;
/// Bisquare robustness passes of the prior's LOESS: its first fit set is label-blind and
/// holds random matches.
const RT_PRIOR_ROBUST_ITERS: usize = 2;
/// Fit rows above this are subsampled by a fixed stride: the robust LOESS is quadratic in
/// its rows, and a refit on a bulk run's confident targets would otherwise dominate the seed.
const RT_PRIOR_MAX_FIT_ROWS: usize = 3000;

/// One fit of the retention-time prior and the ranking it leads to.
struct PriorFit {
    fit_rows: usize,
    /// Median absolute residual of the fit rows, seconds.
    s: f64,
    /// `filter`: the window half-width; `soft`: where the penalty starts. Seconds.
    w: f64,
    q: Vec<f64>,
    /// `soft`: the penalised score.
    score: Option<Vec<f64>>,
    /// Targets at q 1, 2 and 5% ([`RT_PRIOR_CUTS`]).
    t: [usize; 3],
    /// Rows beyond `w` (`filter`: out of the pool; `soft`: penalised).
    off_targets: usize,
    off_decoys: usize,
}

impl PriorFit {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "fit_rows": self.fit_rows,
            "s_s": self.s,
            "w_s": self.w,
            "t1": self.t[0],
            "t2": self.t[1],
            "t5": self.t[2],
            "off_curve_targets": self.off_targets,
            "off_curve_decoys": self.off_decoys,
        })
    }
}

/// The seed's columns the prior reads: score, decoy flag, observed RT, predicted iRT.
type PriorCols<'a> = (&'a [f64], &'a [bool], &'a [f64], &'a [f64]);

/// Fit observed RT on predicted iRT over the rows `fit` and re-rank every row by its
/// residual: `soft` subtracts `lambda * decoy_sd * max(0, |res| / s - c)` from its score,
/// `filter` takes it out of the q pool (q 1) when `|res| > k * s`; q is then recomputed with
/// the seed's own kernel. A row without a finite residual (no predicted iRT) is left alone.
/// `Err` names why the fit is degenerate.
fn prior_fit(
    fit: &[usize],
    cols: PriorCols,
    decoy_sd: f64,
    cfg: &SearchSeedConfig,
) -> Result<PriorFit, &'static str> {
    let (score, is_dec, rt, irt) = cols;
    let stride = fit.len().div_ceil(RT_PRIOR_MAX_FIT_ROWS).max(1);
    let xs: Vec<f64> = fit.iter().step_by(stride).map(|&i| irt[i]).collect();
    let ys: Vec<f64> = fit.iter().step_by(stride).map(|&i| rt[i]).collect();
    let spread = |v: &[f64]| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    if !(spread(&xs) > 0.0 && spread(&ys) > 0.0) {
        return Err("the fit rows have no spread in predicted iRT or observed RT");
    }
    let curve = Loess::fit_robust(&xs, &ys, RT_PRIOR_SPAN, 200, RT_PRIOR_ROBUST_ITERS);
    let mut abs: Vec<f64> = xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| (y - curve.predict(*x)).abs())
        .collect();
    let s = crate::stats::median(&mut abs);
    if !(s.is_finite() && s > 0.0) {
        return Err("the median absolute residual of the fit is zero");
    }
    let n = score.len();
    let res: Vec<f64> = (0..n)
        .map(|i| (rt[i] - curve.predict(irt[i])).abs() / s)
        .collect();
    let soft = cfg.rt_prior == SeedRtPrior::Soft;
    let edge = if soft { cfg.rt_prior_c } else { cfg.rt_prior_k };
    // `x > edge` is false for a NaN residual, which is left alone.
    let off = |i: usize| res[i] > edge;
    let (q, new_score) = if soft {
        let pen: Vec<f64> = (0..n)
            .map(|i| {
                if off(i) {
                    score[i] - cfg.rt_prior_lambda * decoy_sd * (res[i] - edge)
                } else {
                    score[i]
                }
            })
            .collect();
        (target_decoy_q_split(&pen, is_dec), Some(pen))
    } else {
        let kept: Vec<usize> = (0..n).filter(|&i| !off(i)).collect();
        let qk = target_decoy_q_by(kept.len(), |j| (score[kept[j]], is_dec[kept[j]]));
        let mut q = vec![1.0; n];
        for (j, &i) in kept.iter().enumerate() {
            q[i] = qk[j];
        }
        (q, None)
    };
    let off_decoys = (0..n).filter(|&i| off(i) && is_dec[i]).count();
    let off_all = (0..n).filter(|&i| off(i)).count();
    Ok(PriorFit {
        fit_rows: fit.len(),
        s,
        w: edge * s,
        t: cut_counts(&q, is_dec),
        off_targets: off_all - off_decoys,
        off_decoys,
        q,
        score: new_score,
    })
}

/// The q cuts the prior is judged at: targets at q 1, 2 and 5%.
const RT_PRIOR_CUTS: [f64; 3] = [0.01, 0.02, 0.05];

fn cut_counts(q: &[f64], is_dec: &[bool]) -> [usize; 3] {
    RT_PRIOR_CUTS.map(|c| count_targets_at_q(q, is_dec, c))
}

/// `search_seed.rt_prior` (docs/07_search_seed.md, "Retention-time prior"): the seed's q,
/// and under `soft` its penalised score, re-ranked by distance from a self-calibrated
/// iRT-to-RT curve, and the report block. The first fit is over the `rt_prior_n_start`
/// best-scoring rows, labels unseen (ties by row, the q kernel's order); each of up to
/// `rt_prior_max_iter` refits is over the targets at `rt_prior_q_fit` under the previous
/// fit's ranking, and the refits stop early only when that set is smaller than
/// `rt_prior_n_start` (or its fit is degenerate). The fit with the largest `T1 + T2 + T5`
/// (targets at q 1, 2 and 5%) is kept, the earliest on a tie, and written: there is no
/// fallback to the plain ranking. Fewer usable rows than `rt_prior_n_start`, no decoy spread (`soft`) or a
/// degenerate first fit return the plain ranking with a `skipped` reason.
fn rt_prior(
    score: &[f64],
    is_dec: &[bool],
    rt: &[f64],
    irt: &[f64],
    q0: Vec<f64>,
    cfg: &SearchSeedConfig,
) -> (Vec<f64>, Option<Vec<f64>>, serde_json::Value) {
    let n_start = cfg.rt_prior_n_start;
    let soft = cfg.rt_prior == SeedRtPrior::Soft;
    let plain = cut_counts(&q0, is_dec);
    let mut report = if soft {
        json!({ "mode": "soft", "lambda": cfg.rt_prior_lambda, "c": cfg.rt_prior_c })
    } else {
        json!({ "mode": "filter", "k": cfg.rt_prior_k })
    };
    report["n_start"] = json!(n_start);
    report["q_fit"] = json!(cfg.rt_prior_q_fit);
    report["max_iter"] = json!(cfg.rt_prior_max_iter);
    report["targets_before"] = json!(count_targets_at_q(&q0, is_dec, cfg.fdr_seed));
    report["plain_t1_t2_t5"] = json!(plain);
    let skip = |mut report: serde_json::Value, why: &str| {
        report["skipped"] = json!(why);
        (q0.clone(), None, report)
    };
    // The penalty's unit: the robust spread of the decoys' scores, which carries across runs
    // where a fixed hyperscore unit does not.
    let mut decoy_scores: Vec<f64> = (0..score.len())
        .filter(|&i| is_dec[i] && score[i].is_finite())
        .map(|i| score[i])
        .collect();
    let centre = crate::stats::median(&mut decoy_scores);
    let mut dev: Vec<f64> = decoy_scores.iter().map(|v| (v - centre).abs()).collect();
    let decoy_sd = 1.4826 * crate::stats::median(&mut dev);
    if soft {
        if !(decoy_sd.is_finite() && decoy_sd > 0.0) {
            return skip(
                report,
                "the decoy scores have no spread to scale the penalty by",
            );
        }
        report["decoy_sd"] = json!(decoy_sd);
    }
    let usable = |i: usize| score[i].is_finite() && rt[i].is_finite() && irt[i].is_finite();
    let mut order: Vec<usize> = (0..score.len()).filter(|&i| usable(i)).collect();
    if order.len() < n_start {
        return skip(
            report,
            "fewer usable seed rows than search_seed.rt_prior_n_start",
        );
    }
    order.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(score[a], score[b]).then(a.cmp(&b)));
    order.truncate(n_start);
    let fit = |rows: &[usize]| prior_fit(rows, (score, is_dec, rt, irt), decoy_sd, cfg);
    let mut fits = match fit(&order) {
        Ok(f) => vec![f],
        Err(why) => return skip(report, why),
    };
    while fits.len() <= cfg.rt_prior_max_iter {
        let last = &fits[fits.len() - 1];
        let rows: Vec<usize> = (0..score.len())
            .filter(|&i| !is_dec[i] && last.q[i] <= cfg.rt_prior_q_fit && usable(i))
            .collect();
        if rows.len() < n_start {
            break;
        }
        let Ok(next) = fit(&rows) else { break };
        fits.push(next);
    }
    // The largest T1 + T2 + T5, the earliest fit on a tie: one count alone sits on the cliff
    // a single decoy can move.
    let sum = |f: &PriorFit| f.t.iter().sum::<usize>();
    let kept = (0..fits.len()).fold(0, |k, i| if sum(&fits[i]) > sum(&fits[k]) { i } else { k });
    report["iterations"] = json!(fits.iter().map(PriorFit::to_json).collect::<Vec<_>>());
    report["kept_fit"] = json!(kept);
    let best = fits.swap_remove(kept);
    report["targets_after"] = json!(count_targets_at_q(&best.q, is_dec, cfg.fdr_seed));
    report["w_s"] = json!(best.w);
    report["off_curve_targets"] = json!(best.off_targets);
    report["off_curve_decoys"] = json!(best.off_decoys);
    // The plain ranking's confident targets the prior demotes: where the library iRT
    // disagrees with the observed RT, which the multi-head calibration downstream corrects.
    report["demoted_baseline_targets"] = json!((0..score.len())
        .filter(|&i| !is_dec[i] && q0[i] <= cfg.fdr_seed && best.q[i] > cfg.fdr_seed)
        .count());
    // No fallback: the kept fit is written even when it has fewer targets than the plain
    // ranking, which `plain_t1_t2_t5` beside the fit's own counts makes visible.
    (best.q, best.score, report)
}

/// What the tolerance retry did (`search_seed.widen_tol_below`).
#[derive(Clone, Debug, PartialEq)]
struct Widening {
    base_tol: f64,
    base_confident: usize,
    wide_tol: f64,
    wide_confident: usize,
    adopted: bool,
}

/// [`search_best`] at the configured tolerance and, when that finds fewer than
/// `cfg.widen_tol_below` confident targets and `allow` is set, once more at
/// `fragment_tol_ppm x widen_tol_factor` on the same library (the fragindex path builds an
/// index at the wider tolerance for that search and drops it afterwards). The wider search
/// is kept only when it finds more confident targets. Returns the kept search, its
/// configuration when it is the wider one (`None`: the configured one), and what the retry
/// did (`None`: no retry).
fn search_with_widening(
    lib: &Library,
    idx: Option<&FragIndex>,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
    allow: bool,
    prior: bool,
    seed_irt: Option<&SeedRowIrt>,
) -> (
    HashMap<u32, Best>,
    Option<SearchSeedConfig>,
    Option<Widening>,
) {
    let best = search_best(lib, idx, scans, cfg);
    if !allow || cfg.widen_tol_below == 0 {
        return (best, None, None);
    }
    let base_confident = confident_targets(&best, lib, cfg, prior, seed_irt);
    if base_confident >= cfg.widen_tol_below {
        return (best, None, None);
    }
    let mut wide_cfg = cfg.clone();
    wide_cfg.fragment_tol_ppm = cfg.fragment_tol_ppm * cfg.widen_tol_factor;
    let wide_best = {
        let wide_idx = idx.map(|_| {
            if cfg.count_fragments_once {
                FragIndex::build_mz_only_with_ordinals(lib, wide_cfg.fragment_tol_ppm)
            } else {
                FragIndex::build_mz_only(lib, wide_cfg.fragment_tol_ppm)
            }
        });
        search_best(lib, wide_idx.as_ref(), scans, &wide_cfg)
    };
    let wide_confident = confident_targets(&wide_best, lib, cfg, prior, seed_irt);
    let w = Widening {
        base_tol: cfg.fragment_tol_ppm,
        base_confident,
        wide_tol: wide_cfg.fragment_tol_ppm,
        wide_confident,
        adopted: wide_confident > base_confident,
    };
    if w.adopted {
        warn!(
            base_fragment_tol_ppm = w.base_tol,
            base_confident = w.base_confident,
            wide_fragment_tol_ppm = w.wide_tol,
            wide_confident = w.wide_confident,
            widen_tol_below = cfg.widen_tol_below,
            "search-seed: too few confident targets at the configured fragment tolerance; \
             the search at the wider tolerance found more and is used. The fragment m/z of \
             this run are probably off by about the configured tolerance; the mass \
             calibration below measures the offset"
        );
        (wide_best, Some(wide_cfg), Some(w))
    } else {
        info!(
            base_fragment_tol_ppm = w.base_tol,
            base_confident = w.base_confident,
            wide_fragment_tol_ppm = w.wide_tol,
            wide_confident = w.wide_confident,
            "search-seed: too few confident targets at the configured fragment tolerance, \
             and no more at the wider one; the configured search is kept"
        );
        (best, None, Some(w))
    }
}

/// A seed PSM's observed 1/K0: the intensity-weighted median 1/K0 of the nearest peak to
/// each library fragment within `max(50, tol)` ppm (ties to the lower m/z,
/// `spectra::nearest_peak`, as the mass calibration collects them), kept when within the
/// search tolerance `tol`. `None` for a scan without 1/K0 or without such a peak. `pts` is
/// scratch space. The anchors and the decoy-corrected 1/K0 window sizing both take it.
fn observed_im(
    scan: &Ms2Scan,
    frag_mz: &[f32],
    tol: f64,
    pts: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    let im = scan.im.as_deref()?;
    pts.clear();
    for &fmz in frag_mz {
        let fmz = fmz as f64;
        if let Some(j) = crate::spectra::nearest_peak(&scan.peaks, fmz, 50.0_f64.max(tol)) {
            let pp = mumdia_core::constants::ppm_diff(scan.peaks[j].mz as f64, fmz);
            if pp.abs() <= tol {
                pts.push((im[j] as f64, scan.peaks[j].intensity as f64));
            }
        }
    }
    crate::stats::weighted_median(pts)
}

/// Peak indices to probe for a scan: the `top_n` most intense (index-ascending
/// re-sort keeps the obs_sum accumulation order deterministic), or all peaks when
/// `top_n == 0` or the scan is small.
fn select_peaks(scan: &Ms2Scan, top_n: usize) -> Vec<usize> {
    if top_n > 0 && scan.peaks.len() > top_n {
        let mut idx: Vec<usize> = (0..scan.peaks.len()).collect();
        // A total order over distinct indices (NaN last), so the `top_n` first of a
        // selection are the `top_n` first of the full sort this replaced.
        idx.select_nth_unstable_by(top_n, |&a, &b| {
            crate::stats::cmp_desc_nan_last_f32(scan.peaks[a].intensity, scan.peaks[b].intensity)
                .then(a.cmp(&b))
        });
        idx.truncate(top_n);
        idx.sort_unstable();
        idx
    } else {
        (0..scan.peaks.len()).collect()
    }
}

/// The seed artifact's `label` column, built from the boolean the library already carries.
///
/// It used to be the other way round: the column was assembled as `Vec<String>` while the
/// rows were walked and the `is_decoy` vector was then rebuilt by comparing each of those
/// strings to `"decoy"`, which is a full extra pass over the rows to recover a bit that
/// `Candidate::is_decoy` had all along.
fn label_column(is_decoy: &[bool]) -> Vec<String> {
    is_decoy
        .iter()
        .map(|&d| if d { "decoy" } else { "target" }.to_string())
        .collect()
}

/// The schema a seed table on disk records: version 2 when it carries `observed_im`, else
/// version 1 (`artifact::seed_psms`). Read from the parquet footer, so an orchestrator
/// records the version the stage actually wrote, not a constant.
pub fn seed_schema(path: &str) -> Result<(&'static str, u32)> {
    let has_im = mumdia_io::table::column_names(path)?
        .iter()
        .any(|c| c == "observed_im");
    Ok(artifact::seed_psms(has_im))
}

/// The `(lower_mz, upper_mz)` `convert` writes for an MS2 scan whose reported isolation
/// window is zero-width or whose precursor is missing (`convert.rs`, "AIF / all-ion"). It is
/// a property of the SCAN, so it reads the same on every band of a grouped search.
const FULL_RANGE_WINDOW: (f64, f64) = (0.0, 1.0e6);

/// True when the run mixes the full-range isolation window with narrow ones, which is the
/// signature of a scan that lost its isolation window: [`FULL_RANGE_WINDOW`] is what
/// `convert` substitutes. Every window full-range is a legitimate all-ion acquisition and
/// none is an ordinary run, so only the mixture is worth a warning.
///
/// This test, unlike the candidate-width ratio below, reads the same under a grouped search.
/// A full-range window resolves to the WHOLE loaded band, and so does the band's own
/// isolation window, so on a band the two widths are equal and no ratio can separate them.
fn has_stray_full_range_window(windows: &[(f64, f64)]) -> bool {
    let n = windows.iter().filter(|&&w| w == FULL_RANGE_WINDOW).count();
    n > 0 && n < windows.len()
}

/// What the per-worker scratch sizing and the width warning read off the window groups.
struct WindowSurvey {
    /// Median candidate-window width over the SERVED groups; 1 when none is served.
    median: usize,
    /// Widest served candidate window, or `None` when no group is served.
    widest: Option<usize>,
    /// Groups this search serves, of `total`.
    served: usize,
    total: usize,
}

/// Candidate-window widths over the window groups THIS search actually serves, from each
/// group's `(lo, hi)` candidate range.
///
/// The MEDIAN is the sizing statistic, not the widest and certainly not the library. The
/// scratch is indexed window-relative and grows on demand, so an underestimate costs a
/// reallocation while an overestimate costs 16 B x width per rayon worker up front.
///
/// The max is the wrong statistic because one window can be the whole library:
/// [`FULL_RANGE_WINDOW`] resolves to every candidate. So a single malformed or all-ion scan
/// in an otherwise 50-window run sized every worker's scratch to the library -- 877 MB per
/// worker on the profiled 54.8M-candidate library, about 28 GB of commit charge on 32 cores,
/// for arrays a worker inside one narrow window never touches.
///
/// Groups that select nothing (`hi <= lo`) are EXCLUDED from the widths, which is the same
/// test the worker uses to skip a group, and counted instead: `served` against `total`.
/// Under an isolation-window-group search the library is one m/z band while the run's
/// windows are all of them, so with 63 bands 62 of every 63 groups select nothing and
/// contributed a width of 1. The median was then 1 on every band and `widest > 8 * median`
/// fired on every band, printing a warning about a zero-width or missing isolation window
/// once per band for a run that has no such scan.
///
/// `served`/`total` is what keeps the correction from becoming a memory regression: see
/// [`initial_scratch_width`].
///
/// Widths are collected in group order and then sorted, so the value is deterministic.
fn window_survey(ranges: &[(u32, u32)]) -> WindowSurvey {
    let mut widths: Vec<usize> = ranges
        .iter()
        .filter(|(lo, hi)| hi > lo)
        .map(|(lo, hi)| hi.saturating_sub(*lo) as usize + 1)
        .collect();
    widths.sort_unstable();
    let median = widths.get(widths.len() / 2).copied().unwrap_or(1).max(1);
    WindowSurvey {
        median,
        widest: widths.last().copied(),
        served: widths.len(),
        total: ranges.len(),
    }
}

/// Width each rayon leaf's [`SeedScratch`] is allocated with before it knows which groups it
/// drew.
///
/// `map_init` runs its initialiser once per LEAF, not once per thread, and it runs before
/// the leaf sees a group, so a leaf that draws only unserved groups pays the allocation and
/// then returns empty. Where every group is served -- an ungrouped search -- the eager size
/// is what the leaf's first `accumulate` would have grown it to anyway, so sizing it up
/// front costs nothing and saves the reallocation. Where most groups are NOT served it is
/// pure waste, and that is exactly the banded search this survey was corrected for: the
/// library is one m/z band while the scans are all of them, so 62 of 63 groups are unserved
/// and eager sizing would commit 16 B x band width on every leaf (about 14 MB per worker on
/// the profiled 54.8M-candidate library over 63 bands, roughly 445 MB across 32 workers)
/// for arrays nearly all of them never touch.
///
/// So: the served median when a majority of groups is served, one slot otherwise. The leaf
/// that does draw work still reaches the same size through `SeedScratch::ensure`, in one
/// amortised reallocation.
fn initial_scratch_width(survey: &WindowSurvey) -> usize {
    if survey.served * 2 > survey.total {
        survey.median
    } else {
        1
    }
}

/// fragindex seed over isolation-window groups, in parallel. Each scan belongs to
/// exactly one isolation window, so grouping scans by window gives independent
/// parallel units (the candidate axis overlaps between adjacent windows, handled by
/// the deterministic per-candidate merge below). Bit-identical to the serial
/// best-per-candidate: within a group scans run RT-ascending with strictly-greater
/// update (earliest-RT max), and the cross-group merge keeps `max hyperscore, tie ->
/// earliest RT, tie -> min scan_index`, which equals the serial global earliest-RT max.
fn seed_fragindex_windows(
    idx: &FragIndex,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
) -> HashMap<u32, Best> {
    seed_fragindex_windows_chunked(
        idx,
        scans,
        cfg,
        rayon::current_num_threads(),
        SEED_MIN_CHUNK_SCANS,
    )
}

/// Fewest scans a seed task holds when a window group is split (see [`seed_chunk_plan`]).
const SEED_MIN_CHUNK_SCANS: usize = 32;

/// The seed's parallel tasks: `(group, start, end)` over `group_vec[group][start..end]`, for
/// the SERVED groups only, in group order and, within a group, in RT order.
///
/// The unit used to be one isolation-window group, which is one task per window. A banded
/// search (`groups.window_groups`) loads one m/z band and so serves only the one to three
/// windows over it: its whole probe phase ran on that many threads, whatever `--threads`
/// was (the 63-band immunopeptidomics plan covers 114 windows; the 100-band HYE plan has
/// three per band). Groups are therefore split into contiguous scan chunks when the served
/// scans would give fewer than about four tasks per thread, never below `min_chunk` scans.
/// An ungrouped run serves every window and usually has enough groups already, so its
/// groups mostly stay whole.
fn seed_chunk_plan(
    sizes: &[usize],
    served: &[bool],
    threads: usize,
    min_chunk: usize,
) -> Vec<(usize, usize, usize)> {
    let total: usize = sizes
        .iter()
        .zip(served)
        .filter(|(_, s)| **s)
        .map(|(n, _)| *n)
        .sum();
    let target = (4 * threads.max(1)).max(1);
    let chunk = total.div_ceil(target).max(min_chunk).max(1);
    let mut tasks = Vec::new();
    for (g, (&n, &s)) in sizes.iter().zip(served).enumerate() {
        if !s || n == 0 {
            continue;
        }
        let pieces = n.div_ceil(chunk);
        for k in 0..pieces {
            // Near-equal pieces: the first `n % pieces` get one scan more.
            let a = k * n / pieces;
            let b = (k + 1) * n / pieces;
            if b > a {
                tasks.push((g, a, b));
            }
        }
    }
    tasks
}

/// [`seed_fragindex_windows`] with the task plan's inputs explicit, so a test can force
/// every group into many chunks and compare against one task per group.
fn seed_fragindex_windows_chunked(
    idx: &FragIndex,
    scans: &[Ms2Scan],
    cfg: &SearchSeedConfig,
    threads: usize,
    min_chunk: usize,
) -> HashMap<u32, Best> {
    use std::collections::BTreeMap;
    // Group scan indices by window; BTreeMap keys give a deterministic group order
    // (the merge is order-independent anyway, being a total-order max).
    let mut groups: BTreeMap<WindowKey, Vec<usize>> = BTreeMap::new();
    for (si, scan) in scans.iter().enumerate() {
        groups.entry(scan.window.key()).or_default().push(si);
    }
    let group_vec: Vec<Vec<usize>> = groups.into_values().collect();
    let group_windows: Vec<(f64, f64)> = group_vec
        .iter()
        .filter_map(|ids| ids.first())
        .map(|&si| {
            let w = &scans[si].window;
            (w.lower_mz, w.upper_mz)
        })
        .collect();
    let ranges: Vec<(u32, u32)> = group_windows
        .iter()
        .map(|&(lo, hi)| idx.candidate_range(lo, hi))
        .collect();
    let survey = window_survey(&ranges);
    // Two diagnostics, in order of how much each actually establishes.
    //
    // 1. A scan that lost its isolation window is recognisable from the WINDOW: convert
    //    substitutes the full m/z range, so a run mixing full-range groups with narrow ones
    //    contains such a scan whatever library happens to be loaded. This is the test that
    //    survives a grouped search, where the ratio below cannot fire at all -- a
    //    full-range window resolves to the whole loaded band, and so does the band's own
    //    isolation window, so on a band the two widths are equal.
    // 2. Otherwise, a window covering far more candidates than the median is still worth a
    //    word even when the window itself is well formed (an unusually wide quadrupole
    //    setting, or a library whose m/z range sits inside one window), before anyone
    //    wonders why extraction is slow. Under a grouped search this second test sees only
    //    the in-band groups, so it reports on this band, which is all it can honestly say.
    if has_stray_full_range_window(&group_windows) {
        warn!(
            full_range_windows = group_windows
                .iter()
                .filter(|&&w| w == FULL_RANGE_WINDOW)
                .count(),
            window_groups = group_windows.len(),
            "search-seed: some isolation windows are the full m/z range that convert \
             writes for a scan with a zero-width or missing isolation window, while others \
             are narrow. An all-ion acquisition makes EVERY window full-range; a mixture \
             means those scans lost their isolation window"
        );
    } else if let Some(widest) = survey.widest {
        if widest > 8 * survey.median {
            warn!(
                median_window_candidates = survey.median,
                widest_window_candidates = widest,
                library_candidates = idx.n_cand(),
                "search-seed: one isolation window covers far more candidates than the \
                 median of the window groups this search serves. An all-ion acquisition \
                 does this legitimately"
            );
        }
    }

    let scratch_width = initial_scratch_width(&survey);
    // Served groups only, split into RT-contiguous chunks when there are too few to fill
    // the threads (`seed_chunk_plan`). A group outside the loaded library range returns
    // nothing and gets no task.
    let sizes: Vec<usize> = group_vec.iter().map(|ids| ids.len()).collect();
    let served: Vec<bool> = ranges.iter().map(|(lo, hi)| hi > lo).collect();
    let tasks = seed_chunk_plan(&sizes, &served, threads, min_chunk);
    let chunk_partials: Vec<(usize, HashMap<u32, Best>)> = tasks
        .par_iter()
        .map_init(
            || SeedScratch::with_min_count(scratch_width, cfg.min_matched_peaks),
            |scratch, &(g, a, b)| {
                let ids = &group_vec[g][a..b];
                let (lo, hi) = ranges[g];
                let mut local: HashMap<u32, Best> = HashMap::new();
                for &si in ids {
                    let scan = &scans[si];
                    let peak_idx = select_peaks(scan, cfg.top_n_peaks);
                    let peaks: Vec<(f64, f32)> = peak_idx
                        .iter()
                        .map(|&pi| (scan.peaks[pi].mz as f64, scan.peaks[pi].intensity))
                        .collect();
                    if cfg.count_fragments_once {
                        scratch.accumulate_count_once(idx, &peaks, lo, hi);
                    } else {
                        scratch.accumulate(idx, &peaks, lo, hi);
                    }
                    // The candidates that reached `min_matched_peaks`, which the scratch
                    // collected as they reached it (`SeedScratch::qualified`) instead of
                    // this loop filtering every candidate the scan touched. They come in a
                    // different order than `touched`, and the sort below is a total order
                    // over unique candidate ids (score, then id), so the scored list, and
                    // what `truncate` keeps of it, are unchanged.
                    let mut scored: Vec<(u32, f64, u32)> = scratch
                        .qualified()
                        .iter()
                        .map(|&cid| {
                            (
                                cid,
                                hyperscore(scratch.count(cid), scratch.obs_sum(cid)),
                                scratch.count(cid),
                            )
                        })
                        .collect();
                    scored.sort_by(|a, b| {
                        crate::stats::cmp_desc_nan_last_f64(a.1, b.1).then(a.0.cmp(&b.0))
                    });
                    scored.truncate(cfg.report_psms);
                    for (cid, score, matched) in scored {
                        let e = local.entry(cid).or_insert(Best {
                            score: f64::NEG_INFINITY,
                            rt: 0.0,
                            matched: 0,
                            scan_index: 0,
                        });
                        if score > e.score {
                            *e = Best {
                                score,
                                rt: scan.rt_seconds,
                                matched,
                                scan_index: scan.scan_index,
                            };
                        }
                    }
                }
                (g, local)
            },
        )
        .collect();
    // A group's chunks merge back in chunk order with the same strictly-greater rule the
    // walk over the group applies scan by scan, so an earlier chunk keeps an exact tie:
    // the group's partial is what one task over all its scans would have produced.
    let mut partials: Vec<Vec<(u32, Best)>> = Vec::new();
    let mut current: Option<(usize, HashMap<u32, Best>)> = None;
    for (g, part) in chunk_partials {
        match &mut current {
            Some((cg, acc)) if *cg == g => {
                for (cid, b) in part {
                    match acc.get_mut(&cid) {
                        Some(e) if b.score > e.score => *e = b,
                        Some(_) => {}
                        None => {
                            acc.insert(cid, b);
                        }
                    }
                }
            }
            _ => {
                if let Some((_, acc)) = current.take() {
                    partials.push(acc.into_iter().collect());
                }
                current = Some((g, part));
            }
        }
    }
    if let Some((_, acc)) = current {
        partials.push(acc.into_iter().collect());
    }

    // Deterministic cross-group merge (total order, so independent of group/thread order).
    let mut best: HashMap<u32, Best> = HashMap::new();
    // By value: each group's partial is freed as it is merged.
    for part in partials {
        for (cid, b) in part {
            let better = match best.get(&cid) {
                None => true,
                Some(e) => {
                    b.score > e.score
                        || (b.score == e.score && b.rt < e.rt)
                        || (b.score == e.score && b.rt == e.rt && b.scan_index < e.scan_index)
                }
            };
            if better {
                best.insert(cid, b);
            }
        }
    }
    best
}

/// Sage-style hyperscore: ln(matched!) + ln(1 + summed matched intensity).
fn hyperscore(matched: u32, sum_obs: f64) -> f64 {
    ln_factorial(matched) + (1.0 + sum_obs).ln()
}

#[cfg(test)]
mod survey_tests {
    use super::{
        has_stray_full_range_window, initial_scratch_width, label_column, window_survey,
        FULL_RANGE_WINDOW,
    };

    fn window_width_stats(ranges: &[(u32, u32)]) -> (usize, Option<usize>) {
        let s = window_survey(ranges);
        (s.median, s.widest)
    }

    #[test]
    fn window_width_stats_ignores_the_groups_this_band_does_not_serve() {
        // A grouped search loads ONE m/z band of the library and sees the run's whole
        // window list, so every group outside the band resolves to an empty candidate
        // range. With 63 bands that is 62 empty groups against one real one; counting the
        // empty groups as width 1 put the median at 1 (scratch sized to a single slot,
        // resized on first use) and made `widest > 8 * median` true on every band, so the
        // zero-width-isolation-window warning fired 63 times per run for a run with no such
        // scan.
        let mut ranges = vec![(0u32, 0u32); 62];
        ranges.push((1000, 6000));
        let (median, widest) = window_width_stats(&ranges);
        assert_eq!((median, widest), (5001, Some(5001)));
        // ... which is what the guard needs in order not to fire.
        assert!(widest.unwrap() <= 8 * median);
    }

    #[test]
    fn window_width_stats_is_the_median_of_the_served_groups_and_still_flags_an_outlier() {
        // Widths 11, 11, 11, and one group covering the library: the median is still 11 and
        // the outlier is still reported. Order-independent, and the empty groups mixed in
        // change neither answer.
        let ranges = [(0, 10), (100, 110), (0, 0), (50, 60), (0, 5_000_000)];
        let (median, widest) = window_width_stats(&ranges);
        assert_eq!((median, widest), (11, Some(5_000_001)));
        assert!(widest.unwrap() > 8 * median);
        // No group selects anything: nothing to size from, nothing to warn about.
        assert_eq!(window_width_stats(&[(7, 7), (0, 0)]), (1, None));
        assert_eq!(window_width_stats(&[]), (1, None));
    }

    #[test]
    fn a_band_that_serves_one_group_of_many_is_not_sized_from_the_band_width() {
        // `map_init` runs its initialiser once per rayon LEAF and before the leaf knows
        // which groups it drew, so sizing the scratch from the served median would commit
        // 16 B x band width on every leaf while only the leaf holding the one in-band group
        // ever touches it. The correction to the median must not turn into that.
        let mut banded = vec![(0u32, 0u32); 62];
        banded.push((1000, 871_000));
        let survey = window_survey(&banded);
        assert_eq!((survey.served, survey.total), (1, 63));
        assert_eq!(
            survey.median, 870_001,
            "the warning still reads the band width"
        );
        assert_eq!(
            initial_scratch_width(&survey),
            1,
            "62 of 63 leaves would allocate a band they never probe"
        );

        // An ungrouped search serves every group, and there the eager size is what the
        // leaf's first `accumulate` would have grown it to anyway.
        let plain = window_survey(&[(0, 10), (100, 110), (50, 60)]);
        assert_eq!((plain.served, plain.total), (3, 3));
        assert_eq!(initial_scratch_width(&plain), 11);
        // One dead window among live ones does not tip the majority.
        let mostly = window_survey(&[(0, 10), (100, 110), (7, 7), (50, 60)]);
        assert_eq!(initial_scratch_width(&mostly), 11);
        // Nothing served at all: one slot, and `SeedScratch::ensure` never runs.
        assert_eq!(initial_scratch_width(&window_survey(&[])), 1);
    }

    #[test]
    fn a_stray_full_range_window_is_flagged_from_the_window_and_not_from_the_width() {
        // convert maps a zero-width or missing isolation window to the full m/z range, so
        // the malformed scan is visible in the window itself. The candidate-width ratio
        // that used to carry this warning cannot see it under a grouped search: the
        // full-range window resolves to the WHOLE loaded band, and so does the band's own
        // isolation window, so the two served widths are equal and `widest > 8 * median`
        // is false. The band below is 5,001 candidates wide and serves exactly those two
        // groups.
        let banded_ranges = [(1000u32, 6000u32), (1000, 6000)];
        let banded = window_survey(&banded_ranges);
        assert_eq!(banded.widest, Some(5001));
        assert!(
            banded.widest.unwrap() <= 8 * banded.median,
            "the width ratio is silent on a band, which is the false negative"
        );
        // The window test is not, and it does not consult the library at all.
        let mut banded_windows = vec![(500.0f64, 510.0f64); 62];
        banded_windows.push(FULL_RANGE_WINDOW);
        assert!(has_stray_full_range_window(&banded_windows));

        // A genuine all-ion acquisition is every window full-range: legitimate, silent.
        assert!(!has_stray_full_range_window(&[
            FULL_RANGE_WINDOW,
            FULL_RANGE_WINDOW
        ]));
        // An ordinary run has none.
        assert!(!has_stray_full_range_window(&[
            (500.0, 510.0),
            (510.0, 520.0)
        ]));
        assert!(!has_stray_full_range_window(&[]));
        // A wide-but-not-full window is not this warning's business; the width ratio keeps
        // it.
        assert!(!has_stray_full_range_window(&[
            (500.0, 510.0),
            (0.0, 2000.0)
        ]));
    }

    #[test]
    fn label_column_is_the_boolean_the_old_code_parsed_back_out_of_it() {
        // The artifact text is unchanged, and the boolean the stage uses is now its source
        // rather than its product: `is_decoy` -> column -> `l == "decoy"` is the identity.
        let is_dec = [false, true, true, false];
        let col = label_column(&is_dec);
        assert_eq!(col, vec!["target", "decoy", "decoy", "target"]);
        let round_trip: Vec<bool> = col.iter().map(|l| l == "decoy").collect();
        assert_eq!(round_trip, is_dec);
        assert!(label_column(&[]).is_empty());
    }
}

#[cfg(test)]
mod peak_selection_tests {
    use super::select_peaks;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};

    fn scan(n: usize) -> Ms2Scan {
        Ms2Scan {
            scan_index: 0,
            rt_seconds: 0.0,
            window: IsolationWindow {
                target_mz: 0.0,
                lower_mz: 0.0,
                upper_mz: 2_000.0,
                im_lower: None,
                im_upper: None,
            },
            peaks: (0..n)
                .map(|i| Peak {
                    mz: 100.0 + i as f32,
                    intensity: i as f32,
                })
                .collect(),
            im: None,
        }
    }

    #[test]
    fn zero_selects_all_and_seed_cap_keeps_only_top_intensity_peaks() {
        let s = scan(305);
        assert_eq!(select_peaks(&s, 0), (0..305).collect::<Vec<_>>());
        assert_eq!(select_peaks(&s, 300), (5..305).collect::<Vec<_>>());
    }

    /// The selection is the full sort's (intensity descending, index ascending on a tie),
    /// truncated: checked on intensities with many ties across the cut.
    #[test]
    fn the_selection_is_the_full_sorts_on_tied_intensities() {
        let mut s = scan(400);
        for (i, p) in s.peaks.iter_mut().enumerate() {
            p.intensity = ((i * 37) % 11) as f32;
        }
        for top_n in [1, 7, 150, 399] {
            let mut want: Vec<usize> = (0..400).collect();
            want.sort_by(|&a, &b| {
                s.peaks[b]
                    .intensity
                    .total_cmp(&s.peaks[a].intensity)
                    .then(a.cmp(&b))
            });
            want.truncate(top_n);
            want.sort_unstable();
            assert_eq!(select_peaks(&s, top_n), want, "top_n {top_n}");
        }
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::{seed_chunk_plan, seed_fragindex_windows_chunked, Best};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::SearchSeedConfig;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use std::collections::HashMap;

    #[test]
    fn the_chunk_plan_covers_every_served_scan_once_and_skips_the_rest() {
        let sizes = [100usize, 0, 7, 1_000, 3];
        let served = [true, true, false, true, true];
        for (threads, min) in [(1usize, 32usize), (8, 32), (64, 1), (1, usize::MAX)] {
            let tasks = seed_chunk_plan(&sizes, &served, threads, min);
            for (g, &n) in sizes.iter().enumerate() {
                let mine: Vec<&(usize, usize, usize)> = tasks.iter().filter(|t| t.0 == g).collect();
                if !served[g] || n == 0 {
                    assert!(mine.is_empty(), "group {g} has no task");
                    continue;
                }
                // Contiguous, in order, covering 0..n exactly once.
                assert_eq!(mine[0].1, 0);
                assert_eq!(mine.last().unwrap().2, n);
                assert!(mine.windows(2).all(|w| w[0].2 == w[1].1));
                if min != usize::MAX {
                    assert!(mine.iter().all(|t| t.2 - t.1 >= min.min(n)));
                }
            }
            // Groups appear in order, which the in-group merge relies on.
            assert!(tasks.windows(2).all(|w| w[0].0 <= w[1].0));
        }
        // Enough tasks on one served group to occupy the threads.
        let one = seed_chunk_plan(&[4_000], &[true], 32, 32);
        assert_eq!(one.len(), 125);
        // Many groups already: one task each.
        let many = seed_chunk_plan(&[50; 400], &[true; 400], 32, 32);
        assert_eq!(many.len(), 400);
    }

    fn lib_from(cands: &[(Vec<f64>, f64)]) -> Library {
        let mut frag_mz = Vec::new();
        let mut frag_int = Vec::new();
        let mut frag_name_id: Vec<u16> = Vec::new();
        let mut cs = Vec::new();
        for (i, (frags, pmz)) in cands.iter().enumerate() {
            let start = frag_mz.len();
            for &mz in frags {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: *pmz,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: String::new(),
                frag_start: start,
                n_frag: frags.len(),
            });
        }
        Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()])
    }

    fn bits(m: &HashMap<u32, Best>) -> Vec<(u32, u64, u64, u32, u32)> {
        let mut v: Vec<_> = m
            .iter()
            .map(|(c, b)| {
                (
                    *c,
                    b.score.to_bits(),
                    b.rt.to_bits(),
                    b.matched,
                    b.scan_index,
                )
            })
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn a_chunked_seed_is_the_one_task_per_window_seed_exactly() {
        // Two windows of 60 candidates each, 600 scans. Every scan carries fragments of a
        // few candidates of its window; scans repeat with the same peaks at a later RT and
        // at the SAME RT, so the chunk merge meets exact score ties and has to keep the
        // earlier scan, as the scan-by-scan walk does.
        let mut cands = Vec::new();
        for i in 0..120usize {
            let pmz = if i < 60 {
                410.0 + i as f64
            } else {
                520.0 + (i - 60) as f64
            };
            let frags: Vec<f64> = (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect();
            cands.push((frags, pmz));
        }
        let lib = lib_from(&cands);
        let idx = FragIndex::build(&lib, 20.0);
        let window = |a: bool| IsolationWindow {
            target_mz: if a { 450.0 } else { 550.0 },
            lower_mz: if a { 400.0 } else { 500.0 },
            upper_mz: if a { 500.0 } else { 600.0 },
            im_lower: None,
            im_upper: None,
        };
        let mut scans = Vec::new();
        for s in 0..600usize {
            // Scans 4k and 4k+1 are window A, 4k+2 and 4k+3 window B, and the two scans of
            // a pair carry the same peaks: exact score ties inside one window.
            let key = s / 4;
            let in_a = (s / 2) % 2 == 0;
            let base = if in_a { 0 } else { 60 };
            let mut peaks: Vec<Peak> = Vec::new();
            for j in 0..4usize {
                let c = base + (key * 7 + j * 11) % 60;
                for k in 0..(4 + j % 3) {
                    peaks.push(Peak {
                        mz: cands[c].0[k] as f32,
                        intensity: (100 + key % 17 * 10 + j) as f32,
                    });
                }
            }
            peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
            scans.push(Ms2Scan {
                scan_index: s as u32,
                // Some tied pairs share one RT, the rest are a scan apart.
                rt_seconds: (s / 3) as f64 * 2.0,
                window: window(in_a),
                peaks,
                im: None,
            });
        }
        let cfg = SearchSeedConfig {
            min_matched_peaks: 3,
            ..Default::default()
        };
        let whole = seed_fragindex_windows_chunked(&idx, &scans, &cfg, 1, usize::MAX);
        assert!(!whole.is_empty(), "the fixture must produce seed PSMs");
        for (threads, min) in [(64usize, 1usize), (8, 5), (3, 32)] {
            let chunked = seed_fragindex_windows_chunked(&idx, &scans, &cfg, threads, min);
            assert_eq!(
                bits(&chunked),
                bits(&whole),
                "threads {threads}, chunk floor {min}"
            );
        }
        // A library holding only window B's candidates: window A is unserved and gets no
        // task, and the result is the B half of the whole-library one.
        let lib_b = lib_from(&cands[60..]);
        let idx_b = FragIndex::build(&lib_b, 20.0);
        let a = seed_fragindex_windows_chunked(&idx_b, &scans, &cfg, 1, usize::MAX);
        let b = seed_fragindex_windows_chunked(&idx_b, &scans, &cfg, 64, 1);
        assert_eq!(bits(&a), bits(&b));
    }
}

#[cfg(test)]
mod widen_tests {
    use super::{search_best, search_with_widening, Best, Widening};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::SearchSeedConfig;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use std::collections::HashMap;

    /// 300 candidates (every third a decoy) with six fragments each, and one scan per target
    /// holding its fragments with every m/z off by `offset_ppm`.
    fn fixture(offset_ppm: f64) -> (Library, Vec<Ms2Scan>) {
        let (mut frag_mz, mut frag_int, mut frag_name_id, mut cs) =
            (vec![], vec![], vec![], vec![]);
        let frags =
            |i: usize| -> Vec<f64> { (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect() };
        for i in 0..300usize {
            let start = frag_mz.len();
            for mz in frags(i) {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0u16);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 0.5,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: String::new(),
                frag_start: start,
                n_frag: 6,
            });
        }
        let lib =
            Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()]);
        let window = IsolationWindow {
            target_mz: 475.0,
            lower_mz: 390.0,
            upper_mz: 560.0,
            im_lower: None,
            im_upper: None,
        };
        let scans = (0..300usize)
            .filter(|i| i % 3 != 0)
            .enumerate()
            .map(|(s, i)| {
                let mut peaks: Vec<Peak> = frags(i)
                    .into_iter()
                    .map(|mz| Peak {
                        mz: (mz * (1.0 + offset_ppm * 1e-6)) as f32,
                        intensity: 1000.0,
                    })
                    .collect();
                peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
                Ms2Scan {
                    scan_index: s as u32,
                    rt_seconds: s as f64,
                    window,
                    peaks,
                    im: None,
                }
            })
            .collect();
        (lib, scans)
    }

    fn bits(m: &HashMap<u32, Best>) -> Vec<(u32, u64, u32)> {
        let mut v: Vec<_> = m
            .iter()
            .map(|(c, b)| (*c, b.score.to_bits(), b.scan_index))
            .collect();
        v.sort_unstable();
        v
    }

    /// Fragments 30 ppm off match nothing at 20 ppm; the retry at 40 ppm finds every target
    /// and is the search that is kept, with its tolerance.
    #[test]
    fn an_offset_beyond_the_tolerance_is_found_by_the_wider_retry() {
        let (lib, scans) = fixture(30.0);
        let cfg = SearchSeedConfig::default();
        assert_eq!((cfg.widen_tol_below, cfg.widen_tol_factor), (50, 2.0));
        let idx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        assert!(search_best(&lib, Some(&idx), &scans, &cfg).is_empty());
        let (best, wide, w) =
            search_with_widening(&lib, Some(&idx), &scans, &cfg, true, false, None);
        assert_eq!(
            w,
            Some(Widening {
                base_tol: 20.0,
                base_confident: 0,
                wide_tol: 40.0,
                wide_confident: 200,
                adopted: true,
            })
        );
        assert_eq!(wide.map(|c| c.fragment_tol_ppm), Some(40.0));
        assert_eq!(best.len(), 200);
    }

    /// A run that reaches `widen_tol_below` at the configured tolerance searches once, with
    /// exactly the result of the plain search.
    #[test]
    fn a_run_with_enough_confident_targets_searches_once() {
        let (lib, scans) = fixture(2.0);
        let cfg = SearchSeedConfig::default();
        let idx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        let plain = search_best(&lib, Some(&idx), &scans, &cfg);
        let (best, wide, w) =
            search_with_widening(&lib, Some(&idx), &scans, &cfg, true, false, None);
        assert_eq!((wide.is_none(), w), (true, None));
        assert_eq!(bits(&best), bits(&plain));
    }

    /// The retry is not taken when it is turned off or not allowed (the bands of a grouped
    /// run), and a retry that finds no more confident targets keeps the configured search.
    #[test]
    fn the_retry_is_off_not_allowed_or_not_kept_when_it_finds_no_more() {
        let (lib, scans) = fixture(30.0);
        let off = SearchSeedConfig {
            widen_tol_below: 0,
            ..Default::default()
        };
        let idx = FragIndex::build_mz_only(&lib, off.fragment_tol_ppm);
        let (b, wide, w) = search_with_widening(&lib, Some(&idx), &scans, &off, true, false, None);
        assert!(b.is_empty() && wide.is_none() && w.is_none());
        let cfg = SearchSeedConfig::default();
        let (b, wide, w) = search_with_widening(&lib, Some(&idx), &scans, &cfg, false, false, None);
        assert!(b.is_empty() && wide.is_none() && w.is_none());
        // 100 ppm off: neither 20 nor 40 ppm matches, so the configured search stands.
        let (lib, scans) = fixture(100.0);
        let (b, wide, w) = search_with_widening(
            &lib,
            Some(&idx_for(&lib, &cfg)),
            &scans,
            &cfg,
            true,
            false,
            None,
        );
        assert!(b.is_empty() && wide.is_none());
        assert_eq!(w.map(|w| (w.wide_confident, w.adopted)), Some((0, false)));
    }

    fn idx_for(lib: &Library, cfg: &SearchSeedConfig) -> FragIndex {
        FragIndex::build_mz_only(lib, cfg.fragment_tol_ppm)
    }
}

#[cfg(test)]
mod rt_prior_tests {
    use super::{rt_prior, run_hashed, SearchSeedParams, SeedLibrary, SeedLibraryKey};
    use crate::fdr::{count_targets_at_q, target_decoy_q_split};
    use crate::index::{Candidate, Library};
    use crate::matchers::fragindex::FragIndex;
    use mumdia_core::config::{SearchSeedConfig, SeedRtPrior};
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use mumdia_io::table::TableFile;

    /// A deterministic uniform in [0, 1).
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 400 real targets on `rt = 60 + 30 iRT` (noise +-10 s) scoring 11-17, and 400 decoys
    /// plus 400 false targets at random retention times scoring 8-15.5: the plain q crosses
    /// 1% where the random matches begin, near a score of 15.5.
    fn table() -> (Vec<f64>, Vec<bool>, Vec<f64>, Vec<f64>) {
        let mut st = 7u64;
        let (mut score, mut dec, mut rt, mut irt) = (vec![], vec![], vec![], vec![]);
        for i in 0..1200 {
            let x = 100.0 * lcg(&mut st);
            irt.push(x);
            if i < 400 {
                rt.push(60.0 + 30.0 * x + 20.0 * (lcg(&mut st) - 0.5));
                score.push(11.0 + 6.0 * lcg(&mut st));
            } else {
                rt.push(3060.0 * lcg(&mut st));
                score.push(8.0 + 7.5 * lcg(&mut st));
            }
            dec.push(i >= 800);
        }
        (score, dec, rt, irt)
    }

    fn cfg(mode: SeedRtPrior) -> SearchSeedConfig {
        SearchSeedConfig {
            rt_prior: mode,
            ..Default::default()
        }
    }

    #[test]
    fn decoys_at_random_retention_times_lose_rank_and_q_recovers() {
        let (score, dec, rt, irt) = table();
        let q0 = target_decoy_q_split(&score, &dec);
        let before = count_targets_at_q(&q0, &dec, 0.01);
        assert!(
            before < 200,
            "the fixture must start on the cliff ({before})"
        );
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let (q, s, r) = rt_prior(&score, &dec, &rt, &irt, q0.clone(), &cfg(mode));
            let after = count_targets_at_q(&q, &dec, 0.01);
            assert!(r.get("skipped").is_none(), "{mode:?}: {r}");
            assert_eq!(r["targets_after"], after);
            assert!(r.get("reverted").is_none());
            assert!(
                after >= 350 && after > 2 * before,
                "{mode:?}: {before} -> {after}"
            );
            // What passes is the real targets, not the random ones.
            let real = (0..400).filter(|&i| q[i] <= 0.01).count();
            assert!(
                real as f64 >= 0.97 * after as f64,
                "{mode:?}: {real} of {after}"
            );
            assert!(
                r["off_curve_decoys"].as_u64().unwrap() > 350,
                "{mode:?}: {r}"
            );
            // Every refit runs while the fit set holds n_start targets, whether or not it
            // raises a count, and the kept fit is the earliest with the largest T1 + T2 + T5.
            let fits = r["iterations"].as_array().unwrap();
            assert_eq!(fits.len(), 4, "{mode:?}: {r}");
            let sum = |f: &serde_json::Value| {
                ["t1", "t2", "t5"]
                    .iter()
                    .map(|k| f[k].as_u64().unwrap())
                    .sum::<u64>()
            };
            let top = fits.iter().map(sum).max().unwrap();
            let kept = fits.iter().position(|f| sum(f) == top).unwrap();
            assert_eq!(r["kept_fit"], kept, "{mode:?}: {r}");
            assert_eq!(fits[kept]["t1"], after, "{mode:?}: {r}");
            match mode {
                // Only `soft` rewrites the score, only downward, and q follows it.
                SeedRtPrior::Soft => {
                    let s = s.unwrap();
                    assert!(s.iter().zip(&score).all(|(a, b)| a <= b));
                    assert_eq!(q, target_decoy_q_split(&s, &dec));
                }
                _ => {
                    assert!(s.is_none());
                    assert!(q.iter().filter(|v| **v == 1.0).count() > 700);
                }
            }
        }
    }

    #[test]
    fn a_degenerate_fit_is_a_no_op_with_a_reason() {
        let (score, dec, rt, irt) = table();
        let q0 = target_decoy_q_split(&score, &dec);
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let c = cfg(mode);
            // No spread in iRT (every row the same prediction).
            let flat = vec![3.0; irt.len()];
            let (q, s, r) = rt_prior(&score, &dec, &rt, &flat, q0.clone(), &c);
            assert_eq!((q, s.is_none()), (q0.clone(), true));
            assert!(r["skipped"].as_str().unwrap().contains("no spread"), "{r}");
            // Fewer usable rows than n_start (iRT missing almost everywhere).
            let sparse: Vec<f64> = (0..irt.len())
                .map(|i| if i < 10 { irt[i] } else { f64::NAN })
                .collect();
            let (q, s, r) = rt_prior(&score, &dec, &rt, &sparse, q0.clone(), &c);
            assert_eq!((q, s.is_none()), (q0.clone(), true));
            assert!(r["skipped"].as_str().unwrap().contains("rt_prior_n_start"));
        }
        // `soft` without any spread in the decoy scores has no unit for its penalty.
        let tied: Vec<f64> = (0..score.len())
            .map(|i| if dec[i] { 9.0 } else { score[i] })
            .collect();
        let qt = target_decoy_q_split(&tied, &dec);
        let (q, s, r) = rt_prior(&tied, &dec, &rt, &irt, qt.clone(), &cfg(SeedRtPrior::Soft));
        assert_eq!((q, s.is_none()), (qt, true));
        assert!(r["skipped"].as_str().unwrap().contains("decoy scores"));
    }

    /// The best-scoring targets elute off the curve the first fit learns, so the prior can
    /// only lose here. There is no fallback: the losing ranking is written, and the report
    /// shows the plain ranking's counts beside it.
    #[test]
    fn a_prior_that_ends_below_the_plain_ranking_is_still_written() {
        let mut st = 11u64;
        let (mut score, mut dec, mut rt, mut irt) = (vec![], vec![], vec![], vec![]);
        for i in 0..600 {
            let x = 100.0 * lcg(&mut st);
            irt.push(x);
            let d = i >= 40 && i % 20 == 0;
            dec.push(d);
            if i < 40 {
                // The top 40: targets on a clean curve.
                rt.push(30.0 * x + lcg(&mut st));
                score.push(20.0 + lcg(&mut st));
            } else if d {
                rt.push(30.0 * x + lcg(&mut st));
                score.push(5.0 + lcg(&mut st));
            } else {
                rt.push(3000.0 * lcg(&mut st));
                score.push(10.0 + lcg(&mut st));
            }
        }
        let q0 = target_decoy_q_split(&score, &dec);
        let before = count_targets_at_q(&q0, &dec, 0.01);
        assert!(before > 100, "{before}");
        let mut c = cfg(SeedRtPrior::Filter);
        c.rt_prior_max_iter = 0;
        let (q, s, r) = rt_prior(&score, &dec, &rt, &irt, q0.clone(), &c);
        let after = count_targets_at_q(&q, &dec, 0.01);
        assert!(after < before, "{r}");
        assert_eq!(r["targets_after"], after);
        assert!(r["demoted_baseline_targets"].as_u64().unwrap() > 0, "{r}");
        assert_eq!(r["plain_t1_t2_t5"][0], before, "{r}");
        assert!(s.is_none() && q != q0);
        assert!(r.get("reverted").is_none());
    }

    /// 60 candidates (every third a decoy) with six fragments, one scan each, all at iRT 0.
    fn stage_fixture() -> (Library, Vec<Ms2Scan>) {
        let (mut frag_mz, mut frag_int, mut frag_name_id, mut cs) =
            (vec![], vec![], vec![], vec![]);
        let frags =
            |i: usize| -> Vec<f64> { (0..6).map(|k| 200.0 + (i * 6 + k) as f64 * 1.37).collect() };
        for i in 0..60usize {
            let start = frag_mz.len();
            for mz in frags(i) {
                frag_mz.push(mz as f32);
                frag_int.push(1.0);
                frag_name_id.push(0u16);
            }
            cs.push(Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: format!("PEP{i}"),
                charge: 2,
                precursor_mz: 400.0 + i as f64 * 0.5,
                predicted_irt: 0.0,
                is_decoy: i % 3 == 0,
                protein: "P".into(),
                frag_start: start,
                n_frag: 6,
            });
        }
        let lib =
            Library::from_candidates(cs, frag_mz, frag_int, frag_name_id, vec!["f".to_string()]);
        let window = IsolationWindow {
            target_mz: 415.0,
            lower_mz: 390.0,
            upper_mz: 440.0,
            im_lower: None,
            im_upper: None,
        };
        let scans = (0..60usize)
            .map(|i| Ms2Scan {
                scan_index: i as u32,
                rt_seconds: 10.0 * i as f64,
                window,
                peaks: frags(i)
                    .into_iter()
                    .enumerate()
                    .map(|(k, mz)| Peak {
                        mz: mz as f32,
                        intensity: (100 + 37 * i + k) as f32,
                    })
                    .collect(),
                im: None,
            })
            .collect();
        (lib, scans)
    }

    /// The table path and report the stage writes for `cfg`, without the tolerance retry
    /// (the fixture has fewer than 50 targets).
    fn stage(cfg: &SearchSeedConfig, tag: &str) -> (String, serde_json::Value) {
        stage_on(cfg, tag, false).unwrap()
    }

    /// [`stage`], on a library whose report names the native model's iRT when `native`.
    fn stage_on(
        cfg: &SearchSeedConfig,
        tag: &str,
        native: bool,
    ) -> anyhow::Result<(String, serde_json::Value)> {
        let cfg = &SearchSeedConfig {
            widen_tol_below: 0,
            ..cfg.clone()
        };
        let (lib, scans) = stage_fixture();
        let fidx = FragIndex::build_mz_only(&lib, cfg.fragment_tol_ppm);
        let dir =
            std::env::temp_dir().join(format!("mumdia_seed_rt_prior_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_p = if native {
            let lib_p = dir.join("lib_p.parquet").to_string_lossy().to_string();
            let identity = format!("{} (placeholder)", crate::predict::NATIVE_RT);
            mumdia_io::json::write_json(
                &format!("{lib_p}.report.json"),
                &serde_json::json!({ "model_identity": identity }),
            )
            .unwrap();
            lib_p
        } else {
            "lib_p.parquet".to_string()
        };
        let shared = SeedLibrary {
            lib,
            fidx: Some(fidx),
            key: SeedLibraryKey {
                precursors: lib_p.clone(),
                fragments: "lib_f.parquet".into(),
                fragment_offset: None,
                precursor_span: None,
                fragindex: true,
                fragment_ordinals: false,
                tol_bits: cfg.fragment_tol_ppm.to_bits(),
                bucket_size: 64,
            },
        };
        let out = dir.join("seed.parquet").to_string_lossy().to_string();
        let w = run_hashed(SearchSeedParams {
            ms2: "unused_ms2.parquet",
            library_precursors: &lib_p,
            library_fragments: "lib_f.parquet",
            out: &out,
            cfg,
            bucket_size: 64,
            fragment_offset: None,
            precursor_span: None,
            ms2_scans: Some(&scans),
            emit_calibrants: false,
            observed_im_q: None,
            anchor_ladder: None,
            library: Some(&shared),
        })?;
        let report: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
        assert_eq!(report["content_hash"], w.content_hash);
        Ok((out, report))
    }

    /// On a library with a native or placeholder iRT the prior needs DeepLC for the seed's
    /// rows. Without an interpreter, or when the worker fails, an explicit prior is an error
    /// and the diaPASEF default a no-op that writes the plain table and says why.
    #[test]
    fn a_placeholder_irt_without_deeplc_fails_an_explicit_prior_and_skips_the_default() {
        let (_, off) = stage_on(&SearchSeedConfig::default(), "native_off", true).unwrap();
        assert!(off["params"].get("rt_prior").is_none());
        let explicit = cfg(SeedRtPrior::Soft);
        let e = stage_on(&explicit, "native_explicit", true).unwrap_err();
        assert!(
            format!("{e:#}").contains("predict_frag.deeplc_python"),
            "{e:#}"
        );
        let default = SearchSeedConfig {
            rt_prior_from_default: true,
            ..explicit.clone()
        };
        let (_, r) = stage_on(&default, "native_default", true).unwrap();
        assert_eq!(r["content_hash"], off["content_hash"]);
        assert_eq!(r["params"]["rt_prior"]["irt_source"], "none", "{r}");
        // An interpreter that cannot run: the worker call fails.
        let broken = |from_default| SearchSeedConfig {
            rt_prior_from_default: from_default,
            rt_prior_deeplc: Some((
                "/definitely/not/a/python".to_string(),
                "scripts".to_string(),
            )),
            ..explicit.clone()
        };
        let e = stage_on(&broken(false), "native_broken_explicit", true).unwrap_err();
        assert!(format!("{e:#}").contains("DeepLC"), "{e:#}");
        let (_, r) = stage_on(&broken(true), "native_broken_default", true).unwrap();
        assert_eq!(r["content_hash"], off["content_hash"]);
        let block = &r["params"]["rt_prior"];
        assert!(block["skipped"].as_str().unwrap().contains("DeepLC"), "{r}");
        assert_eq!(block["irt_source"], "none");
    }

    /// The seed rows' peptidoforms go to DeepLC once each, sorted, targets and decoys alike;
    /// a second set (the tolerance retry) asks only for the new ones; each row reads its
    /// peptidoform's value; a failed call is kept and stops further calls.
    #[test]
    fn seed_row_irt_predicts_each_peptidoform_once_in_sorted_order() {
        use super::{Best, SeedRowIrt};
        use std::cell::RefCell;
        use std::collections::HashMap;
        let peps = ["PEPB", "PEPA", "PEPB", "PEPC", "PEPA"];
        let cs: Vec<Candidate> = peps
            .iter()
            .enumerate()
            .map(|(i, p)| Candidate {
                candidate_id: i as u32,
                base_peptide_id: i as u32,
                peptidoform: p.to_string(),
                charge: 2 + (i % 2) as i32,
                precursor_mz: 400.0 + i as f64,
                predicted_irt: 0.0,
                is_decoy: i == 1,
                protein: "P".into(),
                frag_start: 0,
                n_frag: 0,
            })
            .collect();
        let lib = Library::from_candidates(cs, vec![], vec![], vec![], vec!["f".to_string()]);
        let best = |ids: &[u32]| -> HashMap<u32, Best> {
            ids.iter()
                .map(|&c| {
                    let b = Best {
                        score: 1.0,
                        rt: 0.0,
                        matched: 4,
                        scan_index: 0,
                    };
                    (c, b)
                })
                .collect()
        };
        let calls: RefCell<Vec<Vec<String>>> = RefCell::new(vec![]);
        let irt = SeedRowIrt::new(Box::new(|p: &[String]| {
            calls.borrow_mut().push(p.to_vec());
            Ok(p.iter()
                .map(|s| s.len() as f32 + s.as_bytes()[3] as f32)
                .collect())
        }));
        assert!(irt.fill(&best(&[0, 1, 2, 4]), &lib));
        assert!(irt.fill(&best(&[0, 1, 2, 3, 4]), &lib));
        assert_eq!(
            *calls.borrow(),
            [vec!["PEPA".to_string(), "PEPB".into()], vec!["PEPC".into()]]
        );
        assert_eq!(irt.of("PEPA"), 4.0 + b'A' as f64);
        assert_eq!(irt.of("PEPC"), 4.0 + b'C' as f64);
        assert!(irt.of("PEPZ").is_nan());
        assert!(irt.failure().is_none());
        let failing = SeedRowIrt::new(Box::new(|_: &[String]| anyhow::bail!("no worker")));
        assert!(!failing.fill(&best(&[0]), &lib));
        assert!(!failing.fill(&best(&[0]), &lib));
        assert_eq!(failing.failure().as_deref(), Some("no worker"));
    }

    /// Off, the stage writes what it wrote before the key existed: no report block, and the
    /// q of the plain kernel. A prior that cannot fit (every iRT 0) is a no-op: the same
    /// table bytes, and only the report block naming why.
    #[test]
    fn off_and_a_no_op_prior_write_the_plain_seed_table() {
        let (off_path, off) = stage(&SearchSeedConfig::default(), "off");
        let t = TableFile::open(&off_path).unwrap();
        let score = t.f64("score").unwrap();
        let dec: Vec<bool> = t
            .str("label")
            .unwrap()
            .iter()
            .map(|l| l == "decoy")
            .collect();
        assert!(score.len() >= 30, "the fixture must reach n_start");
        assert_eq!(
            t.f64("spectrum_q").unwrap(),
            target_decoy_q_split(&score, &dec)
        );
        let mut keys: Vec<String> = off["params"].as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "fdr_seed",
                "fragment_tol_ppm",
                "min_matched_peaks",
                "report_psms",
                "top_n_peaks"
            ]
        );
        for mode in [SeedRtPrior::Filter, SeedRtPrior::Soft] {
            let (_, on) = stage(&cfg(mode), &format!("{mode:?}"));
            assert_eq!(on["content_hash"], off["content_hash"], "{mode:?}");
            assert!(
                on["params"]["rt_prior"]["skipped"]
                    .as_str()
                    .unwrap()
                    .contains("no spread"),
                "{on}"
            );
        }
    }
}
