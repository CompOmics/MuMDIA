//! Search-anchored multi-head calibration (`rt_im_train.multihead_anchors = search`, or
//! `auto` on a run whose seed search is short of anchors; docs/08_rt_im_train.md section 4f).
//!
//! The multi-head calibration of the run that adapts the library is normally fitted on that
//! run's confident seed PSMs: a few hundred anchors from a broad, RT-free search. Under
//! `search` the run first goes through the whole chain once on the seed-anchored library
//! (rt-im-train, extract, features, compete and a single-run rescore), the confident targets
//! of that search become the anchors, and the calibration is refitted on them. Everything
//! the bootstrap pass writes lives in `<run>/rt_bootstrap/`, so the final pass writes its
//! artifacts under their usual names and the refitted library takes the name the
//! seed-anchored one has without this option (`fragment_library_precursors_multihead.parquet`).
//!
//! Any failure of the bootstrap pass, or fewer search anchors than the minimum the seed
//! anchors must reach (`min_seed_for_calibration` distinct target base peptides), keeps the
//! seed-anchored library with a warning. The run never fails for it.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{Array, Float64Array, Int32Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_core::config::{Config, MultiheadAnchors};
use mumdia_io::table::{
    require_no_nulls, BatchWriter, StrBatch, TableFile, WRITE_TABLE_CHUNK_ROWS,
};
use tracing::{info, warn};

use crate::stages::rt_im_train::AnchorPlan;
use crate::stages::{convert, rescore, run_experiment};

pub mod recal;
pub use recal::{recalibration, Recal};

/// The bootstrap pass's directory under a run's output directory.
pub const DIR: &str = "rt_bootstrap";
/// The anchor table inside [`DIR`].
pub const ANCHORS: &str = "search_anchors.parquet";
/// The multi-head library's file name, seed-anchored or refitted.
pub const MULTIHEAD_LIBRARY: &str = "fragment_library_precursors_multihead.parquet";
/// Maximum anchors retained for the multi-head refit after RT-stratified thinning.
pub(crate) const MAX_REFIT_ANCHORS: usize = 20_000;
/// Number of contiguous equal-count RT strata used by [`select_anchors_stratified`].
const ANCHOR_RT_STRATA: usize = 200;
/// Training subsample cap for the bootstrap `nn_torch` rescore.
const BOOTSTRAP_NN_TRAIN_SUBSAMPLE: f64 = 32_000.0;
/// Iteration cap for the bootstrap `nn_torch` rescore on bulk runs.
const BOOTSTRAP_NN_BULK_ITERS: usize = 6;

/// `<out>/rt_bootstrap`.
pub fn dir(out: &str) -> String {
    format!("{out}/{DIR}")
}

/// Whether `multihead_anchors = search` was asked for explicitly: the adapting run then
/// always takes the bootstrap pass, which `run-experiment` must know before that run's seed
/// search exists (it then adapts the first run alone, `experiment.overlap_front_threads`).
pub fn always(cfg: &Config, mh_heads: usize) -> bool {
    mh_heads > 0 && cfg.rt_im_train.multihead_anchors == MultiheadAnchors::Search
}

/// Whether the adapting run is known before its seed search to take the bootstrap pass:
/// explicit `multihead_anchors = search`, or `auto` on an ungrouped run whose spectra will
/// carry 1/K0 (`has_im`, `instrument::input_has_im`). `run-experiment` checks this before
/// enabling `experiment.overlap_front_threads`, so a diaPASEF bootstrap search never
/// contends with overlapped conversions and seeds of runs 2..N for threads and memory.
pub fn always_for(cfg: &Config, mh_heads: usize, has_im: bool) -> bool {
    if mh_heads == 0 {
        return false;
    }
    match cfg.rt_im_train.multihead_anchors {
        MultiheadAnchors::Seed => false,
        MultiheadAnchors::Search => true,
        MultiheadAnchors::Auto => cfg.groups.window_groups <= 1 && has_im,
    }
}

/// Whether this run refits its multi-head calibration on search anchors, given the anchor
/// cut its seed search reached (`rt_im_train::plan_anchors`) and whether its spectra carry
/// 1/K0 (`has_im`, `instrument::spectra_has_im`). `search`: whenever a multi-head
/// calibration runs (`mh_heads > 0`). `auto`: when one runs on an ungrouped run that either
/// carries 1/K0 (diaPASEF) or whose seed is short of anchors, fewer than
/// `multihead_search_below` at `q_train` or only enough after relaxing `q_train` through
/// `anchor_q_ladder`. `seed`: never.
///
/// The 1/K0 rule rests on a measurement, not on the anchor count: on the six 60 min HYE
/// diaPASEF runs of the ProteoBench module the seed found 11,144 anchors, far above the
/// threshold, and the search anchors still gave +5.7% peptides (93,061 to 98,373) and +6.5%
/// ProteoBench ions; on the 15 min E. coli diaPASEF run +0.6% over three seeds with the
/// entrapment FDP unchanged (docs/08 section 4f).
pub fn active(cfg: &Config, mh_heads: usize, plan: &AnchorPlan, has_im: bool) -> bool {
    if mh_heads == 0 {
        return false;
    }
    match cfg.rt_im_train.multihead_anchors {
        MultiheadAnchors::Seed => false,
        MultiheadAnchors::Search => true,
        MultiheadAnchors::Auto => {
            cfg.groups.window_groups <= 1 && (has_im || short_of_anchors(cfg, plan))
        }
    }
}

/// `auto`'s test: the seed found fewer than `multihead_search_below` anchors at `q_train`,
/// or reached `min_seed_for_calibration` only at a relaxed cut.
fn short_of_anchors(cfg: &Config, plan: &AnchorPlan) -> bool {
    plan.q_train > cfg.rt_im_train.q_train
        || plan.n_anchors < cfg.rt_im_train.multihead_search_below
}

/// [`active`], with one INFO line saying what `auto` chose and why. Called once per
/// adapting run, before its multi-head calibration.
pub fn decide(cfg: &Config, mh_heads: usize, plan: &AnchorPlan, has_im: bool, out: &str) -> bool {
    let search = active(cfg, mh_heads, plan, has_im);
    if mh_heads > 0
        && cfg.rt_im_train.multihead_anchors == MultiheadAnchors::Auto
        && cfg.groups.window_groups <= 1
    {
        let below = cfg.rt_im_train.multihead_search_below;
        if search && !short_of_anchors(cfg, plan) {
            info!(
                run = %out,
                seed_anchors = plan.n_anchors,
                "rt-bootstrap: multihead_anchors = auto chose search anchors: the spectra carry \
                 1/K0, so the run is searched once to refit its multi-head calibration"
            );
        } else if search {
            info!(
                run = %out,
                seed_anchors = plan.n_anchors,
                anchor_q = plan.q_train,
                multihead_search_below = below,
                "rt-bootstrap: multihead_anchors = auto chose search anchors: the seed search \
                 found {} anchors at q {} (fewer than {below}, or only at a relaxed q), so the \
                 run is searched once to refit its multi-head calibration",
                plan.n_anchors,
                plan.q_train
            );
        } else {
            info!(
                run = %out,
                seed_anchors = plan.n_anchors,
                multihead_search_below = below,
                "rt-bootstrap: multihead_anchors = auto kept the seed anchors: {} at q_train, \
                 at least {below}, and no 1/K0",
                plan.n_anchors
            );
        }
    }
    search
}

/// Warn once when `multihead_anchors = search` was asked for but no multi-head calibration
/// runs, which is how the automatic head count degrades without a DeepLC interpreter or on
/// a native retention-time source. The explicit contradictions are refused by validation.
/// `auto` degrades to `seed` there silently, as the automatic head count itself does.
pub fn warn_if_inert(cfg: &Config, mh_heads: usize, who: &str) {
    if cfg.rt_im_train.multihead_anchors == MultiheadAnchors::Search && mh_heads == 0 {
        warn!(
            "{who}: rt_im_train.multihead_anchors = search has no effect because no multi-head \
             calibration runs (it needs a DeepLC interpreter and a DeepLC retention-time \
             source); the library is not refitted on search anchors"
        );
    }
}

/// Where the seed-anchored multi-head library of a run in `out` is written: inside the
/// bootstrap directory when it is refitted later (`search`, from [`decide`]), else under
/// its usual name.
pub fn seed_library_path(search: bool, out: &str) -> String {
    if search {
        let d = dir(out);
        std::fs::create_dir_all(&d).ok();
        format!("{d}/{MULTIHEAD_LIBRARY}")
    } else {
        format!("{out}/{MULTIHEAD_LIBRARY}")
    }
}

/// Under `multihead_anchors = auto`, record in `<library>.summary.json` what was chosen and
/// on which grounds (`anchors_auto`: seed anchors, the anchor cut, the threshold, whether
/// the spectra carry 1/K0, the choice).
/// Nothing under `seed` or `search`. The anchor source itself is recorded by [`refit`], or
/// here as `seed` when `auto` kept the seed anchors.
pub fn record_auto(cfg: &Config, plan: &AnchorPlan, has_im: bool, search: bool, library: &str) {
    if cfg.rt_im_train.multihead_anchors != MultiheadAnchors::Auto {
        return;
    }
    let mut fields = serde_json::json!({
        "anchors_auto": {
            "seed_anchors": plan.n_anchors,
            "anchor_q": plan.q_train,
            "multihead_search_below": cfg.rt_im_train.multihead_search_below,
            "ion_mobility": has_im,
            "chose": if search { "search" } else { "seed" },
        },
    });
    if !search {
        fields["anchor_source"] = serde_json::json!("seed");
    }
    record_anchor_source(library, fields);
}

/// The anchor source a multi-head library's `.summary.json` records (`search` or `seed`);
/// `None` when it records none.
pub fn anchor_source(library: &str) -> Option<String> {
    let v: serde_json::Value =
        mumdia_io::json::read_json(&format!("{library}.summary.json")).ok()?;
    v.get("anchor_source")?.as_str().map(str::to_string)
}

/// Whether a row `(score, q, apex)` replaces another as its candidate's best: the higher
/// score, then the lower q, then the earlier apex, so two rows of equal score do not go by
/// where the table holds them. Every value is finite where this is called.
pub(crate) fn beats(new: (f64, f64, f64), old: (f64, f64, f64)) -> bool {
    old.0
        .total_cmp(&new.0)
        .then(new.1.total_cmp(&old.1))
        .then(new.2.total_cmp(&old.2))
        .is_lt()
}

/// The bootstrap pass's widest tables and its sidecar work directory, removed when this is
/// dropped: once the rescore and the recalibration have read them, and just the same when
/// the pass stops before that. A failed pass used to leave them (with `run.pin` and the
/// sidecar's files) beside the seed-anchored library it fell back to.
struct WideTables<'a> {
    dir: &'a str,
    drop_run_windows: bool,
}

impl<'a> WideTables<'a> {
    fn new(dir: &'a str, drop_run_windows: bool) -> Self {
        Self {
            dir,
            drop_run_windows,
        }
    }

    fn drop_after_finish(&self) {
        for name in [
            "chromatograms.parquet",
            // The cycle traces of `extract.q1_traces`.
            crate::stages::extract::Q1_TRACE_TABLE,
            // Retrace's centroid intermediate, should a bootstrap pass ever retrace.
            crate::stages::retrace::CENTROID_NAME,
            "features.parquet",
            "run.pin",
            "psms_extracted.parquet.peaks.parquet",
        ] {
            std::fs::remove_file(format!("{}/{name}", self.dir)).ok();
        }
        if self.drop_run_windows {
            std::fs::remove_file(format!("{}/run_windows.parquet", self.dir)).ok();
        }
    }

    fn drop_after_rescore(&self) {
        std::fs::remove_file(format!("{}/psms_competed.parquet", self.dir)).ok();
        // The pass's own work directory (not one `MUMDIA_SIDECAR_DIR` names, which is not
        // under here); `MUMDIA_KEEP_HANDOFF` keeps the sidecar's files, so it keeps this.
        if !rescore::keep_handoff() {
            std::fs::remove_dir_all(format!("{}/sidecar_work", self.dir)).ok();
        }
    }
}

impl Drop for WideTables<'_> {
    fn drop(&mut self) {
        self.drop_after_finish();
        self.drop_after_rescore();
        std::fs::remove_file(format!("{}/psms_extracted.parquet", self.dir)).ok();
    }
}

/// What [`write_search_anchors`] wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorTable {
    /// Rows: one per candidate.
    pub rows: usize,
    /// Distinct target base peptides among them, the unit `rt_im_train::plan_anchors`
    /// counts the seed anchors in.
    pub base_peptides: usize,
}

/// Write the search anchors of a single-run scored table to `out`, in the seed's column
/// shape so `deeplc_finetune.py` reads them exactly as it reads `seed_psms.parquet`.
///
/// Selected: targets with a finite `precursor_q <= q`, a finite `apex_rt` and a finite
/// `score`. `precursor_q` is written to its group's winning row only, so this is already one
/// row per precursor; a candidate that still has several rows keeps its best-scoring one
/// (the first on a tie). Rows are written in ascending `candidate_id`, which makes the
/// table, and the worker's reference built from it, independent of the scored table's row
/// order.
///
/// Columns: `candidate_id` (u32), `peptidoform` (utf8), `charge` (i32), `base_peptide_id`
/// (u32), `label` (utf8, always `target`), `score` (f64), `spectrum_q` (f64, the
/// `precursor_q`), `observed_rt` (f64, the `apex_rt` in seconds).
pub fn write_search_anchors(scored: &str, q: f64, out: &str) -> Result<AnchorTable> {
    write_search_anchors_capped(scored, q, None, out).map(|(t, _)| t)
}

/// Thin candidate row indices down to at most `max_anchors` while preserving global RT
/// endpoints and selecting the top-scoring rows from contiguous equal-count RT strata.
/// Returned indices are ordered by ascending `candidate_id` (deterministic regardless of
/// input order).
pub(crate) fn select_anchors_stratified(
    rows: &[usize],
    cid: &[u32],
    score: &[f64],
    pq: &[f64],
    apex: &[f64],
    max_anchors: usize,
) -> Vec<usize> {
    if rows.len() <= max_anchors {
        return rows.to_vec();
    }
    if max_anchors == 0 {
        return Vec::new();
    }
    let cmp_best = |&i: &usize, &j: &usize| {
        let a = (score[i], pq[i], apex[i]);
        let b = (score[j], pq[j], apex[j]);
        if beats(a, b) {
            std::cmp::Ordering::Less
        } else if beats(b, a) {
            std::cmp::Ordering::Greater
        } else {
            cid[i].cmp(&cid[j])
        }
    };
    let mut by_rt = rows.to_vec();
    by_rt.sort_unstable_by(|&i, &j| apex[i].total_cmp(&apex[j]).then(cid[i].cmp(&cid[j])));
    if max_anchors == 1 {
        let best = by_rt
            .iter()
            .copied()
            .min_by(|a, b| cmp_best(a, b))
            .expect("rows is non-empty when rows.len() > max_anchors");
        return vec![best];
    }
    let n = by_rt.len();
    if max_anchors == 2 {
        let mut picked = vec![by_rt[0], by_rt[n - 1]];
        picked.sort_unstable_by_key(|&i| cid[i]);
        return picked;
    }
    let mut picked = Vec::with_capacity(max_anchors);
    picked.push(by_rt[0]);
    picked.push(by_rt[n - 1]);
    let inner = &by_rt[1..n - 1];
    let inner_len = inner.len();
    let budget = max_anchors - 2;
    let strata = ANCHOR_RT_STRATA.min(budget);
    let base = budget / strata;
    let rem = budget % strata;
    // Match the remainder distribution across strata so every stratum holds at least its
    // quota whenever inner_len > budget.
    let base_len = inner_len / strata;
    let rem_len = inner_len % strata;
    let mut pos = 0;
    let mut scratch: Vec<usize> = Vec::new();
    for s in 0..strata {
        let len = base_len + usize::from(s < rem_len);
        let quota = base + usize::from(s < rem);
        debug_assert!(quota <= len);
        scratch.clear();
        scratch.extend_from_slice(&inner[pos..pos + len]);
        pos += len;
        scratch.sort_unstable_by(|a, b| cmp_best(a, b));
        picked.extend(scratch.iter().copied().take(quota));
    }
    picked.sort_unstable_by_key(|&i| cid[i]);
    picked
}

struct BestAnchor {
    peptidoform: String,
    charge: i32,
    base_peptide_id: u32,
    score: f64,
    precursor_q: f64,
    apex_rt: f64,
}

#[inline]
fn f64_or_nan(a: &Float64Array, has_nulls: bool, k: usize) -> f64 {
    if has_nulls && a.is_null(k) {
        f64::NAN
    } else {
        a.values()[k]
    }
}

/// Like [`write_search_anchors`], optionally capping the output via
/// [`select_anchors_stratified`]. Returns `(table, total_before_cap)`.
fn write_search_anchors_capped(
    scored: &str,
    q: f64,
    max_anchors: Option<usize>,
    out: &str,
) -> Result<(AnchorTable, usize)> {
    let tf = TableFile::open(scored)
        .with_context(|| format!("reading the bootstrap scored table {scored}"))?;
    let cols = [
        "candidate_id",
        "peptidoform",
        "charge",
        "base_peptide_id",
        "label",
        "score",
        "precursor_q",
        "apex_rt",
    ];
    let reader = tf
        .batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &["label"])
        .with_context(|| format!("reading the bootstrap scored table {scored}"))?;
    let in_schema = reader.schema();
    let i_cid = in_schema.index_of("candidate_id")?;
    let i_pform = in_schema.index_of("peptidoform")?;
    let i_charge = in_schema.index_of("charge")?;
    let i_base = in_schema.index_of("base_peptide_id")?;
    let i_label = in_schema.index_of("label")?;
    let i_score = in_schema.index_of("score")?;
    let i_pq = in_schema.index_of("precursor_q")?;
    let i_apex = in_schema.index_of("apex_rt")?;

    // candidate_id -> its best-scoring confident target anchor. Ordered, so the output
    // order is the candidate order whatever order the scored table holds.
    let mut best: BTreeMap<u32, BestAnchor> = BTreeMap::new();
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let len = batch.num_rows();
        let a_cid = batch
            .column(i_cid)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'candidate_id' is not u32"))?;
        let a_pform = batch
            .column(i_pform)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow::anyhow!("column 'peptidoform' is not utf8"))?;
        let a_charge = batch
            .column(i_charge)
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'charge' is not i32"))?;
        let a_base = batch
            .column(i_base)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'base_peptide_id' is not u32"))?;
        let label = StrBatch::of(batch.column(i_label))
            .ok_or_else(|| anyhow::anyhow!("column 'label' is not utf8"))?;
        let a_score = batch
            .column(i_score)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'score' is not f64"))?;
        let a_pq = batch
            .column(i_pq)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'precursor_q' is not f64"))?;
        let a_apex = batch
            .column(i_apex)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'apex_rt' is not f64"))?;

        require_no_nulls(a_cid, "candidate_id", scored, row_offset)?;
        require_no_nulls(a_pform, "peptidoform", scored, row_offset)?;
        require_no_nulls(a_charge, "charge", scored, row_offset)?;
        require_no_nulls(a_base, "base_peptide_id", scored, row_offset)?;

        let cid_vals = a_cid.values();
        let charge_vals = a_charge.values();
        let base_vals = a_base.values();
        let score_nulls = a_score.null_count() > 0;
        let pq_nulls = a_pq.null_count() > 0;
        let apex_nulls = a_apex.null_count() > 0;

        let target_key = match &label {
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                if let Some(nl) = key_nulls {
                    if let Some(pos) = (0..len).find(|&k| nl.is_null(k)) {
                        anyhow::bail!(
                            "column 'label' in {scored} has NULL at row {}",
                            row_offset + pos
                        );
                    }
                }
                if values.null_count() > 0 {
                    if let Some(pos) = (0..len).find(|&k| values.is_null(keys[k] as usize)) {
                        anyhow::bail!(
                            "column 'label' in {scored} has NULL at row {}",
                            row_offset + pos
                        );
                    }
                }
                (0..values.len())
                    .find(|&k| !values.is_null(k) && values.value(k) == "target")
                    .map(|k| k as i32)
            }
            StrBatch::Plain(a) => {
                require_no_nulls(a, "label", scored, row_offset)?;
                None
            }
        };

        let mut consider = |i: usize| {
            let pq = f64_or_nan(a_pq, pq_nulls, i);
            let apex = f64_or_nan(a_apex, apex_nulls, i);
            let score = f64_or_nan(a_score, score_nulls, i);
            if !pq.is_finite() || pq > q || !apex.is_finite() || !score.is_finite() {
                return;
            }
            match best.entry(cid_vals[i]) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(BestAnchor {
                        peptidoform: a_pform.value(i).to_owned(),
                        charge: charge_vals[i],
                        base_peptide_id: base_vals[i],
                        score,
                        precursor_q: pq,
                        apex_rt: apex,
                    });
                }
                std::collections::btree_map::Entry::Occupied(mut o) => {
                    let cur = o.get_mut();
                    if beats((score, pq, apex), (cur.score, cur.precursor_q, cur.apex_rt)) {
                        cur.peptidoform.clear();
                        cur.peptidoform.push_str(a_pform.value(i));
                        cur.charge = charge_vals[i];
                        cur.base_peptide_id = base_vals[i];
                        cur.score = score;
                        cur.precursor_q = pq;
                        cur.apex_rt = apex;
                    }
                }
            }
        };

        match label {
            StrBatch::Dict { keys, .. } => {
                if let Some(tk) = target_key {
                    for (i, &k) in keys.iter().enumerate().take(len) {
                        if k == tk {
                            consider(i);
                        }
                    }
                }
            }
            StrBatch::Plain(a) => {
                for i in 0..len {
                    if a.value(i) == "target" {
                        consider(i);
                    }
                }
            }
        }
        row_offset += len;
    }

    let total_before_cap = best.len();
    let mut out_cid = Vec::with_capacity(total_before_cap);
    let mut out_pform = Vec::with_capacity(total_before_cap);
    let mut out_charge = Vec::with_capacity(total_before_cap);
    let mut out_base = Vec::with_capacity(total_before_cap);
    let mut out_score = Vec::with_capacity(total_before_cap);
    let mut out_pq = Vec::with_capacity(total_before_cap);
    let mut out_apex = Vec::with_capacity(total_before_cap);
    for (c, a) in best {
        out_cid.push(c);
        out_pform.push(a.peptidoform);
        out_charge.push(a.charge);
        out_base.push(a.base_peptide_id);
        out_score.push(a.score);
        out_pq.push(a.precursor_q);
        out_apex.push(a.apex_rt);
    }
    let (out_cid, out_pform, out_charge, out_base, out_score, out_pq, out_apex) =
        if let Some(cap) = max_anchors.filter(|&cap| total_before_cap > cap) {
            let all_idx: Vec<usize> = (0..total_before_cap).collect();
            let picked =
                select_anchors_stratified(&all_idx, &out_cid, &out_score, &out_pq, &out_apex, cap);
            let mut p_cid = Vec::with_capacity(picked.len());
            let mut p_pform = Vec::with_capacity(picked.len());
            let mut p_charge = Vec::with_capacity(picked.len());
            let mut p_base = Vec::with_capacity(picked.len());
            let mut p_score = Vec::with_capacity(picked.len());
            let mut p_pq = Vec::with_capacity(picked.len());
            let mut p_apex = Vec::with_capacity(picked.len());
            for i in picked {
                p_cid.push(out_cid[i]);
                p_pform.push(std::mem::take(&mut out_pform[i]));
                p_charge.push(out_charge[i]);
                p_base.push(out_base[i]);
                p_score.push(out_score[i]);
                p_pq.push(out_pq[i]);
                p_apex.push(out_apex[i]);
            }
            (p_cid, p_pform, p_charge, p_base, p_score, p_pq, p_apex)
        } else {
            (
                out_cid, out_pform, out_charge, out_base, out_score, out_pq, out_apex,
            )
        };
    let rows = out_cid.len();
    let mut bases = out_base.clone();
    bases.sort_unstable();
    bases.dedup();
    let base_peptides = bases.len();

    let out_schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int32, false),
        Field::new("base_peptide_id", DataType::UInt32, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("score", DataType::Float64, false),
        Field::new("spectrum_q", DataType::Float64, false),
        Field::new("observed_rt", DataType::Float64, false),
    ]));
    let mut writer = BatchWriter::new(out, out_schema.clone())
        .with_context(|| format!("writing the search anchors {out}"))?;
    if rows == 0 {
        let batch = RecordBatch::try_new(
            out_schema,
            vec![
                Arc::new(UInt32Array::from(Vec::<u32>::new())),
                Arc::new(StringArray::from(Vec::<&str>::new())),
                Arc::new(Int32Array::from(Vec::<i32>::new())),
                Arc::new(UInt32Array::from(Vec::<u32>::new())),
                Arc::new(StringArray::from(Vec::<&str>::new())),
                Arc::new(Float64Array::from(Vec::<f64>::new())),
                Arc::new(Float64Array::from(Vec::<f64>::new())),
                Arc::new(Float64Array::from(Vec::<f64>::new())),
            ],
        )?;
        writer.write(&batch)?;
    } else {
        let mut lo = 0usize;
        while lo < rows {
            let hi = (lo + WRITE_TABLE_CHUNK_ROWS).min(rows);
            let batch = RecordBatch::try_new(
                out_schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(out_cid[lo..hi].to_vec())),
                    Arc::new(StringArray::from_iter_values(
                        out_pform[lo..hi].iter().map(String::as_str),
                    )),
                    Arc::new(Int32Array::from(out_charge[lo..hi].to_vec())),
                    Arc::new(UInt32Array::from(out_base[lo..hi].to_vec())),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        "target",
                        hi - lo,
                    ))),
                    Arc::new(Float64Array::from(out_score[lo..hi].to_vec())),
                    Arc::new(Float64Array::from(out_pq[lo..hi].to_vec())),
                    Arc::new(Float64Array::from(out_apex[lo..hi].to_vec())),
                ],
            )?;
            writer.write(&batch)?;
            lo = hi;
        }
    }
    writer
        .close()
        .with_context(|| format!("writing the search anchors {out}"))?;
    Ok((
        AnchorTable {
            rows,
            base_peptides,
        },
        total_before_cap,
    ))
}

/// The inputs of one run's bootstrap pass and refit.
pub struct Refit<'a> {
    pub cfg: &'a Config,
    pub config_hash: &'a str,
    pub converted: &'a convert::ConvertOutputs,
    /// The table the multi-head calibration re-predicts (the base library).
    pub lib_p_base: &'a str,
    pub lib_f: &'a str,
    pub seed: &'a str,
    /// The run's output directory.
    pub out: &'a str,
    /// The seed-anchored multi-head library, from [`seed_library_path`].
    pub seed_library: &'a str,
    pub mh_heads: usize,
    /// Torch threads of the refit's DeepLC worker.
    pub threads: usize,
    /// The base library carries placeholder iRT that the calibration must replace in full.
    pub irt_placeholder: bool,
    /// Target anchors the seed calibration used, for the log line.
    pub seed_anchors: usize,
}

/// What the refit produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The library the rest of the run reads: `<out>/fragment_library_precursors_multihead.parquet`.
    pub library: String,
    /// `Some` when the library was refitted on search anchors; `None` when the bootstrap
    /// fell back to the seed-anchored library.
    pub anchors: Option<AnchorTable>,
    /// The anchor table, when one was written.
    pub anchors_path: Option<String>,
    /// `true` only when the bootstrap search (`run_experiment::finish_run`: rt-im-train
    /// through compete) completed successfully in this process, so a surrounding
    /// [`crate::sched::PeakWindow`] measured a full search of this run; `false` when
    /// the pass failed or fell back before `finish_run` completed.
    pub search_completed: bool,
}

/// Run the bootstrap pass and refit the multi-head calibration on its anchors, or keep the
/// seed-anchored library when that is not possible. Either way the library ends up at
/// `<out>/fragment_library_precursors_multihead.parquet` and its `.summary.json` records the
/// anchor source. Only a failure to move the seed-anchored library into place is an error.
pub fn refit(p: &Refit) -> Result<Outcome> {
    refit_with(p, bootstrap_and_refit)
}

fn refit_with<F>(p: &Refit, run_pass: F) -> Result<Outcome>
where
    F: FnOnce(&Refit, &str, &str, &mut bool) -> Result<(AnchorTable, usize)> + Send,
{
    let library = format!("{}/{MULTIHEAD_LIBRARY}", p.out);
    let anchors_path = format!("{}/{ANCHORS}", dir(p.out));
    let mut search_completed = false;
    // The bootstrap search runs on the adaptation's thread share: under `run-experiment`'s
    // overlap (`auto` choosing `search` on the first run) the fronts of the other runs hold
    // the rest of the pool. No stage's output depends on its thread count.
    let result = {
        let pass = || run_pass(p, &library, &anchors_path, &mut search_completed);
        if p.threads > 0 && p.threads < rayon::current_num_threads() {
            match rayon::ThreadPoolBuilder::new()
                .num_threads(p.threads)
                .thread_name(|i| format!("mumdia-rt-bootstrap-{i}"))
                .stack_size(crate::sched::WORKER_STACK_BYTES)
                .build()
            {
                Ok(pool) => pool.install(pass),
                Err(e) => Err(anyhow::anyhow!(
                    "building the bootstrap pass's thread pool: {e}"
                )),
            }
        } else {
            pass()
        }
    };
    let outcome = match result {
        Ok((table, total_before_cap)) => {
            record_anchor_source(
                &library,
                serde_json::json!({
                    "anchor_source": "search",
                    "bootstrap_profile": "lightweight",
                    "search_anchors": {
                        "table": anchors_path,
                        "rows": table.rows,
                        "base_peptides": table.base_peptides,
                        "total_confident_targets": total_before_cap,
                        "q_train": p.cfg.rt_im_train.q_train,
                        "seed_anchors": p.seed_anchors,
                        "seed_library": p.seed_library,
                    },
                }),
            );
            Ok(Outcome {
                library,
                anchors: Some(table),
                anchors_path: Some(anchors_path),
                search_completed,
            })
        }
        Err(e) => {
            let reason = format!("{e:#}");
            warn!(
                run = %p.out,
                reason = %reason,
                "rt-bootstrap: keeping the seed-anchored multi-head library \
                 (rt_im_train.multihead_anchors = search or auto could not refit it)"
            );
            move_into_place(p.seed_library, &library)?;
            record_anchor_source(
                &library,
                serde_json::json!({
                    "anchor_source": "seed",
                    "search_anchors_fallback": reason,
                }),
            );
            let written = std::path::Path::new(&anchors_path).exists();
            Ok(Outcome {
                library,
                anchors: None,
                anchors_path: written.then_some(anchors_path),
                search_completed,
            })
        }
    };
    // Below `output.retain = all` nothing of the pass is kept, and nothing reads it after the
    // refit: its windows, its scored table and the seed-anchored library copy (moved to the
    // usual name when the refit failed) go now. The anchor table stays until the end of the
    // run, which records it in the manifest; the JSON records stay.
    if p.cfg.output.retain != mumdia_core::config::Retain::All {
        crate::retain::remove_early_in(
            &dir(p.out),
            crate::retain::Class::Intermediate,
            "rt_bootstrap after the refit",
            // The recalibration PSMs are read by the final pass (`recal::recalibration`).
            |n| n.ends_with(".parquet") && n != ANCHORS && n != recal::RECAL_PSMS,
        );
    }
    outcome
}

/// Lightweight chain configuration for the RT bootstrap pass: keep only the promoted
/// peak(s) per candidate and omit side outputs the bootstrap pass deletes or never reads.
/// Leaves `features.set` and `features.im_features` untouched.
fn bootstrap_chain_config(cfg: &Config) -> Config {
    let mut c = cfg.clone();
    c.extract.retain_top_peaks = c.extract.promote_top_peaks.max(1);
    c.extract.emit_candidate_audit = false;
    c.extract.emit_gate_diagnostics = false;
    c.extract.q1_traces = mumdia_core::config::ZtSwitch::Off;
    c.features.emit_pin = false;
    c
}

/// Lightweight rescore configuration for the RT bootstrap pass. Always uses a single seed;
/// for `nn_torch` with a configured Python interpreter, caps `train_subsample` (a no-op on
/// low-input runs) and, on bulk runs (`seed_anchors >= multihead_search_below`), selects the
/// compact feature subset (when neither `features` nor `features_file` is explicitly set)
/// and caps `num_iter`. Low-input runs retain full `Extended` features so anchor-starved
/// pools do not lose calibration anchors. Leaves `shadow_min_shared` and
/// `shadow_im_tolerance` untouched.
fn bootstrap_rescore_config(
    cfg: &Config,
    available_features: &[String],
    seed_anchors: usize,
) -> mumdia_core::config::RescoreConfig {
    let mut rc = cfg.rescore.clone();
    rc.seeds = 1;
    let is_bulk = seed_anchors >= cfg.rt_im_train.multihead_search_below;
    if rc.classifier == mumdia_core::config::RescorerKind::NnTorch && rc.python.is_some() {
        if rc.train_subsample == 0.0 || rc.train_subsample > BOOTSTRAP_NN_TRAIN_SUBSAMPLE {
            rc.train_subsample = BOOTSTRAP_NN_TRAIN_SUBSAMPLE;
        }
        if is_bulk {
            if rc.features.is_none() && rc.features_file.is_none() {
                if let Some(cols) =
                    crate::stages::rescore::bootstrap_compact_features(available_features)
                {
                    rc.features = Some(cols);
                }
            }
            rc.num_iter = rc.num_iter.clamp(1, BOOTSTRAP_NN_BULK_ITERS);
        }
    }
    rc
}

/// The bootstrap pass and the refit; any error means "keep the seed-anchored library".
fn bootstrap_and_refit(
    p: &Refit,
    library: &str,
    anchors_path: &str,
    search_completed: &mut bool,
) -> Result<(AnchorTable, usize)> {
    let cfg = p.cfg;
    let bdir = dir(p.out);
    std::fs::create_dir_all(&bdir).with_context(|| format!("creating {bdir}"))?;
    // A reused output directory may hold an earlier run's anchors; they must not be taken
    // for this run's when the pass fails before writing its own.
    std::fs::remove_file(anchors_path).ok();
    recal::remove_stale(&bdir);
    let drop_run_windows = cfg.output.retain != mumdia_core::config::Retain::All;
    // From here every way out of the pass removes its widest tables.
    let wide = WideTables::new(&bdir, drop_run_windows);
    info!(
        run = %p.out,
        "rt-bootstrap: searching the run on the seed-anchored library to collect search anchors"
    );
    let chain_cfg = bootstrap_chain_config(cfg);
    let (competed, _chrom) = run_experiment::finish_run(
        &chain_cfg,
        p.config_hash,
        p.seed_library,
        p.lib_f,
        p.converted,
        p.seed,
        &bdir,
        // The pass only collects anchors: no retrace (`chain::ChainParams::retrace`).
        false,
        crate::stages::chain::PassExtras {
            skip_chrom_im: p.seed_anchors >= p.cfg.rt_im_train.multihead_search_below,
            elide_run_windows: drop_run_windows && !chain_cfg.prescreen.enabled,
            skip_output_hash: true,
            ..Default::default()
        },
        None,
        None,
    )
    .context("the bootstrap search (rt-im-train to compete) failed")?;
    *search_completed = true;
    wide.drop_after_finish();
    let scored = format!("{bdir}/psms_scored.parquet");
    let windows = vec![p.converted.isolation_windows.clone()];
    let psms = vec![format!("{bdir}/psms_extracted.parquet")];
    let schema = crate::stages::features::FeatureSchema::read(&competed)
        .context("reading feature schema for the bootstrap rescore")?;
    let rescore_cfg = bootstrap_rescore_config(cfg, &schema.feature_columns, p.seed_anchors);
    info!(stage = %"rt-bootstrap-rescore", "run: stage start");
    rescore::run_with_hash(
        rescore::RescoreParams {
            competed: std::slice::from_ref(&competed),
            sources: None,
            out: &scored,
            work_dir: &rescore::sidecar_work_dir(&format!("{bdir}/sidecar_work")),
            script_dir: &cfg.predict_frag.sidecar_script_dir,
            cfg: &rescore_cfg,
            config_hash: p.config_hash,
            shadow: Some(
                crate::stages::shadow::ShadowInputs::new(p.lib_f, &windows)
                    .with_psms_extracted(&psms),
            ),
        },
        false,
    )
    .context("the bootstrap single-run rescore failed")?;
    wide.drop_after_rescore();
    // `bootstrap_im_mass_anchors`: the final pass's 1/K0 and mass calibration from this
    // search, while its extracted table still exists. Independent of the refit below: a
    // failure here keeps the seed's calibrations, never the seed-anchored library.
    if cfg.rt_im_train.bootstrap_im_mass_anchors
        && crate::instrument::spectra_has_im(&p.converted.ms2)
    {
        if let Err(e) = recal::write(&recal::RecalParams {
            cfg,
            scored: &scored,
            psms_extracted: &format!("{bdir}/psms_extracted.parquet"),
            ms2: &p.converted.ms2,
            lib_f: p.lib_f,
            seed: p.seed,
            dir: &bdir,
        }) {
            recal::remove_stale(&bdir);
            warn!(
                run = %p.out,
                reason = %format!("{e:#}"),
                "rt-bootstrap: the final pass keeps the seed's ion-mobility and fragment mass \
                 calibration (rt_im_train.bootstrap_im_mass_anchors could not use the bootstrap \
                 search)"
            );
        }
    }
    // The bootstrap's widest tables are only an input of the rescore that just read them:
    // they go now, before the refit, rather than at the end of the pass.
    // The scored table, the windows and the anchors stay as the pass's record.
    drop(wide);

    let q = cfg.rt_im_train.q_train;
    let need = cfg.rt_im_train.min_seed_for_calibration.max(2);
    let (table, total_before_cap) =
        write_search_anchors_capped(&scored, q, Some(MAX_REFIT_ANCHORS.max(need)), anchors_path)?;
    if table.base_peptides < need {
        anyhow::bail!(
            "the bootstrap search found {} target base peptides at precursor_q <= {q} \
             (need rt_im_train.min_seed_for_calibration = {need})",
            table.base_peptides
        );
    }
    info!(
        run = %p.out,
        search_anchors = table.rows,
        total_confident_targets = total_before_cap,
        base_peptides = table.base_peptides,
        seed_anchors = p.seed_anchors,
        q_train = q,
        "rt-bootstrap: refitting the multi-head calibration on {} search anchors \
         (of {} confident targets, observed RT = apex_rt) instead of {} seed anchors",
        table.rows,
        total_before_cap,
        p.seed_anchors
    );
    let python = cfg
        .predict_frag
        .deeplc_python
        .as_deref()
        .context("no DeepLC interpreter for the refit")?;
    let script =
        crate::sidecar::resolve_script(&cfg.predict_frag.sidecar_script_dir, "deeplc_finetune.py");
    info!(stage = %"rt-bootstrap-refit", "run: stage start");
    crate::sidecar::run_deeplc_multihead(
        python,
        &script,
        p.lib_p_base,
        anchors_path,
        library,
        p.mh_heads,
        q,
        cfg.rt_im_train.window_holdout_frac,
        p.threads,
        cfg.rt_im_train.deeplc_predict_shards,
        crate::cache::projection_dir(cfg).as_ref(),
    )
    .context("the multi-head refit on the search anchors failed")?;
    if p.irt_placeholder {
        crate::sidecar::require_every_row_repredicted(library)?;
    }
    Ok((table, total_before_cap))
}

/// Move the seed-anchored library (and its summary) to the usual name.
fn move_into_place(from: &str, to: &str) -> Result<()> {
    for (src, dst) in [
        (from.to_string(), to.to_string()),
        (format!("{from}.summary.json"), format!("{to}.summary.json")),
    ] {
        if !std::path::Path::new(&src).exists() {
            // The summary is the worker's; a library without one is still a library.
            if src.ends_with(".summary.json") {
                continue;
            }
            anyhow::bail!("the seed-anchored multi-head library {src} does not exist");
        }
        if std::fs::rename(&src, &dst).is_err() {
            std::fs::copy(&src, &dst)
                .with_context(|| format!("moving {src} to {dst}"))
                .map(|_| ())?;
        }
    }
    Ok(())
}

/// Merge `fields` into `<library>.summary.json`, creating it when the worker wrote none.
/// Provenance only: a failure here is logged, never fatal.
pub(crate) fn record_anchor_source(library: &str, fields: serde_json::Value) {
    let path = format!("{library}.summary.json");
    let mut v: serde_json::Value = mumdia_io::json::read_json(&path)
        .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
    if let (Some(obj), Some(add)) = (v.as_object_mut(), fields.as_object()) {
        for (k, val) in add {
            obj.insert(k.clone(), val.clone());
        }
    }
    if let Err(e) = mumdia_io::json::write_json(&path, &v) {
        warn!(path = %path, error = %format!("{e:#}"), "rt-bootstrap: could not record the anchor source");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::{Col, Table};

    fn tmp(name: &str) -> String {
        let d = std::env::temp_dir().join(format!(
            "mumdia_rt_bootstrap_{}_{}",
            std::process::id(),
            name
        ));
        std::fs::create_dir_all(&d).unwrap();
        d.to_string_lossy().replace('\\', "/")
    }

    /// A scored table in rescore's column shape, with the columns the writer reads.
    #[allow(clippy::type_complexity)]
    fn scored(path: &str, rows: &[(u32, &str, i32, u32, &str, f64, f64, f64)]) {
        mumdia_io::table::write_table(
            path,
            vec![
                Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::Str(
                    "peptidoform".into(),
                    rows.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::I32("charge".into(), rows.iter().map(|r| r.2).collect()),
                Col::U32("base_peptide_id".into(), rows.iter().map(|r| r.3).collect()),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.4.to_string()).collect(),
                ),
                Col::F64("score".into(), rows.iter().map(|r| r.5).collect()),
                Col::F64("precursor_q".into(), rows.iter().map(|r| r.6).collect()),
                Col::F64("apex_rt".into(), rows.iter().map(|r| r.7).collect()),
                // A column the writer must ignore.
                Col::F64("q_value".into(), vec![0.0; rows.len()]),
            ],
        )
        .unwrap();
    }

    #[test]
    fn the_anchor_table_keeps_confident_targets_one_row_per_candidate_in_candidate_order() {
        let d = tmp("select");
        let s = format!("{d}/scored.parquet");
        scored(
            &s,
            &[
                // cid, peptidoform, z, base, label, score, precursor_q, apex_rt
                (7, "PEPTIDEK", 2, 70, "target", 5.0, 0.001, 600.0),
                (3, "ELVISK", 2, 30, "target", 4.0, 0.010, 300.0), // at q: kept
                (4, "ELVISK", 3, 30, "target", 3.0, 0.005, 301.0), // same base, other charge
                (9, "DECOYK", 2, 90, "decoy", 9.0, 0.000, 900.0),  // decoy: dropped
                (5, "LOSERK", 2, 50, "target", 2.0, 1.000, 500.0), // grouped loser: dropped
                (6, "WIDEK", 2, 60, "target", 2.5, 0.011, 610.0),  // above q: dropped
                (8, "NANRTK", 2, 80, "target", 6.0, 0.001, f64::NAN), // no apex: dropped
                (7, "PEPTIDEK", 2, 70, "target", 6.0, 0.002, 602.0), // better row of cid 7
                (7, "PEPTIDEK", 2, 70, "target", 6.0, 0.002, 604.0), // tie: first kept
            ],
        );
        let out = format!("{d}/anchors.parquet");
        let t = write_search_anchors(&s, 0.01, &out).unwrap();
        assert_eq!(
            t,
            AnchorTable {
                rows: 3,
                base_peptides: 2
            }
        );
        let a = Table::read(&out).unwrap();
        assert_eq!(a.u32("candidate_id").unwrap(), vec![3, 4, 7]);
        assert_eq!(
            a.str("peptidoform").unwrap(),
            vec!["ELVISK", "ELVISK", "PEPTIDEK"]
        );
        assert_eq!(a.i32("charge").unwrap(), vec![2, 3, 2]);
        assert_eq!(a.u32("base_peptide_id").unwrap(), vec![30, 30, 70]);
        assert_eq!(a.str("label").unwrap(), vec!["target"; 3]);
        assert_eq!(a.f64("score").unwrap(), vec![4.0, 3.0, 6.0]);
        assert_eq!(a.f64("spectrum_q").unwrap(), vec![0.010, 0.005, 0.002]);
        assert_eq!(a.f64("observed_rt").unwrap(), vec![300.0, 301.0, 602.0]);
        // The exact column set and types `deeplc_finetune.py::build_reference` reads, with
        // the engine's string type (utf8, not large_utf8).
        use arrow::datatypes::DataType;
        let want = [
            ("candidate_id", DataType::UInt32),
            ("peptidoform", DataType::Utf8),
            ("charge", DataType::Int32),
            ("base_peptide_id", DataType::UInt32),
            ("label", DataType::Utf8),
            ("score", DataType::Float64),
            ("spectrum_q", DataType::Float64),
            ("observed_rt", DataType::Float64),
        ];
        let got: Vec<(String, DataType)> = a
            .schema
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect();
        assert_eq!(
            got,
            want.iter()
                .map(|(n, t)| (n.to_string(), t.clone()))
                .collect::<Vec<_>>()
        );
        // Deterministic: the same input writes the same bytes.
        let out2 = format!("{d}/anchors2.parquet");
        write_search_anchors(&s, 0.01, &out2).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&out2).unwrap());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn an_empty_selection_writes_an_empty_table_with_the_columns() {
        let d = tmp("empty");
        let s = format!("{d}/scored.parquet");
        scored(&s, &[(1, "AK", 2, 1, "decoy", 1.0, 0.0, 10.0)]);
        let out = format!("{d}/anchors.parquet");
        let t = write_search_anchors(&s, 0.01, &out).unwrap();
        assert_eq!(
            t,
            AnchorTable {
                rows: 0,
                base_peptides: 0
            }
        );
        let a = Table::read(&out).unwrap();
        assert_eq!(a.nrows, 0);
        assert!(a.column_names().contains(&"observed_rt".to_string()));
        std::fs::remove_dir_all(&d).ok();
    }

    /// Two rows of one candidate at one score: the anchor is the one with the lower q, then
    /// the earlier apex, in whichever order the scored table holds them.
    #[test]
    #[allow(clippy::type_complexity)]
    fn equal_scores_do_not_go_by_the_order_of_the_table() {
        assert!(beats((2.0, 0.5, 9.0), (1.0, 0.0, 1.0)));
        assert!(beats((1.0, 0.001, 9.0), (1.0, 0.002, 1.0)));
        assert!(beats((1.0, 0.001, 4.0), (1.0, 0.001, 9.0)));
        assert!(!beats((1.0, 0.001, 4.0), (1.0, 0.001, 4.0)));
        let d = tmp("ties");
        let early = (7, "AK", 2, 1, "target", 3.0, 0.001, 40.0);
        let late = (7, "AK", 2, 1, "target", 3.0, 0.001, 90.0);
        let apex = |rows: &[(u32, &str, i32, u32, &str, f64, f64, f64)], name: &str| {
            let (s, out) = (
                format!("{d}/{name}.parquet"),
                format!("{d}/{name}_a.parquet"),
            );
            scored(&s, rows);
            write_search_anchors(&s, 0.01, &out).unwrap();
            Table::read(&out).unwrap().f64("observed_rt").unwrap()
        };
        assert_eq!(apex(&[early, late], "one"), vec![40.0]);
        assert_eq!(apex(&[late, early], "two"), vec![40.0]);
        std::fs::remove_dir_all(&d).ok();
    }

    /// The pass's widest tables and its work directory go when the guard is dropped, on
    /// every way out of the pass; its record (scored table, anchors, JSON) stays.
    #[test]
    fn the_wide_tables_go_however_the_pass_ends() {
        let d = tmp("wide");
        let f = |n: &str| format!("{d}/{n}");
        let gone = [
            "psms_extracted.parquet",
            "psms_extracted.parquet.peaks.parquet",
            "chromatograms.parquet",
            "chromatograms_q1.parquet",
            "features.parquet",
            "run.pin",
            "psms_competed.parquet",
        ];
        let kept = ["psms_scored.parquet", ANCHORS, "cal.json"];
        let pass = |fail: bool| -> Result<()> {
            for n in gone.iter().chain(&kept) {
                std::fs::write(f(n), b"x").unwrap();
            }
            std::fs::create_dir_all(f("sidecar_work")).unwrap();
            std::fs::write(f("sidecar_work/features.npy"), b"x").unwrap();
            let _wide = WideTables::new(&d, false);
            if fail {
                anyhow::bail!("the bootstrap search failed");
            }
            Ok(())
        };
        for fail in [true, false] {
            assert_eq!(pass(fail).is_err(), fail);
            for n in gone {
                assert!(!std::path::Path::new(&f(n)).exists(), "{n} (fail {fail})");
            }
            for n in kept {
                assert!(std::path::Path::new(&f(n)).exists(), "{n} (fail {fail})");
            }
            // `MUMDIA_KEEP_HANDOFF` keeps the sidecar's files, and then this directory.
            assert_eq!(
                std::path::Path::new(&f("sidecar_work")).exists(),
                rescore::keep_handoff()
            );
        }
        std::fs::remove_dir_all(&d).ok();
    }

    fn plan(q_train: f64, n_anchors: usize) -> AnchorPlan {
        AnchorPlan {
            q_train,
            n_anchors,
            sufficient: true,
        }
    }

    #[test]
    fn the_seed_library_moves_into_the_bootstrap_directory_only_when_searching() {
        let d = tmp("paths");
        assert_eq!(
            seed_library_path(false, &d),
            format!("{d}/{MULTIHEAD_LIBRARY}"),
            "without the bootstrap the seed-anchored library has the usual name"
        );
        assert_eq!(
            seed_library_path(true, &d),
            format!("{d}/{DIR}/{MULTIHEAD_LIBRARY}")
        );
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn seed_and_search_ignore_the_anchor_count() {
        let mut seed = Config::default();
        seed.rt_im_train.multihead_anchors = MultiheadAnchors::Seed;
        let mut search = Config::default();
        search.rt_im_train.multihead_anchors = MultiheadAnchors::Search;
        for p in [plan(0.01, 10), plan(0.01, 100_000), plan(0.05, 60)] {
            assert!(!active(&seed, 80, &p, false));
            assert!(!active(&seed, 80, &p, true));
            assert!(active(&search, 80, &p, false));
            assert!(
                !active(&search, 0, &p, false),
                "inert without a multi-head calibration"
            );
        }
        assert!(always(&search, 80));
        assert!(!always(&search, 0));
        assert!(!always(&seed, 80));
        assert!(
            !always(&Config::default(), 80),
            "auto is decided per run, never in advance"
        );
    }

    #[test]
    fn auto_searches_only_a_run_short_of_seed_anchors() {
        let cfg = Config::default();
        assert_eq!(cfg.rt_im_train.multihead_anchors, MultiheadAnchors::Auto);
        let below = cfg.rt_im_train.multihead_search_below;
        let q = cfg.rt_im_train.q_train;
        // Measured points: single cells (100-250) and a single-cell HeLa run (1,249) search;
        // Orbitrap AIF (5,025) and bulk Astral (13,786) keep the seed anchors.
        for n in [97, 250, 1_249, below - 1] {
            assert!(active(&cfg, 80, &plan(q, n), false), "{n} seed anchors");
        }
        for n in [below, 5_025, 13_786] {
            assert!(!active(&cfg, 80, &plan(q, n), false), "{n} seed anchors");
        }
        // Enough anchors only after relaxing q_train: short of anchors by definition.
        assert!(active(&cfg, 80, &plan(0.05, 10_000), false));
        // No multi-head calibration, or a grouped run: auto is seed.
        assert!(!active(&cfg, 0, &plan(q, 10), false));
        let mut grouped = Config::default();
        grouped.groups.window_groups = 4;
        assert!(!active(&grouped, 80, &plan(q, 10), false));
        // The threshold is the configured one; 0 searches only a relaxed run.
        let mut zero = Config::default();
        zero.rt_im_train.multihead_search_below = 0;
        assert!(!active(&zero, 80, &plan(q, 10), false));
        assert!(active(&zero, 80, &plan(0.02, 60), false));
        // decide() is active() plus a log line.
        assert!(decide(&cfg, 80, &plan(q, 10), false, "r0"));
        assert!(!decide(&cfg, 80, &plan(q, 13_786), false, "r0"));
    }

    #[test]
    fn auto_searches_a_run_with_ion_mobility_whatever_its_anchor_count() {
        // Measured on diaPASEF: 11,144 seed anchors on a 60 min HYE run and the search
        // anchors still gained 5.7% peptides; 4,639 on the 15 min E. coli run, +0.6%.
        let cfg = Config::default();
        let q = cfg.rt_im_train.q_train;
        for n in [10, 4_639, 11_144, 100_000] {
            assert!(
                active(&cfg, 80, &plan(q, n), true),
                "{n} seed anchors with 1/K0"
            );
            assert!(decide(&cfg, 80, &plan(q, n), true, "r0"));
        }
        // Still nothing without a multi-head calibration, and nothing on a grouped run.
        assert!(!active(&cfg, 0, &plan(q, 13_786), true));
        let mut grouped = Config::default();
        grouped.groups.window_groups = 4;
        assert!(!active(&grouped, 80, &plan(q, 13_786), true));
        // An explicit seed still means seed.
        let mut seed = Config::default();
        seed.rt_im_train.multihead_anchors = MultiheadAnchors::Seed;
        assert!(!active(&seed, 80, &plan(q, 10), true));
    }

    #[test]
    fn always_for_predicts_bootstrap_on_ion_mobility_under_auto() {
        let auto = Config::default();
        assert!(!always_for(&auto, 80, false));
        assert!(always_for(&auto, 80, true));
        assert!(!always_for(&auto, 0, true));

        let mut grouped = Config::default();
        grouped.groups.window_groups = 4;
        assert!(!always_for(&grouped, 80, true));

        let mut seed = Config::default();
        seed.rt_im_train.multihead_anchors = MultiheadAnchors::Seed;
        assert!(!always_for(&seed, 80, true));

        let mut search = Config::default();
        search.rt_im_train.multihead_anchors = MultiheadAnchors::Search;
        assert!(always_for(&search, 80, false));
    }

    #[test]
    fn auto_records_its_choice_beside_the_library() {
        let d = tmp("auto_record");
        let lib = format!("{d}/{MULTIHEAD_LIBRARY}");
        std::fs::write(format!("{lib}.summary.json"), br#"{"rows": 3}"#).unwrap();
        let cfg = Config::default();
        record_auto(&cfg, &plan(0.01, 13_786), false, false, &lib);
        let v: serde_json::Value =
            mumdia_io::json::read_json(&format!("{lib}.summary.json")).unwrap();
        assert_eq!(v["rows"], 3, "the worker's summary is kept");
        assert_eq!(v["anchor_source"], "seed");
        assert_eq!(v["anchors_auto"]["seed_anchors"], 13_786);
        assert_eq!(v["anchors_auto"]["chose"], "seed");
        assert_eq!(v["anchors_auto"]["ion_mobility"], false);
        assert_eq!(
            v["anchors_auto"]["multihead_search_below"],
            cfg.rt_im_train.multihead_search_below
        );
        assert_eq!(anchor_source(&lib).as_deref(), Some("seed"));

        // A search choice leaves the anchor source to the refit that recorded it.
        record_anchor_source(&lib, serde_json::json!({"anchor_source": "search"}));
        record_auto(&cfg, &plan(0.01, 200), false, true, &lib);
        assert_eq!(anchor_source(&lib).as_deref(), Some("search"));
        let v: serde_json::Value =
            mumdia_io::json::read_json(&format!("{lib}.summary.json")).unwrap();
        assert_eq!(v["anchors_auto"]["chose"], "search");

        // Under an explicit seed or search nothing is added.
        let other = format!("{d}/other.parquet");
        let mut seed = Config::default();
        seed.rt_im_train.multihead_anchors = MultiheadAnchors::Seed;
        record_auto(&seed, &plan(0.01, 10), false, false, &other);
        assert!(!std::path::Path::new(&format!("{other}.summary.json")).exists());
        assert_eq!(anchor_source(&other), None);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_failed_bootstrap_keeps_the_seed_library_under_the_usual_name_and_says_so() {
        // The bootstrap fails at once (no spectra to search); the seed-anchored library and
        // its summary must end up under the usual name with the anchor source recorded.
        let d = tmp("fallback");
        let bdir = dir(&d);
        std::fs::create_dir_all(&bdir).unwrap();
        let seed_lib = format!("{bdir}/{MULTIHEAD_LIBRARY}");
        std::fs::write(&seed_lib, b"not really a parquet").unwrap();
        std::fs::write(format!("{seed_lib}.summary.json"), br#"{"rows": 3}"#).unwrap();
        let mut cfg = Config::default();
        cfg.rt_im_train.multihead_anchors = MultiheadAnchors::Search;
        let co = convert::ConvertOutputs {
            ms1: format!("{d}/missing_ms1.parquet"),
            ms2: format!("{d}/missing_ms2.parquet"),
            isolation_windows: format!("{d}/missing_windows.parquet"),
            ms2_to_ms1: format!("{d}/missing_map.parquet"),
            hashes: convert::ConvertHashes {
                ms1: String::new(),
                ms2: String::new(),
                isolation_windows: String::new(),
                ms2_to_ms1: String::new(),
            },
            schemas: convert::ConvertSchemas::for_source(false),
        };
        let o = refit(&Refit {
            cfg: &cfg,
            config_hash: "h",
            converted: &co,
            lib_p_base: &format!("{d}/missing_lib.parquet"),
            lib_f: &format!("{d}/missing_frag.parquet"),
            seed: &format!("{d}/missing_seed.parquet"),
            out: &d,
            seed_library: &seed_lib,
            mh_heads: 80,
            threads: 1,
            irt_placeholder: false,
            seed_anchors: 120,
        })
        .expect("a failed bootstrap is a fallback, not an error");
        let usual = format!("{d}/{MULTIHEAD_LIBRARY}");
        assert_eq!(o.library, usual);
        assert_eq!(o.anchors, None);
        assert!(!o.search_completed);
        assert_eq!(std::fs::read(&usual).unwrap(), b"not really a parquet");
        let summary: serde_json::Value =
            mumdia_io::json::read_json(&format!("{usual}.summary.json")).unwrap();
        assert_eq!(summary["rows"], 3, "the worker's summary is kept");
        assert_eq!(summary["anchor_source"], "seed");
        assert!(summary["search_anchors_fallback"].is_string());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn refit_sets_search_completed_only_when_finish_run_completes() {
        let make_inputs = |tag: &str| {
            let d = tmp(tag);
            let bdir = dir(&d);
            std::fs::create_dir_all(&bdir).unwrap();
            let seed_lib = format!("{bdir}/{MULTIHEAD_LIBRARY}");
            std::fs::write(&seed_lib, b"seed library").unwrap();
            std::fs::write(format!("{seed_lib}.summary.json"), br#"{"rows": 3}"#).unwrap();
            let mut cfg = Config::default();
            cfg.rt_im_train.multihead_anchors = MultiheadAnchors::Search;
            let co = convert::ConvertOutputs {
                ms1: format!("{d}/missing_ms1.parquet"),
                ms2: format!("{d}/missing_ms2.parquet"),
                isolation_windows: format!("{d}/missing_windows.parquet"),
                ms2_to_ms1: format!("{d}/missing_map.parquet"),
                hashes: convert::ConvertHashes {
                    ms1: String::new(),
                    ms2: String::new(),
                    isolation_windows: String::new(),
                    ms2_to_ms1: String::new(),
                },
                schemas: convert::ConvertSchemas::for_source(false),
            };
            (d, seed_lib, cfg, co)
        };

        // 1. Early failure before `finish_run` completes.
        let (d1, seed1, cfg1, co1) = make_inputs("completed_early_err");
        let o1 = refit_with(
            &Refit {
                cfg: &cfg1,
                config_hash: "h",
                converted: &co1,
                lib_p_base: &format!("{d1}/missing_lib.parquet"),
                lib_f: &format!("{d1}/missing_frag.parquet"),
                seed: &format!("{d1}/missing_seed.parquet"),
                out: &d1,
                seed_library: &seed1,
                mh_heads: 80,
                threads: 1,
                irt_placeholder: false,
                seed_anchors: 120,
            },
            |_p, _lib, _anchors, _completed| anyhow::bail!("early failure before finish_run"),
        )
        .unwrap();
        assert_eq!(o1.anchors, None);
        assert!(!o1.search_completed);
        assert_eq!(std::fs::read(&o1.library).unwrap(), b"seed library");
        assert_eq!(anchor_source(&o1.library).as_deref(), Some("seed"));
        std::fs::remove_dir_all(&d1).ok();

        // 2. Late failure after `finish_run` completed (e.g., too few anchors or worker error).
        let (d2, seed2, cfg2, co2) = make_inputs("completed_late_err");
        let o2 = refit_with(
            &Refit {
                cfg: &cfg2,
                config_hash: "h",
                converted: &co2,
                lib_p_base: &format!("{d2}/missing_lib.parquet"),
                lib_f: &format!("{d2}/missing_frag.parquet"),
                seed: &format!("{d2}/missing_seed.parquet"),
                out: &d2,
                seed_library: &seed2,
                mh_heads: 80,
                threads: 1,
                irt_placeholder: false,
                seed_anchors: 120,
            },
            |_p, _lib, _anchors, completed| {
                *completed = true;
                anyhow::bail!("too few search anchors after finish_run")
            },
        )
        .unwrap();
        assert_eq!(o2.anchors, None);
        assert!(o2.search_completed);
        assert_eq!(std::fs::read(&o2.library).unwrap(), b"seed library");
        assert_eq!(anchor_source(&o2.library).as_deref(), Some("seed"));
        std::fs::remove_dir_all(&d2).ok();

        // 3. Full success.
        let (d3, seed3, cfg3, co3) = make_inputs("completed_ok");
        let table = AnchorTable {
            rows: 50,
            base_peptides: 40,
        };
        let o3 = refit_with(
            &Refit {
                cfg: &cfg3,
                config_hash: "h",
                converted: &co3,
                lib_p_base: &format!("{d3}/missing_lib.parquet"),
                lib_f: &format!("{d3}/missing_frag.parquet"),
                seed: &format!("{d3}/missing_seed.parquet"),
                out: &d3,
                seed_library: &seed3,
                mh_heads: 80,
                threads: 1,
                irt_placeholder: false,
                seed_anchors: 120,
            },
            |_p, lib, _anchors, completed| {
                *completed = true;
                std::fs::write(lib, b"refitted library").unwrap();
                Ok((table, table.rows))
            },
        )
        .unwrap();
        assert_eq!(o3.anchors, Some(table));
        assert_eq!(o3.anchors_path, Some(format!("{}/{ANCHORS}", dir(&d3))));
        assert!(o3.search_completed);
        assert_eq!(std::fs::read(&o3.library).unwrap(), b"refitted library");
        assert_eq!(anchor_source(&o3.library).as_deref(), Some("search"));
        std::fs::remove_dir_all(&d3).ok();
    }

    #[test]
    fn bootstrap_chain_config_strips_unused_side_outputs_and_peaks() {
        let mut cfg = Config::default();
        cfg.extract.retain_top_peaks = 5;
        cfg.extract.promote_top_peaks = 2;
        cfg.extract.emit_candidate_audit = true;
        cfg.extract.emit_gate_diagnostics = true;
        cfg.extract.q1_traces = mumdia_core::config::ZtSwitch::On;
        cfg.features.emit_pin = true;
        cfg.features.set = mumdia_core::config::FeatureSet::Extended;
        cfg.features.im_features = mumdia_core::config::ImFeatures::On;

        let c = bootstrap_chain_config(&cfg);
        assert_eq!(c.extract.retain_top_peaks, 2);
        assert!(!c.extract.emit_candidate_audit);
        assert!(!c.extract.emit_gate_diagnostics);
        assert_eq!(c.extract.q1_traces, mumdia_core::config::ZtSwitch::Off);
        assert!(!c.features.emit_pin);
        assert_eq!(c.features.set, cfg.features.set);
        assert_eq!(c.features.im_features, cfg.features.im_features);

        cfg.extract.promote_top_peaks = 0;
        let c_floor = bootstrap_chain_config(&cfg);
        assert_eq!(c_floor.extract.retain_top_peaks, 1);
    }

    #[test]
    fn bootstrap_rescore_config_applies_nn_profile_and_protects_native_tda_and_low_input() {
        use mumdia_core::config::RescorerKind;

        let available = vec!["rt_error_abs".to_string(), "frag_cosine".to_string()];
        let expected_compact = crate::stages::rescore::bootstrap_compact_features(&available);

        let mut cfg = Config::default();
        cfg.rescore.classifier = RescorerKind::NnTorch;
        cfg.rescore.python = Some("python".to_string());
        cfg.rescore.seeds = 3;
        cfg.rescore.num_iter = 10;
        cfg.rescore.train_subsample = 0.0;
        cfg.rescore.features = None;
        cfg.rescore.features_file = None;
        cfg.rescore.shadow_min_shared = 4;
        cfg.rescore.shadow_im_tolerance = 0.025;
        let threshold = cfg.rt_im_train.multihead_search_below;

        // Bulk NnTorch applies compact features, subsample cap, iteration cap, and seeds = 1.
        let bulk = bootstrap_rescore_config(&cfg, &available, threshold);
        assert_eq!(bulk.seeds, 1);
        assert_eq!(bulk.features, expected_compact);
        assert_eq!(bulk.train_subsample, BOOTSTRAP_NN_TRAIN_SUBSAMPLE);
        assert_eq!(bulk.num_iter, BOOTSTRAP_NN_BULK_ITERS);
        assert_eq!(bulk.shadow_min_shared, 4);
        assert_eq!(bulk.shadow_im_tolerance, 0.025);

        // Bulk NnTorch clamps train_subsample above cap and floors num_iter at 1.
        let mut clamp_cfg = cfg.clone();
        clamp_cfg.rescore.train_subsample = BOOTSTRAP_NN_TRAIN_SUBSAMPLE + 10_000.0;
        clamp_cfg.rescore.num_iter = 0;
        let clamped = bootstrap_rescore_config(&clamp_cfg, &available, threshold);
        assert_eq!(clamped.train_subsample, BOOTSTRAP_NN_TRAIN_SUBSAMPLE);
        assert_eq!(clamped.num_iter, 1);

        // Subsample already below cap is kept as configured.
        let mut small_sub = cfg.clone();
        small_sub.rescore.train_subsample = 10_000.0;
        let kept_sub = bootstrap_rescore_config(&small_sub, &available, threshold);
        assert_eq!(kept_sub.train_subsample, 10_000.0);

        // Low-input NnTorch keeps full Extended features and configured num_iter.
        let low = bootstrap_rescore_config(&cfg, &available, threshold.saturating_sub(1));
        assert_eq!(low.seeds, 1);
        assert_eq!(low.features, None);
        assert_eq!(low.train_subsample, BOOTSTRAP_NN_TRAIN_SUBSAMPLE);
        assert_eq!(low.num_iter, 10);

        // Explicit features and features_file are preserved untouched.
        let mut explicit_cols = cfg.clone();
        explicit_cols.rescore.features = Some(vec!["custom_feat".to_string()]);
        let got_cols = bootstrap_rescore_config(&explicit_cols, &available, threshold);
        assert_eq!(got_cols.features, Some(vec!["custom_feat".to_string()]));

        let mut explicit_file = cfg.clone();
        explicit_file.rescore.features_file = Some("features.txt".to_string());
        let got_file = bootstrap_rescore_config(&explicit_file, &available, threshold);
        assert_eq!(got_file.features, None);
        assert_eq!(got_file.features_file.as_deref(), Some("features.txt"));

        // NnTorch without python does not apply the NN profile.
        let mut no_py = cfg.clone();
        no_py.rescore.python = None;
        let got_no_py = bootstrap_rescore_config(&no_py, &available, threshold);
        assert_eq!(got_no_py.seeds, 1);
        assert_eq!(got_no_py.features, None);
        assert_eq!(got_no_py.train_subsample, 0.0);
        assert_eq!(got_no_py.num_iter, 10);

        // NativeTda is untouched except seeds = 1.
        let mut native = cfg.clone();
        native.rescore.classifier = RescorerKind::NativeTda;
        let got_native = bootstrap_rescore_config(&native, &available, threshold);
        assert_eq!(got_native.seeds, 1);
        assert_eq!(got_native.features, None);
        assert_eq!(got_native.train_subsample, 0.0);
        assert_eq!(got_native.num_iter, 10);
        assert_eq!(got_native.shadow_min_shared, 4);
        assert_eq!(got_native.shadow_im_tolerance, 0.025);
    }

    #[test]
    fn select_anchors_stratified_preserves_rt_bounds_prefers_top_scores_and_is_deterministic() {
        let mut cid = Vec::new();
        let mut score = Vec::new();
        let mut pq = Vec::new();
        let mut apex = Vec::new();
        // 12 rows spanning RT 10..=120; endpoints deliberately have the lowest score so we
        // verify they are pinned unconditionally.
        for k in 0..12usize {
            cid.push((100 - k) as u32);
            apex.push((k as f64 + 1.0) * 10.0);
            let s = if k == 0 || k == 11 {
                -5.0
            } else if k % 2 == 1 {
                20.0 + k as f64
            } else {
                1.0
            };
            score.push(s);
            pq.push(0.001 + (k % 3) as f64 * 0.001);
        }
        let rows: Vec<usize> = (0..cid.len()).collect();
        let mut rev_rows = rows.clone();
        rev_rows.reverse();

        // No-op when rows.len() <= max_anchors, and edge caps 0, 1, 2.
        assert_eq!(
            select_anchors_stratified(&rows, &cid, &score, &pq, &apex, 12),
            rows
        );
        assert!(select_anchors_stratified(&rows, &cid, &score, &pq, &apex, 0).is_empty());
        // Highest score is k = 9 (score 29.0).
        assert_eq!(
            select_anchors_stratified(&rows, &cid, &score, &pq, &apex, 1),
            vec![9]
        );
        let two = select_anchors_stratified(&rows, &cid, &score, &pq, &apex, 2);
        assert_eq!(two, vec![11, 0]); // sorted by ascending cid (89, 100)

        // Cap = 6 forces multiple strata (inner=10, budget=4, strata=4, 1 per stratum).
        let pick = select_anchors_stratified(&rows, &cid, &score, &pq, &apex, 6);
        assert_eq!(pick.len(), 6);
        assert!(pick.contains(&0), "global min-RT endpoint must be kept");
        assert!(pick.contains(&11), "global max-RT endpoint must be kept");
        assert!(pick.windows(2).all(|w| cid[w[0]] <= cid[w[1]]));
        // Inside the inner strata, the high-scoring odd rows beat the low-scoring even rows.
        let inner_picked: Vec<usize> = pick
            .iter()
            .copied()
            .filter(|&i| i != 0 && i != 11)
            .collect();
        assert!(inner_picked.iter().all(|&i| i % 2 == 1));
        assert_eq!(
            pick,
            select_anchors_stratified(&rev_rows, &cid, &score, &pq, &apex, 6),
            "selection must be independent of input row order"
        );

        // Regression for uneven inner_len / strata (inner=5, budget=4, strata=3).
        let small: Vec<usize> = (0..7).collect();
        let small_pick = select_anchors_stratified(&small, &cid, &score, &pq, &apex, 6);
        assert_eq!(small_pick.len(), 6);
        assert!(small_pick.contains(&0));
        assert!(small_pick.contains(&6));
        assert!(small_pick.windows(2).all(|w| cid[w[0]] <= cid[w[1]]));
    }

    #[test]
    fn write_search_anchors_capped_respects_min_seed_floor() {
        let d = tmp("capped_floor");
        let s = format!("{d}/scored.parquet");
        let total = MAX_REFIT_ANCHORS + 50;
        type ScoredRow<'a> = (u32, &'a str, i32, u32, &'a str, f64, f64, f64);
        let rows: Vec<ScoredRow<'_>> = (0..total)
            .map(|i| {
                (
                    i as u32,
                    "PEPTIDEK",
                    2,
                    i as u32,
                    "target",
                    (i % 100) as f64,
                    0.001,
                    i as f64 * 0.1,
                )
            })
            .collect();
        scored(&s, &rows);

        let out_cap = format!("{d}/anchors_cap.parquet");
        let (t_cap, before_cap) =
            write_search_anchors_capped(&s, 0.01, Some(MAX_REFIT_ANCHORS.max(500)), &out_cap)
                .unwrap();
        assert_eq!(t_cap.rows, MAX_REFIT_ANCHORS);
        assert_eq!(t_cap.base_peptides, MAX_REFIT_ANCHORS);
        assert_eq!(before_cap, total);

        let out_cap2 = format!("{d}/anchors_cap2.parquet");
        write_search_anchors_capped(&s, 0.01, Some(MAX_REFIT_ANCHORS.max(500)), &out_cap2).unwrap();
        assert_eq!(
            std::fs::read(&out_cap).unwrap(),
            std::fs::read(&out_cap2).unwrap()
        );

        let need = MAX_REFIT_ANCHORS + 20;
        let out_floor = format!("{d}/anchors_floor.parquet");
        let (t_floor, before_floor) =
            write_search_anchors_capped(&s, 0.01, Some(MAX_REFIT_ANCHORS.max(need)), &out_floor)
                .unwrap();
        assert_eq!(t_floor.rows, need);
        assert_eq!(t_floor.base_peptides, need);
        assert_eq!(before_floor, total);

        let out_all = format!("{d}/anchors_all.parquet");
        let t_all = write_search_anchors(&s, 0.01, &out_all).unwrap();
        assert_eq!(t_all.rows, total);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn write_search_anchors_streaming_multi_batch_matches_reference_byte_for_byte() {
        let d = tmp("stream_ref");
        let s_dict = format!("{d}/scored_dict.parquet");
        let s_plain = format!("{d}/scored_plain.parquet");
        let n = WRITE_TABLE_CHUNK_ROWS + 5_000;

        // Build rows across >1 WRITE_TABLE_CHUNK_ROWS boundary with duplicate cid ties across
        // the seam, decoys, above-q targets, NaN/Inf/null floats, and mixed charges.
        let mut cids = Vec::with_capacity(n);
        let mut pforms = Vec::with_capacity(n);
        let mut charges = Vec::with_capacity(n);
        let mut bases = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        let mut scores: Vec<Option<f64>> = Vec::with_capacity(n);
        let mut pqs: Vec<Option<f64>> = Vec::with_capacity(n);
        let mut apexes: Vec<Option<f64>> = Vec::with_capacity(n);

        for i in 0..n {
            // Force duplicate candidate_ids spanning chunk boundary WRITE_TABLE_CHUNK_ROWS.
            let cid = if i == WRITE_TABLE_CHUNK_ROWS + 17 {
                42
            } else if i == WRITE_TABLE_CHUNK_ROWS + 18 {
                43
            } else {
                i as u32
            };
            let label = if i % 7 == 0 { "decoy" } else { "target" };
            let (sc, pq, ax) = if cid == 42 && i == 42 {
                (Some(5.0), Some(0.005), Some(120.0))
            } else if cid == 42 {
                // Better row across chunk boundary (higher score, different peptidoform).
                (Some(9.5), Some(0.004), Some(121.0))
            } else if cid == 43 && i == 43 {
                (Some(7.0), Some(0.002), Some(200.0))
            } else if cid == 43 {
                // Equal score & q, earlier apex wins regardless of batch order.
                (Some(7.0), Some(0.002), Some(150.0))
            } else {
                match i % 19 {
                    0 => (None, Some(0.001), Some(10.0)),
                    1 => (Some(f64::NAN), Some(0.001), Some(10.0)),
                    2 => (Some(1.0), Some(f64::INFINITY), Some(10.0)),
                    3 => (Some(1.0), Some(0.05), Some(10.0)), // above q=0.01
                    4 => (Some(1.0), Some(0.001), None),
                    _ => (
                        Some(1.0 + (i % 97) as f64),
                        Some(0.0005 + (i % 10) as f64 * 0.001),
                        Some(50.0 + i as f64 * 0.01),
                    ),
                }
            };
            cids.push(cid);
            pforms.push(if cid == 42 && i != 42 {
                "WINNERK".to_string()
            } else {
                format!("PEPT{}K", i % 11)
            });
            charges.push(2 + (i % 3) as i32);
            bases.push(cid / 2);
            labels.push(label.to_string());
            scores.push(sc);
            pqs.push(pq);
            apexes.push(ax);
        }

        let write_scored_fixture = |path: &str, dict: bool| {
            let schema = Arc::new(Schema::new(vec![
                Field::new("candidate_id", DataType::UInt32, false),
                Field::new("peptidoform", DataType::Utf8, false),
                Field::new("charge", DataType::Int32, false),
                Field::new("base_peptide_id", DataType::UInt32, false),
                Field::new("label", DataType::Utf8, false),
                Field::new("score", DataType::Float64, true),
                Field::new("precursor_q", DataType::Float64, true),
                Field::new("apex_rt", DataType::Float64, true),
            ]));
            let props = parquet::file::properties::WriterProperties::builder()
                .set_dictionary_enabled(dict)
                .set_max_row_group_row_count(Some(30_000))
                .build();
            let file = std::fs::File::create(path).unwrap();
            let mut w =
                parquet::arrow::ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
            let mut lo = 0usize;
            while lo < n {
                let hi = (lo + 30_000).min(n);
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(UInt32Array::from(cids[lo..hi].to_vec())),
                        Arc::new(StringArray::from(pforms[lo..hi].to_vec())),
                        Arc::new(Int32Array::from(charges[lo..hi].to_vec())),
                        Arc::new(UInt32Array::from(bases[lo..hi].to_vec())),
                        Arc::new(StringArray::from(labels[lo..hi].to_vec())),
                        Arc::new(Float64Array::from(scores[lo..hi].to_vec())),
                        Arc::new(Float64Array::from(pqs[lo..hi].to_vec())),
                        Arc::new(Float64Array::from(apexes[lo..hi].to_vec())),
                    ],
                )
                .unwrap();
                w.write(&batch).unwrap();
                lo = hi;
            }
            w.close().unwrap();
        };
        write_scored_fixture(&s_dict, true);
        write_scored_fixture(&s_plain, false);

        // Reference implementation matching pre-streaming `Table::read_cols` behavior.
        let ref_write = |scored: &str, q: f64, max_anchors: Option<usize>, out: &str| {
            let t = Table::read_cols(
                scored,
                &[
                    "candidate_id",
                    "peptidoform",
                    "charge",
                    "base_peptide_id",
                    "label",
                    "score",
                    "precursor_q",
                    "apex_rt",
                ],
            )
            .unwrap();
            let cid = t.u32("candidate_id").unwrap();
            let is_target = t.str_eq("label", "target").unwrap();
            let score = t.f64("score").unwrap();
            let pq = t.f64("precursor_q").unwrap();
            let apex = t.f64("apex_rt").unwrap();
            let mut best: BTreeMap<u32, usize> = BTreeMap::new();
            for i in 0..t.nrows {
                if !is_target[i]
                    || !pq[i].is_finite()
                    || pq[i] > q
                    || !apex[i].is_finite()
                    || !score[i].is_finite()
                {
                    continue;
                }
                match best.get(&cid[i]) {
                    Some(&j) if !beats((score[i], pq[i], apex[i]), (score[j], pq[j], apex[j])) => {}
                    _ => {
                        best.insert(cid[i], i);
                    }
                }
            }
            let all_rows: Vec<usize> = best.values().copied().collect();
            let before = all_rows.len();
            let rows = match max_anchors {
                Some(cap) => select_anchors_stratified(&all_rows, &cid, &score, &pq, &apex, cap),
                None => all_rows,
            };
            let pf = t.str("peptidoform").unwrap();
            let ch = t.i32("charge").unwrap();
            let bs = t.u32("base_peptide_id").unwrap();
            let distinct = rows
                .iter()
                .map(|&i| bs[i])
                .collect::<std::collections::BTreeSet<u32>>()
                .len();
            mumdia_io::table::write_table(
                out,
                vec![
                    Col::U32(
                        "candidate_id".into(),
                        rows.iter().map(|&i| cid[i]).collect(),
                    ),
                    Col::Str(
                        "peptidoform".into(),
                        rows.iter().map(|&i| pf[i].clone()).collect(),
                    ),
                    Col::I32("charge".into(), rows.iter().map(|&i| ch[i]).collect()),
                    Col::U32(
                        "base_peptide_id".into(),
                        rows.iter().map(|&i| bs[i]).collect(),
                    ),
                    Col::Str("label".into(), vec!["target".to_string(); rows.len()]),
                    Col::F64("score".into(), rows.iter().map(|&i| score[i]).collect()),
                    Col::F64("spectrum_q".into(), rows.iter().map(|&i| pq[i]).collect()),
                    Col::F64(
                        "observed_rt".into(),
                        rows.iter().map(|&i| apex[i]).collect(),
                    ),
                ],
            )
            .unwrap();
            (
                AnchorTable {
                    rows: rows.len(),
                    base_peptides: distinct,
                },
                before,
            )
        };

        for (tag, cap) in [("uncapped", None), ("capped", Some(500))] {
            let ref_out = format!("{d}/ref_{tag}.parquet");
            let dict_out = format!("{d}/dict_{tag}.parquet");
            let plain_out = format!("{d}/plain_{tag}.parquet");
            let want = ref_write(&s_dict, 0.01, cap, &ref_out);
            let got_dict = write_search_anchors_capped(&s_dict, 0.01, cap, &dict_out).unwrap();
            let got_plain = write_search_anchors_capped(&s_plain, 0.01, cap, &plain_out).unwrap();
            assert_eq!(got_dict, want, "{tag} dict summary");
            assert_eq!(got_plain, want, "{tag} plain summary");
            let ref_bytes = std::fs::read(&ref_out).unwrap();
            assert_eq!(
                std::fs::read(&dict_out).unwrap(),
                ref_bytes,
                "{tag} dict bytes"
            );
            assert_eq!(
                std::fs::read(&plain_out).unwrap(),
                ref_bytes,
                "{tag} plain bytes"
            );
            let tf = TableFile::open(&dict_out).unwrap();
            assert!(tf.schema.fields().iter().all(|f| !f.is_nullable()));
            assert_eq!(tf.schema.fields().len(), 8);
        }
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn wide_tables_staged_cleanup_removes_tables_in_phase_order() {
        let d = tmp("staged_wide");
        let f = |n: &str| format!("{d}/{n}");
        let exists = |n: &str| std::path::Path::new(&f(n)).exists();

        for drop_rw in [false, true] {
            let phase1 = [
                "chromatograms.parquet",
                crate::stages::extract::Q1_TRACE_TABLE,
                crate::stages::retrace::CENTROID_NAME,
                "features.parquet",
                "run.pin",
                "psms_extracted.parquet.peaks.parquet",
                "run_windows.parquet",
            ];
            let keep_after_1 = [
                "psms_extracted.parquet",
                "psms_competed.parquet",
                "psms_scored.parquet",
                "cal.json",
                ANCHORS,
            ];
            for n in phase1.iter().chain(&keep_after_1) {
                std::fs::write(f(n), b"x").unwrap();
            }
            std::fs::create_dir_all(f("sidecar_work")).unwrap();
            std::fs::write(f("sidecar_work/features.npy"), b"x").unwrap();

            let wide = WideTables::new(&d, drop_rw);
            wide.drop_after_finish();
            for n in &phase1[..phase1.len() - 1] {
                assert!(
                    !exists(n),
                    "{n} should be gone after finish (drop_rw={drop_rw})"
                );
            }
            assert_eq!(exists("run_windows.parquet"), !drop_rw);
            for n in keep_after_1 {
                assert!(exists(n), "{n} should remain after finish");
            }
            assert!(exists("sidecar_work"));

            wide.drop_after_rescore();
            assert!(!exists("psms_competed.parquet"));
            assert_eq!(exists("sidecar_work"), rescore::keep_handoff());
            assert!(exists("psms_extracted.parquet"));
            assert!(exists("psms_scored.parquet"));
            assert!(exists("cal.json"));

            drop(wide);
            assert!(!exists("psms_extracted.parquet"));
            assert!(exists("psms_scored.parquet"));
            assert!(exists("cal.json"));
            assert!(exists(ANCHORS));
        }
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn chain_and_rescore_unhashed_bootstrap_matches_hashed_parquet_bytes() {
        use mumdia_core::config::{MatcherKind, Ms1Calibrate, RescorerKind, ZtSwitch};
        use mumdia_io::table::write_table;

        let d = tmp("unhashed_chain");
        let f = |n: &str| format!("{d}/{n}");
        let aa = b"ACDEFGHKMNPQRSTVWY";
        const N: usize = 40;
        const N_SCANS: usize = 48;
        let ms1 = f("ms1.parquet");
        let ms2 = f("ms2.parquet");
        let seed = f("seed.parquet");
        let prec = f("prec.parquet");
        let frags = f("frags.parquet");

        let prec_mz: Vec<f64> = (0..N).map(|i| 450.0 + i as f64 * 1.2).collect();
        let target_rt = |i: usize| 4.0 + i as f64;
        let frag_mz = |i: usize, j: usize| 200.0 + i as f64 * 3.1 + j as f64 * 0.7;

        let mut ms2_mzs = Vec::with_capacity(N_SCANS);
        let mut ms2_ints = Vec::with_capacity(N_SCANS);
        let mut ms1_mzs = Vec::with_capacity(N_SCANS);
        let mut ms1_ints = Vec::with_capacity(N_SCANS);
        for s in 0..N_SCANS {
            let rt = s as f64;
            let mut p2: Vec<(f32, f32)> = Vec::new();
            let mut p1: Vec<(f32, f32)> = Vec::new();
            for (i, &pm) in prec_mz.iter().enumerate() {
                let el = 1000.0 * (-((rt - target_rt(i)) / 1.5).powi(2)).exp();
                if el > 1.0 {
                    p1.push((pm as f32, el as f32));
                    p1.push(((510.0 + i as f64 * 1.2) as f32, (0.2 * el) as f32));
                    for j in 0..4 {
                        p2.push((frag_mz(i, j) as f32, (el * (1.0 - 0.1 * j as f64)) as f32));
                        p2.push((
                            (700.0 + i as f64 * 3.1 + j as f64 * 0.7) as f32,
                            (0.2 * el * (1.0 - 0.1 * j as f64)) as f32,
                        ));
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
                Col::U32("scan_index".into(), (0..N_SCANS as u32).collect()),
                Col::F64(
                    "rt_seconds".into(),
                    (0..N_SCANS).map(|s| s as f64).collect(),
                ),
                Col::LargeListF32("mz".into(), ms1_mzs),
                Col::LargeListF32("intensity".into(), ms1_ints),
            ],
        )
        .unwrap();
        write_table(
            &ms2,
            vec![
                Col::U32("scan_index".into(), (0..N_SCANS as u32).collect()),
                Col::F64(
                    "rt_seconds".into(),
                    (0..N_SCANS).map(|s| s as f64).collect(),
                ),
                Col::F64("window_target".into(), vec![500.0; N_SCANS]),
                Col::F64("window_lower".into(), vec![400.0; N_SCANS]),
                Col::F64("window_upper".into(), vec![600.0; N_SCANS]),
                Col::LargeListF32("mz".into(), ms2_mzs),
                Col::LargeListF32("intensity".into(), ms2_ints),
            ],
        )
        .unwrap();
        write_table(
            &seed,
            vec![
                Col::U32("candidate_id".into(), (0..N as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..N as u32).collect()),
                Col::Str("label".into(), vec!["target".to_string(); N]),
                Col::F64("spectrum_q".into(), vec![0.001; N]),
                Col::F64("precursor_mz".into(), prec_mz.clone()),
                Col::I32("charge".into(), vec![2; N]),
                Col::F64("observed_rt".into(), (0..N).map(target_rt).collect()),
                Col::U32(
                    "scan_index".into(),
                    (0..N).map(|i| target_rt(i) as u32).collect(),
                ),
                Col::F64("score".into(), vec![1.0; N]),
            ],
        )
        .unwrap();
        let nt = 2 * N;
        let ids: Vec<u32> = (0..nt as u32).collect();
        let pep: Vec<String> = (0..nt)
            .map(|k| {
                let i = k % N;
                let (a, b) = (
                    aa[i / aa.len() % aa.len()] as char,
                    aa[i % aa.len()] as char,
                );
                if k < N {
                    format!("PEPT{a}{b}K")
                } else {
                    format!("{b}{a}PEPTK")
                }
            })
            .collect();
        let mut all_mz = prec_mz;
        all_mz.extend((0..N).map(|i| 510.0 + i as f64 * 1.2));
        let all_irt: Vec<f32> = (0..nt).map(|k| target_rt(k % N) as f32).collect();
        write_table(
            &prec,
            vec![
                Col::U32("candidate_id".into(), ids.clone()),
                Col::U32("peptidoform_id".into(), ids.clone()),
                Col::U32(
                    "base_peptide_id".into(),
                    ids.iter().map(|&k| k % N as u32).collect(),
                ),
                Col::Str("peptidoform".into(), pep),
                Col::I32("charge".into(), vec![2; nt]),
                Col::F64("precursor_mz".into(), all_mz),
                Col::F32("predicted_irt".into(), all_irt),
                Col::Str(
                    "label".into(),
                    (0..nt)
                        .map(|k| if k < N { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
                Col::Str(
                    "protein".into(),
                    (0..nt)
                        .map(|k| if k < N { "P1" } else { "DECOY_P1" }.to_string())
                        .collect(),
                ),
                Col::I32("n_fragments".into(), vec![4; nt]),
            ],
        )
        .unwrap();
        let (mut fc, mut fm, mut fi, mut fnm, mut fion, mut ford) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for k in 0..nt {
            let i = k % N;
            for j in 0..4 {
                fc.push(k as u32);
                fm.push(if k < N {
                    frag_mz(i, j)
                } else {
                    700.0 + i as f64 * 3.1 + j as f64 * 0.7
                });
                fi.push(1.0 - 0.1 * j as f32);
                fnm.push(format!("y{}", 3 + j));
                fion.push("y".to_string());
                ford.push(3 + j as i32);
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

        let co = convert::ConvertOutputs {
            ms1,
            ms2,
            isolation_windows: f("isolation_windows.parquet"),
            ms2_to_ms1: f("ms2_to_ms1.parquet"),
            hashes: convert::ConvertHashes {
                ms1: String::new(),
                ms2: String::new(),
                isolation_windows: String::new(),
                ms2_to_ms1: String::new(),
            },
            schemas: convert::ConvertSchemas::for_source(false),
        };
        let mut cfg = Config::default();
        cfg.extract.matcher = MatcherKind::Fragindex;
        cfg.extract.ms1_calibrate = Ms1Calibrate::Off;
        cfg.extract.q1_fragments = ZtSwitch::Off;
        cfg.extract.q1_traces = ZtSwitch::Off;
        cfg.rt_im_train.q1_calibrate = ZtSwitch::Off;
        cfg.features.q1_deconvolved = ZtSwitch::Off;
        cfg.retrace.enabled = false;
        cfg.rt_im_train.min_seed_for_calibration = 30;
        cfg.rt_im_train.rt_window_min_s = 6.0;
        cfg.rescore.classifier = RescorerKind::NativeTda;
        cfg.rescore.strict = false;
        cfg.rescore.python = None;

        let run_one = |tag: &str, hash_outputs: bool, elide_rw: bool| {
            let out_dir = f(tag);
            std::fs::create_dir_all(&out_dir).unwrap();
            let co_out =
                crate::stages::chain::extract_to_compete(crate::stages::chain::ChainParams {
                    cfg: &cfg,
                    config_hash: "test",
                    lib_p: &prec,
                    lib_f: &frags,
                    converted: &co,
                    seed: &seed,
                    out_dir: &out_dir,
                    lent_ms2: None,
                    library: None,
                    manifest: None,
                    retrace: false,
                    extras: crate::stages::chain::PassExtras {
                        skip_output_hash: !hash_outputs,
                        elide_run_windows: elide_rw,
                        ..Default::default()
                    },
                })
                .unwrap();
            let scored = format!("{out_dir}/psms_scored.parquet");
            rescore::run_with_hash(
                rescore::RescoreParams {
                    competed: std::slice::from_ref(&co_out.competed),
                    sources: None,
                    out: &scored,
                    work_dir: &format!("{out_dir}/sidecar_work"),
                    script_dir: &cfg.predict_frag.sidecar_script_dir,
                    cfg: &cfg.rescore,
                    config_hash: "test",
                    shadow: None,
                },
                hash_outputs,
            )
            .unwrap();
            out_dir
        };

        let h_dir = run_one("hashed", true, false);
        let u_dir = run_one("unhashed", false, true);

        assert!(std::path::Path::new(&format!("{h_dir}/run_windows.parquet")).exists());
        assert!(!std::path::Path::new(&format!("{u_dir}/run_windows.parquet")).exists());
        assert!(
            !std::path::Path::new(&format!("{u_dir}/run_windows.parquet.report.json")).exists()
        );
        let rw_rep: serde_json::Value =
            mumdia_io::json::read_json(&format!("{h_dir}/run_windows.parquet.report.json"))
                .unwrap();
        assert_eq!(
            rw_rep["content_hash"].as_str().unwrap(),
            mumdia_io::hash::blake3_file(&format!("{h_dir}/run_windows.parquet")).unwrap()
        );

        for name in [
            "psms_extracted.parquet",
            "chromatograms.parquet",
            "features.parquet",
            "psms_competed.parquet",
            "psms_scored.parquet",
        ] {
            let hp = format!("{h_dir}/{name}");
            let up = format!("{u_dir}/{name}");
            assert_eq!(
                std::fs::read(&up).unwrap(),
                std::fs::read(&hp).unwrap(),
                "{name} parquet bytes differ"
            );
            let h_rep: serde_json::Value =
                mumdia_io::json::read_json(&format!("{hp}.report.json")).unwrap();
            let u_rep: serde_json::Value =
                mumdia_io::json::read_json(&format!("{up}.report.json")).unwrap();
            assert_eq!(
                h_rep["content_hash"].as_str().unwrap(),
                mumdia_io::hash::blake3_file(&hp).unwrap(),
                "{name} hashed report digest"
            );
            assert_eq!(
                u_rep["content_hash"].as_str().unwrap(),
                "",
                "{name} unhashed report digest must be empty"
            );
        }
        std::fs::remove_dir_all(&d).ok();
    }
}
