//! Phase 5 contextual rescoring features computed on the FULL UNFILTERED competed pool
//! before the linear prefilter runs.
//!
//! Four individually toggleable feature families on `RescoreConfig`:
//! - **F1 (`context_cross_charge`):** Symmetric cross-charge RT co-elution (and sibling IM error
//!   when `im_error_abs` is present) grouped by `(source, is_decoy, peptidoform)`.
//! - **F2 (`context_cross_mod`):** Symmetric same-base-peptide sibling context grouped by
//!   `(source, is_decoy, base_peptide_id)` excluding identical `(peptidoform, charge)`.
//! - **F3 (`context_local_crowding`):** Label-blind local MS2 scan crowding (peak count, TIC,
//!   median/p90 noise floor, candidate-vs-scan SNR) from `spectra_ms2.parquet` + local ±5 s
//!   candidate density and 30 s window-RT-bin z-scores & rank.
//! - **F4 (`context_cross_run`):** Multi-run (`n_runs >= 2`) leave-one-run-out symmetric
//!   calibrated RT, intensity, and spectral consistency grouped by `(peptidoform, charge, is_decoy)`.
//!   *Follow-up note:* `xr_n_other_runs` / `xr_frac_runs` can penalise genuine single-sample
//!   precursors on heterogeneous clinical cohorts (e.g. patient plasma) at the experiment level
//!   while improving per-run completeness; F4 can and should be refined later (e.g. dropping
//!   presence-count features or restricting F4 to Pass 2).
//!
//! Every emitted value is strictly finite (`f32::is_finite()`).

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result};
use arrow::array::{Array, Float32Array, Float64Array, LargeListArray, ListArray, UInt32Array};
use mumdia_io::table::TableFile;
use rayon::prelude::*;
use tracing::{info, warn};

use super::{
    compact_in_place, load_context_meta_open, load_feature_matrix_with_open_extra,
    refuse_row_disagreement, FlatStr, KeepMask, LoadNonFinite, MaskRef, RescoreParams,
};

/// Bounded contextual columns also offered to the linear prefilter when their family is active.
const PREFILTER_CONTEXT_NAMES: &[&str] = &[
    "xc_rt_gauss",
    "local_prelim_z_in_win_rt",
    "local_cos_z_in_win_rt",
    "xr_rt_err_dev_gauss",
    "xr_prelim_at_rt_agree",
    "xr_cos_at_rt_agree",
];

/// Feature names and their columns.
type NamedCols = (Vec<String>, Vec<Vec<f32>>);

/// Column-major finite `f32` contextual features computed over the rescore pool.
pub(super) struct ContextFeatures {
    pub names: Vec<String>,
    pub cols: Vec<Vec<f32>>,
}

impl ContextFeatures {
    /// Subset every column to the rows kept by the linear prefilter.
    pub(super) fn compact(&mut self, keep: &KeepMask) {
        self.cols
            .par_iter_mut()
            .for_each(|col| compact_in_place(col, keep));
    }

    /// Column slices selected for the linear prefilter (only those already present).
    pub(super) fn prefilter_slices(&self) -> Vec<&[f32]> {
        self.names
            .iter()
            .enumerate()
            .filter(|(_, n)| PREFILTER_CONTEXT_NAMES.contains(&n.as_str()))
            .map(|(j, _)| self.cols[j].as_slice())
            .collect()
    }

    /// Allocated bytes, for `memlog`.
    pub(super) fn bytes(&self) -> usize {
        crate::memlog::bytes_of_nested_cap(&self.cols)
    }

    /// Borrow all columns as slices for `for_each_feature_batch` / `load_feature_matrix`.
    pub(super) fn all_slices(&self) -> Vec<&[f32]> {
        self.cols.iter().map(Vec::as_slice).collect()
    }
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Helper scalar columns of the competed tables, over the rows `mask` keeps.
struct HelperCols {
    frag_cosine: Vec<f32>,
    frag_corr: Vec<f32>,
    log_apex_intensity: Vec<f32>,
    rt_error_signed: Vec<f32>,
    rt_error_abs: Vec<f32>,
    im_error_abs: Option<Vec<f32>>,
}

fn load_helper_cols(
    tables: &[TableFile],
    available: &[String],
    total_rows: usize,
    mask: Option<&KeepMask>,
) -> Result<HelperCols> {
    let want_names = [
        "frag_cosine",
        "frag_corr",
        "log_apex_intensity",
        "rt_error_signed",
        "rt_error_abs",
        "im_error_abs",
    ];
    let present: Vec<String> = want_names
        .iter()
        .filter(|&&n| available.iter().any(|a| a == n))
        .map(|s| (*s).to_string())
        .collect();
    let mut map: HashMap<String, Vec<f32>> = HashMap::new();
    if !present.is_empty() && total_rows > 0 {
        let (m, _) = load_feature_matrix_with_open_extra(
            tables,
            &present,
            total_rows,
            mask.map(MaskRef::Bits),
            None,
            LoadNonFinite::Record,
        )?;
        let nrows = m.rows();
        refuse_row_disagreement("the contextual helper columns", nrows, total_rows)?;
        for (j, name) in present.iter().enumerate() {
            let mut v = Vec::with_capacity(nrows);
            for r in 0..nrows {
                v.push(finite_or(m.row(r)[j], 0.0));
            }
            map.insert(name.clone(), v);
        }
    }
    let get_or_zero = |map: &mut HashMap<String, Vec<f32>>, name: &str| {
        map.remove(name).unwrap_or_else(|| vec![0.0; total_rows])
    };
    let frag_cosine = get_or_zero(&mut map, "frag_cosine");
    let frag_corr = get_or_zero(&mut map, "frag_corr");
    let log_apex_intensity = get_or_zero(&mut map, "log_apex_intensity");
    let rt_error_signed = get_or_zero(&mut map, "rt_error_signed");
    let rt_error_abs = get_or_zero(&mut map, "rt_error_abs");
    let im_error_abs = map.remove("im_error_abs");
    Ok(HelperCols {
        frag_cosine,
        frag_corr,
        log_apex_intensity,
        rt_error_signed,
        rt_error_abs,
        im_error_abs,
    })
}

/// Runs whose features are computed at the same time, and the rows they may hold together. A run
/// in flight holds its metadata, helper columns, groups and spectra summary.
const RUNS_IN_FLIGHT: usize = 8;
const ROWS_IN_FLIGHT: usize = 16_000_000;

/// The competed tables of one source, which are adjacent because sources never decrease.
struct RunTables {
    source: u32,
    files: Range<usize>,
    /// Rows of the tables as read, and the rows of the pool that are left of them.
    uncut: Range<usize>,
    kept: Range<usize>,
}

/// How many of the next runs to compute together: at least one.
fn runs_in_flight(rest: &[RunTables]) -> usize {
    let mut rows = 0usize;
    rest.iter()
        .take(RUNS_IN_FLIGHT)
        .take_while(|r| {
            rows += r.kept.len();
            rows <= ROWS_IN_FLIGHT
        })
        .count()
        .max(1)
}

/// The families that never look across runs (F1, F2, F3), for the rows of one run.
#[allow(clippy::too_many_arguments)]
fn compute_run(
    p: &RescoreParams<'_>,
    tables: &[TableFile],
    run: &RunTables,
    mask: Option<&KeepMask>,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
) -> Result<NamedCols> {
    let tables = &tables[run.files.clone()];
    let rows = run.kept.len();
    let is_decoy = &is_decoy[run.kept.clone()];
    let base = &base[run.kept.clone()];
    let prelim = &prelim[run.kept.clone()];
    let mask =
        mask.map(|m| KeepMask::from_predicate_par(run.uncut.len(), |i| m.get(run.uncut.start + i)));
    let mask = mask.as_ref();
    let (pform, charge, mz, apex_rt, source) =
        load_context_meta_open(tables, |_| run.source, run.uncut.len(), rows, mask)?;
    let helpers = load_helper_cols(tables, available, rows, mask)?;
    let mut names: Vec<String> = Vec::new();
    let mut cols: Vec<Vec<f32>> = Vec::new();

    if p.cfg.context_cross_charge {
        let (n1, c1) = compute_f1_cross_charge(
            &source,
            is_decoy,
            &pform,
            &charge,
            &apex_rt,
            prelim,
            &helpers.frag_cosine,
            &helpers.log_apex_intensity,
            helpers.im_error_abs.as_deref(),
        );
        names.extend(n1);
        cols.extend(c1);
    }

    if p.cfg.context_cross_mod {
        let (n2, c2) = compute_f2_cross_mod(
            &source,
            is_decoy,
            base,
            &pform,
            &charge,
            prelim,
            &helpers.frag_cosine,
            &helpers.frag_corr,
            &helpers.log_apex_intensity,
        );
        names.extend(n2);
        cols.extend(c2);
    }

    if p.cfg.context_local_crowding {
        let (n3, c3) = compute_f3_local_crowding(
            &source,
            &mz,
            &apex_rt,
            prelim,
            &helpers.frag_cosine,
            &helpers.log_apex_intensity,
            p.shadow.as_ref().map_or(&[], |s| s.isolation_windows),
        )?;
        names.extend(n3);
        cols.extend(c3);
    }
    Ok((names, cols))
}

/// Compute all enabled Phase 5 contextual feature families on the FULL UNFILTERED pool.
/// F1, F2 and F3 are computed run by run; only F4 needs the metadata of every run at once.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute(
    p: &RescoreParams<'_>,
    tables: &[TableFile],
    source_of: impl Fn(usize) -> u32,
    mask: Option<&KeepMask>,
    available: &[String],
    is_decoy: &[bool],
    base: &[u32],
    prelim: &[f64],
    total_rows: usize,
) -> Result<Option<ContextFeatures>> {
    if !p.cfg.any_context_features() || total_rows == 0 {
        return Ok(None);
    }
    let t0 = Instant::now();
    let mut runs: Vec<RunTables> = Vec::new();
    let mut uncut_rows = 0usize;
    for (k, t) in tables.iter().enumerate() {
        let source = source_of(k);
        if runs.last().is_none_or(|r| r.source != source) {
            runs.push(RunTables {
                source,
                files: k..k,
                uncut: uncut_rows..uncut_rows,
                kept: 0..0,
            });
        }
        uncut_rows += t.nrows;
        let run = runs.last_mut().expect("pushed above");
        run.files.end = k + 1;
        run.uncut.end = uncut_rows;
    }
    let mut kept_rows = 0usize;
    for r in &mut runs {
        let kept = mask.map_or(r.uncut.len(), |m| m.count_range(r.uncut.start, r.uncut.end));
        r.kept = kept_rows..kept_rows + kept;
        kept_rows += kept;
    }
    refuse_row_disagreement("the contextual pool", kept_rows, total_rows)?;
    runs.retain(|r| !r.kept.is_empty());
    let n_runs = runs.len();

    let mut names: Vec<String> = Vec::new();
    let mut cols: Vec<Vec<f32>> = Vec::new();
    if p.cfg.context_cross_charge || p.cfg.context_cross_mod || p.cfg.context_local_crowding {
        let of_run =
            |r: &RunTables| compute_run(p, tables, r, mask, available, is_decoy, base, prelim);
        if let [only] = runs.as_slice() {
            (names, cols) = of_run(only)?;
        } else {
            let mut rest = runs.as_slice();
            while !rest.is_empty() {
                let (batch, next) = rest.split_at(runs_in_flight(rest));
                rest = next;
                let done: Vec<NamedCols> = batch.par_iter().map(&of_run).collect::<Result<_>>()?;
                for (run_names, run_cols) in done {
                    if names.is_empty() {
                        cols = run_names
                            .iter()
                            .map(|_| Vec::with_capacity(total_rows))
                            .collect();
                        names = run_names;
                    }
                    cols.par_iter_mut()
                        .zip(run_cols)
                        .for_each(|(col, run_col)| col.extend_from_slice(&run_col));
                }
            }
        }
    }

    if p.cfg.context_cross_run && n_runs >= 2 {
        let (pform, charge, _, apex_rt, source) =
            load_context_meta_open(tables, source_of, uncut_rows, total_rows, mask)?;
        let helpers = load_helper_cols(tables, available, total_rows, mask)?;
        let (n4, c4) = compute_f4_cross_run(
            &source,
            is_decoy,
            &pform,
            &charge,
            &apex_rt,
            prelim,
            &helpers.rt_error_signed,
            &helpers.rt_error_abs,
            &helpers.frag_cosine,
            &helpers.frag_corr,
            &helpers.log_apex_intensity,
            n_runs,
        );
        names.extend(n4);
        cols.extend(c4);
    }

    if names.is_empty() {
        return Ok(None);
    }

    info!(
        rows = total_rows,
        added_features = names.len(),
        cross_charge = p.cfg.context_cross_charge,
        cross_mod = p.cfg.context_cross_mod,
        local_crowding = p.cfg.context_local_crowding,
        cross_run = p.cfg.context_cross_run && n_runs >= 2,
        n_runs,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "rescore: computed Phase 5 contextual features"
    );

    let features = ContextFeatures { names, cols };
    crate::memlog::report(
        "rescore contextual features",
        &[("columns", features.bytes())],
    );
    Ok(Some(features))
}

/// F1: Cross-charge RT co-elution (+ sibling IM error when present).
/// Grouped strictly by `(source, is_decoy, peptidoform)`.
#[allow(clippy::too_many_arguments)]
fn compute_f1_cross_charge(
    source: &[u32],
    is_decoy: &[bool],
    pform: &FlatStr,
    charge: &[i32],
    apex_rt: &[f64],
    prelim: &[f64],
    frag_cosine: &[f32],
    log_apex_intensity: &[f32],
    im_error_abs: Option<&[f32]>,
) -> (Vec<String>, Vec<Vec<f32>>) {
    let n = source.len();
    let mut groups: HashMap<(u32, bool, &str), Vec<usize>> = HashMap::new();
    for i in 0..n {
        groups
            .entry((source[i], is_decoy[i], pform.get(i)))
            .or_default()
            .push(i);
    }

    let mut has_sib = vec![0.0f32; n];
    let mut min_rt_delta = vec![120.0f32; n];
    let mut coel_2s = vec![0.0f32; n];
    let mut coel_5s = vec![0.0f32; n];
    let mut rt_gauss = vec![0.0f32; n];
    let mut best_sib_cos = vec![0.0f32; n];
    let mut best_sib_prelim = vec![0.0f32; n];
    let mut closest_sib_lint = vec![0.0f32; n];
    let mut best_sib_im = im_error_abs.map(|_| vec![0.2f32; n]);

    for idxs in groups.values() {
        if idxs.len() < 2 {
            continue;
        }
        for &i in idxs {
            let ci = charge[i];
            let rti = apex_rt[i];
            let mut best_dt = 120.0f64;
            let mut best_cos = 0.0f32;
            let mut best_pre = 0.0f32;
            let mut closest_lint = 0.0f32;
            let mut best_im = 0.2f32;
            let mut found = false;

            for &j in idxs {
                if charge[j] == ci {
                    continue;
                }
                found = true;
                let dt = (rti - apex_rt[j]).abs();
                if dt.is_finite() && dt < best_dt {
                    best_dt = dt;
                    closest_lint = finite_or(log_apex_intensity[j], 0.0);
                }
                if dt.is_finite() && dt <= 5.0 {
                    let cj = finite_or(frag_cosine[j], 0.0);
                    if cj > best_cos {
                        best_cos = cj;
                    }
                    let pj = finite_or(prelim[j] as f32, 0.0);
                    if pj > best_pre {
                        best_pre = pj;
                    }
                    if let Some(im) = im_error_abs {
                        let imj = finite_or(im[j], 0.2);
                        if imj < best_im {
                            best_im = imj;
                        }
                    }
                }
            }

            if found {
                let dt_c = best_dt.min(120.0);
                has_sib[i] = 1.0;
                min_rt_delta[i] = dt_c as f32;
                coel_2s[i] = if best_dt <= 2.0 { 1.0 } else { 0.0 };
                coel_5s[i] = if best_dt <= 5.0 { 1.0 } else { 0.0 };
                rt_gauss[i] = (-0.5 * (dt_c / 2.5).powi(2)).exp() as f32;
                best_sib_cos[i] = best_cos;
                best_sib_prelim[i] = best_pre;
                closest_sib_lint[i] = if best_dt <= 5.0 { closest_lint } else { 0.0 };
                if let Some(ref mut v) = best_sib_im {
                    v[i] = best_im;
                }
            }
        }
    }

    let mut names = vec![
        "xc_has_sibling".to_string(),
        "xc_min_rt_delta".to_string(),
        "xc_coelute_2s".to_string(),
        "xc_coelute_5s".to_string(),
        "xc_rt_gauss".to_string(),
        "xc_best_sibling_cos".to_string(),
        "xc_best_sibling_prelim".to_string(),
        "xc_closest_sibling_log_int".to_string(),
    ];
    let mut cols = vec![
        has_sib,
        min_rt_delta,
        coel_2s,
        coel_5s,
        rt_gauss,
        best_sib_cos,
        best_sib_prelim,
        closest_sib_lint,
    ];
    if let Some(v) = best_sib_im {
        names.push("xc_best_sibling_im_err".to_string());
        cols.push(v);
    }
    (names, cols)
}

/// F2: Same base-peptide cross-mod / sibling context.
/// Grouped strictly by `(source, is_decoy, base_peptide_id)` excluding identical `(peptidoform, charge)`.
#[allow(clippy::too_many_arguments)]
fn compute_f2_cross_mod(
    source: &[u32],
    is_decoy: &[bool],
    base: &[u32],
    pform: &FlatStr,
    charge: &[i32],
    prelim: &[f64],
    frag_cosine: &[f32],
    frag_corr: &[f32],
    log_apex_intensity: &[f32],
) -> (Vec<String>, Vec<Vec<f32>>) {
    let n = source.len();
    let mut groups: HashMap<(u32, bool, u32), Vec<usize>> = HashMap::new();
    for i in 0..n {
        groups
            .entry((source[i], is_decoy[i], base[i]))
            .or_default()
            .push(i);
    }

    let mut log_n_sib = vec![0.0f32; n];
    let mut best_pre = vec![0.0f32; n];
    let mut best_cos = vec![0.0f32; n];
    let mut best_int = vec![0.0f32; n];
    let mut has_strong = vec![0.0f32; n];

    for idxs in groups.values() {
        if idxs.len() < 2 {
            continue;
        }
        for &i in idxs {
            let pfi = pform.get(i);
            let ci = charge[i];
            let mut n_sib = 0usize;
            let mut bp = 0.0f32;
            let mut bc = 0.0f32;
            let mut bi = 0.0f32;
            let mut hs = 0.0f32;
            for &j in idxs {
                if charge[j] == ci && pform.get(j) == pfi {
                    continue;
                }
                n_sib += 1;
                let pj = finite_or(prelim[j] as f32, 0.0);
                if pj > bp {
                    bp = pj;
                }
                let cj = finite_or(frag_cosine[j], 0.0);
                if cj > bc {
                    bc = cj;
                }
                let ij = finite_or(log_apex_intensity[j], 0.0);
                if ij > bi {
                    bi = ij;
                }
                if cj > 0.85 && finite_or(frag_corr[j], 0.0) > 0.75 {
                    hs = 1.0;
                }
            }
            if n_sib > 0 {
                log_n_sib[i] = (n_sib as f32).ln_1p();
                best_pre[i] = bp;
                best_cos[i] = bc;
                best_int[i] = bi;
                has_strong[i] = hs;
            }
        }
    }

    (
        vec![
            "xmod_log_n_siblings".to_string(),
            "xmod_best_sibling_prelim".to_string(),
            "xmod_best_sibling_cos".to_string(),
            "xmod_best_sibling_log_int".to_string(),
            "xmod_has_strong_sibling".to_string(),
        ],
        vec![log_n_sib, best_pre, best_cos, best_int, has_strong],
    )
}

/// Per-window sorted MS2 scan summaries for one run.
struct WindowScanSummary {
    rt: Vec<f64>,
    log_npeaks: Vec<f32>,
    log_tic: Vec<f32>,
    log_med: Vec<f32>,
    log_p90: Vec<f32>,
}

struct RunSpectraSummary {
    /// Isolation windows `(window_id, lower_mz, upper_mz)`.
    windows: Vec<(u32, f64, f64)>,
    scans_by_window: HashMap<u32, WindowScanSummary>,
}

fn summarize_intensity_slice(vals: &[f32], scratch: &mut Vec<f32>) -> (f32, f32, f32, f32) {
    let k = vals.len();
    if k == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sum = 0.0f64;
    scratch.clear();
    scratch.reserve(k);
    for &v in vals {
        if v.is_finite() && v >= 0.0 {
            sum += v as f64;
            scratch.push(v);
        }
    }
    let m = scratch.len();
    if m == 0 {
        return ((k as f32).ln_1p(), 0.0, 0.0, 0.0);
    }
    let med_idx = m / 2;
    let (_, med_ref, _) = scratch.select_nth_unstable_by(med_idx, |a, b| a.total_cmp(b));
    let med = *med_ref;
    let p90_idx = ((m - 1) * 9) / 10;
    let (_, p90_ref, _) = scratch.select_nth_unstable_by(p90_idx, |a, b| a.total_cmp(b));
    let p90 = *p90_ref;
    (
        (k as f32).ln_1p(),
        (sum.max(0.0).ln_1p()) as f32,
        med.max(0.0).ln_1p(),
        p90.max(0.0).ln_1p(),
    )
}

/// Scans decoded at once: the row group `convert` writes, so a batch never gathers the peak
/// lists of several.
const SPECTRA_BATCH_ROWS: usize = 2_048;

fn load_run_spectra_summary(iso_path: &str) -> Result<Option<RunSpectraSummary>> {
    if !Path::new(iso_path).exists() {
        return Ok(None);
    }
    let iso_t = TableFile::open(iso_path)
        .with_context(|| format!("F3 local_crowding: failed to open {iso_path}"))?;
    let wids = iso_t.u32("window_id")?;
    let lowers = iso_t.f64("lower")?;
    let uppers = iso_t.f64("upper")?;
    let windows: Vec<(u32, f64, f64)> = (0..wids.len())
        .map(|i| (wids[i], lowers[i], uppers[i]))
        .collect();

    let ms2_path = Path::new(iso_path).with_file_name("spectra_ms2.parquet");
    let mut scans_by_window: HashMap<u32, WindowScanSummary> = HashMap::new();
    if !ms2_path.exists() {
        warn!(
            path = %ms2_path.display(),
            "rescore: spectra_ms2.parquet not found next to isolation_windows; scan-level crowding features will be zero"
        );
        return Ok(Some(RunSpectraSummary {
            windows,
            scans_by_window,
        }));
    }

    let ms2_str = ms2_path.to_string_lossy().to_string();
    let ms2_t = TableFile::open(&ms2_str)
        .with_context(|| format!("F3 local_crowding: failed to open {ms2_str}"))?;
    let reader = ms2_t.scan(
        Some(&["window_id", "rt_seconds", "intensity"]),
        SPECTRA_BATCH_ROWS,
        &mumdia_io::table::ScanOptions::default(),
    )?;

    type ScanTuple = (f64, f32, f32, f32, f32);
    let mut raw: HashMap<u32, Vec<ScanTuple>> = HashMap::new();
    let mut scratch: Vec<f32> = Vec::with_capacity(4096);

    for batch in reader {
        let b = batch?;
        let sch = b.schema();
        let wi_idx = sch.index_of("window_id")?;
        let rt_idx = sch.index_of("rt_seconds")?;
        let in_idx = sch.index_of("intensity")?;

        let wid_arr = b
            .column(wi_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("spectra_ms2.window_id is not UInt32"))?;
        let rt_arr = b
            .column(rt_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow::anyhow!("spectra_ms2.rt_seconds is not Float64"))?;
        let inten_col = b.column(in_idx).as_any();

        if let Some(ll) = inten_col.downcast_ref::<LargeListArray>() {
            let vals = ll
                .values()
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow::anyhow!("spectra_ms2.intensity values are not Float32"))?;
            let val_slice = vals.values();
            let offsets = ll.value_offsets();
            for row in 0..b.num_rows() {
                if ll.is_null(row) || rt_arr.is_null(row) || wid_arr.is_null(row) {
                    continue;
                }
                let s0 = offsets[row] as usize;
                let s1 = offsets[row + 1] as usize;
                let (lnp, ltic, lmed, lp90) =
                    summarize_intensity_slice(&val_slice[s0..s1], &mut scratch);
                raw.entry(wid_arr.value(row)).or_default().push((
                    rt_arr.value(row),
                    lnp,
                    ltic,
                    lmed,
                    lp90,
                ));
            }
        } else if let Some(l) = inten_col.downcast_ref::<ListArray>() {
            let vals = l
                .values()
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow::anyhow!("spectra_ms2.intensity values are not Float32"))?;
            let val_slice = vals.values();
            let offsets = l.value_offsets();
            for row in 0..b.num_rows() {
                if l.is_null(row) || rt_arr.is_null(row) || wid_arr.is_null(row) {
                    continue;
                }
                let s0 = offsets[row] as usize;
                let s1 = offsets[row + 1] as usize;
                let (lnp, ltic, lmed, lp90) =
                    summarize_intensity_slice(&val_slice[s0..s1], &mut scratch);
                raw.entry(wid_arr.value(row)).or_default().push((
                    rt_arr.value(row),
                    lnp,
                    ltic,
                    lmed,
                    lp90,
                ));
            }
        } else {
            anyhow::bail!("spectra_ms2.intensity is neither LargeList<Float32> nor List<Float32>");
        }
    }

    for (wid, mut rows) in raw {
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k = rows.len();
        let mut rt = Vec::with_capacity(k);
        let mut log_npeaks = Vec::with_capacity(k);
        let mut log_tic = Vec::with_capacity(k);
        let mut log_med = Vec::with_capacity(k);
        let mut log_p90 = Vec::with_capacity(k);
        for (r, np, tic, med, p90) in rows {
            rt.push(r);
            log_npeaks.push(np);
            log_tic.push(tic);
            log_med.push(med);
            log_p90.push(p90);
        }
        scans_by_window.insert(
            wid,
            WindowScanSummary {
                rt,
                log_npeaks,
                log_tic,
                log_med,
                log_p90,
            },
        );
    }

    Ok(Some(RunSpectraSummary {
        windows,
        scans_by_window,
    }))
}

/// F3: Label-blind local MS2 spectrum crowding + candidate density + window/RT-bin z-scores & rank.
#[allow(clippy::too_many_arguments)]
fn compute_f3_local_crowding(
    source: &[u32],
    mz: &[f64],
    apex_rt: &[f64],
    prelim: &[f64],
    frag_cosine: &[f32],
    log_apex_intensity: &[f32],
    iso_paths: &[String],
) -> Result<(Vec<String>, Vec<Vec<f32>>)> {
    let n = source.len();
    let mut by_source: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &s) in source.iter().enumerate() {
        by_source.entry(s).or_default().push(i);
    }
    let mut uniq_sources: Vec<u32> = by_source.keys().copied().collect();
    uniq_sources.sort_unstable();

    // Load per-run MS2 summaries in parallel across runs
    let summaries_res: Result<Vec<(u32, Option<RunSpectraSummary>)>> = uniq_sources
        .par_iter()
        .map(|&s| {
            let sum = match iso_paths.get(s as usize) {
                Some(path) => load_run_spectra_summary(path)?,
                None => None,
            };
            Ok((s, sum))
        })
        .collect();
    let summaries: HashMap<u32, Option<RunSpectraSummary>> = summaries_res?.into_iter().collect();

    let mut cols: Vec<Vec<f32>> = (0..12).map(|_| vec![0.0f32; n]).collect();

    for &s in &uniq_sources {
        let s_idx = &by_source[&s];
        let summary = summaries.get(&s).and_then(|o| o.as_ref());

        // Group candidates in run s by isolation window id (or 25 m/z fallback bucket if no iso table)
        let mut by_win: HashMap<u32, Vec<usize>> = HashMap::new();
        for &gi in s_idx {
            let mzv = mz[gi];
            let wid = if let Some(sum) = summary {
                sum.windows
                    .iter()
                    .find(|&&(_, lo, hi)| mzv >= lo && mzv <= hi)
                    .map(|&(w, _, _)| w)
                    .unwrap_or(u32::MAX)
            } else if mzv.is_finite() && mzv > 0.0 {
                (mzv / 25.0).floor() as u32
            } else {
                u32::MAX
            };
            by_win.entry(wid).or_default().push(gi);
        }

        for (wid, g_idxs) in by_win {
            // 1. Match each candidate to nearest MS2 scan in its window
            if let Some(scans) = summary.and_then(|sum| sum.scans_by_window.get(&wid)) {
                if !scans.rt.is_empty() {
                    let ns = scans.rt.len();
                    for &gi in &g_idxs {
                        let crt = apex_rt[gi];
                        if !crt.is_finite() {
                            continue;
                        }
                        let pos = scans.rt.partition_point(|&r| r < crt);
                        let pos_r = pos.min(ns - 1);
                        let pos_l = pos.saturating_sub(1).min(ns - 1);
                        let best = if (crt - scans.rt[pos_l]).abs() < (crt - scans.rt[pos_r]).abs()
                        {
                            pos_l
                        } else {
                            pos_r
                        };
                        let lint = finite_or(log_apex_intensity[gi], 0.0);
                        cols[0][gi] = scans.log_npeaks[best];
                        cols[1][gi] = scans.log_tic[best];
                        cols[2][gi] = scans.log_med[best];
                        cols[3][gi] = scans.log_p90[best];
                        cols[4][gi] = finite_or(lint - scans.log_tic[best], 0.0);
                        cols[5][gi] = finite_or(lint - scans.log_med[best], 0.0);
                        cols[6][gi] = finite_or(lint - scans.log_p90[best], 0.0);
                    }
                }
            }

            // 2. Local ±5 s label-blind candidate density in this window
            let mut rt_sorted: Vec<(f64, usize)> = g_idxs
                .iter()
                .map(|&gi| {
                    (
                        if apex_rt[gi].is_finite() {
                            apex_rt[gi]
                        } else {
                            0.0
                        },
                        gi,
                    )
                })
                .collect();
            rt_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
            let m = rt_sorted.len();
            let mut lo = 0usize;
            let mut hi = 0usize;
            for idx_k in 0..m {
                let r = rt_sorted[idx_k].0;
                while lo < m && rt_sorted[lo].0 < r - 5.0 {
                    lo += 1;
                }
                while hi < m && rt_sorted[hi].0 <= r + 5.0 {
                    hi += 1;
                }
                let others = (hi - lo).saturating_sub(1);
                cols[7][rt_sorted[idx_k].1] = (others as f32).ln_1p();
            }

            // 3. Label-blind 30 s RT-bin z-scores & prelim percentile rank in this window
            let mut by_bin: HashMap<i32, Vec<usize>> = HashMap::new();
            for &gi in &g_idxs {
                let r = if apex_rt[gi].is_finite() {
                    apex_rt[gi]
                } else {
                    0.0
                };
                by_bin
                    .entry((r / 30.0).floor() as i32)
                    .or_default()
                    .push(gi);
            }
            for bin_idxs in by_bin.values() {
                let k = bin_idxs.len();
                if k < 5 {
                    continue;
                }
                let zscore_into = |out_col: &mut [f32], get_val: &dyn Fn(usize) -> f64| {
                    let mut sum = 0.0f64;
                    let mut sum2 = 0.0f64;
                    for &gi in bin_idxs {
                        let v = get_val(gi);
                        sum += v;
                        sum2 += v * v;
                    }
                    let mean = sum / (k as f64);
                    let var = (sum2 / (k as f64) - mean * mean).max(0.0);
                    let sd = var.sqrt();
                    if sd > 1e-6 {
                        for &gi in bin_idxs {
                            let z = ((get_val(gi) - mean) / sd).clamp(-5.0, 5.0) as f32;
                            out_col[gi] = finite_or(z, 0.0);
                        }
                    }
                };
                zscore_into(&mut cols[8], &|gi| finite_or(frag_cosine[gi], 0.0) as f64);
                zscore_into(&mut cols[9], &|gi| {
                    finite_or(log_apex_intensity[gi], 0.0) as f64
                });
                zscore_into(&mut cols[10], &|gi| {
                    if prelim[gi].is_finite() {
                        prelim[gi]
                    } else {
                        0.0
                    }
                });

                let mut ord_p: Vec<(f64, usize)> = bin_idxs
                    .iter()
                    .map(|&gi| {
                        (
                            if prelim[gi].is_finite() {
                                prelim[gi]
                            } else {
                                0.0
                            },
                            gi,
                        )
                    })
                    .collect();
                ord_p.sort_by(|a, b| a.0.total_cmp(&b.0));
                let denom = (k - 1).max(1) as f32;
                for (rk, &(_, gi)) in ord_p.iter().enumerate() {
                    cols[11][gi] = (rk as f32) / denom;
                }
            }
        }
    }

    Ok((
        vec![
            "scan_log_n_peaks".to_string(),
            "scan_log_tic".to_string(),
            "scan_log_median_int".to_string(),
            "scan_log_p90_int".to_string(),
            "cand_tic_share".to_string(),
            "cand_snr_vs_scan_median".to_string(),
            "cand_snr_vs_scan_p90".to_string(),
            "local_cand_density_5s".to_string(),
            "local_cos_z_in_win_rt".to_string(),
            "local_int_z_in_win_rt".to_string(),
            "local_prelim_z_in_win_rt".to_string(),
            "local_prelim_rank_in_win_rt".to_string(),
        ],
        cols,
    ))
}

fn median_f64(vals: &mut [f64]) -> f64 {
    let k = vals.len();
    if k == 0 {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    if k % 2 == 1 {
        vals[k / 2]
    } else {
        0.5 * (vals[k / 2 - 1] + vals[k / 2])
    }
}

/// F4: Multi-run leave-one-run-out symmetric cross-run calibrated RT, intensity, and spectral consistency.
/// Grouped strictly by `(peptidoform, charge, is_decoy)`.
#[allow(clippy::too_many_arguments)]
fn compute_f4_cross_run(
    source: &[u32],
    is_decoy: &[bool],
    pform: &FlatStr,
    charge: &[i32],
    apex_rt: &[f64],
    prelim: &[f64],
    rt_error_signed: &[f32],
    rt_error_abs: &[f32],
    frag_cosine: &[f32],
    frag_corr: &[f32],
    log_apex_intensity: &[f32],
    n_runs: usize,
) -> (Vec<String>, Vec<Vec<f32>>) {
    let n = source.len();
    let mut groups: HashMap<(&str, i32, bool), Vec<usize>> = HashMap::new();
    for i in 0..n {
        groups
            .entry((pform.get(i), charge[i], is_decoy[i]))
            .or_default()
            .push(i);
    }

    let mut cols: Vec<Vec<f32>> = (0..14).map(|_| vec![0.0f32; n]).collect();
    cols[2].fill(60.0); // xr_rt_err_dev_other_med
    cols[4].fill(60.0); // xr_rt_raw_dev_other_med
    cols[11].fill(60.0); // xr_other_min_rt_err

    let mut by_run: HashMap<u32, usize> = HashMap::new();
    let mut o_rte: Vec<f64> = Vec::new();
    let mut o_rt: Vec<f64> = Vec::new();

    for idxs in groups.values() {
        if idxs.len() < 2 {
            continue;
        }
        by_run.clear();
        for &i in idxs {
            let r = source[i];
            let pi = if prelim[i].is_finite() {
                prelim[i]
            } else {
                f64::NEG_INFINITY
            };
            by_run
                .entry(r)
                .and_modify(|cur| {
                    let pc = if prelim[*cur].is_finite() {
                        prelim[*cur]
                    } else {
                        f64::NEG_INFINITY
                    };
                    if pi > pc {
                        *cur = i;
                    }
                })
                .or_insert(i);
        }
        if by_run.len() < 2 {
            continue;
        }

        for &i in idxs {
            let ri = source[i];
            o_rte.clear();
            o_rt.clear();
            let mut sum_int = 0.0f64;
            let mut max_cos = f32::NEG_INFINITY;
            let mut sum_cos = 0.0f64;
            let mut max_corr = f32::NEG_INFINITY;
            let mut max_pre = f32::NEG_INFINITY;
            let mut min_rtea = 60.0f64;
            let mut no = 0usize;

            for (&r, &j) in &by_run {
                if r == ri {
                    continue;
                }
                no += 1;
                o_rte.push(finite_or(rt_error_signed[j], 0.0) as f64);
                o_rt.push(if apex_rt[j].is_finite() {
                    apex_rt[j]
                } else {
                    0.0
                });
                sum_int += finite_or(log_apex_intensity[j], 0.0) as f64;
                let cj = finite_or(frag_cosine[j], 0.0);
                if cj > max_cos {
                    max_cos = cj;
                }
                sum_cos += cj as f64;
                let rr = finite_or(frag_corr[j], 0.0);
                if rr > max_corr {
                    max_corr = rr;
                }
                let pj = finite_or(prelim[j] as f32, 0.0);
                if pj > max_pre {
                    max_pre = pj;
                }
                let rta = finite_or(rt_error_abs[j], 60.0) as f64;
                if rta < min_rtea {
                    min_rtea = rta;
                }
            }
            if no == 0 {
                continue;
            }
            let rtei = finite_or(rt_error_signed[i], 0.0) as f64;
            let rti = if apex_rt[i].is_finite() {
                apex_rt[i]
            } else {
                0.0
            };
            let dev_rte = (rtei - median_f64(&mut o_rte)).abs();
            let dev_rt = (rti - median_f64(&mut o_rt)).abs();
            let gauss = (-0.5 * (dev_rte / 3.0).powi(2)).exp();
            let mean_int = sum_int / (no as f64);
            let dev_int = ((finite_or(log_apex_intensity[i], 0.0) as f64) - mean_int)
                .abs()
                .min(10.0);

            cols[0][i] = no as f32;
            cols[1][i] = ((no + 1) as f32) / (n_runs.max(1) as f32);
            cols[2][i] = dev_rte.min(60.0) as f32;
            cols[3][i] = gauss as f32;
            cols[4][i] = dev_rt.min(60.0) as f32;
            cols[5][i] = finite_or(max_cos, 0.0);
            cols[6][i] = (sum_cos / (no as f64)) as f32;
            cols[7][i] = finite_or(max_corr, 0.0);
            cols[8][i] = finite_or(max_pre, 0.0);
            cols[9][i] = mean_int as f32;
            cols[10][i] = dev_int as f32;
            cols[11][i] = min_rtea.min(60.0) as f32;
            cols[12][i] = finite_or(max_cos * (gauss as f32), 0.0);
            cols[13][i] = finite_or(max_pre * (gauss as f32), 0.0);
        }
    }

    (
        vec![
            "xr_n_other_runs".to_string(),
            "xr_frac_runs".to_string(),
            "xr_rt_err_dev_other_med".to_string(),
            "xr_rt_err_dev_gauss".to_string(),
            "xr_rt_raw_dev_other_med".to_string(),
            "xr_other_max_cos".to_string(),
            "xr_other_mean_cos".to_string(),
            "xr_other_max_corr".to_string(),
            "xr_other_max_prelim".to_string(),
            "xr_other_mean_log_int".to_string(),
            "xr_log_int_dev".to_string(),
            "xr_other_min_rt_err".to_string(),
            "xr_cos_at_rt_agree".to_string(),
            "xr_prelim_at_rt_agree".to_string(),
        ],
        cols,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(items: &[&str]) -> FlatStr {
        let mut f = FlatStr::default();
        f.offsets.push(0);
        for s in items {
            f.data.push_str(s);
            f.offsets.push(f.data.len());
        }
        f
    }

    #[test]
    fn f1_cross_charge_is_symmetric_and_measures_coelution() {
        // Row 0 & 1: target PEPTIDE +2 and +3 co-eluting within 1.0s
        // Row 2 & 3: decoy PEPTIDE +2 and +3 separated by 40.0s
        // Row 4: lone target OTHER +2 (no sibling)
        let source = [0, 0, 0, 0, 0];
        let is_decoy = [false, false, true, true, false];
        let pform = flat(&["PEPTIDE", "PEPTIDE", "PEPTIDE", "PEPTIDE", "OTHER"]);
        let charge = [2, 3, 2, 3, 2];
        let apex_rt = [100.0, 101.0, 100.0, 140.0, 200.0];
        let prelim = [5.0, 8.0, 3.0, 4.0, 6.0];
        let cos = [0.7, 0.92, 0.5, 0.6, 0.8];
        let lint = [8.0, 10.0, 7.0, 7.5, 9.0];
        let im = [0.005, 0.003, 0.02, 0.04, 0.01];

        let (names, cols) = compute_f1_cross_charge(
            &source,
            &is_decoy,
            &pform,
            &charge,
            &apex_rt,
            &prelim,
            &cos,
            &lint,
            Some(&im),
        );
        assert_eq!(names.len(), 9);
        // Row 0 sees row 1 (+3 target) at dt=1.0s, never sees decoy row 2/3
        assert_eq!(cols[0][0], 1.0); // has_sib
        assert!((cols[1][0] - 1.0).abs() < 1e-5); // min_rt_delta
        assert_eq!(cols[2][0], 1.0); // coel_2s
        assert_eq!(cols[3][0], 1.0); // coel_5s
        assert!(cols[4][0] > 0.9); // rt_gauss
        assert!((cols[5][0] - 0.92).abs() < 1e-5); // best_sib_cos
        assert!((cols[6][0] - 8.0).abs() < 1e-5); // best_sib_prelim
        assert!((cols[7][0] - 10.0).abs() < 1e-5); // closest_sib_lint
        assert!((cols[8][0] - 0.003).abs() < 1e-5); // best_sib_im

        // Decoy row 2 sees decoy row 3 at dt=40.0s (not co-eluting)
        assert_eq!(cols[0][2], 1.0);
        assert!((cols[1][2] - 40.0).abs() < 1e-5);
        assert_eq!(cols[2][2], 0.0);
        assert_eq!(cols[3][2], 0.0);
        assert!(cols[4][2] < 1e-5);
        assert_eq!(cols[5][2], 0.0);

        // Lone row 4 has no sibling
        assert_eq!(cols[0][4], 0.0);
        assert_eq!(cols[1][4], 120.0);
        assert_eq!(cols[4][4], 0.0);
        assert_eq!(cols[8][4], 0.2);
    }

    #[test]
    fn f4_cross_run_is_leave_one_run_out_and_symmetric() {
        // Target PEPTIDE+2 in runs 0, 1, 2 with tight rt_error_signed (+4.0, +4.2, +3.8)
        // Decoy PEPTIDE+2 in runs 0, 1 with wide rt_error_signed (+4.0, -20.0)
        let source = [0, 1, 2, 0, 1];
        let is_decoy = [false, false, false, true, true];
        let pform = flat(&["PEPTIDE", "PEPTIDE", "PEPTIDE", "PEPTIDE", "PEPTIDE"]);
        let charge = [2, 2, 2, 2, 2];
        let apex_rt = [104.0, 104.2, 103.8, 104.0, 80.0];
        let prelim = [3.0, 9.0, 7.0, 2.0, 5.0];
        let rte_s = [4.0, 4.2, 3.8, 4.0, -20.0];
        let rte_a = [4.0, 4.2, 3.8, 4.0, 20.0];
        let cos = [0.6, 0.95, 0.90, 0.5, 0.8];
        let corr = [0.5, 0.9, 0.85, 0.4, 0.7];
        let lint = [8.0, 8.2, 7.9, 7.0, 10.0];

        let (names, cols) = compute_f4_cross_run(
            &source, &is_decoy, &pform, &charge, &apex_rt, &prelim, &rte_s, &rte_a, &cos, &corr,
            &lint, 3,
        );
        assert_eq!(names.len(), 14);
        // Row 0 (run 0 target) sees runs 1 & 2 only: median(4.2, 3.8) = 4.0 -> dev = 0.0!
        assert_eq!(cols[0][0], 2.0); // n_other_runs
        assert!((cols[1][0] - 1.0).abs() < 1e-5); // frac_runs = 3/3
        assert!(cols[2][0] < 1e-4); // dev_rte = 0.0
        assert!((cols[3][0] - 1.0).abs() < 1e-4); // gauss = 1.0
        assert!((cols[5][0] - 0.95).abs() < 1e-5); // other_max_cos = max(0.95, 0.90)
                                                   // Row 1 (run 1 target, cos=0.95) MUST NOT see its own 0.95: other_max_cos = max(0.6, 0.90) = 0.90
        assert!((cols[5][1] - 0.90).abs() < 1e-5);

        // Decoy row 3 sees decoy row 4 only: dev = 24.0 -> gauss ~ 0
        assert_eq!(cols[0][3], 1.0);
        assert!((cols[2][3] - 24.0).abs() < 1e-4);
        assert!(cols[3][3] < 1e-6);
    }

    /// The features as they were computed before the runs were split: every family over the
    /// metadata of the whole pool.
    #[allow(clippy::too_many_arguments)]
    fn compute_pooled(
        p: &RescoreParams<'_>,
        tables: &[TableFile],
        sources: &[u32],
        mask: Option<&KeepMask>,
        available: &[String],
        is_decoy: &[bool],
        base: &[u32],
        prelim: &[f64],
    ) -> NamedCols {
        let uncut = tables.iter().map(|t| t.nrows).sum();
        let rows = is_decoy.len();
        let (pform, charge, mz, rt, source) =
            load_context_meta_open(tables, |k| sources[k], uncut, rows, mask).unwrap();
        let h = load_helper_cols(tables, available, rows, mask).unwrap();
        let n_runs = source
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len();
        let (cos, corr, lint) = (&h.frag_cosine, &h.frag_corr, &h.log_apex_intensity);
        let mut all = compute_f1_cross_charge(
            &source,
            is_decoy,
            &pform,
            &charge,
            &rt,
            prelim,
            cos,
            lint,
            h.im_error_abs.as_deref(),
        );
        let f2 = compute_f2_cross_mod(
            &source, is_decoy, base, &pform, &charge, prelim, cos, corr, lint,
        );
        let iso = p.shadow.as_ref().unwrap().isolation_windows;
        let f3 = compute_f3_local_crowding(&source, &mz, &rt, prelim, cos, lint, iso).unwrap();
        let mut families = vec![f2, f3];
        if p.cfg.context_cross_run && n_runs >= 2 {
            families.push(compute_f4_cross_run(
                &source,
                is_decoy,
                &pform,
                &charge,
                &rt,
                prelim,
                &h.rt_error_signed,
                &h.rt_error_abs,
                cos,
                corr,
                lint,
                n_runs,
            ));
        }
        for (names, cols) in families {
            all.0.extend(names);
            all.1.extend(cols);
        }
        all
    }

    fn rng(state: &mut u64) -> u64 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }

    #[test]
    fn per_run_features_are_bit_identical_to_the_pooled_ones() {
        use mumdia_io::table::{write_table, Col};
        let dir = std::env::temp_dir().join(format!("mumdia_ctx_runs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: String| dir.join(name).to_str().unwrap().to_string();
        let helper_names = [
            "frag_cosine",
            "frag_corr",
            "log_apex_intensity",
            "rt_error_signed",
            "rt_error_abs",
            "im_error_abs",
        ];
        let mut st = 0x5EED_0381_u64;
        for trial in 0..6 {
            // More runs than are computed at once, one with two tables, one of them empty, a
            // run of one row, and one whose rows are all dropped. The first trial has one run.
            let sources: Vec<u32> = match trial {
                0 => vec![0],
                _ => vec![0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            };
            let masked = trial % 2 == 1;
            let (mut paths, mut keep) = (Vec::new(), Vec::new());
            let (mut is_decoy, mut base, mut prelim) = (Vec::new(), Vec::new(), Vec::new());
            for (k, &s) in sources.iter().enumerate() {
                let n = match k {
                    2 => 0,
                    4 => 1,
                    _ => 150 + (rng(&mut st) % 200) as usize,
                };
                let mut pick = |m: u64| -> Vec<u64> { (0..n).map(|_| rng(&mut st) % m).collect() };
                let pf = pick(40);
                // Coarse values, so that ties occur; the sums F4 takes over a hash map are exact.
                let rt = pick(120).into_iter().map(|v| match v {
                    0 => f64::NAN,
                    _ => v as f64 * 0.5,
                });
                let mut cols = vec![
                    Col::Str(
                        "peptidoform".into(),
                        pf.iter().map(|v| format!("PEP{v}K")).collect(),
                    ),
                    Col::OptF64(
                        "apex_rt".into(),
                        rt.map(|v| (v != 7.0).then_some(v)).collect(),
                    ),
                    Col::I32(
                        "charge".into(),
                        pick(3).iter().map(|&v| v as i32 + 1).collect(),
                    ),
                    Col::F64(
                        "precursor_mz".into(),
                        pick(60).iter().map(|&v| 400.0 + v as f64 * 2.0).collect(),
                    ),
                ];
                for h in helper_names {
                    let v = pick(33).into_iter().map(|v| match v {
                        0 => f32::NAN,
                        _ => v as f32 / 32.0,
                    });
                    cols.push(Col::F32(h.into(), v.collect()));
                }
                for (i, v) in pick(1_000).into_iter().enumerate() {
                    let kept = !masked || (s != 5 && !v.is_multiple_of(5));
                    keep.push(kept);
                    if kept {
                        is_decoy.push(v % 3 == 0);
                        base.push(pf[i] as u32 / 4);
                        // Half of them inexact, so a sum in another row order shows.
                        prelim.push(match v % 8 {
                            0 => f64::NAN,
                            1..4 => (v % 11) as f64,
                            _ => v as f64 / 7.0,
                        });
                    }
                }
                paths.push(at(format!("competed_{trial}_{k}.parquet")));
                write_table(&paths[k], cols).unwrap();
            }
            // Runs 0-6 have spectra, run 7 windows alone, run 8 a missing file, 9 and 10 no path.
            let iso: Vec<String> = (0..9).map(|r| at(format!("r{r}/iso.parquet"))).collect();
            for (r, path) in iso.iter().enumerate().take(8) {
                std::fs::create_dir_all(at(format!("r{r}"))).unwrap();
                let lower: Vec<f64> = (0..5).map(|w| 400.0 + w as f64 * 20.0).collect();
                let windows = vec![
                    Col::U32("window_id".into(), (0..5).collect()),
                    Col::F64("upper".into(), lower.iter().map(|l| l + 21.0).collect()),
                    Col::F64("lower".into(), lower),
                ];
                write_table(path, windows).unwrap();
                if r == 7 {
                    continue;
                }
                let scans = if r == 0 { SPECTRA_BATCH_ROWS + 50 } else { 90 };
                let peaks = (0..scans).map(|_| {
                    let n = rng(&mut st) % 9;
                    (0..n).map(|_| (rng(&mut st) % 1_000) as f32).collect()
                });
                let spectra = vec![
                    Col::LargeListF32("intensity".into(), peaks.collect()),
                    Col::U32(
                        "window_id".into(),
                        (0..scans as u32).map(|i| i % 5).collect(),
                    ),
                    Col::F64(
                        "rt_seconds".into(),
                        (0..scans).map(|i| (i % 90) as f64 * 0.7).collect(),
                    ),
                ];
                write_table(&at(format!("r{r}/spectra_ms2.parquet")), spectra).unwrap();
            }

            let tables: Vec<TableFile> =
                paths.iter().map(|p| TableFile::open(p).unwrap()).collect();
            let mask = masked.then(|| KeepMask::from_bools(&keep));
            let available: Vec<String> = helper_names[..if trial % 3 == 0 { 5 } else { 6 }]
                .iter()
                .map(|n| n.to_string())
                .collect();
            let cfg = mumdia_core::config::RescoreConfig {
                context_cross_charge: true,
                context_cross_mod: true,
                context_local_crowding: true,
                context_cross_run: trial >= 3,
                ..Default::default()
            };
            let p = RescoreParams {
                competed: &paths,
                sources: Some(&sources),
                out: "",
                work_dir: "",
                script_dir: "",
                cfg: &cfg,
                config_hash: "",
                shadow: Some(crate::stages::shadow::ShadowInputs::new("", &iso)),
            };
            let (names, cols) = compute_pooled(
                &p,
                &tables,
                &sources,
                mask.as_ref(),
                &available,
                &is_decoy,
                &base,
                &prelim,
            );
            let bits = |c: &[f32]| c.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for threads in [1, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut got = pool
                    .install(|| {
                        compute(
                            &p,
                            &tables,
                            |k| sources[k],
                            mask.as_ref(),
                            &available,
                            &is_decoy,
                            &base,
                            &prelim,
                            is_decoy.len(),
                        )
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(got.names, names, "trial {trial}");
                assert_eq!(got.cols.len(), names.len());
                for (j, name) in names.iter().enumerate() {
                    assert!(
                        bits(&got.cols[j]) == bits(&cols[j]),
                        "trial {trial}, {threads} threads: {name} differs"
                    );
                    // Every family has something to say in the pool, so the comparison is not
                    // one of defaults.
                    assert!(cols[j].iter().any(|v| *v != cols[j][0]), "{name}");
                }
                let cut = KeepMask::from_predicate_par(is_decoy.len(), |i| i % 3 != 1);
                got.compact(&cut);
                for (c, want) in got.cols.iter().zip(&cols) {
                    let want: Vec<f32> = (0..want.len())
                        .filter(|&i| cut.get(i))
                        .map(|i| want[i])
                        .collect();
                    assert_eq!(bits(c), bits(&want));
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_runs_in_flight_are_bounded_in_number_and_rows() {
        let run = |rows: usize| RunTables {
            source: 0,
            files: 0..1,
            uncut: 0..rows,
            kept: 0..rows,
        };
        let many: Vec<RunTables> = (0..20).map(|_| run(10)).collect();
        assert_eq!(runs_in_flight(&many), RUNS_IN_FLIGHT);
        assert_eq!(runs_in_flight(&many[17..]), 3);
        let half = || run(ROWS_IN_FLIGHT / 2);
        assert_eq!(runs_in_flight(&[half(), half(), run(1)]), 2);
        assert_eq!(runs_in_flight(&[run(ROWS_IN_FLIGHT + 1), run(1)]), 1);
    }
}
