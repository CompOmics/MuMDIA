//! Isolation-window groups: the m/z bands a run is searched in, one band's library at a
//! time (`groups.window_groups` in the configuration).
//!
//! A DIA isolation window can only select precursors whose m/z lies inside it, so a group
//! of windows and the library band under it form a closed search: the seed, the RT
//! calibration windows, extract, features and compete of that group need nothing outside
//! the band. `plan` cuts the run's windows, in ascending m/z, into contiguous groups whose
//! bands hold about the same number of library precursors, estimated from the precursor
//! table's row-group statistics (row counts and m/z min/max) so that no table is read to
//! plan. Balancing by precursors rather than by windows matters: on an immunopeptidomics
//! library the per-window precursor counts differed by 3x across the m/z range.
//!
//! Overlapping window schemes are allowed. A band's m/z range is the union of its windows'
//! ranges, so where two adjacent windows overlap across a cut, the precursors in the
//! overlap belong to both bands and are searched twice; the pooling step keeps one row per
//! library-wide candidate. Precursors outside every window (charge states above the
//! acquisition's top window, typically) belong to no band and are never loaded, which is
//! the right outcome for something the run cannot measure; the plan reports how many.

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use mumdia_core::config::{Config, ZtScanInputs, WINDOW_GROUPS_AUTO};
use mumdia_io::table::RowGroupStats;
use serde_json::{json, Value};
use tracing::{info, warn};

/// Resolve `groups.window_groups = "auto"` (stored as [`WINDOW_GROUPS_AUTO`]) before the
/// configuration is hashed, or warn when an explicit `window_groups = 1` faces a large 3D
/// library whose precursor count would benefit from automatic window grouping.
pub fn resolve_window_groups(
    cfg: &mut Config,
    paths: &[String],
    lib_precursors: Option<&str>,
    fasta: Option<&str>,
    caller: &str,
) -> Result<()> {
    let any_im = paths.iter().any(|p| crate::instrument::input_has_im(p));
    let avail = crate::sched::memory_reading().map(|m| m.available.saturating_add(m.resident));
    if cfg.groups.window_groups != WINDOW_GROUPS_AUTO {
        if cfg.groups.window_groups == 1 && !any_im {
            if let Some(lib) = lib_precursors {
                if let Ok(n) = mumdia_io::table::nrows(lib) {
                    if n > 30_000_000 && Config::auto_window_groups_count(n, avail) > 1 {
                        warn!(
                            rows = n,
                            suggested_groups = Config::auto_window_groups_count(n, avail),
                            "{caller}: library holds {n} precursors (>30000000) with \
                             groups.window_groups = 1; consider setting \
                             \"groups\": {{\"window_groups\": \"auto\"}} to bound memory"
                        );
                    }
                }
            }
        }
        return Ok(());
    }
    let any_ztscan = !matches!(
        crate::ztscan::detect(paths, cfg.convert.isolation_half_width.is_some())?.inputs,
        ZtScanInputs::None
    );
    if let Some(reason) = cfg.window_groups_auto_blocked_reason(any_im, any_ztscan) {
        cfg.groups.window_groups = 1;
        info!(
            reason,
            "{caller}: groups.window_groups = \"auto\" resolved to 1 ({reason})"
        );
        return Ok(());
    }
    let n_precursors = match (lib_precursors, fasta) {
        (Some(lib), _) => mumdia_io::table::nrows(lib).unwrap_or(0),
        (None, Some(f)) => crate::stages::digest::estimate_fasta_precursors(f, cfg, None)?,
        (None, None) => 0,
    };
    let g = Config::auto_window_groups_count(n_precursors, avail);
    cfg.groups.window_groups = g;
    if g > 1 {
        for note in cfg.resolve_quant_recipe() {
            warn!("{caller}: {note}");
        }
        info!(
            window_groups = g,
            n_precursors,
            avail_gb = avail.map(|b| b as f64 / 1e9),
            "{caller}: groups.window_groups = \"auto\" resolved to {g} \
             (estimated {n_precursors} precursors)"
        );
    } else {
        info!(
            window_groups = g,
            n_precursors,
            avail_gb = avail.map(|b| b as f64 / 1e9),
            "{caller}: groups.window_groups = \"auto\" resolved to 1 \
             (estimated {n_precursors} precursors)"
        );
    }
    Ok(())
}

/// One window group and the library band it selects from.
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    /// Position in the plan, ascending m/z.
    pub index: usize,
    /// Lowest window lower bound and highest window upper bound of the group.
    pub mz_lo: f64,
    pub mz_hi: f64,
    /// Indices into the plan's window list (sorted by lower bound), contiguous.
    pub windows: Vec<usize>,
    /// Library precursors the band is estimated to hold, from the row-group statistics.
    pub est_precursors: f64,
}

/// The plan for a run: its bands and what the statistics say about coverage.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub bands: Vec<Band>,
    /// Isolation windows as `(lower, upper)`, sorted by lower bound; band window indices
    /// refer to this order.
    pub windows: Vec<(f64, f64)>,
    /// Precursors estimated to lie outside every window, i.e. in no band.
    pub est_unselectable: f64,
    /// Precursors estimated to lie in two bands (window overlap across a cut).
    pub est_duplicated: f64,
}

/// Estimated number of precursors with m/z in `[lo, hi]`, assuming a uniform m/z density
/// inside each row group. Exact at row-group boundaries, which is where cuts land on a
/// sorted table with about 1M rows per group; the estimate only steers the balance.
pub fn est_precursors(stats: &[RowGroupStats], lo: f64, hi: f64) -> f64 {
    let mut n = 0.0;
    for s in stats {
        let (Some(min), Some(max)) = (s.min, s.max) else {
            continue;
        };
        if max < lo || min > hi {
            continue;
        }
        let width = max - min;
        let frac = if width <= 0.0 {
            1.0
        } else {
            ((hi.min(max) - lo.max(min)) / width).clamp(0.0, 1.0)
        };
        n += s.rows as f64 * frac;
    }
    n
}

/// Cut `windows` into `n` contiguous groups balanced by estimated precursor count.
///
/// Windows are sorted by lower bound first. A window that no precursor can fall into
/// still belongs to a group (its scans are read by that group's extract and simply find no
/// candidate). Groups that would select no precursor at all are merged into their neighbour,
/// so every band a caller loads is non-empty; `n` is therefore an upper bound.
/// Isolation windows in the order a [`Plan`] indexes them: by lower bound, then upper.
fn sorted_windows(windows: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut w = windows.to_vec();
    w.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    w
}

/// The `bands`, `est_unselectable` and `est_duplicated` members of a run's `plan.json`.
/// [`plan_from_json`] reads back exactly what this writes.
pub fn plan_json(plan: &Plan) -> serde_json::Value {
    serde_json::json!({
        "est_unselectable": plan.est_unselectable,
        "est_duplicated": plan.est_duplicated,
        "bands": plan.bands.iter().map(|b| serde_json::json!({
            "index": b.index, "mz_lo": b.mz_lo, "mz_hi": b.mz_hi,
            "windows": b.windows, "est_precursors": b.est_precursors,
        })).collect::<Vec<_>>(),
    })
}

/// Relative m/z tolerance when [`plan_from_json`] matches a stored band bound to a window:
/// about a million f64 ulps at these magnitudes, and still a million times smaller than any
/// real difference between two isolation schemes.
pub const PLAN_MZ_TOLERANCE: f64 = 1e-10;

/// Rebuild the [`Plan`] another run wrote to its `plan.json`, for THIS run's isolation
/// windows.
///
/// A run that reuses another run's adapted band libraries (`run-experiment` under
/// `experiment.rt_library_scope = first_run_only`) must search the bands that run planned:
/// the band files carry that plan's row spans and candidate-id offsets. Re-planning is not
/// guaranteed to give the same cuts, because under `groups.balance = cost` the weights
/// follow each run's MS2 peak density. Measured on the six HYE Astral files at 16 bands, run
/// 2 moved window 125 from band 10 to band 9; with run 1's band files that doubled what the
/// experiment extracted (10.2M candidates against 5.0M), put candidates in two band tables
/// and failed quant.
///
/// Errors when the plan does not fit these windows: a band whose window indices are out of
/// range, not contiguous or not in order, or whose m/z bounds are not those of its windows.
/// Two acquisitions with different isolation schemes cannot share bands.
///
/// The bounds are compared within [`PLAN_MZ_TOLERANCE`], not bit for bit, and the returned
/// bands take their bounds from THIS run's windows. serde_json's default float parser is
/// best-effort, and read `432.44696044921875` (an f32 window bound widened to f64) back as
/// `432.4469604492187`, one ulp off, so an exact comparison refused a plan that fits.
pub fn plan_from_json(value: &serde_json::Value, windows: &[(f64, f64)]) -> Result<Plan> {
    let windows = sorted_windows(windows);
    let num = |v: &serde_json::Value, what: &str| -> Result<f64> {
        v.as_f64()
            .with_context(|| format!("plan.json: {what} is not a number"))
    };
    let bands_v = value
        .get("bands")
        .and_then(|b| b.as_array())
        .context("plan.json has no bands array")?;
    let mut bands = Vec::with_capacity(bands_v.len());
    let mut next_window = 0usize;
    for (pos, b) in bands_v.iter().enumerate() {
        let index = b
            .get("index")
            .and_then(|v| v.as_u64())
            .context("plan.json: a band has no index")? as usize;
        if index != pos {
            bail!("plan.json: band {pos} carries index {index}");
        }
        let idx: Vec<usize> = b
            .get("windows")
            .and_then(|v| v.as_array())
            .context("plan.json: a band has no windows")?
            .iter()
            .map(|w| {
                w.as_u64()
                    .map(|w| w as usize)
                    .context("plan.json: a window index is not an integer")
            })
            .collect::<Result<_>>()?;
        let (Some(&first), Some(&last)) = (idx.first(), idx.last()) else {
            bail!("plan.json: band {index} has no windows");
        };
        if first != next_window || idx.iter().zip(first..).any(|(&w, want)| w != want) {
            bail!("plan.json: band {index} does not continue the window order at {next_window}");
        }
        if last >= windows.len() {
            bail!(
                "plan.json: band {index} names window {last}, but this run has {} windows",
                windows.len()
            );
        }
        let mz_lo = num(b.get("mz_lo").unwrap_or(&serde_json::Value::Null), "mz_lo")?;
        let mz_hi = num(b.get("mz_hi").unwrap_or(&serde_json::Value::Null), "mz_hi")?;
        let lo = windows[first].0;
        let hi = windows[first..=last]
            .iter()
            .map(|w| w.1)
            .fold(f64::MIN, f64::max);
        let near = |a: f64, b: f64| (a - b).abs() <= PLAN_MZ_TOLERANCE * b.abs().max(1.0);
        if !(near(mz_lo, lo) && near(mz_hi, hi)) {
            bail!(
                "plan.json: band {index} spans m/z {mz_lo}-{mz_hi}, but its windows span {lo}-{hi} in this run"
            );
        }
        let est_precursors = num(
            b.get("est_precursors").unwrap_or(&serde_json::Value::Null),
            "est_precursors",
        )?;
        // The exact bounds are this run's windows: what the band's row span, and the plan
        // that wrote this file, were computed from.
        bands.push(Band {
            index,
            mz_lo: lo,
            mz_hi: hi,
            windows: idx,
            est_precursors,
        });
        next_window = last + 1;
    }
    if next_window != windows.len() {
        bail!(
            "plan.json covers {next_window} windows, but this run has {}",
            windows.len()
        );
    }
    Ok(Plan {
        bands,
        windows,
        est_unselectable: num(
            value
                .get("est_unselectable")
                .unwrap_or(&serde_json::Value::Null),
            "est_unselectable",
        )?,
        est_duplicated: num(
            value
                .get("est_duplicated")
                .unwrap_or(&serde_json::Value::Null),
            "est_duplicated",
        )?,
    })
}

pub fn plan(windows: &[(f64, f64)], stats: &[RowGroupStats], n: usize) -> Result<Plan> {
    plan_weighted(windows, stats, n, None)
}

/// [`plan`] with the cuts balanced on `weight(lo, hi)` per window instead of the window's
/// estimated precursor count (`groups.balance = cost` passes precursors times MS2 peaks,
/// [`window_costs`]). Everything else is the same plan: the bands' `est_precursors`, the
/// merge of bands that select nothing, the unselectable and duplicated estimates. A weight
/// that is zero for every window falls back to the precursor count.
pub fn plan_weighted(
    windows: &[(f64, f64)],
    stats: &[RowGroupStats],
    n: usize,
    weight: Option<&dyn Fn(f64, f64) -> f64>,
) -> Result<Plan> {
    if windows.is_empty() {
        bail!("no isolation windows to group");
    }
    if n == 0 {
        bail!("groups.window_groups must be >= 1");
    }
    if stats.iter().any(|s| s.min.is_none() || s.max.is_none()) {
        bail!(
            "the precursor table has row groups without precursor_mz statistics; a window-group \
             plan needs them (rewrite the table with the library writers)"
        );
    }
    let windows = sorted_windows(windows);
    if windows
        .iter()
        .any(|w| !(w.0.is_finite() && w.1.is_finite()) || w.1 < w.0)
    {
        bail!("an isolation window has a non-finite or inverted m/z range");
    }
    let total_lo = windows[0].0;
    let total_hi = windows.iter().map(|w| w.1).fold(f64::MIN, f64::max);
    let total = est_precursors(stats, total_lo, total_hi);
    let all: f64 = stats.iter().map(|s| s.rows as f64).sum();
    let est_unselectable = (all - total).max(0.0);

    // Per-window estimate, each window taken on its own range. Overlaps count twice here,
    // which only nudges the balance; the plan's duplicate estimate is computed exactly on
    // the final bands below.
    let mut per_window: Vec<f64> = match weight {
        Some(w) => windows.iter().map(|&(lo, hi)| w(lo, hi)).collect(),
        None => Vec::new(),
    };
    // One weight that is not a finite number at or above zero makes the running total, and
    // with it every cut, meaningless: the precursor count is used then, as it is when no
    // window has a positive weight.
    let unusable = per_window.iter().any(|w| !w.is_finite() || *w < 0.0);
    if unusable {
        tracing::warn!(
            "groups: a window weight is negative or not a finite number; balancing the window \
             groups on the precursor estimate instead"
        );
    }
    if unusable || !per_window.iter().any(|w| *w > 0.0) {
        per_window = windows
            .iter()
            .map(|&(lo, hi)| est_precursors(stats, lo, hi))
            .collect();
    }
    let n = n.min(windows.len()).max(1);
    let target = per_window.iter().sum::<f64>() / n as f64;

    // Cut where the running total crosses each k/n share of the whole. A greedy "close the
    // group once it reaches the target" walk looks equivalent and is not: it closes a group
    // on the window that first reaches the target, so every group overshoots a little, the
    // overshoot compounds, and the windows left at the end are swallowed by the last group.
    // Measured on the 8-12-mer library, whose first 14 windows select nothing because the
    // library starts at m/z 326: 63 groups asked for came back as 36, one of them holding
    // 28 windows and 37.9M precursors against a 3.2M target. Crossing points cannot
    // compound, because each is taken against the running total rather than a reset
    // accumulator.
    let cum: Vec<f64> = per_window
        .iter()
        .scan(0.0, |acc, w| {
            *acc += w;
            Some(*acc)
        })
        .collect();
    let mut cuts: Vec<usize> = vec![0];
    for k in 1..n {
        let want = target * k as f64;
        // First window whose running total reaches this share, and never a cut that would
        // leave fewer windows than groups still to place.
        let at = cum.partition_point(|&c| c < want) + 1;
        let at = at
            .min(windows.len() - (n - k))
            .max(*cuts.last().expect("seeded with 0") + 1);
        if at > *cuts.last().expect("seeded with 0") && at < windows.len() {
            cuts.push(at);
        }
    }
    cuts.push(windows.len());
    let groups: Vec<Vec<usize>> = cuts
        .windows(2)
        .filter(|c| c[1] > c[0])
        .map(|c| (c[0]..c[1]).collect())
        .collect();

    // Bands from the groups, then merge any band that selects nothing into a neighbour.
    let mut bands: Vec<Band> = groups
        .into_iter()
        .map(|ws| {
            let mz_lo = windows[ws[0]].0;
            let mz_hi = ws.iter().map(|&i| windows[i].1).fold(f64::MIN, f64::max);
            Band {
                index: 0,
                mz_lo,
                mz_hi,
                windows: ws,
                est_precursors: est_precursors(stats, mz_lo, mz_hi),
            }
        })
        .collect();
    let mut i = 0;
    while i < bands.len() {
        if bands[i].est_precursors > 0.0 || bands.len() == 1 {
            i += 1;
            continue;
        }
        let empty = bands.remove(i);
        // Prefer the band that follows (a low-m/z empty band at the start of the run is
        // the common case), else the one before.
        let j = if i < bands.len() { i } else { i - 1 };
        let b = &mut bands[j];
        b.windows.extend(empty.windows);
        b.windows.sort_unstable();
        b.mz_lo = b.mz_lo.min(empty.mz_lo);
        b.mz_hi = b.mz_hi.max(empty.mz_hi);
        b.est_precursors = est_precursors(stats, b.mz_lo, b.mz_hi);
    }
    for (k, b) in bands.iter_mut().enumerate() {
        b.index = k;
    }
    let mut est_duplicated = 0.0;
    for pair in bands.windows(2) {
        if pair[0].mz_hi > pair[1].mz_lo {
            est_duplicated += est_precursors(stats, pair[1].mz_lo, pair[0].mz_hi);
        }
    }
    Ok(Plan {
        bands,
        windows,
        est_unselectable,
        est_duplicated,
    })
}

/// MS2 peaks per isolation window, keyed by the window's exact `(lower, upper)` bits.
///
/// Convert writes the isolation-window table from the same `(lower, upper)` values it
/// stamps on every scan, so these keys match the plan's windows bit for bit.
pub fn peaks_per_window(ms2: &[mumdia_core::types::Ms2Scan]) -> BTreeMap<(u64, u64), u64> {
    let mut peaks: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for s in ms2 {
        *peaks
            .entry((s.window.lower_mz.to_bits(), s.window.upper_mz.to_bits()))
            .or_default() += s.peaks.len() as u64;
    }
    peaks
}

/// Estimated search cost of each plan window: the precursors it selects times the MS2 peaks
/// its scans carry. Both factors are known before the seed. The seed and extract probe every
/// peak of a window's scans against that window's candidates, so a band's work follows this
/// product rather than its precursor count: on the immunopeptidomics library a band of 2.98M
/// precursors at m/z 659 took 42 s and one of 3.03M at m/z 394 took 460 s (measured on the
/// 63-band immunopeptidomics search, 2026-09-21). A window with no scan in `peaks` costs 0.
pub fn window_costs(
    windows: &[(f64, f64)],
    stats: &[RowGroupStats],
    peaks: &BTreeMap<(u64, u64), u64>,
) -> Vec<f64> {
    windows
        .iter()
        .map(|&(lo, hi)| {
            let p = peaks
                .get(&(lo.to_bits(), hi.to_bits()))
                .copied()
                .unwrap_or(0);
            est_precursors(stats, lo, hi) * p as f64
        })
        .collect()
}

/// The order to dispatch items in: largest `cost` first, ties by index. Only the order in
/// which bands START depends on it; results are merged in band order either way.
pub fn longest_first(cost: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cost.len()).collect();
    order.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(cost[a], cost[b]).then(a.cmp(&b)));
    order
}

/// Run `f` over `items` with at most `par` in flight, starting them in `order` (a
/// permutation of `0..items.len()`), and return the results in ITEM order.
///
/// A bounded work queue rather than chunks with a barrier after each: `par` long-lived
/// workers each take the next item as soon as their current one finishes, so a slow band no
/// longer holds `par - 1` idle slots until the rest of its chunk is done. The bound on the
/// resident set is the same, since no more than `par` items are ever in flight.
///
/// `par <= 1` runs the items one after another in item order, which is what the chunked
/// loops did. On an error no further item is started, the items already running finish,
/// and the error of the lowest-indexed failed item is returned, so the reported error does
/// not depend on scheduling. A panicking item stops the queue the same way: no further
/// item is started, and the panic resumes from here once the running items have finished.
///
/// The workers are rayon tasks, and each blocks its worker thread for as long as its item
/// runs, exactly as the chunked `par_iter` did; `run_groups` keeps `par` below the thread
/// count for that reason (see the clamp there).
pub fn run_bounded<T, R, F>(items: &[T], par: usize, order: &[usize], f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync,
{
    run_bounded_ranked(items, par, order, |_, t| f(t))
}

/// Sets the queue's stop flag when dropped armed, which is what an unwinding item does: a
/// panic in one band must stop the others from taking more bands, as an `Err` does, or a
/// 63-band run keeps working for hours before the panic surfaces.
struct StopOnUnwind<'a> {
    flag: &'a std::sync::atomic::AtomicBool,
    armed: bool,
}

impl Drop for StopOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// [`run_bounded`], with `f` also given the dispatch rank `k` it was taken at: item
/// `order[k]` is the `k`-th item any worker took from the queue. The rank is what a test
/// can check exactly, where the moment an item STARTS depends on thread scheduling.
fn run_bounded_ranked<T, R, F>(items: &[T], par: usize, order: &[usize], f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> Result<R> + Sync,
{
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    let n = items.len();
    if par <= 1 || n <= 1 {
        return items.iter().enumerate().map(|(k, t)| f(k, t)).collect();
    }
    debug_assert_eq!(order.len(), n, "the dispatch order must list every item");
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<Option<Result<R>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    rayon::scope(|s| {
        for _ in 0..par.min(n) {
            s.spawn(|_| loop {
                if failed.load(Ordering::SeqCst) {
                    break;
                }
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= n {
                    break;
                }
                let i = order[k];
                let mut guard = StopOnUnwind {
                    flag: &failed,
                    armed: true,
                };
                let r = f(k, &items[i]);
                guard.armed = false;
                if r.is_err() {
                    failed.store(true, Ordering::SeqCst);
                }
                *slots[i].lock().expect("a band worker panicked") = Some(r);
            });
        }
    });
    let results: Vec<Option<Result<R>>> = slots
        .into_iter()
        .map(|m| m.into_inner().expect("a band worker panicked"))
        .collect();
    let mut out = Vec::with_capacity(n);
    let mut first_err = None;
    for r in results {
        match r {
            Some(Ok(v)) => out.push(v),
            Some(Err(e)) => {
                first_err.get_or_insert(e);
            }
            None => {}
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => {
            debug_assert_eq!(out.len(), n, "every item ran when none failed");
            Ok(out)
        }
    }
}

/// Write the precursor rows `[first_row, first_row + n)` of `precursors` to `out` with
/// `candidate_id` renumbered to `0..n`: the band's own precursor table, which the DeepLC
/// sidecars rewrite and every stage of the group loads (`Library::load_for_stage`
/// with `first_row` as the fragment offset). Streams batch by batch. Returns `n`.
pub fn write_band_slice(precursors: &str, first_row: usize, n: usize, out: &str) -> Result<u64> {
    let t = mumdia_io::table::TableFile::open(precursors)?;
    write_band_slice_from(&t, first_row, n, out)
}

/// [`write_band_slice`] reusing an already-open precursor [`mumdia_io::table::TableFile`]
/// handle so a grouped run parses the precursor footer once across all bands (`LPL-28`).
pub fn write_band_slice_from(
    t: &mumdia_io::table::TableFile,
    first_row: usize,
    n: usize,
    out: &str,
) -> Result<u64> {
    use arrow::array::{Array, UInt32Array};
    use arrow::record_batch::RecordBatch;
    use mumdia_io::table::BatchWriter;
    use std::sync::Arc;

    let precursors = t.path();
    let span = t.span(first_row, n)?;
    let reader = span.batches(None, 1 << 16)?;
    let schema = reader.schema();
    let cid_ix = schema
        .index_of("candidate_id")
        .map_err(|_| anyhow::anyhow!("{precursors} has no candidate_id column"))?;
    let offset = u32::try_from(first_row)
        .map_err(|_| anyhow::anyhow!("band offset {first_row} does not fit u32"))?;
    let mut w = BatchWriter::with_row_group_rows(out, schema.clone(), 1 << 17)?;
    let mut rows = 0u64;
    for b in reader {
        let b = b?;
        let cid = b
            .column(cid_ix)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("{precursors}: candidate_id is not u32"))?;
        if cid.null_count() > 0 {
            bail!("{precursors}: candidate_id has nulls");
        }
        let mut local = Vec::with_capacity(cid.len());
        for (k, &c) in cid.values().iter().enumerate() {
            let expect = offset + rows as u32 + k as u32;
            if c != expect {
                bail!(
                    "{precursors}: row {} has candidate_id {c}, expected {expect}; the library \
                     must carry candidate_id as the contiguous row-aligned range",
                    first_row as u64 + rows + k as u64
                );
            }
            local.push(rows as u32 + k as u32);
        }
        let mut cols = b.columns().to_vec();
        cols[cid_ix] = Arc::new(UInt32Array::from(local));
        let batch = RecordBatch::try_new(schema.clone(), cols)?;
        rows += batch.num_rows() as u64;
        w.write(&batch)?;
    }
    w.close()?;
    Ok(rows)
}

/// Write the run-level `cal.json` of a grouped run from the bands' own (`groups/gNN/cal.json`).
///
/// Every band fitted the same pooled anchors, so the fit is one and the first band's record
/// is the run's, with a `groups` list documenting each band's copy. The record keeps the
/// keys an ungrouped `cal.json` has, so tooling reads it unchanged, and adds
/// `window_groups`, `groups_calibration` and `groups`.
pub fn summarise_cal(cals: &[(usize, String)], out: &str) -> Result<()> {
    if cals.is_empty() {
        bail!("groups: no band calibration to summarise");
    }
    let mut records: Vec<(usize, Value)> = Vec::with_capacity(cals.len());
    for (index, path) in cals {
        let v: Value = mumdia_io::json::read_json(path)
            .with_context(|| format!("reading the band calibration {path}"))?;
        records.push((*index, v));
    }
    let groups: Vec<Value> = records
        .iter()
        .map(|(i, v)| {
            json!({
                "group": i,
                "n_train": v.get("n_train").cloned().unwrap_or(Value::Null),
                "w_rt": v.get("w_rt").cloned().unwrap_or(Value::Null),
                "calibration_status": v.get("calibration_status").cloned().unwrap_or(Value::Null),
                "rt_residual_abs_median_s": v.get("rt_residual_abs_median_s").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    let mut top = records[0].1.clone();
    top["window_groups"] = json!(records.len());
    top["groups_calibration"] = json!("global");
    top["groups"] = Value::Array(groups);
    mumdia_io::json::write_json(out, &top)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_stats(lo: f64, hi: f64, groups: usize, rows_per_group: usize) -> Vec<RowGroupStats> {
        let w = (hi - lo) / groups as f64;
        (0..groups)
            .map(|i| RowGroupStats {
                rows: rows_per_group,
                min: Some(lo + i as f64 * w),
                max: Some(lo + (i + 1) as f64 * w),
            })
            .collect()
    }

    fn contiguous_windows(lo: f64, width: f64, n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| (lo + i as f64 * width, lo + (i + 1) as f64 * width))
            .collect()
    }

    #[test]
    fn uniform_library_splits_windows_evenly() {
        let windows = contiguous_windows(400.0, 10.0, 10); // 400..500
        let stats = uniform_stats(400.0, 500.0, 20, 1000); // 20k precursors, uniform
        let plan = plan(&windows, &stats, 2).unwrap();
        assert_eq!(plan.bands.len(), 2);
        assert_eq!(plan.bands[0].windows, vec![0, 1, 2, 3, 4]);
        assert_eq!(plan.bands[1].windows, vec![5, 6, 7, 8, 9]);
        assert_eq!((plan.bands[0].mz_lo, plan.bands[0].mz_hi), (400.0, 450.0));
        assert_eq!((plan.bands[1].mz_lo, plan.bands[1].mz_hi), (450.0, 500.0));
        assert!((plan.bands[0].est_precursors - 10_000.0).abs() < 1.0);
        assert_eq!(plan.est_unselectable, 0.0);
        assert_eq!(plan.est_duplicated, 0.0);
        // One group is the whole run.
        let one = plan_one(&windows, &stats);
        assert_eq!(one.bands.len(), 1);
        assert_eq!(one.bands[0].windows.len(), 10);
    }

    fn plan_one(windows: &[(f64, f64)], stats: &[RowGroupStats]) -> Plan {
        plan(windows, stats, 1).unwrap()
    }

    #[test]
    fn skewed_library_moves_the_cut_and_counts_unselectable_precursors() {
        let windows = contiguous_windows(400.0, 10.0, 10);
        // 3x the density in the upper half, plus 5,000 precursors above every window.
        let mut stats = uniform_stats(400.0, 450.0, 5, 1000);
        stats.extend(uniform_stats(450.0, 500.0, 5, 3000));
        stats.push(RowGroupStats {
            rows: 5000,
            min: Some(900.0),
            max: Some(1200.0),
        });
        let plan = plan(&windows, &stats, 2).unwrap();
        // 20,000 selectable precursors, target 10,000: the lower half (5,000) plus the
        // first two upper windows (6,000) makes 11,000, so the cut falls after window 6.
        assert_eq!(plan.bands[0].windows, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(plan.bands[1].windows, vec![7, 8, 9]);
        assert!((plan.est_unselectable - 5000.0).abs() < 1e-9);
    }

    #[test]
    fn overlapping_windows_give_overlapping_bands_and_a_duplicate_estimate() {
        // 1 m/z overlaps: [400,411], [410,421], ..., 10 windows.
        let windows: Vec<(f64, f64)> = (0..10)
            .map(|i| (400.0 + i as f64 * 10.0, 411.0 + i as f64 * 10.0))
            .collect();
        let stats = uniform_stats(400.0, 501.0, 10, 1000);
        let plan = plan(&windows, &stats, 2).unwrap();
        assert_eq!(plan.bands.len(), 2);
        let (a, b) = (&plan.bands[0], &plan.bands[1]);
        assert!(
            a.mz_hi > b.mz_lo,
            "adjacent bands overlap by the window overlap"
        );
        assert!((a.mz_hi - b.mz_lo - 1.0).abs() < 1e-9);
        // About 1 m/z of 101 m/z at ~99 precursors per m/z.
        assert!(plan.est_duplicated > 90.0 && plan.est_duplicated < 110.0);
    }

    #[test]
    fn empty_bands_are_merged_into_a_neighbour() {
        // The library starts at m/z 440: the first four windows select nothing.
        let windows = contiguous_windows(400.0, 10.0, 10);
        let stats = uniform_stats(440.0, 500.0, 6, 1000);
        let plan = plan(&windows, &stats, 4).unwrap();
        assert!(plan.bands.iter().all(|b| b.est_precursors > 0.0));
        assert!(plan.bands.len() <= 4);
        let covered: Vec<usize> = plan.bands.iter().flat_map(|b| b.windows.clone()).collect();
        assert_eq!(covered, (0..10).collect::<Vec<_>>());
        assert_eq!(plan.bands[0].mz_lo, 400.0);
    }

    #[test]
    fn more_groups_than_windows_is_clamped_and_bad_input_is_refused() {
        let windows = contiguous_windows(400.0, 10.0, 3);
        let stats = uniform_stats(400.0, 430.0, 3, 100);
        assert_eq!(plan(&windows, &stats, 10).unwrap().bands.len(), 3);
        assert!(plan(&[], &stats, 2).is_err());
        assert!(plan(&windows, &stats, 0).is_err());
        assert!(plan(&[(410.0, 400.0)], &stats, 1).is_err());
        let no_stats = vec![RowGroupStats {
            rows: 10,
            min: None,
            max: None,
        }];
        assert!(plan(&windows, &no_stats, 2).is_err());
    }

    /// The cut must not compound: a leading run of windows that select nothing, and then
    /// windows of equal weight, has to come back as the number of bands asked for, evenly
    /// filled. The greedy walk this replaced returned 36 bands for 63 here, one of them
    /// holding a third of the library.
    #[test]
    fn empty_leading_windows_do_not_swallow_the_plan() {
        // 14 windows below the library's first precursor, then 100 windows over it.
        let mut windows: Vec<(f64, f64)> = (0..14)
            .map(|i| (100.0 + i as f64, 101.0 + i as f64))
            .collect();
        windows.extend((0..100).map(|i| (400.0 + i as f64, 401.0 + i as f64)));
        let stats: Vec<RowGroupStats> = (0..100)
            .map(|i| RowGroupStats {
                rows: 1_000_000,
                min: Some(400.0 + i as f64),
                max: Some(401.0 + i as f64),
            })
            .collect();
        let p = plan(&windows, &stats, 25).expect("plans");
        assert_eq!(p.bands.len(), 25, "every band asked for");
        let est: Vec<f64> = p.bands.iter().map(|b| b.est_precursors).collect();
        let (lo, hi) = (
            est.iter().cloned().fold(f64::MAX, f64::min),
            est.iter().cloned().fold(0.0, f64::max),
        );
        assert!(
            hi <= 3.0 * lo.max(1.0),
            "bands within 3x of each other, got {lo} to {hi}"
        );
        assert_eq!(
            p.bands.iter().map(|b| b.windows.len()).sum::<usize>(),
            windows.len(),
            "every window placed exactly once"
        );
    }

    #[test]
    fn run_level_cal_keeps_the_ungrouped_keys_and_summarises_the_bands() {
        let dir = std::env::temp_dir().join(format!("mumdia_groups_cal_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cals = Vec::new();
        for (i, (n, w, status, resid)) in [
            (100u64, 20.0, "loess", 2.0),
            (300u64, 40.0, "loess", 4.0),
            (0u64, f64::NAN, "unbounded", f64::NAN),
        ]
        .iter()
        .enumerate()
        {
            let p = dir
                .join(format!("cal{i}.json"))
                .to_str()
                .unwrap()
                .to_string();
            let w_val = if w.is_finite() { json!(w) } else { Value::Null };
            let r_val = if resid.is_finite() {
                json!(resid)
            } else {
                Value::Null
            };
            mumdia_io::json::write_json(
                &p,
                &json!({"method": "loess", "n_train": n, "w_rt": w_val,
                        "calibration_status": status, "rt_residual_abs_median_s": r_val,
                        "w_rt_sizing": "in_sample"}),
            )
            .unwrap();
            cals.push((i, p));
        }
        let out_g = dir.join("cal_g.json").to_str().unwrap().to_string();
        summarise_cal(&cals[..2], &out_g).unwrap();
        let v: Value = mumdia_io::json::read_json(&out_g).unwrap();
        assert_eq!(
            v["n_train"],
            json!(100),
            "global: the first band's record is the fit"
        );
        assert_eq!(v["groups_calibration"], json!("global"));
        assert_eq!(v["groups"].as_array().unwrap().len(), 2);
        assert_eq!(v["window_groups"], json!(2));
        assert_eq!(v["w_rt_sizing"], json!("in_sample"));
    }

    #[test]
    fn the_band_queue_returns_item_order_and_never_exceeds_the_bound() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..23).collect();
        // Longest first on a cost that is not the index order.
        let cost: Vec<f64> = items.iter().map(|&i| ((i * 7) % 11) as f64).collect();
        let order = longest_first(&cost);
        assert_eq!(order.len(), items.len());
        assert!(order.windows(2).all(|w| cost[w[0]] >= cost[w[1]]));
        for par in [1usize, 2, 3, 8, 40] {
            let live = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            // (dispatch rank, item), as the queue handed them out. The rank is recorded by
            // the queue itself, so this does not depend on when a worker thread gets to
            // run the item it took (a check on the START order did, and could fail on a
            // loaded runner where one worker is preempted between taking and starting).
            let taken = std::sync::Mutex::new(Vec::new());
            let out = super::run_bounded_ranked(&items, par, &order, |k, &i| {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                taken.lock().unwrap().push((k, i));
                std::thread::sleep(std::time::Duration::from_millis(1 + (i % 3) as u64));
                live.fetch_sub(1, Ordering::SeqCst);
                Ok(i * 10)
            })
            .unwrap();
            assert_eq!(
                out,
                items.iter().map(|i| i * 10).collect::<Vec<_>>(),
                "par {par}: results come back in item order"
            );
            assert!(peak.load(Ordering::SeqCst) <= par.max(1), "par {par}");
            let mut taken = taken.into_inner().unwrap();
            if par <= 1 {
                let seq: Vec<usize> = taken.iter().map(|&(_, i)| i).collect();
                assert_eq!(seq, items, "one at a time runs in item order");
            } else {
                // Every rank was taken exactly once, and rank k was item order[k]: the
                // queue dispatches in the order it was given.
                taken.sort_unstable();
                let ranks: Vec<usize> = taken.iter().map(|&(k, _)| k).collect();
                assert_eq!(ranks, (0..items.len()).collect::<Vec<_>>(), "par {par}");
                let seq: Vec<usize> = taken.iter().map(|&(_, i)| i).collect();
                assert_eq!(seq, order, "par {par}: items are taken in dispatch order");
            }
        }
    }

    #[test]
    fn a_panicking_band_stops_the_queue() {
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..60).collect();
        let order: Vec<usize> = (0..60).collect();
        let ran = AtomicUsize::new(0);
        let panicking = AtomicBool::new(false);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_bounded(&items, 3, &order, |&i| {
                ran.fetch_add(1, Ordering::SeqCst);
                if i == 4 {
                    panicking.store(true, Ordering::SeqCst);
                    panic!("band {i} panicked");
                }
                if i > 4 {
                    // Item 4 is taken before any later item, so this cannot wait forever.
                    // Holding the later items until well after the panic makes the check
                    // below independent of how fast the machine is. `panicking` is set
                    // before the panic hook runs, the queue's stop flag only when the unwind
                    // reaches the worker, so the hold must outlast the hook: 30 ms did not
                    // on a Windows CI runner, where all 60 items ran.
                    let t0 = std::time::Instant::now();
                    while !panicking.load(Ordering::SeqCst) && t0.elapsed().as_secs() < 10 {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2000));
                }
                Ok(i)
            })
        }));
        assert!(caught.is_err(), "the panic resumes from the queue");
        // Items 0..=4 and the one or two items each other worker held when item 4 unwound.
        // Without the stop flag all 60 run.
        let n = ran.load(Ordering::SeqCst);
        assert!(n < 30, "{n} items ran after a panic in item 4");
    }

    #[test]
    fn a_failing_band_stops_the_queue_and_reports_the_lowest_failed_band() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let items: Vec<usize> = (0..50).collect();
        let order: Vec<usize> = (0..50).collect();
        let ran = AtomicUsize::new(0);
        let failing = AtomicBool::new(false);
        let err = run_bounded(&items, 4, &order, |&i| {
            ran.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            if i == 5 || i == 7 {
                failing.store(true, Ordering::SeqCst);
                anyhow::bail!("band {i} failed")
            }
            if i > 7 {
                // Item 5 is taken before any later item, so this cannot wait forever. Without
                // the hold, a worker descheduled while holding item 5 let the other three run
                // all 50 items before the failure was stored (seen on a loaded Windows host).
                let t0 = std::time::Instant::now();
                while !failing.load(Ordering::SeqCst) && t0.elapsed().as_secs() < 10 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Ok(i)
        })
        .unwrap_err()
        .to_string();
        assert_eq!(err, "band 5 failed");
        assert!(
            ran.load(Ordering::SeqCst) < items.len(),
            "no band starts after one has failed"
        );
        // Sequential: the first failure in item order, and nothing after it runs.
        let ran = AtomicUsize::new(0);
        let err = run_bounded(&items, 1, &order, |&i| {
            ran.fetch_add(1, Ordering::SeqCst);
            if i == 3 {
                anyhow::bail!("band {i} failed")
            }
            Ok(i)
        })
        .unwrap_err()
        .to_string();
        assert_eq!(err, "band 3 failed");
        assert_eq!(ran.load(Ordering::SeqCst), 4);
        // Nothing to do is not an error.
        let none: Vec<usize> = Vec::new();
        assert!(run_bounded(&none, 4, &[], |&i| Ok(i)).unwrap().is_empty());
    }

    #[test]
    fn a_cost_weighted_plan_moves_the_cut_toward_the_expensive_windows() {
        // Uniform precursors over ten windows; the first three windows carry ten times the
        // peaks of the others, so balancing cost puts fewer windows in the first band.
        let windows = contiguous_windows(400.0, 10.0, 10);
        let stats = uniform_stats(400.0, 500.0, 20, 1000);
        let by_prec = plan(&windows, &stats, 2).unwrap();
        assert_eq!(by_prec.bands[0].windows, vec![0, 1, 2, 3, 4]);
        let cost =
            |lo: f64, hi: f64| est_precursors(&stats, lo, hi) * if lo < 430.0 { 10.0 } else { 1.0 };
        let by_cost = plan_weighted(&windows, &stats, 2, Some(&cost)).unwrap();
        assert_eq!(by_cost.bands.len(), 2);
        assert_eq!(by_cost.bands[0].windows, vec![0, 1]);
        assert_eq!(by_cost.bands[1].windows, (2..10).collect::<Vec<_>>());
        // The bands still report precursors, not cost.
        assert!((by_cost.bands[0].est_precursors - 4_000.0).abs() < 1.0);
        // A weight that is zero everywhere is no information: the precursor plan.
        let zero = |_: f64, _: f64| 0.0;
        assert_eq!(
            plan_weighted(&windows, &stats, 2, Some(&zero)).unwrap(),
            by_prec
        );
        assert_eq!(plan_weighted(&windows, &stats, 2, None).unwrap(), by_prec);
        // So is a set with one weight that is not a finite number at or above zero: it
        // made the running total, and every cut taken against it, meaningless.
        for bad in [f64::NAN, f64::INFINITY, -5.0] {
            let one_bad = move |lo: f64, _: f64| if lo < 410.0 { bad } else { 3.0 };
            assert_eq!(
                plan_weighted(&windows, &stats, 2, Some(&one_bad)).unwrap(),
                by_prec,
                "weight {bad}"
            );
        }
    }

    #[test]
    fn a_run_reusing_shared_bands_gets_the_plan_that_built_them() {
        // Run 1 plans on its own MS2 cost; run 2's peak density differs, so re-planning would
        // cut elsewhere (the HYE Astral case: window 125 moved between bands 9 and 10). A run
        // that reuses run 1's band files must search run 1's bands, whatever its own weights.
        let windows = contiguous_windows(400.0, 10.0, 10);
        let stats = uniform_stats(400.0, 500.0, 20, 1000);
        let cost1 =
            |lo: f64, hi: f64| est_precursors(&stats, lo, hi) * if lo < 430.0 { 10.0 } else { 1.0 };
        let cost2 =
            |lo: f64, hi: f64| est_precursors(&stats, lo, hi) * if lo < 460.0 { 10.0 } else { 1.0 };
        let run1 = plan_weighted(&windows, &stats, 2, Some(&cost1)).unwrap();
        let run2_replanned = plan_weighted(&windows, &stats, 2, Some(&cost2)).unwrap();
        assert_ne!(run1.bands[0].windows, run2_replanned.bands[0].windows);

        // What run 2 reads back from run 1's plan.json is run 1's plan exactly, even with its
        // windows handed over in a different order.
        let written = serde_json::to_string(&plan_json(&run1)).unwrap();
        let value: Value = serde_json::from_str(&written).unwrap();
        let mut shuffled = windows.clone();
        shuffled.reverse();
        assert_eq!(plan_from_json(&value, &shuffled).unwrap(), run1);
    }

    #[test]
    fn a_shared_plan_round_trips_f32_window_bounds_through_the_json_files() {
        // The real failure: HYE Astral window bounds are f32 values widened to f64, such as
        // 432.44696044921875, and serde_json's default parser read that back from plan.json
        // one ulp off (432.4469604492187). Go through write_json/read_json, the path the
        // engine takes, with bounds of that kind.
        let bounds: Vec<f64> = vec![
            380.4232482910156,
            408.43505859375,
            432.44696044921875,
            454.45599365234375,
            478.4669494628906,
            502.47784423828125,
            526.48876953125,
            550.4996337890625,
            576.511474609375,
        ];
        // Every bound is an f32 widened to f64, as the converted isolation windows are.
        assert!(bounds.iter().all(|&b| (b as f32) as f64 == b));
        assert_eq!(
            bounds[2], 432.44696044921875,
            "the bound that failed on HYE"
        );
        let windows: Vec<(f64, f64)> = bounds.windows(2).map(|w| (w[0], w[1])).collect();
        // Bands cut so that the failing bound starts one of them.
        let band = |index: usize, w: std::ops::Range<usize>, est: f64| Band {
            index,
            mz_lo: windows[w.start].0,
            mz_hi: windows[w.end - 1].1,
            windows: w.collect(),
            est_precursors: est,
        };
        let original = Plan {
            bands: vec![
                band(0, 0..2, 15_032.029_514_990_48),
                band(1, 2..5, 14_625.944_340_894_668),
                band(2, 5..8, 10_156.894_432_106_6),
            ],
            windows: windows.clone(),
            est_unselectable: 185.131_712_008_253_1,
            est_duplicated: 0.0,
        };
        assert_eq!(original.bands[1].mz_lo, 432.44696044921875);
        let dir = std::env::temp_dir().join(format!("mumdia_plan_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plan.json");
        let path = path.to_str().unwrap();
        mumdia_io::json::write_json(path, &plan_json(&original)).unwrap();
        let value: Value = mumdia_io::json::read_json(path).unwrap();
        let back = plan_from_json(&value, &windows).unwrap();
        // What the band files depend on comes back bit for bit: the windows, each band's
        // window run and its m/z bounds. The estimates are advisory (logging, the cost order
        // of the band queue) and may come back one ulp off through the same parser.
        assert_eq!(back.windows, original.windows);
        assert_eq!(back.bands.len(), original.bands.len());
        for (x, y) in back.bands.iter().zip(&original.bands) {
            assert_eq!((x.index, &x.windows), (y.index, &y.windows));
            assert_eq!(
                x.mz_lo.to_bits(),
                y.mz_lo.to_bits(),
                "band {} mz_lo",
                y.index
            );
            assert_eq!(
                x.mz_hi.to_bits(),
                y.mz_hi.to_bits(),
                "band {} mz_hi",
                y.index
            );
            assert!((x.est_precursors - y.est_precursors).abs() <= 1e-9 * y.est_precursors.abs());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_shared_plan_that_does_not_fit_this_runs_windows_is_refused() {
        let windows = contiguous_windows(400.0, 10.0, 10);
        let stats = uniform_stats(400.0, 500.0, 20, 1000);
        let value = plan_json(&plan(&windows, &stats, 2).unwrap());

        // One window narrower: the band bounds no longer match.
        let mut moved = windows.clone();
        moved[4].1 = 449.0;
        let err = plan_from_json(&value, &moved).unwrap_err().to_string();
        assert!(err.contains("spans m/z"), "{err}");

        // Fewer windows: the plan names windows this run does not have.
        let err = plan_from_json(&value, &windows[..8])
            .unwrap_err()
            .to_string();
        assert!(err.contains("this run has 8 windows"), "{err}");

        // More windows: the plan leaves some uncovered.
        let more = contiguous_windows(400.0, 10.0, 11);
        let err = plan_from_json(&value, &more).unwrap_err().to_string();
        assert!(err.contains("covers 10 windows"), "{err}");

        // A band that skips a window.
        let mut gap = value.clone();
        gap["bands"][1]["windows"] = json!([6, 7, 8, 9]);
        let err = plan_from_json(&gap, &windows).unwrap_err().to_string();
        assert!(err.contains("does not continue the window order"), "{err}");
    }

    #[test]
    fn window_cost_is_precursors_times_peaks() {
        let windows = contiguous_windows(400.0, 10.0, 3);
        let stats = uniform_stats(400.0, 430.0, 3, 100);
        let mut peaks = BTreeMap::new();
        peaks.insert((400.0f64.to_bits(), 410.0f64.to_bits()), 5u64);
        peaks.insert((420.0f64.to_bits(), 430.0f64.to_bits()), 2u64);
        let c = window_costs(&windows, &stats, &peaks);
        assert_eq!(c.len(), 3);
        assert!((c[0] - 500.0).abs() < 1e-9);
        assert_eq!(c[1], 0.0, "a window without scans costs nothing");
        assert!((c[2] - 200.0).abs() < 1e-9);
    }
}
