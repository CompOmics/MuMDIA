//! Extended feature family: interference.
//!
//! Detect co-isolated chimeric contamination via shared-profile residuals,
//! iterative interference removal (remove_ifs), tight/wide window contrast, and
//! rank decomposition of the fragment x time matrix. The central quantity is the
//! least-squares scale `r_f = <x_f, R> / <R, R>` that projects each fragment
//! trace onto the reference elution profile `R = e.ref_profile`.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in
//! the same order. Every value is finite (NaN/Inf replaced by 0.0) and all
//! degenerate cases (K = 0 fragments, T < 2 time points, empty windows) return
//! 0.0. Correlation/cosine are delegated to `crate::stats`; profile helpers to
//! the parent `features` module.
use crate::stats::fin;
use std::borrow::Cow;

use super::Evidence;
use crate::stats::{cosine, loo_ref_corr, pearson_vs, Centered, LooRef};

pub const NAMES: &[&str] = &[
    "explained_variance_ref",
    "profile_residual_fraction",
    "n_interfered_fragments",
    "corrected_vs_raw_cos",
    "corrected_vs_raw_ratio",
    "ifs_removed_count",
    "ifs_removed_intensity_frac",
    "ifs_corr_gain",
    "ifs_retained_frac",
    "matched_frac_after_ifs",
    "peak_to_full_area_ratio_profile",
    "peak_to_full_area_ratio_frag_mean",
    "peak_to_full_area_ratio_weighted",
    "out_of_peak_intensity_frac",
    "profile_corr_full_vs_peak_delta",
    "frac_frag_ref_corr_below_0_5",
    "explained_apex_intensity_frac",
    "apex_purity",
    "interference_apex_residual_fraction",
    "dominant_frag_ref_corr",
    "explained_variance_ratio",
    "second_component_fraction",
    "profile_second_peak_ratio",
    "n_competing_peaks_in_window",
    "matched_pred_intensity_fraction",
    "top_pred_frag_matched",
];

// Ref-corr thresholds used across features.
const COHERENT_THR: f64 = 0.7;
const IFS_MIN_CORR: f64 = 0.6;

pub fn values(e: &Evidence) -> Vec<f64> {
    let k = e.pred.len();
    let tp = e.ref_profile.len();
    let tf = e.axis_full.len();
    let r = &e.ref_profile;
    let ssr = ss(r);
    let r_apex = if e.apex_idx < r.len() {
        r[e.apex_idx]
    } else {
        0.0
    };

    // Per-fragment least-squares scale onto R.
    let mut rf = vec![0.0f64; k];
    if ssr > 0.0 {
        for (f, scale) in rf.iter_mut().enumerate().take(k) {
            if f < e.traces.len() {
                *scale = dot(&e.traces[f], r) / ssr;
            }
        }
    }

    // Reference profile over the full extraction window (pred-weighted sum), built once
    // in the Evidence build (`PeakTraces::new`, handed on by `evidence_from`) rather than
    // here and again in `coelution`; the inline loop this
    // replaces is reproduced term for term by `super::weighted_reference_full`.
    //
    // `full_apex` below is a position on `axis_full` and indexes this profile, which the
    // inline build made `tf` long by construction. A `debug_assert` would not hold that
    // in a release build: `Evidence` is `pub` with `pub` fields, `evidence_from` is only
    // today's sole production constructor, and a shorter profile degrades SILENTLY here --
    // `sum_full_profile` becomes 0, the `rfull.len() >= 2` and `>= 3` guards below skip
    // `peak_bounds` and the second-peak scan, and `pearson` correlates over the shorter
    // overlap. So the length is checked and the profile rebuilt rather than trusted; on
    // the one constructor the check is a comparison and the rebuild never runs.
    let rfull_owned: Cow<[f64]> = if e.ref_profile_full.len() == tf {
        Cow::Borrowed(&e.ref_profile_full)
    } else {
        Cow::Owned(super::weighted_reference_full(&e.traces_full, &e.pred, tf))
    };
    let rfull: &[f64] = &rfull_owned;

    // Matched fragment set (observed apex intensity present, trace available).
    let matched: Vec<usize> = (0..k)
        .filter(|&f| f < e.obs_apex.len() && e.obs_apex[f] > 0.0 && f < e.traces.len())
        .collect();

    // pearson(trace_f, R) for every fragment, computed ONCE. Features 15, 16, 17 and 18
    // each asked for this same (trace, reference) pair in their own loop, so the identical
    // correlation was recomputed four times per fragment per PSM. Hoisting is exactly
    // value-preserving: `pearson` is pure, and the guards below mean the `0.0` filler for
    // an absent trace is never read (features 15-17 iterate `matched`, which already
    // requires `f < e.traces.len()`, and feature 18 keeps its own bounds check).
    //
    // `r` is centred once for all of them (`pearson_vs` is `pearson` bit for bit).
    // With the PSM's shared statistics (`super::PairStats`) the values are read, not
    // recomputed: they come from the same `pearson_vs` calls on the same traces.
    let stats = e
        .pair_stats
        .as_ref()
        .filter(|s| e.traces.len() == k && s.fits(k, tp));
    // Centred on first use: with the shared statistics the fallbacks below seldom run.
    let r_c = std::cell::LazyCell::new(|| Centered::new(r));
    let corr_ref: Vec<f64> = match stats {
        Some(s) => s.ref_corr().to_vec(),
        None => (0..k)
            .map(|f| {
                if f < e.traces.len() {
                    pearson_vs(&e.traces[f], r, &r_c)
                } else {
                    0.0
                }
            })
            .collect(),
    };

    // ---- 1. explained_variance_ref ----
    let mut num1 = 0.0;
    let mut den1 = 0.0;
    for (&scale, x) in rf.iter().zip(e.traces.iter()).take(k) {
        let n = x.len().min(tp);
        for t in 0..n {
            let resid = x[t] - scale * r[t];
            num1 += resid * resid;
            den1 += x[t] * x[t];
        }
    }
    let explained_variance_ref = if den1 > 0.0 { 1.0 - num1 / den1 } else { 0.0 };

    // ---- 2. profile_residual_fraction ----
    let mut acc2 = 0.0;
    let mut cnt2 = 0usize;
    for (&scale, x) in rf.iter().zip(e.traces.iter()).take(k) {
        let sx = ss(x);
        if sx > 0.0 {
            let n = x.len().min(tp);
            let mut resid = 0.0;
            for t in 0..n {
                let d = x[t] - scale * r[t];
                resid += d * d;
            }
            acc2 += resid / sx;
            cnt2 += 1;
        }
    }
    let profile_residual_fraction = if cnt2 > 0 { acc2 / cnt2 as f64 } else { 0.0 };

    // ---- 3. n_interfered_fragments ----
    let mut n_interfered = 0.0;
    for (f, &scale) in rf.iter().enumerate().take(k) {
        let a = if f < e.obs_apex.len() {
            e.obs_apex[f]
        } else {
            0.0
        };
        if a > 2.0 * scale * r_apex {
            n_interfered += 1.0;
        }
    }

    // ---- 4. corrected_vs_raw_cos ----
    let corrected_vs_raw_cos = cosine(&rf, &e.pred) - cosine(&e.obs_apex, &e.pred);

    // ---- 5. corrected_vs_raw_ratio ----
    let mut num5 = 0.0;
    let mut den5 = 0.0;
    for (f, &scale) in rf.iter().enumerate().take(k) {
        let a = if f < e.obs_apex.len() {
            e.obs_apex[f]
        } else {
            0.0
        };
        let cap = (1.5 * scale * r_apex).max(0.0);
        num5 += a.min(cap);
        den5 += a;
    }
    let corrected_vs_raw_ratio = if den5 > 0.0 { num5 / den5 } else { 0.0 };

    // ---- 6-10. remove_ifs iterative prune ----
    let (s_set, removed, ifs_corr_gain) = ifs_prune(e, &matched, tp);
    let ifs_removed_count = removed.len() as f64;

    let matched_int_sum: f64 = matched.iter().map(|&f| e.obs_apex[f]).sum();
    let removed_int_sum: f64 = removed.iter().map(|&f| e.obs_apex[f]).sum();
    let ifs_removed_intensity_frac = if matched_int_sum > 0.0 {
        removed_int_sum / matched_int_sum
    } else {
        0.0
    };

    let ifs_retained_frac = if !matched.is_empty() {
        s_set.len() as f64 / matched.len() as f64
    } else {
        0.0
    };

    let n_pred = if e.n_predicted > 0 {
        e.n_predicted as f64
    } else {
        k as f64
    };
    let matched_frac_after_ifs = if n_pred > 0.0 {
        s_set.len() as f64 / n_pred
    } else {
        0.0
    };

    // ---- 11-14. peak vs full window area ratios ----
    let sum_peak_profile: f64 = r.iter().sum();
    let sum_full_profile: f64 = rfull.iter().sum();
    let peak_to_full_area_ratio_profile = if sum_full_profile > 0.0 {
        sum_peak_profile / sum_full_profile
    } else {
        0.0
    };
    let out_of_peak_intensity_frac = if sum_full_profile > 0.0 {
        1.0 - peak_to_full_area_ratio_profile
    } else {
        0.0
    };

    let mut acc_fm = 0.0;
    let mut cnt_fm = 0usize;
    let mut acc_w = 0.0;
    let mut wsum = 0.0;
    for f in 0..k {
        if f >= e.traces.len() || f >= e.traces_full.len() {
            continue;
        }
        let sp: f64 = e.traces[f].iter().sum();
        let sf: f64 = e.traces_full[f].iter().sum();
        if sf > 0.0 {
            let ratio = sp / sf;
            acc_fm += ratio;
            cnt_fm += 1;
            let w = e.pred[f];
            acc_w += w * ratio;
            wsum += w;
        }
    }
    let peak_to_full_area_ratio_frag_mean = if cnt_fm > 0 {
        acc_fm / cnt_fm as f64
    } else {
        0.0
    };
    let peak_to_full_area_ratio_weighted = if wsum > 0.0 { acc_w / wsum } else { 0.0 };

    // ---- 15. profile_corr_full_vs_peak_delta ----
    let mut sp_corr = 0.0;
    let mut sf_corr = 0.0;
    let mut c_corr = 0usize;
    // The shared full-window correlations are of `ref_profile_full` itself, so they
    // answer only when `rfull` is that profile rather than a rebuild.
    let full_stats = matches!(rfull_owned, Cow::Borrowed(_))
        .then(|| stats.and_then(|s| s.ref_corr_full()))
        .flatten();
    let rfull_c = Centered::new(rfull);
    for &f in &matched {
        sp_corr += corr_ref[f];
        let full_corr = if f < e.traces_full.len() {
            match full_stats {
                Some(v) => v[f],
                None => pearson_vs(&e.traces_full[f], rfull, &rfull_c),
            }
        } else {
            0.0
        };
        sf_corr += full_corr;
        c_corr += 1;
    }
    let profile_corr_full_vs_peak_delta = if c_corr > 0 {
        (sp_corr - sf_corr) / c_corr as f64
    } else {
        0.0
    };

    // ---- 16. frac_frag_ref_corr_below_0_5 ----
    let mut below = 0.0;
    for &f in &matched {
        if corr_ref[f] < 0.5 {
            below += 1.0;
        }
    }
    let frac_frag_ref_corr_below_0_5 = if !matched.is_empty() {
        below / matched.len() as f64
    } else {
        0.0
    };

    // ---- 17. explained_apex_intensity_frac ----
    let mut num17 = 0.0;
    let mut den17 = 0.0;
    for &f in &matched {
        let a = e.obs_apex[f];
        den17 += a;
        if corr_ref[f] >= COHERENT_THR {
            num17 += a;
        }
    }
    let explained_apex_intensity_frac = if den17 > 0.0 { num17 / den17 } else { 0.0 };

    // ---- 18. apex_purity ----
    let mut num18 = 0.0;
    let mut den18 = 0.0;
    for (trace, &corr) in e.traces.iter().zip(corr_ref.iter()).take(k) {
        let v = if e.apex_idx < trace.len() {
            trace[e.apex_idx]
        } else {
            0.0
        };
        den18 += v;
        if corr >= COHERENT_THR {
            num18 += v;
        }
    }
    let apex_purity = if den18 > 0.0 { num18 / den18 } else { 0.0 };

    // ---- 19. interference_apex_residual_fraction ----
    let mut num19 = 0.0;
    let mut den19 = 0.0;
    for (f, &scale) in rf.iter().enumerate().take(k) {
        if f >= e.traces.len() {
            continue;
        }
        let xa = if e.apex_idx < e.traces[f].len() {
            e.traces[f][e.apex_idx]
        } else {
            0.0
        };
        num19 += (xa - scale * r_apex).max(0.0);
        den19 += xa;
    }
    let interference_apex_residual_fraction = if den19 > 0.0 { num19 / den19 } else { 0.0 };

    // ---- 20. dominant_frag_ref_corr ----
    let mut best = 0usize;
    let mut best_pred = f64::NEG_INFINITY;
    for f in 0..k {
        if e.pred[f] > best_pred {
            best_pred = e.pred[f];
            best = f;
        }
    }
    let dominant_frag_ref_corr = if k > 0 && best < e.traces.len() {
        let all: Vec<usize> = (0..k).filter(|&g| g < e.traces.len()).collect();
        loo_corr(e, &all, best, tp)
    } else {
        0.0
    };

    // ---- 21-22. rank decomposition of matched fragment x time matrix ----
    let m = matched.len();
    let (mut explained_variance_ratio, mut second_component_fraction) = (0.0, 0.0);
    if m >= 1 {
        // Gram matrix G = X X^T over matched fragment peak traces (m x m), row-major in
        // one buffer: `g[i * m + j]`. One allocation instead of m.
        let mut g = vec![0.0f64; m * m];
        for i in 0..m {
            for j in i..m {
                let d = dot(&e.traces[matched[i]], &e.traces[matched[j]]);
                g[i * m + j] = d;
                g[j * m + i] = d;
            }
        }
        let mut trace = 0.0;
        for i in 0..m {
            trace += g[i * m + i];
        }
        if trace > 0.0 {
            let (lam1, v1) = power_top(&g, m);
            explained_variance_ratio = (lam1 / trace).clamp(0.0, 1.0);
            // Deflate and extract the second eigenvalue.
            for i in 0..m {
                for j in 0..m {
                    g[i * m + j] -= lam1 * v1[i] * v1[j];
                }
            }
            let (lam2, _) = power_top_from(&g, m, deflation_seed(&v1));
            second_component_fraction = (lam2.max(0.0) / trace).clamp(0.0, 1.0);
        }
    }

    // ---- 23-24. competing peaks on the full-window reference profile ----
    let full_apex = if tf > 0 {
        let mut bi = 0usize;
        let mut bd = f64::INFINITY;
        for i in 0..tf {
            let d = (e.axis_full[i] - e.apex_rt).abs();
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        bi
    } else {
        0
    };
    let max_peak = r.iter().cloned().fold(0.0f64, f64::max);
    let (lo, hi) = if rfull.len() >= 2 {
        super::peak_bounds(rfull, full_apex, 0.5, 0)
    } else {
        (0, 0)
    };
    let mut second_peak = 0.0;
    let mut n_competing = 0.0;
    if rfull.len() >= 3 {
        let thr = 0.3 * max_peak;
        let w = 3isize;
        for i in 1..rfull.len() - 1 {
            let is_max = rfull[i] > rfull[i - 1] && rfull[i] >= rfull[i + 1];
            if !is_max {
                continue;
            }
            if (i < lo || i > hi) && rfull[i] > second_peak {
                second_peak = rfull[i];
            }
            if rfull[i] > thr && (i as isize - full_apex as isize).abs() >= w {
                n_competing += 1.0;
            }
        }
    }
    let profile_second_peak_ratio = if max_peak > 0.0 {
        second_peak / max_peak
    } else {
        0.0
    };
    let n_competing_peaks_in_window = n_competing;

    // ---- 25. matched_pred_intensity_fraction ----
    let tot_pred: f64 = e.pred.iter().sum();
    let seen_pred: f64 = matched.iter().map(|&f| e.pred[f]).sum();
    let matched_pred_intensity_fraction = if tot_pred > 0.0 {
        seen_pred / tot_pred
    } else {
        0.0
    };

    // ---- 26. top_pred_frag_matched ----
    let top_pred_frag_matched = if k > 0 && best < e.obs_apex.len() && e.obs_apex[best] > 0.0 {
        1.0
    } else {
        0.0
    };

    let out = vec![
        explained_variance_ref,
        profile_residual_fraction,
        n_interfered,
        corrected_vs_raw_cos,
        corrected_vs_raw_ratio,
        ifs_removed_count,
        ifs_removed_intensity_frac,
        ifs_corr_gain,
        ifs_retained_frac,
        matched_frac_after_ifs,
        peak_to_full_area_ratio_profile,
        peak_to_full_area_ratio_frag_mean,
        peak_to_full_area_ratio_weighted,
        out_of_peak_intensity_frac,
        profile_corr_full_vs_peak_delta,
        frac_frag_ref_corr_below_0_5,
        explained_apex_intensity_frac,
        apex_purity,
        interference_apex_residual_fraction,
        dominant_frag_ref_corr,
        explained_variance_ratio,
        second_component_fraction,
        profile_second_peak_ratio,
        n_competing_peaks_in_window,
        matched_pred_intensity_fraction,
        top_pred_frag_matched,
    ];
    debug_assert_eq!(out.len(), NAMES.len());
    out.into_iter().map(fin).collect()
}

// ---- private helpers ----

/// Dot product over the shared prefix length.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s = 0.0;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// Sum of squares.
fn ss(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum()
}

/// The remove_ifs prune (features 6-10): drop the member with the lowest leave-one-out
/// reference correlation while it is below [`IFS_MIN_CORR`] and more than three remain.
/// Returns the kept set, the removed members in removal order, and the gain in mean
/// leave-one-out correlation, `mean_loo(kept) - mean_loo(matched)`.
///
/// Each round computes `loo_corr` for every member of the current set, in set order, which
/// is exactly the term list `mean_loo` sums for that set. The first round's set is
/// `matched` and the round that stops on the threshold sees the final set, so both means
/// are taken from those values ([`mean_of_loo`]) rather than computed again; `mean_loo` runs
/// only for a set no round scored.
pub(super) fn ifs_prune(
    e: &Evidence,
    matched: &[usize],
    tp: usize,
) -> (Vec<usize>, Vec<usize>, f64) {
    let mut s_set = matched.to_vec();
    let mut removed: Vec<usize> = Vec::new();
    let mut loo_vals: Vec<f64> = Vec::new();
    let mut first_round: Option<f64> = None;
    let mut last_round: Option<f64> = None;
    loop {
        if s_set.len() <= 3 {
            break;
        }
        let mut min_corr = f64::INFINITY;
        let mut min_f = usize::MAX;
        loo_vals.clear();
        for &f in &s_set {
            let c = loo_corr(e, &s_set, f, tp);
            loo_vals.push(c);
            if c < min_corr {
                min_corr = c;
                min_f = f;
            }
        }
        let round_mean = mean_of_loo(&loo_vals);
        first_round.get_or_insert(round_mean);
        if min_f != usize::MAX && min_corr < IFS_MIN_CORR {
            s_set.retain(|&x| x != min_f);
            removed.push(min_f);
        } else {
            last_round = Some(round_mean);
            break;
        }
    }
    let mean_matched = first_round.unwrap_or_else(|| mean_loo(e, matched, tp));
    let mean_kept = match last_round {
        Some(m) => m,
        // No round ran, so nothing was removed and the kept set is `matched`.
        None if removed.is_empty() => mean_matched,
        None => mean_loo(e, &s_set, tp),
    };
    (s_set, removed, mean_kept - mean_matched)
}

/// Leave-one-out reference correlation of fragment `f` against the
/// predicted-intensity-weighted sum of the peak traces of every other fragment in `set`,
/// `tp` points long (the shared kernel, `stats::loo_ref_corr`).
fn loo_corr(e: &Evidence, set: &[usize], f: usize, tp: usize) -> f64 {
    loo_ref_corr(&e.traces, &e.pred, f, LooRef::SumOthers { set, len: tp })
}

/// Mean leave-one-out reference correlation over `set`.
fn mean_loo(e: &Evidence, set: &[usize], tp: usize) -> f64 {
    if set.len() < 2 {
        return 0.0;
    }
    let mut s = 0.0;
    let mut c = 0usize;
    for &f in set {
        if f >= e.traces.len() {
            continue;
        }
        s += loo_corr(e, set, f, tp);
        c += 1;
    }
    if c > 0 {
        s / c as f64
    } else {
        0.0
    }
}

/// [`mean_loo`] of a set from its members' `loo_corr` values, in set order: the same sum
/// in the same order, divided by the same count. Only for sets of at least two members, all
/// with a trace (the prune's sets are subsets of `matched`, which requires one).
fn mean_of_loo(vals: &[f64]) -> f64 {
    debug_assert!(vals.len() >= 2);
    let mut s = 0.0;
    for &v in vals {
        s += v;
    }
    s / vals.len() as f64
}

/// Top eigenvalue and (normalized) eigenvector of a symmetric `m x m` matrix stored
/// row-major in one buffer, via power iteration. Returns (0.0, zeros) for an empty or
/// degenerate matrix.
///
/// The result is the Rayleigh quotient of the 100th iterate, as it always was, but the
/// iteration stops as soon as the 100th iterate is KNOWN. One step is a deterministic
/// function of the current vector, so once a step returns its input bit for bit, every
/// later step returns it too; and once a step returns the vector of two steps before, the
/// sequence alternates between those two for good, and the 100th iterate is whichever of
/// them has its parity. Both tests are exact bit-pattern comparisons, never a tolerance,
/// so the returned pair is the one the full 100 iterations return.
fn power_top(g: &[f64], m: usize) -> (f64, Vec<f64>) {
    power_top_from(g, m, vec![1.0 / (m as f64).sqrt(); m])
}

/// Start vector for the power iteration on a matrix deflated by `v1`: the basis vector `v1`
/// weighs least, with its `v1` component removed. The uniform start of [`power_top`] is
/// (nearly) `v1` itself when the fragments have equal norms, and the deflated matrix maps
/// it to 0 or to rounding noise.
fn deflation_seed(v1: &[f64]) -> Vec<f64> {
    let mut k = 0usize;
    for i in 1..v1.len() {
        if v1[i].abs() < v1[k].abs() {
            k = i;
        }
    }
    let mut seed: Vec<f64> = v1.iter().map(|&x| -v1[k] * x).collect();
    if let Some(s) = seed.get_mut(k) {
        *s += 1.0;
    }
    seed
}

/// [`power_top`] from the start vector `v` (any scale; the first step normalises).
fn power_top_from(g: &[f64], m: usize, mut v: Vec<f64>) -> (f64, Vec<f64>) {
    const ITERATIONS: usize = 100;
    if m == 0 {
        return (0.0, Vec::new());
    }
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    // `prev` is the iterate before `v`, `nv` the one being computed. Three buffers reused
    // across the iterations; `nv` used to be a fresh allocation on every one of them.
    let mut nv = vec![0.0f64; m];
    let mut prev: Vec<f64> = vec![0.0f64; m];
    let mut have_prev = false;
    for t in 1..=ITERATIONS {
        mat_vec(g, m, &v, &mut nv);
        let norm = ss(&nv).sqrt();
        if norm <= 0.0 {
            return (0.0, vec![0.0; m]);
        }
        for x in nv.iter_mut() {
            *x /= norm;
        }
        // nv is iterate t, v is iterate t - 1, prev is iterate t - 2.
        if same(&nv, &v) {
            std::mem::swap(&mut v, &mut nv);
            break;
        }
        if have_prev && same(&nv, &prev) {
            // Period two from here: iterate s is iterate t when s - t is even and
            // iterate t - 1 otherwise.
            if (ITERATIONS - t).is_multiple_of(2) {
                std::mem::swap(&mut v, &mut nv);
            }
            break;
        }
        std::mem::swap(&mut prev, &mut v);
        std::mem::swap(&mut v, &mut nv);
        have_prev = true;
    }
    // Rayleigh quotient: v is unit-norm, so lambda = v^T G v.
    let mut gv = vec![0.0f64; m];
    mat_vec(g, m, &v, &mut gv);
    (dot(&v, &gv), v)
}

/// `out[i] = sum_j g[i * m + j] * v[j]`, each sum accumulated over ascending `j` from
/// `0.0` exactly as a row-by-row loop does, but with `j` outermost so the `m` sums advance
/// side by side instead of as `m` serial chains. The element read is `g[i * m + j]`, not
/// its transpose: after deflation the matrix need not be bitwise symmetric.
fn mat_vec(g: &[f64], m: usize, v: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (j, &vj) in v.iter().enumerate().take(m) {
        for (i, o) in out.iter_mut().enumerate().take(m) {
            *o += g[i * m + j] * vj;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `power_top` exactly as it stood before the early stop and the loop interchange: 100
    /// row-by-row iterations. A transcription kept as the reference.
    #[allow(clippy::needless_range_loop)]
    fn old_power_top(g: &[f64], m: usize) -> (f64, Vec<f64>) {
        if m == 0 {
            return (0.0, Vec::new());
        }
        let mut v = vec![1.0 / (m as f64).sqrt(); m];
        let mut nv = vec![0.0f64; m];
        for _ in 0..100 {
            for i in 0..m {
                let mut s = 0.0;
                for j in 0..m {
                    s += g[i * m + j] * v[j];
                }
                nv[i] = s;
            }
            let norm = ss(&nv).sqrt();
            if norm <= 0.0 {
                return (0.0, vec![0.0; m]);
            }
            for x in nv.iter_mut() {
                *x /= norm;
            }
            std::mem::swap(&mut v, &mut nv);
        }
        let mut gv = vec![0.0f64; m];
        for i in 0..m {
            let mut s = 0.0;
            for j in 0..m {
                s += g[i * m + j] * v[j];
            }
            gv[i] = s;
        }
        (dot(&v, &gv), v)
    }

    #[test]
    fn early_stopped_power_iteration_matches_the_full_hundred_bit_for_bit() {
        // Gram matrices of traces (the production input) and their deflations (not
        // bitwise symmetric): one shared profile (fast convergence), independent noise (a
        // flat spectrum, slow convergence), two interleaved components (a degenerate top
        // eigenvalue), a negated Gram matrix, a zero matrix, and one with a NaN.
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut unit = move || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / (1u64 << 31) as f64
        };
        let bits = |r: &(f64, Vec<f64>)| -> (u64, Vec<u64>) {
            (r.0.to_bits(), r.1.iter().map(|v| v.to_bits()).collect())
        };
        let mut cases = 0usize;
        for m in 0..14usize {
            for kind in 0..6u32 {
                let t = 20usize;
                let traces: Vec<Vec<f64>> = (0..m)
                    .map(|f| {
                        (0..t)
                            .map(|i| match kind {
                                0 => {
                                    (-((i as f64 - 10.0).powi(2)) / 8.0).exp() * (f as f64 + 1.0)
                                        + 0.01 * unit()
                                }
                                1 => unit(),
                                2 => {
                                    if (f + i) % 2 == 0 {
                                        1.0
                                    } else {
                                        0.0
                                    }
                                }
                                _ => unit() * 10.0,
                            })
                            .collect()
                    })
                    .collect();
                let mut g = vec![0.0f64; m * m];
                for i in 0..m {
                    for j in 0..m {
                        g[i * m + j] = dot(&traces[i], &traces[j]);
                    }
                }
                match kind {
                    3 => g.iter_mut().for_each(|v| *v = -*v),
                    4 => g.iter_mut().for_each(|v| *v = 0.0),
                    5 if m > 1 => g[1] = f64::NAN,
                    _ => {}
                }
                let want = old_power_top(&g, m);
                assert_eq!(bits(&power_top(&g, m)), bits(&want), "m {m}, kind {kind}");
                // And the deflated matrix, as `values` builds it.
                let (lam1, v1) = want;
                let mut d = g.clone();
                for i in 0..m {
                    for j in 0..m {
                        d[i * m + j] -= lam1 * v1[i] * v1[j];
                    }
                }
                assert_eq!(
                    bits(&power_top(&d, m)),
                    bits(&old_power_top(&d, m)),
                    "deflated, m {m}, kind {kind}"
                );
                cases += 1;
            }
        }
        assert_eq!(cases, 14 * 6);
    }

    /// Equal-norm orthogonal fragments: every eigenvalue of the Gram matrix is equal, the
    /// uniform start is the first eigenvector, and the second eigenvalue is 1 / m of the
    /// trace (it read 0 from the uniform start).
    #[test]
    fn deflated_second_eigenvalue_of_equal_norm_fragments() {
        for m in [2usize, 4] {
            let mut g = vec![0.0f64; m * m];
            for i in 0..m {
                g[i * m + i] = 3.0;
            }
            let (lam1, v1) = power_top(&g, m);
            assert!((lam1 - 3.0).abs() < 1e-12);
            for i in 0..m {
                for j in 0..m {
                    g[i * m + j] -= lam1 * v1[i] * v1[j];
                }
            }
            assert!(
                power_top(&g, m).0.abs() < 1e-9,
                "the uniform start still finds it"
            );
            let (lam2, v2) = power_top_from(&g, m, deflation_seed(&v1));
            assert!((lam2 - 3.0).abs() < 1e-9, "m {m}: {lam2}");
            assert!(dot(&v1, &v2).abs() < 1e-9);
        }
        // One fragment: nothing is left after deflation.
        let (lam1, v1) = power_top(&[2.0], 1);
        let d = [2.0 - lam1 * v1[0] * v1[0]];
        assert_eq!(power_top_from(&d, 1, deflation_seed(&v1)).0, 0.0);
    }
}
