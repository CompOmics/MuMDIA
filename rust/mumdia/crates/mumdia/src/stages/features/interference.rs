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
use crate::stats::{
    cosine, loo_ref_corr, pearson, pearson_centered_vs_raw, pearson_vs, Centered, LooRef,
};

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
const STACK_LOO_LEN: usize = 128;

fn weighted_reference_full_into(
    traces_full: &[Vec<f64>],
    pred: &[f64],
    t: usize,
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(t, 0.0);
    for (f, x) in traces_full.iter().enumerate().take(pred.len()) {
        let w = pred[f];
        for (dst, v) in out.iter_mut().zip(x.iter()) {
            *dst += w * v;
        }
    }
}

#[cfg(test)]
pub fn values(e: &Evidence) -> Vec<f64> {
    let mut out = vec![0.0; NAMES.len()];
    let mut scratch = super::FamilyScratch::default();
    values_into(e, &mut scratch, &mut out);
    out
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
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
    let rf = &mut scratch.f0;
    rf.clear();
    rf.resize(k, 0.0);
    if ssr > 0.0 {
        for (f, scale) in rf.iter_mut().enumerate().take(k) {
            if f < e.traces.len() {
                *scale = dot(&e.traces[f], r) / ssr;
            }
        }
    }

    // Full-window reference profile: borrow cached profile when length matches tf.
    let is_rfull_borrowed = e.ref_profile_full.len() == tf;
    let rfull: Cow<[f64]> = if is_rfull_borrowed {
        Cow::Borrowed(&e.ref_profile_full)
    } else {
        weighted_reference_full_into(&e.traces_full, &e.pred, tf, &mut scratch.f2);
        Cow::Borrowed(&scratch.f2)
    };

    // Matched fragment set (observed apex intensity present, trace available).
    let matched = &mut scratch.idx0;
    matched.clear();
    for f in 0..k {
        if f < e.obs_apex.len() && e.obs_apex[f] > 0.0 && f < e.traces.len() {
            matched.push(f);
        }
    }

    let stats = e
        .pair_stats
        .as_ref()
        .filter(|s| e.traces.len() == k && s.fits(k, tp));
    let corr_ref: Cow<[f64]> = match stats {
        Some(s) => Cow::Borrowed(s.ref_corr()),
        None => {
            let r_c = Centered::new(r);
            let buf = &mut scratch.f1;
            buf.clear();
            for f in 0..k {
                buf.push(if f < e.traces.len() {
                    pearson_vs(&e.traces[f], r, &r_c)
                } else {
                    0.0
                });
            }
            Cow::Borrowed(&buf[..])
        }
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
    let corrected_vs_raw_cos = cosine(rf, &e.pred) - cosine(&e.obs_apex, &e.pred);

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
    let s_set = &mut scratch.idx1;
    let removed = &mut scratch.idx2;
    let ifs_corr_gain = ifs_prune_with(
        e,
        matched,
        tp,
        s_set,
        removed,
        &mut scratch.f8,
        &mut scratch.f9,
    );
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
    let full_stats = is_rfull_borrowed
        .then(|| stats.and_then(|s| s.ref_corr_full()))
        .flatten();
    let rfull_c: Option<Centered> = if full_stats.is_none() && !matched.is_empty() {
        Some(Centered::new(&rfull))
    } else {
        None
    };
    for &f in matched.iter() {
        sp_corr += corr_ref[f];
        let full_corr = if f < e.traces_full.len() {
            match full_stats {
                Some(v) => v[f],
                None => pearson_vs(
                    &e.traces_full[f],
                    &rfull,
                    rfull_c.as_ref().expect("rfull_c built"),
                ),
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
    for &f in matched.iter() {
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
    for &f in matched.iter() {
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

    // ---- 20. dominant_frag_ref_corr (reusing dead `s_set` buffer as `all`) ----
    let mut best = 0usize;
    let mut best_pred = f64::NEG_INFINITY;
    for f in 0..k {
        if e.pred[f] > best_pred {
            best_pred = e.pred[f];
            best = f;
        }
    }
    let dominant_frag_ref_corr = if k > 0 && best < e.traces.len() {
        let all = s_set;
        all.clear();
        for g in 0..k {
            if g < e.traces.len() {
                all.push(g);
            }
        }
        loo_corr(e, all, best, tp)
    } else {
        0.0
    };

    // ---- 21-22. rank decomposition of matched fragment x time matrix ----
    let m = matched.len();
    let (mut explained_variance_ratio, mut second_component_fraction) = (0.0, 0.0);
    if m >= 1 {
        let g = &mut scratch.f3;
        g.clear();
        g.resize(m * m, 0.0);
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
            let v1 = &mut scratch.f4;
            let nv = &mut scratch.f5;
            let prev = &mut scratch.f6;
            let gv = &mut scratch.f7;
            let lam1 = power_top_into(g, m, v1, nv, prev, gv);
            explained_variance_ratio = (lam1 / trace).clamp(0.0, 1.0);
            for i in 0..m {
                for j in 0..m {
                    g[i * m + j] -= lam1 * v1[i] * v1[j];
                }
            }
            let lam2 = power_top_into(g, m, v1, nv, prev, gv);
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
        super::peak_bounds(&rfull, full_apex, 0.5, 0)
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

    let vals = [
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
    for (dst, v) in out[..NAMES.len()].iter_mut().zip(vals) {
        *dst = fin(v);
    }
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
#[cfg(test)]
pub(super) fn ifs_prune(
    e: &Evidence,
    matched: &[usize],
    tp: usize,
) -> (Vec<usize>, Vec<usize>, f64) {
    let mut s_set = Vec::new();
    let mut removed = Vec::new();
    let mut prefix_fallback = Vec::new();
    let mut loo_fallback = Vec::new();
    let gain = ifs_prune_with(
        e,
        matched,
        tp,
        &mut s_set,
        &mut removed,
        &mut prefix_fallback,
        &mut loo_fallback,
    );
    (s_set, removed, gain)
}

#[allow(clippy::too_many_arguments)]
fn ifs_prune_with(
    e: &Evidence,
    matched: &[usize],
    tp: usize,
    s_set: &mut Vec<usize>,
    removed: &mut Vec<usize>,
    prefix_fallback: &mut Vec<f64>,
    loo_fallback: &mut Vec<f64>,
) -> f64 {
    s_set.clear();
    s_set.extend_from_slice(matched);
    removed.clear();
    let mut first_round: Option<f64> = None;
    let mut last_round: Option<f64> = None;

    let strictly_increasing = matched.windows(2).all(|w| w[0] < w[1]);
    if matched.len() > 3 && strictly_increasing {
        let pre_c: Vec<Option<Centered>> = matched
            .iter()
            .map(|&f| {
                if f < e.traces.len() && e.traces[f].len() == tp {
                    Some(Centered::new(&e.traces[f]))
                } else {
                    None
                }
            })
            .collect();
        let mut s_pos: Vec<usize> = (0..matched.len()).collect();
        if tp <= STACK_LOO_LEN {
            let mut prefix = [0.0f64; STACK_LOO_LEN];
            let mut loo_buf = [0.0f64; STACK_LOO_LEN];
            ifs_prune_fast_loop(
                e,
                s_set,
                removed,
                &mut s_pos,
                &pre_c,
                &mut prefix[..tp],
                &mut loo_buf[..tp],
                &mut first_round,
                &mut last_round,
            );
        } else {
            prefix_fallback.resize(tp, 0.0);
            loo_fallback.resize(tp, 0.0);
            ifs_prune_fast_loop(
                e,
                s_set,
                removed,
                &mut s_pos,
                &pre_c,
                &mut prefix_fallback[..tp],
                &mut loo_fallback[..tp],
                &mut first_round,
                &mut last_round,
            );
        }
    } else if matched.len() > 3 {
        // Fallback when `matched` is unsorted or contains duplicates.
        loop {
            if s_set.len() <= 3 {
                break;
            }
            let mut min_corr = f64::INFINITY;
            let mut min_f = usize::MAX;
            let mut round_sum = 0.0;
            for &f in s_set.iter() {
                let c = loo_corr(e, s_set, f, tp);
                round_sum += c;
                if c < min_corr {
                    min_corr = c;
                    min_f = f;
                }
            }
            let round_mean = round_sum / s_set.len() as f64;
            first_round.get_or_insert(round_mean);
            if min_f != usize::MAX && min_corr < IFS_MIN_CORR {
                s_set.retain(|&x| x != min_f);
                removed.push(min_f);
            } else {
                last_round = Some(round_mean);
                break;
            }
        }
    }
    let mean_matched = first_round.unwrap_or_else(|| mean_loo(e, matched, tp));
    let mean_kept = match last_round {
        Some(m) => m,
        // No round ran, so nothing was removed and the kept set is `matched`.
        None if removed.is_empty() => mean_matched,
        None => mean_loo(e, s_set, tp),
    };
    mean_kept - mean_matched
}

#[allow(clippy::too_many_arguments)]
fn ifs_prune_fast_loop(
    e: &Evidence,
    s_set: &mut Vec<usize>,
    removed: &mut Vec<usize>,
    s_pos: &mut Vec<usize>,
    pre_c: &[Option<Centered>],
    prefix: &mut [f64],
    loo_buf: &mut [f64],
    first_round: &mut Option<f64>,
    last_round: &mut Option<f64>,
) {
    loop {
        let slen = s_set.len();
        if slen <= 3 {
            break;
        }
        let mut min_corr = f64::INFINITY;
        let mut min_f = usize::MAX;
        let mut min_j = 0usize;
        let mut round_sum = 0.0;
        prefix.fill(0.0);
        for j in 0..slen {
            let f = s_set[j];
            loo_buf.copy_from_slice(prefix);
            for &g in &s_set[(j + 1)..slen] {
                if g >= e.traces.len() {
                    continue;
                }
                let wg = e.pred[g];
                for (a, &v) in loo_buf.iter_mut().zip(e.traces[g].iter()) {
                    *a += wg * v;
                }
            }
            let c = match &pre_c[s_pos[j]] {
                Some(ac) => pearson_centered_vs_raw(ac, loo_buf),
                None => pearson(&e.traces[f], loo_buf),
            };
            round_sum += c;
            if c < min_corr {
                min_corr = c;
                min_f = f;
                min_j = j;
            }
            if f < e.traces.len() {
                let wf = e.pred[f];
                for (p, &v) in prefix.iter_mut().zip(e.traces[f].iter()) {
                    *p += wf * v;
                }
            }
        }
        let round_mean = round_sum / slen as f64;
        first_round.get_or_insert(round_mean);
        if min_f != usize::MAX && min_corr < IFS_MIN_CORR {
            s_set.remove(min_j);
            s_pos.remove(min_j);
            removed.push(min_f);
        } else {
            *last_round = Some(round_mean);
            break;
        }
    }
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

/// Top eigenvalue and (normalized) eigenvector of a symmetric `m x m` matrix stored
/// row-major in one buffer, via power iteration.
#[cfg(test)]
fn power_top(g: &[f64], m: usize) -> (f64, Vec<f64>) {
    let mut v = Vec::new();
    let mut nv = Vec::new();
    let mut prev = Vec::new();
    let mut gv = Vec::new();
    let lam = power_top_into(g, m, &mut v, &mut nv, &mut prev, &mut gv);
    (lam, v)
}

fn power_top_into(
    g: &[f64],
    m: usize,
    v: &mut Vec<f64>,
    nv: &mut Vec<f64>,
    prev: &mut Vec<f64>,
    gv: &mut Vec<f64>,
) -> f64 {
    const ITERATIONS: usize = 100;
    v.clear();
    if m == 0 {
        return 0.0;
    }
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    v.resize(m, 1.0 / (m as f64).sqrt());
    nv.clear();
    nv.resize(m, 0.0f64);
    prev.clear();
    prev.resize(m, 0.0f64);
    let mut have_prev = false;
    for t in 1..=ITERATIONS {
        mat_vec(g, m, v, nv);
        let norm = ss(nv).sqrt();
        if norm <= 0.0 {
            v.fill(0.0);
            return 0.0;
        }
        for x in nv.iter_mut() {
            *x /= norm;
        }
        if same(nv, v) {
            std::mem::swap(v, nv);
            break;
        }
        if have_prev && same(nv, prev) {
            if (ITERATIONS - t).is_multiple_of(2) {
                std::mem::swap(v, nv);
            }
            break;
        }
        std::mem::swap(prev, v);
        std::mem::swap(v, nv);
        have_prev = true;
    }
    gv.clear();
    gv.resize(m, 0.0f64);
    mat_vec(g, m, v, gv);
    dot(v, gv)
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

    fn old_ifs_prune(e: &Evidence, matched: &[usize], tp: usize) -> (Vec<usize>, Vec<usize>, f64) {
        let mut s_set = matched.to_vec();
        let mut removed: Vec<usize> = Vec::new();
        let mut first_round: Option<f64> = None;
        let mut last_round: Option<f64> = None;
        loop {
            if s_set.len() <= 3 {
                break;
            }
            let mut min_corr = f64::INFINITY;
            let mut min_f = usize::MAX;
            let mut round_sum = 0.0;
            for &f in &s_set {
                let c = loo_corr(e, &s_set, f, tp);
                round_sum += c;
                if c < min_corr {
                    min_corr = c;
                    min_f = f;
                }
            }
            let round_mean = round_sum / s_set.len() as f64;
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
            None if removed.is_empty() => mean_matched,
            None => mean_loo(e, &s_set, tp),
        };
        (s_set, removed, mean_kept - mean_matched)
    }

    fn make_ev(
        traces: Vec<Vec<f64>>,
        pred: Vec<f64>,
        obs_apex: Vec<f64>,
        ref_profile: Vec<f64>,
    ) -> Evidence {
        let tp = ref_profile.len();
        Evidence {
            axis: (0..tp).map(|i| i as f64).collect(),
            traces: traces.clone(),
            axis_full: (0..tp).map(|i| i as f64).collect(),
            traces_full: traces,
            pred,
            obs_apex,
            is_b: vec![],
            ordinal: vec![],
            frag_charge: vec![],
            frag_mz: vec![],
            frag_obs_mz: vec![],
            mass_err_ppm: vec![],
            apex_idx: tp / 2,
            ref_profile: ref_profile.clone(),
            ref_profile_full: ref_profile,
            pair_stats: None,
            apex_rt: (tp / 2) as f64,
            rt_pred_cal: 0.0,
            rt_lo: f64::NAN,
            rt_hi: f64::NAN,
            rt_w_global: f64::NAN,
            rt_err: 0.0,
            gradient: 1.0,
            precursor_mz: 0.0,
            charge: 2,
            seq_len: 8,
            n_matched: 0,
            n_predicted: 0,
            seed_score: 0.0,
            seed_identified: 0.0,
            apex_intensity: 0.0,
            ms1_mono: None,
            ms1_iso1: None,
            ms1_iso2: None,
            ms1_isom1: None,
            ms1_xic: vec![],
            ms1_precursor_features: false,
            deconv_explained: 0.0,
            deconv_active: 0.0,
            deconv_share: 0.0,
            deconv_max_collin: 0.0,
            deconv_shadow: 0.0,
            apex_im: None,
            apex_im_mad: None,
            ms1_apex_im: None,
            im_pred_cal: None,
            im_traces: Vec::new(),
            frag_tol_ppm: 20.0,
        }
    }

    #[test]
    fn ifs_prune_fast_path_matches_reference_bit_for_bit() {
        for &npts in &[127usize, 128, 129] {
            let mut traces: Vec<Vec<f64>> = (0..6)
                .map(|f| {
                    (0..npts)
                        .map(|t| {
                            let x = t as f64 / npts as f64;
                            if f < 4 {
                                (-(x - 0.5).powi(2) / 0.05).exp() * (f + 1) as f64
                            } else {
                                (-(x - 0.15 - (f - 4) as f64 * 0.7).powi(2) / 0.02).exp() * 2.0
                            }
                        })
                        .collect()
                })
                .collect();
            let pred = vec![2.0, 1.5, 1.0, 0.8, 0.6, 0.5];
            let obs = vec![2.0, 1.5, 1.0, 0.8, 0.6, 0.5];
            let refp = super::super::weighted_reference_full(&traces, &pred, npts);
            let e = make_ev(traces.clone(), pred.clone(), obs.clone(), refp.clone());
            for matched in [
                vec![],
                vec![0, 1, 2],
                vec![0, 1, 2, 3, 4, 5],
                vec![0, 1, 1, 2, 4, 5],
            ] {
                let (gk, gr, gg) = ifs_prune(&e, &matched, npts);
                let (wk, wr, wg) = old_ifs_prune(&e, &matched, npts);
                assert_eq!(
                    (gk, gr, gg.to_bits()),
                    (wk, wr, wg.to_bits()),
                    "npts={npts} matched={matched:?}"
                );
            }
            // Ragged trace lengths.
            traces[2].truncate(npts - 5);
            traces[4].push(0.5);
            let e_rag = make_ev(traces, pred, obs, refp);
            let matched = vec![0, 1, 2, 3, 4, 5];
            let (gk, gr, gg) = ifs_prune(&e_rag, &matched, npts);
            let (wk, wr, wg) = old_ifs_prune(&e_rag, &matched, npts);
            assert_eq!(
                (gk, gr, gg.to_bits()),
                (wk, wr, wg.to_bits()),
                "ragged npts={npts}"
            );
        }
    }

    #[test]
    fn interference_values_into_matches_wrapper_and_overwrites_out() {
        let npts = 10usize;
        let traces: Vec<Vec<f64>> = (0..5)
            .map(|f| {
                (0..npts)
                    .map(|t| (-(t as f64 - 5.0).powi(2) / 4.0).exp() * (f + 1) as f64)
                    .collect()
            })
            .collect();
        let pred = vec![3.0, 2.0, 1.0, 0.5, 0.2];
        let obs = pred.clone();
        let refp = super::super::weighted_reference_full(&traces, &pred, npts);
        let mut e = make_ev(traces.clone(), pred, obs, refp.clone());
        let mut scratch = super::super::FamilyScratch::default();
        let mut out_a = vec![99.0; NAMES.len()];
        values_into(&e, &mut scratch, &mut out_a);
        assert!(out_a.iter().all(|x| x.is_finite()));
        e.pair_stats = Some(super::super::PairStats::new(
            &traces, npts, &refp, &traces, &refp,
        ));
        let mut out_b = vec![-7.0; NAMES.len()];
        values_into(&e, &mut scratch, &mut out_b);
        assert_eq!(
            out_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}
