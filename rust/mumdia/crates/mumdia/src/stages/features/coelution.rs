//! Extended feature family: coelution.
//!
//! Fragment co-elution discriminators built on the per-fragment intensity
//! traces and the predicted-intensity-weighted reference profile R. Three
//! groups: (1) per-fragment correlation against R (peak and full windows,
//! leave-one-out variants), (2) pairwise fragment-fragment Pearson statistics
//! and lag-optimized cross-correlation, (3) structured cross-correlations
//! (b vs y ions, charge-1 vs multiply-charged).
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items
//! in the same order. All values are guaranteed finite (NaN/Inf -> 0.0) and the
//! length is stable across empty/degenerate evidence. Correlation and cosine
//! use the shared kernels; cross-correlation uses `super::best_xcorr`.
//!
//! Note: the JSON feature `coelution_weighted_mean` is an exact alias of
//! `pairwise_coelution_weighted` (identical computation) and is emitted once
//! here under the `pairwise_coelution_weighted` name only.
use std::borrow::Cow;

use super::{best_xcorr_normed, xcorr_norm, Evidence};
use crate::stats::{
    argmax, cmp_desc_nan_last_f64, fin, pearson_pairs, pearson_vs, std_pop, Centered,
};

pub const NAMES: &[&str] = &[
    "frag_ref_corr_mean",
    "frag_ref_corr_obsweighted",
    "frag_ref_corr_min",
    "frag_ref_corr_std",
    "frag_ref_corr_sq_mean",
    "frag_ref_corr_topk_weighted",
    "n_frag_ref_corr_above_0_9",
    "frac_frag_ref_corr_above_0_8",
    "frag_ref_corr_mean_full",
    "full_vs_peak_corr_gain",
    "pairwise_coelution_weighted",
    "pairwise_coelution_min",
    "pairwise_coelution_median",
    "pairwise_coelution_std",
    "pairwise_coelution_frac_negative",
    "pairwise_coelution_hi",
    "pairwise_coelution_lo",
    "coelution_hi_lo_contrast",
    "coelution_corr_entropy",
    "xcorr_shape_mean",
    "xcorr_shape_min",
    "xcorr_shape_std",
    "xcorr_lag_mean_abs",
    "xcorr_lag_std",
    "xcorr_lag_iqr",
    "xcorr_lag_frac_zero",
    "xcorr_lag_max_abs",
    "xcorr_lag_entropy",
    "ref_xcorr_lag_mean",
    "ref_xcorr_shape_mean",
    "observed_sum_vs_template_corr",
    "frag_loo_ref_corr_mean",
    "frag_loo_ref_corr_min",
    "frac_frags_apex_aligned",
    "top3_frag_ref_corr",
    "by_cross_coelution",
    "by_cross_lag_mean",
    "charge_cross_coelution",
];

const MAXLAG: i32 = 5;
const NBINS_CORR: usize = 10;

#[cfg(test)]
pub fn values(e: &Evidence) -> Vec<f64> {
    let mut out = vec![0.0; NAMES.len()];
    let mut scratch = super::FamilyScratch::default();
    values_into(e, &mut scratch, &mut out);
    out
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let k = e.pred.len();
    // Guards: traces array must be consistent with K; R over the peak axis.
    let traces = &e.traces;
    let r = &e.ref_profile;
    let has_traces = traces.len() == k && k > 0;
    // The PSM's shared pair statistics (`super::PairStats`), when they describe these
    // traces; every read below is the value the fallback beside it computes.
    let stats = e
        .pair_stats
        .as_ref()
        .filter(|s| has_traces && s.fits(k, r.len()));

    // --- per-fragment ref correlation over the peak window ---
    // `r` centred once only on the fallback path (`stats.is_none() && has_traces`).
    let r_c: Option<Centered> = if has_traces && stats.is_none() {
        Some(Centered::new(r))
    } else {
        None
    };
    let rc: Cow<[f64]> = match stats {
        Some(s) => Cow::Borrowed(s.ref_corr()),
        None if has_traces => {
            let buf = &mut scratch.f0;
            buf.clear();
            let c = r_c.as_ref().expect("r_c built on fallback");
            buf.extend((0..k).map(|i| pearson_vs(&traces[i], r, c)));
            Cow::Borrowed(&buf[..])
        }
        None => Cow::Borrowed(&[][..]),
    };

    // matched indices (fragment observed at apex)
    let matched = &mut scratch.idx0;
    matched.clear();
    for i in 0..k {
        if e.obs_apex[i] > 0.0 {
            matched.push(i);
        }
    }

    // Fragment order sorted once by descending pred (stable by ascending index).
    let order = &mut scratch.idx1;
    order.clear();
    order.extend(0..k);
    order.sort_by(|&a, &b| cmp_desc_nan_last_f64(e.pred[a], e.pred[b]).then(a.cmp(&b)));

    // 1. frag_ref_corr_mean: mean over matched fragments
    let f_mean = mean_at(&rc, matched);

    // 2. frag_ref_corr_obsweighted: sum a_f*rc / sum a_f
    let (mut wnum, mut wden) = (0.0f64, 0.0f64);
    for &i in matched.iter() {
        let a = e.obs_apex[i];
        wnum += a * rc[i];
        wden += a;
    }
    let f_obsw = if wden > 0.0 { wnum / wden } else { 0.0 };

    // 3. frag_ref_corr_min (all fragments)
    let f_min = if rc.is_empty() {
        0.0
    } else {
        rc.iter().cloned().fold(f64::INFINITY, f64::min)
    };

    // 4. frag_ref_corr_std (population, all fragments)
    let f_std = std_pop(&rc);

    // 5. frag_ref_corr_sq_mean
    let f_sqmean = if rc.is_empty() {
        0.0
    } else {
        rc.iter().map(|v| v * v).sum::<f64>() / rc.len() as f64
    };

    // 6. frag_ref_corr_topk_weighted: lib-weighted mean rc over top-6 by pred
    let f_topk = if rc.is_empty() {
        0.0
    } else {
        let top6 = &order[..6.min(order.len())];
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for &i in top6 {
            if i < rc.len() {
                let w = e.pred[i];
                num += w * rc[i];
                den += w;
            }
        }
        if den > 0.0 {
            num / den
        } else {
            mean_at(&rc, top6)
        }
    };

    // 7. n_frag_ref_corr_above_0_9
    let n_above_09 = rc.iter().filter(|&&v| v >= 0.9).count() as f64;

    // 8. frac_frag_ref_corr_above_0_8
    let n_above_08 = rc.iter().filter(|&&v| v >= 0.8).count() as f64;
    let f_frac08 = if e.n_predicted > 0 {
        n_above_08 / e.n_predicted as f64
    } else {
        0.0
    };

    // --- full-window ref correlation ---
    let tf = &e.traces_full;
    let has_full = tf.len() == k && k > 0 && !e.axis_full.is_empty();
    let r_full_owned: Cow<[f64]> = if !has_full {
        Cow::Borrowed(&[][..])
    } else if e.ref_profile_full.len() == e.axis_full.len() {
        Cow::Borrowed(&e.ref_profile_full)
    } else {
        Cow::Owned(super::weighted_reference_full(
            &e.traces_full,
            &e.pred,
            e.axis_full.len(),
        ))
    };
    let r_full: &[f64] = &r_full_owned;
    let full_from_stats = matches!(r_full_owned, Cow::Borrowed(_))
        .then(|| stats.and_then(|s| s.ref_corr_full()))
        .flatten();
    let rc_full: Cow<[f64]> = match full_from_stats {
        Some(v) if has_full => Cow::Borrowed(v),
        _ if has_full => {
            let r_full_c = Centered::new(r_full);
            let buf = &mut scratch.f1;
            buf.clear();
            buf.extend((0..k).map(|i| pearson_vs(&tf[i], r_full, &r_full_c)));
            Cow::Borrowed(&buf[..])
        }
        _ => Cow::Borrowed(&[][..]),
    };

    // 9. frag_ref_corr_mean_full (all fragments)
    let f_mean_full = mean_all(&rc_full);

    // 10. full_vs_peak_corr_gain: peak(all) - full(all)
    let f_gain = mean_all(&rc) - f_mean_full;

    // --- pairwise Pearson (symmetric matrix) + cross-correlation over pairs ---
    let corr_owned = &mut scratch.f2;
    if has_traces && stats.is_none() {
        corr_owned.clear();
        corr_owned.resize(k * k, 0.0);
    }
    let pair_p = &mut scratch.f3;
    let xvals = &mut scratch.f4;
    let xlags = &mut scratch.f5;
    pair_p.clear();
    xvals.clear();
    xlags.clear();
    let mut wsum = 0.0f64;
    let mut pw_num = 0.0f64;
    let mut xsum = 0.0f64;
    let mut xmin = f64::INFINITY;
    let mut lag_hist = [0usize; (2 * MAXLAG + 1) as usize];
    let mut lag_abs_sum = 0.0f64;
    let mut lag_maxabs = 0.0f64;
    // b x y and charge-cross pair accumulators
    let mut by_sum = 0.0f64;
    let mut by_cnt = 0.0f64;
    let mut by_lag_sum = 0.0f64;
    let mut chg_sum = 0.0f64;
    let mut chg_cnt = 0.0f64;

    let norms_owned = &mut scratch.f6;
    if has_traces && stats.is_none() {
        norms_owned.clear();
        norms_owned.extend(traces.iter().take(k).map(|t| xcorr_norm(t)));
    }
    let norms: &[f64] = stats.map_or(&norms_owned[..], |s| s.norms());

    let pairs = &mut scratch.f7;
    pairs.clear();
    if has_traces && stats.is_none() {
        pearson_pairs(&traces[..k], pairs);
    }
    let mut pair_idx = 0usize;
    if has_traces {
        for a in 0..k {
            if stats.is_none() {
                corr_owned[a * k + a] = 1.0;
            }
            for b in (a + 1)..k {
                let (p, (lag, xv)) = match stats {
                    Some(s) => (s.corr(a, b), s.xcorr(a, b)),
                    None => {
                        let p = pairs[pair_idx];
                        pair_idx += 1;
                        corr_owned[a * k + b] = p;
                        corr_owned[b * k + a] = p;
                        (
                            p,
                            best_xcorr_normed(&traces[a], &traces[b], MAXLAG, norms[a], norms[b]),
                        )
                    }
                };
                pair_p.push(p);
                let w = e.pred[a] * e.pred[b];
                wsum += w;
                pw_num += p * w;
                xvals.push(xv);
                xsum += xv;
                xmin = xmin.min(xv);
                let lf = lag as f64;
                xlags.push(lf);
                let la = lf.abs();
                lag_abs_sum += la;
                lag_maxabs = lag_maxabs.max(la);
                let bin = (lag + MAXLAG).clamp(0, 2 * MAXLAG) as usize;
                lag_hist[bin] += 1;
                // b x y cross pairs
                if e.is_b[a] != e.is_b[b] {
                    by_sum += p;
                    by_cnt += 1.0;
                    by_lag_sum += la;
                }
                // charge cross: charge-1 vs charge>=2
                let ca = e.frag_charge[a];
                let cb = e.frag_charge[b];
                if (ca == 1 && cb >= 2) || (cb == 1 && ca >= 2) {
                    chg_sum += p;
                    chg_cnt += 1.0;
                }
            }
        }
    }
    let n_pairs = pair_p.len();

    // 11. pairwise_coelution_weighted (== coelution_weighted_mean, emitted once)
    let f_pw = if wsum > 0.0 { pw_num / wsum } else { 0.0 };

    // 12-15, 19. pairwise min / std / frac negative / entropy BEFORE in-place median_select.
    let f_pmin = if n_pairs == 0 {
        0.0
    } else {
        pair_p.iter().cloned().fold(f64::INFINITY, f64::min)
    };
    let f_pstd = std_pop(pair_p);
    let f_pneg = if n_pairs == 0 {
        0.0
    } else {
        pair_p.iter().filter(|&&v| v < 0.0).count() as f64 / n_pairs as f64
    };
    let f_corr_ent = entropy_hist_10(pair_p, -1.0, 1.0);
    let f_pmed = if n_pairs == 0 {
        0.0
    } else {
        super::median_select(pair_p)
    };

    // 16-18. hi / lo / contrast: split fragments by pred (top vs bottom half)
    let half = k / 2;
    let corr: &[f64] = stats.map_or(&corr_owned[..], |s| s.corr_matrix());
    let f_hi = subset_pair_mean(corr, k, &order[..half]);
    let f_lo = subset_pair_mean(corr, k, &order[k - half..k]);
    let f_contrast = f_hi - f_lo;

    // 20-22. xcorr shape mean / min / std
    let f_xmean = if xvals.is_empty() {
        0.0
    } else {
        xsum / xvals.len() as f64
    };
    let f_xmin = if xvals.is_empty() { 0.0 } else { xmin };
    let f_xstd = std_pop(xvals);

    // 23-28. xcorr lag statistics (keep exact `std_pop(xlags)` for bit-identity)
    let f_lag_mean_abs = if n_pairs == 0 {
        0.0
    } else {
        lag_abs_sum / n_pairs as f64
    };
    let f_lag_std = std_pop(xlags);
    let f_lag_iqr = if n_pairs < 2 {
        0.0
    } else {
        hist_quantile(&lag_hist, n_pairs, 0.75) - hist_quantile(&lag_hist, n_pairs, 0.25)
    };
    let f_lag_fzero = if n_pairs == 0 {
        0.0
    } else {
        lag_hist[MAXLAG as usize] as f64 / n_pairs as f64
    };
    let f_lag_maxabs = lag_maxabs;
    let f_lag_ent = if n_pairs == 0 {
        0.0
    } else {
        let total = n_pairs as f64;
        let mut ent = 0.0;
        for &c in &lag_hist {
            if c > 0 {
                let p = c as f64 / total;
                ent -= p * p.ln();
            }
        }
        ent
    };

    // 29-30. reference cross-correlation (each fragment vs R)
    let mut ref_lag_abs_sum = 0.0f64;
    let mut ref_xval_sum = 0.0f64;
    let mut ref_cnt = 0usize;
    if has_traces {
        let norm_r = xcorr_norm(r);
        for (trace, &norm_t) in traces.iter().take(k).zip(norms) {
            let (lag, xv) = best_xcorr_normed(trace, r, MAXLAG, norm_t, norm_r);
            ref_lag_abs_sum += (lag as f64).abs();
            ref_xval_sum += xv;
            ref_cnt += 1;
        }
    }
    let f_ref_lag_mean = if ref_cnt == 0 {
        0.0
    } else {
        ref_lag_abs_sum / ref_cnt as f64
    };
    let f_ref_xshape = if ref_cnt == 0 {
        0.0
    } else {
        ref_xval_sum / ref_cnt as f64
    };

    // 31. observed_sum_vs_template_corr: pearson(S,R), S = unweighted sum over
    // matched fragments (fall back to all fragments if none matched).
    let s_trace = &mut scratch.f8;
    if has_traces {
        let t = r.len();
        s_trace.clear();
        s_trace.resize(t, 0.0);
        if matched.is_empty() {
            for trace in traces.iter().take(k) {
                let n = s_trace.len().min(trace.len());
                for i in 0..n {
                    s_trace[i] += trace[i];
                }
            }
        } else {
            for &i in matched.iter() {
                let trace = &traces[i];
                let n = s_trace.len().min(trace.len());
                for j in 0..n {
                    s_trace[j] += trace[j];
                }
            }
        }
    } else {
        s_trace.clear();
    }
    let f_sum_corr = if s_trace.is_empty() {
        0.0
    } else if let Some(ref c) = r_c {
        pearson_vs(s_trace, r, c)
    } else {
        crate::stats::pearson(s_trace, r)
    };

    // 32-33. leave-one-out ref correlation: R^{-f} = R - pred[f]*traces[f], reusing `s_trace`.
    let mut loo_sum = 0.0f64;
    let mut loo_min = f64::INFINITY;
    let mut loo_cnt = 0usize;
    if has_traces {
        let rm = s_trace;
        for (i, tr) in traces.iter().enumerate().take(k) {
            rm.clear();
            rm.extend_from_slice(r);
            let wf = e.pred[i];
            for (v, &x) in rm.iter_mut().zip(tr) {
                *v -= wf * x;
            }
            let c = crate::stats::pearson(tr, rm);
            loo_sum += c;
            loo_min = loo_min.min(c);
            loo_cnt += 1;
        }
    }
    let f_loo_mean = if loo_cnt == 0 {
        0.0
    } else {
        loo_sum / loo_cnt as f64
    };
    let f_loo_min = if loo_cnt == 0 { 0.0 } else { loo_min };

    // 34. frac_frags_apex_aligned: frags whose argmax is within 1 scan of R's apex
    let f_apex_aligned = if has_traces && e.n_matched > 0 && !r.is_empty() {
        let r_ax = argmax(r);
        let aligned = matched
            .iter()
            .filter(|&&i| {
                let fa = argmax(&traces[i]);
                (fa as i64 - r_ax as i64).abs() <= 1
            })
            .count() as f64;
        aligned / e.n_matched as f64
    } else {
        0.0
    };

    // 35. top3_frag_ref_corr: mean rc over 3 largest-pred fragments (unweighted)
    let f_top3 = mean_at(&rc, &order[..3.min(order.len())]);

    // 36-37. b x y cross coelution and lag
    let f_by = if by_cnt > 0.0 { by_sum / by_cnt } else { 0.0 };
    let f_by_lag = if by_cnt > 0.0 {
        by_lag_sum / by_cnt
    } else {
        0.0
    };

    // 38. charge cross coelution
    let f_chg = if chg_cnt > 0.0 {
        chg_sum / chg_cnt
    } else {
        0.0
    };

    let vals = [
        f_mean,
        f_obsw,
        f_min,
        f_std,
        f_sqmean,
        f_topk,
        n_above_09,
        f_frac08,
        f_mean_full,
        f_gain,
        f_pw,
        f_pmin,
        f_pmed,
        f_pstd,
        f_pneg,
        f_hi,
        f_lo,
        f_contrast,
        f_corr_ent,
        f_xmean,
        f_xmin,
        f_xstd,
        f_lag_mean_abs,
        f_lag_std,
        f_lag_iqr,
        f_lag_fzero,
        f_lag_maxabs,
        f_lag_ent,
        f_ref_lag_mean,
        f_ref_xshape,
        f_sum_corr,
        f_loo_mean,
        f_loo_min,
        f_apex_aligned,
        f_top3,
        f_by,
        f_by_lag,
        f_chg,
    ];
    for (dst, v) in out[..NAMES.len()].iter_mut().zip(vals) {
        *dst = fin(v);
    }
}

// --- private helpers ---

fn mean_all(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn mean_at(v: &[f64], idx: &[usize]) -> f64 {
    let mut s = 0.0;
    let mut n = 0.0;
    for &i in idx {
        if i < v.len() {
            s += v[i];
            n += 1.0;
        }
    }
    if n > 0.0 {
        s / n
    } else {
        0.0
    }
}

fn hist_quantile(counts: &[usize; (2 * MAXLAG + 1) as usize], n: usize, q: f64) -> f64 {
    let at = |idx: usize| -> f64 {
        let mut acc = 0usize;
        for (b, &c) in counts.iter().enumerate() {
            acc += c;
            if idx < acc {
                return (b as i32 - MAXLAG) as f64;
            }
        }
        MAXLAG as f64
    };
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let s_lo = at(lo);
    if lo == hi {
        s_lo
    } else {
        let s_hi = at(hi);
        let frac = pos - lo as f64;
        s_lo * (1.0 - frac) + s_hi * frac
    }
}

/// Mean pairwise Pearson over a subset of fragment indices, read from a precomputed
/// symmetric `k x k` matrix stored row-major in one buffer. Returns 0.0 when fewer than
/// two indices are given.
fn subset_pair_mean(corr: &[f64], k: usize, idx: &[usize]) -> f64 {
    let m = idx.len();
    if m < 2 {
        return 0.0;
    }
    let mut s = 0.0;
    let mut n = 0.0;
    for a in 0..m {
        for b in (a + 1)..m {
            let (ia, ib) = (idx[a], idx[b]);
            if ia < k && ib < k {
                s += corr[ia * k + ib];
                n += 1.0;
            }
        }
    }
    if n > 0.0 {
        s / n
    } else {
        0.0
    }
}

/// Shannon entropy (nats) of a histogram of `v` over `NBINS_CORR` uniform bins in
/// [lo, hi]. Values outside the range are clamped to the edge bins.
fn entropy_hist_10(v: &[f64], lo: f64, hi: f64) -> f64 {
    if v.is_empty() || hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let mut counts = [0usize; NBINS_CORR];
    let width = (hi - lo) / NBINS_CORR as f64;
    if width.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    for &x in v {
        let mut bin = ((x - lo) / width).floor() as isize;
        if bin < 0 {
            bin = 0;
        }
        if bin as usize >= NBINS_CORR {
            bin = NBINS_CORR as isize - 1;
        }
        counts[bin as usize] += 1;
    }
    let total = v.len() as f64;
    let mut ent = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / total;
            ent -= p * p.ln();
        }
    }
    ent
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{loo_ref_corr, LooRef};

    fn old_median(v: &[f64]) -> f64 {
        if v.is_empty() {
            0.0
        } else {
            super::super::median_select(&mut v.to_vec())
        }
    }

    fn old_iqr(v: &[f64]) -> f64 {
        if v.len() < 2 {
            return 0.0;
        }
        let mut s = v.to_vec();
        let q75 = super::super::quantile_select(&mut s, 0.75);
        q75 - super::super::quantile_select(&mut s, 0.25)
    }

    fn old_entropy_hist(v: &[f64], lo: f64, hi: f64, nbins: usize) -> f64 {
        if v.is_empty() || nbins == 0 || hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        let mut counts = vec![0.0f64; nbins];
        let width = (hi - lo) / nbins as f64;
        if width.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        for &x in v {
            let mut bin = ((x - lo) / width).floor() as isize;
            if bin < 0 {
                bin = 0;
            }
            if bin as usize >= nbins {
                bin = nbins as isize - 1;
            }
            counts[bin as usize] += 1.0;
        }
        let total: f64 = counts.iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        let mut ent = 0.0;
        for c in counts {
            if c > 0.0 {
                let p = c / total;
                ent -= p * p.ln();
            }
        }
        ent
    }

    fn old_values(e: &Evidence) -> Vec<f64> {
        let k = e.pred.len();
        let traces = &e.traces;
        let r = &e.ref_profile;
        let has_traces = traces.len() == k && k > 0;
        let stats = e
            .pair_stats
            .as_ref()
            .filter(|s| has_traces && s.fits(k, r.len()));
        let r_c = std::cell::LazyCell::new(|| Centered::new(r));
        let rc: Vec<f64> = match stats {
            Some(s) => s.ref_corr().to_vec(),
            None if has_traces => (0..k).map(|i| pearson_vs(&traces[i], r, &r_c)).collect(),
            None => Vec::new(),
        };
        let matched: Vec<usize> = (0..k).filter(|&i| e.obs_apex[i] > 0.0).collect();
        let f_mean = mean_at(&rc, &matched);
        let (mut wnum, mut wden) = (0.0f64, 0.0f64);
        for &i in &matched {
            wnum += e.obs_apex[i] * rc[i];
            wden += e.obs_apex[i];
        }
        let f_obsw = if wden > 0.0 { wnum / wden } else { 0.0 };
        let f_min = if rc.is_empty() {
            0.0
        } else {
            rc.iter().cloned().fold(f64::INFINITY, f64::min)
        };
        let f_std = std_pop(&rc);
        let f_sqmean = if rc.is_empty() {
            0.0
        } else {
            rc.iter().map(|v| v * v).sum::<f64>() / rc.len() as f64
        };
        let mut order: Vec<usize> = (0..e.pred.len()).collect();
        order.sort_by(|&a, &b| cmp_desc_nan_last_f64(e.pred[a], e.pred[b]).then(a.cmp(&b)));
        let f_topk = if rc.is_empty() {
            0.0
        } else {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for &i in order.iter().take(6) {
                if i < rc.len() {
                    num += e.pred[i] * rc[i];
                    den += e.pred[i];
                }
            }
            if den > 0.0 {
                num / den
            } else {
                mean_at(&rc, &order[..6.min(order.len())])
            }
        };
        let n_above_09 = rc.iter().filter(|&&v| v >= 0.9).count() as f64;
        let n_above_08 = rc.iter().filter(|&&v| v >= 0.8).count() as f64;
        let f_frac08 = if e.n_predicted > 0 {
            n_above_08 / e.n_predicted as f64
        } else {
            0.0
        };
        let tf = &e.traces_full;
        let has_full = tf.len() == k && k > 0 && !e.axis_full.is_empty();
        let r_full_owned: Cow<[f64]> = if !has_full {
            Cow::Borrowed(&[][..])
        } else if e.ref_profile_full.len() == e.axis_full.len() {
            Cow::Borrowed(&e.ref_profile_full)
        } else {
            Cow::Owned(super::super::weighted_reference_full(
                &e.traces_full,
                &e.pred,
                e.axis_full.len(),
            ))
        };
        let r_full: &[f64] = &r_full_owned;
        let full_from_stats = matches!(r_full_owned, Cow::Borrowed(_))
            .then(|| stats.and_then(|s| s.ref_corr_full()))
            .flatten();
        let rc_full: Vec<f64> = match full_from_stats {
            Some(v) if has_full => v.to_vec(),
            _ if has_full => {
                let r_full_c = Centered::new(r_full);
                (0..k)
                    .map(|i| pearson_vs(&tf[i], r_full, &r_full_c))
                    .collect()
            }
            _ => Vec::new(),
        };
        let f_mean_full = mean_all(&rc_full);
        let f_gain = mean_all(&rc) - f_mean_full;
        let mut corr_owned = if stats.is_some() {
            Vec::new()
        } else {
            vec![0.0f64; k * k]
        };
        let (mut pair_p, mut pair_w, mut xvals, mut xlags) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut by_sum, mut by_cnt, mut by_lag_sum, mut chg_sum, mut chg_cnt) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let norms_owned: Vec<f64> = if has_traces && stats.is_none() {
            traces.iter().take(k).map(|t| xcorr_norm(t)).collect()
        } else {
            Vec::new()
        };
        let norms: &[f64] = stats.map_or(&norms_owned[..], |s| s.norms());
        let mut pairs = Vec::new();
        if has_traces && stats.is_none() {
            pearson_pairs(&traces[..k], &mut pairs);
        }
        let mut pairs = pairs.into_iter();
        if has_traces {
            for a in 0..k {
                if stats.is_none() {
                    corr_owned[a * k + a] = 1.0;
                }
                for b in (a + 1)..k {
                    let (p, (lag, xv)) = match stats {
                        Some(s) => (s.corr(a, b), s.xcorr(a, b)),
                        None => {
                            let p = pairs.next().unwrap();
                            corr_owned[a * k + b] = p;
                            corr_owned[b * k + a] = p;
                            (
                                p,
                                best_xcorr_normed(
                                    &traces[a], &traces[b], MAXLAG, norms[a], norms[b],
                                ),
                            )
                        }
                    };
                    pair_p.push(p);
                    pair_w.push(e.pred[a] * e.pred[b]);
                    xvals.push(xv);
                    xlags.push(lag as f64);
                    if e.is_b[a] != e.is_b[b] {
                        by_sum += p;
                        by_cnt += 1.0;
                        by_lag_sum += (lag as f64).abs();
                    }
                    let (ca, cb) = (e.frag_charge[a], e.frag_charge[b]);
                    if (ca == 1 && cb >= 2) || (cb == 1 && ca >= 2) {
                        chg_sum += p;
                        chg_cnt += 1.0;
                    }
                }
            }
        }
        let wsum: f64 = pair_w.iter().sum();
        let f_pw = if wsum > 0.0 {
            pair_p.iter().zip(&pair_w).map(|(p, w)| p * w).sum::<f64>() / wsum
        } else {
            0.0
        };
        let f_pmin = if pair_p.is_empty() {
            0.0
        } else {
            pair_p.iter().cloned().fold(f64::INFINITY, f64::min)
        };
        let f_pmed = old_median(&pair_p);
        let f_pstd = std_pop(&pair_p);
        let f_pneg = if pair_p.is_empty() {
            0.0
        } else {
            pair_p.iter().filter(|&&v| v < 0.0).count() as f64 / pair_p.len() as f64
        };
        let half = k / 2;
        let corr: &[f64] = stats.map_or(&corr_owned[..], |s| s.corr_matrix());
        let f_hi = subset_pair_mean(corr, k, &order[..half]);
        let f_lo = subset_pair_mean(corr, k, &order[k - half..k]);
        let f_contrast = f_hi - f_lo;
        let f_corr_ent = old_entropy_hist(&pair_p, -1.0, 1.0, NBINS_CORR);
        let f_xmean = mean_all(&xvals);
        let f_xmin = if xvals.is_empty() {
            0.0
        } else {
            xvals.iter().cloned().fold(f64::INFINITY, f64::min)
        };
        let f_xstd = std_pop(&xvals);
        let abs_lags: Vec<f64> = xlags.iter().map(|l| l.abs()).collect();
        let f_lag_mean_abs = mean_all(&abs_lags);
        let f_lag_std = std_pop(&xlags);
        let f_lag_iqr = old_iqr(&xlags);
        let f_lag_fzero = if xlags.is_empty() {
            0.0
        } else {
            xlags.iter().filter(|&&l| l == 0.0).count() as f64 / xlags.len() as f64
        };
        let f_lag_maxabs = abs_lags.iter().cloned().fold(0.0f64, f64::max);
        let f_lag_ent = old_entropy_hist(
            &xlags,
            -(MAXLAG as f64) - 0.5,
            MAXLAG as f64 + 0.5,
            (2 * MAXLAG + 1) as usize,
        );
        let (mut ref_lag_abs, mut ref_xval) = (Vec::new(), Vec::new());
        if has_traces {
            let norm_r = xcorr_norm(r);
            for (trace, &norm_t) in traces.iter().take(k).zip(norms) {
                let (lag, xv) = best_xcorr_normed(trace, r, MAXLAG, norm_t, norm_r);
                ref_lag_abs.push((lag as f64).abs());
                ref_xval.push(xv);
            }
        }
        let f_ref_lag_mean = mean_all(&ref_lag_abs);
        let f_ref_xshape = mean_all(&ref_xval);
        let s_trace: Vec<f64> = if has_traces {
            let mut s = vec![0.0f64; r.len()];
            let iter: Vec<usize> = if matched.is_empty() {
                (0..k).collect()
            } else {
                matched.clone()
            };
            for i in iter {
                for j in 0..s.len().min(traces[i].len()) {
                    s[j] += traces[i][j];
                }
            }
            s
        } else {
            Vec::new()
        };
        let f_sum_corr = if s_trace.is_empty() {
            0.0
        } else {
            pearson_vs(&s_trace, r, &r_c)
        };
        let mut loo = Vec::new();
        if has_traces {
            for i in 0..k {
                loo.push(loo_ref_corr(traces, &e.pred, i, LooRef::Subtract(r)));
            }
        }
        let f_loo_mean = mean_all(&loo);
        let f_loo_min = if loo.is_empty() {
            0.0
        } else {
            loo.iter().cloned().fold(f64::INFINITY, f64::min)
        };
        let f_apex_aligned = if has_traces && e.n_matched > 0 && !r.is_empty() {
            let r_ax = argmax(r);
            let aligned = matched
                .iter()
                .filter(|&&i| (argmax(&traces[i]) as i64 - r_ax as i64).abs() <= 1)
                .count() as f64;
            aligned / e.n_matched as f64
        } else {
            0.0
        };
        let f_top3 = mean_at(&rc, &order[..3.min(order.len())]);
        let f_by = if by_cnt > 0.0 { by_sum / by_cnt } else { 0.0 };
        let f_by_lag = if by_cnt > 0.0 {
            by_lag_sum / by_cnt
        } else {
            0.0
        };
        let f_chg = if chg_cnt > 0.0 {
            chg_sum / chg_cnt
        } else {
            0.0
        };
        vec![
            f_mean,
            f_obsw,
            f_min,
            f_std,
            f_sqmean,
            f_topk,
            n_above_09,
            f_frac08,
            f_mean_full,
            f_gain,
            f_pw,
            f_pmin,
            f_pmed,
            f_pstd,
            f_pneg,
            f_hi,
            f_lo,
            f_contrast,
            f_corr_ent,
            f_xmean,
            f_xmin,
            f_xstd,
            f_lag_mean_abs,
            f_lag_std,
            f_lag_iqr,
            f_lag_fzero,
            f_lag_maxabs,
            f_lag_ent,
            f_ref_lag_mean,
            f_ref_xshape,
            f_sum_corr,
            f_loo_mean,
            f_loo_min,
            f_apex_aligned,
            f_top3,
            f_by,
            f_by_lag,
            f_chg,
        ]
        .into_iter()
        .map(fin)
        .collect()
    }

    #[test]
    fn coelution_values_match_reference_bit_for_bit() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![99.0; NAMES.len()];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for &k in &[0usize, 1, 2, 3, 12] {
            let t = 16usize;
            let traces: Vec<Vec<f64>> = (0..k)
                .map(|f| {
                    let shift = ((f as i32 * 3) % 11) - 5;
                    (0..t)
                        .map(|i| {
                            let d = i as i32 - 8 - shift;
                            (-(d * d) as f64 / 4.0).exp() * (f + 1) as f64
                        })
                        .collect()
                })
                .collect();
            let pred: Vec<f64> = (0..k)
                .map(|f| {
                    if f % 3 == 0 {
                        2.0
                    } else {
                        (k - f) as f64 * 0.5
                    }
                })
                .collect();
            let obs: Vec<f64> = (0..k).map(|f| if f % 2 == 0 { 1.0 } else { 0.0 }).collect();
            let refp = super::super::weighted_reference_full(&traces, &pred, t);
            let axis: Vec<f64> = (0..t).map(|i| i as f64).collect();
            let is_b: Vec<bool> = (0..k).map(|f| f % 2 == 0).collect();
            let frag_charge: Vec<u32> = (0..k).map(|f| if f % 3 == 0 { 2 } else { 1 }).collect();
            for with_stats in [false, true] {
                let ps = if with_stats && k > 0 {
                    Some(super::super::PairStats::new(
                        &traces, t, &refp, &traces, &refp,
                    ))
                } else {
                    None
                };
                let e = Evidence {
                    axis: axis.clone(),
                    traces: traces.clone(),
                    axis_full: axis.clone(),
                    traces_full: traces.clone(),
                    pred: pred.clone(),
                    obs_apex: obs.clone(),
                    is_b: is_b.clone(),
                    ordinal: vec![1; k],
                    frag_charge: frag_charge.clone(),
                    frag_mz: vec![500.0; k],
                    frag_obs_mz: vec![500.0; k],
                    mass_err_ppm: vec![0.0; k],
                    apex_idx: t / 2,
                    ref_profile: refp.clone(),
                    ref_profile_full: refp.clone(),
                    pair_stats: ps,
                    apex_rt: (t / 2) as f64,
                    rt_pred_cal: 0.0,
                    rt_lo: f64::NAN,
                    rt_hi: f64::NAN,
                    rt_w_global: f64::NAN,
                    rt_err: 0.0,
                    gradient: 1.0,
                    precursor_mz: 0.0,
                    charge: 2,
                    seq_len: 8,
                    n_matched: obs.iter().filter(|&&x| x > 0.0).count() as i32,
                    n_predicted: k as i32,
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
                };
                out.fill(99.0);
                values_into(&e, &mut scratch, &mut out);
                assert_eq!(
                    bits(&out),
                    bits(&old_values(&e)),
                    "k={k} with_stats={with_stats}"
                );
            }
        }
        // NaN in entropy_hist_10 clamps to bin 0 identically to original.
        assert_eq!(
            entropy_hist_10(&[f64::NAN, -0.5, 0.0, 0.5, 1.0], -1.0, 1.0).to_bits(),
            old_entropy_hist(&[f64::NAN, -0.5, 0.0, 0.5, 1.0], -1.0, 1.0, NBINS_CORR).to_bits()
        );
    }
}
