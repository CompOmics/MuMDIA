//! Extended feature family: similarity.
//!
//! Observed-vs-library fragment-intensity agreement scored with many
//! complementary distance/correlation kernels. The observed vector `o` is the
//! per-fragment apex intensity (0 for absent); the library vector `l` is the
//! predicted intensity. `_matched` variants restrict to `o_i > 0`; `_area`
//! variants replace `o` with per-fragment peak-XIC trapezoid area. `on`/`ln`
//! denote sum-normalized `o`/`l`.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in
//! the same order. Every value is finite; degenerate cases return 0.0. Shared
//! kernels come from `crate::stats`; the parent helpers `mean`/`normalize_sum`
//! are reused rather than reimplemented.
use super::mean;
use super::Evidence;
use crate::stats::{cmp_desc_nan_last_f64, cosine, fin, pearson};

pub const NAMES: &[&str] = &[
    "spectrum_cosine_matched",
    "spectrum_cosine_sqrt",
    "spectrum_cosine_log",
    "spectral_angle",
    "spectral_angle_sqrt",
    "spectral_angle_matched",
    "pearson_intensity_matched",
    "pearson_intensity_log",
    "spearman_intensity",
    "spearman_intensity_matched",
    "kendall_tau_intensity",
    "dot_product_raw",
    "dot_product_norm",
    "library_recall_intensity",
    "manhattan_sim",
    "manhattan_sqrt",
    "rmsd_norm",
    "mae_norm",
    "mse_log",
    "mae_weighted_pred",
    "abs_diff_q3",
    "max_positive_residual",
    "chebyshev_dist",
    "minkowski_p3",
    "bray_curtis",
    "bray_curtis_sqrt",
    "canberra",
    "canberra_matched",
    "wave_hedges",
    "chi_square_pearson",
    "chi_square_symmetric",
    "divergence_distance",
    "bhattacharyya_coef",
    "hellinger",
    "squared_chord",
    "harmonic_mean_sim",
    "jaccard_presence",
    "dice_presence",
    "intensity_weighted_pearson",
    "regression_slope",
    "gini_diff",
    "wasserstein_mz",
    "footrule_norm",
    "rank_overlap_top3",
    "top1_frag_match",
    "top1_predicted_observed",
    "frac_top3_predicted_observed",
    "count_strong_predicted_absent",
    "frac_predicted_absent",
    "cosine_area",
    "pearson_area",
    "spectral_angle_area",
    "cosine_fullwindow",
    "stein_scott_weighted_dot",
    // Unbounded / granular spectral-evidence scores. The normalized cosines above
    // saturate near 1 for any decent match (compressed dynamic range, ~25-45% of
    // values at the ceiling), so they cannot rank AMONG good PSMs. These three keep
    // resolution at the top end, matching DIA-NN's unbounded `Evidence`.
    "log_dot_product",
    "spectral_log_evidence",
    "scribe_score",
    // Summed-within-peak (area) twins of the three evidence scores above: each
    // fragment is summed over the RT-bounded scans before scoring, averaging out
    // per-scan noise (area beats apex empirically for cosine/angle/pearson).
    "log_dot_product_area",
    "spectral_log_evidence_area",
    "scribe_score_area",
    // Exclude low-ordinal ions (b1/b2/y1/y2 are frequently co-isolated-precursor
    // contamination): cosine over ordinal >= 3 fragments only.
    "cosine_high_ordinal",
    // Robust cosine trajectory: iteratively drop the fragment whose normalized
    // observed intensity deviates most from predicted (interference outlier) and
    // score after 1, 2, 3 removals. The trajectory discriminates a clean peptide
    // (barely improves) from a chimeric one (jumps when the interferent is dropped).
    "cosine_robust_trim1",
    "cosine_robust_trim2",
    "cosine_robust_trim3",
];

const EPS: f64 = 1e-9;

#[inline]
fn angle_from_cos(c: f64) -> f64 {
    1.0 - 2.0 * c.clamp(-1.0, 1.0).acos() / std::f64::consts::PI
}

/// Sum-normalize `v` into `out`, matching `features::normalize_sum` verbatim.
fn normalize_sum_into(v: &[f64], out: &mut Vec<f64>) {
    out.clear();
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        out.extend(v.iter().map(|x| x / s));
    } else {
        out.extend_from_slice(v);
    }
}

/// Average-tie ascending ranks (1-based), reusing `idx` and writing into `r`.
fn ranks_into(v: &[f64], idx: &mut Vec<usize>, r: &mut Vec<f64>) {
    let n = v.len();
    idx.clear();
    idx.extend(0..n);
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    r.clear();
    r.resize(n, 0.0f64);
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &p in &idx[i..=j] {
            r[p] = avg;
        }
        i = j + 1;
    }
}

/// Kendall tau-b over paired samples.
fn kendall_tau_b(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (mut c, mut d, mut tl, mut to) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        for j in (i + 1)..n {
            let da = a[i] - a[j];
            let db = b[i] - b[j];
            if da == 0.0 && db == 0.0 {
                continue;
            } else if da == 0.0 {
                tl += 1.0;
            } else if db == 0.0 {
                to += 1.0;
            } else if (da > 0.0) == (db > 0.0) {
                c += 1.0;
            } else {
                d += 1.0;
            }
        }
    }
    let denom = ((c + d + tl) * (c + d + to)).sqrt();
    if denom <= 0.0 {
        0.0
    } else {
        fin((c - d) / denom)
    }
}

/// Linear-interpolated quantile (q in [0,1]) via selection, preserving
/// `s_lo + (s_hi - s_lo) * (pos - lo as f64)` bit-for-bit (unlike
/// `features::quantile_select` which uses `s_lo * (1.0 - frac) + s_hi * frac`).
fn quantile_select_lerp(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let s_lo = *v.select_nth_unstable_by(lo, f64::total_cmp).1;
    if hi >= n || lo == hi {
        return fin(s_lo);
    }
    let s_hi = v[lo + 1..]
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .unwrap_or(s_lo);
    fin(s_lo + (s_hi - s_lo) * (pos - lo as f64))
}

/// Gini coefficient of non-negative values, reusing `buf`.
fn gini_with_buf(v: &[f64], buf: &mut Vec<f64>) -> f64 {
    buf.clear();
    let mut sum = 0.0f64;
    for &a in v {
        if a >= 0.0 {
            buf.push(a);
            sum += a;
        }
    }
    let n = buf.len();
    if n == 0 || sum <= 0.0 {
        return 0.0;
    }
    buf.sort_by(|a, b| a.total_cmp(b));
    let mut acc = 0.0f64;
    for (i, &xi) in buf.iter().enumerate() {
        acc += (i as f64 + 1.0) * xi;
    }
    let g = 2.0 * acc / (n as f64 * sum) - (n as f64 + 1.0) / n as f64;
    fin(g)
}

/// Weighted Pearson correlation with non-negative weights.
fn weighted_pearson(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    let n = a.len().min(b.len()).min(w.len());
    if n < 2 {
        return 0.0;
    }
    let sw: f64 = w[..n].iter().sum();
    if sw <= 0.0 {
        return 0.0;
    }
    let ma: f64 = (0..n).map(|i| w[i] * a[i]).sum::<f64>() / sw;
    let mb: f64 = (0..n).map(|i| w[i] * b[i]).sum::<f64>() / sw;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += w[i] * da * db;
        va += w[i] * da * da;
        vb += w[i] * db * db;
    }
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    fin(cov / (va.sqrt() * vb.sqrt()))
}

fn fill_dx(x: &[f64], dx: &mut Vec<f64>) {
    dx.clear();
    if x.len() >= 2 {
        dx.extend(x.windows(2).map(|w| w[1] - w[0]));
    }
}

/// Trapezoid integral of y over precomputed `dx[t] = x[t + 1] - x[t]`, clamped >= 0.
fn trapz_dx(dx: &[f64], y: &[f64]) -> f64 {
    let n = (dx.len() + 1).min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mut s = 0.0f64;
    for t in 0..n - 1 {
        s += 0.5 * (y[t] + y[t + 1]) * dx[t];
    }
    fin(s).max(0.0)
}

/// Indices of the top-3 strictly-positive entries, descending (stable on ties).
fn top3_pos(v: &[f64]) -> ([usize; 3], usize) {
    let mut top = [0usize; 3];
    let mut len = 0usize;
    for (i, &val) in v.iter().enumerate() {
        if val.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        let mut pos = len;
        while pos > 0 && cmp_desc_nan_last_f64(val, v[top[pos - 1]]).is_lt() {
            pos -= 1;
        }
        if pos < 3 {
            let new_len = (len + 1).min(3);
            let mut j = new_len - 1;
            while j > pos {
                top[j] = top[j - 1];
                j -= 1;
            }
            top[pos] = i;
            len = new_len;
        }
    }
    (top, len)
}

/// Index of the maximum entry, or None if empty.
fn argmax(v: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &x) in v.iter().enumerate() {
        match best {
            None => best = Some(i),
            Some(b) if x > v[b] => best = Some(i),
            _ => {}
        }
    }
    best
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let n = e.pred.len().min(e.obs_apex.len());
    let l = &mut scratch.f0;
    let o = &mut scratch.f1;
    let b2 = &mut scratch.f2;
    let b3 = &mut scratch.f3;
    let b4 = &mut scratch.f4;
    let b5 = &mut scratch.f5;
    let o_log = &mut scratch.f6;
    let l_log = &mut scratch.f7;
    let tmp0 = &mut scratch.f8;
    let tmp1 = &mut scratch.f9;
    let idx0 = &mut scratch.idx0;

    // Phase 1: aligned raw, matched-only (om=b2, lm=b3), sqrt (b4, b5), log1p (o_log, l_log).
    l.clear();
    o.clear();
    b2.clear();
    b3.clear();
    b4.clear();
    b5.clear();
    o_log.clear();
    l_log.clear();
    for i in 0..n {
        let li = e.pred[i].max(0.0);
        let oi = e.obs_apex[i].max(0.0);
        l.push(li);
        o.push(oi);
        if oi > 0.0 {
            b2.push(oi);
            b3.push(li);
        }
        b4.push(oi.sqrt());
        b5.push(li.sqrt());
        o_log.push(oi.ln_1p());
        l_log.push(li.ln_1p());
    }

    // Phase 2: matched-only metrics (b2=om, b3=lm are dead afterwards).
    let c_matched = cosine(b2, b3);
    let f_cos_matched = fin(c_matched);
    let f_sa_matched = fin(angle_from_cos(c_matched));
    let f_pear_matched = fin(pearson(b3, b2));
    ranks_into(b2, idx0, tmp0);
    ranks_into(b3, idx0, tmp1);
    let f_spearman_m = fin(pearson(tmp0, tmp1));
    let f_canberra_m = {
        normalize_sum_into(b2, tmp0);
        normalize_sum_into(b3, tmp1);
        let mm = tmp0.len().min(tmp1.len());
        if mm > 0 {
            let mut s = 0.0f64;
            for i in 0..mm {
                let den = tmp0[i] + tmp1[i];
                if den > 0.0 {
                    s += (tmp0[i] - tmp1[i]).abs() / den;
                }
            }
            fin(s / mm as f64)
        } else {
            0.0
        }
    };
    let f_gini = fin(gini_with_buf(b2, tmp0) - gini_with_buf(l, tmp1));

    // Phase 3: log metrics (l_log dead afterwards; o_log kept for f_log_evid).
    let f_cos_log = fin(cosine(o_log, l_log));
    let f_pear_log = fin(pearson(l_log, o_log));

    // Phase 4: sqrt metrics (b4=o_sqrt, b5=l_sqrt dead afterwards).
    let c_sqrt = cosine(b4, b5);
    let f_cos_sqrt = fin(c_sqrt);
    let f_sa_sqrt = fin(angle_from_cos(c_sqrt));
    let f_manhattan_sqrt = {
        normalize_sum_into(b4, tmp0);
        normalize_sum_into(b5, tmp1);
        let mm = tmp0.len().min(tmp1.len());
        fin((0..mm).map(|i| (tmp0[i] - tmp1[i]).abs()).sum())
    };
    let f_bray_sqrt = {
        let omax = b4.iter().cloned().fold(0.0f64, f64::max);
        let lmax = b5.iter().cloned().fold(0.0f64, f64::max);
        if omax > 0.0 && lmax > 0.0 {
            let mut smin = 0.0f64;
            let mut smax = 0.0f64;
            for i in 0..b4.len().min(b5.len()) {
                let a = b4[i] / omax;
                let b = b5[i] / lmax;
                smin += a.min(b);
                smax += a.max(b);
            }
            if smax > 0.0 {
                fin(smin / smax)
            } else {
                0.0
            }
        } else {
            0.0
        }
    };

    // Phase 5: sum-normalized vectors (b2=on, b3=ln).
    normalize_sum_into(o, b2);
    normalize_sum_into(l, b3);

    // Phase 6: Spearman and footrule reusing ascending ranks (b4=ro, b5=rl; dead afterwards).
    ranks_into(o, idx0, b4);
    ranks_into(l, idx0, b5);
    let f_spearman = fin(pearson(b4, b5));
    let f_footrule = if n >= 2 {
        let disp: f64 = (0..n).map(|i| (b5[i] - b4[i]).abs()).sum();
        let denom = ((n * n) / 2) as f64;
        if denom > 0.0 {
            fin(1.0 - disp / denom)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Phase 7: raw cosine, Kendall, dots, recall, fused residual pass (b4=abs_diff).
    let c_raw = cosine(o, l);
    let f_sa = fin(angle_from_cos(c_raw));
    let f_kendall = kendall_tau_b(l, o);
    let dot_raw: f64 = (0..n).map(|i| l[i] * o[i]).sum();
    let f_dot_raw = fin(dot_raw);
    let m = b2.len().min(b3.len());
    let f_dot_norm = fin((0..m).map(|i| b2[i] * b3[i]).sum());
    let tot_l: f64 = l.iter().sum();
    let seen_l: f64 = (0..n).filter(|&i| o[i] > 0.0).map(|i| l[i]).sum();
    let f_recall = if tot_l > 0.0 {
        fin(seen_l / tot_l)
    } else {
        0.0
    };

    b4.clear();
    // Match `std::iter::Sum for f64` identity (`-0.0`) so empty sums stay bit-identical.
    let mut l1 = -0.0f64;
    let mut sq_sum = -0.0f64;
    let mut log_sq_sum = -0.0f64;
    let mut mae_w_sw = -0.0f64;
    let mut mae_w_num = -0.0f64;
    let mut max_res = 0.0f64;
    let mut cheby = 0.0f64;
    let mut mink_sum = -0.0f64;
    let mut bray_smin = -0.0f64;
    let mut bray_smax = -0.0f64;
    let mut canb_s = -0.0f64;
    let mut wave_s = -0.0f64;
    let mut chi_p_s = -0.0f64;
    let mut chi_s_s = -0.0f64;
    let mut div_s = -0.0f64;
    let mut bc_s = -0.0f64;
    let mut sqchord_s = -0.0f64;
    let mut harm_s = -0.0f64;
    for i in 0..m {
        let oi = b2[i];
        let li = b3[i];
        let diff = oi - li;
        let d = diff.abs();
        b4.push(d);
        l1 += d;
        let d2 = diff.powi(2);
        sq_sum += d2;
        log_sq_sum += (((li + 1e-3).log2()) - ((oi + 1e-3).log2())).powi(2);
        mae_w_sw += l[i];
        mae_w_num += l[i] * d;
        max_res = max_res.max(diff);
        cheby = cheby.max(d);
        mink_sum += d.powi(3);
        bray_smin += oi.min(li);
        bray_smax += oi.max(li);
        let den = oi + li;
        if den > 0.0 {
            canb_s += d / den;
            div_s += (diff / den).powi(2);
        } else {
            canb_s += 0.0;
            div_s += 0.0;
        }
        let mx = oi.max(li);
        if mx > 0.0 {
            wave_s += d / mx;
        } else {
            wave_s += 0.0;
        }
        chi_p_s += d2 / (li + EPS);
        chi_s_s += d2 / (den + EPS);
        bc_s += (oi * li).max(0.0).sqrt();
        sqchord_s += (oi.max(0.0).sqrt() - li.max(0.0).sqrt()).powi(2);
        harm_s += oi * li / (den + EPS);
    }
    let f_manhattan = fin(1.0 - 0.5 * l1);
    let f_rmsd = fin(if m == 0 {
        0.0
    } else {
        (sq_sum / m as f64).sqrt()
    });
    let f_mae = fin(if m == 0 { 0.0 } else { l1 / m as f64 });
    let f_mse_log = fin(if m == 0 { 0.0 } else { log_sq_sum / m as f64 });
    let f_mae_w = if mae_w_sw > 0.0 {
        fin(mae_w_num / mae_w_sw)
    } else {
        0.0
    };
    let f_q3 = quantile_select_lerp(b4, 0.75);
    let f_max_res = fin(max_res);
    let f_cheby = fin(cheby);
    let f_mink = fin(mink_sum.max(0.0).cbrt());
    let f_bray = if bray_smax > 0.0 {
        fin(bray_smin / bray_smax)
    } else {
        0.0
    };
    let f_canberra = fin(canb_s);
    let f_wave = fin(wave_s);
    let f_chi_p = fin(chi_p_s);
    let f_chi_s = fin(chi_s_s);
    let f_div = fin(2.0 * div_s);
    let f_bc = fin(bc_s);
    let f_hellinger = fin((1.0 - f_bc).max(0.0).sqrt());
    let f_sqchord = fin(sqchord_s);
    let f_harm = fin(2.0 * harm_s);

    // Presence sets as scalar counts.
    let max_o = o.iter().cloned().fold(0.0f64, f64::max);
    let mut jac_inter = 0usize;
    let mut jac_uni = 0usize;
    let mut dice_inter = 0usize;
    let mut dice_a = 0usize;
    let mut dice_b = 0usize;
    let mut max_l = 0.0f64;
    for i in 0..n {
        let lp = l[i] > 0.0;
        let op = o[i] > 0.0;
        let op_thr = o[i] > 0.01 * max_o && op;
        if lp && op_thr {
            jac_inter += 1;
        }
        if lp || op_thr {
            jac_uni += 1;
        }
        if lp && op {
            dice_inter += 1;
        }
        if lp {
            dice_a += 1;
        }
        if op {
            dice_b += 1;
        }
        max_l = max_l.max(l[i]);
    }
    let f_jaccard = if jac_uni > 0 {
        fin(jac_inter as f64 / jac_uni as f64)
    } else {
        0.0
    };
    let f_dice = if dice_a + dice_b > 0 {
        fin(2.0 * dice_inter as f64 / (dice_a + dice_b) as f64)
    } else {
        0.0
    };
    let f_wpear = weighted_pearson(l, o, l);
    let f_slope = if n >= 2 {
        let ml = mean(l);
        let mo = mean(o);
        let mut cov = 0.0f64;
        let mut var = 0.0f64;
        for i in 0..n {
            let dl = l[i] - ml;
            cov += dl * (o[i] - mo);
            var += dl * dl;
        }
        if var > 0.0 {
            fin(cov / var)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let f_wass = {
        let mz_n = n.min(e.frag_mz.len());
        if mz_n >= 2 {
            idx0.clear();
            idx0.extend(0..mz_n);
            idx0.sort_by(|&a, &b| e.frag_mz[a].total_cmp(&e.frag_mz[b]));
            let mut cumo = 0.0f64;
            let mut cuml = 0.0f64;
            let mut w = 0.0f64;
            for j in 0..mz_n - 1 {
                cumo += b2.get(idx0[j]).copied().unwrap_or(0.0);
                cuml += b3.get(idx0[j]).copied().unwrap_or(0.0);
                let dmz = (e.frag_mz[idx0[j + 1]] - e.frag_mz[idx0[j]]).abs();
                w += (cumo - cuml).abs() * dmz;
            }
            fin(w)
        } else {
            0.0
        }
    };
    let (tl, tl_len) = top3_pos(l);
    let (to, to_len) = top3_pos(o);
    let f_rank3 = {
        let mut inter = 0usize;
        for &ti in &tl[..tl_len] {
            if to[..to_len].contains(&ti) {
                inter += 1;
            }
        }
        fin(inter as f64 / 3.0)
    };
    let f_top1_match = match (argmax(l), argmax(o)) {
        (Some(a), Some(b)) if o[b] > 0.0 && l[a] > 0.0 && a == b => 1.0,
        _ => 0.0,
    };
    let f_top1_pred_obs = match argmax(l) {
        Some(a) if l[a] > 0.0 && o[a] > 0.0 => 1.0,
        _ => 0.0,
    };
    let f_top3_pred_obs = if tl_len == 0 {
        0.0
    } else {
        let cnt = tl[..tl_len].iter().filter(|&&i| o[i] > 0.0).count();
        fin(cnt as f64 / 3.0)
    };
    let f_strong_absent = if max_l > 0.0 {
        (0..n)
            .filter(|&i| l[i] >= 0.1 * max_l && o[i] == 0.0)
            .count() as f64
    } else {
        0.0
    };
    let f_frac_absent = {
        let np = e.n_predicted as f64;
        let nm = e.n_matched as f64;
        if np > 0.0 {
            fin((np - nm) / np)
        } else {
            0.0
        }
    };

    // Evidence scores reusing `dot_raw`, `o_log`, and `sq_sum` (m == n always).
    let f_log_dot = fin((1.0 + dot_raw).ln());
    let f_log_evid = fin((0..n).map(|i| b3[i] * o_log[i]).sum());
    let f_scribe = fin(-(sq_sum + EPS).ln());

    // Phase 8: area twins (b2=lk, b3=area, b4=dx/la, b5=area_full/aa).
    let kk = e.pred.len();
    b2.clear();
    b2.extend(e.pred.iter().map(|&x| x.max(0.0)));
    fill_dx(&e.axis, b4);
    b3.clear();
    for i in 0..kk {
        b3.push(if i < e.traces.len() {
            trapz_dx(b4, &e.traces[i])
        } else {
            0.0
        });
    }
    fill_dx(&e.axis_full, b4);
    b5.clear();
    for i in 0..kk {
        b5.push(if i < e.traces_full.len() {
            trapz_dx(b4, &e.traces_full[i])
        } else {
            0.0
        });
    }
    let c_area = cosine(b2, b3);
    let f_cos_area = fin(c_area);
    let f_pear_area = fin(pearson(b2, b3));
    let f_sa_area = fin(angle_from_cos(c_area));
    let f_cos_full = fin(cosine(b2, b5));

    normalize_sum_into(b2, b4); // la
    normalize_sum_into(b3, b5); // aa
    let dot_area: f64 = (0..kk).map(|i| b3[i] * b2[i]).sum();
    let f_log_dot_area = fin((1.0 + dot_area).ln());
    let f_log_evid_area = fin((0..kk).map(|i| b4[i] * b3[i].ln_1p()).sum());
    let f_scribe_area = fin(-((0..kk).map(|i| (b5[i] - b4[i]).powi(2)).sum::<f64>() + EPS).ln());

    // Stein-Scott weighted dot (reusing b2=wo, b3=wl).
    let f_stein = {
        let mz_n = n.min(e.frag_mz.len());
        if mz_n >= 1 {
            b2.clear();
            b3.clear();
            for i in 0..mz_n {
                let mz3 = e.frag_mz[i].max(0.0).powi(3);
                let op = if o[i] > 0.0 { o[i].powf(0.6) } else { 0.0 };
                let lp = if l[i] > 0.0 { l[i].powf(0.6) } else { 0.0 };
                b2.push(mz3 * op);
                b3.push(mz3 * lp);
            }
            fin(cosine(b2, b3))
        } else {
            0.0
        }
    };

    // High-ordinal cosine (0-alloc inline).
    let f_cos_hi_ord = {
        let (mut dot, mut na, mut nb, mut cnt) = (0.0, 0.0, 0.0, 0usize);
        for i in 0..n.min(e.ordinal.len()) {
            if e.ordinal[i] >= 3 {
                let oi = o[i];
                let li = l[i];
                dot += oi * li;
                na += oi * oi;
                nb += li * li;
                cnt += 1;
            }
        }
        if cnt >= 2 {
            fin(if na <= 0.0 || nb <= 0.0 {
                0.0
            } else {
                dot / (na.sqrt() * nb.sqrt())
            })
        } else {
            fin(c_raw)
        }
    };

    // Robust trimmed-cosine trajectory (0-alloc, reusing idx0 as `keep`).
    let (f_cos_trim1, f_cos_trim2, f_cos_trim3) = {
        let base = fin(c_raw);
        let mut trim = [base, base, base];
        idx0.clear();
        idx0.extend(0..n);
        for step in 0..3 {
            if idx0.len() <= 3 {
                break;
            }
            let (mut so, mut sl) = (0.0, 0.0);
            for &i in idx0.iter() {
                so += o[i];
                sl += l[i];
            }
            let mut worst = 0usize;
            let mut wd = -1.0f64;
            for (j, &i) in idx0.iter().enumerate() {
                let osj = if so > 0.0 { o[i] / so } else { o[i] };
                let lsj = if sl > 0.0 { l[i] / sl } else { l[i] };
                let d = (osj - lsj).abs();
                if d > wd {
                    wd = d;
                    worst = j;
                }
            }
            idx0.remove(worst);
            let mut ot_abs_sum = 0.0;
            let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
            for &i in idx0.iter() {
                let oi = o[i];
                let li = l[i];
                ot_abs_sum += oi.abs();
                dot += oi * li;
                na += oi * oi;
                nb += li * li;
            }
            if ot_abs_sum <= EPS {
                break;
            }
            let c = fin(if na <= 0.0 || nb <= 0.0 {
                0.0
            } else {
                dot / (na.sqrt() * nb.sqrt())
            });
            for value in trim.iter_mut().skip(step) {
                *value = c;
            }
        }
        (trim[0], trim[1], trim[2])
    };

    let vals = [
        f_cos_matched,
        f_cos_sqrt,
        f_cos_log,
        f_sa,
        f_sa_sqrt,
        f_sa_matched,
        f_pear_matched,
        f_pear_log,
        f_spearman,
        f_spearman_m,
        f_kendall,
        f_dot_raw,
        f_dot_norm,
        f_recall,
        f_manhattan,
        f_manhattan_sqrt,
        f_rmsd,
        f_mae,
        f_mse_log,
        f_mae_w,
        f_q3,
        f_max_res,
        f_cheby,
        f_mink,
        f_bray,
        f_bray_sqrt,
        f_canberra,
        f_canberra_m,
        f_wave,
        f_chi_p,
        f_chi_s,
        f_div,
        f_bc,
        f_hellinger,
        f_sqchord,
        f_harm,
        f_jaccard,
        f_dice,
        f_wpear,
        f_slope,
        f_gini,
        f_wass,
        f_footrule,
        f_rank3,
        f_top1_match,
        f_top1_pred_obs,
        f_top3_pred_obs,
        f_strong_absent,
        f_frac_absent,
        f_cos_area,
        f_pear_area,
        f_sa_area,
        f_cos_full,
        f_stein,
        f_log_dot,
        f_log_evid,
        f_scribe,
        f_log_dot_area,
        f_log_evid_area,
        f_scribe_area,
        f_cos_hi_ord,
        f_cos_trim1,
        f_cos_trim2,
        f_cos_trim3,
    ];
    out[..NAMES.len()].copy_from_slice(&vals);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::spectral_angle;

    fn old_quantile(v: &[f64], q: f64) -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let pos = q.clamp(0.0, 1.0) * (s.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if hi >= s.len() {
            return fin(s[s.len() - 1]);
        }
        fin(s[lo] + (s[hi] - s[lo]) * (pos - lo as f64))
    }

    fn old_ranks(v: &[f64]) -> Vec<f64> {
        let n = v.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0f64; n];
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let avg = (i + j) as f64 / 2.0 + 1.0;
            for &p in &idx[i..=j] {
                r[p] = avg;
            }
            i = j + 1;
        }
        r
    }

    fn old_gini(v: &[f64]) -> f64 {
        let mut x: Vec<f64> = v.iter().filter(|&&a| a >= 0.0).copied().collect();
        let n = x.len();
        if n == 0 {
            return 0.0;
        }
        let sum: f64 = x.iter().sum();
        if sum <= 0.0 {
            return 0.0;
        }
        x.sort_by(|a, b| a.total_cmp(b));
        let acc: f64 = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| (i as f64 + 1.0) * xi)
            .sum();
        fin(2.0 * acc / (n as f64 * sum) - (n as f64 + 1.0) / n as f64)
    }

    fn old_trapz(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len().min(y.len());
        if n < 2 {
            return 0.0;
        }
        let mut s = 0.0f64;
        for t in 0..n - 1 {
            s += 0.5 * (y[t] + y[t + 1]) * (x[t + 1] - x[t]);
        }
        fin(s).max(0.0)
    }

    fn old_topk_pos(v: &[f64], k: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..v.len()).filter(|&i| v[i] > 0.0).collect();
        idx.sort_by(|&a, &b| cmp_desc_nan_last_f64(v[a], v[b]));
        idx.truncate(k);
        idx
    }

    fn old_normalize_sum(v: &[f64]) -> Vec<f64> {
        let s: f64 = v.iter().sum();
        if s > 0.0 {
            v.iter().map(|x| x / s).collect()
        } else {
            v.to_vec()
        }
    }

    fn old_values(e: &Evidence) -> Vec<f64> {
        let n = e.pred.len().min(e.obs_apex.len());
        let l: Vec<f64> = e.pred[..n].iter().map(|&x| x.max(0.0)).collect();
        let o: Vec<f64> = e.obs_apex[..n].iter().map(|&x| x.max(0.0)).collect();
        let (mut om, mut lm) = (Vec::new(), Vec::new());
        for i in 0..n {
            if o[i] > 0.0 {
                om.push(o[i]);
                lm.push(l[i]);
            }
        }
        let on = old_normalize_sum(&o);
        let ln = old_normalize_sum(&l);
        let o_sqrt: Vec<f64> = o.iter().map(|&x| x.max(0.0).sqrt()).collect();
        let l_sqrt: Vec<f64> = l.iter().map(|&x| x.max(0.0).sqrt()).collect();
        let o_log: Vec<f64> = o.iter().map(|&x| x.max(0.0).ln_1p()).collect();
        let l_log: Vec<f64> = l.iter().map(|&x| x.max(0.0).ln_1p()).collect();
        let f_cos_matched = fin(cosine(&om, &lm));
        let f_cos_sqrt = fin(cosine(&o_sqrt, &l_sqrt));
        let f_cos_log = fin(cosine(&o_log, &l_log));
        let f_sa = fin(spectral_angle(&o, &l));
        let f_sa_sqrt = fin(spectral_angle(&o_sqrt, &l_sqrt));
        let f_sa_matched = fin(spectral_angle(&om, &lm));
        let f_pear_matched = fin(pearson(&lm, &om));
        let f_pear_log = fin(pearson(&l_log, &o_log));
        let f_spearman = fin(pearson(&old_ranks(&o), &old_ranks(&l)));
        let f_spearman_m = fin(pearson(&old_ranks(&om), &old_ranks(&lm)));
        let f_kendall = kendall_tau_b(&l, &o);
        let f_dot_raw = fin((0..n).map(|i| l[i] * o[i]).sum());
        let f_dot_norm = fin((0..on.len().min(ln.len())).map(|i| on[i] * ln[i]).sum());
        let tot_l: f64 = l.iter().sum();
        let seen_l: f64 = (0..n).filter(|&i| o[i] > 0.0).map(|i| l[i]).sum();
        let f_recall = if tot_l > 0.0 {
            fin(seen_l / tot_l)
        } else {
            0.0
        };
        let m = on.len().min(ln.len());
        let abs_diff: Vec<f64> = (0..m).map(|i| (on[i] - ln[i]).abs()).collect();
        let l1: f64 = abs_diff.iter().sum();
        let f_manhattan = fin(1.0 - 0.5 * l1);
        let osn = old_normalize_sum(&o_sqrt);
        let lsn = old_normalize_sum(&l_sqrt);
        let f_manhattan_sqrt = fin((0..osn.len().min(lsn.len()))
            .map(|i| (osn[i] - lsn[i]).abs())
            .sum());
        let sq_diff: Vec<f64> = (0..m).map(|i| (on[i] - ln[i]).powi(2)).collect();
        let f_rmsd = fin(mean(&sq_diff).sqrt());
        let f_mae = fin(mean(&abs_diff));
        let log_sq: Vec<f64> = (0..m)
            .map(|i| (((ln[i] + 1e-3).log2()) - ((on[i] + 1e-3).log2())).powi(2))
            .collect();
        let f_mse_log = fin(mean(&log_sq));
        let f_mae_w = {
            let sw: f64 = (0..m).map(|i| l[i]).sum();
            if sw > 0.0 {
                fin((0..m).map(|i| l[i] * abs_diff[i]).sum::<f64>() / sw)
            } else {
                0.0
            }
        };
        let f_q3 = old_quantile(&abs_diff, 0.75);
        let f_max_res = fin((0..m).map(|i| on[i] - ln[i]).fold(0.0f64, f64::max));
        let f_cheby = fin(abs_diff.iter().cloned().fold(0.0f64, f64::max));
        let f_mink = fin(abs_diff
            .iter()
            .map(|&d| d.powi(3))
            .sum::<f64>()
            .max(0.0)
            .cbrt());
        let f_bray = {
            let (mut smin, mut smax) = (0.0f64, 0.0f64);
            for i in 0..m {
                smin += on[i].min(ln[i]);
                smax += on[i].max(ln[i]);
            }
            if smax > 0.0 {
                fin(smin / smax)
            } else {
                0.0
            }
        };
        let f_bray_sqrt = {
            let omax = o_sqrt.iter().cloned().fold(0.0f64, f64::max);
            let lmax = l_sqrt.iter().cloned().fold(0.0f64, f64::max);
            if omax > 0.0 && lmax > 0.0 {
                let (mut smin, mut smax) = (0.0f64, 0.0f64);
                for i in 0..o_sqrt.len().min(l_sqrt.len()) {
                    let a = o_sqrt[i] / omax;
                    let b = l_sqrt[i] / lmax;
                    smin += a.min(b);
                    smax += a.max(b);
                }
                if smax > 0.0 {
                    fin(smin / smax)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        };
        let f_canberra = fin((0..m)
            .map(|i| {
                let den = on[i] + ln[i];
                if den > 0.0 {
                    (on[i] - ln[i]).abs() / den
                } else {
                    0.0
                }
            })
            .sum());
        let f_canberra_m = {
            let onm = old_normalize_sum(&om);
            let lnm = old_normalize_sum(&lm);
            let mm = onm.len().min(lnm.len());
            if mm > 0 {
                fin((0..mm)
                    .map(|i| {
                        let den = onm[i] + lnm[i];
                        if den > 0.0 {
                            (onm[i] - lnm[i]).abs() / den
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / mm as f64)
            } else {
                0.0
            }
        };
        let f_wave = fin((0..m)
            .map(|i| {
                let mx = on[i].max(ln[i]);
                if mx > 0.0 {
                    (on[i] - ln[i]).abs() / mx
                } else {
                    0.0
                }
            })
            .sum());
        let f_chi_p = fin((0..m)
            .map(|i| (on[i] - ln[i]).powi(2) / (ln[i] + EPS))
            .sum());
        let f_chi_s = fin((0..m)
            .map(|i| (on[i] - ln[i]).powi(2) / (on[i] + ln[i] + EPS))
            .sum());
        let f_div = fin(2.0
            * (0..m)
                .map(|i| {
                    let den = on[i] + ln[i];
                    if den > 0.0 {
                        ((on[i] - ln[i]) / den).powi(2)
                    } else {
                        0.0
                    }
                })
                .sum::<f64>());
        let f_bc = fin((0..m).map(|i| (on[i] * ln[i]).max(0.0).sqrt()).sum());
        let f_hellinger = fin((1.0 - f_bc).max(0.0).sqrt());
        let f_sqchord = fin((0..m)
            .map(|i| (on[i].max(0.0).sqrt() - ln[i].max(0.0).sqrt()).powi(2))
            .sum());
        let f_harm = fin(2.0
            * (0..m)
                .map(|i| on[i] * ln[i] / (on[i] + ln[i] + EPS))
                .sum::<f64>());
        let max_o = o.iter().cloned().fold(0.0f64, f64::max);
        let set_pred: Vec<bool> = (0..n).map(|i| l[i] > 0.0).collect();
        let set_obs_thr: Vec<bool> = (0..n).map(|i| o[i] > 0.01 * max_o && o[i] > 0.0).collect();
        let set_obs: Vec<bool> = (0..n).map(|i| o[i] > 0.0).collect();
        let f_jaccard = {
            let inter = (0..n).filter(|&i| set_pred[i] && set_obs_thr[i]).count();
            let uni = (0..n).filter(|&i| set_pred[i] || set_obs_thr[i]).count();
            if uni > 0 {
                fin(inter as f64 / uni as f64)
            } else {
                0.0
            }
        };
        let f_dice = {
            let inter = (0..n).filter(|&i| set_pred[i] && set_obs[i]).count();
            let a = set_pred.iter().filter(|&&b| b).count();
            let b = set_obs.iter().filter(|&&b| b).count();
            if a + b > 0 {
                fin(2.0 * inter as f64 / (a + b) as f64)
            } else {
                0.0
            }
        };
        let f_wpear = weighted_pearson(&l, &o, &l);
        let f_slope = if n >= 2 {
            let ml = mean(&l);
            let mo = mean(&o);
            let (mut cov, mut var) = (0.0f64, 0.0f64);
            for i in 0..n {
                let dl = l[i] - ml;
                cov += dl * (o[i] - mo);
                var += dl * dl;
            }
            if var > 0.0 {
                fin(cov / var)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let f_gini = fin(old_gini(&om) - old_gini(&l));
        let f_wass = {
            let mz_n = n.min(e.frag_mz.len());
            if mz_n >= 2 {
                let mut idx: Vec<usize> = (0..mz_n).collect();
                idx.sort_by(|&a, &b| e.frag_mz[a].total_cmp(&e.frag_mz[b]));
                let (mut cumo, mut cuml, mut w) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..mz_n - 1 {
                    cumo += on.get(idx[j]).copied().unwrap_or(0.0);
                    cuml += ln.get(idx[j]).copied().unwrap_or(0.0);
                    w += (cumo - cuml).abs() * (e.frag_mz[idx[j + 1]] - e.frag_mz[idx[j]]).abs();
                }
                fin(w)
            } else {
                0.0
            }
        };
        let f_footrule = if n >= 2 {
            let neg_l: Vec<f64> = l.iter().map(|&x| -x).collect();
            let neg_o: Vec<f64> = o.iter().map(|&x| -x).collect();
            let rl = old_ranks(&neg_l);
            let ro = old_ranks(&neg_o);
            let disp: f64 = (0..n).map(|i| (rl[i] - ro[i]).abs()).sum();
            let denom = ((n * n) / 2) as f64;
            if denom > 0.0 {
                fin(1.0 - disp / denom)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let f_rank3 = {
            let tl = old_topk_pos(&l, 3);
            let to = old_topk_pos(&o, 3);
            fin(tl.iter().filter(|i| to.contains(i)).count() as f64 / 3.0)
        };
        let f_top1_match = match (argmax(&l), argmax(&o)) {
            (Some(a), Some(b)) if o[b] > 0.0 && l[a] > 0.0 && a == b => 1.0,
            _ => 0.0,
        };
        let f_top1_pred_obs = match argmax(&l) {
            Some(a) if l[a] > 0.0 && o[a] > 0.0 => 1.0,
            _ => 0.0,
        };
        let f_top3_pred_obs = {
            let tl = old_topk_pos(&l, 3);
            if tl.is_empty() {
                0.0
            } else {
                fin(tl.iter().filter(|&&i| o[i] > 0.0).count() as f64 / 3.0)
            }
        };
        let max_l = l.iter().cloned().fold(0.0f64, f64::max);
        let f_strong_absent = if max_l > 0.0 {
            (0..n)
                .filter(|&i| l[i] >= 0.1 * max_l && o[i] == 0.0)
                .count() as f64
        } else {
            0.0
        };
        let f_frac_absent = if e.n_predicted > 0 {
            fin((e.n_predicted as f64 - e.n_matched as f64) / e.n_predicted as f64)
        } else {
            0.0
        };
        let kk = e.pred.len();
        let lk: Vec<f64> = e.pred.iter().map(|&x| x.max(0.0)).collect();
        let area: Vec<f64> = (0..kk)
            .map(|i| {
                if i < e.traces.len() {
                    old_trapz(&e.axis, &e.traces[i])
                } else {
                    0.0
                }
            })
            .collect();
        let area_full: Vec<f64> = (0..kk)
            .map(|i| {
                if i < e.traces_full.len() {
                    old_trapz(&e.axis_full, &e.traces_full[i])
                } else {
                    0.0
                }
            })
            .collect();
        let f_cos_area = fin(cosine(&lk, &area));
        let f_pear_area = fin(pearson(&lk, &area));
        let f_sa_area = fin(spectral_angle(&lk, &area));
        let f_cos_full = fin(cosine(&lk, &area_full));
        let f_stein = {
            let mz_n = n.min(e.frag_mz.len());
            if mz_n >= 1 {
                let wo: Vec<f64> = (0..mz_n)
                    .map(|i| e.frag_mz[i].max(0.0).powi(3) * o[i].max(0.0).powf(0.6))
                    .collect();
                let wl: Vec<f64> = (0..mz_n)
                    .map(|i| e.frag_mz[i].max(0.0).powi(3) * l[i].max(0.0).powf(0.6))
                    .collect();
                fin(cosine(&wo, &wl))
            } else {
                0.0
            }
        };
        let dot_raw: f64 = (0..n).map(|i| o[i] * l[i]).sum();
        let f_log_dot = fin((1.0 + dot_raw).ln());
        let f_log_evid = fin((0..n).map(|i| ln[i] * o[i].ln_1p()).sum());
        let f_scribe = fin(-((0..n).map(|i| (on[i] - ln[i]).powi(2)).sum::<f64>() + EPS).ln());
        let la = old_normalize_sum(&lk);
        let aa = old_normalize_sum(&area);
        let f_log_dot_area = fin((1.0 + (0..kk).map(|i| area[i] * lk[i]).sum::<f64>()).ln());
        let f_log_evid_area = fin((0..kk).map(|i| la[i] * area[i].ln_1p()).sum());
        let f_scribe_area =
            fin(-((0..kk).map(|i| (aa[i] - la[i]).powi(2)).sum::<f64>() + EPS).ln());
        let f_cos_hi_ord = {
            let keep: Vec<usize> = (0..n)
                .filter(|&i| i < e.ordinal.len() && e.ordinal[i] >= 3)
                .collect();
            if keep.len() >= 2 {
                let oh: Vec<f64> = keep.iter().map(|&i| o[i]).collect();
                let lh: Vec<f64> = keep.iter().map(|&i| l[i]).collect();
                fin(cosine(&oh, &lh))
            } else {
                fin(cosine(&o, &l))
            }
        };
        let (f_cos_trim1, f_cos_trim2, f_cos_trim3) = {
            let base = fin(cosine(&o, &l));
            let mut out = [base, base, base];
            let mut keep: Vec<usize> = (0..n).collect();
            for step in 0..3 {
                if keep.len() <= 3 {
                    break;
                }
                let os: Vec<f64> = keep.iter().map(|&i| o[i]).collect();
                let ls: Vec<f64> = keep.iter().map(|&i| l[i]).collect();
                let osn = old_normalize_sum(&os);
                let lsn = old_normalize_sum(&ls);
                let (mut worst, mut wd) = (0usize, -1.0f64);
                for j in 0..keep.len() {
                    let d = (osn[j] - lsn[j]).abs();
                    if d > wd {
                        wd = d;
                        worst = j;
                    }
                }
                keep.remove(worst);
                let ot: Vec<f64> = keep.iter().map(|&i| o[i]).collect();
                let lt: Vec<f64> = keep.iter().map(|&i| l[i]).collect();
                if ot.iter().map(|x| x.abs()).sum::<f64>() <= EPS {
                    break;
                }
                let c = fin(cosine(&ot, &lt));
                for value in out.iter_mut().skip(step) {
                    *value = c;
                }
            }
            (out[0], out[1], out[2])
        };
        vec![
            f_cos_matched,
            f_cos_sqrt,
            f_cos_log,
            f_sa,
            f_sa_sqrt,
            f_sa_matched,
            f_pear_matched,
            f_pear_log,
            f_spearman,
            f_spearman_m,
            f_kendall,
            f_dot_raw,
            f_dot_norm,
            f_recall,
            f_manhattan,
            f_manhattan_sqrt,
            f_rmsd,
            f_mae,
            f_mse_log,
            f_mae_w,
            f_q3,
            f_max_res,
            f_cheby,
            f_mink,
            f_bray,
            f_bray_sqrt,
            f_canberra,
            f_canberra_m,
            f_wave,
            f_chi_p,
            f_chi_s,
            f_div,
            f_bc,
            f_hellinger,
            f_sqchord,
            f_harm,
            f_jaccard,
            f_dice,
            f_wpear,
            f_slope,
            f_gini,
            f_wass,
            f_footrule,
            f_rank3,
            f_top1_match,
            f_top1_pred_obs,
            f_top3_pred_obs,
            f_strong_absent,
            f_frac_absent,
            f_cos_area,
            f_pear_area,
            f_sa_area,
            f_cos_full,
            f_stein,
            f_log_dot,
            f_log_evid,
            f_scribe,
            f_log_dot_area,
            f_log_evid_area,
            f_scribe_area,
            f_cos_hi_ord,
            f_cos_trim1,
            f_cos_trim2,
            f_cos_trim3,
        ]
    }

    #[test]
    fn similarity_values_match_reference_bit_for_bit() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![99.0; NAMES.len()];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for &n in &[0usize, 1, 2, 3, 4, 8, 20, 40] {
            let pred: Vec<f64> = (0..n)
                .map(|i| match i % 7 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 2.5,
                    3 => 2.5,
                    4 => f64::NAN,
                    5 => 1.0,
                    _ => (i + 1) as f64 * 0.4,
                })
                .collect();
            let obs: Vec<f64> = (0..n)
                .map(|i| match i % 6 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => 3.0,
                    4 => 3.0,
                    _ => (i + 2) as f64 * 1.1,
                })
                .collect();
            let axis: Vec<f64> = (0..5).map(|t| t as f64 * f64::MIN_POSITIVE).collect();
            let traces: Vec<Vec<f64>> = (0..n)
                .map(|i| vec![0.0, i as f64, (i + 1) as f64, i as f64, 0.0])
                .collect();
            let e = Evidence {
                axis: axis.clone(),
                traces: traces.clone(),
                axis_full: axis,
                traces_full: traces,
                pred,
                obs_apex: obs,
                is_b: vec![false; n],
                ordinal: (0..n).map(|i| (i % 5 + 1) as u32).collect(),
                frag_charge: vec![1; n],
                frag_mz: (0..n).map(|i| 200.0 + (n - i) as f64 * 17.5).collect(),
                frag_obs_mz: vec![0.0; n],
                mass_err_ppm: vec![0.0; n],
                apex_idx: 2,
                ref_profile: vec![],
                ref_profile_full: vec![],
                pair_stats: None,
                apex_rt: 0.0,
                rt_pred_cal: 0.0,
                rt_lo: f64::NAN,
                rt_hi: f64::NAN,
                rt_w_global: f64::NAN,
                rt_err: 0.0,
                gradient: 1.0,
                precursor_mz: 0.0,
                charge: 2,
                seq_len: 8,
                n_matched: (n / 2) as i32,
                n_predicted: n as i32,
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
            assert_eq!(bits(&out), bits(&old_values(&e)), "n={n}");
        }
        // Crafted f_q3 check where lerp order differs from convex combination.
        let mut qbuf = vec![0.0, 0.1, 0.3, 1.0 / 3.0];
        let want_q = old_quantile(&qbuf, 0.75);
        let got_q = quantile_select_lerp(&mut qbuf, 0.75);
        assert_eq!(got_q.to_bits(), want_q.to_bits());
    }
}
