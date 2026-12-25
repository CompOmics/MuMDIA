//! Extended feature family: fixed-window integrated evidence.
//!
//! At low ion counts (single-cell Astral, tens of counts per fragment peak) a fragment
//! is sampled in one scan and missing from the next, so the single apex scan and an
//! elution peak bounded on that noisy trace (often 1-2 scans) both read Poisson noise.
//! These features sum every fragment over a FIXED window of the apex +-k scans of the
//! full extracted axis (k = 1, 2, 3), independent of the detected peak bounds, and score
//! the summed spectrum against the library: agreement, fragment coverage, intensity, and
//! how many scans of the window carry several fragments at once.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in the same
//! order. Every value is finite; degenerate cases return 0.0.
use super::entropy;
use super::Evidence;
use crate::stats::{cmp_desc_nan_last_f64, fin};

const KS: [usize; 3] = [1, 2, 3];
const STACK_FRAGS: usize = 32;

pub const NAMES: &[&str] = &[
    "wf1_cos_sqrt",
    "wf1_pearson",
    "wf1_pearson_sqrt",
    "wf1_nfrag",
    "wf1_predw_cov",
    "wf1_top3_cov",
    "wf1_logsum",
    "wf1_scans_ge2",
    "wf1_scans_ge3",
    "wf1_occ_mean",
    "wf1_entropy_sim",
    "wf2_cos_sqrt",
    "wf2_pearson",
    "wf2_pearson_sqrt",
    "wf2_nfrag",
    "wf2_predw_cov",
    "wf2_top3_cov",
    "wf2_logsum",
    "wf2_scans_ge2",
    "wf2_scans_ge3",
    "wf2_occ_mean",
    "wf2_entropy_sim",
    "wf3_cos_sqrt",
    "wf3_pearson",
    "wf3_pearson_sqrt",
    "wf3_nfrag",
    "wf3_predw_cov",
    "wf3_top3_cov",
    "wf3_logsum",
    "wf3_scans_ge2",
    "wf3_scans_ge3",
    "wf3_occ_mean",
    "wf3_entropy_sim",
    "wf_contrast",
];

const PER_K: usize = 11;

/// Index of the scan of `axis` nearest `rt` (first on a tie).
fn nearest(axis: &[f64], rt: f64) -> usize {
    let mut best = 0;
    let mut d = f64::INFINITY;
    for (i, &a) in axis.iter().enumerate() {
        let di = (a - rt).abs();
        if di < d {
            d = di;
            best = i;
        }
    }
    best
}

/// Identical operations to `stats.rs::centre_into` and `stats::pearson_vs`.
fn centre_into(a: &[f64], out: &mut [f64]) -> f64 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    let m = a.iter().sum::<f64>() / n as f64;
    let mut va = 0.0;
    for (dst, &x) in out.iter_mut().zip(a) {
        let dx = x - m;
        *dst = dx;
        va += dx * dx;
    }
    va
}

fn pearson_precentered(a: &[f64], d_r: &[f64], va_r: f64) -> f64 {
    let n = a.len();
    if n < 2 {
        return 0.0;
    }
    let ma = a.iter().sum::<f64>() / n as f64;
    let (mut cov, mut va) = (0.0, 0.0);
    for (&x, &db) in a.iter().zip(d_r) {
        let da = x - ma;
        cov += da * db;
        va += da * da;
    }
    if va <= 0.0 || va_r <= 0.0 {
        0.0
    } else {
        cov / (va.sqrt() * va_r.sqrt())
    }
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let n_f = e.pred.len().min(e.traces_full.len());
    let n_t = e.axis_full.len();
    if n_f == 0 || n_t == 0 || e.traces_full[..n_f].iter().any(|t| t.len() != n_t) {
        out[..NAMES.len()].fill(0.0);
        return;
    }
    if n_f <= STACK_FRAGS {
        let mut order = [0usize; STACK_FRAGS];
        let mut pred = [0.0f64; STACK_FRAGS];
        let mut pred_sqrt = [0.0f64; STACK_FRAGS];
        let mut pred_sqrt_norm = [0.0f64; STACK_FRAGS];
        let mut pred_c_d = [0.0f64; STACK_FRAGS];
        let mut pred_sqrt_c_d = [0.0f64; STACK_FRAGS];
        let mut summed = [0.0f64; STACK_FRAGS];
        let mut sq = [0.0f64; STACK_FRAGS];
        values_with_bufs(
            e,
            n_f,
            n_t,
            &mut order[..n_f],
            &mut pred[..n_f],
            &mut pred_sqrt[..n_f],
            &mut pred_sqrt_norm[..n_f],
            &mut pred_c_d[..n_f],
            &mut pred_sqrt_c_d[..n_f],
            &mut summed[..n_f],
            &mut sq[..n_f],
            out,
        );
    } else {
        scratch.idx0.resize(n_f, 0);
        scratch.f0.resize(n_f, 0.0);
        scratch.f1.resize(n_f, 0.0);
        scratch.f2.resize(n_f, 0.0);
        scratch.f3.resize(n_f, 0.0);
        scratch.f4.resize(n_f, 0.0);
        scratch.f5.resize(n_f, 0.0);
        scratch.f6.resize(n_f, 0.0);
        values_with_bufs(
            e,
            n_f,
            n_t,
            &mut scratch.idx0[..n_f],
            &mut scratch.f0[..n_f],
            &mut scratch.f1[..n_f],
            &mut scratch.f2[..n_f],
            &mut scratch.f3[..n_f],
            &mut scratch.f4[..n_f],
            &mut scratch.f5[..n_f],
            &mut scratch.f6[..n_f],
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn values_with_bufs(
    e: &Evidence,
    n_f: usize,
    n_t: usize,
    order: &mut [usize],
    pred: &mut [f64],
    pred_sqrt: &mut [f64],
    pred_sqrt_norm: &mut [f64],
    pred_c_d: &mut [f64],
    pred_sqrt_c_d: &mut [f64],
    summed: &mut [f64],
    sq: &mut [f64],
    out: &mut [f64],
) {
    let ia = nearest(&e.axis_full, e.apex_rt);
    // Fragments by descending predicted intensity (stable on ties), so "top 3" is the
    // library's three most intense.
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    order.sort_by(|&a, &b| cmp_desc_nan_last_f64(e.pred[a], e.pred[b]));
    let mut psum = 0.0f64;
    let mut pred_sqrt_nb = 0.0f64;
    for (pos, &f) in order.iter().enumerate() {
        let p = e.pred[f].max(0.0);
        let ps = p.sqrt();
        pred[pos] = p;
        pred_sqrt[pos] = ps;
        psum += p;
        pred_sqrt_nb += ps * ps;
    }
    let pred_sqrt_norm2 = pred_sqrt_nb.sqrt();
    let h_pred = entropy::precompute_sumnorm_entropy(pred_sqrt, pred_sqrt_norm).map(|(h, _)| h);
    let pred_c_va = centre_into(pred, pred_c_d);
    let pred_sqrt_c_va = centre_into(pred_sqrt, pred_sqrt_c_d);

    // Per-scan non-zero fragment counts once across the widest window (apex +- 3).
    let w0 = ia.saturating_sub(3);
    let w1 = (ia + 4).min(n_t);
    let mut scan_nz = [0usize; 7];
    for f in 0..n_f {
        for (dst, &x) in scan_nz.iter_mut().zip(e.traces_full[f][w0..w1].iter()) {
            *dst += usize::from(x > 0.0);
        }
    }

    for (ki, &k) in KS.iter().enumerate() {
        let i0 = ia.saturating_sub(k);
        let i1 = (ia + k + 1).min(n_t);
        let mut total = 0.0f64;
        let mut n_present = 0usize;
        let mut predw_num = 0.0f64;
        let mut top3 = 0usize;
        let mut occ_sum = 0.0f64;
        for (pos, &f) in order.iter().enumerate() {
            let mut s = 0.0f64;
            let mut cnt = 0usize;
            for &x in &e.traces_full[f][i0..i1] {
                s += x.max(0.0);
                cnt += usize::from(x > 0.0);
            }
            summed[pos] = s;
            sq[pos] = s.sqrt();
            total += s;
            if s > 0.0 {
                n_present += 1;
                predw_num += pred[pos];
                if pos < 3 {
                    top3 += 1;
                }
                occ_sum += cnt as f64;
            }
        }
        let predw_cov = if psum > 0.0 { predw_num / psum } else { 0.0 };
        let mut ge2 = 0usize;
        let mut ge3 = 0usize;
        for &c in &scan_nz[(i0 - w0)..(i1 - w0)] {
            ge2 += usize::from(c >= 2);
            ge3 += usize::from(c >= 3);
        }
        let occ_mean = if n_present == 0 {
            0.0
        } else {
            occ_sum / n_present as f64
        };
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        for (&a, &b) in sq.iter().zip(pred_sqrt.iter()) {
            dot += a * b;
            na += a * a;
        }
        let cos_sqrt = if na <= 0.0 || pred_sqrt_nb <= 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * pred_sqrt_norm2)
        };
        let pearson_raw = pearson_precentered(summed, pred_c_d, pred_c_va);
        let pearson_sq = pearson_precentered(sq, pred_sqrt_c_d, pred_sqrt_c_va);
        let ent = if total > 0.0 {
            match h_pred {
                Some(hl) => entropy::entropy_sim_from_precomputed_rhs(sq, pred_sqrt_norm, hl),
                None => 0.0,
            }
        } else {
            0.0
        };
        let base = ki * PER_K;
        out[base] = fin(cos_sqrt);
        out[base + 1] = fin(pearson_raw);
        out[base + 2] = fin(pearson_sq);
        out[base + 3] = fin(n_present as f64);
        out[base + 4] = fin(predw_cov);
        out[base + 5] = fin(top3 as f64);
        out[base + 6] = fin(total.ln_1p());
        out[base + 7] = fin(ge2 as f64);
        out[base + 8] = fin(ge3 as f64);
        out[base + 9] = fin(occ_mean);
        out[base + 10] = fin(ent);
    }
    // Contrast: summed signal in apex +-2 against the flanks +-3..+-6.
    let tot_at = |t: usize| -> f64 { (0..n_f).map(|f| e.traces_full[f][t].max(0.0)).sum() };
    let inner: f64 = (ia.saturating_sub(2)..(ia + 3).min(n_t)).map(tot_at).sum();
    let left: f64 = (ia.saturating_sub(6)..ia.saturating_sub(2))
        .map(tot_at)
        .sum();
    let right: f64 = ((ia + 3).min(n_t)..(ia + 7).min(n_t)).map(tot_at).sum();
    out[33] = fin(inner.ln_1p() - (left + right).ln_1p());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{cosine, pearson};

    fn old_values(e: &Evidence) -> Vec<f64> {
        let n_f = e.pred.len().min(e.traces_full.len());
        let n_t = e.axis_full.len();
        if n_f == 0 || n_t == 0 || e.traces_full[..n_f].iter().any(|t| t.len() != n_t) {
            return vec![0.0; NAMES.len()];
        }
        let ia = nearest(&e.axis_full, e.apex_rt);
        let mut order: Vec<usize> = (0..n_f).collect();
        order.sort_by(|&a, &b| cmp_desc_nan_last_f64(e.pred[a], e.pred[b]));
        let pred: Vec<f64> = order.iter().map(|&f| e.pred[f].max(0.0)).collect();
        let psum: f64 = pred.iter().sum();
        let pred_sqrt: Vec<f64> = pred.iter().map(|x| x.sqrt()).collect();
        let mut out = Vec::with_capacity(NAMES.len());
        for k in KS {
            let i0 = ia.saturating_sub(k);
            let i1 = (ia + k + 1).min(n_t);
            let summed: Vec<f64> = order
                .iter()
                .map(|&f| e.traces_full[f][i0..i1].iter().map(|x| x.max(0.0)).sum())
                .collect();
            let sq: Vec<f64> = summed.iter().map(|x| x.sqrt()).collect();
            let present: Vec<bool> = summed.iter().map(|&x| x > 0.0).collect();
            let n_present = present.iter().filter(|&&p| p).count();
            let predw_cov = if psum > 0.0 {
                pred.iter()
                    .zip(&present)
                    .filter(|(_, &p)| p)
                    .map(|(x, _)| x)
                    .sum::<f64>()
                    / psum
            } else {
                0.0
            };
            let top3 = present.iter().take(3).filter(|&&p| p).count();
            let total: f64 = summed.iter().sum();
            let mut ge2 = 0usize;
            let mut ge3 = 0usize;
            for t in i0..i1 {
                let c = order.iter().filter(|&&f| e.traces_full[f][t] > 0.0).count();
                ge2 += usize::from(c >= 2);
                ge3 += usize::from(c >= 3);
            }
            let occ: Vec<f64> = order
                .iter()
                .zip(&present)
                .filter(|(_, &p)| p)
                .map(|(&f, _)| {
                    e.traces_full[f][i0..i1]
                        .iter()
                        .filter(|&&x| x > 0.0)
                        .count() as f64
                })
                .collect();
            let occ_mean = if occ.is_empty() {
                0.0
            } else {
                occ.iter().sum::<f64>() / occ.len() as f64
            };
            let ent = if total > 0.0 {
                entropy::spectral_entropy_similarity_sqrt(&summed, &pred)
            } else {
                0.0
            };
            let vals = [
                cosine(&sq, &pred_sqrt),
                pearson(&summed, &pred),
                pearson(&sq, &pred_sqrt),
                n_present as f64,
                predw_cov,
                top3 as f64,
                total.ln_1p(),
                ge2 as f64,
                ge3 as f64,
                occ_mean,
                ent,
            ];
            out.extend(vals.iter().map(|&v| fin(v)));
        }
        let tot_at = |t: usize| -> f64 { (0..n_f).map(|f| e.traces_full[f][t].max(0.0)).sum() };
        let inner: f64 = (ia.saturating_sub(2)..(ia + 3).min(n_t)).map(tot_at).sum();
        let left: f64 = (ia.saturating_sub(6)..ia.saturating_sub(2))
            .map(tot_at)
            .sum();
        let right: f64 = ((ia + 3).min(n_t)..(ia + 7).min(n_t)).map(tot_at).sum();
        out.push(fin(inner.ln_1p() - (left + right).ln_1p()));
        out
    }

    fn make_ev(
        axis_full: Vec<f64>,
        traces_full: Vec<Vec<f64>>,
        pred: Vec<f64>,
        apex_rt: f64,
    ) -> Evidence {
        Evidence {
            axis: vec![],
            traces: vec![],
            axis_full,
            traces_full,
            pred,
            obs_apex: vec![],
            is_b: vec![],
            ordinal: vec![],
            frag_charge: vec![],
            frag_mz: vec![],
            frag_obs_mz: vec![],
            mass_err_ppm: vec![],
            apex_idx: 0,
            ref_profile: vec![],
            ref_profile_full: vec![],
            pair_stats: None,
            apex_rt,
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
    fn window_values_match_reference_bit_for_bit() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![99.0; NAMES.len()];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for &n_f in &[0usize, 1, 2, 4, 32, 33, 40] {
            for &n_t in &[0usize, 1, 3, 7, 15, 20] {
                let axis: Vec<f64> = (0..n_t).map(|t| t as f64).collect();
                let pred: Vec<f64> = (0..n_f)
                    .map(|f| match f % 7 {
                        0 => 0.0,
                        1 => -1.5,
                        2 => f64::NAN,
                        3 => 2.0,
                        4 => 2.0,
                        5 => f64::INFINITY,
                        _ => (f + 1) as f64 * 0.3,
                    })
                    .collect();
                let traces: Vec<Vec<f64>> = (0..n_f)
                    .map(|f| {
                        (0..n_t)
                            .map(|t| {
                                if (f + t) % 3 == 0 {
                                    0.0
                                } else {
                                    ((f * 7 + t * 3) % 13) as f64 * 0.7 - 0.5
                                }
                            })
                            .collect()
                    })
                    .collect();
                for &ia in &[0usize, n_t / 2, n_t.saturating_sub(1)] {
                    let e = make_ev(axis.clone(), traces.clone(), pred.clone(), ia as f64);
                    out.fill(99.0);
                    values_into(&e, &mut scratch, &mut out);
                    assert_eq!(
                        bits(&out),
                        bits(&old_values(&e)),
                        "n_f={n_f} n_t={n_t} ia={ia}"
                    );
                }
            }
        }
    }

    #[test]
    fn window_contrast_matches_original_order_bit_for_bit() {
        let axis: Vec<f64> = (0..15).map(|t| t as f64).collect();
        let pred = vec![1.0, 1.0, 1.0, 1.0];
        let mut traces = vec![vec![0.0; 15]; 4];
        traces[0][6] = 1e16;
        traces[1][6] = 1.0;
        traces[2][7] = 1.0;
        traces[3][8] = 1.0;
        let e = make_ev(axis, traces, pred, 7.0);
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![0.0; NAMES.len()];
        values_into(&e, &mut scratch, &mut out);
        assert_eq!(out[33].to_bits(), old_values(&e)[33].to_bits());
    }
}
