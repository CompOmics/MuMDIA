//! Extended feature family: entropy.
//!
//! Spectral-entropy / information-divergence between the sum-normalized
//! observed-apex distribution `o` and the library (predicted) distribution `l`,
//! plus standalone complexity measures. All computations use the convention
//! `0 * ln 0 := 0` and guard every division, `ln`, and reduction so every
//! returned value is finite (0.0 in degenerate cases).
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in
//! the same order. See the `Evidence` struct in `stages/features.rs`.
use super::Evidence;
use crate::stats::fin;

pub const NAMES: &[&str] = &[
    "spectral_entropy_similarity",
    "weighted_spectral_entropy_similarity",
    "spectral_entropy_similarity_sqrt",
    "spectral_entropy_similarity_topk",
    "spectral_entropy_similarity_area",
    "jensen_shannon_divergence",
    "jeffreys_divergence",
    "kl_obs_pred",
    "kl_pred_obs",
    "cross_entropy_obs_pred",
    "obs_spectrum_entropy",
    "pred_spectrum_entropy",
    "entropy_diff",
    "entropy_ratio",
    "obs_normalized_entropy",
    "normalized_entropy_diff",
    "residual_spectrum_entropy",
    "entropy_weight_obs",
];

const EPS: f64 = 1e-10;
const LN4: f64 = 2.0 * std::f64::consts::LN_2;
const STACK_FRAGS: usize = 32;

/// Clamp a similarity value to [0, 1] after a finite guard.
#[inline]
fn clamp01(x: f64) -> f64 {
    let x = fin(x);
    x.clamp(0.0, 1.0)
}

/// Sum-normalize a non-negative intensity vector into `out_norm` and compute its
/// Shannon entropy and count of finite positive entries. Returns `None` if the sum
/// of finite positive entries is not strictly positive.
pub(crate) fn precompute_sumnorm_entropy(
    v_raw: &[f64],
    out_norm: &mut [f64],
) -> Option<(f64, usize)> {
    debug_assert_eq!(v_raw.len(), out_norm.len());
    let mut s = 0.0;
    let mut nz = 0usize;
    for &x in v_raw {
        if x.is_finite() && x > 0.0 {
            s += x;
            nz += 1;
        }
    }
    if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let mut h = 0.0;
    for (dst, &x) in out_norm.iter_mut().zip(v_raw) {
        let p = if x.is_finite() && x > 0.0 { x / s } else { 0.0 };
        *dst = p;
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    Some((fin(h), nz))
}

/// Shannon entropy (natural log) of a raw intensity vector after sum-normalization
/// without allocating a normalized copy (0.0 if no finite positive mass).
fn shannon_raw(v_raw: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in v_raw {
        if x.is_finite() && x > 0.0 {
            s += x;
        }
    }
    if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let mut h = 0.0;
    for &x in v_raw {
        if x.is_finite() && x > 0.0 {
            let p = x / s;
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
    }
    fin(h)
}

#[inline]
fn entropy_sim_rhs_with_sum(o_raw: &[f64], o_sum: f64, l_norm: &[f64], h_l: f64) -> f64 {
    let mut h_m = 0.0;
    let mut h_o = 0.0;
    for (&x, &li) in o_raw.iter().zip(l_norm) {
        let oi = if x.is_finite() && x > 0.0 {
            x / o_sum
        } else {
            0.0
        };
        let mi = 0.5 * (oi + li);
        if mi > 0.0 {
            h_m -= mi * mi.ln();
        }
        if oi > 0.0 {
            h_o -= oi * oi.ln();
        }
    }
    clamp01(1.0 - (2.0 * fin(h_m) - fin(h_o) - h_l) / LN4)
}

/// Li spectral-entropy similarity between raw `o_raw` and pre-normalized `l_norm`
/// with precomputed entropy `h_l`. Bit-identical to normalizing both inputs and
/// computing `1 - (2 H(m) - H(o) - H(l)) / ln 4`.
pub(crate) fn entropy_sim_from_precomputed_rhs(o_raw: &[f64], l_norm: &[f64], h_l: f64) -> f64 {
    if o_raw.len() != l_norm.len() || o_raw.is_empty() {
        return 0.0;
    }
    let mut o_sum = 0.0;
    for &x in o_raw {
        if x.is_finite() && x > 0.0 {
            o_sum += x;
        }
    }
    if o_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    entropy_sim_rhs_with_sum(o_raw, o_sum, l_norm, h_l)
}

fn entropy_sim_from_precomputed_both(on: &[f64], h_o: f64, ln: &[f64], h_l: f64) -> f64 {
    let mut h_m = 0.0;
    for (&oi, &li) in on.iter().zip(ln) {
        let mi = 0.5 * (oi + li);
        if mi > 0.0 {
            h_m -= mi * mi.ln();
        }
    }
    clamp01(1.0 - (2.0 * fin(h_m) - h_o - h_l) / LN4)
}

/// Spectral-entropy similarity of sqrt(`obs`) against pre-normalized sqrt-predicted
/// distribution `l_norm` with entropy `h_l`. Zero heap allocations for `len <= 32`.
pub(crate) fn spectral_entropy_similarity_sqrt_precomputed(
    obs: &[f64],
    l_norm: &[f64],
    h_l: f64,
) -> f64 {
    let n = obs.len();
    if n != l_norm.len() || n == 0 {
        return 0.0;
    }
    if n <= STACK_FRAGS {
        let mut so = [0.0f64; STACK_FRAGS];
        let mut so_sum = 0.0;
        for i in 0..n {
            let v = obs[i];
            let s = if v > 0.0 { v.sqrt() } else { 0.0 };
            so[i] = s;
            if s.is_finite() && s > 0.0 {
                so_sum += s;
            }
        }
        if so_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        entropy_sim_rhs_with_sum(&so[..n], so_sum, l_norm, h_l)
    } else {
        let mut so = Vec::with_capacity(n);
        let mut so_sum = 0.0;
        for &v in obs {
            let s = if v > 0.0 { v.sqrt() } else { 0.0 };
            so.push(s);
            if s.is_finite() && s > 0.0 {
                so_sum += s;
            }
        }
        if so_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        entropy_sim_rhs_with_sum(&so, so_sum, l_norm, h_l)
    }
}

/// Spectral-entropy similarity of the sqrt-transformed observed vs predicted
/// intensity vectors. This is exactly the `spectral_entropy_similarity_sqrt`
/// feature (see `values`, item 3), exposed so the extraction acceptance gate
/// (`GateMode::SpectralEntropy`) can threshold the single best target/decoy
/// discriminator found in the full-feature gate search, without duplicating the
/// entropy kernel. `obs` and `pred` are co-indexed by predicted fragment.
#[cfg(test)]
pub fn spectral_entropy_similarity_sqrt(obs: &[f64], pred: &[f64]) -> f64 {
    let n = obs.len();
    if n != pred.len() || n == 0 {
        return 0.0;
    }
    if n <= STACK_FRAGS {
        let mut so = [0.0f64; STACK_FRAGS];
        let mut sl = [0.0f64; STACK_FRAGS];
        let mut ln = [0.0f64; STACK_FRAGS];
        let (mut so_sum, mut sl_sum) = (0.0, 0.0);
        for i in 0..n {
            let vo = obs[i];
            let s_o = if vo > 0.0 { vo.sqrt() } else { 0.0 };
            so[i] = s_o;
            if s_o.is_finite() && s_o > 0.0 {
                so_sum += s_o;
            }
            let vl = pred[i];
            let s_l = if vl > 0.0 { vl.sqrt() } else { 0.0 };
            sl[i] = s_l;
            if s_l.is_finite() && s_l > 0.0 {
                sl_sum += s_l;
            }
        }
        if so_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || sl_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return 0.0;
        }
        let mut h_l = 0.0;
        for i in 0..n {
            let s = sl[i];
            let p = if s.is_finite() && s > 0.0 {
                s / sl_sum
            } else {
                0.0
            };
            ln[i] = p;
            if p > 0.0 {
                h_l -= p * p.ln();
            }
        }
        entropy_sim_rhs_with_sum(&so[..n], so_sum, &ln[..n], fin(h_l))
    } else {
        let mut so = Vec::with_capacity(n);
        let mut sl = Vec::with_capacity(n);
        let (mut so_sum, mut sl_sum) = (0.0, 0.0);
        for i in 0..n {
            let vo = obs[i];
            let s_o = if vo > 0.0 { vo.sqrt() } else { 0.0 };
            so.push(s_o);
            if s_o.is_finite() && s_o > 0.0 {
                so_sum += s_o;
            }
            let vl = pred[i];
            let s_l = if vl > 0.0 { vl.sqrt() } else { 0.0 };
            sl.push(s_l);
            if s_l.is_finite() && s_l > 0.0 {
                sl_sum += s_l;
            }
        }
        if so_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || sl_sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return 0.0;
        }
        let mut ln = Vec::with_capacity(n);
        let mut h_l = 0.0;
        for &s in &sl {
            let p = if s.is_finite() && s > 0.0 {
                s / sl_sum
            } else {
                0.0
            };
            ln.push(p);
            if p > 0.0 {
                h_l -= p * p.ln();
            }
        }
        entropy_sim_rhs_with_sum(&so, so_sum, &ln, fin(h_l))
    }
}

/// Li per-spectrum entropy weighting from an already sum-normalized distribution `p`
/// and its entropy `s`.
fn li_weight_from_norm(p: &[f64], s: f64, out: &mut [f64]) {
    if s >= 3.0 {
        out.copy_from_slice(p);
    } else {
        let w = 0.25 + 0.25 * s;
        for (dst, &x) in out.iter_mut().zip(p) {
            *dst = if x > 0.0 { fin(x.powf(w)) } else { 0.0 };
        }
    }
}

/// Li spectral-entropy similarity between raw `o_raw` and `l_raw` using `ln_buf` as
/// scratch for normalized `l_raw`.
fn entropy_sim_raw(o_raw: &[f64], l_raw: &[f64], ln_buf: &mut [f64]) -> f64 {
    if o_raw.len() != l_raw.len() || o_raw.is_empty() {
        return 0.0;
    }
    let Some((h_l, _)) = precompute_sumnorm_entropy(l_raw, ln_buf) else {
        return 0.0;
    };
    entropy_sim_from_precomputed_rhs(o_raw, ln_buf, h_l)
}

/// Indices of the top-6 entries of `l` under descending NaN-last order, breaking ties
/// by ascending index (identical to full sort + `.take(6)`).
fn top6_indices(l: &[f64]) -> ([usize; 6], usize) {
    let mut top = [0usize; 6];
    let mut len = 0usize;
    for (i, &val) in l.iter().enumerate() {
        let mut pos = len;
        while pos > 0
            && crate::stats::cmp_desc_nan_last_f64(val, l[top[pos - 1]])
                .then(i.cmp(&top[pos - 1]))
                .is_lt()
        {
            pos -= 1;
        }
        if pos < 6 {
            let new_len = (len + 1).min(6);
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

#[cfg(test)]
pub fn values(e: &Evidence) -> Vec<f64> {
    let mut out = vec![0.0; NAMES.len()];
    let mut scratch = super::FamilyScratch::default();
    values_into(e, &mut scratch, &mut out);
    out
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let k = e.pred.len();

    // Guard the shared fragment order: obs_apex must be co-indexed with pred.
    // If lengths disagree or there are no fragments, the battery is degenerate.
    if k == 0 || e.obs_apex.len() != k {
        out[..NAMES.len()].fill(0.0);
        return;
    }

    if k <= STACK_FRAGS {
        let mut on = [0.0f64; STACK_FRAGS];
        let mut ln = [0.0f64; STACK_FRAGS];
        let mut tmp0 = [0.0f64; STACK_FRAGS];
        let mut tmp1 = [0.0f64; STACK_FRAGS];
        let mut ln_w = [0.0f64; STACK_FRAGS];
        values_with_bufs(
            e,
            &mut on[..k],
            &mut ln[..k],
            &mut tmp0[..k],
            &mut tmp1[..k],
            &mut ln_w[..k],
            out,
        );
    } else {
        scratch.f0.resize(k, 0.0);
        scratch.f1.resize(k, 0.0);
        scratch.f2.resize(k, 0.0);
        scratch.f3.resize(k, 0.0);
        scratch.f4.resize(k, 0.0);
        values_with_bufs(
            e,
            &mut scratch.f0[..k],
            &mut scratch.f1[..k],
            &mut scratch.f2[..k],
            &mut scratch.f3[..k],
            &mut scratch.f4[..k],
            out,
        );
    }
}

fn values_with_bufs(
    e: &Evidence,
    on: &mut [f64],
    ln: &mut [f64],
    tmp0: &mut [f64],
    tmp1: &mut [f64],
    ln_w: &mut [f64],
    out: &mut [f64],
) {
    let k = e.pred.len();
    let o = &e.obs_apex;
    let l = &e.pred;

    // Sum-normalized o and l, with their Shannon entropies and finite-positive counts.
    let o_res = precompute_sumnorm_entropy(o, on);
    let l_res = precompute_sumnorm_entropy(l, ln);
    let (obs_ent, n_matched) = o_res.unwrap_or((0.0, 0));
    let (pred_ent, n_pred) = l_res.unwrap_or((0.0, 0));

    // 1. spectral_entropy_similarity
    let sim = if o_res.is_some() && l_res.is_some() {
        entropy_sim_from_precomputed_both(on, obs_ent, ln, pred_ent)
    } else {
        0.0
    };

    // 2. weighted_spectral_entropy_similarity
    let wsim = if o_res.is_some() && l_res.is_some() {
        li_weight_from_norm(on, obs_ent, tmp0);
        li_weight_from_norm(ln, pred_ent, tmp1);
        entropy_sim_raw(tmp0, tmp1, ln_w)
    } else {
        0.0
    };

    // 3. spectral_entropy_similarity_sqrt
    let sim_sqrt = if o_res.is_some() && l_res.is_some() {
        for i in 0..k {
            tmp0[i] = if o[i] > 0.0 { o[i].sqrt() } else { 0.0 };
            tmp1[i] = if l[i] > 0.0 { l[i].sqrt() } else { 0.0 };
        }
        entropy_sim_raw(tmp0, tmp1, ln_w)
    } else {
        0.0
    };

    // 4. spectral_entropy_similarity_topk (top-6 fragments by predicted intensity)
    let (top, topn) = top6_indices(l);
    let mut o_top = [0.0f64; 6];
    let mut l_top = [0.0f64; 6];
    let mut ln_top = [0.0f64; 6];
    for j in 0..topn {
        let i = top[j];
        o_top[j] = o[i];
        l_top[j] = l[i];
    }
    let sim_topk = entropy_sim_raw(&o_top[..topn], &l_top[..topn], &mut ln_top[..topn]);

    // 5. spectral_entropy_similarity_area (peak-XIC area as observed vector)
    let sim_area = if l_res.is_some() {
        for (i, dst) in tmp0.iter_mut().enumerate().take(k) {
            *dst = if i < e.traces.len() {
                e.traces[i].iter().filter(|x| x.is_finite()).sum()
            } else {
                0.0
            };
        }
        entropy_sim_from_precomputed_rhs(tmp0, ln, pred_ent)
    } else {
        0.0
    };

    // 6. jensen_shannon_divergence
    // 7. jeffreys_divergence (symmetric KL)
    // 8. kl_obs_pred = KL(o || l)
    // 9. kl_pred_obs = KL(l || o)
    // 10. cross_entropy_obs_pred = -sum o ln(l+eps)
    let (mut jsd, mut jeff, mut kl_op, mut kl_po, mut ce) = (0.0, 0.0, 0.0, 0.0, 0.0);
    if o_res.is_some() && l_res.is_some() {
        let (mut sjsd, mut sjeff, mut skl_op, mut skl_po, mut sce) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..k {
            let oi = on[i];
            let li = ln[i];
            let mi = 0.5 * (oi + li);
            if oi > 0.0 && mi > 0.0 {
                sjsd += 0.5 * oi * (oi / mi).ln();
            }
            if li > 0.0 && mi > 0.0 {
                sjsd += 0.5 * li * (li / mi).ln();
            }
            let lr_lo = ((li + EPS) / (oi + EPS)).ln();
            sjeff += (li - oi) * lr_lo;
            if oi > 0.0 {
                skl_op += oi * ((oi + EPS) / (li + EPS)).ln();
                sce += -oi * (li + EPS).ln();
            }
            if li > 0.0 {
                skl_po += li * lr_lo;
            }
        }
        jsd = fin(sjsd);
        jeff = fin(sjeff);
        kl_op = fin(skl_op);
        kl_po = fin(skl_po);
        ce = fin(sce);
    }

    // 13. entropy_diff
    let ent_diff = fin(obs_ent - pred_ent);
    // 14. entropy_ratio
    let ent_ratio = fin(obs_ent / (pred_ent + EPS));

    // 15. obs_normalized_entropy (Pielou evenness); 0 if n_matched < 2
    let obs_norm_ent = if n_matched >= 2 {
        fin(obs_ent / (n_matched as f64).ln())
    } else {
        0.0
    };
    // pred normalized entropy (for the diff below)
    let pred_norm_ent = if n_pred >= 2 {
        fin(pred_ent / (n_pred as f64).ln())
    } else {
        0.0
    };
    // 16. normalized_entropy_diff
    let norm_ent_diff = fin(obs_norm_ent - pred_norm_ent);

    // 17. residual_spectrum_entropy
    let resid_ent = if o_res.is_some() && l_res.is_some() {
        for i in 0..k {
            tmp0[i] = (on[i] - ln[i]).abs();
        }
        shannon_raw(tmp0)
    } else {
        0.0
    };

    // 18. entropy_weight_obs (Li exponent from observed spectral entropy)
    let ent_weight = if obs_ent >= 3.0 {
        1.0
    } else {
        fin(0.25 + 0.25 * obs_ent)
    };

    out[0] = sim;
    out[1] = wsim;
    out[2] = sim_sqrt;
    out[3] = sim_topk;
    out[4] = sim_area;
    out[5] = jsd;
    out[6] = jeff;
    out[7] = kl_op;
    out[8] = kl_po;
    out[9] = ce;
    out[10] = obs_ent;
    out[11] = pred_ent;
    out[12] = ent_diff;
    out[13] = ent_ratio;
    out[14] = obs_norm_ent;
    out[15] = norm_ent_diff;
    out[16] = resid_ent;
    out[17] = ent_weight;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_sumnorm(v: &[f64]) -> Option<Vec<f64>> {
        let s: f64 = v.iter().filter(|x| x.is_finite() && **x > 0.0).sum();
        if s > 0.0 {
            Some(
                v.iter()
                    .map(|x| {
                        if x.is_finite() && *x > 0.0 {
                            x / s
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            )
        } else {
            None
        }
    }

    fn old_shannon(p: &[f64]) -> f64 {
        let mut h = 0.0;
        for &x in p {
            if x > 0.0 {
                h -= x * x.ln();
            }
        }
        fin(h)
    }

    fn old_entropy_sim(o_raw: &[f64], l_raw: &[f64]) -> f64 {
        if o_raw.len() != l_raw.len() || o_raw.is_empty() {
            return 0.0;
        }
        let (o, l) = match (old_sumnorm(o_raw), old_sumnorm(l_raw)) {
            (Some(o), Some(l)) => (o, l),
            _ => return 0.0,
        };
        let ln4 = 4.0_f64.ln();
        if ln4 <= 0.0 {
            return 0.0;
        }
        let m: Vec<f64> = o.iter().zip(&l).map(|(a, b)| 0.5 * (a + b)).collect();
        clamp01(1.0 - (2.0 * old_shannon(&m) - old_shannon(&o) - old_shannon(&l)) / ln4)
    }

    fn old_li_weight(v_raw: &[f64]) -> Vec<f64> {
        match old_sumnorm(v_raw) {
            Some(p) => {
                let s = old_shannon(&p);
                let w = if s >= 3.0 { 1.0 } else { 0.25 + 0.25 * s };
                p.iter().map(|x| fin(x.powf(w))).collect()
            }
            None => vec![0.0; v_raw.len()],
        }
    }

    fn old_spectrum_entropy(v_raw: &[f64]) -> f64 {
        match old_sumnorm(v_raw) {
            Some(p) => old_shannon(&p),
            None => 0.0,
        }
    }

    fn old_sqrt_sim(obs: &[f64], pred: &[f64]) -> f64 {
        let o: Vec<f64> = obs
            .iter()
            .map(|x| if *x > 0.0 { x.sqrt() } else { 0.0 })
            .collect();
        let l: Vec<f64> = pred
            .iter()
            .map(|x| if *x > 0.0 { x.sqrt() } else { 0.0 })
            .collect();
        old_entropy_sim(&o, &l)
    }

    fn old_values(e: &Evidence) -> Vec<f64> {
        let k = e.pred.len();
        if k == 0 || e.obs_apex.len() != k {
            return vec![0.0; NAMES.len()];
        }
        let o = e.obs_apex.clone();
        let l = e.pred.clone();
        let sim = old_entropy_sim(&o, &l);
        let wsim = old_entropy_sim(&old_li_weight(&o), &old_li_weight(&l));
        let o_sqrt: Vec<f64> = o
            .iter()
            .map(|x| if *x > 0.0 { x.sqrt() } else { 0.0 })
            .collect();
        let l_sqrt: Vec<f64> = l
            .iter()
            .map(|x| if *x > 0.0 { x.sqrt() } else { 0.0 })
            .collect();
        let sim_sqrt = old_entropy_sim(&o_sqrt, &l_sqrt);
        let mut idx: Vec<usize> = (0..k).collect();
        idx.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(l[a], l[b]).then(a.cmp(&b)));
        let topn = idx.len().min(6);
        let o_top: Vec<f64> = idx[..topn].iter().map(|&i| o[i]).collect();
        let l_top: Vec<f64> = idx[..topn].iter().map(|&i| l[i]).collect();
        let sim_topk = old_entropy_sim(&o_top, &l_top);
        let area: Vec<f64> = (0..k)
            .map(|i| {
                if i < e.traces.len() {
                    e.traces[i].iter().filter(|x| x.is_finite()).sum()
                } else {
                    0.0
                }
            })
            .collect();
        let sim_area = old_entropy_sim(&area, &l);
        let on = old_sumnorm(&o);
        let ln = old_sumnorm(&l);
        let (mut jsd, mut jeff, mut kl_op, mut kl_po, mut ce) = (0.0, 0.0, 0.0, 0.0, 0.0);
        if let (Some(op), Some(lp)) = (&on, &ln) {
            let (mut sjsd, mut sjeff, mut skl_op, mut skl_po, mut sce) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..k {
                let oi = op[i];
                let li = lp[i];
                let mi = 0.5 * (oi + li);
                if oi > 0.0 && mi > 0.0 {
                    sjsd += 0.5 * oi * (oi / mi).ln();
                }
                if li > 0.0 && mi > 0.0 {
                    sjsd += 0.5 * li * (li / mi).ln();
                }
                sjeff += (li - oi) * ((li + EPS) / (oi + EPS)).ln();
                if oi > 0.0 {
                    skl_op += oi * ((oi + EPS) / (li + EPS)).ln();
                    sce += -oi * (li + EPS).ln();
                }
                if li > 0.0 {
                    skl_po += li * ((li + EPS) / (oi + EPS)).ln();
                }
            }
            jsd = fin(sjsd);
            jeff = fin(sjeff);
            kl_op = fin(skl_op);
            kl_po = fin(skl_po);
            ce = fin(sce);
        }
        let obs_ent = old_spectrum_entropy(&o);
        let pred_ent = old_spectrum_entropy(&l);
        let ent_diff = fin(obs_ent - pred_ent);
        let ent_ratio = fin(obs_ent / (pred_ent + EPS));
        let n_matched = o.iter().filter(|x| x.is_finite() && **x > 0.0).count();
        let obs_norm_ent = if n_matched >= 2 {
            fin(obs_ent / (n_matched as f64).ln())
        } else {
            0.0
        };
        let n_pred = l.iter().filter(|x| x.is_finite() && **x > 0.0).count();
        let pred_norm_ent = if n_pred >= 2 {
            fin(pred_ent / (n_pred as f64).ln())
        } else {
            0.0
        };
        let norm_ent_diff = fin(obs_norm_ent - pred_norm_ent);
        let resid_ent = match (&on, &ln) {
            (Some(op), Some(lp)) => {
                let r: Vec<f64> = (0..k).map(|i| (op[i] - lp[i]).abs()).collect();
                old_spectrum_entropy(&r)
            }
            _ => 0.0,
        };
        let ent_weight = if obs_ent >= 3.0 {
            1.0
        } else {
            fin(0.25 + 0.25 * obs_ent)
        };
        vec![
            sim,
            wsim,
            sim_sqrt,
            sim_topk,
            sim_area,
            jsd,
            jeff,
            kl_op,
            kl_po,
            ce,
            obs_ent,
            pred_ent,
            ent_diff,
            ent_ratio,
            obs_norm_ent,
            norm_ent_diff,
            resid_ent,
            ent_weight,
        ]
    }

    fn make_ev(obs: Vec<f64>, pred: Vec<f64>, traces: Vec<Vec<f64>>) -> Evidence {
        Evidence {
            axis: vec![],
            traces,
            axis_full: vec![],
            traces_full: vec![],
            pred,
            obs_apex: obs,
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
    fn ln4_const_matches_runtime_ln() {
        assert_eq!(LN4.to_bits(), 4.0_f64.ln().to_bits());
    }

    #[test]
    fn spectral_entropy_sqrt_and_precomputed_match_reference_bit_for_bit() {
        for &n in &[0usize, 1, 2, 6, 7, 32, 33, 64] {
            let cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
                (vec![0.0; n], vec![1.0; n]),
                (vec![1.0; n], vec![0.0; n]),
                (
                    (0..n).map(|i| (i as f64 + 1.0) * 1.5).collect(),
                    (0..n).map(|i| ((i % 3) as f64) * 2.0 + 0.5).collect(),
                ),
                (
                    (0..n)
                        .map(|i| match i % 6 {
                            0 => 0.0,
                            1 => -0.0,
                            2 => -2.0,
                            3 => f64::NAN,
                            4 => f64::INFINITY,
                            _ => 3.5,
                        })
                        .collect(),
                    (0..n)
                        .map(|i| match i % 5 {
                            0 => 0.0,
                            1 => -1.0,
                            2 => f64::NAN,
                            3 => 1.0,
                            _ => 1.0,
                        })
                        .collect(),
                ),
            ];
            for (obs, pred) in cases {
                let want = old_sqrt_sim(&obs, &pred);
                let got = spectral_entropy_similarity_sqrt(&obs, &pred);
                assert_eq!(got.to_bits(), want.to_bits(), "n={n}");
                let pred_sqrt: Vec<f64> = pred
                    .iter()
                    .map(|&x| if x > 0.0 { x.sqrt() } else { 0.0 })
                    .collect();
                let mut l_norm = vec![0.0; n];
                let got_pre = match precompute_sumnorm_entropy(&pred_sqrt, &mut l_norm) {
                    Some((h_l, _)) => {
                        spectral_entropy_similarity_sqrt_precomputed(&obs, &l_norm, h_l)
                    }
                    None => 0.0,
                };
                assert_eq!(got_pre.to_bits(), want.to_bits(), "precomputed n={n}");
            }
        }
    }

    #[test]
    fn entropy_values_match_reference_bit_for_bit() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![f64::NAN; NAMES.len()];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for &k in &[0usize, 1, 5, 6, 7, 32, 40] {
            let obs: Vec<f64> = (0..k).map(|i| (i as f64) * 1.3 + 0.1).collect();
            let pred: Vec<f64> = (0..k)
                .map(|i| {
                    if i % 4 == 0 {
                        2.0
                    } else {
                        (k - i) as f64 * 0.7
                    }
                })
                .collect();
            let traces: Vec<Vec<f64>> = (0..k)
                .map(|i| vec![-1.0, i as f64, f64::NAN, 0.5])
                .collect();
            let e = make_ev(obs, pred, traces);
            values_into(&e, &mut scratch, &mut out);
            assert_eq!(bits(&out), bits(&old_values(&e)), "k={k}");
            assert_eq!(bits(&values(&e)), bits(&old_values(&e)), "wrapper k={k}");
        }
        // Special cases: H >= 3.0 (k=40 uniform), NaN/+inf in pred/obs, length mismatch.
        let uniform = vec![1.0; 40];
        let e_uni = make_ev(uniform.clone(), uniform, vec![vec![1.0]; 40]);
        values_into(&e_uni, &mut scratch, &mut out);
        assert_eq!(bits(&out), bits(&old_values(&e_uni)));
        let e_nan = make_ev(
            vec![f64::NAN, f64::INFINITY, -0.0, 2.0, 2.0, 0.0, 1.0],
            vec![f64::INFINITY, 2.0, 2.0, f64::NAN, 0.0, 1.0, -3.0],
            vec![vec![f64::INFINITY, -5.0, 2.0]; 7],
        );
        values_into(&e_nan, &mut scratch, &mut out);
        assert_eq!(bits(&out), bits(&old_values(&e_nan)));
        // Overwrite check on early return (out pre-filled with sentinel).
        out.fill(42.0);
        let e_bad = make_ev(vec![1.0], vec![1.0, 2.0], vec![]);
        values_into(&e_bad, &mut scratch, &mut out);
        assert!(out.iter().all(|&x| x.to_bits() == 0.0_f64.to_bits()));
    }
}
