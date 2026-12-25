//! Extended feature family: nonzero / zero-ignoring variants.
//!
//! The apex spectral features sample each fragment at the single nearest scan to
//! the apex, so a fragment that peaks one grid scan off reads 0.0 there even when
//! it is present in the peak (~8% of predicted fragments). The trace features
//! include the intra-peak grid zeros. These variants recompute the key features
//! while IGNORING those zeros: apex spectral agreement over the per-fragment
//! peak-MAX (a present fragment is never spuriously 0), and co-elution over only
//! the scans where signal is actually present. Added ALONGSIDE the originals so
//! the classifier can use whichever is more discriminative.
//!
//! Contract: NAMES and values(&Evidence) in matching order/length. See the
//! Evidence struct in stages/features.rs.
use super::Evidence;
use crate::stats::{cosine, pearson, pearson_pairs};

pub const NAMES: &[&str] = &[
    "frag_corr_peakmax",
    "frag_cosine_peakmax",
    "spectral_angle_peakmax",
    "frag_corr_matched_nz",
    "frag_cosine_matched_nz",
    "peakmax_apex_gain",
    "n_frag_present_inpeak",
    "frac_frag_present_inpeak",
    "coelution_mean_bothpos",
    "coelution_mean_summpos",
    "ref_corr_nz",
    "profile_cos_nz",
];

#[inline]
fn angle_from_cos(c: f64) -> f64 {
    1.0 - 2.0 * c.clamp(-1.0, 1.0).acos() / std::f64::consts::PI
}

/// 2-pass filtered Pearson over indices where `ta[t] > 0.0 && tb[t] > 0.0`.
/// Exact same operation order as `stats::pearson` on gathered slices.
fn pearson_both_pos(ta: &[f64], tb: &[f64], np: usize) -> Option<f64> {
    let mut n = 0usize;
    let (mut sa, mut sb) = (0.0, 0.0);
    for t in 0..np {
        let a = ta[t];
        let b = tb[t];
        if a > 0.0 && b > 0.0 {
            sa += a;
            sb += b;
            n += 1;
        }
    }
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let ma = sa / nf;
    let mb = sb / nf;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for t in 0..np {
        let a = ta[t];
        let b = tb[t];
        if a > 0.0 && b > 0.0 {
            let da = a - ma;
            let db = b - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
    }
    if va <= 0.0 || vb <= 0.0 {
        Some(0.0)
    } else {
        Some(cov / (va.sqrt() * vb.sqrt()))
    }
}

/// 2-pass filtered Pearson over indices where `ta[t] > 0.0`.
/// Exact same operation order as `stats::pearson` on gathered slices.
fn pearson_left_pos(ta: &[f64], r: &[f64], np: usize) -> Option<f64> {
    let mut n = 0usize;
    let (mut sa, mut sb) = (0.0, 0.0);
    for t in 0..np {
        let a = ta[t];
        if a > 0.0 {
            sa += a;
            sb += r[t];
            n += 1;
        }
    }
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let ma = sa / nf;
    let mb = sb / nf;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for t in 0..np {
        let a = ta[t];
        if a > 0.0 {
            let da = a - ma;
            let db = r[t] - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
    }
    if va <= 0.0 || vb <= 0.0 {
        Some(0.0)
    } else {
        Some(cov / (va.sqrt() * vb.sqrt()))
    }
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let k = e.pred.len();
    let np = e.axis.len();
    let kt = e.traces.len();

    let omax = &mut scratch.f0;
    let om = &mut scratch.f1;
    let pm = &mut scratch.f2;
    let summ = &mut scratch.f3;
    let sm = &mut scratch.idx0;
    let nz_count = &mut scratch.idx1;
    let rows_tmp = &mut scratch.rows_tmp;

    // Per-fragment peak-max over the elution-peak trace: a fragment present
    // anywhere in the peak is nonzero, so the apex-scan-alignment zero is removed.
    omax.clear();
    nz_count.clear();
    let mut n_present = 0usize;
    for t in &e.traces {
        let mut mx = 0.0f64;
        for &v in t {
            mx = mx.max(v);
        }
        omax.push(mx);
        if mx > 0.0 {
            n_present += 1;
        }
        nz_count.push(t[..np.min(t.len())].iter().filter(|&&x| x > 0.0).count());
    }

    let frag_corr_peakmax = pearson(omax, &e.pred);
    let frag_cosine_peakmax = cosine(omax, &e.pred);
    let spectral_angle_peakmax = angle_from_cos(frag_cosine_peakmax);

    // Matched-only (peak-max > 0) apex spectral agreement + peakmax_apex_gain.
    om.clear();
    pm.clear();
    let mut gains_sum = 0.0;
    let mut gains_cnt = 0usize;
    for (i, &peakmax) in omax.iter().enumerate().take(k) {
        if peakmax > 0.0 {
            om.push(peakmax);
            pm.push(e.pred[i]);
            gains_sum += (peakmax - e.obs_apex[i]).max(0.0) / peakmax;
            gains_cnt += 1;
        }
    }
    let frag_corr_matched_nz = pearson(om, pm);
    let frag_cosine_matched_nz = cosine(om, pm);
    let peakmax_apex_gain = if gains_cnt == 0 {
        0.0
    } else {
        gains_sum / gains_cnt as f64
    };

    let n_frag_present_inpeak = n_present as f64;
    let frac_frag_present_inpeak = if k > 0 {
        n_present as f64 / k as f64
    } else {
        0.0
    };

    // Summed profile and its nonzero-scan mask.
    summ.clear();
    sm.clear();
    for t in 0..np {
        let s: f64 = e.traces.iter().map(|tr| tr[t]).sum();
        summ.push(s);
        if s > 0.0 {
            sm.push(t);
        }
    }

    // Pairwise co-elution over scans where any signal is present (reusing `om` for `summpos`).
    let stats = e
        .pair_stats
        .as_ref()
        .filter(|s| sm.len() == np && e.traces.iter().all(|t| t.len() == np) && s.fits(kt, np));
    let coelution_mean_summpos = if sm.len() >= 2 {
        match stats {
            Some(s) => {
                let mut sp_sum = 0.0;
                let mut sp_cnt = 0usize;
                for a in 0..kt {
                    for b in (a + 1)..kt {
                        sp_sum += s.corr(a, b);
                        sp_cnt += 1;
                    }
                }
                if sp_cnt == 0 {
                    0.0
                } else {
                    sp_sum / sp_cnt as f64
                }
            }
            None => {
                if rows_tmp.len() < kt {
                    rows_tmp.resize_with(kt, Vec::new);
                }
                for (dst, tr) in rows_tmp[..kt].iter_mut().zip(&e.traces) {
                    dst.clear();
                    dst.extend(sm.iter().map(|&t| tr[t]));
                }
                om.clear();
                pearson_pairs(&rows_tmp[..kt], om);
                super::mean(om)
            }
        }
    } else {
        0.0
    };

    // Both-positive pairwise co-elution: 0-alloc 2-pass filtered Pearson.
    let mut both_sum = 0.0;
    let mut both_cnt = 0usize;
    for a in 0..kt {
        if nz_count[a] < 2 {
            continue;
        }
        let ta = &e.traces[a];
        for (b, &nz_b) in nz_count.iter().enumerate().take(kt).skip(a + 1) {
            if nz_b < 2 {
                continue;
            }
            if let Some(c) = pearson_both_pos(ta, &e.traces[b], np) {
                both_sum += c;
                both_cnt += 1;
            }
        }
    }
    let coelution_mean_bothpos = if both_cnt == 0 {
        0.0
    } else {
        both_sum / both_cnt as f64
    };

    // Fragment-vs-reference correlation over each fragment's own nonzero scans.
    let mut rc_sum = 0.0;
    let mut rc_cnt = 0usize;
    for tr in &e.traces {
        if let Some(c) = pearson_left_pos(tr, &e.ref_profile, np) {
            rc_sum += c;
            rc_cnt += 1;
        }
    }
    let ref_corr_nz = if rc_cnt == 0 {
        0.0
    } else {
        rc_sum / rc_cnt as f64
    };

    // Profile cosine restricted to scans with signal present (hoisted ||pred||).
    let n_pred = kt.min(k);
    let nb: f64 = e.pred[..n_pred].iter().map(|&p| p * p).sum();
    let nb_sqrt = nb.sqrt();
    let (mut num, mut den) = (0.0, 0.0);
    for &t in sm.iter() {
        let w = e.ref_profile[t] * e.ref_profile[t];
        if w <= 0.0 {
            continue;
        }
        let c = if nb <= 0.0 {
            0.0
        } else {
            let (mut dot, mut na) = (0.0, 0.0);
            for f in 0..n_pred {
                let a = e.traces[f][t];
                let b = e.pred[f];
                dot += a * b;
                na += a * a;
            }
            if na <= 0.0 {
                0.0
            } else {
                dot / (na.sqrt() * nb_sqrt)
            }
        };
        num += c * w;
        den += w;
    }
    let profile_cos_nz = if den > 0.0 { num / den } else { 0.0 };

    out[0] = frag_corr_peakmax;
    out[1] = frag_cosine_peakmax;
    out[2] = spectral_angle_peakmax;
    out[3] = frag_corr_matched_nz;
    out[4] = frag_cosine_matched_nz;
    out[5] = peakmax_apex_gain;
    out[6] = n_frag_present_inpeak;
    out[7] = frac_frag_present_inpeak;
    out[8] = coelution_mean_bothpos;
    out[9] = coelution_mean_summpos;
    out[10] = ref_corr_nz;
    out[11] = profile_cos_nz;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::spectral_angle;

    fn old_values(e: &Evidence) -> Vec<f64> {
        let k = e.pred.len();
        let np = e.axis.len();
        let omax: Vec<f64> = e
            .traces
            .iter()
            .map(|t| t.iter().cloned().fold(0.0f64, f64::max))
            .collect();
        let frag_corr_peakmax = pearson(&omax, &e.pred);
        let frag_cosine_peakmax = cosine(&omax, &e.pred);
        let spectral_angle_peakmax = spectral_angle(&omax, &e.pred);
        let (mut om, mut pm) = (Vec::new(), Vec::new());
        for (i, &peakmax) in omax.iter().enumerate().take(k) {
            if peakmax > 0.0 {
                om.push(peakmax);
                pm.push(e.pred[i]);
            }
        }
        let frag_corr_matched_nz = pearson(&om, &pm);
        let frag_cosine_matched_nz = cosine(&om, &pm);
        let mut gains = Vec::new();
        for (i, &peakmax) in omax.iter().enumerate().take(k) {
            if peakmax > 0.0 {
                gains.push(((peakmax - e.obs_apex[i]).max(0.0)) / peakmax);
            }
        }
        let peakmax_apex_gain = super::super::mean(&gains);
        let n_present = omax.iter().filter(|&&x| x > 0.0).count();
        let n_frag_present_inpeak = n_present as f64;
        let frac_frag_present_inpeak = if k > 0 {
            n_present as f64 / k as f64
        } else {
            0.0
        };
        let summ: Vec<f64> = (0..np)
            .map(|t| e.traces.iter().map(|tr| tr[t]).sum())
            .collect();
        let sm: Vec<usize> = (0..np).filter(|&t| summ[t] > 0.0).collect();
        let mut both = Vec::new();
        let mut summpos = Vec::new();
        let kt = e.traces.len();
        let stats = e
            .pair_stats
            .as_ref()
            .filter(|s| sm.len() == np && e.traces.iter().all(|t| t.len() == np) && s.fits(kt, np));
        let sm_gathered: Vec<Vec<f64>> = if sm.len() >= 2 && stats.is_none() {
            e.traces
                .iter()
                .map(|tr| sm.iter().map(|&t| tr[t]).collect())
                .collect()
        } else {
            Vec::new()
        };
        if sm.len() >= 2 {
            match stats {
                Some(s) => {
                    for a in 0..kt {
                        for b in (a + 1)..kt {
                            summpos.push(s.corr(a, b));
                        }
                    }
                }
                None => pearson_pairs(&sm_gathered, &mut summpos),
            }
        }
        let mut idx: Vec<usize> = Vec::with_capacity(np);
        let mut xa: Vec<f64> = Vec::with_capacity(np);
        let mut xb: Vec<f64> = Vec::with_capacity(np);
        for a in 0..e.traces.len() {
            for b in (a + 1)..e.traces.len() {
                idx.clear();
                idx.extend((0..np).filter(|&t| e.traces[a][t] > 0.0 && e.traces[b][t] > 0.0));
                if idx.len() >= 2 {
                    xa.clear();
                    xa.extend(idx.iter().map(|&t| e.traces[a][t]));
                    xb.clear();
                    xb.extend(idx.iter().map(|&t| e.traces[b][t]));
                    both.push(pearson(&xa, &xb));
                }
            }
        }
        let coelution_mean_bothpos = super::super::mean(&both);
        let coelution_mean_summpos = super::super::mean(&summpos);
        let mut rc = Vec::new();
        for tr in &e.traces {
            let idx: Vec<usize> = (0..np).filter(|&t| tr[t] > 0.0).collect();
            if idx.len() >= 2 {
                let x: Vec<f64> = idx.iter().map(|&t| tr[t]).collect();
                let r: Vec<f64> = idx.iter().map(|&t| e.ref_profile[t]).collect();
                rc.push(pearson(&x, &r));
            }
        }
        let ref_corr_nz = super::super::mean(&rc);
        let (mut num, mut den) = (0.0, 0.0);
        for &t in &sm {
            let w = e.ref_profile[t] * e.ref_profile[t];
            if w <= 0.0 {
                continue;
            }
            let obs_t: Vec<f64> = e.traces.iter().map(|tr| tr[t]).collect();
            num += cosine(&obs_t, &e.pred) * w;
            den += w;
        }
        let profile_cos_nz = if den > 0.0 { num / den } else { 0.0 };
        vec![
            frag_corr_peakmax,
            frag_cosine_peakmax,
            spectral_angle_peakmax,
            frag_corr_matched_nz,
            frag_cosine_matched_nz,
            peakmax_apex_gain,
            n_frag_present_inpeak,
            frac_frag_present_inpeak,
            coelution_mean_bothpos,
            coelution_mean_summpos,
            ref_corr_nz,
            profile_cos_nz,
        ]
    }

    fn make_ev(
        traces: Vec<Vec<f64>>,
        pred: Vec<f64>,
        obs_apex: Vec<f64>,
        ref_profile: Vec<f64>,
        pair_stats: Option<super::super::PairStats>,
    ) -> Evidence {
        let np = ref_profile.len();
        Evidence {
            axis: (0..np).map(|i| i as f64).collect(),
            traces,
            axis_full: vec![],
            traces_full: vec![],
            pred,
            obs_apex,
            is_b: vec![],
            ordinal: vec![],
            frag_charge: vec![],
            frag_mz: vec![],
            frag_obs_mz: vec![],
            mass_err_ppm: vec![],
            apex_idx: 0,
            ref_profile,
            ref_profile_full: vec![],
            pair_stats,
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
    fn nonzero_values_match_reference_bit_for_bit() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![f64::NAN; NAMES.len()];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for &np in &[0usize, 1, 2, 10] {
            let traces: Vec<Vec<f64>> = (0..5)
                .map(|f| {
                    (0..np)
                        .map(|t| {
                            if (f + t) % 2 == 0 {
                                (f + t + 1) as f64
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            let pred = vec![2.0, 2.0, 0.5, 0.0];
            let obs = vec![1.0, 2.0, 0.0, 0.0];
            let refp: Vec<f64> = (0..np).map(|t| t as f64 + 1.0).collect();
            let e = make_ev(traces, pred, obs, refp, None);
            out.fill(99.0);
            values_into(&e, &mut scratch, &mut out);
            assert_eq!(bits(&out), bits(&old_values(&e)), "np={np}");
        }
        // Dense traces with PairStats = Some, all-zero pred, NaN in pred.
        let dense = vec![
            vec![1.0, 3.0, 2.0, 4.0],
            vec![2.0, 5.0, 4.0, 7.0],
            vec![0.5, 1.5, 1.0, 2.5],
        ];
        let refp = vec![1.0, 3.0, 2.0, 4.0];
        for pred in [
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![f64::NAN, 1.0, 2.0],
        ] {
            let e = make_ev(
                dense.clone(),
                pred,
                vec![1.0, 2.0, 1.0],
                refp.clone(),
                Some(super::super::PairStats::new(&dense, 4, &refp, &[], &[])),
            );
            values_into(&e, &mut scratch, &mut out);
            assert_eq!(bits(&out), bits(&old_values(&e)));
        }
    }
}
