//! Extended feature family: rt (retention-time agreement).
//!
//! Retention-time agreement between the observed apex RT and the calibrated
//! predicted RT, plus gradient- and peak-width-normalized variants and a
//! profile-derived apex-RT comparison. Contract: `NAMES` and `values(&Evidence)`
//! return the same number of items in the same order. Names are globally unique,
//! snake_case, and append-only (part of the frozen extended feature schema). See
//! the `Evidence` struct in `stages/features.rs` for available evidence and the
//! parent helpers `super::{mean, normalize_sum, best_xcorr, smooth3, peak_bounds}`.
use std::borrow::Cow;

use super::Evidence;
use crate::stats::fin as finite;

pub const NAMES: &[&str] = &[
    "rt_error_signed",
    "rt_error_abs",
    "rt_error_squared",
    "rt_error_signed_norm_gradient",
    "rt_error_abs_norm_gradient",
    "observed_rt_raw",
    "predicted_rt_raw",
    "observed_rt_fraction",
    "predicted_rt_fraction",
    "rt_error_over_peak_width",
    "rt_error_over_fwhm",
    "rt_diff_profile_apex",
    "predicted_rt_in_gradient",
];

/// RT width (seconds) of the peak spanned by `prof` at `frac` of apex height,
/// measured against `axis`. Returns 0.0 on any degenerate input.
fn rt_width(prof: &[f64], axis: &[f64], apex_idx: usize, frac: f64) -> f64 {
    let n = prof.len();
    if n < 3 || axis.len() != n {
        return 0.0;
    }
    let ai = apex_idx.min(n - 1);
    let (lo, hi) = super::peak_bounds(prof, ai, frac, 0);
    if lo >= n || hi >= n || hi < lo {
        return 0.0;
    }
    let w = axis[hi] - axis[lo];
    if w > 0.0 {
        finite(w)
    } else {
        0.0
    }
}

/// RT (seconds) at the argmax of the predicted-intensity-weighted reference
/// profile built over `axis_full`. Borrows `e.ref_profile_full` when valid,
/// otherwise rebuilds into `buf`.
fn profile_apex_rt_full_into(e: &Evidence, buf: &mut Vec<f64>) -> Option<f64> {
    let t = e.axis_full.len();
    if t == 0 || e.traces_full.is_empty() {
        return None;
    }
    let can_borrow = e.ref_profile_full.len() == t
        && e.traces_full.len() == e.pred.len()
        && e.pred.iter().all(|&p| p.is_finite() && p >= 0.0)
        && e.pred.iter().any(|&p| p > 0.0)
        && e.traces_full.iter().zip(&e.pred).all(|(tr, &w)| {
            tr.len() == t && (w > 0.0 || tr.iter().all(|&v| v.is_finite() && v >= 0.0))
        });
    let prof: Cow<[f64]> = if can_borrow {
        Cow::Borrowed(&e.ref_profile_full)
    } else {
        let k = e.traces_full.len();
        let mut have_weight = false;
        buf.clear();
        buf.resize(t, 0.0f64);
        for (i, trace) in e.traces_full.iter().enumerate().take(k) {
            if trace.len() != t {
                continue;
            }
            let w = e.pred.get(i).copied().unwrap_or(0.0);
            if w > 0.0 {
                have_weight = true;
                for (j, value) in buf.iter_mut().enumerate().take(t) {
                    *value += w * trace[j];
                }
            }
        }
        if !have_weight {
            buf.fill(0.0);
            for trace in e.traces_full.iter().take(k) {
                if trace.len() != t {
                    continue;
                }
                for (j, value) in buf.iter_mut().enumerate().take(t) {
                    *value += trace[j];
                }
            }
        }
        Cow::Borrowed(&buf[..])
    };
    let mut best = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut any = false;
    for (j, &value) in prof.iter().enumerate().take(t) {
        if value > best_v {
            best_v = value;
            best = j;
            any = true;
        }
    }
    if !any || best_v <= 0.0 {
        return None;
    }
    Some(e.axis_full[best])
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let signed = e.apex_rt - e.rt_pred_cal;
    let abs = signed.abs();
    let sq = signed * signed;

    let grad = e.gradient;
    let (signed_ng, abs_ng, obs_frac, pred_frac) = if grad > 0.0 {
        (
            signed / grad,
            abs / grad,
            e.apex_rt / grad,
            e.rt_pred_cal / grad,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let base_width = rt_width(&e.ref_profile, &e.axis, e.apex_idx, 0.1);
    let fwhm = rt_width(&e.ref_profile, &e.axis, e.apex_idx, 0.5);
    let over_width = if base_width > 0.0 {
        abs / base_width
    } else {
        0.0
    };
    let over_fwhm = if fwhm > 0.0 { abs / fwhm } else { 0.0 };

    let profile_apex = match profile_apex_rt_full_into(e, &mut scratch.f0) {
        Some(rt) => (rt - e.rt_pred_cal).abs(),
        None => 0.0,
    };

    let in_gradient = if grad > 0.0 && e.rt_pred_cal >= 0.0 && e.rt_pred_cal <= grad {
        1.0
    } else {
        0.0
    };

    out[0] = finite(signed);
    out[1] = finite(abs);
    out[2] = finite(sq);
    out[3] = finite(signed_ng);
    out[4] = finite(abs_ng);
    out[5] = finite(e.apex_rt);
    out[6] = finite(e.rt_pred_cal);
    out[7] = finite(obs_frac);
    out[8] = finite(pred_frac);
    out[9] = finite(over_width);
    out[10] = finite(over_fwhm);
    out[11] = finite(profile_apex);
    out[12] = in_gradient;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ev(traces_full: Vec<Vec<f64>>, pred: Vec<f64>, ref_profile_full: Vec<f64>) -> Evidence {
        let t = traces_full.first().map_or(0, |r| r.len());
        Evidence {
            axis: vec![],
            traces: vec![],
            axis_full: (0..t).map(|i| 10.0 + i as f64).collect(),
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
            ref_profile_full,
            pair_stats: None,
            apex_rt: 12.0,
            rt_pred_cal: 11.5,
            rt_lo: f64::NAN,
            rt_hi: f64::NAN,
            rt_w_global: f64::NAN,
            rt_err: 0.5,
            gradient: 100.0,
            precursor_mz: 500.0,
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
    fn rt_values_into_borrow_and_fallbacks_match() {
        let mut scratch = super::super::FamilyScratch::default();
        let tr = vec![vec![1.0, 5.0, 2.0, 0.5], vec![0.5, 1.0, 6.0, 1.0]];
        let pred = vec![2.0, 1.0];
        let refp = super::super::weighted_reference_full(&tr, &pred, 4);
        let mut a = vec![99.0; NAMES.len()];
        let mut b = vec![-1.0; NAMES.len()];
        values_into(
            &make_ev(tr.clone(), pred.clone(), refp),
            &mut scratch,
            &mut a,
        );
        values_into(&make_ev(tr.clone(), pred, vec![]), &mut scratch, &mut b);
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        // Negative pred and zero-weight NaN trace must fall back cleanly.
        let mut c = vec![0.0; NAMES.len()];
        let mut d = vec![0.0; NAMES.len()];
        values_into(
            &make_ev(tr.clone(), vec![-1.0, 2.0], vec![1.0, 9.0, 1.0, 1.0]),
            &mut scratch,
            &mut c,
        );
        values_into(&make_ev(tr, vec![-1.0, 2.0], vec![]), &mut scratch, &mut d);
        assert_eq!(
            c.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            d.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let tr_nan = vec![vec![1.0, 5.0, 2.0, 0.5], vec![f64::NAN; 4]];
        let mut e_out = vec![0.0; NAMES.len()];
        let mut f_out = vec![0.0; NAMES.len()];
        values_into(
            &make_ev(tr_nan.clone(), vec![1.0, 0.0], vec![f64::NAN; 4]),
            &mut scratch,
            &mut e_out,
        );
        values_into(
            &make_ev(tr_nan, vec![1.0, 0.0], vec![]),
            &mut scratch,
            &mut f_out,
        );
        assert_eq!(
            e_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            f_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(e_out[11], 0.5);
    }
}
