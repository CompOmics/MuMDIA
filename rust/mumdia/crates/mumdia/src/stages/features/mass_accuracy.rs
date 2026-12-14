//! Extended feature family: mass_accuracy.
//!
//! Fragment mass-error (ppm) distribution features. All ppm values are the
//! signed `mass_err_ppm` supplied per predicted fragment; only fragments
//! observed at the apex (`obs_apex[i] > 0.0`) are treated as matched and enter
//! the statistics. Dispersion, weighted, and trend variants are kept; the plan
//! also retains a signed mean and weighted mean variants (distinct
//! computations), so they are implemented.
//!
//! `precursor_mass_error_ppm` from the plan is SKIPPED: it needs a theoretical
//! precursor m/z derived from the peptidoform + charge via the mass model, which
//! is not present in `Evidence`.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in
//! the same order. Names are globally unique, snake_case, and append-only.
use super::Evidence;
use crate::stats::fin;
use crate::stats::pearson;

pub const NAMES: &[&str] = &[
    "median_abs_frag_ppm",
    "signed_mean_frag_ppm",
    "ppm_std",
    "ppm_iqr",
    "ppm_range",
    "max_abs_frag_ppm",
    "intensity_weighted_abs_ppm",
    "intensity_weighted_signed_ppm",
    "intensity_weighted_ppm_std",
    "lib_weighted_abs_ppm",
    "frac_frag_within_half_tol",
    "high_ppm_intensity_frac",
    "ppm_intensity_anticorr",
    "mass_error_mz_trend",
    "mean_abs_mz_error_da",
    // positive mass-accuracy evidence (DIA-NN `Mass.Evidence` analogs)
    "mass_evidence_gauss",
    "mass_log_evidence",
];

/// Default fragment mass tolerance when `Evidence::frag_tol_ppm` is unset or non-positive.
const FRAG_TOL_PPM: f64 = 20.0;

pub const MS1_MASS_ERR_FEATURES: &[&str] = &[
    "precursor_mass_error_ppm_abs",
    "precursor_mass_error_ppm_signed",
    "ms1_mass_evidence_gauss",
];

/// Compute the 3 MS1 precursor mass-error features `(abs_ppm, signed_ppm, ms1_mass_evidence_gauss)`
/// from `ms1_mono_ppm` (neutral `0.0` when `None` or non-finite). `sigma = 0.5 * prec_tol_ppm`.
pub fn ms1_mass_err_values(ms1_mono_ppm: Option<f64>, prec_tol_ppm: f64) -> [f64; 3] {
    match ms1_mono_ppm {
        Some(p) if p.is_finite() => {
            let sigma = if prec_tol_ppm.is_finite() && prec_tol_ppm > 0.0 {
                0.5 * prec_tol_ppm
            } else {
                0.5 * mumdia_core::config::PREC_TOL_PPM
            };
            let g = fin((-0.5 * (p / sigma).powi(2)).exp());
            [fin(p.abs()), fin(p), g]
        }
        _ => [0.0, 0.0, 0.0],
    }
}

/// Linear-interpolated quantile q in [0,1] over a pre-sorted slice.
fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    if s.len() == 1 {
        return fin(s[0]);
    }
    let pos = q.clamp(0.0, 1.0) * (s.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    fin(s[lo] + (s[hi] - s[lo]) * frac)
}

/// Population standard deviation (0.0 if len < 2 or non-finite).
fn pop_std(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let m: f64 = v.iter().sum::<f64>() / n as f64;
    let var: f64 = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n as f64;
    if var <= 0.0 {
        0.0
    } else {
        fin(var.sqrt())
    }
}

/// Weighted mean of x with weights w (equal length). 0.0 if total weight <= 0.
fn weighted_mean(x: &[f64], w: &[f64]) -> f64 {
    let sw: f64 = w.iter().sum();
    if sw <= 0.0 {
        return 0.0;
    }
    let sx: f64 = x.iter().zip(w).map(|(a, b)| a * b).sum();
    fin(sx / sw)
}

pub fn values(e: &Evidence) -> Vec<f64> {
    let n = NAMES.len();
    let k = e.pred.len();

    // Matched-fragment aligned arrays. Matched = observed at apex.
    let mut ppm: Vec<f64> = Vec::new(); // signed ppm
    let mut absppm: Vec<f64> = Vec::new();
    let mut w_apex: Vec<f64> = Vec::new(); // apex intensity weights
    let mut w_lib: Vec<f64> = Vec::new(); // library (predicted) weights
    let mut theo_mz: Vec<f64> = Vec::new();
    let mut da_err: Vec<f64> = Vec::new(); // |obs_mz - theo_mz|

    let have = k == e.mass_err_ppm.len()
        && k == e.obs_apex.len()
        && k == e.pred.len()
        && k == e.frag_mz.len()
        && k == e.frag_obs_mz.len();

    if have {
        for i in 0..k {
            if e.obs_apex[i] > 0.0 {
                let p = e.mass_err_ppm[i];
                if !p.is_finite() {
                    continue;
                }
                ppm.push(p);
                absppm.push(p.abs());
                w_apex.push(e.obs_apex[i].max(0.0));
                w_lib.push(e.pred[i].max(0.0));
                theo_mz.push(e.frag_mz[i]);
                da_err.push((e.frag_obs_mz[i] - e.frag_mz[i]).abs());
            }
        }
    }

    if ppm.is_empty() {
        return vec![0.0; n];
    }

    // Sorted copy of signed ppm for quantiles.
    let mut sorted = ppm.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));

    // 1. median absolute ppm
    let median_abs = fin(crate::stats::median_or(&mut absppm.clone(), 0.0));

    // 2. signed mean ppm
    let signed_mean = fin(ppm.iter().sum::<f64>() / ppm.len() as f64);

    // 3. population std of signed ppm
    let ppm_std = pop_std(&ppm);

    // 4. IQR of signed ppm
    let q25 = quantile_sorted(&sorted, 0.25);
    let q75 = quantile_sorted(&sorted, 0.75);
    let ppm_iqr = fin(q75 - q25);

    // 5. range of signed ppm
    let ppm_range = fin(sorted[sorted.len() - 1] - sorted[0]);

    // 6. max absolute ppm
    let max_abs = fin(absppm
        .iter()
        .cloned()
        .fold(0.0_f64, |m, v| if v > m { v } else { m }));

    // 7. intensity-weighted absolute ppm
    let iw_abs = weighted_mean(&absppm, &w_apex);

    // 8. intensity-weighted signed ppm
    let iw_signed = weighted_mean(&ppm, &w_apex);

    // 9. intensity-weighted ppm std
    let iw_std = {
        let sw: f64 = w_apex.iter().sum();
        if sw <= 0.0 {
            0.0
        } else {
            let wm = iw_signed;
            let var: f64 = ppm
                .iter()
                .zip(&w_apex)
                .map(|(p, w)| w * (p - wm) * (p - wm))
                .sum::<f64>()
                / sw;
            if var <= 0.0 {
                0.0
            } else {
                fin(var.sqrt())
            }
        }
    };

    // 10. library-weighted absolute ppm
    let lib_abs = weighted_mean(&absppm, &w_lib);

    let tol = if e.frag_tol_ppm.is_finite() && e.frag_tol_ppm > 0.0 {
        e.frag_tol_ppm
    } else {
        FRAG_TOL_PPM
    };
    let half_tol = 0.5 * tol;

    // 11. fraction of matched frags within half tolerance
    let within = absppm.iter().filter(|&&v| v < half_tol).count();
    let frac_within = fin(within as f64 / absppm.len() as f64);

    // 12. off-mass observed-intensity fraction (|ppm| > half tol)
    let total_int: f64 = w_apex.iter().sum();
    let high_int: f64 = absppm
        .iter()
        .zip(&w_apex)
        .filter(|(&p, _)| p > half_tol)
        .map(|(_, &a)| a)
        .sum();
    let high_ppm_frac = if total_int > 0.0 {
        fin(high_int / total_int)
    } else {
        0.0
    };

    // 13. pearson(|ppm|, apex intensity); real matches trend negative
    let ppm_int_anticorr = fin(pearson(&absppm, &w_apex));

    // 14. |pearson(theo m/z, signed ppm)|; nonzero slope = mixed origins
    let mz_trend = fin(pearson(&theo_mz, &ppm).abs());

    // 15. mean absolute m/z error in Da
    let mean_abs_da = fin(da_err.iter().sum::<f64>() / da_err.len() as f64);

    // 16-17. POSITIVE mass-accuracy evidence (all above measure error/badness). A
    // Gaussian kernel exp(-(ppm/sigma)^2/2) rewards fragments tightly on-mass; the
    // offset is already removed upstream so real matches concentrate near 0 ppm and
    // decoys spread across the tolerance. `mass_evidence_gauss` is the predicted-
    // weighted concentration in [0,1]; `mass_log_evidence` is the intensity-
    // accumulated, log-scaled (unbounded, granular) analog of DIA-NN `Mass.Evidence`.
    let sigma_ppm = half_tol;
    let (mut ev_num, mut ev_den, mut ev_acc) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..ppm.len() {
        let g = (-0.5 * (ppm[i] / sigma_ppm).powi(2)).exp();
        ev_num += w_lib[i] * g;
        ev_den += w_lib[i];
        ev_acc += w_apex[i] * g;
    }
    let mass_evidence_gauss = if ev_den > 0.0 {
        fin(ev_num / ev_den)
    } else {
        0.0
    };
    let mass_log_evidence = fin((1.0 + ev_acc).ln());

    vec![
        median_abs,
        signed_mean,
        ppm_std,
        ppm_iqr,
        ppm_range,
        max_abs,
        iw_abs,
        iw_signed,
        iw_std,
        lib_abs,
        frac_within,
        high_ppm_frac,
        ppm_int_anticorr,
        mz_trend,
        mean_abs_da,
        mass_evidence_gauss,
        mass_log_evidence,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::features::Evidence;

    #[test]
    fn dynamic_frag_tol_matches_20ppm_default_and_sharpens_at_5ppm() {
        let make_ev = |tol: f64| Evidence {
            axis: vec![],
            traces: vec![],
            axis_full: vec![],
            traces_full: vec![],
            pred: vec![1.0],
            obs_apex: vec![100.0],
            is_b: vec![false],
            ordinal: vec![1],
            frag_charge: vec![1],
            frag_mz: vec![500.0],
            frag_obs_mz: vec![500.003],
            mass_err_ppm: vec![6.0],
            apex_idx: 0,
            ref_profile: vec![],
            ref_profile_full: vec![],
            pair_stats: None,
            apex_rt: 100.0,
            rt_pred_cal: 100.0,
            rt_lo: f64::NAN,
            rt_hi: f64::NAN,
            rt_w_global: f64::NAN,
            rt_err: 0.0,
            gradient: 1.0,
            precursor_mz: 500.0,
            charge: 2,
            seq_len: 8,
            n_matched: 1,
            n_predicted: 1,
            seed_score: 0.0,
            seed_identified: 0.0,
            apex_intensity: 100.0,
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
            frag_tol_ppm: tol,
        };
        let e20 = make_ev(20.0);
        let v20 = values(&e20);
        let e5 = make_ev(5.0);
        let v5 = values(&e5);

        // NAMES[10] = frac_frag_within_half_tol, NAMES[11] = high_ppm_intensity_frac,
        // NAMES[15] = mass_evidence_gauss
        assert_eq!(v20[10], 1.0);
        assert_eq!(v20[11], 0.0);
        assert_eq!(v5[10], 0.0);
        assert_eq!(v5[11], 1.0);
        assert!(v5[15] < v20[15]);
        assert_eq!(e20.frag_tol_ppm, 20.0);
    }

    #[test]
    fn ms1_mass_err_features_scale_and_handle_missing() {
        assert_eq!(ms1_mass_err_values(None, 5.0), [0.0, 0.0, 0.0]);
        assert_eq!(ms1_mass_err_values(Some(f64::NAN), 5.0), [0.0, 0.0, 0.0]);
        let v = ms1_mass_err_values(Some(-2.5), 5.0);
        assert!((v[0] - 2.5).abs() < 1e-12);
        assert!((v[1] + 2.5).abs() < 1e-12);
        // sigma = 2.5 -> (-0.5 * (-2.5/2.5)^2).exp() = exp(-0.5)
        assert!((v[2] - (-0.5f64).exp()).abs() < 1e-12);
    }
}
