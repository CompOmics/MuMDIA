//! Extended feature family: fragment mass-error dispersion + evidence breadth
//! (sensitivity_plan spec 03 §8.1-8.2, backlog P5.1/P5.2).
//!
//! A correct identification matches its fragments with small AND mutually
//! consistent mass errors, and spreads its observed intensity across many of its
//! predicted transitions (breadth of evidence). A chimeric/interfered match tends
//! to have scattered mass errors and its signal concentrated in one or two
//! coincidental channels. These features summarize the DISTRIBUTION of per-
//! fragment mass errors and how the observed evidence is spread, complementing the
//! single-number mass-accuracy family. Intensity here is used only for shape
//! (participation ratio, concentration), not as an absolute magnitude, so it is
//! robust to the chimeric-intensity problem in DIA.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items in
//! the same order; every value is finite; label-blind; emitted for every PSM.
use super::Evidence;
use crate::stats::std_sample;

pub const NAMES: &[&str] = &[
    "frag_mass_err_median",     // median signed ppm over matched fragments
    "frag_mass_err_abs_median", // median |ppm|
    "frag_mass_err_std",        // dispersion of ppm (consistency)
    "frag_mass_err_iqr",        // robust dispersion of ppm
    "frag_mass_err_max_abs",    // worst |ppm|
    "frag_mass_err_range",      // max - min ppm
    "effective_frag_count",     // inverse participation ratio of observed intensity
    "evidence_concentration",   // fraction of observed intensity in the strongest fragment
    "frac_top3_pred_observed",  // fraction of the top-3 predicted ions actually observed
    "frac_top5_pred_observed",  // fraction of the top-5 predicted ions actually observed
];

/// Linear-interpolated percentile (q in [0,1]) of an unsorted slice.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Fraction of the top-`k` predicted fragments (by predicted intensity) that are
/// actually observed at the apex (obs_apex > 0). Breadth of the STRONG ions.
#[cfg(test)]
fn frac_top_pred_observed(pred: &[f64], obs: &[f64], k: usize) -> f64 {
    let mut idx = Vec::new();
    frac_top_pred_observed_into(pred, obs, k, &mut idx)
}

fn frac_top_pred_observed_into(pred: &[f64], obs: &[f64], k: usize, idx: &mut Vec<usize>) -> f64 {
    let n = pred.len().min(obs.len());
    if n == 0 {
        return 0.0;
    }
    idx.clear();
    idx.extend(0..n);
    idx.sort_by(|&a, &b| crate::stats::cmp_desc_nan_last_f64(pred[a], pred[b]));
    let take = k.min(n);
    if take == 0 {
        return 0.0;
    }
    let hit = idx[..take].iter().filter(|&&i| obs[i] > 0.0).count();
    hit as f64 / take as f64
}

#[cfg(test)]
pub fn values(e: &Evidence) -> Vec<f64> {
    let mut out = vec![0.0; NAMES.len()];
    let mut scratch = super::FamilyScratch::default();
    values_into(e, &mut scratch, &mut out);
    out
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let errs = &mut scratch.f0;
    let abs_errs = &mut scratch.f1;
    errs.clear();
    for (&m, &o) in e.mass_err_ppm.iter().zip(&e.obs_apex) {
        if o > 0.0 && m.is_finite() {
            errs.push(m);
        }
    }
    let err_std = std_sample(errs);

    let (median, abs_median, iqr, max_abs, range) = if errs.is_empty() {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        abs_errs.clear();
        abs_errs.extend(errs.iter().map(|x| x.abs()));
        errs.sort_by(|a, b| a.total_cmp(b));
        abs_errs.sort_by(|x, y| x.total_cmp(y));
        let med = percentile(errs, 0.5);
        let abs_med = percentile(abs_errs, 0.5);
        let iqr = percentile(errs, 0.75) - percentile(errs, 0.25);
        let max_abs = abs_errs[abs_errs.len() - 1];
        let range = errs[errs.len() - 1] - errs[0];
        (med, abs_med, iqr, max_abs, range)
    };

    // Evidence spread over observed intensity (scalar pass, zero alloc).
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_obs = 0.0f64;
    for &x in &e.obs_apex {
        if x > 0.0 {
            sum += x;
            sum_sq += x * x;
            max_obs = max_obs.max(x);
        }
    }
    let effective_frag_count = if sum_sq > 0.0 {
        sum * sum / sum_sq
    } else {
        0.0
    };
    let evidence_concentration = if sum > 0.0 { max_obs / sum } else { 0.0 };

    let top3 = frac_top_pred_observed_into(&e.pred, &e.obs_apex, 3, &mut scratch.idx0);
    let top5 = frac_top_pred_observed_into(&e.pred, &e.obs_apex, 5, &mut scratch.idx0);

    let vals = [
        median,
        abs_median,
        err_std,
        iqr,
        max_abs,
        range,
        effective_frag_count,
        evidence_concentration,
        top3,
        top5,
    ];
    for (dst, x) in out[..NAMES.len()].iter_mut().zip(vals) {
        *dst = if x.is_finite() { x } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(pred: Vec<f64>, obs: Vec<f64>, err: Vec<f64>) -> Evidence {
        Evidence {
            axis: vec![],
            traces: vec![],
            axis_full: vec![],
            traces_full: vec![],
            pred,
            obs_apex: obs,
            is_b: vec![],
            ordinal: vec![],
            frag_charge: vec![],
            frag_mz: vec![],
            frag_obs_mz: vec![],
            mass_err_ppm: err,
            apex_idx: 0,
            ref_profile: vec![],
            // No full window in this fixture, so no full-window reference profile.
            ref_profile_full: vec![],
            pair_stats: None,
            apex_rt: 0.0,
            rt_pred_cal: 0.0,
            rt_lo: f64::NAN,
            rt_hi: f64::NAN,
            rt_w_global: f64::NAN,
            rt_err: 0.0,
            gradient: 0.0,
            precursor_mz: 0.0,
            charge: 2,
            seq_len: 0,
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
    fn names_match_values_len_and_finite() {
        let v = values(&ev(
            vec![9.0, 5.0, 1.0],
            vec![8.0, 4.0, 0.0],
            vec![1.0, -2.0, 50.0],
        ));
        assert_eq!(v.len(), NAMES.len());
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn only_observed_fragments_count_toward_mass_error() {
        // third fragment is unobserved (obs 0) with a huge error -> excluded
        let v = values(&ev(
            vec![9.0, 5.0, 1.0],
            vec![8.0, 4.0, 0.0],
            vec![1.0, -1.0, 999.0],
        ));
        let maxabs_i = NAMES
            .iter()
            .position(|n| *n == "frag_mass_err_max_abs")
            .unwrap();
        assert!(v[maxabs_i] <= 1.0 + 1e-9); // 999 excluded, only |1|,|-1|
    }

    #[test]
    fn a_non_finite_mass_error_is_left_out_like_an_unobserved_fragment() {
        // The six mass-error values of an observed fragment with a NaN error are those of
        // the two finite errors alone.
        let pred = vec![9.0, 5.0, 1.0];
        let dirty = values(&ev(
            pred.clone(),
            vec![8.0, 4.0, 2.0],
            vec![1.0, -1.0, f64::NAN],
        ));
        let clean = values(&ev(pred, vec![8.0, 4.0, 0.0], vec![1.0, -1.0, 999.0]));
        assert_eq!(dirty[..6], clean[..6]);
        let range_i = NAMES
            .iter()
            .position(|n| *n == "frag_mass_err_range")
            .unwrap();
        assert_eq!(dirty[range_i], 2.0);
        // A NaN predicted intensity is not one of the "top" predicted ions.
        assert_eq!(
            frac_top_pred_observed(&[f64::NAN, 5.0, 3.0], &[0.0, 1.0, 1.0], 2),
            1.0
        );
    }

    #[test]
    fn breadth_of_top_predicted_ions() {
        // top-3 predicted = frags 0,1,2 (pred 9,5,3); obs>0 for 0 and 1 only -> 2/3
        let v = values(&ev(
            vec![9.0, 5.0, 3.0, 1.0],
            vec![8.0, 4.0, 0.0, 2.0],
            vec![0.0; 4],
        ));
        let t3 = NAMES
            .iter()
            .position(|n| *n == "frac_top3_pred_observed")
            .unwrap();
        assert!((v[t3] - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn concentration_high_when_one_dominant_fragment() {
        let v = values(&ev(vec![1.0, 1.0], vec![100.0, 1.0], vec![0.0, 0.0]));
        let conc = NAMES
            .iter()
            .position(|n| *n == "evidence_concentration")
            .unwrap();
        assert!(v[conc] > 0.9);
    }

    #[test]
    fn values_into_overwrites_and_reuses_scratch() {
        let mut scratch = super::super::FamilyScratch::default();
        let mut out = vec![99.0; NAMES.len()];
        values_into(&ev(vec![], vec![], vec![]), &mut scratch, &mut out);
        assert!(out.iter().all(|&x| x.to_bits() == 0.0_f64.to_bits()));
        let e = ev(
            vec![9.0, 5.0, 3.0, 1.0],
            vec![8.0, 4.0, 0.0, 2.0],
            vec![1.0, -3.0, 50.0, 2.0],
        );
        out.fill(-7.0);
        values_into(&e, &mut scratch, &mut out);
        assert_eq!(
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            values(&e).iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}
