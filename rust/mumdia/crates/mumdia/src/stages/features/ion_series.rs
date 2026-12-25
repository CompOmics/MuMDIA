//! Extended feature family: ion_series.
//!
//! Contract: `NAMES` and `values(&Evidence)` return the same number of items
//! in the same order. Names are globally unique, snake_case, and append-only
//! (they are part of the frozen extended feature schema). See the `Evidence`
//! struct in `stages/features.rs` for the available per-PSM evidence, and use
//! the shared kernels `crate::stats::{pearson, cosine, spectral_angle}` plus the
//! parent helpers `super::{mean, normalize_sum, best_xcorr, smooth3}`.
//!
//! b/y series coverage, ladder contiguity, complementarity, per-series
//! similarity and co-elution. `ordinal` and ion type come from the library.
//! Every value is finite: divisions are denominator-guarded, empty reductions
//! yield 0.0, and any non-finite intermediate is coerced to 0.0.
use super::Evidence;
use crate::stats::fin;
use crate::stats::{cosine, pearson, pearson_vs, spectral_angle, Centered};
use mumdia_core::constants::PROTON;

pub const NAMES: &[&str] = &[
    "n_matched_b",
    "n_matched_y",
    "frac_matched_b",
    "frac_matched_y",
    "by_count_balance",
    "by_intensity_ratio",
    "by_ratio_agreement",
    "by_ratio_consistency",
    "longest_b_run",
    "longest_y_run",
    "longest_run_max",
    "longest_run_frac_length",
    "series_coverage_b",
    "series_coverage_y",
    "sequence_coverage",
    "series_gap_fraction",
    "by_complement_count",
    "by_complement_mz_consistency",
    "by_complement_coelution",
    "ordinal_intensity_concordance_y",
    "ordinal_intensity_concordance_b",
    "series_coelution_y",
    "series_coelution_b",
    "spectral_angle_b",
    "spectral_angle_y",
    "pearson_b",
    "pearson_y",
    "cosine_charge1",
    "cosine_charge2",
    "charge_corr_balance",
    "mean_matched_ordinal_norm",
    "by_ion_contiguous_intensity",
    "by_ion_contiguous_lib_frac",
    "both_series_present",
];

const EPS: f64 = 1e-9;

#[inline]
fn matched(e: &Evidence, i: usize) -> bool {
    e.obs_apex[i] > 0.0
}

/// Sort and deduplicate in place: the distinct ordinals of a series as a set.
fn into_set_in_place<T: Ord>(v: &mut Vec<T>) {
    v.sort_unstable();
    v.dedup();
}

/// Longest run of consecutive integers among a set of ordinals (sorted, distinct).
fn longest_consecutive(sorted: &[u32]) -> u32 {
    if sorted.is_empty() {
        return 0;
    }
    let mut best = 1u32;
    let mut cur = 1u32;
    for w in sorted.windows(2) {
        if w[1] == w[0] + 1 {
            cur += 1;
            if cur > best {
                best = cur;
            }
        } else if w[1] != w[0] {
            cur = 1;
        }
    }
    best
}

/// Mean pairwise population Pearson over the peak traces of the fragments `idx` (in that
/// order), with `corr(a, b)` the correlation of fragments `a` and `b`.
fn mean_pairwise_pearson(idx: &[usize], corr: impl Fn(usize, usize) -> f64) -> f64 {
    let n = idx.len();
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut cnt = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            sum += fin(corr(idx[i], idx[j]));
            cnt += 1.0;
        }
    }
    if cnt > 0.0 {
        fin(sum / cnt)
    } else {
        0.0
    }
}

/// Step-direction concordance between observed and predicted intensity along a
/// series ordered by ordinal. Fraction of adjacent pairs whose sign agrees.
fn ordinal_concordance_in_place(items: &mut [(u32, f64, f64)]) -> f64 {
    // items: (ordinal, obs, pred), only matched fragments of one series.
    if items.len() < 2 {
        return 0.0;
    }
    items.sort_by_key(|a| a.0);
    let sign = |x: f64| -> i32 {
        if x > 0.0 {
            1
        } else if x < 0.0 {
            -1
        } else {
            0
        }
    };
    let mut agree = 0.0;
    let mut total = 0.0;
    for w in items.windows(2) {
        let os = sign(w[1].1 - w[0].1);
        let ps = sign(w[1].2 - w[0].2);
        if os == ps {
            agree += 1.0;
        }
        total += 1.0;
    }
    if total > 0.0 {
        agree / total
    } else {
        0.0
    }
}

pub(super) fn values_into(e: &Evidence, scratch: &mut super::FamilyScratch, out: &mut [f64]) {
    let k = e.pred.len();
    let lf = e.seq_len as f64;
    let lm1 = lf - 1.0; // backbone cleavage sites
    let l_i = e.seq_len as i64;

    let b_idx = &mut scratch.idx0;
    let y_idx = &mut scratch.idx1;
    let tmp_idx = &mut scratch.idx2;
    let b_ord_matched = &mut scratch.u32_0;
    let y_ord_matched = &mut scratch.u32_1;
    let sites = &mut scratch.i64_0;
    let items = &mut scratch.items_0;
    let b_lib = &mut scratch.f0;
    let b_obs = &mut scratch.f1;
    let y_lib = &mut scratch.f2;
    let y_obs = &mut scratch.f3;

    // Series index partitions.
    b_idx.clear();
    y_idx.clear();
    for i in 0..k {
        if e.is_b[i] {
            b_idx.push(i);
        } else {
            y_idx.push(i);
        }
    }

    // Matched counts per series.
    let n_matched_b = b_idx.iter().filter(|&&i| matched(e, i)).count() as f64;
    let n_matched_y = y_idx.iter().filter(|&&i| matched(e, i)).count() as f64;
    let n_pred_b = b_idx.len() as f64;
    let n_pred_y = y_idx.len() as f64;

    let frac_matched_b = if n_pred_b > 0.0 {
        n_matched_b / n_pred_b
    } else {
        0.0
    };
    let frac_matched_y = if n_pred_y > 0.0 {
        n_matched_y / n_pred_y
    } else {
        0.0
    };

    let by_count_balance = {
        let mx = n_matched_b.max(n_matched_y);
        if mx > 0.0 {
            n_matched_b.min(n_matched_y) / mx
        } else {
            0.0
        }
    };

    // Series apex-intensity sums (observed) and predicted sums.
    let bo: f64 = b_idx.iter().map(|&i| e.obs_apex[i].max(0.0)).sum();
    let yo: f64 = y_idx.iter().map(|&i| e.obs_apex[i].max(0.0)).sum();
    let bp: f64 = b_idx.iter().map(|&i| e.pred[i].max(0.0)).sum();
    let yp: f64 = y_idx.iter().map(|&i| e.pred[i].max(0.0)).sum();

    let by_intensity_ratio = {
        let den = bo + yo + EPS;
        fin(yo / den)
    };

    let by_ratio_agreement = {
        let lo = ((bo + EPS) / (yo + EPS)).ln();
        let lp = ((bp + EPS) / (yp + EPS)).ln();
        fin((0.5 * (lo - lp)).tanh().abs())
    };

    let both_series_present = if n_matched_b > 0.0 && n_matched_y > 0.0 {
        1.0
    } else {
        0.0
    };

    let by_ratio_consistency = {
        let fo = {
            let d = bo + yo;
            if d > 0.0 {
                bo / d
            } else {
                0.0
            }
        };
        let fp = {
            let d = bp + yp;
            if d > 0.0 {
                bp / d
            } else {
                0.0
            }
        };
        (fo - fp).abs()
    };

    // Matched ordinal sets per series (for runs, coverage, gaps).
    b_ord_matched.clear();
    for &i in b_idx.iter() {
        if matched(e, i) {
            b_ord_matched.push(e.ordinal[i]);
        }
    }
    into_set_in_place(b_ord_matched);

    y_ord_matched.clear();
    for &i in y_idx.iter() {
        if matched(e, i) {
            y_ord_matched.push(e.ordinal[i]);
        }
    }
    into_set_in_place(y_ord_matched);

    let longest_b_run = longest_consecutive(b_ord_matched) as f64;
    let longest_y_run = longest_consecutive(y_ord_matched) as f64;
    let longest_run_max = longest_b_run.max(longest_y_run);
    let longest_run_frac_length = if lm1 > 0.0 {
        longest_run_max / lm1
    } else {
        0.0
    };

    let series_coverage_b = if lm1 > 0.0 {
        b_ord_matched.len() as f64 / lm1
    } else {
        0.0
    };
    let series_coverage_y = if lm1 > 0.0 {
        y_ord_matched.len() as f64 / lm1
    } else {
        0.0
    };

    // sequence_coverage: union of covered cleavage sites in 1..=L-1.
    let sequence_coverage = {
        sites.clear();
        for &o in b_ord_matched.iter() {
            let s = o as i64;
            if s >= 1 && s < l_i {
                sites.push(s);
            }
        }
        for &o in y_ord_matched.iter() {
            let s = l_i - o as i64;
            if s >= 1 && s < l_i {
                sites.push(s);
            }
        }
        into_set_in_place(sites);
        if lm1 > 0.0 {
            sites.len() as f64 / lm1
        } else {
            0.0
        }
    };

    // series_gap_fraction (reusing `sites` for the union of matched ordinals).
    let series_gap_fraction = {
        sites.clear();
        for &o in b_ord_matched.iter() {
            sites.push(o as i64);
        }
        for &o in y_ord_matched.iter() {
            sites.push(o as i64);
        }
        into_set_in_place(sites);
        if sites.len() < 2 {
            0.0
        } else {
            let mn = sites[0];
            let mx = sites[sites.len() - 1];
            let span = (mx - mn) as f64 + 1.0;
            let present = sites.len() as f64;
            if span > 0.0 {
                fin((span - present) / span)
            } else {
                0.0
            }
        }
    };

    // Complementarity: pair b_k with y_{L-k}.
    let mut by_complement_count = 0.0;
    for &kord in b_ord_matched.iter() {
        let comp = l_i - kord as i64;
        if comp >= 1
            && comp < l_i
            && comp <= u32::MAX as i64
            && y_ord_matched.binary_search(&(comp as u32)).is_ok()
        {
            by_complement_count += 1.0;
        }
    }

    // by_complement_mz_consistency.
    let by_complement_mz_consistency = {
        let mut acc = 0.0;
        let mut cnt = 0.0;
        if e.charge > 0 {
            let neutral = e.precursor_mz * e.charge as f64 - e.charge as f64 * PROTON;
            let target = neutral + 2.0 * PROTON;
            if target > 0.0 {
                for &bi in b_idx.iter() {
                    if !matched(e, bi) || e.frag_charge[bi] != 1 || e.frag_obs_mz[bi] <= 0.0 {
                        continue;
                    }
                    let comp = l_i - e.ordinal[bi] as i64;
                    if comp < 1 || comp > l_i - 1 || comp > u32::MAX as i64 {
                        continue;
                    }
                    let comp_u = comp as u32;
                    for &yi in y_idx.iter() {
                        if e.ordinal[yi] == comp_u
                            && matched(e, yi)
                            && e.frag_charge[yi] == 1
                            && e.frag_obs_mz[yi] > 0.0
                        {
                            let s = e.frag_obs_mz[bi] + e.frag_obs_mz[yi];
                            let ppm = (s - target).abs() / target * 1e6;
                            acc += fin(ppm);
                            cnt += 1.0;
                            break;
                        }
                    }
                }
            }
        }
        if cnt > 0.0 {
            fin(acc / cnt)
        } else {
            0.0
        }
    };

    let stats = e
        .pair_stats
        .as_ref()
        .filter(|s| e.traces.len() == k && s.fits(k, e.ref_profile.len()));
    let pair_corr = |a: usize, b: usize| -> f64 {
        match stats {
            Some(s) => s.corr(a, b),
            None => pearson(&e.traces[a], &e.traces[b]),
        }
    };

    // by_complement_coelution.
    let has_traces = e.traces.len() == k;
    let by_complement_coelution = {
        let mut acc = 0.0;
        let mut cnt = 0.0;
        if has_traces {
            for &bi in b_idx.iter() {
                if !matched(e, bi) {
                    continue;
                }
                let comp = l_i - e.ordinal[bi] as i64;
                if comp < 1 || comp > l_i - 1 || comp > u32::MAX as i64 {
                    continue;
                }
                let comp_u = comp as u32;
                for &yi in y_idx.iter() {
                    if e.ordinal[yi] == comp_u && matched(e, yi) {
                        acc += fin(pair_corr(bi, yi));
                        cnt += 1.0;
                        break;
                    }
                }
            }
        }
        if cnt > 0.0 {
            fin(acc / cnt)
        } else {
            0.0
        }
    };

    // ordinal_intensity_concordance (matched fragments per series).
    items.clear();
    for &i in y_idx.iter() {
        if matched(e, i) {
            items.push((e.ordinal[i], e.obs_apex[i], e.pred[i]));
        }
    }
    let ordinal_intensity_concordance_y = ordinal_concordance_in_place(items);

    items.clear();
    for &i in b_idx.iter() {
        if matched(e, i) {
            items.push((e.ordinal[i], e.obs_apex[i], e.pred[i]));
        }
    }
    let ordinal_intensity_concordance_b = ordinal_concordance_in_place(items);

    // Per-series co-elution: mean pairwise pearson among matched peak traces.
    let series_coelution_y = if has_traces {
        tmp_idx.clear();
        for &i in y_idx.iter() {
            if matched(e, i) {
                tmp_idx.push(i);
            }
        }
        mean_pairwise_pearson(tmp_idx, pair_corr)
    } else {
        0.0
    };
    let series_coelution_b = if has_traces {
        tmp_idx.clear();
        for &i in b_idx.iter() {
            if matched(e, i) {
                tmp_idx.push(i);
            }
        }
        mean_pairwise_pearson(tmp_idx, pair_corr)
    } else {
        0.0
    };

    // Per-series library-vs-observed spectral similarity (all fragments).
    b_lib.clear();
    b_obs.clear();
    for &i in b_idx.iter() {
        b_lib.push(e.pred[i]);
        b_obs.push(e.obs_apex[i]);
    }
    y_lib.clear();
    y_obs.clear();
    for &i in y_idx.iter() {
        y_lib.push(e.pred[i]);
        y_obs.push(e.obs_apex[i]);
    }
    let spectral_angle_b = fin(spectral_angle(b_lib, b_obs));
    let spectral_angle_y = fin(spectral_angle(y_lib, y_obs));
    let pearson_b = fin(pearson(b_lib, b_obs));
    let pearson_y = fin(pearson(y_lib, y_obs));

    // Charge-resolved cosine similarity and charge_corr_balance (reusing tmp_idx, b_lib, b_obs).
    let do_charge_corr = has_traces && e.ref_profile.len() == e.axis.len();
    let ref_c: Option<Centered> = if do_charge_corr && stats.is_none() {
        Some(Centered::new(&e.ref_profile))
    } else {
        None
    };
    let ref_corr = |i: usize| -> f64 {
        match stats {
            Some(st) => st.ref_corr()[i],
            None => pearson_vs(
                &e.traces[i],
                &e.ref_profile,
                ref_c.as_ref().expect("ref_c built"),
            ),
        }
    };
    let mean_refcorr = |idx: &[usize]| -> f64 {
        let mut s = 0.0;
        let mut c = 0.0;
        for &i in idx {
            s += fin(ref_corr(i));
            c += 1.0;
        }
        if c > 0.0 {
            s / c
        } else {
            0.0
        }
    };

    tmp_idx.clear();
    b_lib.clear();
    b_obs.clear();
    for i in 0..k {
        if e.frag_charge[i] == 1 {
            tmp_idx.push(i);
            b_lib.push(e.pred[i]);
            b_obs.push(e.obs_apex[i]);
        }
    }
    let cosine_charge1 = fin(cosine(b_lib, b_obs));
    let m1 = if do_charge_corr {
        mean_refcorr(tmp_idx)
    } else {
        0.0
    };

    tmp_idx.clear();
    b_lib.clear();
    b_obs.clear();
    for i in 0..k {
        if e.frag_charge[i] >= 2 {
            tmp_idx.push(i);
            b_lib.push(e.pred[i]);
            b_obs.push(e.obs_apex[i]);
        }
    }
    let cosine_charge2 = if tmp_idx.len() >= 2 {
        fin(cosine(b_lib, b_obs))
    } else {
        0.0
    };
    let charge_corr_balance = if do_charge_corr {
        let m2 = mean_refcorr(tmp_idx);
        let mx = m1.max(m2);
        let mn = m1.min(m2);
        if mx.abs() > EPS {
            fin(mn / mx)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // mean_matched_ordinal_norm.
    let mean_matched_ordinal_norm = {
        let mut s = 0.0;
        let mut c = 0.0;
        for i in 0..k {
            if matched(e, i) {
                s += e.ordinal[i] as f64;
                c += 1.0;
            }
        }
        if c > 0.0 && lf > 0.0 {
            fin((s / c) / lf)
        } else {
            0.0
        }
    };

    // Contiguous ladder members.
    let mut contig_apex = 0.0;
    let mut contig_lib = 0.0;
    let total_lib: f64 = e.pred.iter().map(|v| v.max(0.0)).sum();
    for i in 0..k {
        if !matched(e, i) {
            continue;
        }
        let ord = e.ordinal[i];
        let set = if e.is_b[i] {
            &b_ord_matched[..]
        } else {
            &y_ord_matched[..]
        };
        let has_neighbor = (ord > 0 && set.contains(&(ord - 1))) || set.contains(&(ord + 1));
        if has_neighbor {
            contig_apex += e.obs_apex[i].max(0.0);
            contig_lib += e.pred[i].max(0.0);
        }
    }
    let by_ion_contiguous_intensity = fin((1.0 + contig_apex).ln());
    let by_ion_contiguous_lib_frac = if total_lib > 0.0 {
        fin(contig_lib / total_lib)
    } else {
        0.0
    };

    let vals = [
        n_matched_b,
        n_matched_y,
        frac_matched_b,
        frac_matched_y,
        by_count_balance,
        by_intensity_ratio,
        by_ratio_agreement,
        by_ratio_consistency,
        longest_b_run,
        longest_y_run,
        longest_run_max,
        longest_run_frac_length,
        series_coverage_b,
        series_coverage_y,
        sequence_coverage,
        series_gap_fraction,
        by_complement_count,
        by_complement_mz_consistency,
        by_complement_coelution,
        ordinal_intensity_concordance_y,
        ordinal_intensity_concordance_b,
        series_coelution_y,
        series_coelution_b,
        spectral_angle_b,
        spectral_angle_y,
        pearson_b,
        pearson_y,
        cosine_charge1,
        cosine_charge2,
        charge_corr_balance,
        mean_matched_ordinal_norm,
        by_ion_contiguous_intensity,
        by_ion_contiguous_lib_frac,
        both_series_present,
    ];
    for (dst, v) in out[..NAMES.len()].iter_mut().zip(vals) {
        *dst = fin(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ion_series_values_into_matches_with_and_without_pair_stats() {
        let t = 8usize;
        let traces: Vec<Vec<f64>> = (0..6)
            .map(|f| {
                (0..t)
                    .map(|i| (-(i as f64 - 4.0).powi(2) / 3.0).exp() * (f + 1) as f64)
                    .collect()
            })
            .collect();
        let pred = vec![3.0, 2.0, 1.5, 1.0, 0.8, 0.5];
        let obs = vec![3.0, 2.2, 1.4, 0.0, 0.9, 0.4];
        let refp = super::super::weighted_reference_full(&traces, &pred, t);
        let axis: Vec<f64> = (0..t).map(|i| i as f64).collect();
        let make = |ps: Option<super::super::PairStats>| Evidence {
            axis: axis.clone(),
            traces: traces.clone(),
            axis_full: axis.clone(),
            traces_full: traces.clone(),
            pred: pred.clone(),
            obs_apex: obs.clone(),
            is_b: vec![true, true, true, false, false, false],
            ordinal: vec![2, 3, 4, 2, 3, 4],
            frag_charge: vec![1, 1, 2, 1, 2, 2],
            frag_mz: vec![300.0, 400.0, 500.0, 350.0, 450.0, 550.0],
            frag_obs_mz: vec![300.001, 400.001, 500.001, 350.001, 450.001, 550.001],
            mass_err_ppm: vec![0.0; 6],
            apex_idx: 4,
            ref_profile: refp.clone(),
            ref_profile_full: refp.clone(),
            pair_stats: ps,
            apex_rt: 4.0,
            rt_pred_cal: 4.0,
            rt_lo: f64::NAN,
            rt_hi: f64::NAN,
            rt_w_global: f64::NAN,
            rt_err: 0.0,
            gradient: 1.0,
            precursor_mz: 400.0,
            charge: 2,
            seq_len: 7,
            n_matched: 5,
            n_predicted: 6,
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
        let mut scratch = super::super::FamilyScratch::default();
        let mut a = vec![99.0; NAMES.len()];
        let mut b = vec![-5.0; NAMES.len()];
        values_into(&make(None), &mut scratch, &mut a);
        let ps = super::super::PairStats::new(&traces, t, &refp, &traces, &refp);
        values_into(&make(Some(ps)), &mut scratch, &mut b);
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert!(a.iter().all(|x| x.is_finite()));
    }
}
