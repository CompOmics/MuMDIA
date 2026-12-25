//! Unfragmented-precursor and multi-scale Q1 scores of scanning-quadrupole spectra
//! (`features.q1_precursor`, `features.q1_multiscale`).
//!
//! Both are read from the per-fragment decision's RT x step patch ([`super::q1frag`]) of a row
//! of `extract.q1_fragments`, at its 2D apex, and written to psms_extracted v8.
//!
//! **The unfragmented precursor** ([`precursor_scores`]). Part of a precursor survives the
//! collision cell, and in a ZT Scan MS2 spectrum it shows up at its own m/z in the steps whose
//! window transmits it. Each isotope (M0, M+1, M+2) is one ion, so its Q1 profile is the
//! calibrated window centred on that isotope's m/z, and the three are read like fragments of
//! their own ([`super::q1frag::CandQ1::precursor`]) on the cells of the fragment patch. From
//! them: the isotopes present by the decision's coherent-cell rule, the precursor's share of
//! the precursor plus fragment intensity at the 2D apex, one shift of the isotopes' Q1
//! profiles from where the calibrated window puts them (the least-squares grid and parabola of
//! the fragments' shared centre, width as calibrated) and their residual under it, the
//! correlation of each present fragment's Q1 profile with the precursor's (its isotopes
//! summed), the fragments whose own Q1 centre lies within the decision's offset tolerance of
//! the precursor's shift (and whose 2D correlation reaches the floor), and the distance
//! between that shift and the fragments' shared centre. A fragment of this precursor sits
//! where the precursor sits; one borrowed from a co-isolated precursor does not.
//!
//! **Multi-scale scores** ([`multiscale`]). Over the 3, 7 and 11 steps centred on the step
//! nearest the fragments' fitted Q1 centre ([`SCALES`]), with the Q1 profiles of the patch at
//! the 2D apex: the mean correlation of every present fragment's profile with the most intense
//! fragment's, the residual (`1 - R^2`, with a scale and a floor) of the fragments' consensus
//! profile against their mean expected transmission at the fitted centre and width, the most
//! intense fragment's intensity-weighted Q1 centroid against its expected centre (steps), and
//! with the precursor read, the mean correlation of the fragments' profiles with the
//! precursor's. The narrow scale reads the transmission's flat top, where a fragment of the
//! precursor and one of a neighbour one or two steps away look alike only in intensity; the
//! wide one reads its edges, where they part.
//!
//! Deterministic: every sum runs in fragment and step order, ties keep the first.

use mumdia_core::config::Q1FragModel;

use super::q1frag::{
    mu_of, presence, profiles, refine, resid_ratio, sse_of, sst_of, transmission, CandQ1, Decision,
    Patch, ABSENT, MU_MAX, MU_N,
};
use crate::stats::pearson;

/// The precursor isotopes read in the MS2 patch: M0, M+1 and M+2.
pub const PREC_ISOTOPES: usize = 3;
/// The Q1 windows of the multi-scale scores, in steps centred on the Q1 apex step.
pub const SCALES: [usize; 3] = [3, 7, 11];
/// Widest scale in [`SCALES`], sizing the stack buffers in [`multiscale_with_profiles`].
const MAX_SCALE: usize = 11;
const _: () = assert!(SCALES[0] <= MAX_SCALE && SCALES[1] <= MAX_SCALE && SCALES[2] <= MAX_SCALE);

/// The `q1p_*` columns of psms_extracted v8 (`features.q1_precursor`), in the order
/// [`precursor_scores`] returns them; also the feature names.
pub const Q1P_COLUMNS: &[&str] = &[
    "q1p_n_iso",
    "q1p_share",
    "q1p_offset",
    "q1p_resid",
    "q1p_frag_corr_mean",
    "q1p_frag_corr_max",
    "q1p_n_belong",
    "q1p_centre_agree",
];

/// The `q1m*` columns of every scale (`features.q1_multiscale`), in the order
/// [`multiscale`] returns them.
pub const Q1M_COLUMNS: &[&str] = &[
    "q1m3_corr_best",
    "q1m3_shape",
    "q1m3_centroid",
    "q1m7_corr_best",
    "q1m7_shape",
    "q1m7_centroid",
    "q1m11_corr_best",
    "q1m11_shape",
    "q1m11_centroid",
];

/// The precursor-referenced `q1m*` columns, written after [`Q1M_COLUMNS`] when
/// `features.q1_precursor` is on as well.
pub const Q1M_PREC_COLUMNS: &[&str] = &["q1m3_corr_prec", "q1m7_corr_prec", "q1m11_corr_prec"];

/// The `q1m*` columns written: [`Q1M_COLUMNS`], then [`Q1M_PREC_COLUMNS`] when the precursor is
/// read (`prec`).
pub fn q1m_columns(prec: bool) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Q1M_COLUMNS.to_vec();
    if prec {
        v.extend_from_slice(Q1M_PREC_COLUMNS);
    }
    v
}

/// The `q1p_*` values of a row without a patch (its apex not in the sweep): nothing present,
/// no shift (0), residual 1, no agreement ([`MU_MAX`]).
pub fn empty_precursor() -> Vec<f64> {
    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, MU_MAX]
}

/// The `q1m*` values of a row without a patch: no correlation, residual 1, centroid 0.
pub fn empty_multiscale(prec: bool) -> Vec<f64> {
    let mut v = Vec::with_capacity(4 * SCALES.len());
    for _ in SCALES {
        v.extend_from_slice(&[0.0, 1.0, 0.0]);
    }
    if prec {
        v.extend(std::iter::repeat_n(0.0, SCALES.len()));
    }
    v
}

/// `1 - R^2` of profile `y` against `e` with a scale and a floor (the decision's rule): its
/// [`sse_of`] over the total sum of squares of `y / sum(y)`, clamped to [0, 1]; 0 for a
/// flat profile, 1 for one without signal.
fn resid_of(y: &[f64], e: &[f64]) -> f64 {
    let tot: f64 = y.iter().sum();
    if tot.is_nan() || tot <= 0.0 || y.len() < 2 {
        return 1.0;
    }
    let n = y.len() as f64;
    let (mut see, mut se, mut sey, mut sy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&yk, &ek) in y.iter().zip(e) {
        let yn = yk / tot;
        see += ek * ek;
        se += ek;
        sey += ek * yn;
        sy += yn;
        syy += yn * yn;
    }
    let sse = sse_of(n, see, se, sey, sy, syy);
    let mean = if e.len() >= y.len() {
        sy / n
    } else {
        y.iter().map(|&v| v / tot).sum::<f64>() / n
    };
    let sst: f64 = y
        .iter()
        .map(|&v| {
            let d = v / tot - mean;
            d * d
        })
        .sum();
    resid_ratio(sse, sst)
}

/// The step spacing the decision `d` worked at, or the model's.
fn step_of(d: &Decision, p: &Patch, m: &Q1FragModel) -> f64 {
    if d.step > 0.0 {
        d.step
    } else {
        p.step(m.step_mz)
    }
}

/// The unfragmented-precursor scores of a row: the fragment patch `fp` with its decision
/// `d`, and the precursor's patch `pp` of `pc` ([`CandQ1::precursor`]) on the same cells.
/// Returns the [`Q1P_COLUMNS`] values and the precursor's Q1 profile at the 2D apex (its
/// isotopes summed), which [`multiscale`] correlates the fragments with.
pub fn precursor_scores(
    fp: &Patch,
    d: &Decision,
    pp: &Patch,
    pc: &CandQ1,
    m: &Q1FragModel,
) -> (Vec<f64>, Vec<f64>) {
    let ns = fp.ns();
    if fp.cycles.is_empty() || ns == 0 || pp.ns() != ns || pp.cycles.len() != fp.cycles.len() {
        return (empty_precursor(), vec![0.0; ns]);
    }
    let qf = profiles(fp, d.apex_ci);
    precursor_scores_with_profiles(fp, d, pp, pc, m, &qf)
}

/// [`precursor_scores`] reusing the fragment patch's flattened Q1 profiles `qf`
/// (`profiles(fp, d.apex_ci)`, length `fp.nf * fp.ns()`).
pub(crate) fn precursor_scores_with_profiles(
    fp: &Patch,
    d: &Decision,
    pp: &Patch,
    pc: &CandQ1,
    m: &Q1FragModel,
    qf: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    #[derive(Clone, Copy)]
    struct Fitted {
        k: usize,
        tot: f64,
        sy: f64,
        syy: f64,
        sst: f64,
    }
    let ns = fp.ns();
    if fp.cycles.is_empty() || ns == 0 || pp.ns() != ns || pp.cycles.len() != fp.cycles.len() {
        return (empty_precursor(), vec![0.0; ns]);
    }
    debug_assert_eq!(qf.len(), fp.nf * ns);
    let nf_qf = fp.nf.min(qf.len() / ns);
    let (_, present) = presence(pp, pc, m);
    let n_iso = present.iter().filter(|&&x| x).count() as f64;
    let qp = profiles(pp, d.apex_ci);
    let ip: f64 = (0..pp.nf)
        .map(|k| qp[k * ns..(k + 1) * ns].iter().sum::<f64>())
        .sum();
    let i_f: f64 = (0..nf_qf)
        .map(|f| qf[f * ns..(f + 1) * ns].iter().sum::<f64>())
        .sum();
    let share = if ip + i_f > 0.0 { ip / (ip + i_f) } else { 0.0 };
    let step = step_of(d, fp, m);
    // One shift shared by the present isotopes with a Q1 profile (at least two steps with
    // signal), on the decision's centre grid at the calibrated width. Each precursor isotope
    // is a single ion (`CandQ1::precursor`: weight 1 at its own centre, 0 elsewhere), so its
    // expected profile is a single direct trapezoid evaluation at `t - centre - mu * step`,
    // bit-identical to `pc.expected_at(m, k, t, mu, step, 1.0)` with 6x fewer calls and zero
    // per-grid allocations.
    let (h, e) = (m.half_width_mz, m.edge_width_mz);
    let n_cand_iso = pc.frags.len().min(pp.nf);
    let mut yn_stack = [0.0f64; 64];
    let mut yn_heap = Vec::new();
    let yn: &mut [f64] = if ns <= yn_stack.len() {
        &mut yn_stack[..ns]
    } else {
        yn_heap.resize(ns, 0.0);
        &mut yn_heap[..ns]
    };
    let mut totals = [0.0f64; MU_N];
    let mut fitted_stack = [Fitted {
        k: 0,
        tot: 0.0,
        sy: 0.0,
        syy: 0.0,
        sst: 0.0,
    }; 8];
    let mut fitted_heap: Vec<Fitted> = Vec::new();
    let mut fitted_n = 0usize;
    let n = ns as f64;
    for k in 0..n_cand_iso {
        let qp_k = &qp[k * ns..(k + 1) * ns];
        if !(present[k] && qp_k.iter().filter(|&&v| v > 0.0).count() >= 2) {
            continue;
        }
        let tot: f64 = qp_k.iter().sum();
        let (mut sy, mut syy) = (0.0, 0.0);
        for (dst, &yk) in yn.iter_mut().zip(qp_k) {
            let v = yk / tot;
            *dst = v;
            sy += v;
            syy += v * v;
        }
        let sst = sst_of(yn);
        let entry = Fitted {
            k,
            tot,
            sy,
            syy,
            sst,
        };
        if fitted_n < fitted_stack.len() && fitted_heap.is_empty() {
            fitted_stack[fitted_n] = entry;
        } else {
            if fitted_heap.is_empty() {
                fitted_heap.extend_from_slice(&fitted_stack[..fitted_n]);
            }
            fitted_heap.push(entry);
        }
        fitted_n += 1;
        let centre = pc.frags[k].centre;
        for (g, total) in totals.iter_mut().enumerate() {
            let mu_step = mu_of(g as f64) * step;
            let (mut see, mut se, mut sey) = (0.0, 0.0, 0.0);
            for (&t, &y) in fp.t.iter().zip(yn.iter()) {
                let ev = transmission(t - centre - mu_step, h, e);
                see += ev * ev;
                se += ev;
                sey += ev * y;
            }
            *total += sse_of(n, see, se, sey, sy, syy);
        }
    }
    let (mut mu_p, mut resid, mut fit) = (0.0, 1.0, false);
    if fitted_n > 0 {
        let mut kb = 0usize;
        for g in 1..MU_N {
            if totals[g] < totals[kb] {
                kb = g;
            }
        }
        mu_p = mu_of(refine(&totals, kb));
        let mu_p_step = mu_p * step;
        let fitted_slice: &[Fitted] = if fitted_heap.is_empty() {
            &fitted_stack[..fitted_n]
        } else {
            &fitted_heap
        };
        let mut resid_sum = 0.0f64;
        for &ft in fitted_slice {
            if ft.tot.is_nan() || ft.tot <= 0.0 || ns < 2 {
                resid_sum += 1.0;
                continue;
            }
            let qp_k = &qp[ft.k * ns..(ft.k + 1) * ns];
            let centre = pc.frags[ft.k].centre;
            let (mut see, mut se, mut sey) = (0.0, 0.0, 0.0);
            for (&t, &yk) in fp.t.iter().zip(qp_k) {
                let ev = transmission(t - centre - mu_p_step, h, e);
                let y = yk / ft.tot;
                see += ev * ev;
                se += ev;
                sey += ev * y;
            }
            resid_sum += resid_ratio(sse_of(n, see, se, sey, ft.sy, ft.syy), ft.sst);
        }
        resid = resid_sum / fitted_n as f64;
        fit = true;
    }
    // The precursor's profile, its isotopes summed, and the fragments' correlation with it.
    let env: Vec<f64> = (0..ns)
        .map(|si| (0..pp.nf).map(|k| qp[k * ns + si]).sum())
        .collect();
    let (mut corr_sum, mut corr_n, mut corr_max) = (0.0f64, 0usize, f64::NEG_INFINITY);
    if env.iter().any(|&v| v > 0.0) {
        for f in 0..d.class.len().min(nf_qf) {
            if d.class[f] != ABSENT {
                let r = pearson(&qf[f * ns..(f + 1) * ns], &env);
                corr_sum += r;
                corr_n += 1;
                corr_max = corr_max.max(r);
            }
        }
    }
    let corr_mean = if corr_n == 0 {
        0.0
    } else {
        corr_sum / corr_n as f64
    };
    // The largest as it is: fragments that all run against the precursor are not at 0.
    let corr_max = if corr_max.is_finite() { corr_max } else { 0.0 };
    let tol = &m.tolerances;
    let n_belong = if fit {
        (0..d.class.len())
            .filter(|&f| {
                d.has_q[f]
                    && (d.offset[f] - mu_p).abs() <= tol.offset_steps
                    && d.corr2d[f] >= tol.corr2d_min
            })
            .count() as f64
    } else {
        0.0
    };
    let agree = if fit && d.has_fit {
        (mu_p - d.centre).abs()
    } else {
        MU_MAX
    };
    (
        vec![
            n_iso, share, mu_p, resid, corr_mean, corr_max, n_belong, agree,
        ],
        env,
    )
}

/// The multi-scale Q1 scores of a row: the fragment patch `fp` of `cand` with its decision
/// `d`, and the precursor's Q1 profile at the 2D apex when it was read (`env`,
/// [`precursor_scores`]). Returns the [`q1m_columns`] values.
pub fn multiscale(
    fp: &Patch,
    cand: &CandQ1,
    d: &Decision,
    m: &Q1FragModel,
    env: Option<&[f64]>,
) -> Vec<f64> {
    let ns = fp.ns();
    let nf = fp.nf.min(d.class.len());
    if fp.cycles.is_empty() || ns == 0 || nf == 0 {
        return empty_multiscale(env.is_some());
    }
    let qf = profiles(fp, d.apex_ci);
    multiscale_with_profiles(fp, cand, d, m, env, &qf)
}

/// [`multiscale`] reusing the fragment patch's flattened Q1 profiles `qf`
/// (`profiles(fp, d.apex_ci)`, length `fp.nf * fp.ns()`).
pub(crate) fn multiscale_with_profiles(
    fp: &Patch,
    cand: &CandQ1,
    d: &Decision,
    m: &Q1FragModel,
    env: Option<&[f64]>,
    qf: &[f64],
) -> Vec<f64> {
    let ns = fp.ns();
    if fp.cycles.is_empty() || ns == 0 {
        return empty_multiscale(env.is_some());
    }
    debug_assert_eq!(qf.len(), fp.nf * ns);
    let nf = fp.nf.min(d.class.len()).min(qf.len() / ns);
    if nf == 0 {
        return empty_multiscale(env.is_some());
    }
    let step = step_of(d, fp, m);
    if step.is_nan() || step <= 0.0 {
        // No step to measure a centroid in.
        return empty_multiscale(env.is_some());
    }
    // The Q1 apex step: nearest the fitted shared centre (the expected one without a fit),
    // the lower on a tie.
    let x = cand.centre + d.centre * step;
    let mut a = 0usize;
    for si in 1..ns {
        if (fp.t[si] - x).abs() < (fp.t[a] - x).abs() {
            a = si;
        }
    }
    let present: Vec<(usize, f64)> = (0..nf)
        .filter(|&f| d.class[f] != ABSENT)
        .map(|f| (f, qf[f * ns..(f + 1) * ns].iter().sum::<f64>()))
        .collect();
    // The fragments' mean expected transmission at the fitted centre and width, computed only
    // over the widest scale's window (`MAX_SCALE` = 11 steps around `a`).
    let max_half = MAX_SCALE / 2;
    let e_lo = a.saturating_sub(max_half);
    let e_hi = (a + max_half).min(ns - 1);
    let e_len = e_hi - e_lo + 1;
    let mut emean = [0.0f64; MAX_SCALE];
    if !present.is_empty() {
        for &(f, _) in &present {
            for (i, e) in emean[..e_len].iter_mut().enumerate() {
                *e += cand.expected_at(m, f, fp.t[e_lo + i], d.centre, step, d.width);
            }
        }
        let denom = present.len() as f64;
        for e in &mut emean[..e_len] {
            *e /= denom;
        }
    }
    let mut out = Vec::with_capacity(4 * SCALES.len());
    let mut corr_prec = [0.0f64; SCALES.len()];
    let mut cons = [0.0f64; MAX_SCALE];
    for (sk, k) in SCALES.iter().copied().enumerate() {
        let half = k / 2;
        let lo = a.saturating_sub(half);
        let hi = (a + half).min(ns - 1);
        let wlen = hi - lo + 1;
        // The most intense present fragment over the window (the first on a tie).
        let mut best: Option<(usize, f64)> = None;
        for &(f, _) in &present {
            let s: f64 = qf[f * ns + lo..=f * ns + hi].iter().sum();
            if s > 0.0 && best.is_none_or(|(_, b)| s > b) {
                best = Some((f, s));
            }
        }
        let (corr_best, centroid) = match best {
            Some((b, sb)) => {
                let qb = &qf[b * ns + lo..=b * ns + hi];
                let (mut cb_sum, mut cb_n) = (0.0f64, 0usize);
                for &(f, _) in &present {
                    if f != b {
                        cb_sum += pearson(&qf[f * ns + lo..=f * ns + hi], qb);
                        cb_n += 1;
                    }
                }
                let cb = if cb_n == 0 { 0.0 } else { cb_sum / cb_n as f64 };
                let c: f64 = qb
                    .iter()
                    .zip(&fp.t[lo..=hi])
                    .map(|(&q, &t)| q * t)
                    .sum::<f64>()
                    / sb;
                (cb, (c - cand.frags[b].centre) / step)
            }
            None => (0.0, 0.0),
        };
        // The consensus profile: each present fragment normalised to its own total.
        for (i, dst) in cons[..wlen].iter_mut().enumerate() {
            let si = lo + i;
            let mut s = 0.0f64;
            for &(f, tot_f) in &present {
                if tot_f > 0.0 {
                    s += qf[f * ns + si] / tot_f;
                }
            }
            *dst = s;
        }
        let shape = resid_of(&cons[..wlen], &emean[(lo - e_lo)..=(hi - e_lo)]);
        out.extend_from_slice(&[corr_best, shape, centroid]);
        if let Some(env) = env {
            let ew = &env[lo..=hi];
            let (mut cs_sum, mut cs_n) = (0.0f64, 0usize);
            if ew.iter().any(|&v| v > 0.0) {
                for &(f, _) in &present {
                    cs_sum += pearson(&qf[f * ns + lo..=f * ns + hi], ew);
                    cs_n += 1;
                }
            }
            corr_prec[sk] = if cs_n == 0 { 0.0 } else { cs_sum / cs_n as f64 };
        }
    }
    if env.is_some() {
        out.extend_from_slice(&corr_prec);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::q1frag::{decide, transmission};
    use mumdia_core::config::Q1FragTolerances;

    fn model() -> Q1FragModel {
        Q1FragModel {
            step_mz: 0.76,
            half_width_mz: 1.9,
            edge_width_mz: 1.5,
            offset_terms: Vec::new(),
            tolerances: Q1FragTolerances {
                offset_steps: 1.15,
                centre_steps: 0.7,
                corr2d_min: 0.5,
            },
        }
    }

    /// A patch of `nf` fragments over 7 cycles and the steps within reach + 2 of `centre`,
    /// each fragment `f` transmitted around `centres[f]` (target units, `None`: absent) with
    /// an elution peaking at the middle cycle.
    fn synth(m: &Q1FragModel, cand: &CandQ1, centres: &[Option<f64>], amp: &[f64]) -> Patch {
        let reach = m.half_width_mz + 0.5 * m.edge_width_mz + 2.0 * m.step_mz;
        let n = (2.0 * reach / m.step_mz).floor() as usize + 1;
        let t0 = cand.centre - reach;
        let t: Vec<f64> = (0..n).map(|i| t0 + i as f64 * m.step_mz).collect();
        let mut p = Patch::new((0..7).collect(), 0, t.clone(), centres.len());
        let elution = [0.05, 0.2, 0.6, 1.0, 0.6, 0.2, 0.05];
        for (f, c) in centres.iter().enumerate() {
            let Some(c) = c else { continue };
            for (ci, e) in elution.iter().enumerate() {
                for (si, &tt) in t.iter().enumerate() {
                    let v = amp[f] * e * transmission(tt - c, m.half_width_mz, m.edge_width_mz);
                    p.set(f, ci, si, v as f32);
                }
            }
        }
        p
    }

    #[test]
    fn the_precursor_profile_is_found_where_the_fragments_are_and_a_shadow_is_not() {
        let m = model();
        let pm = 600.0;
        let frag_mz = [300.0, 400.0, 500.0, 700.0];
        let cand = CandQ1::new(&m, pm, 2, 100.0, &frag_mz, &[1; 4], &[1.0; 4], &|_| 1.0);
        let pc = CandQ1::precursor(&m, pm, 2, 100.0, PREC_ISOTOPES, &|_| 1.0);
        // Three fragments of this precursor and one of a neighbour three steps above.
        let centres: Vec<Option<f64>> = (0..4)
            .map(|f| {
                let c = cand.frags[f].centre;
                Some(if f == 3 { c + 3.0 * m.step_mz } else { c })
            })
            .collect();
        let fp = synth(&m, &cand, &centres, &[100.0, 80.0, 60.0, 90.0]);
        let d = decide(&fp, &cand, &m, Some(&m.tolerances), 3);
        // The precursor's isotopes, each at its own m/z and Q1 position.
        let pcen: Vec<Option<f64>> = pc.frags.iter().map(|f| Some(f.centre)).collect();
        let mut pp = synth(&m, &cand, &pcen, &[50.0, 30.0, 10.0]);
        pp.s0 = fp.s0;
        let (v, env) = precursor_scores(&fp, &d, &pp, &pc, &m);
        assert_eq!(v.len(), Q1P_COLUMNS.len());
        assert_eq!(v[0], 3.0, "every isotope present");
        assert!(v[1] > 0.0 && v[1] < 1.0);
        assert!(
            v[2].abs() <= 0.25,
            "the precursor sits where expected: {}",
            v[2]
        );
        assert!(v[3] < 0.05, "it fits the window: {}", v[3]);
        assert!(v[4] > 0.5 && v[5] > 0.9);
        assert_eq!(v[6], 3.0, "the three own fragments, not the neighbour's");
        assert!(v[7] < 0.5);
        assert!(env.iter().any(|&x| x > 0.0));
        // No precursor in the patch: nothing present, no fit.
        let empty = Patch::new(fp.cycles.clone(), fp.s0, fp.t.clone(), PREC_ISOTOPES);
        let (v0, env0) = precursor_scores(&fp, &d, &empty, &pc, &m);
        assert_eq!(v0[0], 0.0);
        assert_eq!(v0[2], 0.0);
        assert_eq!(v0[3], 1.0);
        assert_eq!(v0[4], 0.0);
        assert_eq!(v0[6], 0.0);
        assert_eq!(v0[7], MU_MAX);
        assert!(env0.iter().all(|&x| x == 0.0));
        // A precursor three steps off its expected position (a co-isolated one only).
        let off: Vec<Option<f64>> = pc
            .frags
            .iter()
            .map(|f| Some(f.centre + 3.0 * m.step_mz))
            .collect();
        let pp2 = synth(&m, &cand, &off, &[50.0, 30.0, 10.0]);
        let (v2, _) = precursor_scores(&fp, &d, &pp2, &pc, &m);
        assert!((v2[2] - 3.0).abs() <= 0.25, "shift recovered: {}", v2[2]);
        assert!(
            v2[6] <= 1.0,
            "own fragments do not sit at the shifted precursor"
        );
        assert!(v2[7] > 2.5);
        // Deterministic.
        assert_eq!(precursor_scores(&fp, &d, &pp, &pc, &m).0, v);
    }

    #[test]
    fn multiscale_scores_separate_own_fragments_from_a_shadow() {
        let m = model();
        let pm = 600.0;
        let frag_mz = [300.0, 400.0, 500.0, 700.0];
        let cand = CandQ1::new(&m, pm, 2, 100.0, &frag_mz, &[1; 4], &[1.0; 4], &|_| 1.0);
        let own: Vec<Option<f64>> = cand.frags.iter().map(|f| Some(f.centre)).collect();
        let fp = synth(&m, &cand, &own, &[100.0, 80.0, 60.0, 90.0]);
        let d = decide(&fp, &cand, &m, Some(&m.tolerances), 3);
        let v = multiscale(&fp, &cand, &d, &m, None);
        assert_eq!(v.len(), Q1M_COLUMNS.len());
        for (k, _) in SCALES.iter().enumerate() {
            let (corr, shape, centroid) = (v[3 * k], v[3 * k + 1], v[3 * k + 2]);
            // Three steps sit on the window's flat top: their shape says little, and their
            // centroid is the middle step's target, up to half a step from the centre.
            if k > 0 {
                assert!(corr > 0.99, "scale {k}: {corr}");
                assert!(shape < 0.05, "scale {k}: {shape}");
                assert!(centroid.abs() < 0.3, "scale {k}: {centroid}");
            } else {
                assert!(centroid.abs() <= 0.75, "scale {k}: {centroid}");
            }
        }
        // Every fragment of a neighbour three steps up: the wide scales see the shift.
        let shadow: Vec<Option<f64>> = cand
            .frags
            .iter()
            .map(|f| Some(f.centre + 3.0 * m.step_mz))
            .collect();
        let fs = synth(&m, &cand, &shadow, &[100.0, 80.0, 60.0, 90.0]);
        let ds = decide(&fs, &cand, &m, Some(&m.tolerances), 3);
        let vs = multiscale(&fs, &cand, &ds, &m, None);
        assert!(vs[8].abs() > 1.0, "11-step centroid off: {}", vs[8]);
        // With the precursor's profile: the precursor columns follow.
        let env: Vec<f64> = (0..fp.ns())
            .map(|si| transmission(fp.t[si] - cand.centre, 1.9, 1.5))
            .collect();
        let vp = multiscale(&fp, &cand, &d, &m, Some(&env));
        assert_eq!(vp.len(), q1m_columns(true).len());
        assert_eq!(&vp[..9], &v[..]);
        assert!(vp[10] > 0.9 && vp[11] > 0.9);
        // A patch without signal.
        let none = Patch::new(fp.cycles.clone(), fp.s0, fp.t.clone(), 4);
        let dn = decide(&none, &cand, &m, Some(&m.tolerances), 3);
        assert_eq!(
            multiscale(&none, &cand, &dn, &m, None),
            empty_multiscale(false)
        );
        assert_eq!(multiscale(&fp, &cand, &d, &m, None), v);
    }

    #[test]
    fn the_columns_match_the_values() {
        assert_eq!(empty_precursor().len(), Q1P_COLUMNS.len());
        assert_eq!(empty_multiscale(false).len(), q1m_columns(false).len());
        assert_eq!(empty_multiscale(true).len(), q1m_columns(true).len());
        assert_eq!(q1m_columns(true)[9..], *Q1M_PREC_COLUMNS);
    }

    #[test]
    fn precursor_scores_nonuniform_wide_and_shared_profiles() {
        use crate::stages::q1frag::profile_sse;

        fn ref_precursor(
            fp: &Patch,
            d: &Decision,
            pp: &Patch,
            pc: &CandQ1,
            m: &Q1FragModel,
        ) -> (Vec<f64>, Vec<f64>) {
            let ns = fp.ns();
            let (_, present) = presence(pp, pc, m);
            let n_iso = present.iter().filter(|&&x| x).count() as f64;
            let qp = profiles(pp, d.apex_ci);
            let qf = profiles(fp, d.apex_ci);
            let ip: f64 = (0..pp.nf)
                .map(|k| qp[k * ns..(k + 1) * ns].iter().sum::<f64>())
                .sum();
            let i_f: f64 = (0..fp.nf)
                .map(|f| qf[f * ns..(f + 1) * ns].iter().sum::<f64>())
                .sum();
            let share = if ip + i_f > 0.0 { ip / (ip + i_f) } else { 0.0 };
            let step = step_of(d, fp, m);
            let fitted: Vec<usize> = (0..pc.frags.len())
                .filter(|&k| {
                    present[k]
                        && qp[k * ns..(k + 1) * ns]
                            .iter()
                            .filter(|&&v| v > 0.0)
                            .count()
                            >= 2
                })
                .collect();
            let expected = |k: usize, mu: f64| -> Vec<f64> {
                fp.t.iter()
                    .map(|&t| pc.expected_at(m, k, t, mu, step, 1.0))
                    .collect()
            };
            let (mut mu_p, mut resid, mut fit) = (0.0, 1.0, false);
            if !fitted.is_empty() {
                let totals: Vec<f64> = (0..MU_N)
                    .map(|g| {
                        let mu = mu_of(g as f64);
                        fitted
                            .iter()
                            .map(|&k| profile_sse(&qp[k * ns..(k + 1) * ns], &expected(k, mu)))
                            .sum()
                    })
                    .collect();
                let mut kb = 0usize;
                for g in 1..MU_N {
                    if totals[g] < totals[kb] {
                        kb = g;
                    }
                }
                mu_p = mu_of(refine(&totals, kb));
                resid = fitted
                    .iter()
                    .map(|&k| {
                        let y = &qp[k * ns..(k + 1) * ns];
                        let tot: f64 = y.iter().sum();
                        let yn: Vec<f64> = y.iter().map(|v| v / tot).collect();
                        resid_ratio(profile_sse(y, &expected(k, mu_p)), sst_of(&yn))
                    })
                    .sum::<f64>()
                    / fitted.len() as f64;
                fit = true;
            }
            let env: Vec<f64> = (0..ns)
                .map(|si| (0..pp.nf).map(|k| qp[k * ns + si]).sum())
                .collect();
            let corrs: Vec<f64> = if env.iter().any(|&v| v > 0.0) {
                (0..d.class.len().min(fp.nf))
                    .filter(|&f| d.class[f] != ABSENT)
                    .map(|f| pearson(&qf[f * ns..(f + 1) * ns], &env))
                    .collect()
            } else {
                Vec::new()
            };
            let corr_mean = if corrs.is_empty() {
                0.0
            } else {
                corrs.iter().sum::<f64>() / corrs.len() as f64
            };
            let corr_max = corrs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let corr_max = if corr_max.is_finite() { corr_max } else { 0.0 };
            let tol = &m.tolerances;
            let n_belong = if fit {
                (0..d.class.len())
                    .filter(|&f| {
                        d.has_q[f]
                            && (d.offset[f] - mu_p).abs() <= tol.offset_steps
                            && d.corr2d[f] >= tol.corr2d_min
                    })
                    .count() as f64
            } else {
                0.0
            };
            let agree = if fit && d.has_fit {
                (mu_p - d.centre).abs()
            } else {
                MU_MAX
            };
            (
                vec![
                    n_iso, share, mu_p, resid, corr_mean, corr_max, n_belong, agree,
                ],
                env,
            )
        }

        fn assert_bits_eq(got: &[f64], want: &[f64], label: &str) {
            assert_eq!(got.len(), want.len(), "{label}: len");
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: {g} != {w}");
            }
        }

        fn fill_patch(m: &Q1FragModel, t: Vec<f64>, centres: &[f64], amp: &[f64]) -> Patch {
            let mut p = Patch::new((0..7).collect(), 0, t.clone(), centres.len());
            let elution = [0.05, 0.2, 0.6, 1.0, 0.6, 0.2, 0.05];
            for (f, &c) in centres.iter().enumerate() {
                for (ci, e) in elution.iter().enumerate() {
                    for (si, &tt) in t.iter().enumerate() {
                        let v = amp[f] * e * transmission(tt - c, m.half_width_mz, m.edge_width_mz);
                        p.set(f, ci, si, v as f32);
                    }
                }
            }
            p
        }

        let m = model();
        let pm = 600.0;
        let frag_mz = [300.0, 400.0, 500.0, 700.0];
        let cand = CandQ1::new(&m, pm, 2, 100.0, &frag_mz, &[1; 4], &[1.0; 4], &|_| 1.0);
        let pc = CandQ1::precursor(&m, pm, 2, 100.0, PREC_ISOTOPES, &|_| 1.0);
        let fcen: Vec<f64> = cand.frags.iter().map(|f| f.centre).collect();
        let pcen: Vec<f64> = pc.frags.iter().map(|f| f.centre).collect();
        let pcen_shift3: Vec<f64> = pc
            .frags
            .iter()
            .map(|f| f.centre + 3.0 * m.step_mz)
            .collect();

        // 1. Shared profiles match public wrapper and reference bit-for-bit.
        let fp = synth(
            &m,
            &cand,
            &fcen.iter().map(|&c| Some(c)).collect::<Vec<_>>(),
            &[100.0, 80.0, 60.0, 90.0],
        );
        let d = decide(&fp, &cand, &m, Some(&m.tolerances), 3);
        let pp = fill_patch(&m, fp.t.clone(), &pcen, &[50.0, 30.0, 10.0]);
        let qf = profiles(&fp, d.apex_ci);
        let (v_pub, e_pub) = precursor_scores(&fp, &d, &pp, &pc, &m);
        let (v_sh, e_sh) = precursor_scores_with_profiles(&fp, &d, &pp, &pc, &m, &qf);
        let (v_ref, e_ref) = ref_precursor(&fp, &d, &pp, &pc, &m);
        assert_bits_eq(&v_sh, &v_pub, "shared_v");
        assert_bits_eq(&e_sh, &e_pub, "shared_env");
        assert_bits_eq(&v_sh, &v_ref, "ref_v");
        assert_bits_eq(&e_sh, &e_ref, "ref_env");

        // 2. Non-uniform patch (missing step) recovers shifts 0 and +3 and matches reference bit-for-bit.
        let mut t_gap = fp.t.clone();
        t_gap.remove(t_gap.len() / 2);
        let fp_gap = fill_patch(&m, t_gap.clone(), &fcen, &[100.0, 80.0, 60.0, 90.0]);
        let d_gap = decide(&fp_gap, &cand, &m, Some(&m.tolerances), 3);
        let pp_gap0 = fill_patch(&m, t_gap.clone(), &pcen, &[50.0, 30.0, 10.0]);
        let pp_gap3 = fill_patch(&m, t_gap, &pcen_shift3, &[50.0, 30.0, 10.0]);
        let (vg0, eg0) = precursor_scores(&fp_gap, &d_gap, &pp_gap0, &pc, &m);
        let (rg0, reg0) = ref_precursor(&fp_gap, &d_gap, &pp_gap0, &pc, &m);
        assert_bits_eq(&vg0, &rg0, "gap0_v");
        assert_bits_eq(&eg0, &reg0, "gap0_env");
        assert!(vg0[2].abs() <= 0.25, "gap shift 0: {}", vg0[2]);
        assert!(vg0[3] < 0.05, "gap resid 0: {}", vg0[3]);
        let (vg3, eg3) = precursor_scores(&fp_gap, &d_gap, &pp_gap3, &pc, &m);
        let (rg3, reg3) = ref_precursor(&fp_gap, &d_gap, &pp_gap3, &pc, &m);
        assert_bits_eq(&vg3, &rg3, "gap3_v");
        assert_bits_eq(&eg3, &reg3, "gap3_env");
        let want_gap3 = 3.0 * m.step_mz / fp_gap.step(m.step_mz);
        assert!(
            (vg3[2] - want_gap3).abs() <= 0.25,
            "gap shift 3: {} (want {want_gap3})",
            vg3[2]
        );
        assert!(vg3[3] < 0.05, "gap resid 3: {}", vg3[3]);

        // 3. Wide patch (ns > 64) exercises `yn_heap` spill path and matches reference bit-for-bit.
        let ns_wide = 80usize;
        let t0_wide = cand.centre - 40.0 * m.step_mz;
        let t_wide: Vec<f64> = (0..ns_wide)
            .map(|i| t0_wide + i as f64 * m.step_mz)
            .collect();
        let fp_wide = fill_patch(&m, t_wide.clone(), &fcen, &[100.0, 80.0, 60.0, 90.0]);
        let d_wide = decide(&fp_wide, &cand, &m, Some(&m.tolerances), 3);
        let pp_wide = fill_patch(&m, t_wide, &pcen_shift3, &[50.0, 30.0, 10.0]);
        let (vw, ew) = precursor_scores(&fp_wide, &d_wide, &pp_wide, &pc, &m);
        let (rw, rew) = ref_precursor(&fp_wide, &d_wide, &pp_wide, &pc, &m);
        assert_bits_eq(&vw, &rw, "wide_v");
        assert_bits_eq(&ew, &rew, "wide_env");
        assert!((vw[2] - 3.0).abs() <= 0.25, "wide shift 3: {}", vw[2]);
        assert!(vw[3] < 0.05, "wide resid 3: {}", vw[3]);
    }

    #[test]
    fn multiscale_shared_profiles_and_boundary_apex_windows() {
        let m = model();
        let pm = 600.0;
        let frag_mz = [300.0, 400.0, 500.0, 700.0];
        let cand = CandQ1::new(&m, pm, 2, 100.0, &frag_mz, &[1; 4], &[1.0; 4], &|_| 1.0);
        let own: Vec<Option<f64>> = cand.frags.iter().map(|f| Some(f.centre)).collect();
        let fp = synth(&m, &cand, &own, &[100.0, 80.0, 60.0, 90.0]);
        let d = decide(&fp, &cand, &m, Some(&m.tolerances), 3);
        let qf = profiles(&fp, d.apex_ci);
        let env: Vec<f64> = (0..fp.ns())
            .map(|si| transmission(fp.t[si] - cand.centre, 1.9, 1.5))
            .collect();
        let v_pub = multiscale(&fp, &cand, &d, &m, None);
        let v_sh = multiscale_with_profiles(&fp, &cand, &d, &m, None, &qf);
        assert_eq!(
            v_sh.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            v_pub.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let vp_pub = multiscale(&fp, &cand, &d, &m, Some(&env));
        let vp_sh = multiscale_with_profiles(&fp, &cand, &d, &m, Some(&env), &qf);
        assert_eq!(
            vp_sh.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            vp_pub.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Boundary apex steps: a == 0, a == ns - 1, and narrow patch ns == 3 < MAX_SCALE.
        for (ns, apex_shift) in [(12usize, -10.0), (12usize, 10.0), (3usize, 0.0)] {
            let t0 = cand.centre - 0.5 * (ns - 1) as f64 * m.step_mz;
            let t: Vec<f64> = (0..ns).map(|i| t0 + i as f64 * m.step_mz).collect();
            let mut p = Patch::new((0..7).collect(), 0, t.clone(), 4);
            let elution = [0.05, 0.2, 0.6, 1.0, 0.6, 0.2, 0.05];
            for f in 0..4 {
                for (ci, e) in elution.iter().enumerate() {
                    for (si, &tt) in t.iter().enumerate() {
                        let v = 100.0
                            * e
                            * transmission(
                                tt - cand.frags[f].centre,
                                m.half_width_mz,
                                m.edge_width_mz,
                            );
                        p.set(f, ci, si, v as f32);
                    }
                }
            }
            let mut dp = decide(&p, &cand, &m, Some(&m.tolerances), 3);
            dp.centre = apex_shift;
            let env_b: Vec<f64> = (0..ns)
                .map(|si| transmission(t[si] - cand.centre, m.half_width_mz, m.edge_width_mz))
                .collect();
            let out = multiscale(&p, &cand, &dp, &m, Some(&env_b));
            assert_eq!(out.len(), q1m_columns(true).len());
            assert!(
                out.iter().all(|x| x.is_finite()),
                "ns={ns} shift={apex_shift}: {out:?}"
            );
        }
    }
}
