//! The temperature fit (`localise.temperature = "auto"`, docs/36_ptm_localisation.md
//! section 3).
//!
//! Without ground truth the decoy residue is the reference: a placement on it is wrong by
//! construction, so its wins, scaled by the ratio of wrong real placements to decoy-residue
//! placements ([`super::placement_ratio`]), estimate how many real calls are wrong. The
//! model's own estimate is the sum, over its real calls, of one minus the posterior of the
//! called placement. The fit chooses the temperature at which the two agree among the calls at
//! or above [`CAL_THRESHOLD`], with a prior on the log temperature centred on `prior`:
//!
//! `objective(T) = (E_model - E_decoy)^2 / var + (ln T - ln prior)^2 / SIGMA^2`
//!
//! where `var` is the Poisson variance of the decoy estimate plus the binomial variance of the
//! model's. The temperature moves at all only when the two estimates disagree at `prior` by
//! more than [`GATE_Z`] standard errors: with no or one decoy-residue win in the population
//! the decoy estimate is near zero whatever the error rate, and a fit on it would sharpen the
//! posterior where the model is already optimistic (the three-run dilution series of the
//! synthetic phosphopeptides, docs/36 section 7).
//!
//! The population is the target peaks with a choice of site and a decoy-residue position
//! whose share of site-determining ions present is in the top [`SUBSET_SHARE`] of theirs. A
//! peak whose modification count or peptide is wrong has no right placement among the
//! hypotheses: its calls are as likely to land on the decoy residue as on any other position,
//! however confident, and no temperature makes the model say so. Such peaks see few of the
//! site-determining ions of any placement, so the share present selects the peaks with a
//! right answer. It is a property of the evidence, not of which placement won, so the decoy
//! residue stays exchangeable with the wrong real placements inside the population. On the
//! synthetic phosphopeptides (docs/36 section 7) two thirds of all peaks with a choice had no
//! synthesised placement and fitted on all of them the temperature ran to the top of the grid;
//! fitted on the top quarter it was 1.40, against 1.29 fitted on the synthesised peptides
//! alone.

use rayon::prelude::*;
use serde::Serialize;

use super::{model, status, PeakResult, RunAnalysis, Temperature};

/// Standard deviation of the prior on `ln T`: one standard deviation is a factor of 1.42.
/// With 0.5 the fit on the synthetic pure pool jumped between 1.1 and 2.3 as the population
/// cut moved by a few peaks, one decoy-residue win at a time; with 0.35 it stayed within 1.26
/// to 1.40 of the temperature fitted on the synthesised peptides alone (docs/36 section 7).
const SIGMA: f64 = 0.35;
/// The temperature grid: `ln T` from `ln 0.25` in steps of `GRID_STEP` up to `ln 8`, or to
/// `ln (8 prior)` for a prior above 1 (the experiment level's), so that the fit can flatten
/// past a high prior and not only sharpen below it.
const LN_T_MIN: f64 = -1.386_294_361_119_890_6;
const LN_T_MAX: f64 = 2.079_441_541_679_835_7;
const GRID_STEP: f64 = 0.02;
/// The calls the model and the decoy residue are matched over: minimum site probability at
/// or above this, whatever `localise.threshold` reports at, so the temperature is a property
/// of the model and not of the reporting threshold.
pub(crate) const CAL_THRESHOLD: f64 = 0.75;
/// The share of eligible peaks, highest site-determining-ion presence first, the fit is made
/// on.
pub(crate) const SUBSET_SHARE: f64 = 0.25;
/// The disagreement, in standard errors, between the model's and the decoy residue's
/// estimates at the prior's centre below which the temperature stays there.
pub(crate) const GATE_Z: f64 = 2.0;

/// A grid point: objective, `ln T`, and (chi-square, real calls, decoy calls, model errors,
/// decoy-residue errors).
type GridPoint = (f64, f64, (f64, usize, usize, f64, f64));

/// What the fit found, for the report.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Fit {
    pub temperature: f64,
    /// The centre of the prior.
    pub prior: f64,
    /// Eligible peaks (targets with a choice of site), and the ones the fit was made on.
    pub eligible: usize,
    pub peaks: usize,
    /// The smallest share of site-determining ions present in the population.
    pub sdi_share_cut: f64,
    /// At the fitted temperature: real and decoy-residue calls at or above the calibration
    /// threshold.
    pub real_calls: usize,
    pub decoy_calls: usize,
    /// The model's expected wrong real calls, and the decoy residue's estimate of them.
    pub model_errors: f64,
    pub decoy_errors: f64,
    /// Wrong real placements per decoy-residue placement in the population
    /// ([`super::placement_ratio`]).
    pub ratio: f64,
    /// The disagreement of the two estimates at the prior's centre, in standard errors, and
    /// whether it was large enough to fit the temperature.
    pub z_at_prior: f64,
    pub fitted: bool,
}

/// One peak the fit may use.
pub(crate) struct CalPeak<'a> {
    pub ll: &'a [f64],
    pub max_ll: f64,
    pub hyps_flat: &'a [u16],
    pub k: usize,
    pub on_decoy: &'a [bool],
    pub n_slots: usize,
    /// Of the placements a wrong call can land on, the share off and the share on the decoy
    /// residue ([`PeakResult::error_shares`]).
    pub wrong_real: f64,
    pub wrong_decoy: f64,
    /// The share of its site-determining ions that are present.
    pub sdi_share: f64,
    /// The factor on the temperature for this peak: 1 for a run's peak, the square root of
    /// the runs summed for a consensus peak, whose log-likelihoods grow with them.
    pub scale: f64,
}

/// Maximum log-likelihood in `ll` (`NEG_INFINITY` when empty).
#[inline]
pub(crate) fn max_ll_of(ll: &[f64]) -> f64 {
    ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
}

/// Whether a scored peak may enter the population: a choice of site, the population of the
/// false localisation rates (section 3). A peak without a decoy-residue position counts too:
/// its wrong calls can only land on real positions, which the position ratio accounts for.
fn eligible(res: &PeakResult) -> bool {
    res.status == status::SCORED && res.n_real >= 2
}

impl<'a> CalPeak<'a> {
    /// A peak with the log-likelihoods `ll` (its own, or summed over the runs of a consensus
    /// peak) over the hypotheses of `res`, `n_slots` slots, `sdi` (site-determining ions,
    /// present ones) and the temperature factor `scale`.
    pub(crate) fn new(
        ll: &'a [f64],
        res: &'a PeakResult,
        n_slots: usize,
        sdi: (u32, u32),
        scale: f64,
    ) -> CalPeak<'a> {
        let (wrong_real, wrong_decoy) = res.error_shares();
        CalPeak {
            ll,
            max_ll: max_ll_of(ll),
            hyps_flat: &res.hyps_flat,
            k: res.k as usize,
            on_decoy: &res.on_decoy,
            n_slots,
            wrong_real,
            wrong_decoy,
            sdi_share: f64::from(sdi.1) / f64::from(sdi.0.max(1)),
            scale,
        }
    }
}

/// The eligible peaks of a run, before [`super::finish`].
pub(crate) fn cal_peaks<'a>(a: &'a RunAnalysis) -> Vec<CalPeak<'a>> {
    (0..a.peaks.len())
        .filter(|&pi| !a.rows[a.peaks[pi].rep].decoy && eligible(&a.results[pi]))
        .map(|pi| {
            let res = &a.results[pi];
            let n_slots = a.rows[a.peaks[pi].rep].split.n_slots();
            CalPeak::new(&res.ll, res, n_slots, (res.n_sdi, res.n_sdi_observed), 1.0)
        })
        .collect()
}

/// Fit one temperature over the eligible peaks of `runs`.
pub(crate) fn fit_runs(runs: &[&RunAnalysis], prior: f64) -> Temperature {
    let peaks: Vec<CalPeak> = runs.iter().flat_map(|a| cal_peaks(a)).collect();
    let f = fit(&peaks, prior);
    Temperature {
        value: f.temperature,
        fit: Some(f),
    }
}

/// The calls at or above the calibration threshold at temperature `t` (each peak at `t`
/// times its own `scale`): real calls, decoy calls, and the model's expected errors and their
/// binomial variance among the real calls. A call's error is one minus the posterior of its
/// placement, the unit the decoy residue counts in: a call is a decoy win when any of its
/// sites is on the decoy residue. For a single site that is one minus the site probability.
fn tally_with(
    peaks: &[&CalPeak],
    t: f64,
    w: &mut Vec<f64>,
    sp: &mut Vec<f64>,
) -> (usize, usize, f64, f64) {
    let (mut real, mut decoy, mut err, mut var) = (0usize, 0usize, 0.0f64, 0.0f64);
    for p in peaks {
        let (best, best_post, min_site_prob) = model::call_tally_flat_into(
            p.ll,
            p.max_ll,
            p.hyps_flat,
            p.k,
            p.n_slots,
            t * p.scale,
            w,
            sp,
        );
        if min_site_prob < CAL_THRESHOLD {
            continue;
        }
        if p.on_decoy[best] {
            decoy += 1;
        } else {
            real += 1;
            let q = 1.0 - best_post;
            err += q;
            var += q * (1.0 - q);
        }
    }
    (real, decoy, err, var)
}

#[cfg(test)]
fn tally(peaks: &[&CalPeak], t: f64) -> (usize, usize, f64, f64) {
    let (mut w, mut sp) = (Vec::new(), Vec::new());
    tally_with(peaks, t, &mut w, &mut sp)
}

/// Fit the temperature on the population of `peaks` (see the module documentation): the grid
/// point of least objective, ties to the one nearest the prior.
pub(crate) fn fit(peaks: &[CalPeak], prior: f64) -> Fit {
    // the population: the top SUBSET_SHARE by share of site-determining ions present
    let mut shares: Vec<f64> = peaks.iter().map(|p| p.sdi_share).collect();
    let cut = if shares.is_empty() {
        0.0
    } else {
        let k = ((shares.len() as f64 * SUBSET_SHARE).ceil() as usize).clamp(1, shares.len());
        let (_, &mut val, _) = shares
            .select_nth_unstable_by(k - 1, |a, b| crate::stats::cmp_desc_nan_last_f64(*a, *b));
        val
    };
    let pop: Vec<&CalPeak> = peaks.iter().filter(|p| p.sdi_share >= cut).collect();
    let ratio = super::placement_ratio(pop.iter().map(|p| (p.wrong_real, p.wrong_decoy)));
    let at = |t: f64, w: &mut Vec<f64>, sp: &mut Vec<f64>| {
        let (real, decoy, err, var) = tally_with(&pop, t, w, sp);
        let e_decoy = decoy as f64 * ratio;
        let chi = if ratio.is_finite() {
            (err - e_decoy).powi(2) / (ratio * ratio * (decoy as f64 + 1.0) + var).max(1e-9)
        } else {
            0.0
        };
        (chi, real, decoy, err, e_decoy)
    };
    let ln_prior = prior.ln();
    let (mut w0, mut sp0) = (Vec::new(), Vec::new());
    let v0 = at(prior, &mut w0, &mut sp0);
    let z_at_prior = v0.0.sqrt();
    if z_at_prior <= GATE_Z {
        return Fit {
            temperature: prior,
            prior,
            eligible: peaks.len(),
            peaks: pop.len(),
            sdi_share_cut: cut,
            real_calls: v0.1,
            decoy_calls: v0.2,
            model_errors: v0.3,
            decoy_errors: v0.4,
            ratio,
            z_at_prior,
            fitted: false,
        };
    }
    let steps = ((LN_T_MAX.max(ln_prior + LN_T_MAX) - LN_T_MIN) / GRID_STEP).round() as usize;
    let points: Vec<GridPoint> = (0..=steps)
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new()),
            |(w, sp), k| {
                let ln_t = LN_T_MIN + k as f64 * GRID_STEP;
                let v = at(ln_t.exp(), w, sp);
                let obj = v.0 + (ln_t - ln_prior).powi(2) / (SIGMA * SIGMA);
                (obj, ln_t, v)
            },
        )
        .collect();
    let mut best: Option<GridPoint> = None;
    for gp in points {
        let better = match &best {
            None => true,
            Some((o, l, _)) => {
                gp.0 < *o || (gp.0 == *o && (gp.1 - ln_prior).abs() < (l - ln_prior).abs())
            }
        };
        if better {
            best = Some(gp);
        }
    }
    let (_, ln_t, v) = best.expect("the grid is not empty");
    Fit {
        temperature: ln_t.exp(),
        prior,
        eligible: peaks.len(),
        peaks: pop.len(),
        sdi_share_cut: cut,
        real_calls: v.1,
        decoy_calls: v.2,
        model_errors: v.3,
        decoy_errors: v.4,
        ratio,
        z_at_prior,
        fitted: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` peaks whose evidence favours the first of two real placements by `margin` nats,
    /// with a third, decoy, placement; `wrong` of them have the decoy on top. The peaks stand
    /// for three real positions and one decoy position (two wrong real placements per decoy
    /// placement); the third real placement, never the best, is left out of the lists.
    fn population(n: usize, margin: f64, wrong: usize) -> (Vec<Vec<f64>>, Vec<Vec<u16>>) {
        let mut ll = Vec::new();
        let mut hyps = Vec::new();
        for i in 0..n {
            if i < wrong {
                ll.push(vec![0.0, -margin, margin]);
            } else {
                ll.push(vec![margin, 0.0, -margin]);
            }
            hyps.push(vec![1u16, 3, 5]);
        }
        (ll, hyps)
    }

    fn peaks<'a>(
        ll: &'a [Vec<f64>],
        hyps: &'a [Vec<u16>],
        dec: &'a [bool],
        share: impl Fn(usize) -> f64,
    ) -> Vec<CalPeak<'a>> {
        ll.iter()
            .zip(hyps)
            .enumerate()
            .map(|(i, (l, h))| CalPeak {
                ll: l,
                max_ll: max_ll_of(l),
                hyps_flat: h,
                k: 1,
                on_decoy: dec,
                n_slots: 8,
                wrong_real: 2.0 / 3.0,
                wrong_decoy: 1.0 / 3.0,
                sdi_share: share(i),
                scale: 1.0,
            })
            .collect()
    }

    /// A consensus peak's temperature is the fitted one times its own `scale`. Where every
    /// peak sums the same number of runs, that is the fit of one temperature for all of them
    /// with the prior moved by the same factor: equal while the gate holds the prior, and
    /// within a grid step of it once fitted (the two grids are offset by the factor).
    #[test]
    fn a_common_scale_is_a_temperature_with_its_prior_moved() {
        let dec = [false, false, true];
        let scale = 3.0f64.sqrt();
        // the decoy residue agrees with the model at the prior; too few decoy wins; too many
        for (margin, wrong, fitted) in [(4.0, 131, false), (4.0, 8, true), (40.0, 160, true)] {
            let (ll, hyps) = population(1600, margin, wrong);
            let plain = fit(&peaks(&ll, &hyps, &dec, |_| 0.5), 1.3 * scale);
            let mut scaled = peaks(&ll, &hyps, &dec, |_| 0.5);
            scaled.iter_mut().for_each(|p| p.scale = scale);
            let f = fit(&scaled, 1.3);
            assert_eq!(
                (f.fitted, plain.fitted),
                (fitted, fitted),
                "{f:?} {plain:?}"
            );
            if fitted {
                let ratio = f.temperature * scale / plain.temperature;
                assert!(ratio.ln().abs() <= GRID_STEP + 1e-9, "{ratio}");
            } else {
                assert_eq!(f.temperature, 1.3);
                assert_eq!(plain.temperature, 1.3 * scale);
                assert_eq!(
                    (f.real_calls, f.decoy_calls, f.model_errors.to_bits()),
                    (
                        plain.real_calls,
                        plain.decoy_calls,
                        plain.model_errors.to_bits()
                    )
                );
            }
        }
    }

    /// With one temperature for peaks that sum one run and peaks that sum twelve, the
    /// twelve-run peaks' evidence (twelve times the margin) is taken at face value or the
    /// one-run peaks are flattened twelve-fold too much. Scaled by the square root of the
    /// runs, each is read at its own temperature: the one-run peaks' calls are those of the
    /// run temperature.
    #[test]
    fn peaks_of_different_run_counts_get_their_own_temperature() {
        let dec = [false, false, true];
        let (ll1, hyps1) = population(800, 2.0, 0);
        let (ll12, hyps12) = population(800, 24.0, 0);
        let mut all = peaks(&ll1, &hyps1, &dec, |_| 0.5);
        let mut twelve = peaks(&ll12, &hyps12, &dec, |_| 0.5);
        twelve.iter_mut().for_each(|p| p.scale = 12.0f64.sqrt());
        all.extend(twelve);
        let pop: Vec<&CalPeak> = all.iter().collect();
        let (real, _, err, _) = tally(&pop, 1.0);
        // one-run peaks at T = 1: posterior 1 / (1 + e^-2 + e^-4) = 0.867, a call
        let one = 1.0 - 1.0 / (1.0 + (-2.0f64).exp() + (-4.0f64).exp());
        // twelve-run peaks at T = sqrt(12): a margin of 24 / 3.46 = 6.93 nats
        let m = 24.0 / 12.0f64.sqrt();
        let many = 1.0 - 1.0 / (1.0 + (-m).exp() + (-2.0 * m).exp());
        assert_eq!(real, 1600);
        assert!((err - 800.0 * (one + many)).abs() < 1e-6, "{err}");
        // one global temperature at the mean run count, sqrt(6.5), drops the one-run calls
        // below the calibration threshold altogether
        all.iter_mut().for_each(|p| p.scale = 1.0);
        let pop: Vec<&CalPeak> = all.iter().collect();
        assert_eq!(tally(&pop, 6.5f64.sqrt()).0, 800);
    }

    /// Without decoy wins the prior holds the temperature at or below its centre; with many
    /// decoy wins at a confident margin the fit flattens the posterior; a handful is noise.
    #[test]
    fn the_fit_follows_the_decoy_residue_and_the_prior() {
        let dec = [false, false, true];
        let flat = |_| 0.5;
        let (ll, hyps) = population(1600, 4.0, 0);
        let f = fit(&peaks(&ll, &hyps, &dec, flat), 1.0);
        assert!(f.temperature <= 1.0 + 1e-9, "{f:?}");
        assert_eq!(f.decoy_calls, 0);
        // the whole population ties on the share, so all of it is used
        assert_eq!(f.peaks, 1600);
        // 10% confidently wrong: the model at T = 1 claims about 2% errors
        let (ll, hyps) = population(1600, 4.0, 160);
        let f = fit(&peaks(&ll, &hyps, &dec, flat), 1.0);
        assert!(f.temperature > 1.2, "{f:?}");
        // a handful of decoy wins is noise: the gate keeps the temperature at 1
        let (ll, hyps) = population(1600, 4.0, 8);
        let f = fit(&peaks(&ll, &hyps, &dec, flat), 1.0);
        assert_eq!(f.temperature, 1.0, "{f:?}");
        assert!(!f.fitted && f.z_at_prior <= GATE_Z);
        let g = fit(&peaks(&ll, &hyps, &dec, flat), 1.0);
        assert_eq!(f.temperature, g.temperature);
        // so is a small population without a decoy win: it cannot show the model is
        // pessimistic
        let (ll, hyps) = population(100, 4.0, 0);
        let f = fit(&peaks(&ll, &hyps, &dec, flat), 1.3);
        assert_eq!(f.temperature, 1.3, "{f:?}");
        assert_eq!(f.decoy_calls, 0);
    }

    /// A prior above the top of the run grid (the experiment level's, the run temperature
    /// times the square root of the runs summed): an over-confident model still flattens past
    /// it rather than sharpening to the grid's old top of 7.95.
    #[test]
    fn the_fit_flattens_past_a_high_prior() {
        let dec = [false, false, true];
        let (ll, hyps) = population(1600, 40.0, 160);
        let f = fit(&peaks(&ll, &hyps, &dec, |_| 0.5), 9.0);
        assert!(f.fitted && f.temperature > 9.0, "{f:?}");
    }

    /// Peaks without a right answer (the decoy on top, little site-determining evidence) do
    /// not drive the fit: the population is the quarter with the most evidence.
    #[test]
    fn peaks_without_evidence_stay_out_of_the_population() {
        let dec = [false, false, true];
        // 400 informative peaks, all right; 1200 junk peaks, a quarter of them decoy wins
        let (ll, hyps) = population(1600, 4.0, 300);
        let share = |i: usize| if i < 1200 { 0.05 } else { 0.5 };
        // the junk is peaks 0..1200 (the first 300 of them decoy wins)
        let f = fit(&peaks(&ll, &hyps, &dec, share), 1.0);
        assert_eq!(f.peaks, 400);
        assert_eq!(f.sdi_share_cut, 0.5);
        assert_eq!(f.decoy_calls, 0);
        assert!(f.temperature <= 1.0 + 1e-9, "{f:?}");
        // all of them: the junk's decoy wins push the temperature up
        let g = fit(&peaks(&ll, &hyps, &dec, |_| 0.5), 1.0);
        assert!(g.temperature > 1.5, "{g:?}");
    }

    /// Naive sequential reference matching the pre-T3D-2 `fit` implementation.
    fn fit_sequential_ref(peaks: &[CalPeak], prior: f64) -> Fit {
        let mut shares: Vec<f64> = peaks.iter().map(|p| p.sdi_share).collect();
        shares.sort_by(|a, b| crate::stats::cmp_desc_nan_last_f64(*a, *b));
        let cut = if shares.is_empty() {
            0.0
        } else {
            let k = ((shares.len() as f64 * SUBSET_SHARE).ceil() as usize).clamp(1, shares.len());
            shares[k - 1]
        };
        let pop: Vec<&CalPeak> = peaks.iter().filter(|p| p.sdi_share >= cut).collect();
        let ratio =
            super::super::placement_ratio(pop.iter().map(|p| (p.wrong_real, p.wrong_decoy)));
        let at = |t: f64| {
            let (mut real, mut decoy, mut err, mut var) = (0usize, 0usize, 0.0f64, 0.0f64);
            for p in &pop {
                let hyps: Vec<Vec<usize>> = p
                    .hyps_flat
                    .chunks_exact(p.k)
                    .map(|h| h.iter().map(|&x| x as usize).collect())
                    .collect();
                let c = model::call(p.ll, &hyps, p.n_slots, t * p.scale);
                if c.min_site_prob < CAL_THRESHOLD {
                    continue;
                }
                if p.on_decoy[c.best] {
                    decoy += 1;
                } else {
                    real += 1;
                    let q = 1.0 - c.post[c.best];
                    err += q;
                    var += q * (1.0 - q);
                }
            }
            let e_decoy = decoy as f64 * ratio;
            let chi = if ratio.is_finite() {
                (err - e_decoy).powi(2) / (ratio * ratio * (decoy as f64 + 1.0) + var).max(1e-9)
            } else {
                0.0
            };
            (chi, real, decoy, err, e_decoy)
        };
        let ln_prior = prior.ln();
        let v0 = at(prior);
        let z_at_prior = v0.0.sqrt();
        if z_at_prior <= GATE_Z {
            return Fit {
                temperature: prior,
                prior,
                eligible: peaks.len(),
                peaks: pop.len(),
                sdi_share_cut: cut,
                real_calls: v0.1,
                decoy_calls: v0.2,
                model_errors: v0.3,
                decoy_errors: v0.4,
                ratio,
                z_at_prior,
                fitted: false,
            };
        }
        let mut best: Option<GridPoint> = None;
        let steps = ((LN_T_MAX.max(ln_prior + LN_T_MAX) - LN_T_MIN) / GRID_STEP).round() as usize;
        for k in 0..=steps {
            let ln_t = LN_T_MIN + k as f64 * GRID_STEP;
            let v = at(ln_t.exp());
            let obj = v.0 + (ln_t - ln_prior).powi(2) / (SIGMA * SIGMA);
            let better = match &best {
                None => true,
                Some((o, l, _)) => {
                    obj < *o || (obj == *o && (ln_t - ln_prior).abs() < (l - ln_prior).abs())
                }
            };
            if better {
                best = Some((obj, ln_t, v));
            }
        }
        let (_, ln_t, v) = best.expect("the grid is not empty");
        Fit {
            temperature: ln_t.exp(),
            prior,
            eligible: peaks.len(),
            peaks: pop.len(),
            sdi_share_cut: cut,
            real_calls: v.1,
            decoy_calls: v.2,
            model_errors: v.3,
            decoy_errors: v.4,
            ratio,
            z_at_prior,
            fitted: true,
        }
    }

    #[test]
    fn fit_parallel_and_select_nth_match_sequential_bit_for_bit() {
        let dec1 = [false, false, true];
        let dec2 = [false, false, false, true, true, true];
        let hyps1: Vec<u16> = vec![1, 3, 5];
        let hyps2: Vec<u16> = vec![1, 3, 1, 5, 1, 7, 3, 5, 3, 7, 5, 7];
        let mut lls: Vec<Vec<f64>> = Vec::new();
        for i in 0..160usize {
            if i % 2 == 0 {
                if i % 3 == 0 {
                    lls.push(vec![0.0, -4.0, 45.0]);
                } else {
                    lls.push(vec![45.0 + (i % 3) as f64 * 0.5, 0.0, -4.0]);
                }
            } else if i % 3 == 0 {
                lls.push(vec![0.0, 0.2, 0.5, 0.1, 0.3, 45.0]);
            } else {
                lls.push(vec![45.0, 0.4, 0.2, 0.1, 0.0, -3.0]);
            }
        }
        let build_peaks = || -> Vec<CalPeak<'_>> {
            lls.iter()
                .enumerate()
                .map(|(i, l)| {
                    let sdi_share = ((i * 3) % 7) as f64 / 6.0;
                    if i % 2 == 0 {
                        CalPeak {
                            ll: l,
                            max_ll: max_ll_of(l),
                            hyps_flat: &hyps1,
                            k: 1,
                            on_decoy: &dec1,
                            n_slots: 8,
                            wrong_real: 2.0 / 3.0,
                            wrong_decoy: 1.0 / 3.0,
                            sdi_share,
                            scale: if i % 4 == 0 { 1.0 } else { 2.0f64.sqrt() },
                        }
                    } else {
                        CalPeak {
                            ll: l,
                            max_ll: max_ll_of(l),
                            hyps_flat: &hyps2,
                            k: 2,
                            on_decoy: &dec2,
                            n_slots: 9,
                            wrong_real: 2.0 / 5.0,
                            wrong_decoy: 3.0 / 5.0,
                            sdi_share,
                            scale: if i % 3 == 0 { 1.0 } else { 3.0f64.sqrt() },
                        }
                    }
                })
                .collect()
        };
        let assert_same = |got: &Fit, want: &Fit, label: &str| {
            assert_eq!(got.fitted, want.fitted, "{label}");
            assert_eq!(got.eligible, want.eligible, "{label}");
            assert_eq!(got.peaks, want.peaks, "{label}");
            assert_eq!(got.real_calls, want.real_calls, "{label}");
            assert_eq!(got.decoy_calls, want.decoy_calls, "{label}");
            assert_eq!(
                got.temperature.to_bits(),
                want.temperature.to_bits(),
                "{label}"
            );
            assert_eq!(
                got.sdi_share_cut.to_bits(),
                want.sdi_share_cut.to_bits(),
                "{label}"
            );
            assert_eq!(
                got.model_errors.to_bits(),
                want.model_errors.to_bits(),
                "{label}"
            );
            assert_eq!(
                got.decoy_errors.to_bits(),
                want.decoy_errors.to_bits(),
                "{label}"
            );
            assert_eq!(got.ratio.to_bits(), want.ratio.to_bits(), "{label}");
            assert_eq!(
                got.z_at_prior.to_bits(),
                want.z_at_prior.to_bits(),
                "{label}"
            );
        };
        let cohort = build_peaks();
        for prior in [1.0, 9.0] {
            let want = fit_sequential_ref(&cohort, prior);
            assert!(want.fitted, "cohort must clear GATE_Z for prior={prior}");
            let got1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap()
                .install(|| fit(&cohort, prior));
            let got4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap()
                .install(|| fit(&cohort, prior));
            assert_same(&got1, &want, &format!("1-thread prior={prior}"));
            assert_same(&got4, &want, &format!("4-thread prior={prior}"));
        }
    }
}
