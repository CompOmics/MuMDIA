//! Protein profiles from one normalised precursor matrix. Missing values never
//! connect runs or contribute to the residual sums.
use crate::quant_lfq::{lfq_profile, solve_fixed};
use crate::stats::median;

#[derive(Clone, Copy, Default)]
pub(super) struct Profile {
    pub component_id: Option<i32>,
    pub maxlfq: Option<f64>,
    pub rlm: Option<f64>,
    pub medpolish: Option<f64>,
    pub maxlfq_r2: Option<f64>,
    pub rlm_r2: Option<f64>,
    pub medpolish_r2: Option<f64>,
}

type LogRow = Vec<(usize, f64)>;

/// Traverse the bipartite graph once so even disconnected run sets receive
/// independent fits, scales and residual degrees of freedom.
pub(super) fn profiles(
    matrix: &[Vec<Option<f64>>],
    n: usize,
    maxlfq: bool,
    rlm: bool,
    medpolish: bool,
) -> (Vec<Profile>, usize) {
    let mut limited = 0;
    let mut out = vec![Profile::default(); n];
    let mut by_run = vec![Vec::new(); n];
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if value.is_some() {
                by_run[j].push(i);
            }
        }
    }
    let mut visited = vec![false; matrix.len()];
    let mut component_id = 0;
    for start in 0..n {
        if by_run[start].is_empty() {
            continue;
        }
        // Visit components in manifest order. Unmeasured runs have no component.
        component_id += 1;
        let mut pending = vec![start];
        let mut runs = Vec::new();
        let mut features = Vec::new();
        while let Some(j) = pending.pop() {
            if by_run[j].is_empty() {
                continue;
            }
            runs.push(j);
            for i in std::mem::take(&mut by_run[j]) {
                if std::mem::replace(&mut visited[i], true) {
                    continue;
                }
                features.push(i);
                for (k, value) in matrix[i].iter().enumerate() {
                    if value.is_some() && !by_run[k].is_empty() {
                        pending.push(k);
                    }
                }
            }
        }
        runs.sort_unstable();
        features.sort_unstable();
        let block: Vec<Vec<_>> = features
            .iter()
            .map(|&i| runs.iter().map(|&j| matrix[i][j]).collect())
            .collect();
        let log: Vec<LogRow> = block
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter_map(|(j, v)| v.map(|x| (j, x.log2())))
                    .collect()
            })
            .collect();
        let size = runs.len();
        let lfq = maxlfq.then(|| lfq_profile(&block, size));
        let total: f64 = block.iter().flatten().flatten().sum();
        let robust = if rlm {
            huber(&log, size).map(|fit| linear_profile(fit, total))
        } else {
            None
        };
        let polished = medpolish.then(|| {
            let (fit, converged) = median_polish(&log, size);
            limited += usize::from(!converged);
            linear_profile(fit, total)
        });
        let fit_r2 = |v: &Vec<f64>| centred_r2(&log, v);
        let maxlfq_r2 = lfq.as_ref().and_then(fit_r2);
        let rlm_r2 = robust.as_ref().and_then(fit_r2);
        let medpolish_r2 = polished.as_ref().and_then(fit_r2);
        for (i, &run) in runs.iter().enumerate() {
            let value = |v: &Vec<f64>| Some(v[i]).filter(|x| x.is_finite() && *x > 0.);
            out[run] = Profile {
                component_id: Some(component_id),
                maxlfq: lfq.as_ref().and_then(value),
                rlm: robust.as_ref().and_then(value),
                medpolish: polished.as_ref().and_then(value),
                medpolish_r2,
                maxlfq_r2,
                rlm_r2,
            };
        }
    }
    (out, limited)
}

/// Only run contrasts survive the rescaling to the component total.
fn linear_profile(mut fit: Vec<f64>, total: f64) -> Vec<f64> {
    let top = fit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut fit {
        *x = (*x - top).exp2();
    }
    let sum: f64 = fit.iter().sum();
    for x in &mut fit {
        *x = (*x / sum) * total;
    }
    fit
}

/// Tukey median polish on observed cells, in the row/column order of
/// stats::medpolish(na.rm = TRUE). The grand mean and row effects cancel
/// from the run contrasts. Return the last profile at the iteration limit.
fn median_polish(rows: &[LogRow], n: usize) -> (Vec<f64>, bool) {
    let mut residuals = rows.to_vec();
    let mut effects = vec![0.; n];
    let mut columns = vec![Vec::new(); n];
    let mut scratch = Vec::new();
    let mut previous = 0.;
    for _ in 0..10 {
        for row in &mut residuals {
            scratch.clear();
            scratch.extend(row.iter().map(|&(_, y)| y));
            let shift = median(&mut scratch);
            for (j, y) in row {
                *y -= shift;
                columns[*j].push(*y);
            }
        }
        scratch.clear();
        for (j, values) in columns.iter_mut().enumerate() {
            let shift = median(values);
            effects[j] += shift;
            values.clear();
            scratch.push(shift);
        }
        let mut loss = 0.;
        let shifts = &scratch;
        for (j, y) in residuals.iter_mut().flatten() {
            *y -= shifts[*j];
            loss += y.abs();
        }
        if loss == 0. || (loss - previous).abs() < 0.01 * loss {
            return (effects, true);
        }
        previous = loss;
    }
    (effects, false)
}

fn centred_r2(rows: &[LogRow], profile: &[f64]) -> Option<f64> {
    let observations: usize = rows.iter().map(Vec::len).sum();
    if observations < rows.len() + profile.len()
        || profile.iter().any(|x| *x <= 0. || !x.is_finite())
    {
        return None;
    }
    let mut sse = 0.;
    let mut sst = 0.;
    for row in rows {
        let n = row.len() as f64;
        // Centre differences from the first sample to keep a constant row
        // exactly zero even when its log intensity is not representable.
        let (first, y0) = row[0];
        let x0 = profile[first].log2();
        let ymean = row.iter().map(|&(_, y)| y - y0).sum::<f64>() / n;
        let xmean = row
            .iter()
            .map(|&(j, _)| profile[j].log2() - x0)
            .sum::<f64>()
            / n;
        for &(j, y) in row {
            let obs = (y - y0) - ymean;
            let pred = (profile[j].log2() - x0) - xmean;
            sse += (obs - pred).powi(2);
            sst += obs.powi(2);
        }
    }
    (sst > 0.).then(|| 1. - sse / sst)
}

/// IRLS on log2 intensity = precursor effect + run effect. Eliminate the
/// precursor intercepts by weighted centring at every iteration. Only the
/// run-by-run system remains, with the first run fixed at zero.
fn huber(rows: &[LogRow], n: usize) -> Option<Vec<f64>> {
    if n == 1 {
        return Some(vec![0.]);
    }
    let informative: Vec<_> = rows.iter().filter(|r| r.len() > 1).collect();
    let mut weights: Vec<Vec<f64>> = informative.iter().map(|r| vec![1.; r.len()]).collect();
    let mut previous: Option<Vec<f64>> = None;
    // Sparse groups can converge slowly. Test the relative residual change
    // used by MASS::rlm and leave an unconverged profile unavailable.
    for _ in 0..=5000 {
        let mut lhs = vec![0.; n * n];
        let mut rhs = vec![0.; n];
        for (&row, w) in informative.iter().zip(&weights) {
            let sum = w.iter().sum::<f64>();
            // Form the centred normal equations directly from differences.
            // This avoids subtracting nearly equal diagonal terms for sparse rows.
            for (i, &(j, y)) in row.iter().enumerate() {
                for (k, &(other, z)) in row.iter().enumerate().take(i) {
                    let weight = w[i] * w[k] / sum;
                    lhs[j * n + j] += weight;
                    lhs[other * n + other] += weight;
                    lhs[j * n + other] -= weight;
                    lhs[other * n + j] -= weight;
                    rhs[j] += weight * (y - z);
                    rhs[other] -= weight * (y - z);
                }
            }
        }
        let fit = solve_fixed(&lhs, &rhs);
        if fit.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let mut residuals = Vec::new();
        for (&row, w) in informative.iter().zip(&weights) {
            let intercept = row
                .iter()
                .zip(w)
                .map(|(&(j, y), a)| a * (y - fit[j]))
                .sum::<f64>()
                / w.iter().sum::<f64>();
            residuals.extend(row.iter().map(|&(j, y)| y - fit[j] - intercept));
        }
        let scale = median(&mut residuals.iter().map(|r| r.abs()).collect::<Vec<_>>()) / 0.6745;
        let converged = previous.as_ref().is_some_and(|old| {
            let delta: f64 = old
                .iter()
                .zip(&residuals)
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            let norm: f64 = old.iter().map(|a| a * a).sum();
            delta <= 1e-14 * norm.max(1e-20)
        });
        // A majority of exact residuals can collapse the MAD. Retain the
        // current fit before roundoff starts determining the weights.
        if scale < f64::EPSILON.sqrt() || converged {
            return Some(fit);
        }
        for (weight, residual) in weights.iter_mut().flatten().zip(&residuals) {
            *weight = (1.345 * scale / residual.abs()).min(1.);
        }
        previous = Some(residuals);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precursor_offsets_and_missing_runs_are_centred_separately() {
        let rows = vec![
            vec![Some(1.), Some(2.), None, None, None],
            vec![Some(100.), Some(200.), Some(400.), None, None],
            vec![None, Some(8.), Some(16.), None, None],
            vec![None, None, None, Some(12.), None],
        ];
        let (v, _) = profiles(&rows, 5, true, true, true);
        assert_eq!(
            v.iter().map(|p| p.component_id).collect::<Vec<_>>(),
            [Some(1), Some(1), Some(1), Some(2), None]
        );
        for r in &v[..3] {
            assert!((r.maxlfq_r2.unwrap() - 1.).abs() < 1e-10);
            assert!((r.rlm_r2.unwrap() - 1.).abs() < 1e-10);
            assert!((r.maxlfq.unwrap() - r.rlm.unwrap()).abs() < 1e-8);
        }
        assert!((v[2].rlm.unwrap() / v[0].rlm.unwrap() - 4.).abs() < 1e-9);
        assert_eq!(v[3].medpolish, Some(12.));
        assert!(v[3].medpolish_r2.is_none() && v[4].medpolish.is_none());
        assert_eq!(v[3].rlm, Some(12.));
        assert!(v[3].maxlfq_r2.is_none() && v[3].rlm_r2.is_none());
        assert!(v[4].maxlfq.is_none() && v[4].rlm.is_none());
    }

    #[test]
    fn polish_uses_observed_cells_and_centres_each_precursor() {
        let rows = vec![
            vec![Some(1.), Some(2.), Some(4.)],
            vec![Some(32.), Some(64.), Some(128.)],
        ];
        let (p, limited) = profiles(&rows, 3, false, false, true);
        assert_eq!(limited, 0);
        for (fit, expected) in p.iter().zip([33., 66., 132.]) {
            assert!((fit.medpolish.unwrap() - expected).abs() < 1e-10);
            assert_eq!(fit.medpolish_r2, Some(1.));
            assert!(fit.maxlfq.is_none() && fit.rlm.is_none());
        }
    }

    #[test]
    fn sparse_polish_retains_the_last_fit_at_the_iteration_limit() {
        // stats::medpolish with missing cells and the default 10 iterations.
        let rows = vec![
            vec![(0, 0.), (1, 1.), (2, 2.)],
            vec![(0, 6.), (1, 7.)],
            vec![(1, 3.), (2, 4.)],
        ];
        let (effects, converged) = median_polish(&rows, 3);
        assert!(!converged);
        for pair in effects.windows(2) {
            assert_eq!(pair[1] - pair[0], 0.9999990463256836);
        }
    }

    #[test]
    fn r2_keeps_negative_fits_and_rejects_constant_or_saturated_data() {
        let row = vec![(0, 0.), (1, 1.)];
        assert_eq!(
            centred_r2(&[row.clone(), row.clone()], &[2., 1.]),
            Some(-3.)
        );
        assert_eq!(centred_r2(&[row], &[1., 2.]), None);
        let constant = vec![vec![Some(23.); 3]; 2];
        let (p, _) = profiles(&constant, 3, true, true, true);
        assert!(p[0].medpolish_r2.is_none());
        assert!(p[0].rlm_r2.is_none() && p[0].maxlfq_r2.is_none());
    }

    #[test]
    fn one_bad_measurement_has_limited_influence_on_the_run_ratio() {
        let rows: Vec<_> = [1.95, 1.98, 2., 2.02, 2.05, 2000.]
            .iter()
            .map(|&v| vec![Some(1.), Some(v)])
            .collect();
        let (p, _) = profiles(&rows, 2, false, true, true);
        assert!((p[1].medpolish.unwrap() / p[0].medpolish.unwrap() - 2.01).abs() < 0.001);
        assert!(p[0].maxlfq.is_none());
        assert!((p[1].rlm.unwrap() / p[0].rlm.unwrap() - 2.).abs() < 0.08);
    }
}
