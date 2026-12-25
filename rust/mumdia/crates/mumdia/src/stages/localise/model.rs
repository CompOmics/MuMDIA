//! The localisation likelihood (docs/36_ptm_localisation.md).
//!
//! Each site-determining ion is observed present or absent. Under a hypothesis that predicts
//! it, it is present with the detection probability `d` of its class; under one that does
//! not, with the false-presence probability `f` of its class. `d` is the share of the
//! peak's common ions that are present and `f` the share of its impossible variants that
//! are present, each pulled towards the run-wide share by `prior_strength` pseudo-counts.
//! The log-likelihood of a hypothesis is the sum over the site-determining ions; the
//! posterior is its softmax (divided by `temperature` first), with a flat prior over the
//! hypotheses. A site's probability is the posterior mass of the hypotheses that use it.

use super::ions::N_CLASSES;

/// Present and total counts per ion class.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Counts {
    pub present: [u64; N_CLASSES],
    pub total: [u64; N_CLASSES],
}

impl Counts {
    pub fn add(&mut self, class: usize, present: bool) {
        self.total[class] += 1;
        self.present[class] += u64::from(present);
    }

    pub fn merge(&mut self, o: &Counts) {
        for c in 0..N_CLASSES {
            self.present[c] += o.present[c];
            self.total[c] += o.total[c];
        }
    }

    /// The run-wide rate per class, with one pseudo-count each way so it is never 0 or 1.
    pub fn laplace(&self) -> [f64; N_CLASSES] {
        let mut r = [0.0; N_CLASSES];
        for (c, v) in r.iter_mut().enumerate() {
            *v = (self.present[c] as f64 + 1.0) / (self.total[c] as f64 + 2.0);
        }
        r
    }

    /// This peak's rate per class, pulled towards `global` by `strength` pseudo-counts.
    pub fn shrunk(&self, global: &[f64; N_CLASSES], strength: f64) -> [f64; N_CLASSES] {
        let mut r = [0.0; N_CLASSES];
        for (c, v) in r.iter_mut().enumerate() {
            let den = self.total[c] as f64 + strength;
            *v = if den > 0.0 {
                (self.present[c] as f64 + strength * global[c]) / den
            } else {
                global[c]
            };
        }
        r
    }
}

/// One site-determining ion: its class, whether it was seen, and which hypotheses predict it.
#[cfg(test)]
pub(crate) struct Observed<'a> {
    pub class: usize,
    pub present: bool,
    pub member: &'a [bool],
}

/// Log-likelihood of each of `n_hyp` hypotheses.
#[cfg(test)]
pub(crate) fn loglik(
    n_hyp: usize,
    sdi: &[Observed],
    d: &[f64; N_CLASSES],
    f: &[f64; N_CLASSES],
) -> Vec<f64> {
    let mut ll = vec![0.0; n_hyp];
    for o in sdi {
        let c = o.class;
        let (lt, lf) = if o.present {
            (d[c].ln(), f[c].ln())
        } else {
            ((1.0 - d[c]).ln(), (1.0 - f[c]).ln())
        };
        for (h, v) in ll.iter_mut().enumerate() {
            *v += if o.member[h] { lt } else { lf };
        }
    }
    ll
}

/// Bit-identical flat-bitmatrix counterpart of `loglik`.
/// Traverses SDIs in ascending m/z order and hypotheses in `0..n_hyp` order so every
/// hypothesis performs the exact same sequence of IEEE-754 additions.
pub(crate) fn loglik_bits(
    n_hyp: usize,
    sdi_meta: &[u8],
    sdi_bits: &[u64],
    d: &[f64; N_CLASSES],
    f: &[f64; N_CLASSES],
) -> Vec<f64> {
    let mut ll = vec![0.0; n_hyp];
    if n_hyp == 0 || sdi_meta.is_empty() {
        return ll;
    }
    let words = n_hyp.div_ceil(64);
    debug_assert_eq!(sdi_bits.len(), sdi_meta.len() * words);
    let mut lt_tab = [[0.0f64; N_CLASSES]; 2];
    let mut lf_tab = [[0.0f64; N_CLASSES]; 2];
    for c in 0..N_CLASSES {
        lt_tab[0][c] = (1.0 - d[c]).ln();
        lf_tab[0][c] = (1.0 - f[c]).ln();
        lt_tab[1][c] = d[c].ln();
        lf_tab[1][c] = f[c].ln();
    }
    for (idx, &meta) in sdi_meta.iter().enumerate() {
        let c = (meta >> 1) as usize;
        let p = (meta & 1) as usize;
        let lt = lt_tab[p][c];
        let lf = lf_tab[p][c];
        let row = &sdi_bits[idx * words..(idx + 1) * words];
        for (wi, &word) in row.iter().enumerate() {
            let h0 = wi << 6;
            let len = (n_hyp - h0).min(64);
            let mut w = word;
            for v in &mut ll[h0..h0 + len] {
                *v += if (w & 1) != 0 { lt } else { lf };
                w >>= 1;
            }
        }
    }
    ll
}

/// The softmax of `ll / temperature`.
pub(crate) fn posterior(ll: &[f64], temperature: f64) -> Vec<f64> {
    let m = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<f64> = ll.iter().map(|&l| ((l - m) / temperature).exp()).collect();
    let z: f64 = w.iter().sum();
    for x in &mut w {
        *x /= z;
    }
    w
}

/// Per-position site probability: the posterior mass of the hypotheses using each position.
#[cfg(test)]
pub(crate) fn site_probabilities(n: usize, hyps: &[Vec<usize>], post: &[f64]) -> Vec<f64> {
    let mut sp = vec![0.0; n];
    for (h, sites) in hyps.iter().enumerate() {
        for &i in sites {
            sp[i] += post[h];
        }
    }
    sp
}

/// Per-position site probability over flattened `u16` hypotheses.
pub(crate) fn site_probabilities_flat(
    n: usize,
    hyps_flat: &[u16],
    k: usize,
    post: &[f64],
) -> Vec<f64> {
    let mut sp = vec![0.0; n];
    if k == 0 {
        return sp;
    }
    for (h, sites) in hyps_flat.chunks_exact(k).enumerate() {
        let p = post[h];
        for &i in sites {
            sp[i as usize] += p;
        }
    }
    sp
}

/// The best hypothesis: highest posterior, ties to the lexicographically first placement,
/// so the answer does not depend on the order the hypotheses were listed in.
#[cfg(test)]
pub(crate) fn best(hyps: &[Vec<usize>], post: &[f64]) -> usize {
    let mut b = 0;
    for h in 1..hyps.len() {
        if post[h] > post[b] || (post[h] == post[b] && hyps[h] < hyps[b]) {
            b = h;
        }
    }
    b
}

/// Best hypothesis over flattened `u16` hypotheses.
pub(crate) fn best_flat(hyps_flat: &[u16], k: usize, post: &[f64]) -> usize {
    let mut b = 0;
    if k == 0 {
        for h in 1..post.len() {
            if post[h] > post[b] {
                b = h;
            }
        }
        return b;
    }
    for h in 1..post.len() {
        if post[h] > post[b]
            || (post[h] == post[b] && hyps_flat[h * k..(h + 1) * k] < hyps_flat[b * k..(b + 1) * k])
        {
            b = h;
        }
    }
    b
}

/// What a set of log-likelihoods calls at a temperature.
pub(crate) struct Call {
    pub best: usize,
    /// The smallest site probability of the best hypothesis.
    pub min_site_prob: f64,
    pub post: Vec<f64>,
    /// Per slot.
    pub site_prob: Vec<f64>,
}

/// The posterior of `ll` at `temperature` over `hyps` (a peptide of `n_slots` slots), its best
/// hypothesis and that hypothesis's smallest site probability.
#[cfg(test)]
pub(crate) fn call(ll: &[f64], hyps: &[Vec<usize>], n_slots: usize, temperature: f64) -> Call {
    let post = posterior(ll, temperature);
    let site_prob = site_probabilities(n_slots, hyps, &post);
    let b = best(hyps, &post);
    let min_site_prob = hyps[b]
        .iter()
        .map(|&i| site_prob[i])
        .fold(f64::INFINITY, f64::min);
    Call {
        best: b,
        min_site_prob,
        post,
        site_prob,
    }
}

/// Flat `u16` counterpart of `call`.
pub(crate) fn call_flat(
    ll: &[f64],
    hyps_flat: &[u16],
    k: usize,
    n_slots: usize,
    temperature: f64,
) -> Call {
    let post = posterior(ll, temperature);
    let site_prob = site_probabilities_flat(n_slots, hyps_flat, k, &post);
    let b = best_flat(hyps_flat, k, &post);
    let min_site_prob = if k == 0 {
        f64::INFINITY
    } else {
        hyps_flat[b * k..(b + 1) * k]
            .iter()
            .map(|&i| site_prob[i as usize])
            .fold(f64::INFINITY, f64::min)
    };
    Call {
        best: b,
        min_site_prob,
        post,
        site_prob,
    }
}

/// Zero-alloc tally returning `(best, best_post, min_site_prob)`.
/// Requires distinct hypotheses when `k == 1` (guaranteed by `enumerate_flat`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn call_tally_flat_into(
    ll: &[f64],
    max_ll: f64,
    hyps_flat: &[u16],
    k: usize,
    n_slots: usize,
    temperature: f64,
    w: &mut Vec<f64>,
    sp: &mut Vec<f64>,
) -> (usize, f64, f64) {
    w.clear();
    w.reserve(ll.len());
    let mut z = 0.0f64;
    for &l in ll {
        let e = ((l - max_ll) / temperature).exp();
        w.push(e);
        z += e;
    }
    // Normalize in-place even for k == 1 so FP-underflow ties match `call_flat`/`best_flat`.
    for x in w.iter_mut() {
        *x /= z;
    }
    let b = best_flat(hyps_flat, k, w);
    let best_post = w[b];
    if k == 1 {
        return (b, best_post, best_post);
    }
    sp.clear();
    sp.resize(n_slots, 0.0);
    if k == 0 {
        return (b, best_post, f64::INFINITY);
    }
    for (h, sites) in hyps_flat.chunks_exact(k).enumerate() {
        let p = w[h];
        for &slot in sites {
            sp[slot as usize] += p;
        }
    }
    let min_site_prob = hyps_flat[b * k..(b + 1) * k]
        .iter()
        .map(|&slot| sp[slot as usize])
        .fold(f64::INFINITY, f64::min);
    (b, best_post, min_site_prob)
}

/// The best hypothesis's log-likelihood less the runner-up's (0 with a single hypothesis).
pub(crate) fn delta_loglik(ll: &[f64], best: usize) -> f64 {
    let runner_up = (0..ll.len())
        .filter(|&h| h != best)
        .map(|h| ll[h])
        .fold(f64::NEG_INFINITY, f64::max);
    if runner_up.is_finite() {
        ll[best] - runner_up
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rates() -> ([f64; N_CLASSES], [f64; N_CLASSES]) {
        ([0.4; N_CLASSES], [0.05; N_CLASSES])
    }

    /// The posterior of a hypothesis does not depend on the order hypotheses are listed in.
    #[test]
    fn posterior_is_invariant_to_hypothesis_order() {
        let (d, f) = rates();
        let m1 = [true, false, false];
        let m2 = [false, true, false];
        let m3 = [false, true, true];
        let sdi = vec![
            Observed {
                class: 2,
                present: true,
                member: &m1,
            },
            Observed {
                class: 2,
                present: false,
                member: &m2,
            },
            Observed {
                class: 0,
                present: true,
                member: &m3,
            },
        ];
        let hyps = vec![vec![1], vec![4], vec![6]];
        let post = posterior(&loglik(3, &sdi, &d, &f), 1.0);
        // the same hypotheses listed in reverse, membership permuted to match
        let r1 = [false, false, true];
        let r2 = [false, true, false];
        let r3 = [true, true, false];
        let rsdi = vec![
            Observed {
                class: 2,
                present: true,
                member: &r1,
            },
            Observed {
                class: 2,
                present: false,
                member: &r2,
            },
            Observed {
                class: 0,
                present: true,
                member: &r3,
            },
        ];
        let rhyps = vec![vec![6], vec![4], vec![1]];
        let rpost = posterior(&loglik(3, &rsdi, &d, &f), 1.0);
        for h in 0..3 {
            assert!((post[h] - rpost[2 - h]).abs() < 1e-15);
        }
        assert_eq!(hyps[best(&hyps, &post)], rhyps[best(&rhyps, &rpost)]);
        let sp = site_probabilities(8, &hyps, &post);
        let rsp = site_probabilities(8, &rhyps, &rpost);
        for i in 0..8 {
            assert!((sp[i] - rsp[i]).abs() < 1e-15);
        }
        assert!((sp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// With no site-determining evidence every hypothesis is equally likely, and a tie goes
    /// to the first placement whatever the listing order.
    #[test]
    fn no_evidence_is_a_flat_posterior() {
        let (d, f) = rates();
        let post = posterior(&loglik(4, &[], &d, &f), 1.0);
        assert!(post.iter().all(|&p| (p - 0.25).abs() < 1e-12));
        let hyps = vec![vec![5], vec![2], vec![9], vec![3]];
        assert_eq!(best(&hyps, &post), 1);
    }

    /// A present ion favours the hypotheses predicting it; temperature flattens.
    #[test]
    fn evidence_and_temperature() {
        let (d, f) = rates();
        let m = [true, false];
        let sdi = vec![Observed {
            class: 2,
            present: true,
            member: &m,
        }];
        let ll = loglik(2, &sdi, &d, &f);
        let p1 = posterior(&ll, 1.0);
        assert!((p1[0] - 0.4 / (0.4 + 0.05)).abs() < 1e-12);
        let p2 = posterior(&ll, 2.0);
        assert!(p2[0] < p1[0] && p2[0] > 0.5);
    }

    #[test]
    fn rates_are_shrunk_towards_the_run() {
        let mut c = Counts::default();
        c.add(0, true);
        c.add(0, false);
        let g = [0.1; N_CLASSES];
        let r = c.shrunk(&g, 8.0);
        assert!((r[0] - (1.0 + 0.8) / 10.0).abs() < 1e-12);
        assert!((r[1] - 0.1).abs() < 1e-12);
        assert!((c.laplace()[0] - 0.5).abs() < 1e-12);
        assert!((c.laplace()[3] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn loglik_bits_is_bit_identical_to_loglik() {
        let d = [0.0, 0.35, 0.62, 0.11, 0.44, 0.73, 0.28, 0.91];
        let f = [0.04, 0.0, 0.08, 0.02, 0.13, 0.05, 0.01, 0.09];
        for n_hyp in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 257] {
            let words = n_hyp.div_ceil(64);
            let mut members: Vec<Vec<bool>> = Vec::new();
            let mut obs: Vec<Observed<'_>> = Vec::new();
            let mut sdi_meta: Vec<u8> = Vec::new();
            let mut sdi_bits: Vec<u64> = Vec::new();
            for sdi_i in 0..17usize {
                let class = sdi_i % N_CLASSES;
                let present = if class == 0 || class == 1 {
                    false // keeps d[0] = 0.0 and f[1] = 0.0 on the finite absent branch
                } else {
                    (sdi_i * 7 + n_hyp) % 3 != 0
                };
                let m: Vec<bool> = (0..n_hyp)
                    .map(|h| ((h.wrapping_mul(31) ^ sdi_i.wrapping_mul(17)) & 3) == 0)
                    .collect();
                sdi_meta.push(((class as u8) << 1) | u8::from(present));
                let base = sdi_bits.len();
                sdi_bits.resize(base + words, 0u64);
                let row = &mut sdi_bits[base..base + words];
                for (h, &flag) in m.iter().enumerate() {
                    if flag {
                        row[h >> 6] |= 1u64 << (h & 63);
                    }
                }
                members.push(m);
            }
            for (sdi_i, m) in members.iter().enumerate() {
                let class = sdi_i % N_CLASSES;
                let present = (sdi_meta[sdi_i] & 1) != 0;
                obs.push(Observed {
                    class,
                    present,
                    member: m,
                });
            }
            let want = loglik(n_hyp, &obs, &d, &f);
            let got = loglik_bits(n_hyp, &sdi_meta, &sdi_bits, &d, &f);
            assert_eq!(got.len(), want.len());
            for h in 0..n_hyp {
                assert_eq!(
                    got[h].to_bits(),
                    want[h].to_bits(),
                    "n_hyp={n_hyp} h={h}: got={} want={}",
                    got[h],
                    want[h]
                );
            }
        }
    }

    #[test]
    fn posterior_in_place_and_call_tally_flat_into_are_bit_identical() {
        let mut w = vec![99.0; 20];
        let mut sp = vec![88.0; 12];
        type PosteriorCase = (Vec<f64>, Vec<Vec<usize>>, usize, f64);
        let cases: Vec<PosteriorCase> = vec![
            // k = 1
            (
                vec![1.2, 3.7, -0.4, 2.1],
                vec![vec![1], vec![3], vec![5], vec![7]],
                9,
                1.3,
            ),
            // k = 2 (shrinking & growing scratch buffers)
            (
                vec![-1.0, 2.5, 0.3, 1.7, 2.5, -2.0],
                vec![
                    vec![0, 2],
                    vec![0, 4],
                    vec![0, 6],
                    vec![2, 4],
                    vec![2, 6],
                    vec![4, 6],
                ],
                8,
                0.85,
            ),
            // k = 3
            (
                vec![0.1, 0.9, 1.4, -0.3],
                vec![vec![1, 2, 3], vec![1, 2, 5], vec![1, 3, 5], vec![2, 3, 5]],
                7,
                1.7,
            ),
            // FP-underflow / rounding tie where ll[0] < ll[1] < ll[2] but exp underflows to 0
            (
                vec![-1000.0, -900.0, 0.0, 0.0],
                vec![vec![4], vec![2], vec![5], vec![1]],
                6,
                1.0,
            ),
        ];
        for (ll, hyps, n_slots, temp) in cases {
            let k = hyps[0].len();
            let flat: Vec<u16> = hyps
                .iter()
                .flat_map(|h| h.iter().map(|&x| x as u16))
                .collect();
            let max_ll = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let c_legacy = call(&ll, &hyps, n_slots, temp);
            let c_flat = call_flat(&ll, &flat, k, n_slots, temp);
            let (b, best_post, min_sp) =
                call_tally_flat_into(&ll, max_ll, &flat, k, n_slots, temp, &mut w, &mut sp);
            assert_eq!(c_flat.best, c_legacy.best);
            assert_eq!(
                c_flat.min_site_prob.to_bits(),
                c_legacy.min_site_prob.to_bits()
            );
            assert_eq!(
                c_flat.post.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                c_legacy
                    .post
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                c_flat
                    .site_prob
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                c_legacy
                    .site_prob
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(b, c_flat.best);
            assert_eq!(best_post.to_bits(), c_flat.post[c_flat.best].to_bits());
            assert_eq!(min_sp.to_bits(), c_flat.min_site_prob.to_bits());
        }
    }
}
