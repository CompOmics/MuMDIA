//! Native semi-supervised rescorer (docs/11_compete_rescore_fdr.md, MVP
//! `native_tda`): a Percolator/Mokapot-style linear model. Standardize features,
//! then for each cross-validation fold train a logistic regression on a positive
//! set of confident targets versus all decoys, iterating the positive-set
//! selection. Deterministic (weights start at zero, no RNG). Port features, not
//! classifiers; the model is intentionally simple and swappable.

use crate::fdr::{count_targets_at_q, target_decoy_q_split};
use rayon::prelude::*;

/// Row-major feature matrix: ONE flat allocation of `rows * n_features` values, instead of
/// a `Vec<f64>` per PSM.
///
/// The per-row form cost a 24-byte `Vec` header plus allocator overhead and a separate heap
/// block for every PSM, and building it required the whole table column-major first, so a
/// second full copy of the matrix was alive during the load. Rows are contiguous here, which
/// is also the access pattern of every consumer ([`FeatureMatrix::row`], the standardizer,
/// the sidecar writers).
pub struct FeatureMatrix {
    /// Feature values, stored f32 (4 B) and widened to f64 at every arithmetic use.
    /// A feature is a measurement, not an accumulator: f32 carries 7 significant digits,
    /// while the reductions that consume it (standardizer means/variances, the logistic
    /// gradient, the score) stay in f64 below. Halves the matrix, which is the single
    /// largest allocation of an experiment-wide rescore (33.6 GiB at 11.6M PSMs x 387
    /// features in f64; 16.8 GiB here).
    values: Vec<f32>,
    n_features: usize,
}

impl FeatureMatrix {
    /// Empty matrix of `n_features` columns, preallocated for `rows` rows.
    pub fn with_capacity(rows: usize, n_features: usize) -> FeatureMatrix {
        FeatureMatrix {
            values: Vec::with_capacity(rows.saturating_mul(n_features)),
            n_features,
        }
    }

    /// Append one value. Callers push exactly `n_features` values per row, in column order.
    /// The f64 the reader decoded is narrowed here, once.
    #[inline]
    pub fn push(&mut self, v: f64) {
        self.values.push(v as f32);
    }

    /// Append a whole row that a caller has already narrowed to f32.
    #[inline]
    pub fn push_row(&mut self, row: &[f32]) {
        self.values.extend_from_slice(row);
    }

    /// `(row, feature)` of the first non-finite value in flat row order, or `None`.
    ///
    /// Parallel because the serial form was `n_rows * n_features` `is_finite` checks on one
    /// thread over a matrix that is hundreds of gigabytes at experiment scale, for a
    /// predicate that is embarrassingly parallel. `find_first` is order-preserving: it
    /// returns the earliest matching row regardless of which worker found it, so the error
    /// a malformed table produces is the same row and the same message as before.
    pub fn find_non_finite(&self) -> Option<(usize, usize)> {
        if self.n_features == 0 {
            return None;
        }
        self.values
            .par_chunks_exact(self.n_features)
            .enumerate()
            .find_first(|(_, row)| row.iter().any(|v| !v.is_finite()))
            .map(|(row, values)| {
                let col = values
                    .iter()
                    .position(|v| !v.is_finite())
                    .expect("the row matched the predicate");
                (row, col)
            })
    }

    /// Fail loudly rather than silently mis-striding if a caller pushed a partial row.
    pub fn finish(self) -> anyhow::Result<FeatureMatrix> {
        if self.n_features > 0 && !self.values.len().is_multiple_of(self.n_features) {
            anyhow::bail!(
                "feature matrix has {} values, not a multiple of {} features",
                self.values.len(),
                self.n_features
            );
        }
        Ok(self)
    }

    /// Payload bytes of the value buffer, for the memory accounting.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.values.as_slice())
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn rows(&self) -> usize {
        self.values.len().checked_div(self.n_features).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.rows() == 0
    }

    /// Row `i` as a contiguous slice of `n_features` values.
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let a = i * self.n_features;
        &self.values[a..a + self.n_features]
    }

    /// Contiguous row-major slice for rows `lo..hi`.
    #[inline]
    pub fn row_slice(&self, lo: usize, hi: usize) -> &[f32] {
        &self.values[lo * self.n_features..hi * self.n_features]
    }

    pub fn iter_rows(&self) -> impl Iterator<Item = &[f32]> {
        self.values.chunks_exact(self.n_features.max(1))
    }
}

const CHUNK_ROWS: usize = 2048;
const WAVE_CHUNKS: usize = 256;
const SCORE_CHUNK: usize = 2048;
const STD_MIN_GUARD: f64 = 1e-9;
const FOLD_KAPPA_LIMIT: f64 = 1e3;

/// Per-column mean and inverse standard deviation fitted on a training fold.
/// Constant or non-finite columns get `inv_std[j] = 0.0`.
struct Standardizer {
    mean: Vec<f64>,
    inv_std: Vec<f64>,
    needs_centering: bool,
}

/// Fitted linear model folded into raw feature space when conditioning permits.
/// When `mean` is `Some`, scoring centers each coordinate before the dot product
/// to avoid catastrophic cancellation on high-offset, low-variance columns.
pub(crate) struct FoldModel {
    bias: f64,
    w_raw: Vec<f64>,
    mean: Option<Vec<f64>>,
}

impl FoldModel {
    fn from_std(w: &[f64], stdz: &Standardizer) -> Self {
        let d = stdz.mean.len();
        debug_assert_eq!(w.len(), d + 1);
        debug_assert_eq!(stdz.inv_std.len(), d);
        let mut w_raw = vec![0.0f64; d];
        for j in 0..d {
            w_raw[j] = w[j + 1] * stdz.inv_std[j];
        }
        if stdz.needs_centering {
            FoldModel {
                bias: w[0],
                w_raw,
                mean: Some(stdz.mean.clone()),
            }
        } else {
            let bias = w[0] - dot_f64(&w_raw, &stdz.mean);
            FoldModel {
                bias,
                w_raw,
                mean: None,
            }
        }
    }

    #[inline]
    pub(crate) fn score_row(&self, row: &[f32]) -> f64 {
        if let Some(ref m) = self.mean {
            self.bias + dot_centered_f32_f64(&self.w_raw, row, m)
        } else {
            self.bias + dot_f32_f64(&self.w_raw, row)
        }
    }
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f64; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (ax, bx) in ac.zip(bc) {
        let ax = &ax[..8];
        let bx = &bx[..8];
        for lane in 0..8 {
            acc[lane] += ax[lane] * bx[lane];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (&av, &bv) in ar.iter().zip(br.iter()) {
        s += av * bv;
    }
    s
}

#[inline]
fn dot_f32_f64(w: &[f64], x: &[f32]) -> f64 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = [0.0f64; 8];
    let wc = w.chunks_exact(8);
    let xc = x.chunks_exact(8);
    let wr = wc.remainder();
    let xr = xc.remainder();
    for (ws, xs) in wc.zip(xc) {
        let ws = &ws[..8];
        let xs = &xs[..8];
        for lane in 0..8 {
            acc[lane] += ws[lane] * xs[lane] as f64;
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (&wv, &xv) in wr.iter().zip(xr.iter()) {
        s += wv * xv as f64;
    }
    s
}

#[inline]
fn dot_centered_f32_f64(w: &[f64], x: &[f32], mean: &[f64]) -> f64 {
    debug_assert_eq!(w.len(), x.len());
    debug_assert_eq!(w.len(), mean.len());
    let mut acc = [0.0f64; 8];
    let wc = w.chunks_exact(8);
    let xc = x.chunks_exact(8);
    let mc = mean.chunks_exact(8);
    let wr = wc.remainder();
    let xr = xc.remainder();
    let mr = mc.remainder();
    for ((ws, xs), ms) in wc.zip(xc).zip(mc) {
        let ws = &ws[..8];
        let xs = &xs[..8];
        let ms = &ms[..8];
        for lane in 0..8 {
            acc[lane] += ws[lane] * (xs[lane] as f64 - ms[lane]);
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for ((&wv, &xv), &mv) in wr.iter().zip(xr.iter()).zip(mr.iter()) {
        s += wv * (xv as f64 - mv);
    }
    s
}

#[inline]
fn axpy_f32_f64(acc: &mut [f64], alpha: f64, x: &[f32]) {
    debug_assert_eq!(acc.len(), x.len());
    let mut ac = acc.chunks_exact_mut(8);
    let xc = x.chunks_exact(8);
    for (aslice, xs) in ac.by_ref().zip(xc.clone()) {
        let aslice = &mut aslice[..8];
        let xs = &xs[..8];
        for lane in 0..8 {
            aslice[lane] += alpha * xs[lane] as f64;
        }
    }
    for (av, &xv) in ac.into_remainder().iter_mut().zip(xc.remainder().iter()) {
        *av += alpha * xv as f64;
    }
}

#[inline]
fn axpy_centered_f32_f64(acc: &mut [f64], alpha: f64, x: &[f32], mean: &[f64]) {
    debug_assert_eq!(acc.len(), x.len());
    debug_assert_eq!(acc.len(), mean.len());
    let mut ac = acc.chunks_exact_mut(8);
    let xc = x.chunks_exact(8);
    let mc = mean.chunks_exact(8);
    for ((aslice, xs), ms) in ac.by_ref().zip(xc.clone()).zip(mc.clone()) {
        let aslice = &mut aslice[..8];
        let xs = &xs[..8];
        let ms = &ms[..8];
        for lane in 0..8 {
            aslice[lane] += alpha * (xs[lane] as f64 - ms[lane]);
        }
    }
    for ((av, &xv), &mv) in ac
        .into_remainder()
        .iter_mut()
        .zip(xc.remainder().iter())
        .zip(mc.remainder().iter())
    {
        *av += alpha * (xv as f64 - mv);
    }
}

/// Fixed-chunk single-pass Chan standardizer. Partitions `0..n_rows` into chunks of
/// `CHUNK_ROWS` grouped into waves of `WAVE_CHUNKS`, computes per-chunk `(mean, m2)` in
/// two L2/L3-hot passes, and merges slots in strict ascending chunk order so results are
/// bit-identical across all thread counts.
fn fit_standardizer_by<'a>(
    d: usize,
    n_rows: usize,
    row_at: &(impl Fn(usize) -> &'a [f32] + Sync),
) -> Standardizer {
    if d == 0 || n_rows == 0 {
        return Standardizer {
            mean: vec![0.0; d],
            inv_std: vec![0.0; d],
            needs_centering: false,
        };
    }
    let slot_stride = (2 * d).next_multiple_of(8);
    let n_chunks = n_rows.div_ceil(CHUNK_ROWS);
    let wave_cap = n_chunks.min(WAVE_CHUNKS);
    let mut wave_buf = vec![0.0f64; wave_cap * slot_stride];

    let mut mean = vec![0.0f64; d];
    let mut m2 = vec![0.0f64; d];
    let mut n_acc = 0usize;

    let mut c_base = 0usize;
    while c_base < n_chunks {
        let wave_len = (n_chunks - c_base).min(WAVE_CHUNKS);
        let active = &mut wave_buf[..wave_len * slot_stride];
        let process_slot = |wc: usize, slot: &mut [f64]| {
            let c_idx = c_base + wc;
            let lo = c_idx * CHUNK_ROWS;
            let hi = (lo + CHUNK_ROWS).min(n_rows);
            let n_c = (hi - lo) as f64;
            let (mu_c, m2_c) = slot[..2 * d].split_at_mut(d);
            mu_c.fill(0.0);
            m2_c.fill(0.0);
            for r in lo..hi {
                let row = &row_at(r)[..d];
                for (m, &x) in mu_c.iter_mut().zip(row.iter()) {
                    *m += x as f64;
                }
            }
            for m in mu_c.iter_mut() {
                *m /= n_c;
            }
            for r in lo..hi {
                let row = &row_at(r)[..d];
                for ((s, &x), &m) in m2_c.iter_mut().zip(row.iter()).zip(mu_c.iter()) {
                    let delta = x as f64 - m;
                    *s += delta * delta;
                }
            }
        };
        if wave_len == 1 {
            process_slot(0, active);
        } else {
            active
                .par_chunks_mut(slot_stride)
                .enumerate()
                .for_each(|(wc, slot)| process_slot(wc, slot));
        }
        for wc in 0..wave_len {
            let c_idx = c_base + wc;
            let lo = c_idx * CHUNK_ROWS;
            let hi = (lo + CHUNK_ROWS).min(n_rows);
            let n_c = hi - lo;
            let slot = &active[wc * slot_stride..wc * slot_stride + 2 * d];
            let (mu_c, m2_c) = slot.split_at(d);
            if n_acc == 0 {
                mean.copy_from_slice(mu_c);
                m2.copy_from_slice(m2_c);
                n_acc = n_c;
            } else {
                let n_new = n_acc + n_c;
                let frac_b = n_c as f64 / n_new as f64;
                let weight = n_acc as f64 * frac_b;
                for j in 0..d {
                    let delta = mu_c[j] - mean[j];
                    mean[j] += delta * frac_b;
                    m2[j] += m2_c[j] + delta * delta * weight;
                }
                n_acc = n_new;
            }
        }
        c_base += wave_len;
    }

    let n_f = n_rows as f64;
    let mut inv_std = vec![0.0f64; d];
    let mut needs_centering = false;
    for j in 0..d {
        let std_raw = (m2[j] / n_f).sqrt();
        if std_raw.is_finite() && std_raw >= STD_MIN_GUARD {
            let inv = 1.0 / std_raw;
            inv_std[j] = inv;
            if mean[j].abs() * inv > FOLD_KAPPA_LIMIT {
                needs_centering = true;
            }
        }
    }
    Standardizer {
        mean,
        inv_std,
        needs_centering,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LbfgsConfig {
    pub(crate) l2: f64,
    pub(crate) m: usize,
    pub(crate) max_iters: usize,
    pub(crate) gtol: f64,
    pub(crate) ftol: f64,
    pub(crate) c1: f64,
    pub(crate) max_ls: usize,
}

impl LbfgsConfig {
    pub(crate) const PERCOLATOR: LbfgsConfig = LbfgsConfig {
        l2: 1e-3,
        m: 8,
        max_iters: 60,
        gtol: 1e-6,
        ftol: 1e-12,
        c1: 1e-4,
        max_ls: 20,
    };

    /// `search_seed.rescore`: about one positive per hundred decoys, a few features. The
    /// prefilter's penalty is relative to the mean loss, and at that imbalance it shrinks the
    /// weights until the ranking is lost.
    pub(crate) const SEED_RESCORE: LbfgsConfig = LbfgsConfig {
        l2: 1e-5,
        max_iters: 100,
        ..LbfgsConfig::PREFILTER
    };

    pub(crate) const PREFILTER: LbfgsConfig = LbfgsConfig {
        l2: 1e-3,
        m: 8,
        max_iters: 40,
        gtol: 1e-6,
        ftol: 1e-12,
        c1: 1e-4,
        max_ls: 20,
    };
}

/// Reusable scratch buffers for L-BFGS logistic regression, hoisted outside fold and
/// `num_iter` loops so steady-state iterations perform zero heap allocations.
pub(crate) struct LbfgsWorkspace {
    d: usize,
    m: usize,
    slot_stride: usize,
    s_hist: Vec<f64>,
    y_hist: Vec<f64>,
    rho: Vec<f64>,
    sy: Vec<f64>,
    yy: Vec<f64>,
    alpha_buf: Vec<f64>,
    ring_head: usize,
    ring_len: usize,
    g: Vec<f64>,
    g_trial: Vec<f64>,
    w_trial: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    s_cur: Vec<f64>,
    y_cur: Vec<f64>,
    w_raw: Vec<f64>,
    g_acc: Vec<f64>,
    wave_scratch: Vec<f64>,
}

impl LbfgsWorkspace {
    pub(crate) fn new(d: usize) -> Self {
        let m = LbfgsConfig::PERCOLATOR.m;
        let dim = d + 1;
        LbfgsWorkspace {
            d,
            m,
            slot_stride: (d + 2).next_multiple_of(8),
            s_hist: vec![0.0; m * dim],
            y_hist: vec![0.0; m * dim],
            rho: vec![0.0; m],
            sy: vec![0.0; m],
            yy: vec![0.0; m],
            alpha_buf: vec![0.0; m],
            ring_head: 0,
            ring_len: 0,
            g: vec![0.0; dim],
            g_trial: vec![0.0; dim],
            w_trial: vec![0.0; dim],
            p: vec![0.0; dim],
            q: vec![0.0; dim],
            s_cur: vec![0.0; dim],
            y_cur: vec![0.0; dim],
            w_raw: vec![0.0; d],
            g_acc: vec![0.0; d],
            wave_scratch: Vec::new(),
        }
    }

    fn clear_history(&mut self) {
        self.ring_head = 0;
        self.ring_len = 0;
    }

    fn ensure_history_cap(&mut self, m: usize) {
        let dim = self.d + 1;
        if self.m != m {
            self.m = m;
            self.s_hist.resize(m * dim, 0.0);
            self.y_hist.resize(m * dim, 0.0);
            self.rho.resize(m, 0.0);
            self.sy.resize(m, 0.0);
            self.yy.resize(m, 0.0);
            self.alpha_buf.resize(m, 0.0);
        }
        self.clear_history();
    }
}

#[inline]
fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, &x| m.max(x.abs()))
}

#[inline]
fn set_steepest_descent(g: &[f64], p: &mut [f64]) {
    let gn = dot_f64(g, g).sqrt();
    let scale = 1.0 / gn.max(1.0);
    for (pj, &gj) in p.iter_mut().zip(g.iter()) {
        *pj = -scale * gj;
    }
}

/// Fused single-pass objective and gradient evaluation over `sel_idx` in raw f32 space.
/// Uses folded weights when `!stdz.needs_centering` and centered arithmetic otherwise.
/// Deterministic across all thread counts via fixed chunking and ascending wave reduction.
#[allow(clippy::too_many_arguments)]
fn eval_obj_grad<'a>(
    w: &[f64],
    stdz: &Standardizer,
    sel_idx: &[u32],
    sel_y: &[f64],
    row_at: &(impl Fn(usize) -> &'a [f32] + Sync),
    l2: f64,
    w_raw: &mut [f64],
    g_acc: &mut [f64],
    wave_scratch: &mut Vec<f64>,
    slot_stride: usize,
    grad_out: &mut [f64],
) -> f64 {
    let d = stdz.mean.len();
    let n_rows = sel_idx.len();
    let m = n_rows as f64;
    for j in 0..d {
        w_raw[j] = w[j + 1] * stdz.inv_std[j];
    }
    let b_raw = if stdz.needs_centering {
        w[0]
    } else {
        w[0] - dot_f64(w_raw, &stdz.mean)
    };
    let w_raw_ref: &[f64] = w_raw;
    let eval_chunk =
        |lo: usize, hi: usize, loss_out: &mut f64, g0_out: &mut f64, g_out: &mut [f64]| {
            let mut loss_sum = 0.0f64;
            let mut g0_sum = 0.0f64;
            g_out.fill(0.0);
            if stdz.needs_centering {
                let mean = &stdz.mean;
                for r in lo..hi {
                    let row = &row_at(sel_idx[r] as usize)[..d];
                    let yi = sel_y[r];
                    let z = b_raw + dot_centered_f32_f64(w_raw_ref, row, mean);
                    let (err, loss) = if z >= 0.0 {
                        let t = (-z).exp();
                        let p = 1.0 / (1.0 + t);
                        (p - yi, (1.0 - yi) * z + t.ln_1p())
                    } else {
                        let t = z.exp();
                        let p = t / (1.0 + t);
                        (p - yi, t.ln_1p() - yi * z)
                    };
                    loss_sum += loss;
                    g0_sum += err;
                    axpy_centered_f32_f64(g_out, err, row, mean);
                }
            } else {
                for r in lo..hi {
                    let row = &row_at(sel_idx[r] as usize)[..d];
                    let yi = sel_y[r];
                    let z = b_raw + dot_f32_f64(w_raw_ref, row);
                    let (err, loss) = if z >= 0.0 {
                        let t = (-z).exp();
                        let p = 1.0 / (1.0 + t);
                        (p - yi, (1.0 - yi) * z + t.ln_1p())
                    } else {
                        let t = z.exp();
                        let p = t / (1.0 + t);
                        (p - yi, t.ln_1p() - yi * z)
                    };
                    loss_sum += loss;
                    g0_sum += err;
                    axpy_f32_f64(g_out, err, row);
                }
            }
            *loss_out = loss_sum;
            *g0_out = g0_sum;
        };

    let n_chunks = n_rows.div_ceil(CHUNK_ROWS);
    let mut total_loss = 0.0f64;
    let mut g0_sum = 0.0f64;
    if n_chunks == 1 {
        eval_chunk(0, n_rows, &mut total_loss, &mut g0_sum, g_acc);
    } else {
        let wave_cap = n_chunks.min(WAVE_CHUNKS);
        let needed = wave_cap * slot_stride;
        if wave_scratch.len() < needed {
            wave_scratch.resize(needed, 0.0);
        }
        g_acc.fill(0.0);
        let mut c_base = 0usize;
        while c_base < n_chunks {
            let wave_len = (n_chunks - c_base).min(WAVE_CHUNKS);
            let active = &mut wave_scratch[..wave_len * slot_stride];
            if wave_len == 1 {
                let lo = c_base * CHUNK_ROWS;
                let hi = (lo + CHUNK_ROWS).min(n_rows);
                let (loss_slot, rest) = active[..2 + d].split_at_mut(1);
                let (g0_slot, g_slot) = rest.split_at_mut(1);
                eval_chunk(lo, hi, &mut loss_slot[0], &mut g0_slot[0], g_slot);
            } else {
                active
                    .par_chunks_mut(slot_stride)
                    .enumerate()
                    .for_each(|(wc, slot)| {
                        let lo = (c_base + wc) * CHUNK_ROWS;
                        let hi = (lo + CHUNK_ROWS).min(n_rows);
                        let (loss_slot, rest) = slot[..2 + d].split_at_mut(1);
                        let (g0_slot, g_slot) = rest.split_at_mut(1);
                        eval_chunk(lo, hi, &mut loss_slot[0], &mut g0_slot[0], g_slot);
                    });
            }
            for wc in 0..wave_len {
                let slot = &active[wc * slot_stride..wc * slot_stride + 2 + d];
                total_loss += slot[0];
                g0_sum += slot[1];
                for (ga, &gs) in g_acc.iter_mut().zip(&slot[2..]) {
                    *ga += gs;
                }
            }
            c_base += wave_len;
        }
    }

    let mut l2_sq = 0.0f64;
    grad_out[0] = g0_sum / m;
    if stdz.needs_centering {
        for j in 0..d {
            let inv = stdz.inv_std[j];
            if inv == 0.0 {
                grad_out[j + 1] = 0.0;
            } else {
                let wj = w[j + 1];
                l2_sq += wj * wj;
                grad_out[j + 1] = g_acc[j] * inv / m + l2 * wj;
            }
        }
    } else {
        for j in 0..d {
            let inv = stdz.inv_std[j];
            if inv == 0.0 {
                grad_out[j + 1] = 0.0;
            } else {
                let wj = w[j + 1];
                l2_sq += wj * wj;
                grad_out[j + 1] = (g_acc[j] - stdz.mean[j] * g0_sum) * inv / m + l2 * wj;
            }
        }
    }
    total_loss / m + 0.5 * l2 * l2_sq
}

/// L-BFGS logistic regression with Armijo backtracking and L2 regularisation on feature
/// weights (`w[0]` is unregularised bias). Operates directly on raw f32 rows via `row_at`
/// with zero standardised matrix copy. Returns the number of accepted iterations.
#[allow(clippy::too_many_arguments)]
fn logreg_fit_lbfgs_by<'a>(
    w: &mut [f64],
    stdz: &Standardizer,
    sel_idx: &[u32],
    sel_y: &[f64],
    row_at: &(impl Fn(usize) -> &'a [f32] + Sync),
    cfg: &LbfgsConfig,
    ws: &mut LbfgsWorkspace,
) -> usize {
    let d = stdz.mean.len();
    assert_eq!(
        sel_idx.len(),
        sel_y.len(),
        "logreg_fit_lbfgs: {} rows against {} labels",
        sel_idx.len(),
        sel_y.len()
    );
    assert_eq!(
        w.len(),
        d + 1,
        "logreg_fit_lbfgs: {} weights against {} features + bias",
        w.len(),
        d
    );
    assert_eq!(
        stdz.inv_std.len(),
        d,
        "logreg_fit_lbfgs: inv_std width mismatch"
    );
    assert_eq!(ws.d, d, "logreg_fit_lbfgs: workspace width mismatch");

    if sel_idx.is_empty() {
        w.fill(0.0);
        return 0;
    }
    if cfg.max_iters == 0 {
        return 0;
    }
    let m = sel_idx.len();
    let n_pos = sel_y.iter().filter(|&&yi| yi > 0.5).count();
    if n_pos == 0 || n_pos == m {
        w.fill(0.0);
        w[0] = if n_pos == 0 { -20.0 } else { 20.0 };
        return 0;
    }
    if d == 0 {
        w[0] = (n_pos as f64 / (m - n_pos) as f64).ln();
        return 0;
    }
    for j in 0..d {
        if stdz.inv_std[j] == 0.0 {
            w[j + 1] = 0.0;
        }
    }
    let m_hist = cfg.m;
    ws.ensure_history_cap(m_hist);
    let dim = d + 1;

    let mut f = eval_obj_grad(
        w,
        stdz,
        sel_idx,
        sel_y,
        row_at,
        cfg.l2,
        &mut ws.w_raw,
        &mut ws.g_acc,
        &mut ws.wave_scratch,
        ws.slot_stride,
        &mut ws.g,
    );
    let w_nonzero = w.iter().any(|&v| v != 0.0);
    let g_all_finite = ws.g.iter().all(|v| v.is_finite());
    if !f.is_finite() || !g_all_finite || (w_nonzero && f > std::f64::consts::LN_2) {
        w.fill(0.0);
        f = eval_obj_grad(
            w,
            stdz,
            sel_idx,
            sel_y,
            row_at,
            cfg.l2,
            &mut ws.w_raw,
            &mut ws.g_acc,
            &mut ws.wave_scratch,
            ws.slot_stride,
            &mut ws.g,
        );
    }
    if !f.is_finite() || !ws.g.iter().all(|v| v.is_finite()) {
        w.fill(0.0);
        return 0;
    }

    let mut iters_done = 0usize;
    for _ in 0..cfg.max_iters {
        if norm_inf(&ws.g) <= cfg.gtol {
            break;
        }
        if ws.ring_len == 0 || m_hist == 0 {
            set_steepest_descent(&ws.g, &mut ws.p);
        } else {
            ws.q.copy_from_slice(&ws.g);
            for k in 0..ws.ring_len {
                let slot = (ws.ring_head + m_hist - 1 - k) % m_hist;
                let off = slot * dim;
                let s_k = &ws.s_hist[off..off + dim];
                let y_k = &ws.y_hist[off..off + dim];
                let a = ws.rho[slot] * dot_f64(s_k, &ws.q);
                ws.alpha_buf[k] = a;
                for (q, &y) in ws.q.iter_mut().zip(y_k.iter()) {
                    *q -= a * y;
                }
            }
            let last = (ws.ring_head + m_hist - 1) % m_hist;
            let gamma = (ws.sy[last] / ws.yy[last]).clamp(1e-12, 1e12);
            for (p, &q) in ws.p.iter_mut().zip(ws.q.iter()) {
                *p = gamma * q;
            }
            for k in (0..ws.ring_len).rev() {
                let slot = (ws.ring_head + m_hist - 1 - k) % m_hist;
                let off = slot * dim;
                let s_k = &ws.s_hist[off..off + dim];
                let y_k = &ws.y_hist[off..off + dim];
                let beta = ws.rho[slot] * dot_f64(y_k, &ws.p);
                let diff = ws.alpha_buf[k] - beta;
                for (p, &s) in ws.p.iter_mut().zip(s_k.iter()) {
                    *p += s * diff;
                }
            }
            for p in &mut ws.p {
                *p = -*p;
            }
        }

        let mut dg = dot_f64(&ws.g, &ws.p);
        if !dg.is_finite() || dg >= 0.0 {
            ws.clear_history();
            set_steepest_descent(&ws.g, &mut ws.p);
            dg = dot_f64(&ws.g, &ws.p);
            if !dg.is_finite() || dg >= 0.0 {
                break;
            }
        }

        let mut restarted = ws.ring_len == 0;
        let (mut accepted, mut f_trial) = (false, f);
        loop {
            let mut alpha = 1.0f64;
            for _ in 0..cfg.max_ls {
                for ((wt, &wv), &pv) in ws.w_trial.iter_mut().zip(w.iter()).zip(ws.p.iter()) {
                    *wt = wv + alpha * pv;
                }
                for (wt, &inv) in ws.w_trial[1..].iter_mut().zip(stdz.inv_std.iter()) {
                    if inv == 0.0 {
                        *wt = 0.0;
                    }
                }
                let ft = eval_obj_grad(
                    &ws.w_trial,
                    stdz,
                    sel_idx,
                    sel_y,
                    row_at,
                    cfg.l2,
                    &mut ws.w_raw,
                    &mut ws.g_acc,
                    &mut ws.wave_scratch,
                    ws.slot_stride,
                    &mut ws.g_trial,
                );
                let g_trial_finite = ws.g_trial.iter().all(|v| v.is_finite());
                if ft.is_finite() && g_trial_finite && ft <= f + cfg.c1 * alpha * dg {
                    f_trial = ft;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if accepted || restarted {
                break;
            }
            restarted = true;
            ws.clear_history();
            set_steepest_descent(&ws.g, &mut ws.p);
            dg = dot_f64(&ws.g, &ws.p);
            if !dg.is_finite() || dg >= 0.0 {
                break;
            }
        }
        if !accepted {
            break;
        }

        for (sc, (&wt, &wv)) in ws.s_cur.iter_mut().zip(ws.w_trial.iter().zip(w.iter())) {
            *sc = wt - wv;
        }
        for (yc, (&gt, &gv)) in ws.y_cur.iter_mut().zip(ws.g_trial.iter().zip(ws.g.iter())) {
            *yc = gt - gv;
        }
        w.copy_from_slice(&ws.w_trial);
        ws.g.copy_from_slice(&ws.g_trial);
        let f_prev = f;
        f = f_trial;
        iters_done += 1;

        let rel_df = (f_prev - f) / f_prev.abs().max(1.0);
        if rel_df >= 0.0 && rel_df <= cfg.ftol && norm_inf(&ws.g) <= 1e-3 {
            break;
        }
        if m_hist > 0 {
            let sy = dot_f64(&ws.s_cur, &ws.y_cur);
            let yy = dot_f64(&ws.y_cur, &ws.y_cur);
            let ss = dot_f64(&ws.s_cur, &ws.s_cur);
            if sy.is_finite()
                && yy.is_finite()
                && ss.is_finite()
                && sy > 1e-30
                && yy > 1e-30
                && sy > 1e-12 * ss.sqrt() * yy.sqrt()
            {
                let slot = ws.ring_head;
                let off = slot * dim;
                ws.s_hist[off..off + dim].copy_from_slice(&ws.s_cur);
                ws.y_hist[off..off + dim].copy_from_slice(&ws.y_cur);
                ws.sy[slot] = sy;
                ws.yy[slot] = yy;
                ws.rho[slot] = 1.0 / sy;
                ws.ring_head = (slot + 1) % m_hist;
                if ws.ring_len < m_hist {
                    ws.ring_len += 1;
                }
            }
        }
    }
    iters_done
}

/// The splitmix64 finaliser: a bijection on u64 that spreads keys sharing a factor.
fn mix_fold_key(k: u64) -> u64 {
    let mut z = k.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The cross-validation fold of each PSM from its fold key (the base peptide, which a target
/// and its paired decoy share): `key % folds` while that gives every fold at least half its
/// share of the PSMs, and otherwise `mix(key) % folds`. A library whose keys share a factor
/// with `folds` left folds empty under the plain modulo: every `base_peptide_id` of an
/// imported HYE library was even, so two folds put every PSM in fold 0 and four used only
/// two. The mix keeps a key's PSMs together and the plain modulo leaves every other
/// library's folds, and so its scores, as they were. `nn_rescore_worker.py` applies the same
/// rule.
pub fn fold_assignment(keys: &[u32], folds: usize) -> Vec<u32> {
    let folds = folds.max(1);
    let mut counts = vec![0usize; folds];
    for &k in keys {
        counts[k as usize % folds] += 1;
    }
    let balanced = counts.iter().all(|&c| c * 2 * folds >= keys.len());
    if balanced {
        return keys.iter().map(|&k| (k as usize % folds) as u32).collect();
    }
    tracing::warn!(
        folds,
        psms = keys.len(),
        "rescore: the fold keys modulo the fold count leave a fold under half its share; \
         folding on a mix of the keys instead"
    );
    keys.iter()
        .map(|&k| (mix_fold_key(k as u64) % folds as u64) as u32)
        .collect()
}

pub struct RescoreInput<'a> {
    pub features: &'a FeatureMatrix,
    pub is_decoy: &'a [bool],
    /// Cross-validation fold key. Use base_peptide_id so every charge/mod variant
    /// of a peptide lands in the same fold (no peptide leaks train<->test).
    pub fold_key: &'a [u32],
    pub init_score: &'a [f64],
    pub folds: usize,
    pub num_iter: usize,
    pub train_fdr: f64,
}

/// Run the semi-supervised rescorer, returning a discriminant score per PSM.
pub fn percolator_lite(inp: RescoreInput) -> Vec<f64> {
    let n = inp.features.rows();
    if n == 0 {
        return Vec::new();
    }
    // Every per-PSM bookkeeping vector below is u32-indexed; `fdr.rs` already asserts the
    // same bound for the q kernels this calls into.
    assert!(
        n <= u32::MAX as usize,
        "percolator_lite: {n} rows exceeds the u32 row index"
    );
    // The four per-PSM columns must all be `n` long. This used to be enforced by accident:
    // the fold loop was `(0..n).filter(|&i| fold_of[i] != test_fold)`, which panicked on a
    // short `fold_key`. Driving the loop off `fold_of` instead would have turned that into
    // something worse than a crash -- the trailing PSMs would be assigned to no fold, never
    // scored, and silently returned at their unrescored `init_score`, from where they enter
    // the q population as if they had been rescored. `is_decoy` and `init_score` are checked
    // for the same reason: both are indexed by matrix row below, and `final_score` is sized
    // from `init_score`. No caller is short today (`native_scores` builds all four from the
    // same table), but a sub-batched caller easily could be.
    assert_eq!(
        inp.fold_key.len(),
        n,
        "percolator_lite: {} fold keys against {n} matrix rows",
        inp.fold_key.len()
    );
    assert_eq!(
        inp.is_decoy.len(),
        n,
        "percolator_lite: {} decoy labels against {n} matrix rows",
        inp.is_decoy.len()
    );
    assert_eq!(
        inp.init_score.len(),
        n,
        "percolator_lite: {} initial scores against {n} matrix rows",
        inp.init_score.len()
    );
    let folds = inp.folds.max(1);
    let d = inp.features.n_features();

    // Fold assignment by fold_key (base peptide): all charge/mod variants of a
    // peptide share a fold, so none leaks between train and test ([`fold_assignment`]).
    // The value is below `folds`, so u32 stores it and the vector is 4 bytes per PSM.
    let fold_of: Vec<u32> = fold_assignment(inp.fold_key, folds);

    // Folds run ONE AT A TIME and operate directly in raw f32 feature space via L-BFGS with
    // zero standardised `xtr` matrix copy: peak engine-side feature RAM is 1.0x the loaded
    // `FeatureMatrix`, independent of `folds`. Scratch buffers (`train_idx`, `train_scores`,
    // `train_decoy`, `sel_idx`, `sel_y`, `ws`, `w`) are hoisted outside the fold and
    // `num_iter` loops so steady-state iterations allocate nothing.
    let mut fold_counts = vec![0usize; folds];
    for &f in &fold_of {
        fold_counts[f as usize] += 1;
    }
    let max_train = fold_counts.iter().map(|&c| n - c).max().unwrap_or(0);
    let mut train_idx: Vec<u32> = Vec::with_capacity(max_train);
    let mut train_scores: Vec<f64> = Vec::with_capacity(max_train);
    let mut train_decoy: Vec<bool> = Vec::with_capacity(max_train);
    let mut sel_idx: Vec<u32> = Vec::with_capacity(max_train);
    let mut sel_y: Vec<f64> = Vec::with_capacity(max_train);
    let mut ws = LbfgsWorkspace::new(d);
    let mut w = vec![0.0f64; d + 1];
    let mut models: Vec<Option<FoldModel>> = (0..folds).map(|_| None).collect();
    let mut q_scratch = crate::fdr::QScratch::default();
    let row_at = |i: usize| -> &[f32] { inp.features.row(i) };
    let n_iter = inp.num_iter.max(1);

    for test_fold in 0..folds {
        if fold_counts[test_fold] == 0 || fold_counts[test_fold] == n {
            continue;
        }
        train_idx.clear();
        train_scores.clear();
        train_decoy.clear();
        for (i, &f) in fold_of.iter().enumerate() {
            if f as usize != test_fold {
                train_idx.push(i as u32);
                train_scores.push(inp.init_score[i]);
                train_decoy.push(inp.is_decoy[i]);
            }
        }
        let stdz = fit_standardizer_by(d, train_idx.len(), &|k| row_at(train_idx[k] as usize));
        w.fill(0.0);
        for iter in 0..n_iter {
            let q = crate::fdr::target_decoy_q_into(&train_scores, &train_decoy, &mut q_scratch);
            // Positive set: confident targets; negatives: all decoys.
            sel_idx.clear();
            sel_y.clear();
            let mut n_pos = 0usize;
            for (k, &decoy) in train_decoy.iter().enumerate() {
                if decoy {
                    sel_idx.push(train_idx[k]);
                    sel_y.push(0.0);
                } else if q[k] <= inp.train_fdr {
                    sel_idx.push(train_idx[k]);
                    sel_y.push(1.0);
                    n_pos += 1;
                }
            }
            drop(q);
            // Fallback: if too few confident targets, take the top-scoring half.
            // Build `top` and walk in ascending index order so `sel_idx` stays sorted
            // for sequential DRAM streaming.
            if n_pos < 10 {
                let mut order: Vec<u32> = (0..train_idx.len() as u32).collect();
                order.sort_by(|&a, &b| {
                    crate::stats::cmp_desc_nan_last_f64(
                        train_scores[a as usize],
                        train_scores[b as usize],
                    )
                    .then(a.cmp(&b))
                });
                let take = (train_idx.len() / 2).max(1);
                let mut top = vec![false; train_idx.len()];
                for &k in order.iter().take(take) {
                    top[k as usize] = true;
                }
                drop(order);
                sel_idx.clear();
                sel_y.clear();
                for (k, &decoy) in train_decoy.iter().enumerate() {
                    if decoy {
                        sel_idx.push(train_idx[k]);
                        sel_y.push(0.0);
                    } else if top[k] {
                        sel_idx.push(train_idx[k]);
                        sel_y.push(1.0);
                    }
                }
            }
            logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws,
            );
            let model = FoldModel::from_std(&w, &stdz);
            if iter + 1 < n_iter {
                train_scores
                    .par_iter_mut()
                    .zip(train_idx.par_iter())
                    .for_each(|(s, &i)| *s = model.score_row(row_at(i as usize)));
            } else {
                models[test_fold] = Some(model);
            }
        }
    }
    drop(train_idx);
    drop(train_scores);
    drop(train_decoy);
    drop(sel_idx);
    drop(sel_y);
    drop(ws);
    drop(w);
    // Score all `n` rows in one sequential pass; folds with no fitted model keep `init_score`.
    let mut final_score = inp.init_score.to_vec();
    final_score
        .par_chunks_mut(SCORE_CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            let lo = c * SCORE_CHUNK;
            for (dr, slot) in chunk.iter_mut().enumerate() {
                let i = lo + dr;
                if let Some(ref model) = models[fold_of[i] as usize] {
                    *slot = model.score_row(row_at(i));
                }
            }
        });
    final_score
}

/// The input of [`prefilter_scores`].
pub struct PrefilterInput<'a> {
    /// A few feature columns of every PSM.
    pub features: &'a FeatureMatrix,
    pub is_decoy: &'a [bool],
    /// The fold key the rescore uses (the base peptide), so a peptide's PSMs share a fold.
    pub fold_key: &'a [u32],
    /// The starting score of the positive-set selection (`prelim_score`).
    pub init_score: &'a [f64],
    /// A second starting score (`log_seed_hyperscore`), read only when a fold cannot be fitted
    /// from `init_score` on its stride sample.
    pub fallback_init: Option<&'a [f64]>,
    pub folds: usize,
    /// At most this many training rows per fold, taken by a fixed stride.
    pub max_train_rows: usize,
    /// Positive-set iterations.
    pub num_iter: usize,
    pub train_fdr: f64,
}

/// An out-of-fold linear score per PSM, for dropping the weakest PSMs before the rescore
/// (`rescore.prefilter_keep_decoys`).
///
/// The semi-supervised fit of [`percolator_lite`] on a budget: for each fold, the training
/// rows are every `stride`-th row outside the fold (`max_train_rows` at most), the model is
/// a logistic regression of the targets at `train_fdr` against the decoys of that sample,
/// refitted `num_iter` times on its own scores, and each PSM is scored only by the model of
/// the fold it is held out of. No PSM's score depends on its own label, which is what keeps
/// a cut on it label-blind for the PSMs it scores. `None` when a fold found fewer than 10
/// targets to fit on even at a q of 0.1, or when every PSM is in one fold and none is left
/// outside it to fit on, so there is no model to cut by.
pub fn prefilter_scores(inp: PrefilterInput) -> Option<Vec<f64>> {
    prefilter_scores_with(inp, &LbfgsConfig::PREFILTER)
}

/// [`prefilter_scores`] under another optimiser configuration (`search_seed.rescore`).
pub(crate) fn prefilter_scores_with(inp: PrefilterInput, lbfgs: &LbfgsConfig) -> Option<Vec<f64>> {
    let n = inp.features.rows();
    if n == 0 {
        return Some(Vec::new());
    }
    assert!(
        n <= u32::MAX as usize,
        "prefilter_scores: {n} rows exceeds the u32 row index"
    );
    assert_eq!(inp.fold_key.len(), n, "prefilter_scores: fold keys");
    assert_eq!(inp.is_decoy.len(), n, "prefilter_scores: decoy labels");
    assert_eq!(inp.init_score.len(), n, "prefilter_scores: initial scores");
    if let Some(alt) = inp.fallback_init {
        assert_eq!(alt.len(), n, "prefilter_scores: fallback scores");
    }
    let folds = inp.folds.max(2);
    let fold_of = fold_assignment(inp.fold_key, folds);
    let d = inp.features.n_features();
    let mut ws = LbfgsWorkspace::new(d);
    let mut fold_counts = vec![0usize; folds];
    for &f in &fold_of {
        fold_counts[f as usize] += 1;
    }
    let mut models: Vec<FoldModel> = Vec::with_capacity(folds);
    for test_fold in 0..folds as u32 {
        let n_outside = n - fold_counts[test_fold as usize];
        if n_outside == 0 {
            // Every PSM is in this fold (one fold key in the whole pool), so nothing can
            // score it out of fold. Skipping the fold left its rows at -inf, and the cut
            // then read "no model" as "the weakest PSMs".
            return None;
        }
        let stride = n_outside.div_ceil(inp.max_train_rows.max(1)).max(1);
        let mut train_idx: Vec<u32> = Vec::with_capacity(n_outside.div_ceil(stride));
        let mut out_pos = 0usize;
        for (i, &f) in fold_of.iter().enumerate() {
            if f == test_fold {
                continue;
            }
            if out_pos.is_multiple_of(stride) {
                train_idx.push(i as u32);
            }
            out_pos += 1;
        }
        // A pool whose confident targets are rare (a single-cell plate) can leave the stride
        // sample with fewer than 10 targets at any level, because q's +1 needs 10 targets
        // above the first decoy. The fold then starts from whichever of the two starting
        // scores passes more targets at the loosest level over all the rows outside the fold,
        // and its sample also keeps every one of those targets; a pool whose stride sample
        // fits keeps exactly the model it had.
        let model = {
            let row_at = |k: usize| inp.features.row(train_idx[k] as usize);
            fit_prefilter_fold_by(
                d,
                train_idx.len(),
                &row_at,
                |k| inp.is_decoy[train_idx[k] as usize],
                |k| inp.init_score[train_idx[k] as usize],
                inp.train_fdr,
                inp.num_iter,
                lbfgs,
                &mut ws,
            )
        };
        let model = match model {
            Some(m) => m,
            None => {
                let (start, enriched) = prefilter_confident_targets(
                    inp.init_score,
                    inp.fallback_init,
                    inp.is_decoy,
                    &fold_of,
                    test_fold,
                    n_outside,
                    train_idx,
                    stride,
                )?;
                let init = if start == "log_seed_hyperscore" {
                    inp.fallback_init.expect("fallback selected")
                } else {
                    inp.init_score
                };
                let row_at = |k: usize| inp.features.row(enriched[k] as usize);
                fit_prefilter_fold_by(
                    d,
                    enriched.len(),
                    &row_at,
                    |k| inp.is_decoy[enriched[k] as usize],
                    |k| init[enriched[k] as usize],
                    inp.train_fdr,
                    inp.num_iter,
                    lbfgs,
                    &mut ws,
                )?
            }
        };
        models.push(model);
    }
    drop(ws);
    let mut out = vec![f64::NEG_INFINITY; n];
    out.par_chunks_mut(SCORE_CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            let lo = c * SCORE_CHUNK;
            for (dr, slot) in chunk.iter_mut().enumerate() {
                let i = lo + dr;
                *slot = models[fold_of[i] as usize].score_row(inp.features.row(i));
            }
        });
    Some(out)
}

/// The loosest level at which [`prefilter_scores`] still takes its positive set.
const PREFILTER_LOOSEST_FDR: f64 = 0.1;

/// One fold's prefilter model, fitted directly on raw f32 rows returned by `row_at` (zero
/// standardised `xtr` copy) using warm-started L-BFGS (`LbfgsConfig::PREFILTER`). Returns
/// `None` when the rows hold fewer than 10 targets at every level up to
/// [`PREFILTER_LOOSEST_FDR`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_prefilter_fold_by<'a>(
    d: usize,
    train_len: usize,
    row_at: &(impl Fn(usize) -> &'a [f32] + Sync),
    decoy_at: impl Fn(usize) -> bool,
    init_at: impl Fn(usize) -> f64,
    train_fdr: f64,
    num_iter: usize,
    lbfgs: &LbfgsConfig,
    ws: &mut LbfgsWorkspace,
) -> Option<FoldModel> {
    debug_assert!(train_len <= u32::MAX as usize);
    let stdz = fit_standardizer_by(d, train_len, row_at);
    let decoy: Vec<bool> = (0..train_len).map(decoy_at).collect();
    let mut scores: Vec<f64> = (0..train_len).map(init_at).collect();
    // A pool that is mostly noise (diaPASEF under the relaxed extract rules) can leave the
    // initial score without 10 targets at `train_fdr`. Percolator's start then: the one
    // column, in either direction, that passes the most targets.
    if confident_targets(&scores, &decoy, train_fdr) < 10 {
        if let Some(s) = best_single_column_by(d, row_at, &stdz.inv_std, &decoy, train_fdr) {
            scores = s;
        }
    }
    let n_iter = num_iter.max(1);
    let mut w = vec![0.0f64; d + 1];
    let mut sel_idx: Vec<u32> = Vec::with_capacity(train_len);
    let mut sel_y: Vec<f64> = Vec::with_capacity(train_len);
    for iter in 0..n_iter {
        let q = target_decoy_q_split(&scores, &decoy);
        // A pool whose top is mostly decoys can leave no column with 10 targets at
        // `train_fdr`; the positives are then the targets at the first looser level that has.
        let passing = |f: f64| count_targets_at_q(&q, &decoy, f);
        let fdr = [train_fdr, 0.05, PREFILTER_LOOSEST_FDR]
            .into_iter()
            .filter(|&f| f >= train_fdr)
            .find(|&f| passing(f) >= 10)?;
        sel_idx.clear();
        sel_y.clear();
        for (k, &is_d) in decoy.iter().enumerate() {
            if is_d {
                sel_idx.push(k as u32);
                sel_y.push(0.0);
            } else if q[k] <= fdr {
                sel_idx.push(k as u32);
                sel_y.push(1.0);
            }
        }
        drop(q);
        logreg_fit_lbfgs_by(&mut w, &stdz, &sel_idx, &sel_y, row_at, lbfgs, ws);
        let model = FoldModel::from_std(&w, &stdz);
        if iter + 1 < n_iter {
            scores
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, s)| *s = model.score_row(row_at(k)));
        } else {
            return Some(model);
        }
    }
    None
}

/// Matches `crate::fdr::rank_key`: finite values pass through; NaN and +/-inf map to `-inf`.
#[inline]
fn rank_key(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        f64::NEG_INFINITY
    }
}

/// Return `(n_passing_targets, threshold_score)` at `fdr` over rows with
/// `fold_of[i] != test_fold`, using a single 16 B/row `(rank_key, is_decoy)` buffer.
fn fdr_passing_threshold(
    fold_of: &[u32],
    test_fold: u32,
    n_outside: usize,
    is_decoy: &[bool],
    score: &[f64],
    fdr: f64,
) -> Option<(usize, f64)> {
    if n_outside == 0 {
        return None;
    }
    let mut ranked: Vec<(f64, bool)> = Vec::with_capacity(n_outside);
    let mut total_null = 0usize;
    let mut total_counted = 0usize;
    for (i, &fv) in fold_of.iter().enumerate() {
        if fv == test_fold {
            continue;
        }
        let d = is_decoy[i];
        if d {
            total_null += 1;
        } else {
            total_counted += 1;
        }
        ranked.push((rank_key(score[i]), d));
    }
    ranked.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut below_null = 0usize;
    let mut below_counted = 0usize;
    let mut qmin = 1.0f64;
    let mut n_pass = 0usize;
    let mut thr = f64::INFINITY;
    let mut any_pass = false;
    let mut end = ranked.len();
    while end > 0 {
        let s = ranked[end - 1].0;
        let mut start = end;
        let mut block_null = 0usize;
        let mut block_counted = 0usize;
        while start > 0 && ranked[start - 1].0 == s {
            start -= 1;
            if ranked[start].1 {
                block_null += 1;
            } else {
                block_counted += 1;
            }
        }
        let nn = total_null - below_null;
        let nc = total_counted - below_counted;
        let f = (nn as f64 + 1.0) / (nc.max(1) as f64);
        qmin = qmin.min(f);
        if qmin <= fdr {
            if !any_pass {
                thr = s;
                any_pass = true;
            }
            n_pass += block_counted;
        }
        below_null += block_null;
        below_counted += block_counted;
        end = start;
    }
    (any_pass && n_pass > 0).then_some((n_pass, thr))
}

/// Shared low-RAM starting-score selector for a fold whose stride sample `train_idx` could not
/// be fitted. Adds every target outside `test_fold` that the winning start score passes at
/// [`PREFILTER_LOOSEST_FDR`]; `None` when neither passes 10.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefilter_confident_targets(
    init_score: &[f64],
    fallback_init: Option<&[f64]>,
    is_decoy: &[bool],
    fold_of: &[u32],
    test_fold: u32,
    n_outside: usize,
    mut train_idx: Vec<u32>,
    stride: usize,
) -> Option<(&'static str, Vec<u32>)> {
    let (mut n_pass, mut thr) = fdr_passing_threshold(
        fold_of,
        test_fold,
        n_outside,
        is_decoy,
        init_score,
        PREFILTER_LOOSEST_FDR,
    )
    .unwrap_or((0, f64::INFINITY));
    let mut start: &'static str = "prelim_score";
    let mut win_init = init_score;
    if let Some(alt) = fallback_init {
        let (alt_n_pass, alt_thr) = fdr_passing_threshold(
            fold_of,
            test_fold,
            n_outside,
            is_decoy,
            alt,
            PREFILTER_LOOSEST_FDR,
        )
        .unwrap_or((0, f64::INFINITY));
        if alt_n_pass > n_pass {
            n_pass = alt_n_pass;
            thr = alt_thr;
            start = "log_seed_hyperscore";
            win_init = alt;
        }
    }
    if n_pass < 10 {
        return None;
    }
    let before = train_idx.len();
    let mut out_pos = 0usize;
    for (i, &fv) in fold_of.iter().enumerate() {
        if fv == test_fold {
            continue;
        }
        if !is_decoy[i] && rank_key(win_init[i]) >= thr && !out_pos.is_multiple_of(stride) {
            train_idx.push(i as u32);
        }
        out_pos += 1;
    }
    train_idx.sort_unstable();
    tracing::info!(
        sampled = before,
        added_targets = train_idx.len() - before,
        start,
        targets_at_q01 = n_pass,
        "rescore: prefilter stride sample had too few confident targets; the targets the start \
         score passes at q 0.1 outside the fold are added"
    );
    Some((start, train_idx))
}

/// How many targets pass `fdr` under `scores`.
fn confident_targets(scores: &[f64], decoy: &[bool], fdr: f64) -> usize {
    count_targets_at_q(&target_decoy_q_split(scores, decoy), decoy, fdr)
}

/// Count passing targets from `ranked` sorted descending by `rank_key` (worst-to-best walk).
fn count_passing_desc(
    ranked: &[(f64, bool)],
    total_null: usize,
    total_counted: usize,
    fdr: f64,
) -> usize {
    let mut below_null = 0usize;
    let mut below_counted = 0usize;
    let mut qmin = 1.0f64;
    let mut passing = 0usize;
    let mut end = ranked.len();
    while end > 0 {
        let s = ranked[end - 1].0;
        let mut start = end;
        let mut block_null = 0usize;
        let mut block_counted = 0usize;
        while start > 0 && ranked[start - 1].0 == s {
            start -= 1;
            if ranked[start].1 {
                block_null += 1;
            } else {
                block_counted += 1;
            }
        }
        let nn = total_null - below_null;
        let nc = total_counted - below_counted;
        let f = (nn as f64 + 1.0) / (nc.max(1) as f64);
        qmin = qmin.min(f);
        if qmin <= fdr {
            passing += block_counted;
        }
        below_null += block_null;
        below_counted += block_counted;
        end = start;
    }
    passing
}

/// Count passing targets for negated finite scores from `ranked` sorted descending by `+x`
/// (front-to-back walk is exact worst-to-best of `-x` for finite floats including `+/-0.0`).
fn count_passing_asc_finite(
    ranked: &[(f64, bool)],
    total_null: usize,
    total_counted: usize,
    fdr: f64,
) -> usize {
    let mut below_null = 0usize;
    let mut below_counted = 0usize;
    let mut qmin = 1.0f64;
    let mut passing = 0usize;
    let mut start = 0usize;
    let n = ranked.len();
    while start < n {
        let s = ranked[start].0;
        let mut end = start;
        let mut block_null = 0usize;
        let mut block_counted = 0usize;
        while end < n && ranked[end].0 == s {
            if ranked[end].1 {
                block_null += 1;
            } else {
                block_counted += 1;
            }
            end += 1;
        }
        let nn = total_null - below_null;
        let nc = total_counted - below_counted;
        let f = (nn as f64 + 1.0) / (nc.max(1) as f64);
        qmin = qmin.min(f);
        if qmin <= fdr {
            passing += block_counted;
        }
        below_null += block_null;
        below_counted += block_counted;
        start = end;
    }
    passing
}

/// The non-constant column of `d`, in either direction, under which the most targets pass
/// `fdr`, as that raw column's values (negated for the descending direction); `None` when
/// no column passes any. Ties go to the lowest column, then the ascending direction, so the
/// choice is deterministic.
fn best_single_column_by<'a>(
    d: usize,
    row_at: &(impl Fn(usize) -> &'a [f32] + Sync),
    inv_std: &[f64],
    decoy: &[bool],
    fdr: f64,
) -> Option<Vec<f64>> {
    let n = decoy.len();
    if n == 0 || d == 0 {
        return None;
    }
    let total_null = decoy.iter().filter(|&&is_d| is_d).count();
    let total_counted = n - total_null;
    let mut ranked: Vec<(f64, bool)> = Vec::with_capacity(n);
    let mut best = (0usize, usize::MAX, 1.0f64);
    let mut consider = |cand_n: usize, j: usize, sign: f64| {
        if (cand_n, std::cmp::Reverse(j), sign > 0.0)
            > (best.0, std::cmp::Reverse(best.1), best.2 > 0.0)
        {
            best = (cand_n, j, sign);
        }
    };
    for (j, &inv) in inv_std.iter().enumerate().take(d) {
        if inv <= 0.0 {
            continue;
        }
        ranked.clear();
        let mut any_non_finite = false;
        for (k, &is_d) in decoy.iter().enumerate() {
            let v = row_at(k)[j] as f64;
            if !v.is_finite() {
                any_non_finite = true;
            }
            ranked.push((rank_key(v), is_d));
        }
        ranked.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let n_pos = count_passing_desc(&ranked, total_null, total_counted, fdr);
        consider(n_pos, j, 1.0);
        let n_neg = if !any_non_finite {
            count_passing_asc_finite(&ranked, total_null, total_counted, fdr)
        } else {
            ranked.clear();
            for (k, &is_d) in decoy.iter().enumerate() {
                ranked.push((rank_key(-(row_at(k)[j] as f64)), is_d));
            }
            ranked.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            count_passing_desc(&ranked, total_null, total_counted, fdr)
        };
        consider(n_neg, j, -1.0);
    }
    let (best_n, best_j, best_sign) = best;
    (best_n > 0).then(|| {
        (0..n)
            .map(|k| best_sign * row_at(k)[best_j] as f64)
            .collect()
    })
}

/// Exact order-preserving IEEE-754 descending key with NaNs mapped last (`u64::MAX`).
/// Preserves `f64::total_cmp` ordering on signed zeros (`+0.0 < -0.0`).
#[inline]
pub(crate) fn desc_nan_last_key(x: f64) -> u64 {
    if x.is_nan() {
        return u64::MAX;
    }
    let b = x.to_bits();
    if (b >> 63) == 0 {
        (!b) ^ 0x8000_0000_0000_0000
    } else {
        b
    }
}

/// Return the `rem`-th ascending row index whose decoy score maps to `cut_key`.
fn tie_scan_decoy_idx(scores: &[f64], is_decoy: &[bool], cut_key: u64, mut rem: usize) -> u32 {
    for (i, (&s, &d)) in scores.iter().zip(is_decoy).enumerate() {
        if d && desc_nan_last_key(s) == cut_key {
            if rem == 0 {
                return i as u32;
            }
            rem -= 1;
        }
    }
    unreachable!("radix histogram promised a decoy at rank rem");
}

/// Threshold `(cut_key, cut_idx)` of the `want`-th best decoy under
/// `(desc_nan_last_key(score), row_idx)`, found via up to four parallel 16-bit radix passes.
pub(crate) fn prefilter_decoy_cut_threshold(
    scores: &[f64],
    is_decoy: &[bool],
    keep_decoys: f64,
) -> Option<(u64, u32)> {
    assert_eq!(scores.len(), is_decoy.len());
    assert!(
        scores.len() <= u32::MAX as usize,
        "prefilter_decoy_cut_threshold: {} rows exceeds u32 index",
        scores.len()
    );
    let n_dec = is_decoy.par_iter().filter(|&&d| d).count();
    let want = prefilter_decoys_kept(n_dec, keep_decoys);
    if want == 0 {
        return None;
    }
    const RADIX_BINS: usize = 1 << 16;
    const CHUNK: usize = 1 << 18;
    const COLLECT_LIMIT: usize = 2_000_000;

    let mut prefix = 0u64;
    let mut rem = want - 1;
    for shift in [48u32, 32, 16, 0] {
        let hist: Vec<u32> = scores
            .par_chunks(CHUNK)
            .zip(is_decoy.par_chunks(CHUNK))
            .fold(
                || vec![0u32; RADIX_BINS],
                |mut h, (sc, dec)| {
                    for (&s, &d) in sc.iter().zip(dec) {
                        if d {
                            let key = desc_nan_last_key(s);
                            if shift == 48 || (key >> (shift + 16)) == prefix {
                                h[((key >> shift) & 0xFFFF) as usize] += 1;
                            }
                        }
                    }
                    h
                },
            )
            .reduce(
                || vec![0u32; RADIX_BINS],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let mut cum = 0usize;
        let mut chosen = 0usize;
        let mut bucket_n = 0usize;
        for (b, &cnt) in hist.iter().enumerate() {
            let c = cnt as usize;
            if cum + c > rem {
                chosen = b;
                bucket_n = c;
                break;
            }
            cum += c;
        }
        drop(hist);
        prefix = (prefix << 16) | (chosen as u64);
        rem -= cum;
        if shift == 0 {
            return Some((prefix, tie_scan_decoy_idx(scores, is_decoy, prefix, rem)));
        }
        if bucket_n <= COLLECT_LIMIT {
            let mut cand: Vec<(u64, u32)> = scores
                .par_chunks(CHUNK)
                .zip(is_decoy.par_chunks(CHUNK))
                .enumerate()
                .fold(Vec::new, |mut acc, (ci, (sc, dec))| {
                    let base = ci * CHUNK;
                    for (k, (&s, &d)) in sc.iter().zip(dec).enumerate() {
                        if d {
                            let key = desc_nan_last_key(s);
                            if (key >> shift) == prefix {
                                acc.push((key, (base + k) as u32));
                            }
                        }
                    }
                    acc
                })
                .reduce(Vec::new, |mut a, mut b| {
                    a.append(&mut b);
                    a
                });
            debug_assert_eq!(cand.len(), bucket_n);
            cand.select_nth_unstable(rem);
            return Some(cand[rem]);
        }
    }
    Some((prefix, tie_scan_decoy_idx(scores, is_decoy, prefix, rem)))
}

/// How many of `n_dec` decoys a cut at `keep_decoys` keeps.
pub fn prefilter_decoys_kept(n_dec: usize, keep_decoys: f64) -> usize {
    ((n_dec as f64) * keep_decoys.clamp(0.0, 1.0)).ceil() as usize
}

/// Which rows a decoy-fraction cut keeps: the highest-scoring rows down to the one that
/// brings in the `keep_decoys` fraction of the decoys, targets and decoys alike above it.
/// The share of rows kept then follows the pool: a pool with many identifiable targets keeps
/// more rows than one where most targets look like decoys, at the same decoy count.
pub fn prefilter_decoy_cut_mask(scores: &[f64], is_decoy: &[bool], keep_decoys: f64) -> Vec<bool> {
    let n = scores.len();
    let Some((cut_key, cut_idx)) = prefilter_decoy_cut_threshold(scores, is_decoy, keep_decoys)
    else {
        return vec![false; n];
    };
    const CHUNK: usize = 1 << 16;
    let mut mask = vec![false; n];
    mask.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let base = ci * CHUNK;
            for (k, slot) in chunk.iter_mut().enumerate() {
                let i = base + k;
                *slot = (desc_nan_last_key(scores[i]), i as u32) <= (cut_key, cut_idx);
            }
        });
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_in_one_fold_has_no_prefilter_model() {
        // Every PSM shares one fold key, so every PSM is in one fold and no row lies
        // outside it. The fold was skipped and its rows left at -inf, which the cut read
        // as the weakest scores; now there is no model, and the caller keeps every PSM.
        let n = 400usize;
        let mut m = FeatureMatrix::with_capacity(n, 1);
        for i in 0..n {
            m.push_row(&[if i % 2 == 0 { 3.0 } else { 0.5 }]);
        }
        let m = m.finish().unwrap();
        let is_decoy: Vec<bool> = (0..n).map(|i| i % 2 == 1).collect();
        let init: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 9.0 } else { 1.0 }).collect();
        let input = |fold_key: &[u32]| {
            prefilter_scores(PrefilterInput {
                features: &m,
                is_decoy: &is_decoy,
                fold_key,
                init_score: &init,
                fallback_init: None,
                folds: 3,
                max_train_rows: 400_000,
                num_iter: 3,
                train_fdr: 0.01,
            })
        };
        assert!(input(&vec![7u32; n]).is_none());
        // With a fold key per pair the same pool is scored, every score a number.
        let keys: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        let scores = input(&keys).expect("a model for every fold");
        assert!(scores.iter().all(|s| s.is_finite()));
    }
    use crate::fdr::target_decoy_q;

    /// The fixed-chunk Chan standardizer matches two-pass f64 arithmetic, zeroes constant
    /// columns, flags high-offset low-variance columns for centered arithmetic, and is
    /// bit-identical across thread counts.
    #[test]
    fn fit_standardizer_by_accuracy_guards_and_thread_bit_identity() {
        let (n, d) = (4500usize, 37usize);
        let mut m = FeatureMatrix::with_capacity(n, d);
        let mut x = 7u64;
        for r in 0..n {
            for j in 0..d {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
                let v = match j {
                    0 => 42.0,                                    // exact constant column
                    1 => 1e6 + 0.01 * ((r % 200) as f64 - 100.0), // kappa > 1e3, non-constant in f32
                    2 => 100.0 + 1e-11 * u,                       // std < 1e-9 guard
                    _ => u * 1e3 - 500.0,
                };
                m.push(v);
            }
        }
        let m = m.finish().unwrap();
        let idx: Vec<u32> = (0..n as u32).rev().filter(|i| i % 5 != 0).collect();
        let nn = idx.len() as f64;
        let mut mean_ref = vec![0.0f64; d];
        for &i in &idx {
            for (a, v) in mean_ref.iter_mut().zip(m.row(i as usize)) {
                *a += *v as f64;
            }
        }
        mean_ref.iter_mut().for_each(|a| *a /= nn);
        let mut std_ref = vec![0.0f64; d];
        for &i in &idx {
            for ((s, v), a) in std_ref.iter_mut().zip(m.row(i as usize)).zip(&mean_ref) {
                let dd = *v as f64 - *a;
                *s += dd * dd;
            }
        }
        std_ref.iter_mut().for_each(|s| *s = (*s / nn).sqrt());

        let row_at = |k: usize| m.row(idx[k] as usize);
        let got = fit_standardizer_by(d, idx.len(), &row_at);
        assert_eq!(got.inv_std[0], 0.0, "constant column");
        assert_eq!(got.inv_std[2], 0.0, "below STD_MIN_GUARD");
        assert!(got.inv_std[1] > 0.0, "high-offset column varies in f32");
        assert!(
            got.needs_centering,
            "high-offset column sets needs_centering"
        );
        for j in 0..d {
            let tol = 1e-10 * (1.0 + mean_ref[j].abs());
            assert!(
                (got.mean[j] - mean_ref[j]).abs() <= tol,
                "mean[{j}]: {} vs {}",
                got.mean[j],
                mean_ref[j]
            );
            if std_ref[j] >= STD_MIN_GUARD {
                let inv_ref = 1.0 / std_ref[j];
                assert!(
                    (got.inv_std[j] - inv_ref).abs() <= 1e-10 * (1.0 + inv_ref),
                    "inv_std[{j}]: {} vs {inv_ref}",
                    got.inv_std[j]
                );
            }
        }

        // Well-conditioned matrix leaves needs_centering false.
        let mut wc = FeatureMatrix::with_capacity(256, 9);
        for r in 0..256 {
            for j in 0..9 {
                wc.push(((r * 13 + j * 7) % 97) as f64 - 48.0);
            }
        }
        let wc = wc.finish().unwrap();
        let wc_stdz = fit_standardizer_by(9, wc.rows(), &|k| wc.row(k));
        assert!(!wc_stdz.needs_centering);

        // Bit-identical across 1, 2, 4, 8 threads.
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let ref_m = bits(&got.mean);
        let ref_s = bits(&got.inv_std);
        for nt in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .build()
                .unwrap();
            let s = pool.install(|| fit_standardizer_by(d, idx.len(), &row_at));
            assert_eq!(bits(&s.mean), ref_m, "mean threads={nt}");
            assert_eq!(bits(&s.inv_std), ref_s, "inv_std threads={nt}");
            assert_eq!(
                s.needs_centering, got.needs_centering,
                "centering threads={nt}"
            );
        }
    }

    /// The prefilter scores every PSM out of fold, and on a pool where the targets carry
    /// signal its cut keeps the signal: the cut at half the decoys holds nearly all the
    /// high-signal targets and keeps decoys and plain targets in equal shares.
    #[test]
    fn the_prefilter_keeps_signal_and_treats_decoys_like_plain_targets() {
        let n = 20_000usize;
        let mut m = FeatureMatrix::with_capacity(n, 3);
        let mut is_decoy = Vec::with_capacity(n);
        let mut real = Vec::with_capacity(n);
        let mut x = 12345u64;
        let mut rnd = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..n {
            let d = i % 2 == 1;
            let r = !d && i % 10 == 0;
            let shift = if r { 2.5 } else { 0.0 };
            m.push(rnd() + shift);
            m.push(rnd() * 0.5 + shift * 0.5);
            m.push(rnd());
            is_decoy.push(d);
            real.push(r);
        }
        let m = m.finish().unwrap();
        let fold_key: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        // The preliminary score the rescore starts from: the first feature.
        let init: Vec<f64> = (0..n).map(|i| m.row(i)[0] as f64).collect();
        let s = prefilter_scores(PrefilterInput {
            features: &m,
            is_decoy: &is_decoy,
            fold_key: &fold_key,
            init_score: &init,
            fallback_init: None,
            folds: 3,
            max_train_rows: 5_000,
            num_iter: 3,
            train_fdr: 0.01,
        })
        .expect("the pool has confident targets");
        assert!(
            s.iter().all(|v| v.is_finite()),
            "every PSM is scored out of fold"
        );
        let keep = prefilter_decoy_cut_mask(&s, &is_decoy, 0.5);
        let share = |sel: &dyn Fn(usize) -> bool| {
            let (k, t) = (0..n)
                .filter(|&i| sel(i))
                .fold((0, 0), |(k, t), i| (k + keep[i] as usize, t + 1));
            k as f64 / t as f64
        };
        assert!(share(&|i| real[i]) > 0.99, "{}", share(&|i| real[i]));
        let (dec, plain) = (
            share(&|i| is_decoy[i]),
            share(&|i| !is_decoy[i] && !real[i]),
        );
        assert!(
            (dec - plain).abs() < 0.03,
            "decoys {dec} against plain targets {plain}"
        );
    }

    /// An initial score that passes no target at 1% (here: inverted, so the decoys rank on
    /// top) no longer makes the prefilter give up: it starts from the best single column.
    #[test]
    fn the_prefilter_starts_from_the_best_column_when_the_initial_score_has_no_targets() {
        let n = 20_000usize;
        let mut m = FeatureMatrix::with_capacity(n, 2);
        let mut is_decoy = Vec::with_capacity(n);
        let mut real = Vec::with_capacity(n);
        let mut x = 777u64;
        let mut rnd = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..n {
            let d = i % 2 == 1;
            let r = !d && i % 10 == 0;
            m.push(rnd());
            // The signal sits in column 1, and its LOW values are the real targets.
            m.push(rnd() - if r { 3.0 } else { 0.0 });
            is_decoy.push(d);
            real.push(r);
        }
        let m = m.finish().unwrap();
        let fold_key: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        let init: Vec<f64> = (0..n)
            .map(|i| if is_decoy[i] { 1.0 } else { 0.0 })
            .collect();
        let s = prefilter_scores(PrefilterInput {
            features: &m,
            is_decoy: &is_decoy,
            fold_key: &fold_key,
            init_score: &init,
            fallback_init: None,
            folds: 3,
            max_train_rows: 5_000,
            num_iter: 3,
            train_fdr: 0.01,
        })
        .expect("the best column has confident targets");
        let keep = prefilter_decoy_cut_mask(&s, &is_decoy, 0.3);
        let kept_real = (0..n).filter(|&i| real[i] && keep[i]).count();
        let n_real = real.iter().filter(|&&r| r).count();
        assert!(
            kept_real as f64 > 0.99 * n_real as f64,
            "{kept_real} of {n_real}"
        );
    }

    /// A few decoys above every real target (so no column has a target at q 0.01) still
    /// leave a model: the positives are taken at the first looser level with 10 targets.
    #[test]
    fn the_prefilter_fits_when_decoys_sit_above_every_target() {
        let n = 20_000usize;
        let mut m = FeatureMatrix::with_capacity(n, 2);
        let mut is_decoy = Vec::with_capacity(n);
        let mut real = Vec::with_capacity(n);
        let mut x = 4242u64;
        let mut rnd = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..n {
            let d = i % 2 == 1;
            let r = !d && i % 10 == 0;
            let top_decoy = d && i % 200 == 1;
            m.push(rnd());
            m.push(
                rnd()
                    + if r {
                        3.0
                    } else if top_decoy {
                        5.0
                    } else {
                        0.0
                    },
            );
            is_decoy.push(d);
            real.push(r);
        }
        let m = m.finish().unwrap();
        let fold_key: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        let init: Vec<f64> = (0..n).map(|i| m.row(i)[1] as f64).collect();
        let s = prefilter_scores(PrefilterInput {
            features: &m,
            is_decoy: &is_decoy,
            fold_key: &fold_key,
            init_score: &init,
            fallback_init: None,
            folds: 3,
            max_train_rows: 5_000,
            num_iter: 3,
            train_fdr: 0.01,
        })
        .expect("the targets pass at a looser level");
        let keep = prefilter_decoy_cut_mask(&s, &is_decoy, 0.3);
        let kept_real = (0..n).filter(|&i| real[i] && keep[i]).count();
        let n_real = real.iter().filter(|&&r| r).count();
        assert!(
            kept_real as f64 > 0.99 * n_real as f64,
            "{kept_real} of {n_real}"
        );
    }

    /// Confident targets so rare that the stride sample of a fold holds fewer than 10 of them
    /// (a single-cell plate: 1 row in 88 sampled), under a `prelim_score` that passes none,
    /// made the prefilter stand aside. It now starts such a fold from the seed score over all
    /// the rows outside the fold and adds the targets that score passes to the sample.
    #[test]
    fn the_prefilter_fits_when_the_stride_sample_holds_too_few_confident_targets() {
        let n = 100_000usize;
        let mut m = FeatureMatrix::with_capacity(n, 2);
        let mut is_decoy = Vec::with_capacity(n);
        let mut real = Vec::with_capacity(n);
        let mut prelim = Vec::with_capacity(n);
        let mut seed = Vec::with_capacity(n);
        let mut x = 9001u64;
        let mut rnd = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for i in 0..n {
            let d = i % 2 == 1;
            let r = !d && i % 500 == 0;
            let shift = if r { 1.5 } else { 0.0 };
            m.push(rnd() + shift);
            m.push(rnd() + shift);
            // `prelim_score` carries no signal; the seed score does.
            prelim.push(rnd());
            seed.push(rnd() + if r { 4.0 } else { 0.0 });
            is_decoy.push(d);
            real.push(r);
        }
        let m = m.finish().unwrap();
        let fold_key: Vec<u32> = (0..n as u32).map(|i| i / 2).collect();
        let input = |fallback_init| PrefilterInput {
            features: &m,
            is_decoy: &is_decoy,
            fold_key: &fold_key,
            init_score: &prelim,
            fallback_init,
            folds: 3,
            max_train_rows: 1_000,
            num_iter: 3,
            train_fdr: 0.01,
        };
        // The case itself: a plain stride sample of a fold has no model to fit, from either
        // start, and without the seed score the prefilter stands aside as before.
        let fold_of = fold_assignment(&fold_key, 3);
        let outside: Vec<u32> = (0..n as u32)
            .filter(|&i| fold_of[i as usize] != 0)
            .collect();
        let stride = outside.len().div_ceil(1_000);
        let sample: Vec<u32> = outside.iter().copied().step_by(stride).collect();
        let mut ws = LbfgsWorkspace::new(m.n_features());
        let sample_row = |k: usize| m.row(sample[k] as usize);
        assert!(fit_prefilter_fold_by(
            m.n_features(),
            sample.len(),
            &sample_row,
            |k| is_decoy[sample[k] as usize],
            |k| prelim[sample[k] as usize],
            0.01,
            3,
            &LbfgsConfig::PREFILTER,
            &mut ws,
        )
        .is_none());
        assert!(fit_prefilter_fold_by(
            m.n_features(),
            sample.len(),
            &sample_row,
            |k| is_decoy[sample[k] as usize],
            |k| seed[sample[k] as usize],
            0.01,
            3,
            &LbfgsConfig::PREFILTER,
            &mut ws,
        )
        .is_none());
        assert!(prefilter_scores(input(None)).is_none());
        let s = prefilter_scores(input(Some(&seed))).expect("the seed score starts the fold");
        assert!(s.iter().all(|v| v.is_finite()));
        let keep = prefilter_decoy_cut_mask(&s, &is_decoy, 0.3);
        let kept_real = (0..n).filter(|&i| real[i] && keep[i]).count();
        let n_real = real.iter().filter(|&&r| r).count();
        assert!(
            kept_real as f64 > 0.99 * n_real as f64,
            "{kept_real} of {n_real}"
        );
    }

    /// Keys that all share a factor with the fold count (every key even, two or four folds)
    /// still fill every fold, a key's PSMs stay in one fold, and keys that the plain modulo
    /// already spreads keep exactly the plain modulo.
    #[test]
    fn folds_are_filled_when_every_key_shares_a_factor_with_the_fold_count() {
        let even: Vec<u32> = (0..10_000u32).map(|k| 2 * k).collect();
        for folds in [2usize, 4] {
            let f = fold_assignment(&even, folds);
            let mut counts = vec![0usize; folds];
            for &x in &f {
                counts[x as usize] += 1;
            }
            assert!(
                counts.iter().all(|&c| c * 2 * folds >= even.len()),
                "{folds} folds: {counts:?}"
            );
            // Repeated keys (a target and its decoy, several charges) share their fold.
            let twice: Vec<u32> = even.iter().flat_map(|&k| [k, k]).collect();
            let g = fold_assignment(&twice, folds);
            assert!(g.chunks(2).all(|p| p[0] == p[1]));
        }
        let healthy: Vec<u32> = (0..10_000u32).collect();
        for folds in [2usize, 3, 5] {
            let plain: Vec<u32> = healthy.iter().map(|&k| k % folds as u32).collect();
            assert_eq!(fold_assignment(&healthy, folds), plain);
        }
        // Three folds of even keys were already balanced, and stay the plain modulo.
        let plain3: Vec<u32> = even.iter().map(|&k| k % 3).collect();
        assert_eq!(fold_assignment(&even, 3), plain3);
        // The mix is the one `nn_rescore_worker.mix_fold_keys` computes.
        assert_eq!(mix_fold_key(3_735_928_559), 5_395_234_354_446_855_067);
    }

    /// The previous standardiser, transcribed: `usize` row indices, which is what the
    /// per-fold bookkeeping used before it was narrowed to `u32`.
    fn fit_standardizer_reference(x: &FeatureMatrix, idx: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let d = x.n_features();
        let n = idx.len().max(1) as f64;
        let mut mean = vec![0.0; d];
        for &i in idx {
            for (m, v) in mean.iter_mut().zip(x.row(i)) {
                *m += *v as f64;
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut std = vec![0.0; d];
        for &i in idx {
            for ((s, v), m) in std.iter_mut().zip(x.row(i)).zip(&mean) {
                let dd = *v as f64 - *m;
                *s += dd * dd;
            }
        }
        for s in &mut std {
            *s = (*s / n).sqrt();
            if *s < 1e-9 {
                *s = 1.0;
            }
        }
        (mean, std)
    }

    /// Reference scalar dot product for `percolator_lite_parent`.
    fn score_row_ref(w: &[f64], r: &[f32]) -> f64 {
        let mut z = w[0];
        for j in 0..r.len() {
            z += w[j + 1] * r[j] as f64;
        }
        z
    }

    /// Reference standardised scorer for `percolator_lite_parent`.
    fn score_std_row_ref(w: &[f64], row: &[f32], mean: &[f64], std: &[f64]) -> f64 {
        let mut z = w[0];
        for j in 0..row.len() {
            let v = ((row[j] as f64 - mean[j]) / std[j]) as f32;
            z += w[j + 1] * v as f64;
        }
        z
    }

    /// The previous `logreg_fit`, transcribed unchanged: one serial pass over the training
    /// rows per epoch, accumulating the residual and the whole gradient row by row.
    fn logreg_fit_reference(
        rows: &[&[f32]],
        y: &[f64],
        l2: f64,
        epochs: usize,
        lr: f64,
    ) -> Vec<f64> {
        let d = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut w = vec![0.0f64; d + 1];
        if rows.is_empty() {
            return w;
        }
        let n = rows.len() as f64;
        for _ in 0..epochs {
            let mut grad = vec![0.0f64; d + 1];
            for (r, &yi) in rows.iter().zip(y) {
                let mut z = w[0];
                for j in 0..d {
                    z += w[j + 1] * r[j] as f64;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                let err = p - yi;
                grad[0] += err;
                for j in 0..d {
                    grad[j + 1] += err * r[j] as f64;
                }
            }
            w[0] -= lr * grad[0] / n;
            for j in 0..d {
                w[j + 1] -= lr * (grad[j + 1] / n + l2 * w[j + 1]);
            }
        }
        w
    }

    /// Exact serial f64 reference for the standardized logistic objective and gradient.
    fn eval_obj_grad_reference<'a>(
        w: &[f64],
        stdz: &Standardizer,
        sel_idx: &[u32],
        sel_y: &[f64],
        row_at: &dyn Fn(usize) -> &'a [f32],
        l2: f64,
    ) -> (f64, Vec<f64>) {
        let d = stdz.mean.len();
        let m = sel_idx.len() as f64;
        let mut grad = vec![0.0f64; d + 1];
        let mut total_loss = 0.0f64;
        for (&idx, &yi) in sel_idx.iter().zip(sel_y.iter()) {
            let row = &row_at(idx as usize)[..d];
            let mut z = w[0];
            for j in 0..d {
                if stdz.inv_std[j] > 0.0 {
                    let xs = (row[j] as f64 - stdz.mean[j]) * stdz.inv_std[j];
                    z += w[j + 1] * xs;
                }
            }
            let (err, loss) = if z >= 0.0 {
                let t = (-z).exp();
                (1.0 / (1.0 + t) - yi, (1.0 - yi) * z + t.ln_1p())
            } else {
                let t = z.exp();
                (t / (1.0 + t) - yi, t.ln_1p() - yi * z)
            };
            total_loss += loss;
            grad[0] += err;
            for j in 0..d {
                if stdz.inv_std[j] > 0.0 {
                    let xs = (row[j] as f64 - stdz.mean[j]) * stdz.inv_std[j];
                    grad[j + 1] += err * xs;
                }
            }
        }
        let mut l2_sq = 0.0f64;
        grad[0] /= m;
        for j in 0..d {
            if stdz.inv_std[j] > 0.0 {
                l2_sq += w[j + 1] * w[j + 1];
                grad[j + 1] = grad[j + 1] / m + l2 * w[j + 1];
            } else {
                grad[j + 1] = 0.0;
            }
        }
        (total_loss / m + 0.5 * l2 * l2_sq, grad)
    }

    /// A deterministic training slice: `rows` standardised-looking f32 values of `d`
    /// columns, alternating labels, values spread over several magnitudes.
    fn training_slice(rows: usize, d: usize) -> (Vec<f32>, Vec<f64>) {
        let mut state = 0x243F_6A88_85A3_08D3u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut x = vec![0.0f32; rows * d];
        for (k, v) in x.iter_mut().enumerate() {
            let r = next();
            let mag = match k % 5 {
                0 => 1e-7,
                1 => 1.0,
                2 => 1e3,
                3 => 0.0,
                _ => 3.5,
            };
            *v = (((r >> 11) as f64 / 9_007_199_254_740_992.0) - 0.5) as f32 * mag as f32;
        }
        let y: Vec<f64> = (0..rows)
            .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 })
            .collect();
        (x, y)
    }

    /// Deterministic fixture for evaluating folded vs centered `eval_obj_grad`.
    fn make_eval_fixture(rows: usize, d: usize, centered: bool) -> (Vec<f32>, Vec<u32>, Vec<f64>) {
        let mut state = if centered {
            0xA5A5_5A5A_1234_5678u64
        } else {
            0x5A5A_A5A5_8765_4321u64
        };
        let mut next_u = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f64 / 16_777_216.0) - 0.5
        };
        let mut x = vec![0.0f32; rows * d];
        for r in 0..rows {
            for j in 0..d {
                let v = if centered && j == 0 {
                    1e6 + 0.1 * ((r % 101) as f32 - 50.0)
                } else if d > 1 && j == 1 {
                    7.0 // constant column
                } else {
                    (((r * 7 + j * 13) % 19) as f32 - 9.0) * 0.25 + (next_u() * 0.5) as f32
                };
                x[r * d + j] = v;
            }
        }
        let sel_idx: Vec<u32> = (0..rows as u32).collect();
        let sel_y: Vec<f64> = (0..rows)
            .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 })
            .collect();
        (x, sel_idx, sel_y)
    }

    fn mean_target_decoy_gap(scores: &[f64], is_decoy: &[bool]) -> f64 {
        let (mut ts, mut tn, mut ds, mut dn) = (0.0, 0usize, 0.0, 0usize);
        for (&s, &d) in scores.iter().zip(is_decoy.iter()) {
            if d {
                ds += s;
                dn += 1;
            } else {
                ts += s;
                tn += 1;
            }
        }
        ts / tn.max(1) as f64 - ds / dn.max(1) as f64
    }

    /// The parent's `std_row_into`: appends into a `Vec<f32>` rather than writing into a
    /// caller-provided slice, which is what made its `xtr` fill serial.
    fn std_row_into_parent(row: &[f32], mean: &[f64], std: &[f64], out: &mut Vec<f32>) {
        out.extend((0..row.len()).map(|j| ((row[j] as f64 - mean[j]) / std[j]) as f32));
    }

    /// The previous production `percolator_lite` (parallel folds + flat `xtr` + serial GD),
    /// kept as a test/benchmark reference.
    fn percolator_lite_parent(inp: RescoreInput) -> Vec<f64> {
        let n = inp.features.rows();
        if n == 0 {
            return Vec::new();
        }
        let folds = inp.folds.max(1);
        let fold_of: Vec<usize> = fold_assignment(inp.fold_key, folds)
            .into_iter()
            .map(|f| f as usize)
            .collect();
        let per_fold: Vec<Vec<(usize, f64)>> = (0..folds)
            .into_par_iter()
            .map(|test_fold| {
                let train_idx: Vec<usize> = (0..n).filter(|&i| fold_of[i] != test_fold).collect();
                let test_idx: Vec<usize> = (0..n).filter(|&i| fold_of[i] == test_fold).collect();
                if train_idx.is_empty() || test_idx.is_empty() {
                    return Vec::new();
                }
                let (mean, std) = fit_standardizer_reference(inp.features, &train_idx);
                let d = inp.features.n_features();
                let mut xtr: Vec<f32> = Vec::with_capacity(train_idx.len().saturating_mul(d));
                for &i in &train_idx {
                    std_row_into_parent(inp.features.row(i), &mean, &std, &mut xtr);
                }
                let xrow = |k: usize| -> &[f32] { &xtr[k * d..(k + 1) * d] };
                let mut train_scores: Vec<f64> =
                    train_idx.iter().map(|&i| inp.init_score[i]).collect();
                let mut w = vec![0.0; inp.features.n_features() + 1];
                let mut sd: Vec<(f64, bool)> = Vec::with_capacity(train_idx.len());
                for _ in 0..inp.num_iter.max(1) {
                    sd.clear();
                    sd.extend(
                        train_idx
                            .iter()
                            .enumerate()
                            .map(|(k, &i)| (train_scores[k], inp.is_decoy[i])),
                    );
                    let q = target_decoy_q(&sd);
                    let mut rows: Vec<&[f32]> = Vec::new();
                    let mut ys: Vec<f64> = Vec::new();
                    let mut n_pos = 0;
                    for (k, &i) in train_idx.iter().enumerate() {
                        if inp.is_decoy[i] {
                            rows.push(xrow(k));
                            ys.push(0.0);
                        } else if q[k] <= inp.train_fdr {
                            rows.push(xrow(k));
                            ys.push(1.0);
                            n_pos += 1;
                        }
                    }
                    if n_pos < 10 {
                        let mut order: Vec<usize> = (0..train_idx.len()).collect();
                        order.sort_by(|&a, &b| {
                            crate::stats::cmp_desc_nan_last_f64(train_scores[a], train_scores[b])
                        });
                        let take = (train_idx.len() / 2).max(1);
                        rows.clear();
                        ys.clear();
                        for (rank, &k) in order.iter().enumerate() {
                            let i = train_idx[k];
                            if inp.is_decoy[i] {
                                rows.push(xrow(k));
                                ys.push(0.0);
                            } else if rank < take {
                                rows.push(xrow(k));
                                ys.push(1.0);
                            }
                        }
                    }
                    w = logreg_fit_reference(&rows, &ys, 1e-3, 200, 0.5);
                    train_scores = (0..train_idx.len())
                        .map(|k| score_row_ref(&w, xrow(k)))
                        .collect();
                }
                test_idx
                    .iter()
                    .map(|&i| (i, score_std_row_ref(&w, inp.features.row(i), &mean, &std)))
                    .collect()
            })
            .collect();
        let mut final_score = inp.init_score.to_vec();
        for fold_scores in per_fold {
            for (i, s) in fold_scores {
                final_score[i] = s;
            }
        }
        final_score
    }

    /// A synthetic population wide enough that the flattening matters and mixed enough
    /// that both the confident-target branch and the top-half fallback are exercised.
    fn crafted_population(n: usize, d: usize) -> (FeatureMatrix, Vec<bool>, Vec<u32>, Vec<f64>) {
        let mut features = FeatureMatrix::with_capacity(n, d);
        let (mut is_decoy, mut key, mut init) = (Vec::new(), Vec::new(), Vec::new());
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..n {
            let decoy = i % 3 == 0;
            for j in 0..d {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = (state >> 40) as f64 / 16_777_216.0;
                // Column 0 separates; the rest are noise of varying scale, including one
                // constant column (std guard) and one with a large offset.
                let v = match j {
                    0 => (if decoy { 0.0 } else { 2.5 }) + noise,
                    1 => 7.0,
                    2 => 1e6 * noise,
                    _ => noise - 0.5,
                };
                features.push(v);
            }
            is_decoy.push(decoy);
            key.push((i / 2) as u32);
            init.push(if decoy { -0.5 } else { 0.5 } + (i % 7) as f64 * 0.01);
        }
        (features.finish().unwrap(), is_decoy, key, init)
    }

    /// `FoldModel::score_row` matches direct f64 standardized scoring on both the folded and
    /// centered paths, and ignores constant columns (`inv_std == 0.0`).
    #[test]
    fn fold_model_accuracy_folded_centered_and_constant_col() {
        for &d in &[1usize, 7, 8, 9, 17] {
            for &centered in &[false, true] {
                let (x, _, _) = make_eval_fixture(128, d, centered);
                let row_at = |k: usize| &x[k * d..(k + 1) * d];
                let stdz = fit_standardizer_by(d, 128, &row_at);
                if centered {
                    assert!(stdz.needs_centering, "d = {d}");
                } else {
                    assert!(!stdz.needs_centering, "d = {d}");
                }
                let mut w: Vec<f64> = (0..=d).map(|j| 0.19 * j as f64 - 0.4).collect();
                for j in 0..d {
                    if stdz.inv_std[j] == 0.0 {
                        w[j + 1] = 0.0;
                    }
                }
                let model = FoldModel::from_std(&w, &stdz);
                assert_eq!(model.mean.is_some(), centered);
                for k in 0..128 {
                    let row = row_at(k);
                    let got = model.score_row(row);
                    let mut want = w[0];
                    for j in 0..d {
                        if stdz.inv_std[j] > 0.0 {
                            want += w[j + 1] * ((row[j] as f64 - stdz.mean[j]) * stdz.inv_std[j]);
                        }
                    }
                    let tol = if centered { 1e-10 } else { 1e-11 } * (1.0 + want.abs());
                    assert!(
                        (got - want).abs() <= tol,
                        "d={d} centered={centered} k={k}: {got} vs {want}"
                    );
                    // Constant column perturbation cannot move the score.
                    if d > 1 && stdz.inv_std[1] == 0.0 {
                        let mut perturbed = row.to_vec();
                        perturbed[1] = -9999.0;
                        assert_eq!(model.score_row(&perturbed).to_bits(), got.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn percolator_lite_is_bit_identical_across_thread_counts() {
        let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let cases = [
            ("normal", 600usize, 35usize, 3usize, 4usize, 0.05f64),
            ("fallback", 40, 9, 2, 3, 1e-9),
            ("multichunk", 4500, 17, 3, 3, 0.05),
        ];
        for (name, n, d, folds, num_iter, train_fdr) in cases {
            let (features, is_decoy, key, init) = crafted_population(n, d);
            let run = |nt: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(nt)
                    .build()
                    .unwrap();
                pool.install(|| {
                    bits(percolator_lite(RescoreInput {
                        features: &features,
                        is_decoy: &is_decoy,
                        fold_key: &key,
                        init_score: &init,
                        folds,
                        num_iter,
                        train_fdr,
                    }))
                })
            };
            let ref_bits = run(1);
            for nt in [2usize, 4, 8] {
                assert_eq!(run(nt), ref_bits, "{name}: threads={nt}");
            }
        }
    }

    #[test]
    fn percolator_lite_separates_better_or_equal_to_parent() {
        let (features, is_decoy, key, init) = crafted_population(600, 9);
        let mk = || RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &key,
            init_score: &init,
            folds: 3,
            num_iter: 4,
            train_fdr: 0.05,
        };
        let got = percolator_lite(mk());
        let parent = percolator_lite_parent(mk());
        assert!(got.iter().all(|v| v.is_finite()));
        let gap_got = mean_target_decoy_gap(&got, &is_decoy);
        let gap_parent = mean_target_decoy_gap(&parent, &is_decoy);
        assert!(gap_got > 0.0, "expected positive target/decoy separation");
        assert!(
            gap_got + 1e-3 >= gap_parent,
            "L-BFGS separation {gap_got} < parent GD {gap_parent}"
        );

        // Fallback branch (too few confident targets).
        let (features_fb, is_decoy_fb, key_fb, init_fb) = crafted_population(40, 5);
        let got_fb = percolator_lite(RescoreInput {
            features: &features_fb,
            is_decoy: &is_decoy_fb,
            fold_key: &key_fb,
            init_score: &init_fb,
            folds: 2,
            num_iter: 3,
            train_fdr: 1e-9,
        });
        assert!(got_fb.iter().all(|v| v.is_finite()));
        assert!(mean_target_decoy_gap(&got_fb, &is_decoy_fb) > 0.0);

        // Empty-fold fallback: every PSM in one fold leaves `init_score` untouched.
        let one_key = vec![1u32; is_decoy.len()];
        let unchanged = percolator_lite(RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &one_key,
            init_score: &init,
            folds: 3,
            num_iter: 2,
            train_fdr: 0.05,
        });
        assert_eq!(unchanged, init);
    }

    #[test]
    #[should_panic(expected = "percolator_lite: 40 fold keys against 60 matrix rows")]
    fn a_short_fold_key_is_rejected_rather_than_silently_leaving_psms_unrescored() {
        let (features, is_decoy, key, init) = crafted_population(60, 4);
        percolator_lite(RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &key[..40],
            init_score: &init,
            folds: 3,
            num_iter: 1,
            train_fdr: 0.05,
        });
    }

    #[test]
    #[should_panic(expected = "percolator_lite: 40 initial scores against 60 matrix rows")]
    fn a_short_init_score_is_rejected() {
        let (features, is_decoy, key, init) = crafted_population(60, 4);
        percolator_lite(RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &key,
            init_score: &init[..40],
            folds: 3,
            num_iter: 1,
            train_fdr: 0.05,
        });
    }

    #[test]
    fn non_finite_scan_reports_the_first_row_in_flat_order() {
        let mut m = FeatureMatrix::with_capacity(4, 3);
        for v in [
            1.0,
            2.0,
            3.0, // row 0: clean
            4.0,
            5.0,
            6.0, // row 1: clean
            7.0,
            f64::NAN,
            f64::INFINITY, // row 2: feature 1 first
            f64::NEG_INFINITY,
            0.0,
            0.0, // row 3: also bad, must not win
        ] {
            m.push(v);
        }
        let m = m.finish().unwrap();
        assert_eq!(m.find_non_finite(), Some((2, 1)));
        // Same answer as the serial scan it replaces, on a clean matrix too.
        let serial = m
            .iter_rows()
            .enumerate()
            .find_map(|(r, row)| row.iter().position(|v| !v.is_finite()).map(|c| (r, c)));
        assert_eq!(m.find_non_finite(), serial);
        let mut clean = FeatureMatrix::with_capacity(2, 2);
        for v in [1.0, 2.0, 3.0, 4.0] {
            clean.push(v);
        }
        assert_eq!(clean.finish().unwrap().find_non_finite(), None);
        // An f64 that overflows f32 is non-finite once narrowed, and must be caught: the
        // scan reads the stored f32, not the value the reader decoded.
        let mut overflow = FeatureMatrix::with_capacity(1, 1);
        overflow.push(1e300);
        assert_eq!(overflow.finish().unwrap().find_non_finite(), Some((0, 0)));
    }

    #[test]
    fn folded_eval_obj_grad_matches_exact_reference_and_finite_diff() {
        let l2 = 1e-3;
        for &d in &[1usize, 5, 7, 8, 9, 15, 16, 17, 32, 33, 387] {
            for &rows in &[1usize, 2, 7, 64, 2048, 2049, 4500] {
                for &centered in &[false, true] {
                    let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, centered);
                    let row_at = |k: usize| &x[k * d..(k + 1) * d];
                    let stdz = fit_standardizer_by(d, rows, &row_at);
                    if rows >= 2 {
                        assert_eq!(
                            stdz.needs_centering, centered,
                            "d={d} rows={rows} centered={centered}"
                        );
                    }
                    let scale = 0.25 / (d as f64).sqrt();
                    let mut w: Vec<f64> = (0..=d)
                        .map(|j| scale * (((j * 17 + 3) % 11) as f64 - 5.0))
                        .collect();
                    for j in 0..d {
                        if stdz.inv_std[j] == 0.0 {
                            w[j + 1] = 0.0;
                        }
                    }
                    let mut ws = LbfgsWorkspace::new(d);
                    let got_f = eval_obj_grad(
                        &w,
                        &stdz,
                        &sel_idx,
                        &sel_y,
                        &row_at,
                        l2,
                        &mut ws.w_raw,
                        &mut ws.g_acc,
                        &mut ws.wave_scratch,
                        ws.slot_stride,
                        &mut ws.g,
                    );
                    let (want_f, want_g) =
                        eval_obj_grad_reference(&w, &stdz, &sel_idx, &sel_y, &row_at, l2);
                    let f_tol = 1e-8 * (1.0 + want_f.abs());
                    assert!(
                        (got_f - want_f).abs() <= f_tol,
                        "obj d={d} rows={rows} centered={centered}: {got_f} vs {want_f}"
                    );
                    for (j, &wg) in want_g.iter().enumerate() {
                        let g_tol = 1e-8 * (1.0 + wg.abs());
                        assert!(
                            (ws.g[j] - wg).abs() <= g_tol,
                            "grad[{j}] d={d} rows={rows} centered={centered}: {} vs {wg}",
                            ws.g[j],
                        );
                    }
                }
            }
        }

        // Central finite-difference check on representative shapes for both folded and centered.
        let h = 1e-6;
        for &(d, rows) in &[(1usize, 7usize), (9, 64), (17, 2049)] {
            for &centered in &[false, true] {
                let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, centered);
                let row_at = |k: usize| &x[k * d..(k + 1) * d];
                let stdz = fit_standardizer_by(d, rows, &row_at);
                let mut w: Vec<f64> = (0..=d).map(|j| 0.08 * ((j % 7) as f64 - 3.0)).collect();
                for j in 0..d {
                    if stdz.inv_std[j] == 0.0 {
                        w[j + 1] = 0.0;
                    }
                }
                let mut ws = LbfgsWorkspace::new(d);
                let _ = eval_obj_grad(
                    &w,
                    &stdz,
                    &sel_idx,
                    &sel_y,
                    &row_at,
                    l2,
                    &mut ws.w_raw,
                    &mut ws.g_acc,
                    &mut ws.wave_scratch,
                    ws.slot_stride,
                    &mut ws.g,
                );
                let grad = ws.g.clone();
                let mut wp = w.clone();
                let mut g_tmp = vec![0.0f64; d + 1];
                for j in 0..=d {
                    wp[j] = w[j] + h;
                    let fp = eval_obj_grad(
                        &wp,
                        &stdz,
                        &sel_idx,
                        &sel_y,
                        &row_at,
                        l2,
                        &mut ws.w_raw,
                        &mut ws.g_acc,
                        &mut ws.wave_scratch,
                        ws.slot_stride,
                        &mut g_tmp,
                    );
                    wp[j] = w[j] - h;
                    let fm = eval_obj_grad(
                        &wp,
                        &stdz,
                        &sel_idx,
                        &sel_y,
                        &row_at,
                        l2,
                        &mut ws.w_raw,
                        &mut ws.g_acc,
                        &mut ws.wave_scratch,
                        ws.slot_stride,
                        &mut g_tmp,
                    );
                    wp[j] = w[j];
                    let fd = (fp - fm) / (2.0 * h);
                    let tol = 1e-6 * (1.0 + grad[j].abs());
                    assert!(
                        (fd - grad[j]).abs() <= tol,
                        "fd[{j}] d={d} rows={rows} centered={centered}: fd={fd} analytic={}",
                        grad[j]
                    );
                }
            }
        }
    }

    #[test]
    fn lbfgs_converges_to_unique_global_optimum() {
        for &centered in &[false, true] {
            let (rows, d) = (1024usize, 17usize);
            let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, centered);
            let row_at = |k: usize| &x[k * d..(k + 1) * d];
            let stdz = fit_standardizer_by(d, rows, &row_at);
            let mut ws = LbfgsWorkspace::new(d);
            let mut w = vec![0.0f64; d + 1];
            let iters = logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws,
            );
            assert!(iters > 0 && iters <= LbfgsConfig::PERCOLATOR.max_iters);
            let (f_lbfgs, g_lbfgs) = eval_obj_grad_reference(
                &w,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                LbfgsConfig::PERCOLATOR.l2,
            );
            assert!(
                norm_inf(&g_lbfgs) <= LbfgsConfig::PERCOLATOR.gtol * 10.0,
                "centered={centered}: norm_inf={}",
                norm_inf(&g_lbfgs)
            );
            // Compare against GD on the standardized matrix (200 epochs).
            let mut x_std = vec![0.0f32; rows * d];
            for r in 0..rows {
                let row = row_at(r);
                for j in 0..d {
                    x_std[r * d + j] = ((row[j] as f64 - stdz.mean[j]) * stdz.inv_std[j]) as f32;
                }
            }
            let r_std: Vec<&[f32]> = x_std.chunks_exact(d).collect();
            let w_gd = logreg_fit_reference(&r_std, &sel_y, LbfgsConfig::PERCOLATOR.l2, 200, 0.5);
            let (f_gd, _) = eval_obj_grad_reference(
                &w_gd,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                LbfgsConfig::PERCOLATOR.l2,
            );
            assert!(
                f_lbfgs <= f_gd + 1e-9,
                "centered={centered}: f_lbfgs={f_lbfgs} > f_gd={f_gd}"
            );
        }
    }

    #[test]
    fn lbfgs_warm_start_saves_evals_and_guards_bad_start() {
        let (rows, d) = (1024usize, 17usize);
        let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, false);
        let row_at = |k: usize| &x[k * d..(k + 1) * d];
        let stdz = fit_standardizer_by(d, rows, &row_at);
        let mut ws = LbfgsWorkspace::new(d);

        let mut w_cold = vec![0.0f64; d + 1];
        let cold_iters = logreg_fit_lbfgs_by(
            &mut w_cold,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );

        let mut w_warm: Vec<f64> = w_cold.iter().map(|&v| v * 0.99).collect();
        let warm_iters = logreg_fit_lbfgs_by(
            &mut w_warm,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
        assert!(
            warm_iters < cold_iters,
            "warm_iters={warm_iters} should beat cold_iters={cold_iters}"
        );

        // Terrible start with f(w) >> LN_2 triggers Guard 6 reset to 0 and matches cold start.
        let mut w_bad = vec![50.0f64; d + 1];
        let bad_iters = logreg_fit_lbfgs_by(
            &mut w_bad,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
        assert_eq!(bad_iters, cold_iters);
        assert_eq!(
            w_bad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            w_cold.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Non-finite start also resets cleanly to 0.
        let mut w_nan = vec![f64::NAN; d + 1];
        w_nan[0] = f64::INFINITY;
        let nan_iters = logreg_fit_lbfgs_by(
            &mut w_nan,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
        assert_eq!(nan_iters, cold_iters);
        assert_eq!(
            w_nan.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            w_cold.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn lbfgs_is_bit_identical_across_thread_counts() {
        let (rows, d) = (4500usize, 35usize);
        let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, false);
        let row_at = |k: usize| &x[k * d..(k + 1) * d];
        let stdz = fit_standardizer_by(d, rows, &row_at);
        let run = |nt: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .build()
                .unwrap();
            pool.install(|| {
                let mut ws = LbfgsWorkspace::new(d);
                let mut w = vec![0.0f64; d + 1];
                logreg_fit_lbfgs_by(
                    &mut w,
                    &stdz,
                    &sel_idx,
                    &sel_y,
                    &row_at,
                    &LbfgsConfig::PERCOLATOR,
                    &mut ws,
                );
                w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            })
        };
        let ref_bits = run(1);
        for nt in [2usize, 4, 8] {
            assert_eq!(run(nt), ref_bits, "threads={nt}");
        }
    }

    #[test]
    fn lbfgs_edge_cases_and_safety_guards() {
        let (rows, d) = (64usize, 5usize);
        let (x, sel_idx, sel_y) = make_eval_fixture(rows, d, false);
        let row_at = |k: usize| &x[k * d..(k + 1) * d];
        let stdz = fit_standardizer_by(d, rows, &row_at);
        let mut ws = LbfgsWorkspace::new(d);

        // Guard 2: empty rows -> w zeroed, 0 iters; max_iters == 0 -> 0 iters.
        let mut w = vec![3.0f64; d + 1];
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &[],
                &[],
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws
            ),
            0
        );
        assert_eq!(w, vec![0.0; d + 1]);
        let mut w_keep = vec![0.25f64; d + 1];
        let cfg0 = LbfgsConfig {
            max_iters: 0,
            ..LbfgsConfig::PERCOLATOR
        };
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w_keep,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                &cfg0,
                &mut ws
            ),
            0
        );
        assert_eq!(w_keep, vec![0.25; d + 1]);

        // Guard 3: all-0 / all-1 labels.
        let y0 = vec![0.0f64; rows];
        let y1 = vec![1.0f64; rows];
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &sel_idx,
                &y0,
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws
            ),
            0
        );
        assert_eq!(w[0], -20.0);
        assert!(w[1..].iter().all(|&v| v == 0.0));
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &sel_idx,
                &y1,
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws
            ),
            0
        );
        assert_eq!(w[0], 20.0);
        assert!(w[1..].iter().all(|&v| v == 0.0));

        // Guard 4: d == 0 closed-form bias.
        let empty_row = |_: usize| -> &[f32] { &[] };
        let stdz0 = fit_standardizer_by(0, rows, &empty_row);
        let mut ws0 = LbfgsWorkspace::new(0);
        let mut w0 = vec![0.0f64; 1];
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w0,
                &stdz0,
                &sel_idx,
                &sel_y,
                &empty_row,
                &LbfgsConfig::PERCOLATOR,
                &mut ws0
            ),
            0
        );
        let n_pos = sel_y.iter().filter(|&&yi| yi > 0.5).count() as f64;
        let expected_b0 = (n_pos / (rows as f64 - n_pos)).ln();
        assert!((w0[0] - expected_b0).abs() < 1e-14);

        // Guard 5: constant column weight forced to 0.0 even when warm-started non-zero.
        let mut w_const = vec![0.0f64; d + 1];
        w_const[2] = 12.5; // col 1 is constant
        logreg_fit_lbfgs_by(
            &mut w_const,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
        assert_eq!(w_const[2], 0.0);

        // Guard 7: already converged start returns 0 immediately.
        let cfg_g7 = LbfgsConfig {
            gtol: 1e-3,
            ..LbfgsConfig::PERCOLATOR
        };
        assert_eq!(
            logreg_fit_lbfgs_by(
                &mut w_const,
                &stdz,
                &sel_idx,
                &sel_y,
                &row_at,
                &cfg_g7,
                &mut ws
            ),
            0
        );

        // Guard 8 & 9: m == 0 (steepest descent only) still descends monotonically and stays finite.
        let cfg_sd = LbfgsConfig {
            m: 0,
            max_iters: 10,
            ..LbfgsConfig::PERCOLATOR
        };
        let mut w_sd = vec![0.0f64; d + 1];
        let sd_iters = logreg_fit_lbfgs_by(
            &mut w_sd, &stdz, &sel_idx, &sel_y, &row_at, &cfg_sd, &mut ws,
        );
        assert!(sd_iters > 0);
        let (f_sd, _) = eval_obj_grad_reference(&w_sd, &stdz, &sel_idx, &sel_y, &row_at, cfg_sd.l2);
        assert!(f_sd.is_finite() && f_sd < std::f64::consts::LN_2);

        // Guard 10 & 11: relative objective stall + curvature guard on duplicated rows.
        let dup_idx = vec![0u32; 32];
        let dup_y: Vec<f64> = (0..32).map(|i| (i % 2) as f64).collect();
        let stdz_dup = fit_standardizer_by(d, dup_idx.len(), &|k| row_at(dup_idx[k] as usize));
        let mut w_dup = vec![0.0f64; d + 1];
        logreg_fit_lbfgs_by(
            &mut w_dup,
            &stdz_dup,
            &dup_idx,
            &dup_y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
        assert!(w_dup.iter().all(|v| v.is_finite()));

        let cfg_ftol = LbfgsConfig {
            gtol: 1e-12,
            ftol: 1e-2,
            ..LbfgsConfig::PERCOLATOR
        };
        let mut w_ftol = vec![0.0f64; d + 1];
        let ftol_iters = logreg_fit_lbfgs_by(
            &mut w_ftol,
            &stdz,
            &sel_idx,
            &sel_y,
            &row_at,
            &cfg_ftol,
            &mut ws,
        );
        assert!(ftol_iters <= LbfgsConfig::PERCOLATOR.max_iters);
        assert!(w_ftol.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[should_panic(expected = "logreg_fit_lbfgs: 8 rows against 3 labels")]
    fn mismatched_rows_and_labels_are_rejected_rather_than_truncated() {
        let (x, y) = training_slice(8, 4);
        let row_at = |k: usize| &x[k * 4..(k + 1) * 4];
        let stdz = fit_standardizer_by(4, 8, &row_at);
        let mut ws = LbfgsWorkspace::new(4);
        let mut w = vec![0.0f64; 5];
        let idx: Vec<u32> = (0..8).collect();
        logreg_fit_lbfgs_by(
            &mut w,
            &stdz,
            &idx,
            &y[..3],
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
    }

    #[test]
    #[should_panic(expected = "logreg_fit_lbfgs: 3 weights against 4 features + bias")]
    fn mismatched_weights_len_is_rejected() {
        let (x, y) = training_slice(8, 4);
        let row_at = |k: usize| &x[k * 4..(k + 1) * 4];
        let stdz = fit_standardizer_by(4, 8, &row_at);
        let mut ws = LbfgsWorkspace::new(4);
        let mut w = vec![0.0f64; 3];
        let idx: Vec<u32> = (0..8).collect();
        logreg_fit_lbfgs_by(
            &mut w,
            &stdz,
            &idx,
            &y,
            &row_at,
            &LbfgsConfig::PERCOLATOR,
            &mut ws,
        );
    }

    /// Microbenchmark: serial GD reference (200 epochs) vs fused raw-f32 L-BFGS.
    /// Run with `cargo test -p mumdia --release -- --ignored --nocapture logreg_fit_epoch_cost`.
    #[test]
    #[ignore = "microbenchmark; meaningful only in release"]
    fn logreg_fit_epoch_cost() {
        let env = |k: &str, dflt: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dflt)
        };
        let (d, rows, epochs, reps) = (
            env("MUMDIA_BENCH_D", 387),
            env("MUMDIA_BENCH_ROWS", 60_000),
            env("MUMDIA_BENCH_EPOCHS", 200),
            env("MUMDIA_BENCH_REPS", 3).max(1),
        );
        let (x, y) = training_slice(rows, d);
        let r: Vec<&[f32]> = x.chunks_exact(d).collect();
        let row_at = |k: usize| &x[k * d..(k + 1) * d];
        let idx: Vec<u32> = (0..rows as u32).collect();
        let stdz = fit_standardizer_by(d, rows, &row_at);
        let mut ws = LbfgsWorkspace::new(d);
        let time_gd = || {
            let t = std::time::Instant::now();
            let w = logreg_fit_reference(&r, &y, LbfgsConfig::PERCOLATOR.l2, epochs, 0.5);
            (t.elapsed().as_secs_f64(), w)
        };
        let mut time_lbfgs = || {
            let mut w = vec![0.0f64; d + 1];
            let t = std::time::Instant::now();
            let iters = logreg_fit_lbfgs_by(
                &mut w,
                &stdz,
                &idx,
                &y,
                &row_at,
                &LbfgsConfig::PERCOLATOR,
                &mut ws,
            );
            (t.elapsed().as_secs_f64(), w, iters)
        };
        let (mut olds, mut news) = (Vec::new(), Vec::new());
        for rep in 0..reps {
            let ((t_old, _), (t_new, w_new, iters)) = if rep % 2 == 0 {
                (time_gd(), time_lbfgs())
            } else {
                let b = time_lbfgs();
                let a = time_gd();
                (a, b)
            };
            let (f_new, g_new) = eval_obj_grad_reference(
                &w_new,
                &stdz,
                &idx,
                &y,
                &row_at,
                LbfgsConfig::PERCOLATOR.l2,
            );
            assert!(f_new.is_finite() && norm_inf(&g_new) <= 1e-5);
            println!(
                "  rep {rep}: gd({epochs}) {t_old:.3} s, lbfgs({iters} iters) {t_new:.3} s ({:.2}x)",
                t_old / t_new
            );
            olds.push(t_old);
            news.push(t_new);
        }
        let lo = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "logreg_fit {rows} rows x {d} features, {} rayon threads, {reps} reps: \
             gd {:.3} s (spread {:.2}x), lbfgs {:.3} s (spread {:.2}x), best-of ratio {:.2}x",
            rayon::current_num_threads(),
            lo(&olds),
            hi(&olds) / lo(&olds),
            lo(&news),
            hi(&news) / lo(&news),
            lo(&olds) / lo(&news)
        );
    }

    /// Microbenchmark comparing `percolator_lite_parent` (parallel folds + `xtr` + serial GD)
    /// against `percolator_lite` (in-place raw f32 + warm-started L-BFGS).
    /// Run with `cargo test -p mumdia --release -- --ignored --nocapture percolator_lite_fold_cost`.
    #[test]
    #[ignore = "microbenchmark; meaningful only in release"]
    fn percolator_lite_fold_cost() {
        let env = |k: &str, dflt: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dflt)
        };
        let (n, d, folds, num_iter, reps) = (
            env("MUMDIA_BENCH_ROWS", 30_000),
            env("MUMDIA_BENCH_D", 387),
            env("MUMDIA_BENCH_FOLDS", 3),
            env("MUMDIA_BENCH_ITERS", 10),
            env("MUMDIA_BENCH_REPS", 3).max(1),
        );
        let (features, is_decoy, key, init) = crafted_population(n, d);
        let mk = || RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &key,
            init_score: &init,
            folds,
            num_iter,
            train_fdr: 0.05,
        };
        let time = |f: &dyn Fn() -> Vec<f64>| {
            let t = std::time::Instant::now();
            let v = f();
            (t.elapsed().as_secs_f64(), v)
        };
        let old = || percolator_lite_parent(mk());
        let new = || percolator_lite(mk());
        let (mut olds, mut news) = (Vec::new(), Vec::new());
        for rep in 0..reps {
            let (a, b) = if rep % 2 == 0 {
                (time(&old), time(&new))
            } else {
                let b = time(&new);
                let a = time(&old);
                (a, b)
            };
            let gap_old = mean_target_decoy_gap(&a.1, &is_decoy);
            let gap_new = mean_target_decoy_gap(&b.1, &is_decoy);
            assert!(b.1.iter().all(|v| v.is_finite()));
            println!(
                "  rep {rep} ({}): parent {:.3} s (gap {gap_old:.4}), lbfgs {:.3} s (gap {gap_new:.4}, {:.2}x)",
                if rep % 2 == 0 {
                    "baseline first"
                } else {
                    "new first"
                },
                a.0,
                b.0,
                a.0 / b.0
            );
            olds.push(a.0);
            news.push(b.0);
        }
        let lo = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "percolator_lite {n} PSMs x {d} features, {folds} folds x {num_iter} iters, \
             {} rayon threads, {reps} reps: parent {:.3} s (spread {:.2}x), lbfgs {:.3} s \
             (spread {:.2}x), best-of ratio {:.2}x",
            rayon::current_num_threads(),
            lo(&olds),
            hi(&olds) / lo(&olds),
            lo(&news),
            hi(&news) / lo(&news),
            lo(&olds) / lo(&news)
        );
    }

    #[test]
    fn separates_targets_from_decoys() {
        // targets have high feature[0], decoys low, plus noise
        let mut features = FeatureMatrix::with_capacity(200, 2);
        let mut is_decoy = Vec::new();
        let mut cid = Vec::new();
        let mut init = Vec::new();
        for i in 0..200 {
            let decoy = i % 2 == 0;
            let base = if decoy { 0.0 } else { 3.0 };
            let noise = ((i * 7 % 5) as f64) * 0.1;
            features.push(base + noise);
            features.push(noise);
            is_decoy.push(decoy);
            cid.push(i as u32);
            init.push(base + noise); // init score already discriminates
        }
        let features = features.finish().unwrap();
        let s = percolator_lite(RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &cid,
            init_score: &init,
            folds: 3,
            num_iter: 5,
            train_fdr: 0.05,
        });
        // mean target score should exceed mean decoy score
        let (mut ts, mut tn, mut ds, mut dn) = (0.0, 0, 0.0, 0);
        for i in 0..s.len() {
            if is_decoy[i] {
                ds += s[i];
                dn += 1;
            } else {
                ts += s[i];
                tn += 1;
            }
        }
        assert!(ts / tn as f64 > ds / dn as f64);
    }
    /// The decoy-fraction cut stops at the decoy that completes the requested share, and the
    /// targets above it are kept whatever their number.
    #[test]
    fn the_decoy_cut_keeps_rows_down_to_the_requested_decoy_share() {
        // Scores descending by index: T T D T D T D D (decoys at 2, 4, 6, 7).
        let scores = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let dec = [false, false, true, false, true, false, true, true];
        let m = prefilter_decoy_cut_mask(&scores, &dec, 0.5);
        assert_eq!(m, [true, true, true, true, true, false, false, false]);
        let all = prefilter_decoy_cut_mask(&scores, &dec, 1.0);
        assert_eq!(all.iter().filter(|&&k| k).count(), 8);
        let none = prefilter_decoy_cut_mask(&scores, &dec, 0.0);
        assert!(none.iter().all(|&k| !k));
    }

    /// Transcribed reference sort for `prefilter_decoy_cut_mask`.
    fn prefilter_decoy_cut_mask_ref(
        scores: &[f64],
        is_decoy: &[bool],
        keep_decoys: f64,
    ) -> Vec<bool> {
        let mut order: Vec<u32> = (0..scores.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| {
            crate::stats::cmp_desc_nan_last_f64(scores[a as usize], scores[b as usize])
                .then(a.cmp(&b))
        });
        let n_dec = is_decoy.iter().filter(|&&d| d).count();
        let want = prefilter_decoys_kept(n_dec, keep_decoys);
        let mut mask = vec![false; scores.len()];
        let mut seen = 0usize;
        for i in order {
            if seen >= want {
                break;
            }
            mask[i as usize] = true;
            if is_decoy[i as usize] {
                seen += 1;
            }
        }
        mask
    }

    #[test]
    fn prefilter_decoy_cut_radix_matches_sort_on_ties_signed_zero_nan_and_edges() {
        // Verify exact key bijection including `+0.0 < -0.0` and `NaN` last.
        let special = [
            f64::INFINITY,
            f64::MAX,
            1.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            0.0,
            -0.0,
            f64::from_bits(0x8000_0000_0000_0001),
            -1.0,
            f64::MIN,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for (i, &a) in special.iter().enumerate() {
            for (j, &b) in special.iter().enumerate() {
                assert_eq!(
                    desc_nan_last_key(a).cmp(&desc_nan_last_key(b)),
                    crate::stats::cmp_desc_nan_last_f64(a, b),
                    "pair ({i}, {j}) = ({a:?}, {b:?})"
                );
            }
        }
        assert!(desc_nan_last_key(0.0) < desc_nan_last_key(-0.0));
        assert_eq!(desc_nan_last_key(f64::NAN), u64::MAX);

        // Heavy ties, signed zero ties, +/-inf, NaNs, and target below worst decoy at keep=1.0.
        let scores = vec![
            f64::NEG_INFINITY, // 0: target strictly below worst decoy? wait decoy at 5 has NaN
            -0.0,              // 1: decoy
            0.0,               // 2: target (+0.0 strictly before -0.0!)
            0.0,               // 3: decoy
            -0.0,              // 4: target
            f64::INFINITY,     // 5: target
            f64::INFINITY,     // 6: decoy
            f64::NAN,          // 7: target
            1.5,               // 8: decoy
            1.5,               // 9: target
            1.5,               // 10: decoy
            -1.5,              // 11: decoy
            -1.5,              // 12: target
        ];
        let is_decoy = vec![
            false, true, false, true, false, false, true, false, true, false, true, true, false,
        ];
        for keep in [0.0, 0.01, 0.25, 0.5, 0.75, 1.0] {
            let want = prefilter_decoy_cut_mask_ref(&scores, &is_decoy, keep);
            let got = prefilter_decoy_cut_mask(&scores, &is_decoy, keep);
            assert_eq!(got, want, "keep={keep}");
            for threads in [1usize, 2, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let par_got = pool.install(|| prefilter_decoy_cut_mask(&scores, &is_decoy, keep));
                assert_eq!(par_got, want, "keep={keep} threads={threads}");
            }
        }
        // Target strictly below worst decoy is dropped even when keep_decoys == 1.0.
        let low_t = [10.0, 5.0, 1.0, 0.5, -1.0];
        let low_d = [false, true, false, true, false];
        assert_eq!(
            prefilter_decoy_cut_mask(&low_t, &low_d, 1.0),
            vec![true, true, true, true, false]
        );
        // No decoys and empty input.
        assert_eq!(
            prefilter_decoy_cut_mask(&[1.0, 2.0], &[false, false], 1.0),
            vec![false, false]
        );
        assert!(prefilter_decoy_cut_mask(&[], &[], 0.5).is_empty());

        // Tie-scan helper directly on an all-tied vector (exercises 4-pass tie-scan path).
        let tied = vec![-0.0f64; 17];
        let tied_dec = (0..17).map(|i| i % 2 == 1).collect::<Vec<_>>();
        let key = desc_nan_last_key(-0.0);
        assert_eq!(tie_scan_decoy_idx(&tied, &tied_dec, key, 0), 1);
        assert_eq!(tie_scan_decoy_idx(&tied, &tied_dec, key, 3), 7);
        assert_eq!(tie_scan_decoy_idx(&tied, &tied_dec, key, 7), 15);
    }

    #[test]
    fn prefilter_confident_targets_and_best_single_column_are_bit_identical_across_threads() {
        // Check `fdr_passing_threshold` vs `target_decoy_q_split` on ties, NaN, inf, empty.
        let n = 80usize;
        let fold_of: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
        let is_decoy: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
        let init: Vec<f64> = (0..n)
            .map(|i| match i % 13 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => 0.0,
                4 => -0.0,
                k if !is_decoy[i] => 10.0 + (k as f64) * 0.5,
                k => 1.0 + (k as f64) * 0.25,
            })
            .collect();
        let alt: Vec<f64> = (0..n)
            .map(|i| {
                if is_decoy[i] {
                    0.0
                } else {
                    20.0 + (i % 5) as f64
                }
            })
            .collect();

        for test_fold in 0..3u32 {
            let outside: Vec<u32> = fold_of
                .iter()
                .enumerate()
                .filter(|(_, &f)| f != test_fold)
                .map(|(i, _)| i as u32)
                .collect();
            let dec_out: Vec<bool> = outside.iter().map(|&i| is_decoy[i as usize]).collect();
            let ref_count = |sc: &[f64]| -> Vec<bool> {
                let s: Vec<f64> = outside.iter().map(|&i| sc[i as usize]).collect();
                let q = target_decoy_q_split(&s, &dec_out);
                (0..outside.len())
                    .map(|k| !dec_out[k] && q[k] <= PREFILTER_LOOSEST_FDR)
                    .collect()
            };
            for sc in [&init[..], &alt[..]] {
                let pass_ref = ref_count(sc);
                let n_ref = pass_ref.iter().filter(|&&b| b).count();
                let got = fdr_passing_threshold(
                    &fold_of,
                    test_fold,
                    outside.len(),
                    &is_decoy,
                    sc,
                    PREFILTER_LOOSEST_FDR,
                );
                if n_ref == 0 {
                    assert!(got.is_none());
                } else {
                    let (n_got, thr) = got.unwrap();
                    assert_eq!(n_got, n_ref);
                    for (k, &idx) in outside.iter().enumerate() {
                        let pred = !is_decoy[idx as usize] && rank_key(sc[idx as usize]) >= thr;
                        assert_eq!(pred, pass_ref[k], "fold={test_fold} k={k}");
                    }
                }
            }
            let stride = 3usize;
            let train_init: Vec<u32> = outside.iter().copied().step_by(stride).collect();
            let pass_alt = ref_count(&alt);
            let pass_init = ref_count(&init);
            let (win_start, win_pass) = if pass_alt.iter().filter(|&&b| b).count()
                > pass_init.iter().filter(|&&b| b).count()
            {
                ("log_seed_hyperscore", pass_alt)
            } else {
                ("prelim_score", pass_init)
            };
            let mut want_idx = train_init.clone();
            want_idx.extend(
                (0..outside.len())
                    .filter(|&k| win_pass[k] && k % stride != 0)
                    .map(|k| outside[k]),
            );
            want_idx.sort_unstable();
            let got = prefilter_confident_targets(
                &init,
                Some(&alt),
                &is_decoy,
                &fold_of,
                test_fold,
                outside.len(),
                train_init,
                stride,
            );
            if win_pass.iter().filter(|&&b| b).count() < 10 {
                assert!(got.is_none());
            } else {
                let (s_got, idx_got) = got.unwrap();
                assert_eq!(s_got, win_start);
                assert_eq!(idx_got, want_idx);
            }
        }
        assert!(fdr_passing_threshold(&[], 0, 0, &[], &[], 0.1).is_none());

        // Check `best_single_column_by` against reference on +0.0/-0.0, ties, non-finite, and threads.
        let rows = 120usize;
        let d = 5usize;
        let mut mat = FeatureMatrix::with_capacity(rows, d);
        let dec: Vec<bool> = (0..rows).map(|i| i % 5 == 0).collect();
        for (i, &is_dec) in dec.iter().enumerate().take(rows) {
            let t = !is_dec;
            let f0 = 1.0f32; // constant (inv_std = 0)
            let f1 = if i == 0 {
                f32::NAN
            } else if t {
                if i % 2 == 0 {
                    0.0
                } else {
                    -0.0
                }
            } else {
                -5.0
            };
            let f2 = if t { -10.0 - (i % 3) as f32 } else { 10.0 }; // descending wins
            let f3 = if t { 10.0 } else { -10.0 }; // ties f2 in magnitude
            let f4 = if i == 3 {
                f32::INFINITY
            } else if t {
                -20.0
            } else {
                5.0
            };
            mat.push_row(&[f0, f1, f2, f3, f4]);
        }
        let mat = mat.finish().unwrap();
        let inv_std = [0.0, 1.0, 1.0, 1.0, 1.0];
        let row_at = |k: usize| mat.row(k);
        let col_ref = |j: usize, sign: f64| -> Vec<f64> {
            (0..rows).map(|k| sign * row_at(k)[j] as f64).collect()
        };
        let mut best_ref = (0usize, usize::MAX, 1.0f64);
        for (j, &inv) in inv_std.iter().enumerate().take(d) {
            if inv <= 0.0 {
                continue;
            }
            for sign in [1.0, -1.0] {
                let c = confident_targets(&col_ref(j, sign), &dec, 0.1);
                if (c, std::cmp::Reverse(j), sign > 0.0)
                    > (best_ref.0, std::cmp::Reverse(best_ref.1), best_ref.2 > 0.0)
                {
                    best_ref = (c, j, sign);
                }
            }
        }
        let want_col = (best_ref.0 > 0).then(|| col_ref(best_ref.1, best_ref.2));
        let want_bits = want_col
            .as_ref()
            .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        for threads in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| best_single_column_by(d, &row_at, &inv_std, &dec, 0.1));
            let got_bits = got
                .as_ref()
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(got_bits, want_bits, "threads={threads}");
        }
    }
}
