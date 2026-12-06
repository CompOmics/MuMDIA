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

    pub fn iter_rows(&self) -> impl Iterator<Item = &[f32]> {
        self.values.chunks_exact(self.n_features.max(1))
    }
}

/// Column mean/std over a SUBSET of rows (guarded; std < 1e-9 -> 1.0). Fitting the
/// scaler on the training fold only avoids leaking test-fold statistics into the
/// standardization.
fn fit_standardizer(x: &FeatureMatrix, idx: &[u32]) -> (Vec<f64>, Vec<f64>) {
    let d = x.n_features();
    let n = idx.len().max(1) as f64;
    // Parallel over column bands; every column is still one left-fold over `idx` in order,
    // so both vectors are bit-identical to the serial row loop.
    let mut mean = vec![0.0; d];
    mean.par_chunks_mut(GRAD_BAND)
        .enumerate()
        .for_each(|(b, band)| {
            let j0 = b * GRAD_BAND;
            for &i in idx {
                let row = &x.row(i as usize)[j0..j0 + band.len()];
                for (m, v) in band.iter_mut().zip(row) {
                    *m += *v as f64;
                }
            }
        });
    for m in &mut mean {
        *m /= n;
    }
    let mut std = vec![0.0; d];
    std.par_chunks_mut(GRAD_BAND)
        .zip(mean.par_chunks(GRAD_BAND))
        .enumerate()
        .for_each(|(b, (band, mean))| {
            let j0 = b * GRAD_BAND;
            for &i in idx {
                let row = &x.row(i as usize)[j0..j0 + band.len()];
                for ((s, v), m) in band.iter_mut().zip(row).zip(mean) {
                    let dd = *v as f64 - *m;
                    *s += dd * dd;
                }
            }
        });
    for s in &mut std {
        *s = (*s / n).sqrt();
        if *s < 1e-9 {
            *s = 1.0;
        }
    }
    (mean, std)
}

/// A standardised value as f32, saturating at the f32 range: a test-fold value far outside
/// the training fold's spread can exceed it, `as f32` then gives an infinity, and a zero
/// weight times that infinity is a NaN score. Bit-identical for every value in range.
#[inline]
fn narrow_std(z: f64) -> f32 {
    z.clamp(f32::MIN as f64, f32::MAX as f64) as f32
}

/// Standardise one row into `out`, which must be exactly as wide as `row`. The
/// subtraction and division are f64; the result is kept f32 because `xtr` below holds one
/// standardised copy of the training slice, and that copy is as large as the matrix
/// itself.
///
/// Writing into a caller-provided slice rather than appending to a `Vec` is what lets the
/// whole standardised training matrix be filled by `par_chunks_mut`: rows are independent
/// (each value is a function of its own cell, the column mean and the column std), so the
/// parallel fill writes the same bits in the same places as the serial append did.
#[inline]
fn std_row_into(row: &[f32], mean: &[f64], std: &[f64], out: &mut [f32]) {
    for (j, o) in out.iter_mut().enumerate() {
        *o = narrow_std((row[j] as f64 - mean[j]) / std[j]);
    }
}

/// Score a row through the standardizer without materialising it.
///
/// The f32 narrowing is kept: `score_row(w, &std_row(..))` scored the standardised value
/// AFTER it had been rounded to f32, so computing the product from the f64 quotient
/// instead would change the last bits of every test-fold score.
#[inline]
fn score_std_row(w: &[f64], row: &[f32], mean: &[f64], std: &[f64]) -> f64 {
    let mut z = w[0];
    for j in 0..row.len() {
        let v = narrow_std((row[j] as f64 - mean[j]) / std[j]);
        z += w[j + 1] * v as f64;
    }
    z
}

/// Columns per gradient band: 16 f32 = 64 B, the size of one cache line. That BOUNDS the
/// over-fetch of phase 2b at 2x; it does not remove it, and the earlier claim here that "a
/// band uses every byte it fetches" holds only where the row stride is a multiple of 64,
/// which at the shipped feature count it is not. The stride is 387 * 4 = 1548 B and
/// 1548 mod 64 = 12, so successive row starts walk the residues of gcd(1548, 64) = 4 and
/// land on a line boundary once every 16 rows; the other 15 straddle two lines. Expected
/// lines per band-row is 1/16 + 15/16 * 2 = 1.94, so a band moves about 1.94x its payload.
///
/// What the width actually trades is that over-fetch, roughly 1 + 16 / GRAD_BAND, against
/// the task count, ceil(d / GRAD_BAND). At d = 387: 8 gives 49 tasks at ~3x over-fetch, 16
/// gives 25 at ~2x, 32 gives 13 at ~1.5x, 64 gives 7 at ~1.25x -- and 25 tasks is already
/// fewer than this machine's 32 threads, so neither end of that trade is free.
///
/// Swept rather than argued (`logreg_fit_epoch_cost` below, 300,000 x 387 x 5 epochs, best
/// of 3 interleaved repeats, i9-13900KS, 32 rayon threads; the serial control arm read
/// 0.500-0.517 s in all four builds, so the four are comparable): two-phase 0.144 s at
/// GRAD_BAND 8, 0.101 s at 16, 0.123 s at 32, 0.160 s at 64. 16 is the measured optimum, so
/// the constant stands even though the reasoning that first justified it did not. The band
/// width cannot change any result: each column is a left-fold over rows in ascending order
/// whatever band it lands in.
const GRAD_BAND: usize = 16;

/// Logistic regression by full-batch gradient descent with L2. Weight[0] = bias.
///
/// Each epoch runs in two phases, and the split is what makes the epoch parallel without
/// moving a bit. The one-pass form it replaces was a single serial loop over training
/// rows, and it was serial all the way down: `z` is a left-fold into one f64 accumulator,
/// which rustc can neither reassociate into independent accumulators nor vectorise, so
/// every one of the `d` terms costs a full scalar add latency (~3 cycles on Zen 4) while
/// the independent multiplies hide behind it. At the pooled-experiment scale this kernel
/// runs at (~1.2M training rows x 387 features x `num_iter` 10 x `epochs` 200 = 2,000
/// full passes per fold) that chain alone is ~1.4e9 cycles per epoch, and the only source
/// of threads in the whole rescorer was `percolator_lite`'s parallel map over `folds`,
/// which defaults to 3. Three cores of a 64-core machine, for ~15 minutes per fold.
///
/// Phase 1 computes the per-row residual `err = sigmoid(z) - y`. Rows are independent, so
/// this parallelises over rows with no reordering at all: every row keeps its own strict
/// ascending-`j` fold for `z`, so `z`, `p` and `err` are bit-for-bit what they were.
///
/// Phase 2 folds the residuals into the gradient. `grad[0]` stays ONE serial left-fold
/// over the rows in ascending order, because that is the order it accumulated in before
/// and it is ~1 ms; it must not be parallelised. `grad[j+1]` is a separate left-fold per
/// column, and the columns are independent, so it parallelises over COLUMNS: each band
/// walks the rows in the same ascending order and adds the same terms to the same
/// accumulator in the same sequence. No sum is reordered anywhere in either phase.
///
/// The cost is more than the "one extra streaming pass over the training slice" an earlier
/// version of this comment claimed. Phase 1 reads the slice to produce `err` and phase 2b
/// reads it again to fold, which is the two passes; but phase 2b also re-reads the whole
/// `rows` pointer vector and the whole `errs` column ONCE PER BAND, so both are read
/// `ceil(d / GRAD_BAND)` = 25 times per epoch at the shipped feature count. At a real
/// 2.09M-row fold (the six-run Astral pool at 3 folds) that is 25 x 33.4 MB of fat
/// pointers plus 25 x 16.7 MB of residuals, 1.25 GB, on top of two 3.23 GB matrix passes:
/// 7.7 GB per epoch against the serial form's 3.28 GB, so 2.4x the DRAM traffic and not
/// the 2x this comment used to say. It is still a win because the serial form cannot use
/// more than one core of that bandwidth, but it is the reason the measured speedup is well
/// under the core count and falls as the slice grows.
///
/// Two ways out, neither taken here: fusing the two phases over L3-sized row blocks halves
/// the matrix traffic (legal, since a per-column fold over consecutive row blocks adds the
/// same terms in the same order), and indexing a flat training matrix instead of taking
/// `&[&[f32]]` would remove the pointer vector entirely -- `percolator_lite` already has
/// `xtr` flat and builds the pointers only to express the positive-set subset.
///
/// Measured by `logreg_fit_epoch_cost` below on an i9-13900KS (8 P + 16 E cores,
/// dual-channel DDR5), release, 32 rayon threads, 387 features, best of 3 interleaved
/// repeats: 6.1x at 4,000 rows, 8.5x at 16,000, 5.1x at 60,000, 5.1x at 300,000 (serial
/// 103 ms/epoch, two-phase 20 ms/epoch) and 4.9x at 1,000,000. An earlier single-shot run
/// of this fixture recorded 5.3x / 4.4x / 2.7-4.3x / 3.2x at the first four sizes; the
/// serial arm reproduces to 1% (104 against 103 ms/epoch), so it was the two-phase arm
/// that was mistimed, which is why every arm is now repeated and interleaved. The
/// 1,000,000-row point is the least trustworthy of the five (spread 1.8x across repeats
/// against 1.02-1.10x at the smaller sizes).
///
/// The gain does fall as the slice grows, and the ceiling is bandwidth: at 300,000 rows the
/// two-phase epoch moves 2 x 464 MB of matrix plus 25 x 7.2 MB of pointers and residuals in
/// 20 ms, 55 GB/s, and at 1,000,000 rows 3.70 GB in 69 ms, 53 GB/s -- the same ceiling
/// twice, which is about all this desktop's two channels have. Extrapolating the serial arm
/// corroborates the size of the problem: 103 ms/epoch at 300,000 x 387 scales to ~415 ms at
/// a real ~1.2M-row fold, so ~14 min for the 2,000 epochs of one fold. A many-channel
/// server should land above these ratios and this fixture cannot show that.
fn logreg_fit(rows: &[&[f32]], y: &[f64], l2: f64, epochs: usize, lr: f64) -> Vec<f64> {
    let d = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut w = vec![0.0f64; d + 1];
    if rows.is_empty() {
        return w;
    }
    // The one-pass form `zip`ped `rows` with `y` and so silently stopped at the shorter of
    // the two, while still dividing the gradient by `rows.len()`: a short `y` produced a
    // fitted model rather than an error. Every caller pushes the two in lockstep, so the
    // condition is a caller bug and not a shape to support; assert it rather than
    // entrenching the truncation. (Checked after the empty-`rows` early return above, which
    // both forms take before they look at `y` at all.)
    assert_eq!(
        rows.len(),
        y.len(),
        "logreg_fit: {} rows against {} labels",
        rows.len(),
        y.len()
    );
    let n = rows.len() as f64;
    let mut errs = vec![0.0f64; rows.len()];
    let mut grad = vec![0.0f64; d];
    for _ in 0..epochs {
        // Phase 1: per-row residual, parallel over rows.
        let wv: &[f64] = &w;
        let (w0, wf) = (wv[0], &wv[1..]);
        rows.par_iter()
            .zip(y.par_iter())
            .zip(errs.par_iter_mut())
            .for_each(|((r, &yi), e)| {
                let r = &r[..d];
                let mut z = w0;
                for (wj, rj) in wf.iter().zip(r) {
                    z += *wj * *rj as f64;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                *e = p - yi;
            });
        // Phase 2a: the bias gradient, serial and in row order. Do not parallelise.
        let mut grad0 = 0.0f64;
        for &e in &errs {
            grad0 += e;
        }
        // Phase 2b: one independent left-fold per feature column, parallel over bands.
        // The accumulators are a LOCAL array written back once, not the `grad` slice
        // itself: a band is 16 f64 = 128 B, so neighbouring bands share the cache lines at
        // their boundaries, and accumulating straight into `grad` made every one of the
        // `rows * 16` adds an invalidation of another thread's line. Measured on the
        // 60,000 x 387 fixture below, that false sharing alone was the difference between
        // 3.4x slower than the serial fit and faster than it.
        grad.par_chunks_mut(GRAD_BAND)
            .enumerate()
            .for_each(|(b, out)| {
                let (j0, j1) = (b * GRAD_BAND, b * GRAD_BAND + out.len());
                let mut local = [0.0f64; GRAD_BAND];
                let acc = &mut local[..out.len()];
                for (r, &e) in rows.iter().zip(&errs) {
                    for (a, v) in acc.iter_mut().zip(&r[j0..j1]) {
                        *a += e * *v as f64;
                    }
                }
                out.copy_from_slice(acc);
            });
        w[0] -= lr * grad0 / n;
        for j in 0..d {
            w[j + 1] -= lr * (grad[j] / n + l2 * w[j + 1]);
        }
    }
    w
}

fn score_row(w: &[f64], r: &[f32]) -> f64 {
    let mut z = w[0];
    for j in 0..r.len() {
        z += w[j + 1] * r[j] as f64;
    }
    z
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

    // Folds are independent: each fits its own scaler + weights on its training rows and
    // scores only its own (disjoint) test set. Standardization is fit on the TRAIN fold
    // only (no test leakage), which is why each fold owns its scaler.
    //
    // They run ONE AT A TIME. A parallel map over folds used to be the only source of
    // threads in this rescorer, and the price was that every fold's standardised training
    // copy was live at once. A training copy is `(folds - 1) / folds` of the matrix, so
    // `folds` of them is `folds - 1` matrices and the old peak was the matrix plus that:
    // `folds` x the matrix exactly, not the "(1 + folds) x" several places still say. With
    // the default 3 folds, 4.85 + 3 x 3.23 = 14.55 GB on a six-run Astral pool of 3,133,636
    // PSMs x 387 features (3.00x), and 53.8 GB at 11.6M PSMs.
    //
    // Sequentially it is the matrix plus ONE copy, `1 + (folds - 1) / folds` x the matrix:
    // 1.50x at 2 folds, 1.67x at 3, 1.80x at 5, approaching 2x and never above it. That is
    // 8.08 GB and 29.9 GB on the two pools above, a saving of 6.47 and 23.9 GB, and the
    // point is that the peak no longer grows with `folds` at all. Independently verified at
    // 300,000 x 387: folds=3 1,385 -> 767 MB, folds=5 2,308 -> 829 MB.
    // `train_idx`/`test_idx`, `mean`/`std`, `train_scores` and the `rows` pointer vector
    // become single-copy at the same time. What makes this affordable is that `logreg_fit`
    // and the per-row maps below are parallel in their own right, so one fold already
    // saturates the machine; before that change this would have been 3x the wall.
    //
    // The wall-clock trade is conditional in principle and the memory saving is not: this
    // arrangement is faster only where the per-fold speedup beats `folds`, because the old
    // one got exactly `folds`-way parallelism for free. In practice, on this fixture, it
    // wins everywhere measured. `percolator_lite_fold_cost` below, against a transcription
    // of the PARENT commit's production code, i9-13900KS, 32 rayon threads, 387 features,
    // 200,000 PSMs (training slices 206-310 MB, nothing cache-resident), best of 3
    // interleaved repeats:
    //
    //     folds   num_iter 2   num_iter 10 (the shipped `rescore.num_iter`)
    //     3       1.91x        2.03x
    //     5       1.31x        1.30x
    //
    // and on the same fixture at 30,000 PSMs, num_iter 10: 6.16x / 3.82x / 2.17x at 2 / 3 /
    // 5 folds (at num_iter 2: 5.82x / 3.46x / 1.89x). The implied per-fold speedup is
    // consistent across the two fold counts -- 107.4 s of parent against 3 x 17.6 s here at
    // 3 folds, 135.8 against 5 x 20.9 at 5, so about 6.1x and 6.5x -- and it beats both.
    //
    // Three earlier numbers are WITHDRAWN. "1.51x at 3 folds, 0.91x at 5" and "0.24x at 5
    // folds" on the 30,000-PSM fixture were single shots against a reference arm that was
    // NOT the parent: it reintroduced a `Vec<Vec<f32>>` the parent had already removed. That
    // arm measured 1.03x the parent's
    // wall at 3 folds but 1.56x at 5 (211.6 s against 135.8), so it inflated exactly the
    // configuration where the change is weakest. It also perturbs the arm it is compared
    // against: at 5 folds it keeps ~800,000 live heap blocks, and the interleaved sequential
    // arm then varied 124-212 s against 104-105 s when the baseline is the parent. And
    // `MUMDIA_BENCH_ITERS` defaulted to 2 against a shipped `num_iter` of 10. The
    // L3-thrashing story told to explain the 0.24x was explaining a noise artifact:
    // repeated and interleaved, that exact configuration reads 1.89x. `num_iter` does move
    // the answer in the predicted direction, because the per-fold serial remainder is paid
    // once per fold whatever `num_iter` is and so costs relatively more when the fit is
    // short, but by 6% at 3 folds and by nothing at 5 -- not by a change of sign.
    //
    // This remains a microbenchmark of one kernel on one desktop: nothing here measures
    // `mumdia rescore` on a real competed table. A machine with more memory channels should
    // sit above these ratios, since the fitter is bandwidth-bound (see `logreg_fit`).
    //
    // What this also costs is the serial remainder (the tied-block walk in
    // `target_decoy_q`, the positive-set build, the bias fold, `fit_standardizer`), which
    // no longer overlaps across folds: a few seconds per fold against a fit measured in
    // minutes.
    let mut final_score = inp.init_score.to_vec();
    for test_fold in 0..folds {
        let mut train_idx: Vec<u32> = Vec::new();
        let mut test_idx: Vec<u32> = Vec::new();
        for (i, f) in fold_of.iter().enumerate() {
            if *f as usize == test_fold {
                test_idx.push(i as u32);
            } else {
                train_idx.push(i as u32);
            }
        }
        if train_idx.is_empty() || test_idx.is_empty() {
            continue;
        }
        let (mean, std) = fit_standardizer(inp.features, &train_idx);
        // Standardized train matrix: ONE flat allocation of `train_rows * d`, row-major.
        // It used to be a `Vec<Vec<f32>>`, which is one heap block per training row -- the
        // exact layout the comment on `FeatureMatrix` records was removed from the matrix
        // itself, surviving one level down. At experiment scale (11.6M PSMs) that was
        // ~7.7M live blocks per fold; now it is one. Same values, same order, so the fit
        // is bit-identical.
        let mut xtr: Vec<f32> = vec![0.0; train_idx.len().saturating_mul(d)];
        xtr.par_chunks_mut(d.max(1))
            .zip(train_idx.par_iter())
            .for_each(|(out, &i)| std_row_into(inp.features.row(i as usize), &mean, &std, out));
        let xrow = |k: usize| -> &[f32] { &xtr[k * d..(k + 1) * d] };
        let mut train_scores: Vec<f64> = train_idx
            .iter()
            .map(|&i| inp.init_score[i as usize])
            .collect();
        // The training fold's labels, gathered once. The q kernel used to be handed a
        // freshly zipped `Vec<(f64, bool)>` of the scores and these labels on every
        // iteration: a 16-byte-per-row buffer, allocated outside the loop and so resident
        // for the whole fit, whose only job was to pair two columns the fold already has.
        let train_decoy: Vec<bool> = train_idx
            .iter()
            .map(|&i| inp.is_decoy[i as usize])
            .collect();
        let mut w = vec![0.0; d + 1];
        for _ in 0..inp.num_iter.max(1) {
            let q = target_decoy_q_split(&train_scores, &train_decoy);
            // positive set: confident targets; negatives: all decoys
            let mut rows: Vec<&[f32]> = Vec::new();
            let mut ys: Vec<f64> = Vec::new();
            let mut n_pos = 0;
            for (k, &decoy) in train_decoy.iter().enumerate() {
                if decoy {
                    rows.push(xrow(k));
                    ys.push(0.0);
                } else if q[k] <= inp.train_fdr {
                    rows.push(xrow(k));
                    ys.push(1.0);
                    n_pos += 1;
                }
            }
            // fallback: if too few confident targets, take the top-scoring half
            if n_pos < 10 {
                let mut order: Vec<u32> = (0..train_idx.len() as u32).collect();
                order.sort_by(|&a, &b| {
                    crate::stats::cmp_desc_nan_last_f64(
                        train_scores[a as usize],
                        train_scores[b as usize],
                    )
                });
                let take = (train_idx.len() / 2).max(1);
                rows.clear();
                ys.clear();
                for (rank, &k) in order.iter().enumerate() {
                    if train_decoy[k as usize] {
                        rows.push(xrow(k as usize));
                        ys.push(0.0);
                    } else if rank < take {
                        rows.push(xrow(k as usize));
                        ys.push(1.0);
                    }
                }
            }
            w = logreg_fit(&rows, &ys, 1e-3, 200, 0.5);
            // One independent score per training row; the parallel map is an indexed
            // rayon collect, so the output order and every value are unchanged.
            train_scores = (0..train_idx.len())
                .into_par_iter()
                .map(|k| score_row(&w, xrow(k)))
                .collect();
        }
        // score the held-out test fold with this fold's scaler + weights
        let scored: Vec<f64> = test_idx
            .par_iter()
            .map(|&i| score_std_row(&w, inp.features.row(i as usize), &mean, &std))
            .collect();
        // A scatter onto this fold's own (disjoint) test rows, so doing it here rather
        // than after every fold has finished cannot move a value.
        for (&i, s) in test_idx.iter().zip(scored) {
            final_score[i as usize] = s;
        }
    }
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
    let mut out = vec![f64::NEG_INFINITY; n];
    for test_fold in 0..folds as u32 {
        let outside: Vec<u32> = fold_of
            .iter()
            .enumerate()
            .filter(|(_, &f)| f != test_fold)
            .map(|(i, _)| i as u32)
            .collect();
        if outside.is_empty() {
            // Every PSM is in this fold (one fold key in the whole pool), so nothing can
            // score it out of fold. Skipping the fold left its rows at -inf, and the cut
            // then read "no model" as "the weakest PSMs".
            return None;
        }
        let stride = outside.len().div_ceil(inp.max_train_rows.max(1)).max(1);
        let train_idx: Vec<u32> = outside.iter().copied().step_by(stride).collect();
        // A pool whose confident targets are rare (a single-cell plate) can leave the stride
        // sample with fewer than 10 targets at any level, because q's +1 needs 10 targets
        // above the first decoy. The fold then starts from whichever of the two starting
        // scores passes more targets at the loosest level over all the rows outside the fold,
        // and its sample also keeps every one of those targets; a pool whose stride sample
        // fits keeps exactly the model it had.
        let (w, mean, std) = match fit_prefilter_fold(&inp, &train_idx, inp.init_score) {
            Some(f) => f,
            None => {
                let (init, enriched) = with_confident_targets(&inp, &outside, train_idx, stride)?;
                fit_prefilter_fold(&inp, &enriched, init)?
            }
        };
        let test_idx: Vec<u32> = fold_of
            .iter()
            .enumerate()
            .filter(|(_, &f)| f == test_fold)
            .map(|(i, _)| i as u32)
            .collect();
        let scored: Vec<f64> = test_idx
            .par_iter()
            .map(|&i| score_std_row(&w, inp.features.row(i as usize), &mean, &std))
            .collect();
        for (&i, s) in test_idx.iter().zip(scored) {
            out[i as usize] = s;
        }
    }
    Some(out)
}

/// The loosest level at which [`prefilter_scores`] still takes its positive set.
const PREFILTER_LOOSEST_FDR: f64 = 0.1;

/// One fold's prefilter model, fitted on the rows `train_idx` from the starting score `init`
/// (one value per PSM): the weights and the standardiser they apply to. `None` when the rows
/// hold fewer than 10 targets at every level up to [`PREFILTER_LOOSEST_FDR`].
type PrefilterFold = (Vec<f64>, Vec<f64>, Vec<f64>);
fn fit_prefilter_fold(
    inp: &PrefilterInput,
    train_idx: &[u32],
    init: &[f64],
) -> Option<PrefilterFold> {
    let d = inp.features.n_features();
    let (mean, std) = fit_standardizer(inp.features, train_idx);
    let mut xtr: Vec<f32> = vec![0.0; train_idx.len().saturating_mul(d)];
    xtr.par_chunks_mut(d.max(1))
        .zip(train_idx.par_iter())
        .for_each(|(o, &i)| std_row_into(inp.features.row(i as usize), &mean, &std, o));
    let xrow = |k: usize| -> &[f32] { &xtr[k * d..(k + 1) * d] };
    let decoy: Vec<bool> = train_idx
        .iter()
        .map(|&i| inp.is_decoy[i as usize])
        .collect();
    let mut scores: Vec<f64> = train_idx.iter().map(|&i| init[i as usize]).collect();
    // A pool that is mostly noise (diaPASEF under the relaxed extract rules) can leave the
    // initial score without 10 targets at `train_fdr`. Percolator's start then: the one
    // column, in either direction, that passes the most targets.
    if confident_targets(&scores, &decoy, inp.train_fdr) < 10 {
        if let Some(s) = best_single_column(d, &xrow, &decoy, inp.train_fdr) {
            scores = s;
        }
    }
    let mut w = vec![0.0; d + 1];
    for _ in 0..inp.num_iter.max(1) {
        let q = target_decoy_q_split(&scores, &decoy);
        // A pool whose top is mostly decoys can leave no column with 10 targets at
        // `train_fdr`; the positives are then the targets at the first looser level that has.
        let passing = |f: f64| count_targets_at_q(&q, &decoy, f);
        let fdr = [inp.train_fdr, 0.05, PREFILTER_LOOSEST_FDR]
            .into_iter()
            .filter(|&f| f >= inp.train_fdr)
            .find(|&f| passing(f) >= 10)?;
        let mut rows: Vec<&[f32]> = Vec::new();
        let mut ys: Vec<f64> = Vec::new();
        for (k, &is_d) in decoy.iter().enumerate() {
            if is_d {
                rows.push(xrow(k));
                ys.push(0.0);
            } else if q[k] <= fdr {
                rows.push(xrow(k));
                ys.push(1.0);
            }
        }
        w = logreg_fit(&rows, &ys, 1e-3, 100, 0.5);
        scores = (0..train_idx.len())
            .into_par_iter()
            .map(|k| score_row(&w, xrow(k)))
            .collect();
    }
    Some((w, mean, std))
}

/// The starting score for a fold whose stride sample `train_idx` could not be fitted, and that
/// sample with the top of `outside` added whole, in row order: every row, target or decoy,
/// that scores at least as high as the weakest target the score passes at
/// [`PREFILTER_LOOSEST_FDR`]. The rule reads the score and not the label, so the q-values
/// the fit computes on the sample are those of the full list down to that score. Adding the
/// targets alone left the decoys among them at one in `stride`, and the sample's q-values
/// `stride` times too small. Of `init_score` and `fallback_init`, the one that passes more targets over
/// all of `outside` (where the +1 of the q estimate weighs `stride` times less than in the
/// sample); `None` when neither passes 10.
fn with_confident_targets<'a>(
    inp: &PrefilterInput<'a>,
    outside: &[u32],
    mut train_idx: Vec<u32>,
    stride: usize,
) -> Option<(&'a [f64], Vec<u32>)> {
    let decoy: Vec<bool> = outside.iter().map(|&i| inp.is_decoy[i as usize]).collect();
    let passing = |score: &[f64]| -> Vec<bool> {
        let s: Vec<f64> = outside.iter().map(|&i| score[i as usize]).collect();
        let q = target_decoy_q_split(&s, &decoy);
        (0..outside.len())
            .map(|k| !decoy[k] && q[k] <= PREFILTER_LOOSEST_FDR)
            .collect()
    };
    let count = |p: &[bool]| p.iter().filter(|&&x| x).count();
    let mut init = inp.init_score;
    let mut pass = passing(init);
    let mut start = "prelim_score";
    if let Some(alt) = inp.fallback_init {
        let alt_pass = passing(alt);
        if count(&alt_pass) > count(&pass) {
            (init, pass, start) = (alt, alt_pass, "log_seed_hyperscore");
        }
    }
    let n_pass = count(&pass);
    if n_pass < 10 {
        return None;
    }
    let before = train_idx.len();
    train_idx.extend(top_of_the_list(init, outside, &pass, stride));
    train_idx.sort_unstable();
    tracing::info!(
        sampled = before,
        added_rows = train_idx.len() - before,
        start,
        targets_at_q01 = n_pass,
        "rescore: prefilter stride sample had too few confident targets; every row outside the \
         fold that scores at least as high as the weakest target at q 0.1 is added"
    );
    Some((init, train_idx))
}

/// The rows of `outside` the stride sample does not hold (`k % stride != 0`) whose `score`
/// is at least the lowest score among the `pass` rows: targets and decoys alike.
fn top_of_the_list(score: &[f64], outside: &[u32], pass: &[bool], stride: usize) -> Vec<u32> {
    let floor = (0..outside.len())
        .filter(|&k| pass[k])
        .map(|k| score[outside[k] as usize])
        .fold(f64::INFINITY, f64::min);
    (0..outside.len())
        .filter(|&k| k % stride != 0 && score[outside[k] as usize] >= floor)
        .map(|k| outside[k])
        .collect()
}

/// How many targets pass `fdr` under `scores`.
fn confident_targets(scores: &[f64], decoy: &[bool], fdr: f64) -> usize {
    count_targets_at_q(&target_decoy_q_split(scores, decoy), decoy, fdr)
}

/// The column of `d`, in either direction, under which the most targets pass `fdr`, as that
/// column's values (negated for the descending direction); `None` when no column passes any.
/// Ties go to the lowest column, then the ascending direction, so the choice is deterministic.
fn best_single_column<'a>(
    d: usize,
    xrow: &(dyn Fn(usize) -> &'a [f32] + Sync),
    decoy: &[bool],
    fdr: f64,
) -> Option<Vec<f64>> {
    let col = |j: usize, sign: f64| -> Vec<f64> {
        (0..decoy.len()).map(|k| sign * xrow(k)[j] as f64).collect()
    };
    let (n, j, sign) = (0..d)
        .flat_map(|j| [(j, 1.0), (j, -1.0)])
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(j, sign)| (confident_targets(&col(j, sign), decoy, fdr), j, sign))
        .reduce(
            || (0, usize::MAX, 1.0),
            |a, b| {
                if (b.0, std::cmp::Reverse(b.1), b.2 > 0.0)
                    > (a.0, std::cmp::Reverse(a.1), a.2 > 0.0)
                {
                    b
                } else {
                    a
                }
            },
        );
    (n > 0).then(|| col(j, sign))
}

/// Row indices by descending `scores`, ties broken by row index so every cut is deterministic.
fn prefilter_order(scores: &[f64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.par_sort_unstable_by(|&a, &b| {
        crate::stats::cmp_desc_nan_last_f64(scores[a as usize], scores[b as usize]).then(a.cmp(&b))
    });
    order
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
    let n_dec = is_decoy.iter().filter(|&&d| d).count();
    let want = prefilter_decoys_kept(n_dec, keep_decoys);
    let mut mask = vec![false; n];
    let mut seen = 0usize;
    for &i in &prefilter_order(scores) {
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

    /// The banded parallel standardizer is the serial row loop bit for bit, on a width
    /// that is not a multiple of the band and a row subset out of order.
    #[test]
    fn banded_standardizer_matches_the_serial_row_loop() {
        let (n, d) = (257usize, 37usize);
        let mut m = FeatureMatrix::with_capacity(n, d);
        let mut x = 7u64;
        for _ in 0..n * d {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            m.push(((x >> 11) as f64) / ((1u64 << 53) as f64) * 1e3 - 500.0);
        }
        let m = m.finish().unwrap();
        let idx: Vec<u32> = (0..n as u32).rev().filter(|i| i % 3 != 0).collect();
        let nn = idx.len() as f64;
        let mut mean = vec![0.0f64; d];
        for &i in &idx {
            for (a, v) in mean.iter_mut().zip(m.row(i as usize)) {
                *a += *v as f64;
            }
        }
        mean.iter_mut().for_each(|a| *a /= nn);
        let mut std = vec![0.0f64; d];
        for &i in &idx {
            for ((s, v), a) in std.iter_mut().zip(m.row(i as usize)).zip(&mean) {
                let dd = *v as f64 - *a;
                *s += dd * dd;
            }
        }
        std.iter_mut().for_each(|s| *s = (*s / nn).sqrt());
        let (gm, gs) = fit_standardizer(&m, &idx);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&gm), bits(&mean));
        assert_eq!(bits(&gs), bits(&std));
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
        assert!(fit_prefilter_fold(&input(None), &sample, &prelim).is_none());
        assert!(fit_prefilter_fold(&input(None), &sample, &seed).is_none());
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

    /// The previous per-row standardiser: one `Vec<f32>` (one heap block) per row.
    fn std_row_ref(row: &[f32], mean: &[f64], std: &[f64]) -> Vec<f32> {
        (0..row.len())
            .map(|j| ((row[j] as f64 - mean[j]) / std[j]) as f32)
            .collect()
    }

    /// The previous `logreg_fit`, transcribed unchanged: one serial pass over the training
    /// rows per epoch, accumulating the residual and the whole gradient row by row. Kept
    /// as the thing the two-phase kernel is checked against, because the claim is equality
    /// of the fitted weights, not that the new arrangement is self-consistent.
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

    /// A deterministic training slice: `rows` standardised-looking f32 values of `d`
    /// columns, alternating labels, values spread over several magnitudes so the f32
    /// narrowing and the f64 accumulation both have something to lose.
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
                3 => 0.0, // exact zeros, so a band can be all-zero
                _ => 3.5,
            };
            *v = (((r >> 11) as f64 / 9_007_199_254_740_992.0) - 0.5) as f32 * mag as f32;
        }
        let y: Vec<f64> = (0..rows)
            .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 })
            .collect();
        (x, y)
    }

    /// The parent's `std_row_into`: appends into a `Vec<f32>` rather than writing into a
    /// caller-provided slice, which is what made its `xtr` fill serial.
    fn std_row_into_parent(row: &[f32], mean: &[f64], std: &[f64], out: &mut Vec<f32>) {
        out.extend((0..row.len()).map(|j| ((row[j] as f64 - mean[j]) / std[j]) as f32));
    }

    /// The PARENT commit's production `percolator_lite`, transcribed line for line: the
    /// parallel map over folds, `usize` bookkeeping, a FLAT `xtr` filled serially by
    /// `std_row_into_parent`, the `Vec<(f64, bool)>` staging buffer allocated outside the
    /// `num_iter` loop and refilled inside it, the serial one-pass `logreg_fit_reference`,
    /// a serial `train_scores` rebuild, and the test fold scored by the allocation-free
    /// `score_std_row`.
    ///
    /// This is the baseline `percolator_lite_fold_cost` times, and getting it right is the
    /// whole point of the function. An earlier version of that benchmark timed a per-row
    /// layout two steps back instead, which reintroduces a `Vec<Vec<f32>>` the parent had already
    /// removed. Measured at 200,000 x 387 x 10 iters, that arm costs 1.03x the parent's wall
    /// at 3 folds and 1.56x at 5, so it flattered the new arrangement most in the
    /// configuration where the new arrangement is weakest. Nothing here may be
    /// "modernised": if a line looks avoidable, that is the measurement it exists to make.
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
                        .map(|k| score_row(&w, xrow(k)))
                        .collect();
                }
                test_idx
                    .iter()
                    .map(|&i| (i, score_std_row(&w, inp.features.row(i), &mean, &std)))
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

    /// `score_std_row` scores the standardised value after its f32 rounding, as
    /// `score_row(w, &std_row(..))` did. Production and `percolator_lite_parent` both score
    /// through it, so this is the one check on that narrowing.
    #[test]
    fn score_std_row_scores_the_f32_rounded_standardised_row() {
        let (features, ..) = crafted_population(200, 9);
        let idx: Vec<usize> = (0..features.rows()).collect();
        let (mean, std) = fit_standardizer_reference(&features, &idx);
        let w: Vec<f64> = (0..10).map(|j| 0.37 * j as f64 - 1.1).collect();
        for i in 0..features.rows() {
            let row = features.row(i);
            assert_eq!(
                score_std_row(&w, row, &mean, &std).to_bits(),
                score_row(&w, &std_row_ref(row, &mean, &std)).to_bits(),
                "row {i}"
            );
        }
    }

    #[test]
    fn sequential_folds_score_bit_identically_to_the_parent() {
        // Against the PARENT, the code actually replaced.
        let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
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
        let got = bits(percolator_lite(mk()));
        assert_eq!(
            got,
            bits(percolator_lite_parent(mk())),
            "against the parent"
        );
        // And the fallback branch (too few confident targets to train on) as well.
        let (features, is_decoy, key, init) = crafted_population(40, 5);
        let mk = || RescoreInput {
            features: &features,
            is_decoy: &is_decoy,
            fold_key: &key,
            init_score: &init,
            folds: 2,
            num_iter: 3,
            train_fdr: 1e-9,
        };
        let got = bits(percolator_lite(mk()));
        assert_eq!(
            got,
            bits(percolator_lite_parent(mk())),
            "against the parent"
        );
    }

    #[test]
    #[should_panic(expected = "percolator_lite: 40 fold keys against 60 matrix rows")]
    fn a_short_fold_key_is_rejected_rather_than_silently_leaving_psms_unrescored() {
        // The parent panicked here (`(0..n).filter(|&i| fold_of[i] != test_fold)`). Driving
        // the fold loop off `fold_of` instead would return the trailing 20 PSMs at their
        // unrescored `init_score`, and nothing downstream can tell those from real scores.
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
    fn two_phase_gradient_fits_bit_identical_weights() {
        // Widths that straddle the 16-column band: under one band, exactly one, one over,
        // a whole number of bands, a ragged tail, and the shipped feature count.
        for &d in &[1usize, 5, 15, 16, 17, 32, 33, 387] {
            for &rows in &[1usize, 2, 7, 64, 301] {
                let (x, y) = training_slice(rows, d);
                let r: Vec<&[f32]> = x.chunks_exact(d).collect();
                let got = logreg_fit(&r, &y, 1e-3, 7, 0.5);
                let want = logreg_fit_reference(&r, &y, 1e-3, 7, 0.5);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "d = {d}, rows = {rows}"
                );
            }
        }
        // Degenerate shapes the caller can still produce: no rows at all (an empty
        // positive set, which both forms return from before they look at `y`), and zero
        // epochs.
        let (x, y) = training_slice(8, 4);
        let r: Vec<&[f32]> = x.chunks_exact(4).collect();
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            logreg_fit(&empty, &y, 1e-3, 3, 0.5),
            logreg_fit_reference(&empty, &y, 1e-3, 3, 0.5)
        );
        assert_eq!(logreg_fit(&r, &y, 1e-3, 0, 0.5), vec![0.0f64; 5]);
    }

    #[test]
    #[should_panic(expected = "logreg_fit: 8 rows against 3 labels")]
    fn mismatched_rows_and_labels_are_rejected_rather_than_truncated() {
        // The one-pass form `zip`ped and so fitted on the first 3 rows while dividing the
        // gradient by 8. Callers push the two in lockstep; a mismatch is a caller bug.
        let (x, y) = training_slice(8, 4);
        let r: Vec<&[f32]> = x.chunks_exact(4).collect();
        logreg_fit(&r, &y[..3], 1e-3, 5, 0.5);
    }

    /// Microbenchmark, not an assertion about any machine: the one-pass serial fit against
    /// the two-phase one on a slice shaped like a training fold (387 features), small
    /// enough to run in a test. Both arms are handed the same prebuilt row pointers and
    /// each allocates its own per-epoch working set inside the timer, so neither is
    /// credited with work the other pays for. Repeated `MUMDIA_BENCH_REPS` times with the
    /// arms interleaved and the order alternating, summarised on the minimum with the
    /// spread printed, for the same reason as `percolator_lite_fold_cost` below. Run with
    /// `cargo test -p mumdia --release -- --ignored --nocapture logreg_fit_epoch_cost`.
    #[test]
    #[ignore = "microbenchmark; meaningful only in release"]
    fn logreg_fit_epoch_cost() {
        // Defaults are small enough to run anywhere; `MUMDIA_BENCH_ROWS`, `_D` and
        // `_EPOCHS` scale it towards a real training fold (~1.2M rows, 387 features) on a
        // machine with the memory for it.
        let env = |k: &str, dflt: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dflt)
        };
        let (d, rows, epochs, reps) = (
            env("MUMDIA_BENCH_D", 387),
            env("MUMDIA_BENCH_ROWS", 60_000),
            env("MUMDIA_BENCH_EPOCHS", 5),
            env("MUMDIA_BENCH_REPS", 3).max(1),
        );
        let (x, y) = training_slice(rows, d);
        let r: Vec<&[f32]> = x.chunks_exact(d).collect();
        // One epoch each, untimed, so neither arm pays the first touch of `x`.
        assert_eq!(
            logreg_fit_reference(&r, &y, 1e-3, 1, 0.5),
            logreg_fit(&r, &y, 1e-3, 1, 0.5)
        );
        let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let time = |f: &dyn Fn() -> Vec<f64>| {
            let t = std::time::Instant::now();
            let v = f();
            (t.elapsed().as_secs_f64(), bits(v))
        };
        let old = || logreg_fit_reference(&r, &y, 1e-3, epochs, 0.5);
        let new = || logreg_fit(&r, &y, 1e-3, epochs, 0.5);
        let (mut olds, mut news) = (Vec::new(), Vec::new());
        for rep in 0..reps {
            let (a, b) = if rep % 2 == 0 {
                let a = time(&old);
                let b = time(&new);
                (a, b)
            } else {
                let b = time(&new);
                let a = time(&old);
                (a, b)
            };
            assert_eq!(a.1, b.1, "the benchmark arms must agree bit for bit");
            println!(
                "  rep {rep}: serial {:.3} s, two-phase {:.3} s ({:.2}x)",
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
            "logreg_fit {rows} rows x {d} features x {epochs} epochs, {} rayon threads, \
             {reps} reps: serial {:.3} s (spread {:.2}x), two-phase {:.3} s \
             (spread {:.2}x), best-of ratio {:.2}x",
            rayon::current_num_threads(),
            lo(&olds),
            hi(&olds) / lo(&olds),
            lo(&news),
            hi(&news) / lo(&news),
            lo(&olds) / lo(&news)
        );
    }

    /// Microbenchmark of the two commits TOGETHER, which is the only way to judge either:
    /// the old arm gets its threads from the parallel map over folds and fits each fold
    /// serially, the new one fits one fold at a time with a parallel fitter. Whether that
    /// is a win on wall clock depends entirely on whether the per-fold speedup beats
    /// `folds`; the memory saving (the matrix plus ONE standardised training copy instead
    /// of `folds` of them) does not depend on it. Both arms are handed the same
    /// `FeatureMatrix` and each allocates its own standardised copies, index vectors and
    /// per-epoch working set inside the timer.
    ///
    /// Three things about the harness, each of which was wrong in the first version of it
    /// and each of which changed the answer:
    ///
    /// - the baseline is `percolator_lite_parent`, the parent commit's production code. It
    ///   was a per-row layout two steps back, which reintroduces a `Vec<Vec<f32>>` the
    ///   parent had already removed and is 1.4-1.7x slower than what is actually being
    ///   replaced;
    /// - `MUMDIA_BENCH_ITERS` defaults to the SHIPPED `rescore.num_iter` of 10, not to 2.
    ///   The per-fold serial remainder is paid once per fold whatever `num_iter` is, so
    ///   serialising folds hurts most when `num_iter` is small, and the sign of the answer
    ///   changes between 2 and 10;
    /// - every arm is repeated `MUMDIA_BENCH_REPS` times with the two arms interleaved and
    ///   the order alternating, and the summary is the MINIMUM over repeats with the full
    ///   spread printed. On this hybrid desktop two consecutive identical runs have
    ///   differed by 2.2x and arm order alone moved one arm by 1.7x; a single shot of each
    ///   arm is not a measurement.
    ///
    /// `MUMDIA_BENCH_ROWS`, `_D`, `_FOLDS`, `_ITERS` and `_REPS` scale it. Run with
    /// `cargo test -p mumdia --release -- --ignored --nocapture percolator_lite_fold_cost`.
    ///
    /// What it does NOT measure: the `rescore` stage. This is the fitter over a synthetic
    /// population, with none of the parquet load, the feature build, the handoff or the
    /// grouped q that surround it in a real run, so no share-of-stage-runtime claim can be
    /// made from it.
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
        let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let time = |f: &dyn Fn() -> Vec<f64>| {
            let t = std::time::Instant::now();
            let v = f();
            (t.elapsed().as_secs_f64(), bits(v))
        };
        let old = || percolator_lite_parent(mk());
        let new = || percolator_lite(mk());
        let (mut olds, mut news) = (Vec::new(), Vec::new());
        for rep in 0..reps {
            // Alternate which arm goes first, so a first-mover advantage (page faults,
            // turbo residency, the allocator's state) cannot accrue to one arm.
            let (a, b) = if rep % 2 == 0 {
                let a = time(&old);
                let b = time(&new);
                (a, b)
            } else {
                let b = time(&new);
                let a = time(&old);
                (a, b)
            };
            assert_eq!(a.1, b.1, "the benchmark arms must agree bit for bit");
            println!(
                "  rep {rep} ({}): parent {:.3} s, sequential {:.3} s ({:.2}x)",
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
             {} rayon threads, {reps} reps: parallel folds + serial fit [parent] \
             {:.3} s (spread {:.2}x), sequential folds + parallel fit {:.3} s \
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

    /// A standardised value beyond the f32 range saturates instead of becoming an infinity,
    /// so a zero weight on that column leaves the score finite.
    #[test]
    fn a_standardised_value_beyond_f32_saturates() {
        let (row, mean, std) = ([3.0e38f32, 1.0], [0.0, 0.0], [1e-9, 1.0]);
        let mut out = [0.0f32; 2];
        std_row_into(&row, &mean, &std, &mut out);
        assert_eq!(out, [f32::MAX, 1.0]);
        let z = score_std_row(&[0.5, 0.0, 2.0], &row, &mean, &std);
        assert_eq!(z, 2.5);
        assert!(narrow_std(f64::NAN).is_nan());
    }

    /// The enrichment of a sparse fold takes the top of the list whole: the decoys that
    /// score among the confident targets come with them, at their full rate.
    #[test]
    fn the_enriched_sample_keeps_the_decoys_among_the_confident_targets() {
        // Rows 0..40, score descending with the row; rows 5, 15 and 25 are decoys, rows up
        // to 29 are targets that pass. Stride 10 already holds rows 0, 10, 20, 30.
        let score: Vec<f64> = (0..40).map(|i| 100.0 - i as f64).collect();
        let outside: Vec<u32> = (0..40).collect();
        let decoy = |k: usize| matches!(k, 5 | 15 | 25) || k >= 30;
        let pass: Vec<bool> = (0..40).map(|k| !decoy(k)).collect();
        let added = top_of_the_list(&score, &outside, &pass, 10);
        let want: Vec<u32> = (0..30).filter(|k| k % 10 != 0).collect();
        assert_eq!(added, want);
        assert!([5u32, 15, 25].iter().all(|d| added.contains(d)));
        // Target : decoy among the top 30 rows of the sample is the list's own 27 : 3.
        let n_decoys = added.iter().filter(|&&k| decoy(k as usize)).count();
        assert_eq!((added.len() + 3 - n_decoys, n_decoys), (27, 3));
    }
}
