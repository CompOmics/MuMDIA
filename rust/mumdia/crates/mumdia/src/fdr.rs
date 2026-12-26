//! Native target-decoy FDR / q-values (docs/11_compete_rescore_fdr.md): no-pi0
//! estimator `q = (n_decoys + 1) / max(1, n_targets)`, monotonized, with tied
//! scores collapsed to a single block q. Shared by search-seed and rescore.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use rayon::prelude::*;

const PAR_Q_THRESHOLD: usize = 65_536;
const TAG_OTHER: u8 = 0;
const TAG_NULL: u8 = 1;
const TAG_COUNTED: u8 = 2;

/// 16-byte ranking record (8 + 4 + 1 + 3 pad = 16 B).
#[derive(Clone, Copy)]
struct RankEntry {
    /// Descending order-preserving `u64` key from `desc_rank_key(score)` during sort;
    /// overwritten with `qmin.to_bits()` sequentially during the backward walk.
    key_or_qbits: u64,
    row: u32,
    /// `TAG_NULL` (1) takes precedence over `TAG_COUNTED` (2); `TAG_OTHER` (0) is neither.
    tag: u8,
}

impl RankEntry {
    const ZERO: Self = Self {
        key_or_qbits: 0,
        row: 0,
        tag: TAG_OTHER,
    };
}

/// Reusable ranked buffer for [`target_decoy_q_into`] so iterative loops avoid repeated
/// `16n`-byte allocation and page-fault churn.
#[derive(Default)]
pub struct QScratch {
    ranked: Vec<RankEntry>,
}

/// Map `x` to an ascending `u64` sort key matching `rank_key(x)` descending, normalizing
/// `-0.0 -> +0.0` so IEEE-equal tied blocks remain identical.
#[inline]
fn desc_rank_key(x: f64) -> u64 {
    let key = if x.is_finite() {
        if x == 0.0 {
            0.0
        } else {
            x
        }
    } else {
        f64::NEG_INFINITY
    };
    let b = key.to_bits();
    if (b >> 63) != 0 {
        b
    } else {
        (!b) & !(1u64 << 63)
    }
}

#[inline]
fn pack_entry(
    i: usize,
    s: f64,
    null: bool,
    counted: bool,
    nn: &mut usize,
    nc: &mut usize,
) -> RankEntry {
    let tag = if null {
        *nn += 1;
        TAG_NULL
    } else if counted {
        *nc += 1;
        TAG_COUNTED
    } else {
        TAG_OTHER
    };
    RankEntry {
        key_or_qbits: desc_rank_key(s),
        row: i as u32,
        tag,
    }
}

/// Rank key for the q-value kernels: finite scores pass through, non-finite ones
/// (NaN, +/-inf) become the worst possible key.
///
/// Two reasons this exists rather than trusting the caller. First, a NaN score used to
/// make the tied-block walk below spin forever, because the walk advances on
/// `score == s` and `NaN == NaN` is false, so a garbage feature value in an
/// unvalidated caller (`rescoring.rs` train scores, `search_seed.rs` hyperscore) turned
/// into a silent hang in a long batch job rather than an error. Second, mapping to
/// `NEG_INFINITY` rather than sorting NaN natively is the conservative direction: under
/// `total_cmp` a positive NaN sorts *above* every real score and would rank first.
/// After this mapping every key is finite or `NEG_INFINITY`, so `==` is well-behaved and
/// `total_cmp` is a genuine total order, which also removes the `sort_by`
/// "comparison function does not correctly implement a total order" panic hazard that
/// `unwrap_or(Equal)` on NaN created.
#[cfg(test)]
#[inline]
fn rank_key(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        f64::NEG_INFINITY
    }
}

/// Compute per-record q-values from (score, is_decoy). Higher score is better.
/// Returns q aligned to the input order.
///
/// Layout, not statistics: the walk below is the same tied-block estimator it has always
/// been, but it ranks ONE sortable record per row -- `(key, row, is_decoy)`, 16 bytes --
/// instead of sorting an index permutation with a comparator that dereferences a separate
/// key column. The old comparator paid two random loads per comparison (`key[a]`,
/// `key[b]`) and the tied-block walk paid two more per row (`key[order[end]]`,
/// `scores[order[end]].1`); here the sort compares the key in hand and the walk is a
/// sequential scan. It also allocates two vectors rather than four (`key`, `order`,
/// `fdr_at`, `q`): the `fdr_at` column is gone because the monotonization now runs in the
/// same backward pass that computes each block's FDR, from the per-block counts and the
/// totals, so 32 bytes per row becomes 24. At the experiment scale this kernel runs at
/// (pooled PSM q over ~11.6M rows, plus `folds x num_iter` calls inside
/// `rescoring::percolator_lite`) that is the difference between a random-access sort and
/// a cache-resident one.
///
/// Output is unchanged, including tie behaviour. The previous stable `sort_by` over an
/// ascending index vector ordered ties by row index; sorting `(key desc, row asc)` is the
/// same permutation, and no two records compare equal, so the unstable parallel sort is
/// deterministic.
pub fn target_decoy_q(scores: &[(f64, bool)]) -> Vec<f64> {
    target_decoy_q_by(scores.len(), |i| scores[i])
}

/// [`target_decoy_q`] from two parallel slices instead of a slice of pairs.
///
/// Identical kernel, identical output; the only difference is where the pairing happens.
/// Every caller already holds the score and the label as separate columns, so the pair
/// form made each of them build an `n * 16` byte staging buffer whose whole purpose was to
/// be walked once into `ranked`. In `rescoring::percolator_lite` that buffer was the
/// expensive one: it is allocated outside the `num_iter` loop and only refilled inside it,
/// so it stayed resident for the entire fit. `entrapment_q` below already takes its
/// columns separately, so this makes the two kernels consistent rather than adding a
/// convention.
///
/// Rescore's three call sites have moved off the pair form: the pooled PSM q and the
/// per-source q read the columns through this form, and the grouped q through
/// [`target_decoy_q_by`]. The largest was the pooled PSM q over the whole scored table,
/// whose staging buffer is 186 MB at 11.6M rows and 4.1 GB at the 258.75M-row
/// immunopeptidomics pool. Two remain on it (`stages/search_seed.rs`, `stages/seed_pool.rs`).
/// That is a saving left on the table, NOT a divergence hazard: every entry point is a
/// one-line wrapper over `q_core` below and there is no second copy of the
/// estimator to drift.
pub fn target_decoy_q_split(scores: &[f64], is_decoy: &[bool]) -> Vec<f64> {
    assert_eq!(
        scores.len(),
        is_decoy.len(),
        "target_decoy_q_split: {} scores against {} labels",
        scores.len(),
        is_decoy.len()
    );
    target_decoy_q_by(scores.len(), |i| (scores[i], is_decoy[i]))
}

/// [`target_decoy_q`] over `n` rows whose `(score, is_decoy)` pair `row(i)` returns.
///
/// Identical kernel, identical output; for a caller whose rows are fields of something
/// else (rescore's picked groups), which would otherwise copy them into an `n * 16` byte
/// pair buffer only to have it walked once into the kernel's own records.
pub fn target_decoy_q_by(n: usize, row: impl Fn(usize) -> (f64, bool) + Sync) -> Vec<f64> {
    q_core(n, 1.0, |i| {
        let (s, d) = row(i);
        (s, d, !d)
    })
}

/// [`target_decoy_q_split`] reusing `scratch`'s ranked buffer across repeated calls
/// (such as `rescoring::percolator_lite`'s fold/iteration loop).
pub fn target_decoy_q_into(scores: &[f64], is_decoy: &[bool], scratch: &mut QScratch) -> Vec<f64> {
    assert_eq!(
        scores.len(),
        is_decoy.len(),
        "target_decoy_q_into: {} scores against {} labels",
        scores.len(),
        is_decoy.len()
    );
    q_core_into(scores.len(), 1.0, scratch, |i| {
        let d = is_decoy[i];
        (scores[i], d, !d)
    })
}

struct CountFlusher<'a> {
    nn: usize,
    nc: usize,
    g_nn: &'a AtomicUsize,
    g_nc: &'a AtomicUsize,
}

impl Drop for CountFlusher<'_> {
    fn drop(&mut self) {
        if self.nn != 0 {
            self.g_nn.fetch_add(self.nn, Ordering::Relaxed);
        }
        if self.nc != 0 {
            self.g_nc.fetch_add(self.nc, Ordering::Relaxed);
        }
    }
}

/// Sort `ranked` by descending score key (`desc_rank_key` ascending) and run the backward
/// tied-block walk, overwriting each entry's `key_or_qbits` with `qmin.to_bits()`.
fn walk_ranked(ranked: &mut [RankEntry], total_null: usize, total_counted: usize, ratio: f64) {
    let n = ranked.len();
    if n >= PAR_Q_THRESHOLD {
        ranked.par_sort_unstable_by_key(|r| r.key_or_qbits);
    } else {
        ranked.sort_unstable_by_key(|r| r.key_or_qbits);
    }
    let (mut below_null, mut below_counted) = (0usize, 0usize);
    let mut qmin = 1.0f64;
    let mut end = n;
    while end > 0 {
        let s = ranked[end - 1].key_or_qbits;
        let mut start = end;
        let (mut block_null, mut block_counted) = (0usize, 0usize);
        while start > 0 && ranked[start - 1].key_or_qbits == s {
            start -= 1;
            match ranked[start].tag {
                TAG_NULL => block_null += 1,
                TAG_COUNTED => block_counted += 1,
                _ => {}
            }
        }
        let nn = total_null - below_null;
        let nc = total_counted - below_counted;
        let f = (ratio * nn as f64 + 1.0) / (nc.max(1) as f64);
        qmin = qmin.min(f);
        let qb = qmin.to_bits();
        for r in &mut ranked[start..end] {
            r.key_or_qbits = qb;
        }
        below_null += block_null;
        below_counted += block_counted;
        end = start;
    }
}

/// Scatter finalized `q` bits from an owned `ranked` buffer, dropping `ranked` before
/// allocating the returned `Vec<f64>` so peak RAM stays `24n`.
fn scatter_owned(ranked: Vec<RankEntry>) -> Vec<f64> {
    let n = ranked.len();
    if n < PAR_Q_THRESHOLD {
        let mut q = vec![0.0f64; n];
        for r in &ranked {
            q[r.row as usize] = f64::from_bits(r.key_or_qbits);
        }
        return q;
    }
    let q_atomic: Vec<AtomicU64> = (0..n).into_par_iter().map(|_| AtomicU64::new(0)).collect();
    ranked.par_iter().for_each(|r| {
        q_atomic[r.row as usize].store(r.key_or_qbits, Ordering::Relaxed);
    });
    // Drop `ranked` BEFORE allocating `q`, so peak is max(16n + 8n, 8n + 8n) = 24n.
    drop(ranked);
    q_atomic
        .into_par_iter()
        .map(|a| f64::from_bits(a.into_inner()))
        .collect()
}

/// Scatter finalized `q` bits from a borrowed scratch `ranked` slice.
fn scatter_borrowed(ranked: &[RankEntry]) -> Vec<f64> {
    let n = ranked.len();
    if n < PAR_Q_THRESHOLD {
        let mut q = vec![0.0f64; n];
        for r in ranked {
            q[r.row as usize] = f64::from_bits(r.key_or_qbits);
        }
        return q;
    }
    let q_atomic: Vec<AtomicU64> = (0..n).into_par_iter().map(|_| AtomicU64::new(0)).collect();
    ranked.par_iter().for_each(|r| {
        q_atomic[r.row as usize].store(r.key_or_qbits, Ordering::Relaxed);
    });
    q_atomic
        .into_par_iter()
        .map(|a| f64::from_bits(a.into_inner()))
        .collect()
}

/// The one walk behind every q kernel here: everything below depends on the input only
/// through `(score, is_null, is_counted)` per row. FDR(t) = (`ratio` * n_null(>=t) + 1) /
/// max(1, n_counted(>=t)), where a null row is never counted. Target-decoy is the case
/// `null = is_decoy`, `counted = !is_decoy`, `ratio = 1`, and `1.0 * x` is exact, so it
/// returns what its own copy of the walk did, bit for bit
/// (`q_is_bit_identical_to_the_previous_kernel`).
fn q_core(n: usize, ratio: f64, row: impl Fn(usize) -> (f64, bool, bool) + Sync) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        n <= u32::MAX as usize,
        "q kernel: {n} rows exceeds the u32 row index"
    );
    let (mut ranked, total_null, total_counted) = if n >= PAR_Q_THRESHOLD {
        let g_nn = AtomicUsize::new(0);
        let g_nc = AtomicUsize::new(0);
        let ranked: Vec<RankEntry> = (0..n)
            .into_par_iter()
            .map_init(
                || CountFlusher {
                    nn: 0,
                    nc: 0,
                    g_nn: &g_nn,
                    g_nc: &g_nc,
                },
                |c, i| {
                    let (s, null, counted) = row(i);
                    pack_entry(i, s, null, counted, &mut c.nn, &mut c.nc)
                },
            )
            .collect();
        (ranked, g_nn.into_inner(), g_nc.into_inner())
    } else {
        let (mut nn, mut nc) = (0usize, 0usize);
        let mut ranked = Vec::with_capacity(n);
        for i in 0..n {
            let (s, null, counted) = row(i);
            ranked.push(pack_entry(i, s, null, counted, &mut nn, &mut nc));
        }
        (ranked, nn, nc)
    };
    walk_ranked(&mut ranked, total_null, total_counted, ratio);
    scatter_owned(ranked)
}

fn q_core_into(
    n: usize,
    ratio: f64,
    scratch: &mut QScratch,
    row: impl Fn(usize) -> (f64, bool, bool) + Sync,
) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        n <= u32::MAX as usize,
        "q kernel: {n} rows exceeds the u32 row index"
    );
    let ranked = &mut scratch.ranked;
    if ranked.len() < n {
        ranked.resize(n, RankEntry::ZERO);
    } else {
        ranked.truncate(n);
    }
    let (total_null, total_counted) = if n >= PAR_Q_THRESHOLD {
        ranked
            .par_chunks_mut(PAR_Q_THRESHOLD)
            .enumerate()
            .map(|(ci, chunk)| {
                let base = ci * PAR_Q_THRESHOLD;
                let (mut nn, mut nc) = (0usize, 0usize);
                for (off, dst) in chunk.iter_mut().enumerate() {
                    let i = base + off;
                    let (s, null, counted) = row(i);
                    *dst = pack_entry(i, s, null, counted, &mut nn, &mut nc);
                }
                (nn, nc)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        let (mut nn, mut nc) = (0usize, 0usize);
        for (i, dst) in ranked.iter_mut().enumerate() {
            let (s, null, counted) = row(i);
            *dst = pack_entry(i, s, null, counted, &mut nn, &mut nc);
        }
        (nn, nc)
    };
    walk_ranked(ranked, total_null, total_counted, ratio);
    scatter_borrowed(ranked)
}

/// Entrapment-calibrated q-values. Higher score is better. `is_entrapment`
/// marks spike-in foreign-proteome PSMs (false by construction); `is_real`
/// marks the sample's own target PSMs. Rows that are neither (decoys) are ranked
/// but enter no count. FDR(t) = (`ratio` * n_entrap(>=t) + 1) / max(1, n_real(>=t)),
/// where `ratio` = N_real_lib / N_entrap_lib corrects for unequal library sizes and
/// the `+1` is the conservative finite-sample pseudocount (as in `target_decoy_q`).
/// Monotonized from worst to best so q is non-increasing with score. This is the
/// empirical-null analog of `target_decoy_q`: the entrapment population, unlike
/// in-silico decoys, experiences the same chimeric DIA interference as real
/// targets, so the estimate is not optimistic. Returns q aligned to input order.
///
/// Layout, not statistics, and exactly the rewrite `target_decoy_q` already had: this
/// ranks ONE sortable record per row -- `(key, row, is_entrapment, is_real)`, 16 bytes --
/// where it used to sort an index permutation with a comparator that dereferenced a
/// separate `key` column, then walk the ties through two more indirections per row
/// (`key[order[end]]`, `is_entrapment[order[end]]`). The `fdr_at` column is gone because
/// the monotonization runs in the same backward pass that computes each block's FDP, from
/// the per-block counts and the totals, so four n-vectors (`key`, `order`, `fdr_at`, `q`,
/// 32 bytes per row) become two (24). The serial `sort_by` is now a parallel sort over a
/// cache-resident record, which matters because this kernel runs five or more times per
/// entrapment rescore (pooled PSM q, once per source for `run_psm_q`, and three times
/// through `grouped_q`) over the whole scored table. Off the default path entirely: only
/// `QMode::Entrapment` reaches it. It is the same walk as [`target_decoy_q`]
/// (`q_core`), so the two cannot drift apart.
pub fn entrapment_q(
    scores: &[f64],
    is_entrapment: &[bool],
    is_real: &[bool],
    ratio: f64,
) -> Vec<f64> {
    // One flag of each kind per score, and a ratio that scales a count: a shorter slice
    // panicked mid-walk with an index, and a zero, negative or NaN ratio made every q zero,
    // negative or NaN, which every "q <= threshold" then read as it pleased.
    assert_eq!(
        scores.len(),
        is_entrapment.len(),
        "entrapment_q: one flag per score"
    );
    assert_eq!(
        scores.len(),
        is_real.len(),
        "entrapment_q: one flag per score"
    );
    assert!(
        ratio.is_finite() && ratio > 0.0,
        "entrapment_q: the real-to-entrapment ratio must be finite and > 0, not {ratio}"
    );
    q_core(scores.len(), ratio, |i| {
        (scores[i], is_entrapment[i], is_real[i])
    })
}

/// [`entrapment_q`] over `n` rows whose `(score, is_entrapment, is_real)` triple `row(i)`
/// returns (avoids staging separate `scores` / `is_entrapment` / `is_real` vectors for
/// gathered group representatives).
pub fn entrapment_q_by(
    n: usize,
    ratio: f64,
    row: impl Fn(usize) -> (f64, bool, bool) + Sync,
) -> Vec<f64> {
    assert!(
        ratio.is_finite() && ratio > 0.0,
        "entrapment_q: the real-to-entrapment ratio must be finite and > 0, not {ratio}"
    );
    q_core(n, ratio, row)
}

/// Number of targets at or below the given q threshold.
pub fn count_targets_at_q(q: &[f64], is_decoy: &[bool], threshold: f64) -> usize {
    q.iter()
        .zip(is_decoy)
        .filter(|(qq, d)| !**d && **qq <= threshold)
        .count()
}

/// Validate that every PSM label is a known class. An unknown or malformed
/// label must not silently count as a target (docs/18_findings_and_decisions.md):
/// the target-decoy null depends on exact labeling. Entrapment status is derived
/// from the protein accession (see `classify_entrapment`), not the label, so the
/// only valid label values here are "target" and "decoy".
pub fn validate_labels(labels: &[String]) -> anyhow::Result<()> {
    for l in labels {
        if l != "target" && l != "decoy" {
            anyhow::bail!("unknown PSM label {l:?}; expected \"target\" or \"decoy\"");
        }
    }
    Ok(())
}

/// ln(n!) via summed logs (n small in matched-fragment counts).
pub fn ln_factorial(n: u32) -> f64 {
    let mut s = 0.0;
    for k in 2..=n {
        s += (k as f64).ln();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The previous `target_decoy_q`, transcribed unchanged: an index permutation sorted
    /// with an indirect comparator, a forward tied-block walk into `fdr_at`, and a
    /// separate backward monotonization. Kept as the reference the rewritten kernel is
    /// checked against, because the claim being made is equality of output, not merely
    /// that the new code is self-consistent.
    fn target_decoy_q_reference(scores: &[(f64, bool)]) -> Vec<f64> {
        let n = scores.len();
        if n == 0 {
            return Vec::new();
        }
        let key: Vec<f64> = scores.iter().map(|&(s, _)| rank_key(s)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| key[b].total_cmp(&key[a]));
        let (mut td, mut tt) = (0usize, 0usize);
        let mut fdr_at = vec![1.0f64; n];
        let mut rank = 0usize;
        while rank < n {
            let s = key[order[rank]];
            let mut end = rank;
            while end < n && key[order[end]] == s {
                if scores[order[end]].1 {
                    td += 1;
                } else {
                    tt += 1;
                }
                end += 1;
            }
            let f = (td as f64 + 1.0) / (tt.max(1) as f64);
            for value in fdr_at.iter_mut().take(end).skip(rank) {
                *value = f;
            }
            rank = end;
        }
        let mut q = vec![1.0f64; n];
        let mut qmin = 1.0f64;
        for rank in (0..n).rev() {
            qmin = qmin.min(fdr_at[rank]);
            q[order[rank]] = qmin;
        }
        q
    }

    #[test]
    fn q_is_bit_identical_to_the_previous_kernel() {
        // A deterministic pseudo-random population with every case the rewrite touches:
        // heavy score ties (the tied-block walk), signed zeros (`total_cmp` separates
        // them, `==` groups them), non-finite scores (mapped to the worst key), decoys
        // above and below targets, and single-class stretches.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [1usize, 2, 3, 7, 64, 513, 4096] {
            let mut scores: Vec<(f64, bool)> = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next();
                // Coarse quantisation so ties are common rather than incidental.
                let s = match r % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => f64::INFINITY,
                    4 => f64::NEG_INFINITY,
                    _ => ((r >> 8) % 37) as f64 * 0.25 - 4.0,
                };
                scores.push((s, r % 3 == 0));
            }
            let got = target_decoy_q(&scores);
            let want = target_decoy_q_reference(&scores);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "n = {n}"
            );
        }
        // All-target and all-decoy populations, where the `max(1, .)` guard bites.
        for flag in [false, true] {
            let scores: Vec<(f64, bool)> = (0..32).map(|i| ((i % 4) as f64, flag)).collect();
            assert_eq!(target_decoy_q(&scores), target_decoy_q_reference(&scores));
        }
    }

    #[test]
    fn the_split_and_paired_q_forms_agree_bit_for_bit() {
        // Both entry points reach the same kernel, so the only thing this can catch is a
        // mis-pairing of the two columns; it is cheap and it is the whole claim.
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [0usize, 1, 2, 7, 64, 513, 4096] {
            let mut scores: Vec<(f64, bool)> = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next();
                let v = match r % 9 {
                    0 => f64::NAN,
                    1 => f64::NEG_INFINITY,
                    _ => ((r >> 8) % 23) as f64 * 0.5 - 6.0,
                };
                scores.push((v, r % 4 == 0));
            }
            let (col_s, col_d): (Vec<f64>, Vec<bool>) = scores.iter().copied().unzip();
            assert_eq!(
                target_decoy_q(&scores)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                target_decoy_q_split(&col_s, &col_d)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "n = {n}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "target_decoy_q_split: 2 scores against 1 labels")]
    fn the_split_form_rejects_mismatched_columns() {
        // Silently truncating to the shorter column would drop rows out of the null.
        target_decoy_q_split(&[1.0, 2.0], &[false]);
    }

    #[test]
    fn perfect_separation_q_is_conservative_plus_one() {
        // all targets score above all decoys; with the (n_decoys+1)/n_targets
        // estimator the best targets get q = 1/n_targets (not 0).
        let s = vec![(10.0, false), (9.0, false), (1.0, true), (0.5, true)];
        let q = target_decoy_q(&s);
        // 2 targets, 0 decoys ranked above them -> q = (0+1)/2 = 0.5 for both
        assert!((q[0] - 0.5).abs() < 1e-9 && (q[1] - 0.5).abs() < 1e-9);
        assert_eq!(count_targets_at_q(&q, &[false, false, true, true], 0.5), 2);
        // 3 targets above 1 decoy -> best target q = (0+1)/3 = 1/3
        let s2 = vec![(10.0, false), (9.0, false), (8.0, false), (1.0, true)];
        let q2 = target_decoy_q(&s2);
        assert_eq!(
            count_targets_at_q(&q2, &[false, false, false, true], 0.34),
            3
        );
    }

    #[test]
    fn tied_scores_share_one_q() {
        // three PSMs at the same score must all receive the same q regardless of
        // their arbitrary within-tie order (target/decoy interleave in a block).
        let s = vec![(5.0, false), (5.0, true), (5.0, false)];
        let q = target_decoy_q(&s);
        assert!((q[0] - q[1]).abs() < 1e-12 && (q[1] - q[2]).abs() < 1e-12);
    }

    /// The previous `entrapment_q`, transcribed unchanged: an index permutation sorted with
    /// an indirect comparator, a forward tied-block walk into `fdr_at`, and a separate
    /// backward monotonization. Kept for the same reason its sibling's is.
    fn entrapment_q_reference(
        scores: &[f64],
        is_entrapment: &[bool],
        is_real: &[bool],
        ratio: f64,
    ) -> Vec<f64> {
        let n = scores.len();
        if n == 0 {
            return Vec::new();
        }
        let key: Vec<f64> = scores.iter().map(|&s| rank_key(s)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| key[b].total_cmp(&key[a]));
        let (mut ne, mut nr) = (0usize, 0usize);
        let mut fdr_at = vec![1.0f64; n];
        let mut rank = 0usize;
        while rank < n {
            let s = key[order[rank]];
            let mut end = rank;
            while end < n && key[order[end]] == s {
                let i = order[end];
                if is_entrapment[i] {
                    ne += 1;
                } else if is_real[i] {
                    nr += 1;
                }
                end += 1;
            }
            let f = (ratio * ne as f64 + 1.0) / (nr.max(1) as f64);
            for value in fdr_at.iter_mut().take(end).skip(rank) {
                *value = f;
            }
            rank = end;
        }
        let mut q = vec![1.0f64; n];
        let mut qmin = 1.0f64;
        for rank in (0..n).rev() {
            qmin = qmin.min(fdr_at[rank]);
            q[order[rank]] = qmin;
        }
        q
    }

    #[test]
    fn entrapment_q_is_bit_identical_to_the_previous_kernel() {
        // Every case the rewrite touches: heavy ties (the tied-block walk), signed zeros,
        // non-finite scores, rows that are neither entrapment nor real (decoys, ranked but
        // counted nowhere), rows that claim BOTH (entrapment wins, as in the forward walk),
        // single-class stretches, and a library-size ratio that is not 1.
        let mut state = 0x8AC7_23B4_9F1D_5E07u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [1usize, 2, 3, 7, 64, 513, 4096] {
            let mut scores = Vec::with_capacity(n);
            let mut is_entrap = Vec::with_capacity(n);
            let mut is_real = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next();
                scores.push(match r % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => f64::INFINITY,
                    4 => f64::NEG_INFINITY,
                    _ => ((r >> 8) % 37) as f64 * 0.25 - 4.0,
                });
                let cls = (r >> 32) % 4;
                is_entrap.push(cls == 0 || cls == 3);
                is_real.push(cls == 1 || cls == 3);
            }
            for ratio in [1.0f64, 2.5, 0.37] {
                let got = entrapment_q(&scores, &is_entrap, &is_real, ratio);
                let want = entrapment_q_reference(&scores, &is_entrap, &is_real, ratio);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n = {n}, ratio = {ratio}"
                );
            }
        }
        // Populations where `max(1, nr)` bites: no real targets at all, and no entrapment.
        let scores: Vec<f64> = (0..32).map(|i| (i % 4) as f64).collect();
        let all = vec![true; 32];
        let none = vec![false; 32];
        assert_eq!(
            entrapment_q(&scores, &all, &none, 1.0),
            entrapment_q_reference(&scores, &all, &none, 1.0)
        );
        assert_eq!(
            entrapment_q(&scores, &none, &all, 1.0),
            entrapment_q_reference(&scores, &none, &all, 1.0)
        );
        assert_eq!(
            entrapment_q(&[], &[], &[], 1.0),
            entrapment_q_reference(&[], &[], &[], 1.0)
        );
    }

    #[test]
    fn entrapment_q_refuses_ragged_flags_and_a_ratio_that_is_no_ratio() {
        let refused = |f: fn() -> Vec<f64>| std::panic::catch_unwind(f).is_err();
        assert!(refused(|| entrapment_q(
            &[1.0, 2.0],
            &[false],
            &[true, true],
            1.0
        )));
        assert!(refused(|| entrapment_q(
            &[1.0, 2.0],
            &[false, true],
            &[true],
            1.0
        )));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let r = std::panic::catch_unwind(move || {
                entrapment_q(&[1.0, 2.0], &[false, true], &[true, false], bad)
            });
            assert!(r.is_err(), "ratio {bad} must be refused");
        }
        assert_eq!(
            entrapment_q(&[2.0, 1.0], &[false, true], &[true, false], 1.0).len(),
            2
        );
    }

    #[test]
    fn entrapment_q_ranks_real_above_spike_in() {
        // Two real targets score highest, then an entrapment, then a real, then
        // entrapment. Real=is_real, entrapment=is_entrapment; a decoy row is
        // ranked but counts toward neither.
        let scores = vec![10.0, 9.0, 8.0, 7.0, 6.0, 5.0];
        let is_entrap = vec![false, false, true, false, true, false];
        let is_real = vec![true, true, false, true, false, false]; // last row = decoy
        let q = entrapment_q(&scores, &is_entrap, &is_real, 1.0);
        // +1 finite-sample pseudocount: raw FDP walk (ratio=1) is
        // [1, .5, 1, 2/3, 1, 1], monotonized worst->best to [.5, .5, 2/3, 2/3, 1, 1].
        // Even the top real targets are not q=0.
        assert!((q[0] - 0.5).abs() < 1e-9 && (q[1] - 0.5).abs() < 1e-9);
        // At the 3rd-ranked real target: (1 entrap + 1) / 3 real = 2/3.
        assert!((q[3] - 2.0 / 3.0).abs() < 1e-9);
        // A larger library-size ratio inflates the estimate (more conservative).
        let q2 = entrapment_q(&scores, &is_entrap, &is_real, 2.0);
        assert!(q2[3] >= q[3]);
        // Determinism: identical inputs give identical output.
        assert_eq!(q, entrapment_q(&scores, &is_entrap, &is_real, 1.0));
    }

    #[test]
    fn entrapment_q_tied_scores_share_one_q() {
        // Tied scores must all receive the same q regardless of within-tie order.
        let scores = vec![5.0, 5.0, 5.0];
        let is_entrap = vec![false, true, false];
        let is_real = vec![true, false, true];
        let q = entrapment_q(&scores, &is_entrap, &is_real, 1.0);
        assert!((q[0] - q[1]).abs() < 1e-12 && (q[1] - q[2]).abs() < 1e-12);
    }

    #[test]
    fn non_finite_scores_terminate_and_rank_last() {
        // Regression: the tied-block walk advances on `score == s`, and `NaN == NaN` is
        // false, so a NaN score made both kernels spin forever. `rescore.rs` validates
        // finiteness before calling in, but `rescoring.rs` (train scores) and
        // `search_seed.rs` (raw hyperscore) do not, so the failure mode was a silent
        // hang in a long batch job. This test would not terminate before the fix.
        // Four finite targets, then a +inf decoy and a NaN target. Enough finite targets
        // that q is informative: with only one the (n_decoys+1)/n_targets pseudocount
        // pins it at 1.0 and the test could not discriminate.
        let s = vec![
            (10.0, false),
            (9.0, false),
            (8.0, false),
            (7.0, false),
            (f64::INFINITY, true),
            (f64::NAN, false),
        ];
        let q = target_decoy_q(&s);
        assert_eq!(q.len(), 6);
        assert!(q.iter().all(|v| v.is_finite()), "q must be finite: {q:?}");
        // Every non-finite score maps to the worst key, so the +inf decoy is ranked last
        // rather than first. That is the conservative direction and the reason for not
        // sorting NaN natively: under `total_cmp` a positive NaN outranks every real
        // score, which would have put a garbage row at the top of the list.
        for (i, v) in q.iter().take(4).enumerate() {
            assert!(
                *v <= 0.25 + 1e-12,
                "finite target {i} should keep q = 1/4, got {v} (a non-finite score \
                 outranking it would raise this): {q:?}"
            );
        }
    }

    #[test]
    fn entrapment_q_terminates_on_non_finite_scores() {
        let scores = vec![f64::NAN, 5.0, 3.0, f64::INFINITY];
        let is_entrap = vec![false, false, true, false];
        let is_real = vec![true, true, false, true];
        let q = entrapment_q(&scores, &is_entrap, &is_real, 1.0);
        assert_eq!(q.len(), 4);
        assert!(
            q.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
            "{q:?}"
        );
    }

    #[test]
    fn q_parallel_path_is_bit_identical_above_threshold() {
        let n = 70_000usize;
        assert!(n > PAR_Q_THRESHOLD);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut td_pairs = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut is_entrap = Vec::with_capacity(n);
        let mut is_real = Vec::with_capacity(n);
        for _ in 0..n {
            let r = next();
            let s = match r % 13 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                _ => ((r >> 8) % 61) as f64 * 0.25 - 7.5,
            };
            td_pairs.push((s, r % 3 == 0));
            scores.push(s);
            let cls = (r >> 32) % 4;
            is_entrap.push(cls == 0 || cls == 3);
            is_real.push(cls == 1 || cls == 3);
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&target_decoy_q(&td_pairs)),
            bits(&target_decoy_q_reference(&td_pairs))
        );
        assert_eq!(
            bits(&entrapment_q(&scores, &is_entrap, &is_real, 1.35)),
            bits(&entrapment_q_reference(&scores, &is_entrap, &is_real, 1.35))
        );
        // All-target and all-decoy above PAR_Q_THRESHOLD.
        for flag in [false, true] {
            let uniform: Vec<(f64, bool)> = (0..n).map(|i| ((i % 7) as f64, flag)).collect();
            assert_eq!(
                bits(&target_decoy_q(&uniform)),
                bits(&target_decoy_q_reference(&uniform))
            );
        }
    }

    #[test]
    fn target_decoy_q_into_reuses_scratch_across_growing_shrinking_and_empty_calls() {
        let mut state = 0x517C_C1B7_2722_0A95u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut scratch = QScratch::default();
        let mut peak_cap = 0usize;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for n in [0usize, 1, 70_000, 128, 0, 65_536, 70_001] {
            let mut scores = Vec::with_capacity(n);
            let mut decoy = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next();
                scores.push(match r % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => f64::NEG_INFINITY,
                    _ => ((r >> 8) % 53) as f64 * 0.5 - 12.0,
                });
                decoy.push(r % 4 == 0);
            }
            let got = target_decoy_q_into(&scores, &decoy, &mut scratch);
            let want = target_decoy_q_split(&scores, &decoy);
            assert_eq!(bits(&got), bits(&want), "n = {n}");
            if n == 70_000 {
                peak_cap = scratch.ranked.capacity();
                assert!(peak_cap >= 70_000);
            } else if n < 70_000 && peak_cap > 0 {
                assert_eq!(scratch.ranked.capacity(), peak_cap);
            } else if n == 70_001 {
                assert!(scratch.ranked.capacity() >= 70_001);
            }
        }
    }

    #[test]
    fn entrapment_q_by_matches_entrapment_q_and_validates_ratio() {
        let mut state = 0xBF58_476D_1CE4_E5B9u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for n in [0usize, 1, 4096, 70_000] {
            let mut scores = Vec::with_capacity(n);
            let mut is_entrap = Vec::with_capacity(n);
            let mut is_real = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next();
                scores.push(match r % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => f64::INFINITY,
                    _ => ((r >> 8) % 37) as f64 * 0.25 - 4.0,
                });
                let cls = (r >> 32) % 4;
                is_entrap.push(cls == 0 || cls == 3);
                is_real.push(cls == 1 || cls == 3);
            }
            for ratio in [0.37f64, 1.0, 2.5] {
                let got = entrapment_q_by(n, ratio, |i| (scores[i], is_entrap[i], is_real[i]));
                let want = entrapment_q(&scores, &is_entrap, &is_real, ratio);
                assert_eq!(bits(&got), bits(&want), "n = {n}, ratio = {ratio}");
            }
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let r =
                std::panic::catch_unwind(move || entrapment_q_by(2, bad, |_| (1.0, false, true)));
            assert!(r.is_err(), "ratio {bad} must be refused");
        }
    }
}
