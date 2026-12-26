//! MaxLFQ / directLFQ cross-run label-free quantification
//! (docs/12_quant_lfq_align_mbr_report_audit.md, beyond-MVP). These are
//! inherently MULTI-RUN methods: they reconstruct a
//! per-sample protein abundance profile from the pairwise median log-ratios of
//! the features shared between samples (MaxLFQ: peptide-level; directLFQ:
//! ion/fragment-level), so with a single run there are no cross-sample ratios and
//! the profile reduces to the per-sample summed intensity. The shared core is
//! [`lfq_profile`]; the two methods differ only in the feature granularity the
//! caller passes.
//!
//! The `quant-lfq` command lives here too: [`run_lfq_combine_grouped`] reads the per-run
//! quant tables, divides each run by its size factor and writes the protein-by-run matrix
//! with its precursor and peptide siblings; `run-experiment` runs it on every multi-run
//! experiment (`lfq_maxlfq.parquet`, `lfq_size_factors.tsv`).

use std::cmp::Ordering;
use std::collections::HashMap;

use anyhow::{anyhow, Context as _, Result};
use arrow::array::{Array, Float64Array, Int32Array};
use mumdia_core::config::NormalizeMethod;
use mumdia_io::table::{
    require_no_nulls, Col, StrBatch, StrInterner, TableFile, TableWriter, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use tracing::{info, warn};

use crate::stages::quant_pattern::median_in_place_or;

const LFQ_SCRATCH_CAP_LIMIT: usize = 524_288; // 4 MiB of f64

#[derive(Default)]
struct LfqScratch {
    colsum: Vec<f64>,
    colcount: Vec<usize>,
    active: Vec<usize>,
    sample_to_active: Vec<usize>,
    logs_sm: Vec<f64>,
    csc_off: Vec<usize>,
    csc_cursor: Vec<usize>,
    csc_row: Vec<u32>,
    csc_log: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    d: Vec<f64>,
    uf: Vec<usize>,
    root_to_comp: Vec<usize>,
    idx: Vec<usize>,
    comp_sizes: Vec<usize>,
    comp_member_off: Vec<usize>,
    comp_members: Vec<usize>,
    comp_edge_counts: Vec<usize>,
    comp_edge_off: Vec<usize>,
    comp_edges: Vec<(usize, usize, f64)>,
    c_rhs: Vec<f64>,
    x_sol: Vec<f64>,
    chol_g: Vec<f64>,
    chol_y: Vec<f64>,
}

impl LfqScratch {
    #[inline]
    fn shrink_outliers(&mut self) {
        if self.logs_sm.capacity() > LFQ_SCRATCH_CAP_LIMIT {
            self.logs_sm = Vec::new();
        }
        if self.csc_row.capacity() > LFQ_SCRATCH_CAP_LIMIT {
            self.csc_row = Vec::new();
        }
        if self.csc_log.capacity() > LFQ_SCRATCH_CAP_LIMIT {
            self.csc_log = Vec::new();
        }
    }
}

/// Solve the reduced SPD Laplacian system `L x = c` (first variable fixed at `x[0] = 0`) via
/// in-place lower-triangular Cholesky-Banachiewicz factorization (`A = G G^T`), reusing caller
/// scratch buffers. Returns `false` if any diagonal pivot is non-finite or `<= 1e-12`, letting
/// the caller fall back to pivoted Gaussian elimination.
fn solve_cholesky_reduced_into(
    n: usize,
    ce: &[(usize, usize, f64)],
    c: &[f64],
    g: &mut Vec<f64>,
    y: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> bool {
    let m = n - 1;
    g.clear();
    g.resize(m * m, 0.0);
    for &(ia, ib, _) in ce {
        if ia > 0 {
            let r = ia - 1;
            g[r * m + r] += 1.0;
        }
        if ib > 0 {
            let r = ib - 1;
            g[r * m + r] += 1.0;
        }
        if ia > 0 && ib > 0 {
            let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
            g[(hi - 1) * m + (lo - 1)] -= 1.0;
        }
    }
    for i in 0..m {
        let row_i = i * m;
        for j in 0..i {
            let row_j = j * m;
            let dot: f64 = g[row_i..row_i + j]
                .iter()
                .zip(&g[row_j..row_j + j])
                .map(|(&a, &b)| a * b)
                .sum();
            g[row_i + j] = (g[row_i + j] - dot) / g[row_j + j];
        }
        let diag_dot: f64 = g[row_i..row_i + i].iter().map(|&v| v * v).sum();
        let diag = g[row_i + i] - diag_dot;
        if !diag.is_finite() || diag <= 1e-12 {
            return false;
        }
        g[row_i + i] = diag.sqrt();
    }
    // Forward substitution: G y = c[1..].
    y.clear();
    y.resize(m, 0.0);
    for i in 0..m {
        let row_i = i * m;
        let dot: f64 = g[row_i..row_i + i]
            .iter()
            .zip(&y[..i])
            .map(|(&a, &b)| a * b)
            .sum();
        y[i] = (c[i + 1] - dot) / g[row_i + i];
    }
    // Row-oriented saxpy backward substitution: G^T x_free = y.
    for i in (0..m).rev() {
        let row_i = i * m;
        let xi = y[i] / g[row_i + i];
        y[i] = xi;
        for (yj, &gij) in y[..i].iter_mut().zip(&g[row_i..row_i + i]) {
            *yj -= gij * xi;
        }
    }
    x.clear();
    x.reserve(n);
    x.push(0.0);
    x.extend_from_slice(y);
    true
}

#[cfg(test)]
fn solve_cholesky_reduced(n: usize, ce: &[(usize, usize, f64)], c: &[f64]) -> Option<Vec<f64>> {
    let mut g = Vec::new();
    let mut y = Vec::new();
    let mut x = Vec::new();
    solve_cholesky_reduced_into(n, ce, c, &mut g, &mut y, &mut x).then_some(x)
}

/// Fallback dense Gaussian elimination with partial pivoting for the reduced normal system
/// `L x = c` with `x[0] = 0`.
fn solve_fixed_from_edges(n: usize, ce: &[(usize, usize, f64)], c: &[f64]) -> Vec<f64> {
    if n <= 1 {
        return vec![0.0; n];
    }
    let mut l = vec![0.0f64; n * n];
    for &(ia, ib, _) in ce {
        l[ia * n + ia] += 1.0;
        l[ib * n + ib] += 1.0;
        l[ia * n + ib] -= 1.0;
        l[ib * n + ia] -= 1.0;
    }
    let m = n - 1; // free variables are indices 1..n
    let w = m + 1; // augmented [A | b], row-major m x w
    let mut a = vec![0.0f64; m * w];
    for i in 0..m {
        a[i * w..i * w + m].copy_from_slice(&l[(i + 1) * n + 1..(i + 2) * n]);
        a[i * w + m] = c[i + 1];
    }
    // forward elimination with partial pivot
    for col in 0..m {
        let mut piv = col;
        for r in (col + 1)..m {
            if a[r * w + col].abs() > a[piv * w + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            let (head, tail) = a.split_at_mut(piv * w);
            head[col * w..col * w + w].swap_with_slice(&mut tail[..w]);
        }
        let d = a[col * w + col];
        if d.abs() < 1e-12 {
            continue;
        }
        let (head, tail) = a.split_at_mut((col + 1) * w);
        let pivot_row = &head[col * w..];
        for row in tail.chunks_exact_mut(w) {
            let f = row[col] / d;
            if f == 0.0 {
                continue;
            }
            for (value, &pivot_value) in row[col..].iter_mut().zip(pivot_row[col..].iter()) {
                *value -= f * pivot_value;
            }
        }
    }
    // back substitution
    let mut x = vec![0.0f64; n]; // x[0] fixed at 0
    for i in (0..m).rev() {
        let mut s = a[i * w + m];
        for j in (i + 1)..m {
            s -= a[i * w + j] * x[j + 1];
        }
        let d = a[i * w + i];
        x[i + 1] = if d.abs() < 1e-12 { 0.0 } else { s / d };
    }
    x
}

/// Partition `edges` into connected components via flat-CSR member and edge arrays inside
/// `scratch`, solve each component (with `O(1)` `n == 2`, `O(n)` complete-graph `K_n`, and SPD
/// Cholesky fast paths), and anchor to measured totals.
fn solve_components_with_scratch(n_samples: usize, scratch: &mut LfqScratch, out: &mut [f64]) {
    debug_assert_eq!(out.len(), n_samples);
    scratch.uf.clear();
    scratch.uf.extend(0..n_samples);
    fn find(uf: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while uf[r] != r {
            r = uf[r];
        }
        let mut c = x;
        while uf[c] != c {
            let nx = uf[c];
            uf[c] = r;
            c = nx;
        }
        r
    }
    for &(a, b, _) in &scratch.edges {
        let ra = find(&mut scratch.uf, a);
        let rb = find(&mut scratch.uf, b);
        scratch.uf[ra] = rb;
    }
    // Pass 1: assign component ids in ascending sample order and count members per component.
    scratch.root_to_comp.clear();
    scratch.root_to_comp.resize(n_samples, usize::MAX);
    scratch.idx.clear();
    scratch.idx.resize(n_samples, 0);
    scratch.comp_sizes.clear();
    for s in 0..n_samples {
        let r = find(&mut scratch.uf, s);
        let cid = scratch.root_to_comp[r];
        let cid = if cid == usize::MAX {
            let id = scratch.comp_sizes.len();
            scratch.root_to_comp[r] = id;
            scratch.comp_sizes.push(0);
            id
        } else {
            cid
        };
        scratch.idx[s] = scratch.comp_sizes[cid];
        scratch.comp_sizes[cid] += 1;
    }
    let n_comps = scratch.comp_sizes.len();
    scratch.comp_member_off.clear();
    scratch.comp_member_off.reserve(n_comps + 1);
    scratch.comp_member_off.push(0);
    let mut m_acc = 0usize;
    for &sz in &scratch.comp_sizes {
        m_acc += sz;
        scratch.comp_member_off.push(m_acc);
    }
    scratch.comp_members.clear();
    scratch.comp_members.resize(n_samples, 0);
    for s in 0..n_samples {
        let cid = scratch.root_to_comp[scratch.uf[s]];
        let pos = scratch.comp_member_off[cid] + scratch.idx[s];
        scratch.comp_members[pos] = s;
    }

    // Pass 2: count edges per component, prefix-sum offsets, and scatter edges in exact order.
    scratch.comp_edge_counts.clear();
    scratch.comp_edge_counts.resize(n_comps, 0);
    for &(a, _, _) in &scratch.edges {
        let cid = scratch.root_to_comp[scratch.uf[a]];
        scratch.comp_edge_counts[cid] += 1;
    }
    scratch.comp_edge_off.clear();
    scratch.comp_edge_off.reserve(n_comps + 1);
    scratch.comp_edge_off.push(0);
    let mut e_acc = 0usize;
    for &cnt in &scratch.comp_edge_counts {
        e_acc += cnt;
        scratch.comp_edge_off.push(e_acc);
    }
    scratch
        .comp_edge_counts
        .copy_from_slice(&scratch.comp_edge_off[..n_comps]);
    scratch.comp_edges.clear();
    scratch.comp_edges.resize(scratch.edges.len(), (0, 0, 0.0));
    for &(a, b, r) in &scratch.edges {
        let cid = scratch.root_to_comp[scratch.uf[a]];
        let pos = scratch.comp_edge_counts[cid];
        scratch.comp_edge_counts[cid] = pos + 1;
        scratch.comp_edges[pos] = (scratch.idx[a], scratch.idx[b], r);
    }

    for cid in 0..n_comps {
        let m_lo = scratch.comp_member_off[cid];
        let m_hi = scratch.comp_member_off[cid + 1];
        let members = &scratch.comp_members[m_lo..m_hi];
        let n = members.len();
        if n == 1 {
            let s = members[0];
            out[s] = scratch.colsum[s];
            continue;
        }
        let e_lo = scratch.comp_edge_off[cid];
        let e_hi = scratch.comp_edge_off[cid + 1];
        let ce = &scratch.comp_edges[e_lo..e_hi];
        scratch.c_rhs.clear();
        scratch.c_rhs.resize(n, 0.0);
        for &(ia, ib, r) in ce {
            scratch.c_rhs[ia] += r;
            scratch.c_rhs[ib] -= r;
        }
        if n == 2 {
            // Fast Path A: 2-node connected component has one edge and exact closed form.
            scratch.x_sol.clear();
            scratch.x_sol.push(0.0);
            scratch.x_sol.push(scratch.c_rhs[1]);
        } else if ce.len() as u64 == (n as u64) * ((n - 1) as u64) / 2 {
            // Fast Path B: complete graph `K_n` has `L = nI - 11^T`, exact O(n) closed form.
            let c0 = scratch.c_rhs[0];
            let nf = n as f64;
            scratch.x_sol.clear();
            scratch.x_sol.reserve(n);
            scratch.x_sol.push(0.0);
            for &ci in &scratch.c_rhs[1..] {
                scratch.x_sol.push((ci - c0) / nf);
            }
        } else if !solve_cholesky_reduced_into(
            n,
            ce,
            &scratch.c_rhs,
            &mut scratch.chol_g,
            &mut scratch.chol_y,
            &mut scratch.x_sol,
        ) {
            // General incomplete component (`n >= 3`): pivoted Gaussian elimination fallback.
            scratch.x_sol = solve_fixed_from_edges(n, ce, &scratch.c_rhs);
        }
        // Anchor so the component's exp-profile preserves its measured total.
        let measured: f64 = members.iter().map(|&s| scratch.colsum[s]).sum();
        let mut expsum: f64 = scratch.x_sol.iter().map(|v| v.exp()).sum();
        // A log-abundance past 709.78 (a long chain of large ratios from the sample fixed
        // at 0) overflows `exp`: the sum is infinite, the scale 0, and every sample of the
        // component infinity times 0. The profile is the same from any origin, so it is
        // taken from the largest log-abundance, where no term overflows. Only then: from
        // the fixed sample the terms round differently in their last bits.
        if !expsum.is_finite() {
            let top = scratch
                .x_sol
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            for v in &mut scratch.x_sol {
                *v -= top;
            }
            expsum = scratch.x_sol.iter().map(|v| v.exp()).sum();
        }
        let scale = if expsum > 0.0 { measured / expsum } else { 0.0 };
        for (i, &s) in members.iter().enumerate() {
            out[s] = if scratch.colcount[s] > 0 {
                scratch.x_sol[i].exp() * scale
            } else {
                0.0
            };
        }
    }
}

/// MaxLFQ-style per-sample profile. `mat[feature][sample]` holds the intensity
/// (positive) or `None` if the feature is missing in that sample. Returns a
/// per-sample abundance (length `n_samples`). Each connected component of the
/// feature-sharing graph is fit by least squares to the pairwise median log
/// ratios, then anchored so the component preserves its measured total intensity;
/// isolated samples fall back to their column sum.
///
/// The rows are taken as anything that borrows as `[Option<f64>]`, so a caller that
/// already owns the per-feature vectors (the cross-run combine, which rolls the same
/// features up at protein, precursor and peptide level) passes references rather than
/// three clones of every feature vector.
pub fn lfq_profile<R: AsRef<[Option<f64>]>>(mat: &[R], n_samples: usize) -> Vec<f64> {
    let mut scratch = LfqScratch::default();
    lfq_profile_dense_with_scratch(mat, n_samples, &mut scratch)
}

fn lfq_profile_dense_with_scratch<R: AsRef<[Option<f64>]>>(
    mat: &[R],
    n_samples: usize,
    scratch: &mut LfqScratch,
) -> Vec<f64> {
    if n_samples == 0 {
        return Vec::new();
    }
    let m = mat.len();
    if m == 0 {
        return vec![0.0f64; n_samples];
    }
    if m == 1 {
        let mut out = vec![0.0f64; n_samples];
        let row = mat[0].as_ref();
        let mut all_finite = true;
        for (s, dst) in out.iter_mut().enumerate() {
            if let Some(v) = row.get(s).copied().flatten() {
                if v > 0.0 {
                    *dst = v;
                    if !v.is_finite() {
                        all_finite = false;
                    }
                }
            }
        }
        if n_samples == 1 || all_finite {
            return out;
        }
    }
    scratch.colsum.clear();
    scratch.colsum.resize(n_samples, 0.0);
    scratch.colcount.clear();
    scratch.colcount.resize(n_samples, 0);
    for row in mat {
        let row = row.as_ref();
        for s in 0..n_samples {
            if let Some(v) = row.get(s).copied().flatten() {
                if v > 0.0 {
                    scratch.colsum[s] += v;
                    scratch.colcount[s] += 1;
                }
            }
        }
    }
    if n_samples == 1 || (m <= 1 && scratch.colsum.iter().all(|v| v.is_finite())) {
        return scratch.colsum.clone();
    }
    scratch.active.clear();
    for (s, &cnt) in scratch.colcount.iter().enumerate() {
        if cnt > 0 {
            scratch.active.push(s);
        }
    }
    let na = scratch.active.len();
    if na <= 1 {
        return scratch.colsum.clone();
    }
    let nnz: usize = scratch.active.iter().map(|&s| scratch.colcount[s]).sum();
    scratch.edges.clear();
    if m <= 16 || nnz.saturating_mul(4) >= na.saturating_mul(m) {
        // Sample-major dense path (completeness >= 25%).
        scratch.logs_sm.clear();
        scratch.logs_sm.resize(na * m, f64::NAN);
        for (ri, row) in mat.iter().enumerate() {
            let row = row.as_ref();
            for (ai, &s) in scratch.active.iter().enumerate() {
                if let Some(v) = row.get(s).copied().flatten() {
                    if v > 0.0 {
                        scratch.logs_sm[ai * m + ri] = v.ln();
                    }
                }
            }
        }
        for ia in 0..na {
            let a = scratch.active[ia];
            let col_a = &scratch.logs_sm[ia * m..(ia + 1) * m];
            for ib in (ia + 1)..na {
                let b = scratch.active[ib];
                let col_b = &scratch.logs_sm[ib * m..(ib + 1) * m];
                scratch.d.clear();
                for (&la, &lb) in col_a.iter().zip(col_b) {
                    if !la.is_nan() && !lb.is_nan() {
                        scratch.d.push(la - lb);
                    }
                }
                if !scratch.d.is_empty() {
                    scratch
                        .edges
                        .push((a, b, median_in_place_or(&mut scratch.d, 0.0)));
                }
            }
        }
    } else {
        // Sample-major sparse CSC path (completeness < 25%).
        scratch.csc_off.clear();
        scratch.csc_off.reserve(na + 1);
        scratch.csc_off.push(0);
        let mut off_acc = 0usize;
        for &s in &scratch.active {
            off_acc += scratch.colcount[s];
            scratch.csc_off.push(off_acc);
        }
        scratch.csc_cursor.clear();
        scratch.csc_cursor.extend_from_slice(&scratch.csc_off[..na]);
        scratch.csc_row.clear();
        scratch.csc_row.resize(off_acc, 0);
        scratch.csc_log.clear();
        scratch.csc_log.resize(off_acc, 0.0);
        for (ri, row) in mat.iter().enumerate() {
            let ri_u32 = ri as u32;
            let row = row.as_ref();
            for (ai, &s) in scratch.active.iter().enumerate() {
                if let Some(v) = row.get(s).copied().flatten() {
                    if v > 0.0 {
                        let pos = scratch.csc_cursor[ai];
                        scratch.csc_row[pos] = ri_u32;
                        scratch.csc_log[pos] = v.ln();
                        scratch.csc_cursor[ai] = pos + 1;
                    }
                }
            }
        }
        for ia in 0..na {
            let a = scratch.active[ia];
            let a_lo = scratch.csc_off[ia];
            let a_hi = scratch.csc_cursor[ia];
            let ra = &scratch.csc_row[a_lo..a_hi];
            let la = &scratch.csc_log[a_lo..a_hi];
            if ra.is_empty() {
                continue;
            }
            let (ra_first, ra_last) = (ra[0], ra[ra.len() - 1]);
            for ib in (ia + 1)..na {
                let b_lo = scratch.csc_off[ib];
                let b_hi = scratch.csc_cursor[ib];
                let rb = &scratch.csc_row[b_lo..b_hi];
                if rb.is_empty() || ra_first > rb[rb.len() - 1] || rb[0] > ra_last {
                    continue;
                }
                let lb = &scratch.csc_log[b_lo..b_hi];
                scratch.d.clear();
                let (mut pa, mut pb) = (0usize, 0usize);
                while pa < ra.len() && pb < rb.len() {
                    match ra[pa].cmp(&rb[pb]) {
                        Ordering::Less => pa += 1,
                        Ordering::Greater => pb += 1,
                        Ordering::Equal => {
                            scratch.d.push(la[pa] - lb[pb]);
                            pa += 1;
                            pb += 1;
                        }
                    }
                }
                if !scratch.d.is_empty() {
                    let b = scratch.active[ib];
                    scratch
                        .edges
                        .push((a, b, median_in_place_or(&mut scratch.d, 0.0)));
                }
            }
        }
    }
    let mut out = vec![0.0f64; n_samples];
    solve_components_with_scratch(n_samples, scratch, &mut out);
    scratch.shrink_outliers();
    out
}

/// Sparse CSR counterpart to [`lfq_profile`], bit-identical on every input.
#[cfg(test)]
fn lfq_profile_sparse(rows: &[(&[u32], &[f64])], n_samples: usize) -> Vec<f64> {
    let mut scratch = LfqScratch::default();
    lfq_profile_sparse_with_scratch(rows, n_samples, &mut scratch)
}

/// Sparse CSR counterpart to [`lfq_profile`] reusing `scratch`, bit-identical on every input.
fn lfq_profile_sparse_with_scratch(
    rows: &[(&[u32], &[f64])],
    n_samples: usize,
    scratch: &mut LfqScratch,
) -> Vec<f64> {
    if n_samples == 0 {
        return Vec::new();
    }
    let m = rows.len();
    if m == 0 {
        return vec![0.0f64; n_samples];
    }
    if m == 1 {
        let mut out = vec![0.0f64; n_samples];
        let mut all_finite = true;
        let (runs, vals) = rows[0];
        for (&r, &v) in runs.iter().zip(vals) {
            let s = r as usize;
            if s < n_samples && v > 0.0 {
                out[s] += v;
                if !out[s].is_finite() {
                    all_finite = false;
                }
            }
        }
        if n_samples == 1 || all_finite {
            return out;
        }
    }
    scratch.colsum.clear();
    scratch.colsum.resize(n_samples, 0.0);
    scratch.colcount.clear();
    scratch.colcount.resize(n_samples, 0);
    for &(runs, vals) in rows {
        for (&r, &v) in runs.iter().zip(vals) {
            let s = r as usize;
            if s < n_samples && v > 0.0 {
                scratch.colsum[s] += v;
                scratch.colcount[s] += 1;
            }
        }
    }
    if n_samples == 1 || (m <= 1 && scratch.colsum.iter().all(|v| v.is_finite())) {
        return scratch.colsum.clone();
    }
    scratch.active.clear();
    scratch.sample_to_active.clear();
    scratch.sample_to_active.resize(n_samples, usize::MAX);
    let mut nnz = 0usize;
    for (s, &cnt) in scratch.colcount.iter().enumerate() {
        if cnt > 0 {
            scratch.sample_to_active[s] = scratch.active.len();
            scratch.active.push(s);
            nnz += cnt;
        }
    }
    let na = scratch.active.len();
    if na <= 1 {
        return scratch.colsum.clone();
    }
    scratch.edges.clear();
    if m <= 16 || nnz.saturating_mul(4) >= na.saturating_mul(m) {
        // Sample-major dense path (completeness >= 25%).
        scratch.logs_sm.clear();
        scratch.logs_sm.resize(na * m, f64::NAN);
        for (ri, &(runs, vals)) in rows.iter().enumerate() {
            for (&r, &v) in runs.iter().zip(vals) {
                let s = r as usize;
                if s < n_samples && v > 0.0 {
                    let ai = scratch.sample_to_active[s];
                    scratch.logs_sm[ai * m + ri] = v.ln();
                }
            }
        }
        for ia in 0..na {
            let a = scratch.active[ia];
            let col_a = &scratch.logs_sm[ia * m..(ia + 1) * m];
            for ib in (ia + 1)..na {
                let b = scratch.active[ib];
                let col_b = &scratch.logs_sm[ib * m..(ib + 1) * m];
                scratch.d.clear();
                for (&la, &lb) in col_a.iter().zip(col_b) {
                    if !la.is_nan() && !lb.is_nan() {
                        scratch.d.push(la - lb);
                    }
                }
                if !scratch.d.is_empty() {
                    scratch
                        .edges
                        .push((a, b, median_in_place_or(&mut scratch.d, 0.0)));
                }
            }
        }
    } else {
        // Sample-major sparse CSC path (completeness < 25%).
        scratch.csc_off.clear();
        scratch.csc_off.reserve(na + 1);
        scratch.csc_off.push(0);
        let mut off_acc = 0usize;
        for &s in &scratch.active {
            off_acc += scratch.colcount[s];
            scratch.csc_off.push(off_acc);
        }
        scratch.csc_cursor.clear();
        scratch.csc_cursor.extend_from_slice(&scratch.csc_off[..na]);
        scratch.csc_row.clear();
        scratch.csc_row.resize(off_acc, 0);
        scratch.csc_log.clear();
        scratch.csc_log.resize(off_acc, 0.0);
        for (ri, &(runs, vals)) in rows.iter().enumerate() {
            let ri_u32 = ri as u32;
            for (&r, &v) in runs.iter().zip(vals) {
                let s = r as usize;
                if s < n_samples && v > 0.0 {
                    let ai = scratch.sample_to_active[s];
                    let start = scratch.csc_off[ai];
                    let cur = scratch.csc_cursor[ai];
                    let lv = v.ln();
                    if cur > start && scratch.csc_row[cur - 1] == ri_u32 {
                        scratch.csc_log[cur - 1] = lv;
                    } else {
                        scratch.csc_row[cur] = ri_u32;
                        scratch.csc_log[cur] = lv;
                        scratch.csc_cursor[ai] = cur + 1;
                    }
                }
            }
        }
        for ia in 0..na {
            let a = scratch.active[ia];
            let a_lo = scratch.csc_off[ia];
            let a_hi = scratch.csc_cursor[ia];
            let ra = &scratch.csc_row[a_lo..a_hi];
            let la = &scratch.csc_log[a_lo..a_hi];
            if ra.is_empty() {
                continue;
            }
            let (ra_first, ra_last) = (ra[0], ra[ra.len() - 1]);
            for ib in (ia + 1)..na {
                let b_lo = scratch.csc_off[ib];
                let b_hi = scratch.csc_cursor[ib];
                let rb = &scratch.csc_row[b_lo..b_hi];
                if rb.is_empty() || ra_first > rb[rb.len() - 1] || rb[0] > ra_last {
                    continue;
                }
                let lb = &scratch.csc_log[b_lo..b_hi];
                scratch.d.clear();
                let (mut pa, mut pb) = (0usize, 0usize);
                while pa < ra.len() && pb < rb.len() {
                    match ra[pa].cmp(&rb[pb]) {
                        Ordering::Less => pa += 1,
                        Ordering::Greater => pb += 1,
                        Ordering::Equal => {
                            scratch.d.push(la[pa] - lb[pb]);
                            pa += 1;
                            pb += 1;
                        }
                    }
                }
                if !scratch.d.is_empty() {
                    let b = scratch.active[ib];
                    scratch
                        .edges
                        .push((a, b, median_in_place_or(&mut scratch.d, 0.0)));
                }
            }
        }
    }
    let mut out = vec![0.0f64; n_samples];
    solve_components_with_scratch(n_samples, scratch, &mut out);
    scratch.shrink_outliers();
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FeatureKey {
    pg: u32,
    pform: u32,
    charge: i32,
    frag: u32, // 0 when `!by_fragment`
}

/// Compact interned + sparse CSR feature-by-run intensity matrix.
/// Features are sorted in exact `(protein_group, pipe-joined feature key)` lexicographical order,
/// matching the previous `BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>>` iteration order.
/// Within each feature `f`, `csr_run[offsets[f]..offsets[f + 1]]` is strictly ascending.
struct LfqMatrix {
    n_runs: usize,
    pg_strings: Vec<String>,
    pform_strings: Vec<String>,
    features: Vec<FeatureKey>,
    offsets: Vec<usize>,
    csr_run: Vec<u32>,
    csr_val: Vec<f64>,
}

/// Single-feature fast representation for precursor / peptide grouping (avoids Vec alloc for
/// the >99% of precursors and 60-80% of peptides that have only 1 feature).
enum FeatList {
    One(u32),
    Many(Vec<u32>),
}

impl FeatList {
    #[inline]
    fn push(&mut self, fid: u32) {
        match self {
            FeatList::One(first) => {
                let prev = *first;
                *self = FeatList::Many(vec![prev, fid]);
            }
            FeatList::Many(v) => v.push(fid),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            FeatList::One(_) => 1,
            FeatList::Many(v) => v.len(),
        }
    }

    #[inline]
    fn fill_rows<'a>(&self, matrix: &'a LfqMatrix, buf: &mut Vec<(&'a [u32], &'a [f64])>) {
        buf.clear();
        match self {
            FeatList::One(fid) => buf.push(matrix.feature_row(*fid as usize)),
            FeatList::Many(v) => {
                buf.reserve(v.len());
                for &fid in v {
                    buf.push(matrix.feature_row(fid as usize));
                }
            }
        }
    }
}

/// Format `n` as base-10 ASCII into `buf` without heap allocation, returning the slice.
/// Works for all `i32`, including `i32::MIN` (`"-2147483648"`, 11 bytes <= 12).
#[inline]
fn i32_ascii(n: i32, buf: &mut [u8; 12]) -> &[u8] {
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    let mut pos = buf.len();
    if v == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while v > 0 {
            pos -= 1;
            buf[pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..]
}

/// Compare two `(peptidoform, charge[, fragment])` tuples in the exact byte order of
/// `format!("{pf}|{z}")` (when `fr_a`/`fr_b` are `None`) or `format!("{pf}|{z}|{fr}")`
/// (when `Some`), assuming neither peptidoform contains `'|'`.
#[inline]
fn cmp_feature_key(
    pf_a: &str,
    z_a: i32,
    fr_a: Option<&str>,
    pf_b: &str,
    z_b: i32,
    fr_b: Option<&str>,
) -> Ordering {
    let ab = pf_a.as_bytes();
    let bb = pf_b.as_bytes();
    if ab != bb {
        let m = ab.len().min(bb.len());
        let cmp = ab[..m].cmp(&bb[..m]);
        if cmp != Ordering::Equal {
            return cmp;
        }
        return if ab.len() < bb.len() {
            b'|'.cmp(&bb[m])
        } else {
            ab[m].cmp(&b'|')
        };
    }
    let mut ba = [0u8; 12];
    let mut bb_buf = [0u8; 12];
    let za = i32_ascii(z_a, &mut ba);
    let zb = i32_ascii(z_b, &mut bb_buf);
    match (fr_a, fr_b) {
        (Some(fa), Some(fb)) => {
            if za != zb {
                let m = za.len().min(zb.len());
                let cmp = za[..m].cmp(&zb[..m]);
                if cmp != Ordering::Equal {
                    return cmp;
                }
                return if za.len() < zb.len() {
                    b'|'.cmp(&zb[m])
                } else {
                    za[m].cmp(&b'|')
                };
            }
            fa.as_bytes().cmp(fb.as_bytes())
        }
        _ => za.cmp(zb),
    }
}

/// Borrow row `k` of a `StrBatch` without hashing or allocating.
#[inline]
fn str_batch_value<'a>(col: &'a StrBatch<'a>, k: usize) -> Option<&'a str> {
    match col {
        StrBatch::Plain(a) => (!a.is_null(k)).then(|| a.value(k)),
        StrBatch::Dict {
            keys,
            key_nulls,
            values,
        } => {
            if key_nulls.is_some_and(|n| n.is_null(k)) {
                return None;
            }
            let key = usize::try_from(keys[k])
                .ok()
                .filter(|&i| i < values.len())?;
            (!values.is_null(key)).then(|| values.value(key))
        }
    }
}

impl LfqMatrix {
    fn read(inputs: &[String], by_fragment: bool, quantity_column: &str) -> Result<LfqMatrix> {
        let n_runs = inputs.len();
        anyhow::ensure!(
            n_runs < u32::MAX as usize,
            "quant-lfq: {n_runs} inputs exceeds u32::MAX - 1"
        );
        let mut pg_interner = StrInterner::new();
        let mut pform_interner = StrInterner::new();
        let mut frag_interner = StrInterner::new();
        let mut feat_map: HashMap<FeatureKey, u32> = HashMap::new();
        let mut features: Vec<FeatureKey> = Vec::new();
        let mut feat_nnz: Vec<u32> = Vec::new();
        let mut feat_last_run: Vec<u32> = Vec::new();
        let mut feat_last_pos: Vec<u32> = Vec::new();
        let mut run_fids: Vec<Vec<u32>> = Vec::with_capacity(n_runs);
        let mut run_vals: Vec<Vec<f64>> = Vec::with_capacity(n_runs);

        let cols: Vec<&str> = if by_fragment {
            vec![
                "peptidoform",
                "charge",
                "protein_group",
                quantity_column,
                "fragment_name",
            ]
        } else {
            vec!["peptidoform", "charge", "protein_group", quantity_column]
        };
        let dict_cols: Vec<&str> = if by_fragment {
            vec!["peptidoform", "protein_group", "fragment_name"]
        } else {
            vec!["peptidoform", "protein_group"]
        };

        for (ri, path) in inputs.iter().enumerate() {
            let ri_u32 = ri as u32;
            let t = TableFile::open(path)?;
            let mut fids_r: Vec<u32> = Vec::new();
            let mut vals_r: Vec<f64> = Vec::new();
            let mut row_offset = 0usize;
            for b in t.batches_dict(Some(&cols), WRITE_TABLE_CHUNK_ROWS, &dict_cols)? {
                let b = b?;
                let schema = b.schema();
                let idx_pf = schema.index_of("peptidoform")?;
                let idx_ch = schema.index_of("charge")?;
                let idx_pg = schema.index_of("protein_group")?;
                let idx_q = schema.index_of(quantity_column)?;
                let pf_col = b.column(idx_pf);
                let pg_col = b.column(idx_pg);
                let pf_batch = StrBatch::of(pf_col)
                    .ok_or_else(|| anyhow!("column 'peptidoform' is not utf8"))?;
                require_no_nulls(pf_col.as_ref(), "peptidoform", path, row_offset)?;
                let pg_batch = StrBatch::of(pg_col)
                    .ok_or_else(|| anyhow!("column 'protein_group' is not utf8"))?;
                require_no_nulls(pg_col.as_ref(), "protein_group", path, row_offset)?;
                let ch_arr = b
                    .column(idx_ch)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| anyhow!("column 'charge' is not i32"))?;
                require_no_nulls(ch_arr, "charge", path, row_offset)?;
                let q_arr = b
                    .column(idx_q)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| anyhow!("column '{quantity_column}' is not f64"))?;
                let fr_batch = if by_fragment {
                    let idx_fr = schema.index_of("fragment_name")?;
                    let fr_col = b.column(idx_fr);
                    let view = StrBatch::of(fr_col)
                        .ok_or_else(|| anyhow!("column 'fragment_name' is not utf8"))?;
                    require_no_nulls(fr_col.as_ref(), "fragment_name", path, row_offset)?;
                    Some(view)
                } else {
                    None
                };

                pg_interner.begin(&pg_batch);
                pform_interner.begin(&pf_batch);
                if let Some(ref fb) = fr_batch {
                    frag_interner.begin(fb);
                }

                let ch_vals = ch_arr.values();
                let q_vals = q_arr.values();
                let q_has_nulls = q_arr.null_count() > 0;
                for k in 0..b.num_rows() {
                    if q_has_nulls && q_arr.is_null(k) {
                        continue;
                    }
                    let quantity = q_vals[k];
                    if !quantity.is_finite() || quantity <= 0.0 {
                        continue;
                    }
                    let pf_s = str_batch_value(&pf_batch, k).ok_or_else(|| {
                        anyhow!(
                            "{path}: column 'peptidoform' has a NULL dictionary value at row {}",
                            row_offset + k
                        )
                    })?;
                    let pg_s = str_batch_value(&pg_batch, k).ok_or_else(|| {
                        anyhow!(
                            "{path}: column 'protein_group' has a NULL dictionary value at row {}",
                            row_offset + k
                        )
                    })?;
                    // A decoy is never a quantity. `quant` writes none, but a table from
                    // elsewhere may hold them, and the peptide level below strips the marker,
                    // which would roll a decoy named after its target up with it.
                    if pf_s.starts_with(mumdia_core::constants::DECOY_PREFIX)
                        || pg_s.starts_with(mumdia_core::constants::DECOY_PREFIX)
                    {
                        continue;
                    }
                    // The pipe-joined feature order assumes peptidoforms never contain '|'.
                    anyhow::ensure!(
                        !pf_s.contains('|'),
                        "{path}: peptidoform '{pf_s}' holds a '|', which quant-lfq keys its features by"
                    );
                    let pg = pg_interner.row(&pg_batch, k).ok_or_else(|| {
                        anyhow!(
                            "{path}: column 'protein_group' has a NULL dictionary value at row {}",
                            row_offset + k
                        )
                    })?;
                    let pform = pform_interner.row(&pf_batch, k).ok_or_else(|| {
                        anyhow!(
                            "{path}: column 'peptidoform' has a NULL dictionary value at row {}",
                            row_offset + k
                        )
                    })?;
                    let frag = match &fr_batch {
                        Some(fb) => frag_interner.row(fb, k).ok_or_else(|| {
                            anyhow!(
                                "{path}: column 'fragment_name' has a NULL dictionary value at row {}",
                                row_offset + k
                            )
                        })?,
                        None => 0,
                    };
                    let key = FeatureKey {
                        pg,
                        pform,
                        charge: ch_vals[k],
                        frag,
                    };
                    let fid = if let Some(&id) = feat_map.get(&key) {
                        id
                    } else {
                        let id = u32::try_from(features.len())
                            .expect("quant-lfq: fewer than 2^32 distinct features");
                        feat_map.insert(key, id);
                        features.push(key);
                        feat_nnz.push(0);
                        feat_last_run.push(u32::MAX);
                        feat_last_pos.push(0);
                        id
                    };
                    let fi = fid as usize;
                    if feat_last_run[fi] == ri_u32 {
                        let pos = feat_last_pos[fi] as usize;
                        vals_r[pos] = vals_r[pos].max(quantity);
                    } else {
                        let pos = u32::try_from(fids_r.len())
                            .expect("quant-lfq: fewer than 2^32 observations per run");
                        fids_r.push(fid);
                        vals_r.push(quantity);
                        feat_last_run[fi] = ri_u32;
                        feat_last_pos[fi] = pos;
                        feat_nnz[fi] += 1;
                    }
                }
                row_offset += b.num_rows();
            }
            run_fids.push(fids_r);
            run_vals.push(vals_r);
        }

        drop(feat_map);
        drop(feat_last_run);
        drop(feat_last_pos);
        let pg_strings = pg_interner.into_values();
        let pform_strings = pform_interner.into_values();
        let frag_strings = if by_fragment {
            frag_interner.into_values()
        } else {
            Vec::new()
        };
        let n_feats = features.len();
        let mut feat_order: Vec<u32> = (0..n_feats as u32).collect();
        feat_order.sort_by(|&a, &b| {
            let fa = &features[a as usize];
            let fb = &features[b as usize];
            pg_strings[fa.pg as usize]
                .cmp(&pg_strings[fb.pg as usize])
                .then_with(|| {
                    let fr_a = by_fragment.then(|| frag_strings[fa.frag as usize].as_str());
                    let fr_b = by_fragment.then(|| frag_strings[fb.frag as usize].as_str());
                    cmp_feature_key(
                        &pform_strings[fa.pform as usize],
                        fa.charge,
                        fr_a,
                        &pform_strings[fb.pform as usize],
                        fb.charge,
                        fr_b,
                    )
                })
        });

        let mut old_to_new = vec![0u32; n_feats];
        let mut offsets = Vec::with_capacity(n_feats + 1);
        offsets.push(0usize);
        let mut total_nnz = 0usize;
        for (new_id, &old_id) in feat_order.iter().enumerate() {
            old_to_new[old_id as usize] = new_id as u32;
            total_nnz += feat_nnz[old_id as usize] as usize;
            offsets.push(total_nnz);
        }
        drop(feat_nnz);

        let sorted_features: Vec<FeatureKey> = feat_order
            .into_iter()
            .map(|old| features[old as usize])
            .collect();
        drop(features);
        drop(frag_strings);

        let mut csr_run = vec![0u32; total_nnz];
        let mut csr_val = vec![0.0f64; total_nnz];
        let mut write_cursor = offsets[..n_feats].to_vec();
        for (ri, (fids_r, vals_r)) in run_fids.into_iter().zip(run_vals).enumerate() {
            let r_u32 = ri as u32;
            for (old_fid, val) in fids_r.into_iter().zip(vals_r) {
                let new_fid = old_to_new[old_fid as usize] as usize;
                let slot = write_cursor[new_fid];
                csr_run[slot] = r_u32;
                csr_val[slot] = val;
                write_cursor[new_fid] = slot + 1;
            }
        }
        drop(write_cursor);
        drop(old_to_new);

        Ok(LfqMatrix {
            n_runs,
            pg_strings,
            pform_strings,
            features: sorted_features,
            offsets,
            csr_run,
            csr_val,
        })
    }

    #[inline]
    fn feature_row(&self, fid: usize) -> (&[u32], &[f64]) {
        let lo = self.offsets[fid];
        let hi = self.offsets[fid + 1];
        (&self.csr_run[lo..hi], &self.csr_val[lo..hi])
    }

    fn size_factors_counted(&self, runs: &[usize], method: NormalizeMethod) -> Vec<SizeFactor> {
        let n = runs.len();
        match method {
            NormalizeMethod::None => vec![
                SizeFactor {
                    factor: 1.0,
                    n_features: 0,
                };
                n
            ],
            NormalizeMethod::MedianRatio => {
                // A run with no quantified feature (a blank well, a failed injection) leaves no
                // feature complete over every run, which switched normalisation off for all of
                // them. It keeps factor 1 now, and the others are fitted over the rest.
                let mut run_to_k = vec![usize::MAX; self.n_runs];
                for (k, &r) in runs.iter().enumerate() {
                    run_to_k[r] = k;
                }
                let mut has_any = vec![false; n];
                for (&r, &v) in self.csr_run.iter().zip(&self.csr_val) {
                    let k = run_to_k[r as usize];
                    if k != usize::MAX && v > 0.0 {
                        has_any[k] = true;
                    }
                }
                let held: Vec<usize> = (0..n).filter(|&k| has_any[k]).collect();
                let mut run_to_held_pos = vec![usize::MAX; self.n_runs];
                for (hp, &k) in held.iter().enumerate() {
                    run_to_held_pos[runs[k]] = hp;
                }
                let mut lr: Vec<Vec<f64>> = vec![Vec::new(); n];
                if !held.is_empty() {
                    let mut logs = vec![0.0f64; held.len()];
                    for fid in 0..self.features.len() {
                        let (f_runs, f_vals) = self.feature_row(fid);
                        if f_runs.len() < held.len() {
                            continue;
                        }
                        let mut count = 0usize;
                        for (&r, &v) in f_runs.iter().zip(f_vals) {
                            let hp = run_to_held_pos[r as usize];
                            if hp != usize::MAX && v > 0.0 {
                                logs[hp] = v.log2();
                                count += 1;
                            }
                        }
                        if count == held.len() {
                            let refm = logs.iter().sum::<f64>() / held.len() as f64;
                            for (&k, &l) in held.iter().zip(&logs) {
                                lr[k].push(l - refm);
                            }
                        }
                    }
                }
                if held.len() < n {
                    let empty: Vec<usize> = (0..n)
                        .filter(|k| !held.contains(k))
                        .map(|k| runs[k])
                        .collect();
                    warn!(
                        runs = ?empty,
                        "quant-lfq: these runs (0-based, in input order) hold no quantified \
                         feature; they keep size factor 1, and the other runs' factors are \
                         estimated without them"
                    );
                }
                let complete = held.first().map_or(0, |&k| lr[k].len());
                if held.len() > 1 && complete < MIN_SIZE_FACTOR_FEATURES {
                    warn!(
                        features = complete,
                        runs = ?held.iter().map(|&k| runs[k]).collect::<Vec<_>>(),
                        "quant-lfq: the size factors of these runs rest on fewer than \
                         {MIN_SIZE_FACTOR_FEATURES} features quantified in all of them"
                    );
                }
                (0..n)
                    .map(|k| SizeFactor {
                        n_features: lr[k].len(),
                        factor: if lr[k].is_empty() {
                            1.0
                        } else {
                            2f64.powf(median_in_place_or(&mut lr[k], 0.0))
                        },
                    })
                    .collect()
            }
            NormalizeMethod::Median => {
                let mut run_to_k = vec![usize::MAX; self.n_runs];
                for (k, &r) in runs.iter().enumerate() {
                    run_to_k[r] = k;
                }
                let mut logs: Vec<Vec<f64>> = vec![Vec::new(); n];
                for fid in 0..self.features.len() {
                    let (f_runs, f_vals) = self.feature_row(fid);
                    for (&r, &v) in f_runs.iter().zip(f_vals) {
                        let k = run_to_k[r as usize];
                        if k != usize::MAX && v > 0.0 {
                            logs[k].push(v.log2());
                        }
                    }
                }
                let counts: Vec<usize> = logs.iter().map(Vec::len).collect();
                let med: Vec<f64> = (0..n)
                    .map(|k| {
                        if logs[k].is_empty() {
                            0.0
                        } else {
                            median_in_place_or(&mut logs[k], 0.0)
                        }
                    })
                    .collect();
                // The target is the median over the runs that hold a quantified feature. A run
                // without one (a blank, a failed injection) has no median: its placeholder 0
                // used to enter the target, so one real run at a median of 2^20 beside a blank
                // was divided by 2^10. It keeps factor 1.
                let mut m2: Vec<f64> = (0..n).filter(|&k| counts[k] > 0).map(|k| med[k]).collect();
                let target = median_in_place_or(&mut m2, 0.0);
                (0..n)
                    .map(|k| SizeFactor {
                        factor: if counts[k] > 0 {
                            2f64.powf(med[k] - target)
                        } else {
                            1.0
                        },
                        n_features: counts[k],
                    })
                    .collect()
            }
        }
    }

    fn grouped_size_factors(&self, groups: &[usize], method: NormalizeMethod) -> Vec<SizeFactor> {
        let mut members: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (r, &g) in groups.iter().enumerate() {
            members.entry(g).or_default().push(r);
        }
        let mut out = vec![
            SizeFactor {
                factor: 1.0,
                n_features: 0,
            };
            groups.len()
        ];
        for runs in members.values() {
            if runs.len() < 2 {
                continue;
            }
            for (k, f) in self
                .size_factors_counted(runs, method)
                .into_iter()
                .enumerate()
            {
                out[runs[k]] = f;
            }
        }
        out
    }
}

/// The cross-run precursor matrix `quant-lfq` writes next to the protein matrix at `lfq`.
pub fn precursor_lfq_path(lfq: &str) -> String {
    format!("{lfq}.precursor.parquet")
}

/// [`precursor_lfq_path`] when that file exists (an experiment from before the sibling
/// matrices has none).
pub fn precursor_lfq_sibling(lfq: &str) -> Option<String> {
    let p = precursor_lfq_path(lfq);
    std::path::Path::new(&p).is_file().then_some(p)
}

/// The size factor of each run of a cross-run LFQ, as [`run_lfq_combine_grouped`] applied
/// it, and the number of features it was estimated from.
#[derive(Clone, Debug, PartialEq)]
pub struct SizeFactor {
    pub factor: f64,
    /// Complete-case features of the run's group (`median_ratio`), the run's own features
    /// (`median`), or 0 when no factor was estimated (`none`, a group of one run, a run
    /// with no quantified feature, or no complete feature).
    pub n_features: usize,
}

/// Stream one sibling LFQ matrix (`.precursor.parquet` or `.peptide.parquet`) through an
/// uncapped [`TableWriter`] in [`WRITE_TABLE_CHUNK_ROWS`] chunks.
///
/// Solving groups in parallel batches of `WRITE_TABLE_CHUNK_ROWS / n` and flushing at
/// exact `WRITE_TABLE_CHUNK_ROWS` row boundaries bounds peak output memory to one chunk
/// while feeding the parquet encoder the exact chunk sequence `write_table` feeds it, so
/// the output file is byte-for-byte identical to whole-table `write_table`.
fn write_level_sparse<K: AsRef<str> + Sync>(
    path: &str,
    matrix: &LfqMatrix,
    groups: Vec<(K, i32, FeatList)>,
) -> Result<()> {
    let n = matrix.n_runs;
    let mut w = TableWriter::new(path);
    let (mut g_key, mut g_z, mut g_run, mut g_q, mut g_nf) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let flush = |w: &mut TableWriter,
                 g_key: &mut Vec<String>,
                 g_z: &mut Vec<i32>,
                 g_run: &mut Vec<i32>,
                 g_q: &mut Vec<f64>,
                 g_nf: &mut Vec<i32>|
     -> Result<()> {
        w.write_cols(vec![
            Col::Str("group".into(), std::mem::take(g_key)),
            Col::I32("charge".into(), std::mem::take(g_z)),
            Col::I32("run".into(), std::mem::take(g_run)),
            Col::F64("quantity".into(), std::mem::take(g_q)),
            Col::I32("n_features".into(), std::mem::take(g_nf)),
        ])
    };
    let groups_per_batch = (WRITE_TABLE_CHUNK_ROWS / n.max(1)).max(1);
    for batch in groups.chunks(groups_per_batch) {
        let profiles: Vec<Vec<f64>> = batch
            .par_iter()
            .map_init(
                || (Vec::new(), LfqScratch::default()),
                |(rows, scratch), (_, _, feats)| {
                    feats.fill_rows(matrix, rows);
                    lfq_profile_sparse_with_scratch(rows, n, scratch)
                },
            )
            .collect();
        for ((key, z, feats), prof) in batch.iter().zip(profiles) {
            let key_str = key.as_ref();
            let nf = feats.len() as i32;
            for (r, q) in prof.into_iter().enumerate() {
                g_key.push(key_str.to_owned());
                g_z.push(*z);
                g_run.push(r as i32);
                g_q.push(q);
                g_nf.push(nf);
                if g_run.len() == WRITE_TABLE_CHUNK_ROWS {
                    flush(
                        &mut w, &mut g_key, &mut g_z, &mut g_run, &mut g_q, &mut g_nf,
                    )?;
                }
            }
        }
    }
    // Flush the trailing partial chunk, or one empty chunk for a zero-row table so the
    // schema is fixed (matching `write_table` when `nrows == 0` or `nrows % chunk == 0`).
    if !g_run.is_empty() || w.rows() == 0 {
        flush(
            &mut w, &mut g_key, &mut g_z, &mut g_run, &mut g_q, &mut g_nf,
        )?;
    }
    w.close()?;
    Ok(())
}

/// Combine several per-run quant tables into a protein-by-run abundance matrix
/// with MaxLFQ (peptide-level: `by_fragment=false`, reads `peptide_quant`) or
/// directLFQ (ion-level: `by_fragment=true`, reads `fragment_quant`). Each
/// protein's feature-by-run intensity matrix is passed to the ratio-alignment
/// core `lfq_profile_sparse_with_scratch`. Output is long form: protein_group, run,
/// quantity, n_features. With one input this reduces to the per-run sum.
///
/// `normalize` applies a cross-run size factor to the feature-by-run matrix
/// before rollup (see `LfqMatrix::size_factors_counted`). `groups` holds one group index per input
/// (`quant.normalisation_scope = condition`): each group's factors are those of `normalize`
/// over that group's runs alone, so a group of one run keeps factor 1. `None` estimates one
/// set over every run. `quantity_column` names the intensity column of
/// the inputs: `quantity`, or `quantity_normalised` of the `peptide_quant_normalised`
/// tables of the cross-run normalisation (`stages::quant_norm`), which are then read
/// with `NormalizeMethod::None`. Returns the row count and each run's factor.
pub fn run_lfq_combine_grouped(
    inputs: &[String],
    by_fragment: bool,
    normalize: NormalizeMethod,
    groups: Option<&[usize]>,
    quantity_column: &str,
    out: &str,
) -> Result<(u64, Vec<SizeFactor>)> {
    let named: Vec<(&str, &str)> = inputs
        .iter()
        .map(|i| ("a per-run quant table", i.as_str()))
        .collect();
    mumdia_io::refuse_output_over_input(out, &named)?;
    let n = inputs.len();
    if let Some(g) = groups {
        anyhow::ensure!(
            g.len() == n,
            "quant-lfq: {} condition labels for {n} input tables",
            g.len()
        );
    }
    let mut matrix = LfqMatrix::read(inputs, by_fragment, quantity_column)?;
    // Cross-run normalization: one global size factor per run, estimated from the
    // whole feature-by-run matrix and applied before protein rollup so both the
    // MaxLFQ profile and any downstream ratio inherit the corrected scale.
    let sized = match groups {
        Some(g) => matrix.grouped_size_factors(g, normalize),
        None => matrix.size_factors_counted(&(0..n).collect::<Vec<_>>(), normalize),
    };
    let factors: Vec<f64> = sized.iter().map(|s| s.factor).collect();
    if normalize != NormalizeMethod::None {
        for (&r, v) in matrix.csr_run.iter().zip(matrix.csr_val.iter_mut()) {
            *v /= factors[r as usize];
        }
    }
    // Protein rollup: `matrix.features` is sorted by `(protein_group, pipe-joined feature key)`,
    // so each protein group occupies one contiguous range `lo..hi`.
    let mut protein_ranges: Vec<(u32, usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < matrix.features.len() {
        let pg = matrix.features[i].pg;
        let lo = i;
        while i < matrix.features.len() && matrix.features[i].pg == pg {
            i += 1;
        }
        protein_ranges.push((pg, lo, i));
    }
    let n_proteins = protein_ranges.len();
    let rows = {
        let mut w = TableWriter::new(out);
        let (mut c_pg, mut c_run, mut c_q, mut c_nf) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let flush = |w: &mut TableWriter,
                     c_pg: &mut Vec<String>,
                     c_run: &mut Vec<i32>,
                     c_q: &mut Vec<f64>,
                     c_nf: &mut Vec<i32>|
         -> Result<()> {
            w.write_cols(vec![
                Col::Str("protein_group".into(), std::mem::take(c_pg)),
                Col::I32("run".into(), std::mem::take(c_run)),
                Col::F64("quantity".into(), std::mem::take(c_q)),
                Col::I32("n_features".into(), std::mem::take(c_nf)),
            ])
        };
        let groups_per_batch = (WRITE_TABLE_CHUNK_ROWS / n.max(1)).max(1);
        for batch in protein_ranges.chunks(groups_per_batch) {
            let profiles: Vec<Vec<f64>> = batch
                .par_iter()
                .map_init(
                    || (Vec::new(), LfqScratch::default()),
                    |(rows, scratch), &(_, lo, hi)| {
                        rows.clear();
                        rows.reserve(hi - lo);
                        for fid in lo..hi {
                            rows.push(matrix.feature_row(fid));
                        }
                        lfq_profile_sparse_with_scratch(rows, n, scratch)
                    },
                )
                .collect();
            for (&(pg, lo, hi), prof) in batch.iter().zip(profiles) {
                let pgname = &matrix.pg_strings[pg as usize];
                let nf = (hi - lo) as i32;
                for (r, q) in prof.into_iter().enumerate() {
                    c_pg.push(pgname.clone());
                    c_run.push(r as i32);
                    c_q.push(q);
                    c_nf.push(nf);
                    if c_run.len() == WRITE_TABLE_CHUNK_ROWS {
                        flush(&mut w, &mut c_pg, &mut c_run, &mut c_q, &mut c_nf)?;
                    }
                }
            }
        }
        if !c_run.is_empty() || w.rows() == 0 {
            flush(&mut w, &mut c_pg, &mut c_run, &mut c_q, &mut c_nf)?;
        }
        w.close()?
    };
    drop(protein_ranges);

    // Peptide- and precursor-level matrices from the SAME normalized CSR features, written as
    // sibling files next to the protein matrix. Precursor structures drop before peptide
    // structures are built so the two sibling maps are never resident together.
    {
        let mut prec: HashMap<(u32, i32), FeatList> = HashMap::new();
        for (fid, f) in matrix.features.iter().enumerate() {
            let fid_u32 = fid as u32;
            match prec.entry((f.pform, f.charge)) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(FeatList::One(fid_u32));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut().push(fid_u32);
                }
            }
        }
        let mut prec_groups: Vec<(&str, i32, FeatList)> = prec
            .into_iter()
            .map(|((p, z), fl)| (matrix.pform_strings[p as usize].as_str(), z, fl))
            .collect();
        prec_groups.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
        write_level_sparse(&precursor_lfq_path(out), &matrix, prec_groups)?;
    }
    {
        let base_seq_by_pform: Vec<String> = matrix
            .pform_strings
            .iter()
            .map(|s| base_sequence(s))
            .collect();
        let mut pep: HashMap<&str, FeatList> = HashMap::new();
        for (fid, f) in matrix.features.iter().enumerate() {
            let fid_u32 = fid as u32;
            let seq = base_seq_by_pform[f.pform as usize].as_str();
            match pep.entry(seq) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(FeatList::One(fid_u32));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut().push(fid_u32);
                }
            }
        }
        let mut pep_groups: Vec<(&str, i32, FeatList)> =
            pep.into_iter().map(|(seq, fl)| (seq, -1, fl)).collect();
        pep_groups.sort_by(|a, b| a.0.cmp(b.0));
        write_level_sparse(&format!("{out}.peptide.parquet"), &matrix, pep_groups)?;
    }

    info!(
        proteins = n_proteins,
        runs = n,
        method = if by_fragment { "directlfq" } else { "maxlfq" },
        normalize = ?normalize,
        size_factors = ?factors,
        "quant-lfq: done (+ .peptide/.precursor sibling matrices)"
    );
    Ok((rows, sized))
}

/// The file name of the size-factor table `run-experiment` writes at the experiment root.
pub const LFQ_SIZE_FACTORS_TSV: &str = "lfq_size_factors.tsv";

/// Write the size factor of every run of a cross-run LFQ as a tab-separated table: `run`,
/// `condition` (empty when the run has none), `size_factor` (what the run's feature
/// intensities were divided by; 1 when none was applied) and `n_features` (the features it
/// was estimated from). One row per run, in run order.
pub fn write_size_factors_tsv(
    path: &str,
    runs: &[String],
    conditions: &[Option<String>],
    factors: &[SizeFactor],
) -> Result<()> {
    use std::io::Write;
    anyhow::ensure!(
        runs.len() == factors.len() && conditions.len() == runs.len(),
        "{path}: {} runs, {} conditions and {} size factors",
        runs.len(),
        conditions.len(),
        factors.len()
    );
    let mut w = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {path}"))?,
    );
    writeln!(w, "run\tcondition\tsize_factor\tn_features")?;
    for ((run, cond), f) in runs.iter().zip(conditions).zip(factors) {
        writeln!(
            w,
            "{run}\t{}\t{}\t{}",
            cond.as_deref().unwrap_or(""),
            f.factor,
            f.n_features
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Stripped base amino-acid sequence of a peptidoform: drop bracketed or
/// parenthesized modification blocks and any DECOY_ prefix, keep the residues.
/// Used to roll precursors up to peptide-level LFQ groups, and for the stripped sequences of
/// the TSV report.
pub(crate) fn base_sequence(peptidoform: &str) -> String {
    let s = mumdia_core::constants::strip_decoy_prefix(peptidoform);
    let mut out = String::with_capacity(s.len());
    let mut depth = 0i32;
    for c in s.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = (depth - 1).max(0),
            c if depth == 0 && c.is_ascii_alphabetic() => out.push(c),
            _ => {}
        }
    }
    out
}

/// Below this many complete-case features a median-ratio size factor is little more than a
/// guess, and `quant-lfq` warns.
const MIN_SIZE_FACTOR_FEATURES: usize = 20;

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::write_table;

    /// The implementation before the flat solve and the precomputed logs, verbatim: the
    /// reference the current one must equal bit for bit.
    mod reference {
        fn solve_fixed(l: &[Vec<f64>], c: &[f64]) -> Vec<f64> {
            let n = l.len();
            if n <= 1 {
                return vec![0.0; n];
            }
            let m = n - 1; // free variables are indices 1..n
            let mut a = vec![vec![0.0f64; m + 1]; m]; // augmented [A | b]
            for i in 0..m {
                for j in 0..m {
                    a[i][j] = l[i + 1][j + 1];
                }
                a[i][m] = c[i + 1];
            }
            // forward elimination with partial pivot
            for col in 0..m {
                let mut piv = col;
                for r in (col + 1)..m {
                    if a[r][col].abs() > a[piv][col].abs() {
                        piv = r;
                    }
                }
                a.swap(col, piv);
                let d = a[col][col];
                if d.abs() < 1e-12 {
                    continue;
                }
                let pivot_row = a[col].clone();
                for row in a[col + 1..m].iter_mut() {
                    let f = row[col] / d;
                    if f == 0.0 {
                        continue;
                    }
                    for (value, &pivot_value) in
                        row[col..=m].iter_mut().zip(pivot_row[col..=m].iter())
                    {
                        *value -= f * pivot_value;
                    }
                }
            }
            // back substitution
            let mut x = vec![0.0f64; n]; // x[0] fixed at 0
            for i in (0..m).rev() {
                let mut s = a[i][m];
                for j in (i + 1)..m {
                    s -= a[i][j] * x[j + 1];
                }
                let d = a[i][i];
                x[i + 1] = if d.abs() < 1e-12 { 0.0 } else { s / d };
            }
            x
        }

        pub fn lfq_profile<R: AsRef<[Option<f64>]>>(mat: &[R], n_samples: usize) -> Vec<f64> {
            let mut out = vec![0.0f64; n_samples];
            if n_samples == 0 {
                return out;
            }
            let mut colsum = vec![0.0f64; n_samples];
            let mut colcount = vec![0usize; n_samples];
            for row in mat {
                let row = row.as_ref();
                for s in 0..n_samples {
                    if let Some(v) = row.get(s).copied().flatten() {
                        if v > 0.0 {
                            colsum[s] += v;
                            colcount[s] += 1;
                        }
                    }
                }
            }
            if n_samples == 1 {
                return colsum;
            }

            // Pairwise median log-ratios (edges of the sample graph).
            let mut edges: Vec<(usize, usize, f64)> = Vec::new();
            for a in 0..n_samples {
                for b in (a + 1)..n_samples {
                    let mut d = Vec::new();
                    for row in mat {
                        let row = row.as_ref();
                        if let (Some(va), Some(vb)) =
                            (row.get(a).copied().flatten(), row.get(b).copied().flatten())
                        {
                            if va > 0.0 && vb > 0.0 {
                                d.push(va.ln() - vb.ln());
                            }
                        }
                    }
                    if !d.is_empty() {
                        edges.push((a, b, crate::stats::median_or(&mut d, 0.0)));
                    }
                }
            }

            // Connected components via union-find.
            let mut uf: Vec<usize> = (0..n_samples).collect();
            fn find(uf: &mut [usize], x: usize) -> usize {
                let mut r = x;
                while uf[r] != r {
                    r = uf[r];
                }
                let mut c = x;
                while uf[c] != c {
                    let nx = uf[c];
                    uf[c] = r;
                    c = nx;
                }
                r
            }
            for &(a, b, _) in &edges {
                let ra = find(&mut uf, a);
                let rb = find(&mut uf, b);
                uf[ra] = rb;
            }
            let mut comps: std::collections::HashMap<usize, Vec<usize>> =
                std::collections::HashMap::new();
            for s in 0..n_samples {
                let r = find(&mut uf, s);
                comps.entry(r).or_default().push(s);
            }

            for members in comps.values() {
                if members.len() == 1 {
                    let s = members[0];
                    out[s] = colsum[s];
                    continue;
                }
                let idx: std::collections::HashMap<usize, usize> =
                    members.iter().enumerate().map(|(i, &s)| (s, i)).collect();
                let n = members.len();
                let mut l = vec![vec![0.0f64; n]; n];
                let mut c = vec![0.0f64; n];
                for &(a, b, r) in &edges {
                    let (ia, ib) = match (idx.get(&a), idx.get(&b)) {
                        (Some(&ia), Some(&ib)) => (ia, ib),
                        _ => continue,
                    };
                    l[ia][ia] += 1.0;
                    l[ib][ib] += 1.0;
                    l[ia][ib] -= 1.0;
                    l[ib][ia] -= 1.0;
                    c[ia] += r;
                    c[ib] -= r;
                }
                let x = solve_fixed(&l, &c); // log-abundance, x[0] = 0
                                             // Anchor so the component's exp-profile preserves its measured total.
                let measured: f64 = members.iter().map(|&s| colsum[s]).sum();
                let expsum: f64 = x.iter().map(|v| v.exp()).sum();
                let scale = if expsum > 0.0 { measured / expsum } else { 0.0 };
                for (i, &s) in members.iter().enumerate() {
                    out[s] = if colcount[s] > 0 {
                        x[i].exp() * scale
                    } else {
                        0.0
                    };
                }
            }
            out
        }
    }

    use std::collections::BTreeMap;

    type BTreeFeatures = BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>>;

    impl LfqMatrix {
        fn from_btree(data: &BTreeFeatures) -> LfqMatrix {
            let n_runs = data
                .values()
                .flat_map(|feats| feats.values())
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            let mut pg_strings = Vec::new();
            let mut features = Vec::new();
            let mut offsets = vec![0usize];
            let mut csr_run = Vec::new();
            let mut csr_val = Vec::new();
            for (pg, feats) in data {
                let pg_id = pg_strings.len() as u32;
                pg_strings.push(pg.clone());
                for vec in feats.values() {
                    for (r, v) in vec.iter().enumerate() {
                        if let Some(val) = v.filter(|x| *x > 0.0) {
                            csr_run.push(r as u32);
                            csr_val.push(val);
                        }
                    }
                    features.push(FeatureKey {
                        pg: pg_id,
                        pform: 0,
                        charge: 0,
                        frag: 0,
                    });
                    offsets.push(csr_run.len());
                }
            }
            LfqMatrix {
                n_runs,
                pg_strings,
                pform_strings: Vec::new(),
                features,
                offsets,
                csr_run,
                csr_val,
            }
        }
    }

    fn size_factors(data: &BTreeFeatures, _n: usize, method: NormalizeMethod) -> Vec<f64> {
        let m = LfqMatrix::from_btree(data);
        m.size_factors_counted(&(0..m.n_runs).collect::<Vec<_>>(), method)
            .into_iter()
            .map(|s| s.factor)
            .collect()
    }

    fn size_factors_counted(
        data: &BTreeFeatures,
        runs: &[usize],
        method: NormalizeMethod,
    ) -> Vec<SizeFactor> {
        LfqMatrix::from_btree(data).size_factors_counted(runs, method)
    }

    fn grouped_size_factors(
        data: &BTreeFeatures,
        groups: &[usize],
        method: NormalizeMethod,
    ) -> Vec<SizeFactor> {
        LfqMatrix::from_btree(data).grouped_size_factors(groups, method)
    }

    fn dense_to_sparse(mat: &[Vec<Option<f64>>]) -> Vec<(Vec<u32>, Vec<f64>)> {
        mat.iter()
            .map(|row| {
                let mut runs = Vec::new();
                let mut vals = Vec::new();
                for (s, v) in row.iter().enumerate() {
                    if let Some(val) = *v {
                        if val > 0.0 {
                            runs.push(s as u32);
                            vals.push(val);
                        }
                    }
                }
                (runs, vals)
            })
            .collect()
    }

    fn assert_lfq_close(got: &[f64], want: &[f64], n: usize, ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
        if n == 1 {
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{ctx}: n=1 not bit-identical"
            );
            return;
        }
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g == 0.0, w == 0.0, "{ctx} s={i}: got={g} want={w}");
            let tol = 1e-12 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{ctx} s={i}: got={g} want={w} diff={} tol={tol}",
                (g - w).abs()
            );
        }
    }

    #[test]
    fn the_profile_matches_the_reference_within_rounding() {
        // Fixed-seed LCG: sparse and dense matrices, one row and many, split components.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        for case in 0..200 {
            let n = 1 + case % 9;
            let rows = [1, 1, 2, 5, 12][case % 5];
            let present = [0.3, 0.6, 0.95][case % 3];
            let mat: Vec<Vec<Option<f64>>> = (0..rows)
                .map(|_| {
                    (0..n)
                        .map(|_| (next() < present).then(|| (next() * 20.0).exp() - 0.5))
                        .collect()
                })
                .collect();
            let got = lfq_profile(&mat, n);
            let want = reference::lfq_profile(&mat, n);
            assert_lfq_close(&got, &want, n, &format!("case {case}"));
            let sp = dense_to_sparse(&mat);
            let sp_refs: Vec<(&[u32], &[f64])> = sp
                .iter()
                .map(|(r, v)| (r.as_slice(), v.as_slice()))
                .collect();
            let got_sp = lfq_profile_sparse(&sp_refs, n);
            assert_eq!(
                got_sp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "case {case}: sparse != dense"
            );
        }
    }

    fn ratios(v: &[f64]) -> Vec<f64> {
        let b = v[0];
        v.iter().map(|x| x / b).collect()
    }

    #[test]
    fn single_sample_is_column_sum() {
        let mat = vec![vec![Some(3.0)], vec![Some(4.0)], vec![None]];
        assert_eq!(lfq_profile(&mat, 1), vec![7.0]);
    }

    #[test]
    fn recovers_known_profile_complete() {
        // 3 samples with true abundances 1:2:4; each of 4 peptides scales it.
        let true_prof = [1.0, 2.0, 4.0];
        let pep_factor = [10.0, 5.0, 20.0, 3.0];
        let mat: Vec<Vec<Option<f64>>> = pep_factor
            .iter()
            .map(|f| true_prof.iter().map(|p| Some(f * p)).collect())
            .collect();
        let q = lfq_profile(&mat, 3);
        let r = ratios(&q);
        assert!((r[1] - 2.0).abs() < 1e-6, "r1={}", r[1]);
        assert!((r[2] - 4.0).abs() < 1e-6, "r2={}", r[2]);
    }

    #[test]
    fn recovers_profile_with_missing_values() {
        // Same profile, but each peptide observed in only a subset of samples.
        let true_prof = [1.0, 2.0, 4.0];
        let mat = vec![
            vec![Some(10.0), Some(20.0), None],      // pep in s0,s1
            vec![None, Some(10.0), Some(20.0)],      // pep in s1,s2
            vec![Some(3.0), None, Some(12.0)],       // pep in s0,s2
            vec![Some(5.0), Some(10.0), Some(20.0)], // pep in all
        ];
        let _ = true_prof;
        let q = lfq_profile(&mat, 3);
        let r = ratios(&q);
        assert!((r[1] - 2.0).abs() < 1e-6, "r1={}", r[1]);
        assert!((r[2] - 4.0).abs() < 1e-6, "r2={}", r[2]);
    }

    #[test]
    fn total_intensity_preserved() {
        let mat = vec![
            vec![Some(10.0), Some(20.0), Some(40.0)],
            vec![Some(5.0), Some(10.0), Some(20.0)],
        ];
        let q = lfq_profile(&mat, 3);
        let measured: f64 = 10.0 + 20.0 + 40.0 + 5.0 + 10.0 + 20.0;
        let got: f64 = q.iter().sum();
        assert!(
            (got - measured).abs() < 1e-6,
            "sum={} want={}",
            got,
            measured
        );
    }

    #[test]
    fn borrowed_rows_give_the_same_profile_as_owned_rows() {
        // The cross-run combine passes `&Vec<Option<f64>>` rows so the same feature
        // vector is not cloned once per rollup level. The profile must be bit-identical
        // to the owned form it replaced.
        let owned = vec![
            vec![Some(10.0), Some(20.0), None],
            vec![None, Some(10.0), Some(20.0)],
            vec![Some(3.0), None, Some(12.0)],
            vec![Some(5.0), Some(10.0), Some(20.0)],
        ];
        let borrowed: Vec<&Vec<Option<f64>>> = owned.iter().collect();
        assert_eq!(lfq_profile(&owned, 3), lfq_profile(&borrowed, 3));
        let slices: Vec<&[Option<f64>]> = owned.iter().map(|v| v.as_slice()).collect();
        assert_eq!(lfq_profile(&owned, 3), lfq_profile(&slices, 3));
    }

    #[test]
    fn disconnected_sample_falls_back_to_sum() {
        // s2 shares no peptide with s0/s1 -> its own column sum.
        let mat = vec![
            vec![Some(10.0), Some(20.0), None],
            vec![Some(5.0), Some(10.0), None],
            vec![None, None, Some(7.0)],
        ];
        let q = lfq_profile(&mat, 3);
        assert!((q[2] - 7.0).abs() < 1e-6, "q2={}", q[2]);
    }

    #[test]
    fn base_sequence_strips_mods_and_decoy() {
        assert_eq!(base_sequence("PEPTIDEK"), "PEPTIDEK");
        assert_eq!(base_sequence("M[Oxidation]PEC[Carbamidomethyl]K"), "MPECK");
        assert_eq!(base_sequence("DECOY_VAVGDGVAK"), "VAVGDGVAK");
    }

    #[test]
    fn median_ratio_recovers_global_scale_not_real_changes() {
        use std::collections::BTreeMap;
        // Two runs. Run 1 is a global 2x of run 0 for the bulk (unchanged) features,
        // plus one genuinely-up and one genuinely-down feature. Median-of-ratios must
        // recover the 2x global scale (f[1]/f[0] ~ 2) without being pulled by the two
        // real changes, and after dividing by the factors the bulk ratio -> 1 while
        // the real changes survive.
        let mut feats: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
        for i in 0..8 {
            let a = 100.0 * (i as f64 + 1.0);
            feats.insert(format!("bulk{i:02}"), vec![Some(a), Some(2.0 * a)]);
        }
        feats.insert("up".into(), vec![Some(100.0), Some(800.0)]); // +2 log2 vs global
        feats.insert("down".into(), vec![Some(400.0), Some(200.0)]); // -2 log2 vs global
        let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
        data.insert("PG".into(), feats);

        let f = size_factors(&data, 2, NormalizeMethod::MedianRatio);
        assert!(
            (f[1] / f[0] - 2.0).abs() < 0.02,
            "expected ~2x scale, got {f:?}"
        );
        // Bulk normalizes to ratio 1; the up/down real changes are preserved.
        let bulk = (100.0 / f[0], 200.0 / f[1]);
        assert!(
            (bulk.0 / bulk.1 - 1.0).abs() < 1e-9,
            "bulk should flatten to 1"
        );
        let up = (100.0 / f[0]) / (800.0 / f[1]);
        assert!(
            (up - 0.25).abs() < 1e-9,
            "up feature run0/run1 should stay 1:4"
        );
    }

    #[test]
    fn none_leaves_matrix_unnormalized() {
        use std::collections::BTreeMap;
        let mut feats: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
        feats.insert("f".into(), vec![Some(10.0), Some(40.0)]);
        let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
        data.insert("PG".into(), feats);
        assert_eq!(
            size_factors(&data, 2, NormalizeMethod::None),
            vec![1.0, 1.0]
        );
    }

    /// A run with no quantified feature (a blank well) keeps factor 1, and the 2x between
    /// the other two runs survives it: their factors are those of the two runs alone. It
    /// used to leave no complete feature, so every run kept factor 1.
    #[test]
    fn an_empty_run_keeps_factor_one_and_the_others_are_normalised() {
        use std::collections::BTreeMap;
        let mut feats: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
        for i in 0..8 {
            let a = 100.0 * (i as f64 + 1.0);
            feats.insert(format!("f{i}"), vec![Some(a), Some(2.0 * a), None]);
        }
        let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
        data.insert("PG".into(), feats);
        let m = NormalizeMethod::MedianRatio;
        let f = size_factors_counted(&data, &[0, 1, 2], m);
        assert!((f[1].factor / f[0].factor - 2.0).abs() < 1e-12, "{f:?}");
        assert_eq!((f[0].n_features, f[1].n_features), (8, 8));
        assert_eq!(
            f[2],
            SizeFactor {
                factor: 1.0,
                n_features: 0
            }
        );
        assert_eq!(f[..2], size_factors_counted(&data, &[0, 1], m)[..]);
    }

    /// A four-run design, two conditions of two replicates, where condition B has a real
    /// 4x more of every feature and run 1 a 2x loading error within A. Per condition, the
    /// factors are the factors of each condition's runs alone (geometric mean 1 within a
    /// condition), so the loading error goes and the difference between conditions stays as
    /// measured; over all runs that difference is taken for loading and removed. A condition of one
    /// run keeps factor 1, and the ungrouped kernel equals the subset kernel over `0..n`.
    #[test]
    fn size_factors_within_conditions_keep_the_difference_between_them() {
        use std::collections::BTreeMap;
        let mut feats: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
        for i in 0..9 {
            let a = 100.0 * (i as f64 + 1.0);
            feats.insert(
                format!("f{i}"),
                vec![Some(a), Some(2.0 * a), Some(4.0 * a), Some(4.0 * a)],
            );
        }
        let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
        data.insert("PG".into(), feats);
        let m = NormalizeMethod::MedianRatio;
        let by_cond = grouped_size_factors(&data, &[0, 0, 1, 1], m);
        let f: Vec<f64> = by_cond.iter().map(|s| s.factor).collect();
        assert!((f[1] / f[0] - 2.0).abs() < 1e-9, "{f:?}");
        assert!(
            (f[0] * f[1] - 1.0).abs() < 1e-9,
            "geometric mean 1 within A: {f:?}"
        );
        assert!(
            (f[2] - 1.0).abs() < 1e-9 && (f[3] - 1.0).abs() < 1e-9,
            "{f:?}"
        );
        assert!(by_cond.iter().all(|s| s.n_features == 9));
        // Normalised, run 0 and run 1 agree, and B over A is the measured ratio of B to A's
        // geometric mean, 400 / sqrt(100 x 200).
        let v = |r: usize, x: f64| x / f[r];
        assert!((v(1, 200.0) / v(0, 100.0) - 1.0).abs() < 1e-9);
        assert!((v(2, 400.0) / v(0, 100.0) - 400.0 / 20_000f64.sqrt()).abs() < 1e-9);
        // Over all runs the 4x between conditions is removed as if it were loading.
        let all = size_factors(&data, 4, m);
        assert!(
            ((400.0 / all[2]) / (100.0 / all[0]) - 4.0).abs() > 1.0,
            "{all:?}"
        );
        // The subset kernel over every run is the ungrouped kernel, bit for bit.
        let every: Vec<f64> = size_factors_counted(&data, &[0, 1, 2, 3], m)
            .iter()
            .map(|s| s.factor)
            .collect();
        assert_eq!(every, all);
        // A condition with one run keeps 1; `none` gives 1 everywhere.
        let lone = grouped_size_factors(&data, &[0, 0, 0, 1], m);
        assert_eq!(
            lone[3],
            SizeFactor {
                factor: 1.0,
                n_features: 0
            }
        );
        assert!(lone[..3].iter().all(|s| s.n_features == 9));
        let none = grouped_size_factors(&data, &[0, 0, 1, 1], NormalizeMethod::None);
        assert!(none.iter().all(|s| s.factor == 1.0));
        // A feature missing in run 3 leaves condition A's complete cases untouched.
        data.get_mut("PG")
            .unwrap()
            .insert("gap".into(), vec![Some(1.0), Some(9.0), Some(5.0), None]);
        let gap = grouped_size_factors(&data, &[0, 0, 1, 1], m);
        assert_eq!(gap[0].n_features, 10);
        assert_eq!(gap[2].n_features, 9);
    }

    /// End to end through the parquet tables: the grouped combine writes the same LFQ
    /// table as the ungrouped one when every run is its own group under `none`, and refuses
    /// a group list that does not match the inputs.
    #[test]
    fn grouped_lfq_combine_checks_its_groups() {
        let dir = std::env::temp_dir().join(format!("mumdia_lfq_groups_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut inputs = Vec::new();
        for (r, scale) in [1.0f64, 2.0, 8.0].iter().enumerate() {
            let path = dir
                .join(format!("pq{r}.parquet"))
                .to_string_lossy()
                .to_string();
            write_table(
                &path,
                vec![
                    Col::Str("peptidoform".into(), vec!["PEPTIDEK".into(), "AAAK".into()]),
                    Col::I32("charge".into(), vec![2, 2]),
                    Col::Str("protein_group".into(), vec!["P1".into(), "P1".into()]),
                    Col::F64("quantity".into(), vec![100.0 * scale, 50.0 * scale]),
                ],
            )
            .unwrap();
            inputs.push(path);
        }
        let out = dir.join("lfq.parquet").to_string_lossy().to_string();
        let (_, f) = run_lfq_combine_grouped(
            &inputs,
            false,
            NormalizeMethod::MedianRatio,
            Some(&[0, 0, 1]),
            "quantity",
            &out,
        )
        .unwrap();
        assert!((f[1].factor / f[0].factor - 2.0).abs() < 1e-9, "{f:?}");
        assert_eq!(f[2].factor, 1.0);
        assert!(run_lfq_combine_grouped(
            &inputs,
            false,
            NormalizeMethod::MedianRatio,
            Some(&[0, 1]),
            "quantity",
            &out,
        )
        .is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `median`: a run without a quantified feature has no median, takes no part in the
    /// target and keeps factor 1. Its placeholder 0 used to halve the target of one real
    /// run beside one blank.
    #[test]
    fn the_median_target_leaves_an_empty_run_out() {
        use std::collections::BTreeMap;
        let data_of = |cols: &[Option<f64>]| {
            let mut feats: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
            for i in 0..9 {
                let f = 2f64.powi(i - 4);
                feats.insert(
                    format!("f{i}"),
                    cols.iter().map(|c| c.map(|v| v * f)).collect(),
                );
            }
            let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
            data.insert("PG".into(), feats);
            data
        };
        let m = NormalizeMethod::Median;
        // One real run at a median of 2^20 and a blank.
        let f = size_factors_counted(&data_of(&[Some(2f64.powi(20)), None]), &[0, 1], m);
        assert_eq!(
            f.iter()
                .map(|s| (s.factor, s.n_features))
                .collect::<Vec<_>>(),
            vec![(1.0, 9), (1.0, 0)]
        );
        // Two real runs fourfold apart and a blank between them: the target is theirs.
        let cols = [Some(2f64.powi(20)), None, Some(2f64.powi(22))];
        let f = size_factors_counted(&data_of(&cols), &[0, 1, 2], m);
        assert!((f[0].factor - 0.5).abs() < 1e-12 && (f[2].factor - 2.0).abs() < 1e-12);
        assert_eq!((f[1].factor, f[1].n_features), (1.0, 0));
        // Without a blank the factors are what they were.
        let both = [Some(2f64.powi(20)), Some(2f64.powi(22))];
        let g = size_factors_counted(&data_of(&both), &[0, 1], m);
        assert_eq!((g[0].factor, g[1].factor), (f[0].factor, f[2].factor));
    }

    /// A component whose log-abundances reach past the range of `exp` keeps a finite
    /// profile: it was infinity times a scale of 0.
    #[test]
    fn a_profile_past_the_range_of_exp_stays_finite() {
        let mat = vec![vec![Some(1e-300), Some(1.0), Some(1e300)]];
        let q = lfq_profile(&mat, 3);
        assert!(q.iter().all(|v| v.is_finite()), "{q:?}");
        assert!((q[2] / q[1] / 1e300 - 1.0).abs() < 1e-9, "{q:?}");
        // Within the range the profile is computed as it always was.
        let near = vec![vec![Some(1.0), Some(8.0)], vec![Some(3.0), Some(24.0)]];
        let p = lfq_profile(&near, 2);
        assert!((p[1] / p[0] - 8.0).abs() < 1e-12 && (p[0] + p[1] - 36.0).abs() < 1e-9);
    }

    /// A decoy row of a table from elsewhere is no feature, and a peptidoform that holds
    /// the key's separator is refused instead of read as another peptidoform and charge.
    #[test]
    fn decoys_are_left_out_and_a_separator_in_a_peptidoform_is_refused() {
        let dir = std::env::temp_dir().join(format!("mumdia_lfq_decoy_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let table = |name: &str, pforms: &[&str], groups: &[&str]| {
            let path = dir.join(name).to_string_lossy().to_string();
            write_table(
                &path,
                vec![
                    Col::Str(
                        "peptidoform".into(),
                        pforms.iter().map(|s| s.to_string()).collect(),
                    ),
                    Col::I32("charge".into(), vec![2; pforms.len()]),
                    Col::Str(
                        "protein_group".into(),
                        groups.iter().map(|s| s.to_string()).collect(),
                    ),
                    Col::F64("quantity".into(), vec![100.0; pforms.len()]),
                ],
            )
            .unwrap();
            path
        };
        let out = dir.join("lfq.parquet").to_string_lossy().to_string();
        let combine = |inputs: &[String]| {
            run_lfq_combine_grouped(inputs, false, NormalizeMethod::None, None, "quantity", &out)
        };
        // A decoy named after its target, one in a decoy group, and the target.
        let with = table(
            "with.parquet",
            &["PEPTIDEK", "DECOY_PEPTIDEK", "KEDITPEK"],
            &["P1", "P1", "DECOY_P1"],
        );
        let (rows, _) = combine(std::slice::from_ref(&with)).unwrap();
        assert_eq!(rows, 1);
        let pep = TableFile::open(&format!("{out}.peptide.parquet")).unwrap();
        assert_eq!(pep.str("group").unwrap(), ["PEPTIDEK"]);
        assert_eq!(pep.f64("quantity").unwrap(), [100.0]);
        assert_eq!(pep.i32("n_features").unwrap(), [1]);
        let bad = table("bad.parquet", &["PEP|TIDEK"], &["P1"]);
        let err = combine(std::slice::from_ref(&bad)).unwrap_err().to_string();
        assert!(err.contains("holds a '|'"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn alpha_seq(mut i: usize) -> String {
        let mut bytes = [b'A'; 5];
        for b in bytes.iter_mut().rev() {
            *b = b'A' + (i % 26) as u8;
            i /= 26;
        }
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn reference_whole_table_combine(
        inputs: &[String],
        by_fragment: bool,
        quantity_column: &str,
        out: &str,
    ) -> Result<u64> {
        use std::collections::BTreeMap;
        let n = inputs.len();
        let mut data: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
        for (ri, path) in inputs.iter().enumerate() {
            let t = TableFile::open(path)?;
            let pform = t.str("peptidoform")?;
            let z = t.i32("charge")?;
            let pgc = t.str("protein_group")?;
            let q = t.opt_f64(quantity_column)?;
            let fname = if by_fragment {
                Some(t.str("fragment_name")?)
            } else {
                None
            };
            for i in 0..t.nrows {
                let Some(quantity) = q[i].filter(|v| v.is_finite() && *v > 0.0) else {
                    continue;
                };
                if pform[i].starts_with(mumdia_core::constants::DECOY_PREFIX)
                    || pgc[i].starts_with(mumdia_core::constants::DECOY_PREFIX)
                {
                    continue;
                }
                anyhow::ensure!(!pform[i].contains('|'), "separator in peptidoform");
                let key = match &fname {
                    Some(fnm) => format!("{}|{}|{}", pform[i], z[i], fnm[i]),
                    None => format!("{}|{}", pform[i], z[i]),
                };
                if !data.contains_key(&pgc[i]) {
                    data.insert(pgc[i].clone(), BTreeMap::new());
                }
                let slot = &mut data
                    .get_mut(&pgc[i])
                    .expect("just inserted")
                    .entry(key)
                    .or_insert_with(|| vec![None; n])[ri];
                *slot = Some(slot.map_or(quantity, |previous| previous.max(quantity)));
            }
        }
        let c_q: Vec<f64> = data
            .par_iter()
            .flat_map_iter(|(_, feats)| lfq_profile(&feats.values().collect::<Vec<_>>(), n))
            .collect();
        let (mut c_pg, mut c_run, mut c_nf) = (Vec::new(), Vec::new(), Vec::new());
        for (pgname, feats) in &data {
            for r in 0..n {
                c_pg.push(pgname.clone());
                c_run.push(r as i32);
                c_nf.push(feats.len() as i32);
            }
        }
        let rows = write_table(
            out,
            vec![
                Col::Str("protein_group".into(), c_pg),
                Col::I32("run".into(), c_run),
                Col::F64("quantity".into(), c_q),
                Col::I32("n_features".into(), c_nf),
            ],
        )?;
        let mut prec: BTreeMap<(String, i32), Vec<&Vec<Option<f64>>>> = BTreeMap::new();
        let mut pep: BTreeMap<String, Vec<&Vec<Option<f64>>>> = BTreeMap::new();
        for feats in data.values() {
            for (key, vec) in feats {
                let mut it = key.splitn(3, '|');
                let pform = it.next().unwrap_or("");
                let charge: i32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                prec.entry((pform.to_string(), charge))
                    .or_default()
                    .push(vec);
                pep.entry(base_sequence(pform)).or_default().push(vec);
            }
        }
        type RefGroup<'a> = (String, i32, Vec<&'a Vec<Option<f64>>>);
        let write_ref_level = |path: String, groups: Vec<RefGroup<'_>>| -> Result<()> {
            let g_q: Vec<f64> = groups
                .par_iter()
                .flat_map_iter(|(_, _, mat)| lfq_profile(mat, n))
                .collect();
            let (mut g_key, mut g_z, mut g_run, mut g_nf) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (key, z, mat) in &groups {
                for r in 0..n {
                    g_key.push(key.clone());
                    g_z.push(*z);
                    g_run.push(r as i32);
                    g_nf.push(mat.len() as i32);
                }
            }
            write_table(
                &path,
                vec![
                    Col::Str("group".into(), g_key),
                    Col::I32("charge".into(), g_z),
                    Col::I32("run".into(), g_run),
                    Col::F64("quantity".into(), g_q),
                    Col::I32("n_features".into(), g_nf),
                ],
            )?;
            Ok(())
        };
        write_ref_level(
            precursor_lfq_path(out),
            prec.into_iter().map(|((p, z), m)| (p, z, m)).collect(),
        )?;
        write_ref_level(
            format!("{out}.peptide.parquet"),
            pep.into_iter().map(|(p, m)| (p, -1, m)).collect(),
        )?;
        Ok(rows)
    }

    #[test]
    fn streaming_lfq_combine_is_byte_identical_across_chunk_boundaries() {
        let dir = std::env::temp_dir().join(format!("mumdia_lfq_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let assert_same = |label: &str, inputs: &[String], by_fragment: bool, expect_rows: u64| {
            let s_out = dir
                .join(format!("{label}_stream.parquet"))
                .to_string_lossy()
                .to_string();
            let w_out = dir
                .join(format!("{label}_whole.parquet"))
                .to_string_lossy()
                .to_string();
            let (s_rows, _) = run_lfq_combine_grouped(
                inputs,
                by_fragment,
                NormalizeMethod::None,
                None,
                "quantity",
                &s_out,
            )
            .unwrap();
            let w_rows =
                reference_whole_table_combine(inputs, by_fragment, "quantity", &w_out).unwrap();
            assert_eq!(s_rows, expect_rows, "{label}: streamed row count");
            assert_eq!(w_rows, expect_rows, "{label}: whole row count");
            for suffix in ["", ".precursor.parquet", ".peptide.parquet"] {
                let sp = format!("{s_out}{suffix}");
                let wp = format!("{w_out}{suffix}");
                let sb = std::fs::read(&sp).unwrap();
                let wb = std::fs::read(&wp).unwrap();
                assert_eq!(sb, wb, "{label}{suffix}: streamed bytes != whole bytes");
            }
            (s_out, w_out)
        };

        // (a) Empty 0-row inputs: both empty input tables (n = 2) and zero input files (n = 0).
        let mut empty_inputs = Vec::new();
        for r in 0..2 {
            let p = dir
                .join(format!("empty_{r}.parquet"))
                .to_string_lossy()
                .to_string();
            write_table(
                &p,
                vec![
                    Col::Str("peptidoform".into(), Vec::new()),
                    Col::I32("charge".into(), Vec::new()),
                    Col::Str("protein_group".into(), Vec::new()),
                    Col::F64("quantity".into(), Vec::new()),
                ],
            )
            .unwrap();
            empty_inputs.push(p);
        }
        let (s_empty, _) = assert_same("empty_tables", &empty_inputs, false, 0);
        let t_prot = TableFile::open(&s_empty).unwrap();
        assert_eq!(t_prot.nrows, 0);
        assert!(t_prot.str("protein_group").unwrap().is_empty());
        assert!(t_prot.i32("run").unwrap().is_empty());
        assert!(t_prot.f64("quantity").unwrap().is_empty());
        assert!(t_prot.i32("n_features").unwrap().is_empty());
        for suffix in [".precursor.parquet", ".peptide.parquet"] {
            let t_sib = TableFile::open(&format!("{s_empty}{suffix}")).unwrap();
            assert_eq!(t_sib.nrows, 0);
            assert!(t_sib.str("group").unwrap().is_empty());
            assert!(t_sib.i32("charge").unwrap().is_empty());
            assert!(t_sib.i32("run").unwrap().is_empty());
            assert!(t_sib.f64("quantity").unwrap().is_empty());
            assert!(t_sib.i32("n_features").unwrap().is_empty());
        }
        assert_same("no_inputs", &[], false, 0);

        // (b) Exact chunk boundary: n = 2 runs x 32_768 groups = 65_536 == WRITE_TABLE_CHUNK_ROWS.
        let exact_groups = WRITE_TABLE_CHUNK_ROWS / 2;
        let exact_keys: Vec<String> = (0..exact_groups).map(alpha_seq).collect();
        let mut exact_inputs = Vec::new();
        for r in 0..2 {
            let p = dir
                .join(format!("exact_{r}.parquet"))
                .to_string_lossy()
                .to_string();
            let q: Vec<f64> = (0..exact_groups)
                .map(|i| 100.0 + (i % 97) as f64 + r as f64 * 50.0)
                .collect();
            write_table(
                &p,
                vec![
                    Col::Str("peptidoform".into(), exact_keys.clone()),
                    Col::I32("charge".into(), vec![2; exact_groups]),
                    Col::Str("protein_group".into(), exact_keys.clone()),
                    Col::F64("quantity".into(), q),
                ],
            )
            .unwrap();
            exact_inputs.push(p);
        }
        let (s_exact, _) = assert_same(
            "exact_chunk",
            &exact_inputs,
            false,
            WRITE_TABLE_CHUNK_ROWS as u64,
        );
        for suffix in ["", ".precursor.parquet", ".peptide.parquet"] {
            assert_eq!(
                TableFile::open(&format!("{s_exact}{suffix}"))
                    .unwrap()
                    .nrows,
                WRITE_TABLE_CHUNK_ROWS
            );
        }

        // (c) Cross-chunk non-divisor boundary: n = 3 runs x 22_000 groups = 66_000 rows,
        // splitting group 21_845 across row 65_536 with a 464-row tail.
        let cross_groups = 22_000usize;
        let cross_keys: Vec<String> = (0..cross_groups).map(alpha_seq).collect();
        let mut cross_inputs = Vec::new();
        for r in 0..3 {
            let p = dir
                .join(format!("cross_{r}.parquet"))
                .to_string_lossy()
                .to_string();
            let q: Vec<f64> = (0..cross_groups)
                .map(|i| 200.0 + (i % 113) as f64 + r as f64 * 25.0)
                .collect();
            write_table(
                &p,
                vec![
                    Col::Str("peptidoform".into(), cross_keys.clone()),
                    Col::I32("charge".into(), vec![2; cross_groups]),
                    Col::Str("protein_group".into(), cross_keys.clone()),
                    Col::F64("quantity".into(), q),
                ],
            )
            .unwrap();
            cross_inputs.push(p);
        }
        let (s_cross, _) = assert_same("cross_chunk", &cross_inputs, false, 66_000);
        for suffix in ["", ".precursor.parquet", ".peptide.parquet"] {
            assert_eq!(
                TableFile::open(&format!("{s_cross}{suffix}"))
                    .unwrap()
                    .nrows,
                66_000
            );
        }

        // (d) `by_fragment = true` directLFQ multi-fragment aggregation across modified and
        // unmodified peptidoforms, multiple charges, and missing observations.
        let mut frag_inputs = Vec::new();
        let frag_specs = [
            ("MPEPTIDEK", 2, "P1", "b1", 10.0),
            ("MPEPTIDEK", 2, "P1", "y1", 20.0),
            ("MPEPTIDEK", 2, "P1", "y2", 30.0),
            ("M[Oxidation]PEPTIDEK", 2, "P1", "b1", 15.0),
            ("M[Oxidation]PEPTIDEK", 2, "P1", "y1", 25.0),
            ("MPEPTIDEK", 3, "P1", "y2", 40.0),
            ("AAK", 2, "P2", "b1", 50.0),
            ("AAK", 2, "P2", "y1", 100.0),
        ];
        for (r, scale) in [1.0f64, 2.0, 4.0].iter().enumerate() {
            let p = dir
                .join(format!("frag_{r}.parquet"))
                .to_string_lossy()
                .to_string();
            let mut pf = Vec::new();
            let mut ch = Vec::new();
            let mut pg = Vec::new();
            let mut fr = Vec::new();
            let mut q = Vec::new();
            for (idx, &(pform, z, group, fname, base)) in frag_specs.iter().enumerate() {
                if r == 1 && idx == 2 {
                    continue;
                }
                pf.push(pform.to_string());
                ch.push(z);
                pg.push(group.to_string());
                fr.push(fname.to_string());
                q.push(base * scale);
            }
            write_table(
                &p,
                vec![
                    Col::Str("peptidoform".into(), pf),
                    Col::I32("charge".into(), ch),
                    Col::Str("protein_group".into(), pg),
                    Col::Str("fragment_name".into(), fr),
                    Col::F64("quantity".into(), q),
                ],
            )
            .unwrap();
            frag_inputs.push(p);
        }
        // 2 proteins x 3 runs = 6 protein rows; 4 precursors x 3 runs = 12; 2 peptides x 3 = 6.
        let (s_frag, _) = assert_same("directlfq", &frag_inputs, true, 6);
        assert_eq!(
            TableFile::open(&precursor_lfq_path(&s_frag)).unwrap().nrows,
            12
        );
        assert_eq!(
            TableFile::open(&format!("{s_frag}.peptide.parquet"))
                .unwrap()
                .nrows,
            6
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lfq_fast_paths_single_feature_complete_graph_and_cholesky_match_reference() {
        let check_mat = |label: &str, mat: &[Vec<Option<f64>>], n: usize| {
            let got = lfq_profile(mat, n);
            let want = reference::lfq_profile(mat, n);
            assert_lfq_close(&got, &want, n, label);
            let sp = dense_to_sparse(mat);
            let sp_refs: Vec<(&[u32], &[f64])> = sp
                .iter()
                .map(|(r, v)| (r.as_slice(), v.as_slice()))
                .collect();
            let got_sp = lfq_profile_sparse(&sp_refs, n);
            assert_eq!(
                got_sp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: sparse != dense"
            );
        };

        // Empty feature matrix.
        let empty: Vec<Vec<Option<f64>>> = Vec::new();
        check_mat("empty_0", &empty, 0);
        check_mat("empty_5", &empty, 5);

        // Single-feature fast path: normal values, extremes (1e-150..1e150), zeros, negatives.
        check_mat(
            "single_extremes",
            &[vec![
                Some(1e-150),
                Some(0.0),
                Some(-5.0),
                Some(1.0),
                Some(1e150),
                None,
            ]],
            6,
        );
        // Ratios > f64::MAX underflow exp(-1381.55) in the reference solver; the exact
        // single-feature fast path preserves 1e-300 and 1e300 bit-for-bit.
        let extreme_row = [vec![
            Some(1e-300),
            Some(0.0),
            Some(-5.0),
            Some(1.0),
            Some(1e300),
            None,
        ]];
        let extreme_want = [1e-300f64, 0.0, 0.0, 1.0, 1e300, 0.0];
        let extreme_got = lfq_profile(&extreme_row, 6);
        let extreme_sp = dense_to_sparse(&extreme_row);
        let extreme_sp_refs: Vec<(&[u32], &[f64])> = extreme_sp
            .iter()
            .map(|(r, v)| (r.as_slice(), v.as_slice()))
            .collect();
        let extreme_sp_got = lfq_profile_sparse(&extreme_sp_refs, 6);
        assert_eq!(
            extreme_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            extreme_want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            extreme_sp_got
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            extreme_want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        check_mat("single_n2", &[vec![Some(10.0), Some(40.0)]], 2);

        // 2-node connected component with multiple features.
        check_mat(
            "n2_multi",
            &[
                vec![Some(10.0), Some(20.0)],
                vec![Some(5.0), Some(20.0)],
                vec![Some(8.0), Some(24.0)],
            ],
            2,
        );

        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };

        // Complete graph K_n for n = 3, 8, 25.
        for &n in &[3usize, 8, 25] {
            let mut mat = Vec::new();
            for _ in 0..4 {
                let row: Vec<Option<f64>> =
                    (0..n).map(|_| Some(10.0 * (next() * 4.0).exp())).collect();
                mat.push(row);
            }
            check_mat(&format!("complete_k{n}"), &mat, n);
        }

        // Direct solver residual verification on incomplete graphs: path, cycle, star, bridged
        // cliques, and multi-component disconnected graphs for n = 3..=25.
        let check_graph =
            |label: &str, n: usize, edges: &[(usize, usize)], next: &mut dyn FnMut() -> f64| {
                let mut mat: Vec<Vec<Option<f64>>> = Vec::new();
                for &(u, v) in edges {
                    let mut row = vec![None; n];
                    let a = 10.0 + 100.0 * next();
                    let b = 10.0 + 100.0 * next();
                    row[u] = Some(a);
                    row[v] = Some(b);
                    mat.push(row);
                }
                check_mat(label, &mat, n);

                // Also verify direct Cholesky residual `||L x - c||_inf < 1e-12` on connected graphs.
                let mut c = vec![0.0f64; n];
                let ce: Vec<(usize, usize, f64)> = edges
                    .iter()
                    .map(|&(u, v)| {
                        let r = next() * 2.0 - 1.0;
                        c[u] += r;
                        c[v] -= r;
                        (u, v, r)
                    })
                    .collect();
                let x = solve_cholesky_reduced(n, &ce, &c)
                    .unwrap_or_else(|| panic!("{label}: connected graph Laplacian must be SPD"));
                let mut lx = vec![0.0f64; n];
                for &(u, v, _) in &ce {
                    let diff = x[u] - x[v];
                    lx[u] += diff;
                    lx[v] -= diff;
                }
                let max_res = lx
                    .iter()
                    .zip(&c)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_res < 1e-12,
                    "{label}: Cholesky residual {max_res} >= 1e-12"
                );
            };

        for n in 3..=25 {
            // Path.
            let path: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
            check_graph(&format!("path_{n}"), n, &path, &mut next);

            // Cycle.
            let mut cycle = path.clone();
            cycle.push((0, n - 1));
            check_graph(&format!("cycle_{n}"), n, &cycle, &mut next);

            // Star.
            let star: Vec<(usize, usize)> = (1..n).map(|i| (0, i)).collect();
            check_graph(&format!("star_{n}"), n, &star, &mut next);

            // Bridged cliques (when n >= 4).
            if n >= 4 {
                let mid = n / 2;
                let mut bridged = Vec::new();
                for a in 0..mid {
                    for b in (a + 1)..mid {
                        bridged.push((a, b));
                    }
                }
                for a in mid..n {
                    for b in (a + 1)..n {
                        bridged.push((a, b));
                    }
                }
                bridged.push((mid - 1, mid));
                check_graph(&format!("bridged_{n}"), n, &bridged, &mut next);
            }

            // Disconnected graph: two components + optional isolated tail node.
            if n >= 5 {
                let cut = n / 2;
                let mut disc = Vec::new();
                for i in 0..cut - 1 {
                    disc.push((i, i + 1));
                }
                for i in cut..(n - 2) {
                    disc.push((i, i + 1));
                }
                let mut mat = Vec::new();
                for &(u, v) in &disc {
                    let mut row = vec![None; n];
                    row[u] = Some(10.0 + 100.0 * next());
                    row[v] = Some(10.0 + 100.0 * next());
                    mat.push(row);
                }
                // Isolated node `n - 1`.
                let mut iso = vec![None; n];
                iso[n - 1] = Some(77.0);
                mat.push(iso);
                check_mat(&format!("disconnected_{n}"), &mat, n);
            }
        }
    }

    #[test]
    fn cmp_feature_key_matches_pipe_formatted_order_and_sparse_combine_handles_duplicates_and_normalization(
    ) {
        let pforms = ["AA", "AAK", "AA~", "M[Oxidation]K", "M[Oxidation]KK"];
        let charges = [i32::MIN, -10, -2, 0, 1, 2, 10, 20, i32::MAX];
        let frags = ["b1", "b10", "y1", "y2"];

        for &pa in &pforms {
            for &za in &charges {
                let ka_max = format!("{pa}|{za}");
                for &pb in &pforms {
                    for &zb in &charges {
                        let kb_max = format!("{pb}|{zb}");
                        assert_eq!(
                            cmp_feature_key(pa, za, None, pb, zb, None),
                            ka_max.cmp(&kb_max),
                            "maxlfq order mismatch: {ka_max} vs {kb_max}"
                        );
                        for &fa in &frags {
                            let ka_dir = format!("{pa}|{za}|{fa}");
                            for &fb in &frags {
                                let kb_dir = format!("{pb}|{zb}|{fb}");
                                assert_eq!(
                                    cmp_feature_key(pa, za, Some(fa), pb, zb, Some(fb)),
                                    ka_dir.cmp(&kb_dir),
                                    "directlfq order mismatch: {ka_dir} vs {kb_dir}"
                                );
                            }
                        }
                    }
                }
            }
        }

        let dir =
            std::env::temp_dir().join(format!("mumdia_lfq_sparse_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let write_multi_rg =
            |path: &str, by_fragment: bool, rows: &[(&str, i32, &str, &str, Option<f64>)]| {
                let mut w = TableWriter::new(path).with_row_group_rows(2);
                for chunk in rows.chunks(2) {
                    let mut cols = vec![
                        Col::Str(
                            "peptidoform".into(),
                            chunk.iter().map(|r| r.0.to_string()).collect(),
                        ),
                        Col::I32("charge".into(), chunk.iter().map(|r| r.1).collect()),
                        Col::Str(
                            "protein_group".into(),
                            chunk.iter().map(|r| r.2.to_string()).collect(),
                        ),
                        Col::OptF64("quantity".into(), chunk.iter().map(|r| r.4).collect()),
                    ];
                    if by_fragment {
                        cols.push(Col::Str(
                            "fragment_name".into(),
                            chunk.iter().map(|r| r.3.to_string()).collect(),
                        ));
                    }
                    w.write_cols(cols).unwrap();
                }
                w.close().unwrap();
            };

        for by_fragment in [false, true] {
            let tag = if by_fragment { "dir" } else { "max" };
            let mut inputs = Vec::new();
            // Run 0 (scale 1), Run 1 (scale 2), Run 2 (blank), Run 3 (group 1, scale 4).
            let r0 = vec![
                ("AA", 2, "P1", "b1", Some(100.0)),
                ("AA", 2, "P1", "b1", Some(200.0)), // duplicate keeps max (200.0)
                ("AAK", 2, "P1", "y1", Some(50.0)),
                ("AA~", 2, "P1", "y1", Some(80.0)),
                ("AA", 20, "P1", "b1", Some(60.0)),
                ("DECOY_AA", 2, "P1", "b1", Some(999.0)),
                ("BAD", 2, "DECOY_P1", "b1", Some(999.0)),
                ("AA", 2, "P1", "b1", None),
                ("AA", 2, "P1", "b1", Some(0.0)),
                ("AA", 2, "P1", "b1", Some(-5.0)),
                ("AA", 2, "P1", "b1", Some(f64::NAN)),
            ];
            let r1 = vec![
                ("AA", 2, "P1", "b1", Some(400.0)),
                ("AAK", 2, "P1", "y1", Some(100.0)),
                ("AA~", 2, "P1", "y1", Some(160.0)),
                ("AA", 20, "P1", "b1", Some(120.0)),
            ];
            let r2: Vec<(&str, i32, &str, &str, Option<f64>)> = vec![
                ("AA", 2, "P1", "b1", Some(0.0)),
                ("AAK", 2, "P1", "y1", None),
            ];
            let r3 = vec![
                ("AA", 2, "P1", "b1", Some(800.0)),
                ("AAK", 2, "P1", "y1", Some(200.0)),
                ("AA~", 2, "P1", "y1", Some(320.0)),
                ("AA", 20, "P1", "b1", Some(240.0)),
            ];
            for (ri, rows) in [r0, r1, r2, r3].iter().enumerate() {
                let p = dir
                    .join(format!("{tag}_r{ri}.parquet"))
                    .to_string_lossy()
                    .to_string();
                write_multi_rg(&p, by_fragment, rows);
                inputs.push(p);
            }

            // Unnormalized: byte-identical to reference_whole_table_combine.
            let out_none = dir
                .join(format!("{tag}_none.parquet"))
                .to_string_lossy()
                .to_string();
            let out_ref = dir
                .join(format!("{tag}_ref.parquet"))
                .to_string_lossy()
                .to_string();
            run_lfq_combine_grouped(
                &inputs,
                by_fragment,
                NormalizeMethod::None,
                None,
                "quantity",
                &out_none,
            )
            .unwrap();
            reference_whole_table_combine(&inputs, by_fragment, "quantity", &out_ref).unwrap();
            for suffix in ["", ".precursor.parquet", ".peptide.parquet"] {
                assert_eq!(
                    std::fs::read(format!("{out_none}{suffix}")).unwrap(),
                    std::fs::read(format!("{out_ref}{suffix}")).unwrap(),
                    "{tag}{suffix}: none bytes != reference"
                );
            }

            // MedianRatio across all runs (blank run 2 keeps factor 1.0, others recover 1:2:4).
            let out_mr = dir
                .join(format!("{tag}_mr.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, sf_mr) = run_lfq_combine_grouped(
                &inputs,
                by_fragment,
                NormalizeMethod::MedianRatio,
                None,
                "quantity",
                &out_mr,
            )
            .unwrap();
            assert_eq!(sf_mr[2].factor, 1.0);
            assert_eq!(sf_mr[2].n_features, 0);
            assert!(
                (sf_mr[1].factor / sf_mr[0].factor - 2.0).abs() < 1e-12,
                "{sf_mr:?}"
            );
            assert!(
                (sf_mr[3].factor / sf_mr[0].factor - 4.0).abs() < 1e-12,
                "{sf_mr:?}"
            );

            // Median normalization (blank run 2 keeps factor 1.0).
            let out_med = dir
                .join(format!("{tag}_med.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, sf_med) = run_lfq_combine_grouped(
                &inputs,
                by_fragment,
                NormalizeMethod::Median,
                None,
                "quantity",
                &out_med,
            )
            .unwrap();
            assert_eq!(sf_med[2].factor, 1.0);
            assert_eq!(sf_med[2].n_features, 0);
            assert!(
                (sf_med[1].factor / sf_med[0].factor - 2.0).abs() < 1e-12,
                "{sf_med:?}"
            );

            // Grouped normalization: group 0 = [run 0, run 1, run 2], group 1 = [run 3] (singleton).
            let out_grp = dir
                .join(format!("{tag}_grp.parquet"))
                .to_string_lossy()
                .to_string();
            let (_, sf_grp) = run_lfq_combine_grouped(
                &inputs,
                by_fragment,
                NormalizeMethod::MedianRatio,
                Some(&[0, 0, 0, 1]),
                "quantity",
                &out_grp,
            )
            .unwrap();
            assert!(
                (sf_grp[1].factor / sf_grp[0].factor - 2.0).abs() < 1e-12,
                "{sf_grp:?}"
            );
            assert_eq!(sf_grp[2].factor, 1.0);
            assert_eq!(sf_grp[3].factor, 1.0);
            assert_eq!(sf_grp[3].n_features, 0);
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Verbatim post-Tier-1 row-major `lfq_profile_sparse` reference for bit-identity tests.
    fn ref_lfq_profile_row_major(rows: &[(&[u32], &[f64])], n_samples: usize) -> Vec<f64> {
        if n_samples == 0 {
            return Vec::new();
        }
        let mut colsum = vec![0.0f64; n_samples];
        let mut colcount = vec![0usize; n_samples];
        for &(runs, vals) in rows {
            for (&r, &v) in runs.iter().zip(vals) {
                let s = r as usize;
                if s < n_samples && v > 0.0 {
                    colsum[s] += v;
                    colcount[s] += 1;
                }
            }
        }
        if n_samples == 1 || (rows.len() <= 1 && colsum.iter().all(|v| v.is_finite())) {
            return colsum;
        }
        let mut active: Vec<usize> = Vec::new();
        let mut sample_to_active = vec![usize::MAX; n_samples];
        for (s, &cnt) in colcount.iter().enumerate() {
            if cnt > 0 {
                sample_to_active[s] = active.len();
                active.push(s);
            }
        }
        let na = active.len();
        if na <= 1 {
            return colsum;
        }
        let mut logs = vec![f64::NAN; rows.len() * na];
        for (ri, &(runs, vals)) in rows.iter().enumerate() {
            let dst = &mut logs[ri * na..(ri + 1) * na];
            for (&r, &v) in runs.iter().zip(vals) {
                let s = r as usize;
                if s < n_samples && v > 0.0 {
                    dst[sample_to_active[s]] = v.ln();
                }
            }
        }
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        let mut d = Vec::with_capacity(rows.len());
        for ia in 0..na {
            let a = active[ia];
            for ib in (ia + 1)..na {
                let b = active[ib];
                d.clear();
                for row in logs.chunks_exact(na) {
                    let (la, lb) = (row[ia], row[ib]);
                    if !la.is_nan() && !lb.is_nan() {
                        d.push(la - lb);
                    }
                }
                if !d.is_empty() {
                    edges.push((a, b, crate::stats::median_or(&mut d, 0.0)));
                }
            }
        }
        let mut out = vec![0.0f64; n_samples];
        let mut uf: Vec<usize> = (0..n_samples).collect();
        fn find(uf: &mut [usize], x: usize) -> usize {
            let mut r = x;
            while uf[r] != r {
                r = uf[r];
            }
            let mut c = x;
            while uf[c] != c {
                let nx = uf[c];
                uf[c] = r;
                c = nx;
            }
            r
        }
        for &(a, b, _) in &edges {
            let ra = find(&mut uf, a);
            let rb = find(&mut uf, b);
            uf[ra] = rb;
        }
        let mut root_to_comp = vec![usize::MAX; n_samples];
        let mut idx = vec![0usize; n_samples];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for (s, slot) in idx.iter_mut().enumerate().take(n_samples) {
            let r = find(&mut uf, s);
            let cid = root_to_comp[r];
            let cid = if cid == usize::MAX {
                let id = comps.len();
                root_to_comp[r] = id;
                comps.push(Vec::new());
                id
            } else {
                cid
            };
            *slot = comps[cid].len();
            comps[cid].push(s);
        }
        let mut comp_edges: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); comps.len()];
        for &(a, b, r) in &edges {
            let cid = root_to_comp[uf[a]];
            comp_edges[cid].push((idx[a], idx[b], r));
        }
        for (members, ce) in comps.iter().zip(&comp_edges) {
            let n = members.len();
            if n == 1 {
                let s = members[0];
                out[s] = colsum[s];
                continue;
            }
            let mut c = vec![0.0f64; n];
            for &(ia, ib, r) in ce {
                c[ia] += r;
                c[ib] -= r;
            }
            let mut x = if n == 2 {
                vec![0.0, c[1]]
            } else if ce.len() as u64 == (n as u64) * ((n - 1) as u64) / 2 {
                let c0 = c[0];
                let nf = n as f64;
                let mut x = Vec::with_capacity(n);
                x.push(0.0);
                for &ci in &c[1..] {
                    x.push((ci - c0) / nf);
                }
                x
            } else {
                solve_cholesky_reduced(n, ce, &c)
                    .unwrap_or_else(|| solve_fixed_from_edges(n, ce, &c))
            };
            let measured: f64 = members.iter().map(|&s| colsum[s]).sum();
            let mut expsum: f64 = x.iter().map(|v| v.exp()).sum();
            if !expsum.is_finite() {
                let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for v in x.iter_mut() {
                    *v -= top;
                }
                expsum = x.iter().map(|v| v.exp()).sum();
            }
            let scale = if expsum > 0.0 { measured / expsum } else { 0.0 };
            for (i, &s) in members.iter().enumerate() {
                out[s] = if colcount[s] > 0 {
                    x[i].exp() * scale
                } else {
                    0.0
                };
            }
        }
        out
    }

    fn assert_bits_eq(got: &[f64], want: &[f64], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if g.is_nan() && w.is_nan() {
                continue;
            }
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label} s={i}: got={g:?} ({:#018x}) != want={w:?} ({:#018x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    #[test]
    fn lfq_sample_major_dense_and_sparse_csc_are_bit_identical_to_row_major() {
        let mut scratch = LfqScratch::default();
        let check_dense =
            |label: &str, mat: &[Vec<Option<f64>>], n: usize, scratch: &mut LfqScratch| {
                let sp = dense_to_sparse(mat);
                let sp_refs: Vec<(&[u32], &[f64])> = sp
                    .iter()
                    .map(|(r, v)| (r.as_slice(), v.as_slice()))
                    .collect();
                let want = ref_lfq_profile_row_major(&sp_refs, n);
                let got_d = lfq_profile(mat, n);
                let got_s = lfq_profile_sparse_with_scratch(&sp_refs, n, scratch);
                assert_bits_eq(&got_d, &want, &format!("{label} dense"));
                assert_bits_eq(&got_s, &want, &format!("{label} sparse"));
            };

        // 1. `m == 0`, `m == 1` fast path, `+inf` fallback, and duplicate-run overflow to `+inf`.
        let empty: Vec<Vec<Option<f64>>> = Vec::new();
        check_dense("m0_n0", &empty, 0, &mut scratch);
        check_dense("m0_n5", &empty, 5, &mut scratch);
        check_dense("m1_n1", &[vec![Some(42.0)]], 1, &mut scratch);
        check_dense(
            "m1_finite",
            &[vec![Some(10.0), None, Some(20.0), Some(0.0), Some(-3.0)]],
            5,
            &mut scratch,
        );
        check_dense(
            "m1_inf_fallback",
            &[vec![Some(f64::INFINITY), Some(10.0), Some(20.0)]],
            3,
            &mut scratch,
        );
        let dup_inf_runs = [0u32, 0, 1];
        let dup_inf_vals = [f64::MAX, f64::MAX, 10.0];
        let dup_inf_rows = [(dup_inf_runs.as_slice(), dup_inf_vals.as_slice())];
        assert_bits_eq(
            &lfq_profile_sparse_with_scratch(&dup_inf_rows, 2, &mut scratch),
            &ref_lfq_profile_row_major(&dup_inf_rows, 2),
            "m1_dup_overflow_inf",
        );

        // 2. Randomized dense (>= 25%) and sparse (< 25%, CSC two-pointer + disjoint reject)
        //    matrices across `m = 2, 3, 4, 25, 100, 200` and `n = 16, 32, 64` with interspersed
        //    blank samples (`na = 0, 1, 2, 3, 8, 32`).
        let mut state = 0x5EED_CAFE_BABE_1234u64;
        let mut next = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for &(m, n, na_target, density) in &[
            (2usize, 8usize, 0usize, 0.0f64),
            (2, 8, 1, 0.8),
            (2, 8, 2, 0.8),
            (3, 8, 3, 0.7),
            (4, 12, 8, 0.5),
            (25, 16, 8, 0.6),
            (25, 16, 16, 0.12),
            (60, 32, 32, 0.08),
            (100, 32, 24, 0.06),
            (200, 64, 32, 0.05),
            (100, 16, 16, 0.4),
        ] {
            let active_mask: Vec<bool> = (0..n)
                .map(|s| {
                    if na_target == 0 {
                        false
                    } else if na_target >= n {
                        true
                    } else {
                        (s * 3 + 1) % n < na_target
                    }
                })
                .collect();
            let mut mat = vec![vec![None; n]; m];
            for (ri, row) in mat.iter_mut().enumerate() {
                for (s, cell) in row.iter_mut().enumerate() {
                    if !active_mask[s] {
                        continue;
                    }
                    // Create disjoint feature-index blocks on half the sparse samples to hit the
                    // O(1) bounding-box reject in the CSC loop.
                    let in_block = density >= 0.25 || s % 4 != 3 || ri >= (m * 3) / 4;
                    let in_other = density >= 0.25 || s % 4 != 2 || ri < m / 4;
                    if in_block && in_other && next() < density {
                        *cell = Some(5.0 + (next() * 6.0).exp());
                    }
                }
            }
            check_dense(
                &format!("m{m}_n{n}_na{na_target}_d{density}"),
                &mat,
                n,
                &mut scratch,
            );
        }

        // 3. Multi-component (5 components) -> 1-component -> 5-component reuse on same scratch.
        let five_comp: Vec<Vec<Option<f64>>> = {
            let mut v = vec![vec![None; 10]; 10];
            for comp in 0..5usize {
                let a = comp * 2;
                let b = a + 1;
                v[comp * 2][a] = Some(10.0 * (comp + 1) as f64);
                v[comp * 2][b] = Some(20.0 * (comp + 1) as f64);
                v[comp * 2 + 1][a] = Some(15.0 * (comp + 1) as f64);
                v[comp * 2 + 1][b] = Some(30.0 * (comp + 1) as f64);
            }
            v
        };
        let one_comp: Vec<Vec<Option<f64>>> = (0..6)
            .map(|r| {
                (0..10)
                    .map(|s| Some(10.0 + (r * 3 + s) as f64 * 2.5))
                    .collect()
            })
            .collect();
        check_dense("five_comp_a", &five_comp, 10, &mut scratch);
        check_dense("one_comp", &one_comp, 10, &mut scratch);
        check_dense("five_comp_b", &five_comp, 10, &mut scratch);

        // 4. Sparse rows with adjacent AND non-adjacent duplicate run indices (hits CSC overwrite).
        let mut dup_rows_owned: Vec<(Vec<u32>, Vec<f64>)> = Vec::with_capacity(24);
        for ri in 0..24usize {
            let runs = match ri % 4 {
                0 => vec![0, 2, 0, 2, 2],
                1 => vec![1, 1, 5],
                2 => vec![(ri % 16) as u32],
                _ => vec![3, 7, 3],
            };
            let vals: Vec<f64> = (0..runs.len())
                .map(|k| 10.0 + (ri * 5 + k * 7) as f64)
                .collect();
            dup_rows_owned.push((runs, vals));
        }
        let dup_refs: Vec<(&[u32], &[f64])> = dup_rows_owned
            .iter()
            .map(|(r, v)| (r.as_slice(), v.as_slice()))
            .collect();
        assert_bits_eq(
            &lfq_profile_sparse_with_scratch(&dup_refs, 16, &mut scratch),
            &ref_lfq_profile_row_major(&dup_refs, 16),
            "csc_duplicates",
        );

        // 5. Outlier-capacity shrink check for both dense `logs_sm` and sparse `csc_row`/`csc_log`.
        let dense_big_r = [0u32, 1];
        let dense_big_v = [10.0f64, 20.0];
        let dense_big_rows: Vec<(&[u32], &[f64])> =
            vec![(dense_big_r.as_slice(), dense_big_v.as_slice()); 270_000];
        let got_big_d = lfq_profile_sparse_with_scratch(&dense_big_rows, 2, &mut scratch);
        assert_eq!(got_big_d.len(), 2);
        assert!(
            scratch.logs_sm.capacity() <= LFQ_SCRATCH_CAP_LIMIT,
            "logs_sm did not shrink: cap={}",
            scratch.logs_sm.capacity()
        );

        let single_runs: [[u32; 1]; 6] = [[0], [1], [2], [3], [4], [5]];
        let pair_runs: [[u32; 2]; 6] = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]];
        let val1 = [10.0f64];
        let val2 = [10.0f64, 10.0];
        let mut sparse_big_rows: Vec<(&[u32], &[f64])> = Vec::with_capacity(400_000);
        for ri in 0..400_000usize {
            if ri < 270_000 {
                sparse_big_rows.push((single_runs[ri % 6].as_slice(), val1.as_slice()));
            } else {
                sparse_big_rows.push((pair_runs[ri % 6].as_slice(), val2.as_slice()));
            }
        }
        let got_big_s = lfq_profile_sparse_with_scratch(&sparse_big_rows, 6, &mut scratch);
        assert_eq!(got_big_s.len(), 6);
        assert!(
            scratch.csc_row.capacity() <= LFQ_SCRATCH_CAP_LIMIT,
            "csc_row did not shrink: cap={}",
            scratch.csc_row.capacity()
        );
        assert!(
            scratch.csc_log.capacity() <= LFQ_SCRATCH_CAP_LIMIT,
            "csc_log did not shrink: cap={}",
            scratch.csc_log.capacity()
        );

        // Reuse the same shrunk scratch on a small protein afterwards.
        let small = vec![
            vec![Some(10.0), Some(20.0), None, Some(40.0)],
            vec![Some(5.0), None, Some(15.0), Some(20.0)],
            vec![None, Some(10.0), Some(15.0), Some(20.0)],
        ];
        check_dense("post_shrink_small", &small, 4, &mut scratch);
    }
}
